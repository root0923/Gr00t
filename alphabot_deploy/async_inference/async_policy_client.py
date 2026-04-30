#!/usr/bin/env python3
"""
Async Policy Client for GR00T - Action Chunking with Background Inference

Solves the latency problem: inference 60ms + network 200ms = 260ms blocking per step.
With async, the robot keeps executing queued actions while new ones are fetched in background.

Architecture:
  Main thread:   control_loop()  -> execute action from queue, send observation
  Background thread: _inference_loop() -> query policy server, feed action queue

Key mechanisms (borrowed from LeRobot async inference):
  - Action queue: robot executes actions without waiting for inference
  - must_go: when queue is empty, next observation is flagged as urgent
  - chunk_size_threshold: send new observation when queue is below threshold
  - Action aggregation: when two chunks overlap on same timestep, blend them
"""

import logging
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional

import numpy as np


class AsyncPolicyClient:
    """
    Wraps a synchronous PolicyClient to provide async action-chunk inference.

    Usage:
        # Create with a factory function that returns (obs_dict, info_dict)
        async_client = AsyncPolicyClient(
            policy_client=my_policy_client,
            get_action_fn=lambda obs: adapter.get_action(obs, language),
            action_horizon=16,
            num_actions_exec=10,
            control_freq=30,
        )
        async_client.start()

        # In control loop
        while running:
            obs = robot.get_observation()
            if async_client.action_available():
                action = async_client.get_next_action()
                robot.send_action(action)
            async_client.submit_observation(obs)

        async_client.stop()
    """

    def __init__(
        self,
        policy_client,  # PolicyClient instance
        get_action_fn: Callable[[Dict], List[Dict[str, float]]],
        action_horizon: int = 16,
        num_actions_exec: int = 10,
        control_freq: int = 30,
        chunk_size_threshold: float = 0.5,
        aggregate_fn_name: str = "weighted_average",
    ):
        """
        Args:
            policy_client: GR00T PolicyClient instance
            get_action_fn: Callable that takes observation dict and returns
                           list of action dicts (length = action_horizon)
            action_horizon: Number of actions per inference chunk
            num_actions_exec: Max actions to execute per chunk
            control_freq: Robot control frequency in Hz
            chunk_size_threshold: Send new observation when queue size drops
                                  below this fraction of action_horizon (0~1)
            aggregate_fn_name: How to blend overlapping actions from different chunks
        """
        self.policy_client = policy_client
        self.get_action_fn = get_action_fn
        self.action_horizon = action_horizon
        self.num_actions_exec = num_actions_exec
        self.control_freq = control_freq
        self.chunk_size_threshold = chunk_size_threshold

        # Action queue: stores (global_step, action_dict) pairs
        self._action_queue: deque = deque()
        self._queue_lock = threading.Lock()

        # Latest observation submitted by main thread
        self._pending_obs: Optional[Dict] = None
        self._pending_obs_lock = threading.Lock()
        self._has_new_obs = threading.Event()

        # must_go: when queue is empty, the next observation must trigger inference
        self._must_go = threading.Event()
        self._must_go.set()

        # Inference state
        self._running = False
        self._inference_thread: Optional[threading.Thread] = None
        self._global_step = 0

        # Track the latest action step that has been executed
        self._latest_executed_step = -1

        # Aggregation function
        self._aggregate_fn = self._get_aggregate_fn(aggregate_fn_name)

        # Stats
        self._inference_count = 0
        self._last_inference_time_ms = 0.0

        logging.info(
            f"AsyncPolicyClient initialized: "
            f"horizon={action_horizon}, exec={num_actions_exec}, "
            f"freq={control_freq}Hz, threshold={chunk_size_threshold}, "
            f"aggregate={aggregate_fn_name}"
        )

    @staticmethod
    def _get_aggregate_fn(name: str) -> Callable:
        fns = {
            "weighted_average": lambda old, new: {k: 0.3 * old[k] + 0.7 * new[k] for k in old},
            "latest_only": lambda old, new: new,
            "average": lambda old, new: {k: 0.5 * old[k] + 0.5 * new[k] for k in old},
            "conservative": lambda old, new: {k: 0.7 * old[k] + 0.3 * new[k] for k in old},
        }
        if name not in fns:
            raise ValueError(f"Unknown aggregate function '{name}'. Available: {list(fns.keys())}")
        return fns[name]

    def start(self):
        """Start the background inference thread."""
        if self._running:
            logging.warning("AsyncPolicyClient already running")
            return

        self._running = True
        self._inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
        self._inference_thread.start()
        logging.info("Async inference thread started")

    def stop(self):
        """Stop the background inference thread."""
        self._running = False
        self._has_new_obs.set()  # Wake up the inference thread if it's waiting
        if self._inference_thread is not None:
            self._inference_thread.join(timeout=5.0)
            self._inference_thread = None
        logging.info(
            f"Async inference stopped. Total inferences: {self._inference_count}, "
            f"Last inference time: {self._last_inference_time_ms:.1f}ms"
        )

    def submit_observation(self, obs: Dict[str, Any]):
        """
        Submit a new observation for inference (called from main thread).

        The observation is only sent to the inference thread if:
        1. There is no pending observation already, OR
        2. The action queue is running low (below chunk_size_threshold)
        3. The queue is empty (must_go condition)
        """
        with self._queue_lock:
            queue_size = len(self._action_queue)
            should_send = False

            if queue_size == 0 and self._must_go.is_set():
                # Queue empty: urgent observation
                should_send = True
            elif queue_size <= int(self.action_horizon * self.chunk_size_threshold):
                # Queue running low: send new observation
                should_send = True

        if should_send:
            with self._pending_obs_lock:
                self._pending_obs = obs
            self._has_new_obs.set()

    def action_available(self) -> bool:
        """Check if there are actions ready to execute."""
        with self._queue_lock:
            return len(self._action_queue) > 0

    def get_queue_size(self) -> int:
        """Get current action queue size."""
        with self._queue_lock:
            return len(self._action_queue)

    def get_next_action(self) -> Optional[Dict[str, float]]:
        """
        Get the next action from the queue (called from main thread).

        Returns:
            Action dict, or None if queue is empty
        """
        with self._queue_lock:
            if len(self._action_queue) == 0:
                return None
            step, action = self._action_queue.popleft()
            self._latest_executed_step = step

        # If queue is now empty, set must_go for next observation
        with self._queue_lock:
            if len(self._action_queue) == 0:
                self._must_go.set()

        return action

    def _inference_loop(self):
        """Background thread: continuously fetch observations and run inference."""
        logging.info("Inference loop thread started")

        while self._running:
            # Wait for a new observation
            self._has_new_obs.wait(timeout=0.5)
            if not self._running:
                break
            self._has_new_obs.clear()

            # Get the pending observation
            with self._pending_obs_lock:
                obs = self._pending_obs
                self._pending_obs = None

            if obs is None:
                continue

            # Run inference
            try:
                infer_start = time.perf_counter()
                actions = self.get_action_fn(obs)
                infer_time_ms = (time.perf_counter() - infer_start) * 1000

                self._inference_count += 1
                self._last_inference_time_ms = infer_time_ms

                # Enqueue actions (only the first num_actions_exec)
                num_to_enqueue = min(self.num_actions_exec, len(actions))
                self._enqueue_actions(actions[:num_to_enqueue])

                # After receiving actions, must_go is set again for next empty-queue case
                self._must_go.set()

                logging.debug(
                    f"Inference #{self._inference_count}: "
                    f"{infer_time_ms:.1f}ms, enqueued {num_to_enqueue} actions, "
                    f"queue size: {self.get_queue_size()}"
                )

            except Exception as e:
                logging.error(f"Inference error: {e}", exc_info=True)

    def _enqueue_actions(self, new_actions: List[Dict[str, float]]):
        """
        Add new actions to the queue, aggregating with existing ones at overlapping steps.

        This handles the case where a new inference result arrives while old actions
        are still in the queue for the same timestep.
        """
        with self._queue_lock:
            # Build a map of existing queue entries by step
            existing_by_step: Dict[int, Dict[str, float]] = {}
            remaining: deque = deque()

            for step, action in self._action_queue:
                existing_by_step[step] = action
                remaining.append((step, action))

            # Integrate new actions
            new_queue: deque = deque()
            new_step_base = self._latest_executed_step + 1

            # First, add remaining old actions (those with steps < new_step_base are already past)
            for step, action in remaining:
                if step < new_step_base:
                    continue  # Skip actions that are already in the past
                new_queue.append((step, action))

            # Then, add new actions with aggregation for overlapping steps
            for i, new_action in enumerate(new_actions):
                step = new_step_base + i

                if step in existing_by_step:
                    # Aggregate overlapping action
                    old_action = existing_by_step[step]
                    aggregated = self._aggregate_fn(old_action, new_action)
                    # Replace in queue
                    new_queue_list = list(new_queue)
                    for j, (s, _) in enumerate(new_queue_list):
                        if s == step:
                            new_queue_list[j] = (step, aggregated)
                            break
                    new_queue = deque(new_queue_list)
                else:
                    new_queue.append((step, new_action))

            # Sort by step to maintain order
            new_queue = deque(sorted(new_queue, key=lambda x: x[0]))

            self._action_queue = new_queue

    def get_stats(self) -> Dict[str, Any]:
        """Get inference statistics."""
        return {
            "inference_count": self._inference_count,
            "last_inference_ms": self._last_inference_time_ms,
            "queue_size": self.get_queue_size(),
        }
