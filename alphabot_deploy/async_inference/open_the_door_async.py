#!/usr/bin/env python3
"""
Alphabot GR00T Async Deployment Client (Open Door Version)

Async version of open_the_door.py. The robot executes queued actions
without waiting for inference, eliminating the 260ms (60ms inference + 200ms network)
blocking per step.

Compared to the synchronous version:
  Sync:  [obs -> wait 260ms -> get actions -> execute 10 actions -> obs -> wait ...]
  Async: [obs -> submit -> execute from queue immediately -> obs -> submit -> ...]
                      background: [fetch actions -> feed queue]

All robot/camera/adapter interfaces are IDENTICAL to open_the_door.py.
Only the control loop is changed to use AsyncPolicyClient.

Usage:
    python open_the_door_async.py \
        --policy-host 10.2.5.86 \
        --policy-port 5555 \
        --lang-instruction "Open the door" \
        --action-horizon 30 \
        --num-actions-exec 30 \
        --control-freq 30 \
        --camera-serials 408122070021 323622271277 230322273119 \
        --left-arm-ip 192.168.1.18 \
        --right-arm-ip 192.168.1.19 \
        --use-canfd
"""

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import pyrealsense2 as rs

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from gr00t.policy.server_client import PolicyClient

# Import Realman robot SDK
try:
    from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e
except ImportError:
    logging.warning("Realman SDK not found. Robot control will not be available.")
    RoboticArm = None
    rm_thread_mode_e = None

from async_policy_client import AsyncPolicyClient


# ============================================================================
# Camera Interface (identical to open_the_door.py)
# ============================================================================

def init_realsense_cameras(camera_serials: list[str], width=640, height=480, fps=30):
    """
    Initialize RealSense cameras by serial number.

    Args:
        camera_serials: List of camera serial numbers [front_sn, wrist_left_sn, wrist_right_sn]
        width, height: Resolution
        fps: Frame rate

    Returns:
        List of pipeline objects
    """
    ctx = rs.context()
    devices = list(ctx.query_devices())
    pipelines = []

    for serial in camera_serials:
        found = False
        for device in devices:
            if device.get_info(rs.camera_info.serial_number) == serial:
                pipeline = rs.pipeline()
                config = rs.config()
                config.enable_device(serial)
                config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
                pipeline.start(config)
                pipelines.append(pipeline)
                logging.info(f"Camera {serial} connected")
                found = True
                break

        if not found:
            raise RuntimeError(f"Camera with serial {serial} not found")

    # Warm up: discard first 30 frames
    time.sleep(1.0)
    for _ in range(30):
        for p in pipelines:
            p.wait_for_frames()

    logging.info(f"All {len(pipelines)} cameras initialized")
    return pipelines


def get_camera_frames(pipelines):
    """
    Capture frames from all cameras and convert BGR to RGB.

    Returns:
        List of RGB images (numpy arrays)
    """
    images = []
    for pipeline in pipelines:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            return None

        # Get BGR image from RealSense
        bgr_image = np.asanyarray(color_frame.get_data())

        # Convert BGR to RGB (CRITICAL for GR00T!)
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        images.append(rgb_image)

    return images


# ============================================================================
# Robot Interface (identical to open_the_door.py)
# ============================================================================

class AlphabotRobotInterface:
    """
    Interface to Alphabot/Realman robot hardware with gripper (dual arm + 3 cameras).

    Hardware:
    - Realman 7-axis left robotic arm + gripper (controlled by policy)
    - Realman 7-axis right robotic arm (reset to initial position only)
    - 3x RealSense cameras (front, wrist_left, wrist_right)
    """

    def __init__(
        self,
        left_arm_ip: str,
        right_arm_ip: str = None,
        left_arm_port: int = 8080,
        right_arm_port: int = 8080,
        camera_serials: list[str] = None,
        left_arm_init_joints: list[float] = None,
        right_arm_init_joints: list[float] = None,
        init_gripper_width: float = 0.0,
        use_canfd: bool = True,
    ):
        if RoboticArm is None:
            raise ImportError("Realman SDK not found. Please install Robotic_Arm package.")

        self.left_arm_ip = left_arm_ip
        self.right_arm_ip = right_arm_ip
        self.left_arm_port = left_arm_port
        self.right_arm_port = right_arm_port
        self.camera_serials = camera_serials or []
        self.left_arm_init_joints = left_arm_init_joints
        self.right_arm_init_joints = right_arm_init_joints
        self.init_gripper_width = init_gripper_width
        self.use_canfd = use_canfd

        self.left_arm = None
        self.right_arm = None
        self.pipelines = []
        self.connected = False

        logging.info("Alphabot robot interface initialized (dual arm + gripper + 3 cameras)")

    def connect(self):
        """Connect to both arms and cameras, then reset to initial positions."""
        logging.info("Connecting to robot arms and cameras...")

        if self.right_arm_ip:
            self.right_arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
            self.right_arm.rm_create_robot_arm(self.right_arm_ip, self.right_arm_port)
            state_result = self.right_arm.rm_get_current_arm_state()
            if state_result[0] != 0:
                logging.warning(f"Failed to connect to right arm at {self.right_arm_ip}: error {state_result[0]}")
                self.right_arm = None
            else:
                logging.info(f"Right arm connected at {self.right_arm_ip}:{self.right_arm_port}")
                if self.right_arm_init_joints:
                    logging.info(f"Resetting right arm to initial position: {self.right_arm_init_joints}")
                    self.right_arm.rm_movej(self.right_arm_init_joints, 20, 0, 0, 1)
                    time.sleep(2.0)
                    logging.info("Right arm reset complete")

        self.left_arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
        self.left_arm.rm_create_robot_arm(self.left_arm_ip, self.left_arm_port)
        state_result = self.left_arm.rm_get_current_arm_state()
        if state_result[0] != 0:
            raise RuntimeError(f"Failed to connect to left arm: error code {state_result[0]}")
        logging.info(f"Left arm connected at {self.left_arm_ip}:{self.left_arm_port}")

        if self.left_arm_init_joints:
            logging.info(f"Resetting left arm to initial position: {self.left_arm_init_joints}")
            self.left_arm.rm_movej(self.left_arm_init_joints, 20, 0, 0, 1)
            time.sleep(2.0)
            logging.info("Left arm reset complete")

        gripper_init = int(np.clip(self.init_gripper_width, 1, 1000))
        self.left_arm.rm_set_gripper_position(gripper_init, False, 1)
        time.sleep(0.5)

        if len(self.camera_serials) >= 3:
            self.pipelines = init_realsense_cameras(
                self.camera_serials, width=640, height=480, fps=30
            )
        else:
            logging.warning("Fewer than 3 camera serials provided, running without cameras")

        self.connected = True
        logging.info("Robot arms and cameras ready")

    def get_observation(self) -> Dict[str, Any]:
        """
        Get current robot observation (left arm state + gripper + 3 camera images).

        Returns:
            Dictionary with keys:
            - "arm_joints": np.ndarray of shape (7,) - joint angles in DEGREES
            - "gripper_width": np.ndarray of shape (1,) - gripper width
            - "front_image": np.ndarray of shape (H, W, 3) - RGB image (uint8)
            - "wrist_left_image": np.ndarray of shape (H, W, 3) - RGB image (uint8)
            - "wrist_right_image": np.ndarray of shape (H, W, 3) - RGB image (uint8)
        """
        if not self.connected:
            raise RuntimeError("Robot not connected")

        result = self.left_arm.rm_get_current_arm_state()
        if result[0] != 0:
            raise RuntimeError(f"Failed to read left arm state: error {result[0]}")
        arm_joints = np.array(result[1]['joint'], dtype=np.float32)

        gripper_result = self.left_arm.rm_get_gripper_state()
        if gripper_result[0] == 0:
            gripper_width = np.array([float(gripper_result[1].get('actpos', 0))], dtype=np.float32)
        else:
            logging.warning(f"Failed to read gripper state: error {gripper_result[0]}")
            gripper_width = np.array([0.0], dtype=np.float32)

        if len(self.pipelines) >= 3:
            images = get_camera_frames(self.pipelines)
            if images is None:
                raise RuntimeError("Failed to capture camera frames")
            front_image = images[0]
            wrist_left_image = images[1]
            wrist_right_image = images[2]
        else:
            front_image = np.zeros((480, 640, 3), dtype=np.uint8)
            wrist_left_image = np.zeros((480, 640, 3), dtype=np.uint8)
            wrist_right_image = np.zeros((480, 640, 3), dtype=np.uint8)

        return {
            "arm_joints": arm_joints,
            "gripper_width": gripper_width,
            "front_image": front_image,
            "wrist_left_image": wrist_left_image,
            "wrist_right_image": wrist_right_image,
        }

    def send_action(self, action_dict: Dict[str, float]):
        """
        Execute action on left arm.

        Args:
            action_dict: Dictionary with keys:
                - "joint_0" to "joint_6": target positions (degrees)
                - "gripper": target gripper width
        """
        if not self.connected:
            raise RuntimeError("Robot not connected")

        joints = [
            action_dict["joint_0"], action_dict["joint_1"], action_dict["joint_2"],
            action_dict["joint_3"], action_dict["joint_4"], action_dict["joint_5"],
            action_dict["joint_6"],
        ]

        if self.use_canfd:
            self.left_arm.rm_movej_canfd(joints, False, 0, 1, 60)
        else:
            self.left_arm.rm_movej(joints, 50, 0, 0, 1)

        gripper_target = action_dict.get("gripper", 0.0)
        gripper = int(np.clip(gripper_target, 1, 1000))
        if gripper > 500:
            self.left_arm.rm_set_gripper_position(1000, False, 1)
        else:
            self.left_arm.rm_set_gripper_position(1, False, 1)

    def disconnect(self):
        """Cleanup and disconnect from both arms and cameras."""
        if self.connected:
            logging.info("Disconnecting from robot...")
            for pipeline in self.pipelines:
                pipeline.stop()
            if self.left_arm_init_joints:
                logging.info("Returning left arm to initial position...")
                self.left_arm.rm_movej(self.left_arm_init_joints, 15, 0, 0, 1)
                time.sleep(2.0)
            self.left_arm.rm_set_gripper_position(1, False, 1)
            time.sleep(0.5)
            self.left_arm.rm_delete_robot_arm()
            if self.right_arm is not None:
                if self.right_arm_init_joints:
                    logging.info("Returning right arm to initial position...")
                    self.right_arm.rm_movej(self.right_arm_init_joints, 15, 0, 0, 1)
                    time.sleep(2.0)
                self.right_arm.rm_delete_robot_arm()
            self.connected = False
            logging.info("Robot disconnected")


# ============================================================================
# GR00T Policy Adapter (identical to open_the_door.py)
# ============================================================================

def add_batch_time_dims(data: Any) -> Any:
    """
    Recursively add batch (B=1) and time (T=1) dimensions.
    GR00T expects inputs shaped as [B, T, ...].
    """
    if isinstance(data, np.ndarray):
        return data[np.newaxis, np.newaxis, ...]
    elif isinstance(data, dict):
        return {k: add_batch_time_dims(v) for k, v in data.items()}
    elif isinstance(data, str):
        return [[data]]
    else:
        return [[data]]


class AlphabotGr00tAdapter:
    """
    Adapter between Alphabot robot observations and GR00T VLA model.
    Model outputs ABSOLUTE actions for arm + gripper (8D).
    """

    def __init__(self, policy_client: PolicyClient, action_horizon: int = 16):
        self.policy = policy_client
        self.action_horizon = action_horizon
        logging.info(f"Alphabot-GR00T adapter initialized (with gripper), horizon={action_horizon}")

    def obs_to_policy_inputs(self, obs: Dict[str, Any], language: str) -> Dict:
        """Convert robot observation to GR00T VLA input format."""
        arm_joints = obs["arm_joints"]
        gripper_width = obs["gripper_width"]
        front_image = obs["front_image"]
        wrist_left_image = obs["wrist_left_image"]
        wrist_right_image = obs["wrist_right_image"]

        model_obs = {
            "video": {
                "front": front_image,
                "wrist_left": wrist_left_image,
                "wrist_right": wrist_right_image,
            },
            "state": {
                "arm": arm_joints,
                "gripper": gripper_width,
            },
            "language": {
                "annotation.human.action.task_description": language
            }
        }
        model_obs = add_batch_time_dims(model_obs)
        return model_obs

    def decode_action_chunk(self, action_chunk: Dict[str, np.ndarray], timestep: int) -> Dict[str, float]:
        """Decode single timestep from model action chunk to robot command."""
        arm_absolute = action_chunk["arm"][0][timestep]
        gripper_absolute = action_chunk["gripper"][0][timestep]

        command = {}
        for i in range(7):
            command[f"joint_{i}"] = float(arm_absolute[i])
        command["gripper"] = float(gripper_absolute[0])
        return command

    def get_action(self, obs: Dict, language: str) -> list[Dict[str, float]]:
        """Get full action sequence from policy."""
        model_input = self.obs_to_policy_inputs(obs, language)
        action_chunk, _ = self.policy.get_action(model_input)

        actions = []
        for t in range(self.action_horizon):
            action_dict = self.decode_action_chunk(action_chunk, t)
            actions.append(action_dict)
        return actions


# ============================================================================
# Main Deployment Loop (ASYNC)
# ============================================================================

@dataclass
class DeployConfig:
    """Deployment configuration"""
    # Policy server
    policy_host: str = "localhost"
    policy_port: int = 5555
    lang_instruction: str = "Open the door"
    action_horizon: int = 16

    # Robot hardware - dual arm
    left_arm_ip: str = "192.168.1.18"
    right_arm_ip: str = "192.168.1.19"
    left_arm_port: int = 8080
    right_arm_port: int = 8080
    camera_serials: list[str] = None
    left_arm_init_joints: list[float] = None
    right_arm_init_joints: list[float] = None
    init_gripper_width: float = 0.0
    use_canfd: bool = True

    # Control parameters
    control_freq: int = 30
    num_actions_exec: int = 10
    max_steps: int = 1000

    # Async parameters
    chunk_size_threshold: float = 0.5
    aggregate_fn_name: str = "weighted_average"

    # Display
    show_camera_view: bool = True
    reset_on_exit: bool = True


def deploy(config: DeployConfig):
    """
    Main deployment loop (ASYNC version).

    Flow:
    1. Connect robot and policy server
    2. Start AsyncPolicyClient (launches background inference thread)
    3. Loop:
        a. Get observation
        b. Submit observation to async client (non-blocking)
        c. Execute action from queue (if available)
        d. Maintain control frequency
    """
    logging.info("=" * 80)
    logging.info("Alphabot GR00T ASYNC Deployment Client (Open Door)")
    logging.info("=" * 80)
    logging.info(f"Policy server: {config.policy_host}:{config.policy_port}")
    logging.info(f"Language: {config.lang_instruction}")
    logging.info(f"Action horizon: {config.action_horizon}")
    logging.info(f"Num actions exec: {config.num_actions_exec}")
    logging.info(f"Control frequency: {config.control_freq} Hz")
    logging.info(f"Left arm:  {config.left_arm_ip}:{config.left_arm_port}")
    logging.info(f"Right arm: {config.right_arm_ip}:{config.right_arm_port}")
    logging.info(f"State: 7 joints + 1 gripper = 8D")
    logging.info(f"Cameras: 3 (front, wrist_left, wrist_right)")
    logging.info(f"Async threshold: {config.chunk_size_threshold}")
    logging.info(f"Aggregate: {config.aggregate_fn_name}")
    logging.info("=" * 80)

    # -----------------------------------------------------------------------
    # 1. Initialize Robot
    # -----------------------------------------------------------------------
    robot = AlphabotRobotInterface(
        left_arm_ip=config.left_arm_ip,
        right_arm_ip=config.right_arm_ip,
        left_arm_port=config.left_arm_port,
        right_arm_port=config.right_arm_port,
        camera_serials=config.camera_serials,
        left_arm_init_joints=config.left_arm_init_joints,
        right_arm_init_joints=config.right_arm_init_joints,
        init_gripper_width=config.init_gripper_width,
        use_canfd=config.use_canfd,
    )

    try:
        robot.connect()
    except Exception as e:
        logging.error(f"Failed to connect to robot: {e}", exc_info=True)
        return

    # -----------------------------------------------------------------------
    # 2. Initialize Policy Client
    # -----------------------------------------------------------------------
    logging.info(f"Connecting to policy server at {config.policy_host}:{config.policy_port}...")
    policy_client = PolicyClient(
        host=config.policy_host,
        port=config.policy_port,
        timeout_ms=15000,
    )

    if not policy_client.ping():
        logging.error("Failed to connect to policy server!")
        robot.disconnect()
        return

    logging.info("Policy server connected")

    # -----------------------------------------------------------------------
    # 3. Initialize Adapter
    # -----------------------------------------------------------------------
    adapter = AlphabotGr00tAdapter(
        policy_client=policy_client,
        action_horizon=config.action_horizon,
    )

    # -----------------------------------------------------------------------
    # 4. Initialize Async Policy Client
    # -----------------------------------------------------------------------
    async_client = AsyncPolicyClient(
        policy_client=policy_client,
        get_action_fn=lambda obs: adapter.get_action(obs, config.lang_instruction),
        action_horizon=config.action_horizon,
        num_actions_exec=config.num_actions_exec,
        control_freq=config.control_freq,
        chunk_size_threshold=config.chunk_size_threshold,
        aggregate_fn_name=config.aggregate_fn_name,
    )

    # -----------------------------------------------------------------------
    # 5. Warm-up: do first inference synchronously to fill the queue
    # -----------------------------------------------------------------------
    logging.info("Warm-up: running first inference synchronously...")
    obs = robot.get_observation()
    warmup_actions = adapter.get_action(obs, config.lang_instruction)
    num_warmup = min(config.num_actions_exec, len(warmup_actions))
    for i in range(num_warmup):
        step = i
        with async_client._queue_lock:
            async_client._action_queue.append((step, warmup_actions[i]))
    logging.info(f"Warm-up done: {num_warmup} actions queued")

    # Start async inference
    async_client.start()

    # -----------------------------------------------------------------------
    # 6. Main Control Loop
    # -----------------------------------------------------------------------
    logging.info("\n" + "=" * 80)
    logging.info("Starting ASYNC control loop (Press Ctrl+C to stop)")
    logging.info("=" * 80)

    if config.show_camera_view:
        cv2.namedWindow("Camera View (Async)", cv2.WINDOW_NORMAL)
        logging.info("Press 'q' to quit, 's' to save current frame")

    dt = 1.0 / config.control_freq
    step_count = 0

    try:
        while step_count < config.max_steps:
            loop_start = time.time()

            # ---------------------------------------------------------------
            # (1) Get observation
            # ---------------------------------------------------------------
            obs = robot.get_observation()

            # ---------------------------------------------------------------
            # (2) Submit observation to async client (non-blocking)
            # ---------------------------------------------------------------
            async_client.submit_observation(obs)

            # ---------------------------------------------------------------
            # (3) Execute action from queue if available
            # ---------------------------------------------------------------
            if async_client.action_available():
                action = async_client.get_next_action()
                robot.send_action(action)
            else:
                logging.warning(f"Step {step_count}: Action queue empty! Robot idle.")

            # ---------------------------------------------------------------
            # (4) Display camera view (optional)
            # ---------------------------------------------------------------
            if config.show_camera_view:
                front_bgr = cv2.cvtColor(obs["front_image"], cv2.COLOR_RGB2BGR)
                wrist_left_bgr = cv2.cvtColor(obs["wrist_left_image"], cv2.COLOR_RGB2BGR)
                wrist_right_bgr = cv2.cvtColor(obs["wrist_right_image"], cv2.COLOR_RGB2BGR)

                top_row = front_bgr
                bottom_row = np.hstack([wrist_left_bgr, wrist_right_bgr])

                target_width = top_row.shape[1]
                bottom_width = bottom_row.shape[1]
                if bottom_width != target_width:
                    scale = target_width / bottom_width
                    bottom_row = cv2.resize(
                        bottom_row,
                        (target_width, int(bottom_row.shape[0] * scale)),
                    )

                display = np.vstack([top_row, bottom_row])

                queue_size = async_client.get_queue_size()
                stats = async_client.get_stats()

                cv2.putText(display, "Front", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(display, "WristLeft", (10, top_row.shape[0] + 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(display, "WristRight",
                           (wrist_left_bgr.shape[1] + 10, top_row.shape[0] + 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                gripper_str = f"Gripper: {obs['gripper_width'][0]:.1f}"
                cv2.putText(display, gripper_str, (10, display.shape[0] - 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

                info_str = f"Step {step_count} | Queue: {queue_size} | Infer: {stats['last_inference_ms']:.0f}ms"
                cv2.putText(display, info_str,
                           (display.shape[1] - 500, display.shape[0] - 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                cv2.imshow("Camera View (Async)", display)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logging.info("User pressed 'q' to quit")
                    break
                elif key == ord('s'):
                    fname = f"frame_step{step_count}.png"
                    cv2.imwrite(fname, display)
                    logging.info(f"Saved frame: {fname}")

            # ---------------------------------------------------------------
            # (5) Maintain control frequency
            # ---------------------------------------------------------------
            elapsed = time.time() - loop_start
            if elapsed < dt:
                time.sleep(dt - elapsed)
            else:
                logging.warning(f"Control loop overrun: {elapsed*1000:.1f}ms > {dt*1000:.1f}ms")

            # Log periodically
            if step_count % 10 == 0:
                stats = async_client.get_stats()
                logging.info(
                    f"Step {step_count:4d} | "
                    f"Queue: {stats['queue_size']:2d} | "
                    f"Infer: {stats['last_inference_ms']:.0f}ms | "
                    f"Count: {stats['inference_count']}"
                )

            step_count += 1

    except KeyboardInterrupt:
        logging.info("\nStopped by user")

    except Exception as e:
        logging.error(f"Error in control loop: {e}", exc_info=True)

    finally:
        # -----------------------------------------------------------------------
        # 7. Cleanup
        # -----------------------------------------------------------------------
        logging.info("\n" + "=" * 80)
        logging.info("Shutting down...")

        async_client.stop()

        if config.show_camera_view:
            cv2.destroyAllWindows()

        robot.disconnect()

        logging.info("=" * 80)
        logging.info("Async deployment complete")


# ============================================================================
# CLI Entry Point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Alphabot GR00T ASYNC deployment client (Open Door)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--policy-host", type=str, default="localhost")
    parser.add_argument("--policy-port", type=int, default=5555)
    parser.add_argument("--lang-instruction", type=str, default="Open the door")
    parser.add_argument("--action-horizon", type=int, default=16)

    # Robot hardware
    parser.add_argument("--left-arm-ip", type=str, default="192.168.1.18")
    parser.add_argument("--right-arm-ip", type=str, default="192.168.1.19")
    parser.add_argument("--left-arm-port", type=int, default=8080)
    parser.add_argument("--right-arm-port", type=int, default=8080)
    parser.add_argument("--camera-serials", type=str, nargs=3, required=True,
                       help="Camera serial numbers [front wrist_left wrist_right]")
    parser.add_argument("--left-arm-init-joints", type=float, nargs=7,
                       default=[5.975, 19.509, 13.340, -107.677, 62.072, -0.072, -6.027])
    parser.add_argument("--right-arm-init-joints", type=float, nargs=7,
                       default=[-0.703, 4.188, 14.964, -116.525, -72.600, -32.717, 19.035])
    parser.add_argument("--init-gripper-width", type=float, default=0.0)
    parser.add_argument("--use-canfd", action="store_true", default=False)

    # Control parameters
    parser.add_argument("--control-freq", type=int, default=30)
    parser.add_argument("--num-actions-exec", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=1000)

    # Async parameters
    parser.add_argument("--chunk-size-threshold", type=float, default=0.5,
                       help="Send new observation when queue drops below this fraction (0~1)")
    parser.add_argument("--aggregate-fn", type=str, default="weighted_average",
                       choices=["weighted_average", "latest_only", "average", "conservative"],
                       help="How to blend overlapping action chunks")

    # Display
    parser.add_argument("--no-camera-view", action="store_true")
    parser.add_argument("--no-reset-on-exit", action="store_true")
    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    config = DeployConfig(
        policy_host=args.policy_host,
        policy_port=args.policy_port,
        lang_instruction=args.lang_instruction,
        action_horizon=args.action_horizon,
        left_arm_ip=args.left_arm_ip,
        right_arm_ip=args.right_arm_ip,
        left_arm_port=args.left_arm_port,
        right_arm_port=args.right_arm_port,
        camera_serials=args.camera_serials,
        left_arm_init_joints=args.left_arm_init_joints,
        right_arm_init_joints=args.right_arm_init_joints,
        init_gripper_width=args.init_gripper_width,
        use_canfd=args.use_canfd,
        control_freq=args.control_freq,
        num_actions_exec=args.num_actions_exec,
        max_steps=args.max_steps,
        chunk_size_threshold=args.chunk_size_threshold,
        aggregate_fn_name=args.aggregate_fn,
        show_camera_view=not args.no_camera_view,
        reset_on_exit=not args.no_reset_on_exit,
    )

    deploy(config)


if __name__ == "__main__":
    main()
