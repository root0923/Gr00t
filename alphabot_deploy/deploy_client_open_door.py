#!/usr/bin/env python3
"""
Alphabot Real-Robot GR00T Policy Deployment Client (Open Door Version)

This script runs closed-loop policy evaluation on the Alphabot robot
using the GR00T Policy Server via ZeroMQ.

Key differences from deploy_client.py:
- Left arm with gripper (7 joints + 1 gripper = 8D state/action)
- 3 cameras: front (head), wrist_left, wrist_right (chest)
- Gripper control included

Hardware setup:
- 7-DOF left arm + gripper
- 3 cameras: front (head), wrist_left (left), wrist_right (chest)
- State: 7 joint angles (degrees) + 1 gripper width
- Action: 7 joint target positions (degrees, ABSOLUTE) + 1 gripper target

Usage:
    # Start server on GPU machine:
    uv run python gr00t/eval/run_gr00t_server.py \
        --embodiment-tag NEW_EMBODIMENT \
        --model-path /path/to/checkpoint \
        --host 0.0.0.0 \
        --port 5555

    # Run client on robot:
    python alphabot_deploy/deploy_client_open_door.py \
        --policy-host 192.168.1.100 \
        --policy-port 5555 \
        --lang-instruction "Open the door" \
        --action-horizon 16 \
        --control-freq 30 \
        --camera-serials FRONT_SERIAL WRIST_LEFT_SERIAL WRIST_RIGHT_SERIAL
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


# ============================================================================
# Camera Interface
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
# Robot Interface (Realman 7-axis arm + gripper)
# ============================================================================

class AlphabotRobotInterface:
    """
    Interface to Alphabot/Realman robot hardware with gripper.

    Hardware:
    - Realman 7-axis left robotic arm + gripper
    - 3x RealSense cameras (front, wrist_left, wrist_right)
    """

    def __init__(
        self,
        robot_ip: str,
        robot_port: int = 8080,
        camera_serials: list[str] = None,
        init_joints: list[float] = None,
        init_gripper_width: float = 0.0,
        use_canfd: bool = True,
    ):
        """
        Args:
            robot_ip: Robot controller IP address
            robot_port: Robot controller port
            camera_serials: [front_serial, wrist_left_serial, wrist_right_serial]
            init_joints: Initial joint positions (degrees), 7 values
            init_gripper_width: Initial gripper width (0.0 = closed)
            use_canfd: Use CAN-FD mode for faster communication
        """
        if RoboticArm is None:
            raise ImportError("Realman SDK not found. Please install Robotic_Arm package.")

        self.robot_ip = robot_ip
        self.robot_port = robot_port
        self.camera_serials = camera_serials or []
        self.init_joints = init_joints
        self.init_gripper_width = init_gripper_width
        self.use_canfd = use_canfd

        self.robot = None
        self.pipelines = []
        self.connected = False

        logging.info("Alphabot robot interface initialized (with gripper)")

    def connect(self):
        """Connect to robot and cameras."""
        logging.info("Connecting to robot and cameras...")

        # Initialize robot
        self.robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
        self.robot.rm_create_robot_arm(self.robot_ip, self.robot_port)

        # Check connection
        state_result = self.robot.rm_get_current_arm_state()
        if state_result[0] != 0:
            raise RuntimeError(f"Failed to connect to robot: error code {state_result[0]}")

        logging.info(f"Robot connected at {self.robot_ip}:{self.robot_port}")

        # Initialize cameras
        if len(self.camera_serials) >= 3:
            self.pipelines = init_realsense_cameras(
                self.camera_serials,
                width=640,
                height=480,
                fps=30
            )
        else:
            logging.warning("No camera serials provided, running without cameras")

        # Move to initial position
        if self.init_joints:
            logging.info(f"Moving to initial position: {self.init_joints}")
            self.robot.rm_movej(self.init_joints, 20, 0, 0, 1)
            time.sleep(2.0)

        # Set initial gripper position
        gripper_init = int(np.clip(self.init_gripper_width, 1, 1000))
        self.robot.rm_set_gripper_position(gripper_init, False, 1)
        time.sleep(0.5)

        self.connected = True
        logging.info("Robot and cameras ready")

    def get_observation(self) -> Dict[str, Any]:
        """
        Get current robot observation.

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

        # Get joint states
        result = self.robot.rm_get_current_arm_state()
        if result[0] != 0:
            raise RuntimeError(f"Failed to read robot state: error {result[0]}")

        arm_joints = np.array(result[1]['joint'], dtype=np.float32)  # (7,) in degrees

        # Get gripper state
        gripper_result = self.robot.rm_get_gripper_state()
        if gripper_result[0] == 0:
            gripper_width = np.array([float(gripper_result[1].get('actpos', 0))], dtype=np.float32)  # (1,)
        else:
            logging.warning(f"Failed to read gripper state: error {gripper_result[0]}")
            gripper_width = np.array([0.0], dtype=np.float32)

        # Get camera images
        if len(self.pipelines) >= 3:
            images = get_camera_frames(self.pipelines)
            if images is None:
                raise RuntimeError("Failed to capture camera frames")

            front_image = images[0]       # Already RGB
            wrist_left_image = images[1]  # Already RGB
            wrist_right_image = images[2] # Already RGB
        else:
            # Dummy images if no cameras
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
        Execute action on robot.

        Args:
            action_dict: Dictionary with keys:
                - "joint_0" to "joint_6": target positions (degrees)
                - "gripper": target gripper width

        Note: Arm actions are ABSOLUTE positions; gripper is ABSOLUTE width
        """
        if not self.connected:
            raise RuntimeError("Robot not connected")

        # Extract joint targets
        joints = [
            action_dict["joint_0"],
            action_dict["joint_1"],
            action_dict["joint_2"],
            action_dict["joint_3"],
            action_dict["joint_4"],
            action_dict["joint_5"],
            action_dict["joint_6"],
        ]

        # Send joint command
        if self.use_canfd:
            # CAN-FD mode: faster, non-blocking
            self.robot.rm_movej_canfd(joints, False, 0, 1, 60)
        else:
            # Standard mode
            self.robot.rm_movej(joints, 50, 0, 0, 1)

        # Send gripper command
        gripper_target = action_dict.get("gripper", 0.0)
        gripper = int(np.clip(gripper_target, 1, 1000))
        if gripper > 500:
            self.robot.rm_set_gripper_position(1000, False, 1)
        else:
            self.robot.rm_set_gripper_position(1, False, 1)

    def disconnect(self):
        """Cleanup and disconnect from robot."""
        if self.connected:
            logging.info("Disconnecting from robot...")

            # Stop cameras
            for pipeline in self.pipelines:
                pipeline.stop()

            # Return to initial position
            if self.init_joints:
                logging.info("Returning to initial position...")
                self.robot.rm_movej(self.init_joints, 15, 0, 0, 1)
                time.sleep(2.0)

            # Open gripper on exit
            self.robot.rm_set_gripper_position(1, False, 1)
            time.sleep(0.5)

            # Disconnect robot
            self.robot.rm_delete_robot_arm()

            self.connected = False
            logging.info("Robot disconnected")


# ============================================================================
# GR00T Policy Adapter
# ============================================================================

def add_batch_time_dims(data: Any) -> Any:
    """
    Recursively add batch (B=1) and time (T=1) dimensions.

    GR00T expects inputs shaped as [B, T, ...].
    """
    if isinstance(data, np.ndarray):
        return data[np.newaxis, np.newaxis, ...]  # Add two dimensions
    elif isinstance(data, dict):
        return {k: add_batch_time_dims(v) for k, v in data.items()}
    elif isinstance(data, str):
        return [[data]]  # String becomes list of list
    else:
        return [[data]]  # Scalar becomes list of list


class AlphabotGr00tAdapter:
    """
    Adapter between Alphabot robot observations and GR00T VLA model.

    Responsibilities:
    - Format observations for GR00T input (video, state, language)
    - Add batch/time dimensions
    - Decode model action chunks to robot commands
    - Model outputs ABSOLUTE actions for arm + gripper (8D)
    """

    def __init__(self, policy_client: PolicyClient, action_horizon: int = 16):
        self.policy = policy_client
        self.action_horizon = action_horizon

        logging.info("Alphabot-GR00T adapter initialized (with gripper)")
        logging.info(f"  Action horizon: {action_horizon}")
        logging.info(f"  State dim: 8 (7 joints + 1 gripper)")

    def obs_to_policy_inputs(self, obs: Dict[str, Any], language: str) -> Dict:
        """
        Convert robot observation to GR00T VLA input format.

        Args:
            obs: Robot observation dict from get_observation()
            language: Task description string

        Returns:
            Formatted observation dict for GR00T model
        """
        # Extract data
        arm_joints = obs["arm_joints"]          # (7,)
        gripper_width = obs["gripper_width"]     # (1,)
        front_image = obs["front_image"]         # (H, W, 3) RGB
        wrist_left_image = obs["wrist_left_image"]   # (H, W, 3) RGB
        wrist_right_image = obs["wrist_right_image"] # (H, W, 3) RGB

        # Build GR00T input structure
        # Camera name mapping matches convert_open_the_door.py:
        #   camera_head_image   -> front
        #   camera_left_image   -> wrist_left
        #   camera_chest_image  -> wrist_right
        model_obs = {
            # Video modality: 3 cameras
            "video": {
                "front": front_image,               # (H, W, 3) RGB uint8
                "wrist_left": wrist_left_image,     # (H, W, 3) RGB uint8
                "wrist_right": wrist_right_image,   # (H, W, 3) RGB uint8
            },

            # State modality: proprioceptive state (7 joints + 1 gripper)
            "state": {
                "arm": arm_joints,           # (7,) float32, in degrees
                "gripper": gripper_width,    # (1,) float32
            },

            # Language modality: task instruction
            "language": {
                "annotation.human.action.task_description": language
            }
        }

        # Add batch and time dimensions: [B=1, T=1, ...]
        model_obs = add_batch_time_dims(model_obs)

        return model_obs

    def decode_action_chunk(
        self,
        action_chunk: Dict[str, np.ndarray],
        timestep: int
    ) -> Dict[str, float]:
        """
        Decode single timestep from model action chunk to robot command.

        Args:
            action_chunk: Model output with keys "arm" and "gripper"
                - action_chunk["arm"]: shape (B, T, 7) - ABSOLUTE actions
                - action_chunk["gripper"]: shape (B, T, 1) - ABSOLUTE gripper width
            timestep: Which timestep to extract (0 to action_horizon-1)

        Returns:
            Dictionary of robot commands with ABSOLUTE positions:
                {"joint_0": val, ..., "joint_6": val, "gripper": val}

        IMPORTANT:
        - Arm actions are ABSOLUTE positions (not deltas)
        - Gripper action is ABSOLUTE width
        """
        # Extract actions at given timestep
        arm_absolute = action_chunk["arm"][0][timestep]        # (7,) - ABSOLUTE positions
        gripper_absolute = action_chunk["gripper"][0][timestep]  # (1,) - ABSOLUTE width

        # Build command dictionary with named joints
        command = {}
        for i in range(7):
            command[f"joint_{i}"] = float(arm_absolute[i])
        command["gripper"] = float(gripper_absolute[0])

        return command

    def get_action(self, obs: Dict, language: str) -> list[Dict[str, float]]:
        """
        Get full action sequence from policy.

        Args:
            obs: Robot observation
            language: Task description

        Returns:
            List of action dicts, one per timestep (length = action_horizon)
        """
        # Format observation for model
        model_input = self.obs_to_policy_inputs(obs, language)

        # Query policy server
        action_chunk, _ = self.policy.get_action(model_input)

        # Decode all timesteps in the chunk
        actions = []
        for t in range(self.action_horizon):
            action_dict = self.decode_action_chunk(action_chunk, t)
            actions.append(action_dict)

        return actions


# ============================================================================
# Main Deployment Loop
# ============================================================================

@dataclass
class DeployConfig:
    """Deployment configuration"""
    # Policy server
    policy_host: str = "localhost"
    policy_port: int = 5555
    lang_instruction: str = "Open the door"
    action_horizon: int = 16

    # Robot hardware
    robot_ip: str = "192.168.1.18"
    robot_port: int = 8080
    camera_serials: list[str] = None
    init_joints: list[float] = None
    init_gripper_width: float = 0.0
    use_canfd: bool = True

    # Control parameters
    control_freq: int = 30  # Hz
    num_actions_exec: int = 10  # Execute first N actions from each chunk
    max_steps: int = 1000

    # Display
    show_camera_view: bool = True
    reset_on_exit: bool = True


def deploy(config: DeployConfig):
    """
    Main deployment loop.

    Sequence:
    1. Connect to robot and policy server
    2. Loop:
        a. Get observation from robot
        b. Query policy for action chunk
        c. Execute actions at fixed frequency
    """
    logging.info("=" * 80)
    logging.info("Alphabot GR00T Deployment Client (Open Door - with Gripper)")
    logging.info("=" * 80)
    logging.info(f"Policy server: {config.policy_host}:{config.policy_port}")
    logging.info(f"Language: {config.lang_instruction}")
    logging.info(f"Action horizon: {config.action_horizon}")
    logging.info(f"Control frequency: {config.control_freq} Hz")
    logging.info(f"State: 7 joints + 1 gripper = 8D")
    logging.info(f"Cameras: 3 (front, wrist_left, wrist_right)")
    logging.info("=" * 80)

    # -----------------------------------------------------------------------
    # 1. Initialize Robot
    # -----------------------------------------------------------------------
    robot = AlphabotRobotInterface(
        robot_ip=config.robot_ip,
        robot_port=config.robot_port,
        camera_serials=config.camera_serials,
        init_joints=config.init_joints,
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

    # Test connection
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
    # 4. Main Control Loop
    # -----------------------------------------------------------------------
    logging.info("\n" + "=" * 80)
    logging.info("Starting control loop (Press Ctrl+C to stop)")
    logging.info(f"Executing first {config.num_actions_exec} actions per inference")
    logging.info("=" * 80)

    if config.show_camera_view:
        cv2.namedWindow("Camera View", cv2.WINDOW_NORMAL)
        logging.info("Press 'q' to quit, 's' to save current frame")

    dt = 1.0 / config.control_freq  # Time per step (seconds)
    step_count = 0

    try:
        while step_count < config.max_steps:
            iter_start = time.time()

            # ---------------------------------------------------------------
            # Get current observation
            # ---------------------------------------------------------------
            obs_start = time.time()
            obs = robot.get_observation()
            obs_time = time.time() - obs_start

            # ---------------------------------------------------------------
            # Display camera view (optional)
            # ---------------------------------------------------------------
            if config.show_camera_view:
                front_bgr = cv2.cvtColor(obs["front_image"], cv2.COLOR_RGB2BGR)
                wrist_left_bgr = cv2.cvtColor(obs["wrist_left_image"], cv2.COLOR_RGB2BGR)
                wrist_right_bgr = cv2.cvtColor(obs["wrist_right_image"], cv2.COLOR_RGB2BGR)

                # Stack 3 cameras: top row = front, bottom row = wrist_left + wrist_right
                top_row = front_bgr
                bottom_row = np.hstack([wrist_left_bgr, wrist_right_bgr])

                # Resize bottom row to match top row width
                target_width = top_row.shape[1]
                bottom_width = bottom_row.shape[1]
                if bottom_width != target_width:
                    scale = target_width / bottom_width
                    bottom_row = cv2.resize(
                        bottom_row,
                        (target_width, int(bottom_row.shape[0] * scale)),
                    )

                display = np.vstack([top_row, bottom_row])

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
                cv2.putText(display, f"Step {step_count}",
                           (display.shape[1] - 200, display.shape[0] - 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.imshow("Camera View", display)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logging.info("User pressed 'q' to quit")
                    break
                elif key == ord('s'):
                    fname = f"frame_step{step_count}.png"
                    cv2.imwrite(fname, display)
                    logging.info(f"Saved frame: {fname}")

            # ---------------------------------------------------------------
            # Query policy (returns action_horizon actions)
            # ---------------------------------------------------------------
            policy_start = time.time()
            actions = adapter.get_action(obs, config.lang_instruction)
            policy_time = time.time() - policy_start

            # ---------------------------------------------------------------
            # Execute first N actions from the chunk
            # ---------------------------------------------------------------
            num_exec = min(config.num_actions_exec, len(actions))
            for i in range(num_exec):
                step_start = time.time()

                # Execute action on robot
                robot.send_action(actions[i])

                # Maintain control frequency
                elapsed = time.time() - step_start
                if elapsed < dt:
                    time.sleep(dt - elapsed)
                else:
                    logging.warning(f"Control loop overrun: {elapsed*1000:.1f}ms > {dt*1000:.1f}ms")

            iter_time = time.time() - iter_start

            # Log periodically
            gripper_val = obs["gripper_width"][0]
            logging.info(
                f"Step {step_count:4d} | "
                f"Obs: {obs_time*1000:5.1f}ms | "
                f"Policy: {policy_time*1000:5.1f}ms | "
                f"Exec {num_exec} actions | "
                f"Gripper: {gripper_val:.1f} | "
                f"Total: {iter_time*1000:.1f}ms"
            )

            step_count += 1

    except KeyboardInterrupt:
        logging.info("\nStopped by user")

    except Exception as e:
        logging.error(f"Error in control loop: {e}", exc_info=True)

    finally:
        # -----------------------------------------------------------------------
        # 5. Cleanup
        # -----------------------------------------------------------------------
        logging.info("\n" + "=" * 80)
        logging.info("Shutting down...")

        if config.show_camera_view:
            cv2.destroyAllWindows()

        robot.disconnect()

        logging.info("=" * 80)
        logging.info("Deployment complete")


# ============================================================================
# CLI Entry Point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Alphabot GR00T deployment client (Open Door - with gripper + 3 cameras)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--policy-host",
        type=str,
        default="localhost",
        help="Policy server host address (default: localhost)",
    )
    parser.add_argument(
        "--policy-port",
        type=int,
        default=5555,
        help="Policy server port (default: 5555)",
    )
    parser.add_argument(
        "--lang-instruction",
        type=str,
        default="Open the door",
        help="Task description / language instruction",
    )
    parser.add_argument(
        "--action-horizon",
        type=int,
        default=16,
        help="Action horizon (must match training config, default: 16)",
    )

    # Robot hardware
    parser.add_argument(
        "--robot-ip",
        type=str,
        default="192.168.1.18",
        help="Robot controller IP address",
    )
    parser.add_argument(
        "--robot-port",
        type=int,
        default=8080,
        help="Robot controller port",
    )
    parser.add_argument(
        "--camera-serials",
        type=str,
        nargs=3,
        required=True,
        help="Camera serial numbers [front wrist_left wrist_right]",
    )
    parser.add_argument(
        "--init-joints",
        type=float,
        nargs=7,
        default=None,
        help="Initial joint positions (degrees), 7 values",
    )
    parser.add_argument(
        "--init-gripper-width",
        type=float,
        default=0.0,
        help="Initial gripper width (default: 0.0 = closed)",
    )
    parser.add_argument(
        "--use-canfd",
        action="store_true",
        default=False,
        help="Use CAN-FD mode for faster communication",
    )

    # Control parameters
    parser.add_argument(
        "--control-freq",
        type=int,
        default=30,
        help="Control frequency in Hz (default: 30)",
    )
    parser.add_argument(
        "--num-actions-exec",
        type=int,
        default=10,
        help="Number of actions to execute per inference (default: 10)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1000,
        help="Maximum number of control steps (default: 1000)",
    )

    # Display
    parser.add_argument(
        "--no-camera-view",
        action="store_true",
        help="Disable camera view window",
    )
    parser.add_argument(
        "--no-reset-on-exit",
        action="store_true",
        help="Don't return to initial position on exit",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Create config
    config = DeployConfig(
        # Policy
        policy_host=args.policy_host,
        policy_port=args.policy_port,
        lang_instruction=args.lang_instruction,
        action_horizon=args.action_horizon,
        # Robot
        robot_ip=args.robot_ip,
        robot_port=args.robot_port,
        camera_serials=args.camera_serials,
        init_joints=args.init_joints,
        init_gripper_width=args.init_gripper_width,
        use_canfd=args.use_canfd,
        # Control
        control_freq=args.control_freq,
        num_actions_exec=args.num_actions_exec,
        max_steps=args.max_steps,
        # Display
        show_camera_view=not args.no_camera_view,
        reset_on_exit=not args.no_reset_on_exit,
    )

    # Run deployment
    deploy(config)


if __name__ == "__main__":
    main()
