#!/usr/bin/env python3
from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e

robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
robot.rm_create_robot_arm("192.168.1.18", 8080)

# Close gripper: position=1 means fully closed
robot.rm_set_gripper_position(1, False, 1)

robot.rm_delete_robot_arm()
