#!/usr/bin/env python3
from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e

robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
robot.rm_create_robot_arm("192.168.1.18", 8080)

joints = [0, -30, 60, -45, 0, 45, 0]  # 7个关节角度(度)
robot.rm_movej(joints, 20, 0, 0, 1)   # speed=20

robot.rm_delete_robot_arm()
