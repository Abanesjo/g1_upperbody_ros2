"""Names and default pose of the CBF-controlled upper-body joints.

Kept free of JAX so that nodes which only need the names (for example
workspace_cmd_vel_node) do not pay for loading it. jax_kinematics re-exports
both constants; this is their only definition.
"""

import numpy as np

# CBF-controlled joint names (for ROS2 message parsing), in MJLab upper-body
# command order with wrists omitted.
CONTROLLED_JOINTS = [
    'waist_yaw_joint',
    'waist_roll_joint',
    'waist_pitch_joint',
    'left_shoulder_pitch_joint',
    'left_shoulder_roll_joint',
    'left_shoulder_yaw_joint',
    'left_elbow_joint',
    'right_shoulder_pitch_joint',
    'right_shoulder_roll_joint',
    'right_shoulder_yaw_joint',
    'right_elbow_joint',
]

CONTROLLED_JOINT_DEFAULTS = np.array([
    0.0,   # waist_yaw
    0.0,   # waist_roll
    0.0,   # waist_pitch
    0.35,  # left_shoulder_pitch
    0.18,  # left_shoulder_roll
    0.0,   # left_shoulder_yaw
    0.87,  # left_elbow
    0.35,  # right_shoulder_pitch
    -0.18, # right_shoulder_roll
    0.0,   # right_shoulder_yaw
    0.87,  # right_elbow
], dtype=np.float64)
