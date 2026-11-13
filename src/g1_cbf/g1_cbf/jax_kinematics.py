"""Pure JAX forward kinematics for G1 upper body collision capsules.

Hardcodes the kinematic chain from the 29-DOF URDF, using the 11
CBF-controlled non-wrist upper-body joints. All functions are JIT-compatible
(pure jnp, no side effects). Wrist joints are fixed at zero (neutral), while
leg joints are supplied from /joint_states for collision geometry.

Joint index mapping for q (11,):
  0: waist_yaw
  1: waist_roll
  2: waist_pitch
  3: left_shoulder_pitch
  4: left_shoulder_roll
  5: left_shoulder_yaw
  6: left_elbow
  7: right_shoulder_pitch
  8: right_shoulder_roll
  9: right_shoulder_yaw
 10: right_elbow
"""

import numpy as np
import jax
import jax.numpy as jnp

from g1_cbf.joints import CONTROLLED_JOINT_DEFAULTS, CONTROLLED_JOINTS

# ---------------------------------------------------------------------------
# Rotation / transform helpers
# ---------------------------------------------------------------------------

def rot_x(theta):
    c, s = jnp.cos(theta), jnp.sin(theta)
    return jnp.array([
        [1.0, 0.0, 0.0],
        [0.0,  c,  -s ],
        [0.0,  s,   c ],
    ])


def rot_y(theta):
    c, s = jnp.cos(theta), jnp.sin(theta)
    return jnp.array([
        [ c,  0.0,  s ],
        [0.0, 1.0, 0.0],
        [-s,  0.0,  c ],
    ])


def rot_z(theta):
    c, s = jnp.cos(theta), jnp.sin(theta)
    return jnp.array([
        [ c,  -s,  0.0],
        [ s,   c,  0.0],
        [0.0, 0.0, 1.0],
    ])


def _rpy_to_rot(roll, pitch, yaw):
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def _make_T(R, t):
    """Build 4x4 homogeneous transform from 3x3 rotation + (3,) translation."""
    T = jnp.eye(4)
    T = T.at[:3, :3].set(R)
    T = T.at[:3, 3].set(jnp.asarray(t))
    return T


def _joint_T_x(origin_T, theta):
    """Apply a revolute joint about X: origin_T @ rot_x(theta)."""
    R = rot_x(theta)
    T = jnp.eye(4).at[:3, :3].set(R)
    return origin_T @ T


def _joint_T_y(origin_T, theta):
    R = rot_y(theta)
    T = jnp.eye(4).at[:3, :3].set(R)
    return origin_T @ T


def _joint_T_z(origin_T, theta):
    R = rot_z(theta)
    T = jnp.eye(4).at[:3, :3].set(R)
    return origin_T @ T


# ---------------------------------------------------------------------------
# Pre-computed constant transforms from URDF (computed once at import time)
# ---------------------------------------------------------------------------

_I3 = np.eye(3)
_pi = np.pi

def _np_rpy(r, p, y):
    """Numpy RPY → rotation at module load time."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_euler('xyz', [r, p, y]).as_matrix()

def _np_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T

# --- Upper body chain ---

# Collider orientation helper: capsule endpoints are generated along each
# body transform's local Z axis, so this aligns local Z with the arm's +X axis.
_R_CAPSULE_Z_TO_ARM_X = np.array([
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0],
])

# pelvis → waist_yaw_joint (q[0], axis=Z)
# origin: xyz="0 0 0" rpy="0 0 0"
_T_PELVIS_TO_WAIST_YAW = jnp.array(_np_T(_I3, [0.0, 0.0, 0.0]))

# waist_yaw_link → waist_roll_joint (q[1], axis=X)
# origin: xyz="-0.0039635 0 0.035" rpy="0 0 0"
_T_WAIST_YAW_TO_ROLL = jnp.array(_np_T(_I3, [-0.0039635, 0.0, 0.035]))

# waist_roll_link → waist_pitch_joint (q[2], axis=Y)
# origin: xyz="0 0 0.019" rpy="0 0 0"
_T_ROLL_TO_PITCH = jnp.array(_np_T(_I3, [0.0, 0.0, 0.019]))

# torso_link → left_shoulder_pitch_joint (q[3], axis=Y)
# origin: xyz="0.0039563 0.10022 0.23778" rpy="0.27931 5.49E-05 -0.00019159"
_T_TORSO_TO_L_PITCH = jnp.array(_np_T(
    _np_rpy(0.27931, 5.49e-05, -0.00019159),
    [0.0039563, 0.10022, 0.23778],
))

# left_shoulder_pitch_link → left_shoulder_roll_joint (q[4], axis=X)
# origin: xyz="0 0.038 -0.013831" rpy="-0.27925 0 0"
_T_L_PITCH_TO_L_ROLL = jnp.array(_np_T(
    _np_rpy(-0.27925, 0.0, 0.0),
    [0.0, 0.038, -0.013831],
))

# left_shoulder_roll_link → left_shoulder_yaw_joint (q[5], axis=Z)
# origin: xyz="0 0.00624 -0.1032"
_T_L_ROLL_TO_L_YAW = jnp.array(_np_T(_I3, [0.0, 0.00624, -0.1032]))

# left_shoulder_yaw_link → left_elbow_joint (q[6], axis=Y)
# origin: xyz="0.015783 0 -0.080518"
_T_L_YAW_TO_L_ELBOW = jnp.array(_np_T(_I3, [0.015783, 0.0, -0.080518]))

# left_elbow_link → neutral wrist chain → L_hand_base_link
# Wrist joints are not controlled by the CBF, so their joint rotations are
# fixed at zero. Origins are from g1_29_inspire.urdf.
_T_L_ELBOW_TO_WRIST_ROLL = jnp.array(
    _np_T(_I3, [0.100, 0.00188791, -0.010])
)
_T_L_WRIST_ROLL_TO_PITCH = jnp.array(_np_T(_I3, [0.038, 0.0, 0.0]))
_T_L_WRIST_PITCH_TO_YAW = jnp.array(_np_T(_I3, [0.046, 0.0, 0.0]))
_T_L_WRIST_YAW_TO_HAND_BASE = jnp.array(_np_T(
    _R_CAPSULE_Z_TO_ARM_X,
    [0.15, 0.0, 0.0],
))

# torso_link → right_shoulder_pitch_joint (q[7], axis=Y)
# origin: xyz="0.0039563 -0.10021 0.23778" rpy="-0.27931 5.49E-05 0.00019159"
_T_TORSO_TO_R_PITCH = jnp.array(_np_T(
    _np_rpy(-0.27931, 5.49e-05, 0.00019159),
    [0.0039563, -0.10021, 0.23778],
))

# right_shoulder_pitch_link → right_shoulder_roll_joint (q[8], axis=X)
# origin: xyz="0 -0.038 -0.013831" rpy="0.27925 0 0"
_T_R_PITCH_TO_R_ROLL = jnp.array(_np_T(
    _np_rpy(0.27925, 0.0, 0.0),
    [0.0, -0.038, -0.013831],
))

# right_shoulder_roll_link → right_shoulder_yaw_joint (q[9], axis=Z)
# origin: xyz="0 -0.00624 -0.1032"
_T_R_ROLL_TO_R_YAW = jnp.array(_np_T(_I3, [0.0, -0.00624, -0.1032]))

# right_shoulder_yaw_link → right_elbow_joint (q[10], axis=Y)
# origin: xyz="0.015783 0 -0.080518"
_T_R_YAW_TO_R_ELBOW = jnp.array(_np_T(_I3, [0.015783, 0.0, -0.080518]))

# right_elbow_link → neutral wrist chain → R_hand_base_link
_T_R_ELBOW_TO_WRIST_ROLL = jnp.array(
    _np_T(_I3, [0.100, -0.00188791, -0.010])
)
_T_R_WRIST_ROLL_TO_PITCH = jnp.array(_np_T(_I3, [0.038, 0.0, 0.0]))
_T_R_WRIST_PITCH_TO_YAW = jnp.array(_np_T(_I3, [0.046, 0.0, 0.0]))
_T_R_WRIST_YAW_TO_HAND_BASE = jnp.array(_np_T(
    _R_CAPSULE_Z_TO_ARM_X,
    [0.15, 0.0, 0.0],
))

# --- Leg chain joint origins ---
# q_legs[0..5] = L_hip_pitch, L_hip_roll, L_hip_yaw,
#                R_hip_pitch, R_hip_roll, R_hip_yaw

# pelvis → left_hip_pitch_joint (q_legs[0], axis=Y)
_T_PELVIS_TO_L_HIP_PITCH = jnp.array(_np_T(_I3, [0.0, 0.064452, -0.1027]))
# left_hip_pitch_link → left_hip_roll_joint (q_legs[1], axis=X)
_T_L_HIP_PITCH_TO_ROLL = jnp.array(_np_T(
    _np_rpy(0.0, -0.1749, 0.0), [0.0, 0.052, -0.030465],
))
# left_hip_roll_link → left_hip_yaw_joint (q_legs[2], axis=Z)
_T_L_HIP_ROLL_TO_YAW = jnp.array(_np_T(_I3, [0.025001, 0.0, -0.12412]))

# pelvis → right_hip_pitch_joint (q_legs[3], axis=Y)
_T_PELVIS_TO_R_HIP_PITCH = jnp.array(_np_T(_I3, [0.0, -0.064452, -0.1027]))
# right_hip_pitch_link → right_hip_roll_joint (q_legs[4], axis=X)
_T_R_HIP_PITCH_TO_ROLL = jnp.array(_np_T(
    _np_rpy(0.0, -0.1749, 0.0), [0.0, -0.052, -0.030465],
))
# right_hip_roll_link → right_hip_yaw_joint (q_legs[5], axis=Z)
_T_R_HIP_ROLL_TO_YAW = jnp.array(_np_T(_I3, [0.025001, 0.0, -0.12412]))

# --- Collision body offsets ---

def _np_offset_T(R, t):
    return _np_T(R, t)

_OFFSET_TORSO = jnp.array(_np_offset_T(_I3, [0.0, 0.0, 0.16]))
_OFFSET_L_ARM = jnp.array(_np_offset_T(
    _np_rpy(0.0, _pi / 2, 0.0) @ _np_rpy(0.0, 0.0, _pi / 4),
    [0.15, 0.001, -0.005],
))
_OFFSET_R_ARM = jnp.array(_np_offset_T(
    _np_rpy(0.0, _pi / 2, 0.0) @ _np_rpy(0.0, 0.0, _pi / 4),
    [0.15, -0.001, -0.005],
))
_OFFSET_L_SHOULDER = jnp.array(_np_offset_T(_I3, [0.0, 0.0, -0.09]))
_OFFSET_R_SHOULDER = jnp.array(_np_offset_T(_I3, [0.0, 0.0, -0.09]))
_OFFSET_L_THIGH = jnp.array(_np_offset_T(_I3, [0.0, 0.0, 0.03]))
_OFFSET_R_THIGH = jnp.array(_np_offset_T(_I3, [0.0, 0.0, 0.03]))

# Body ordering (fixed, matches array indices)
BODY_NAMES = [
    'torso', 'left_arm', 'right_arm',
    'left_shoulder', 'right_shoulder',
    'left_thigh', 'right_thigh',
    'left_hand', 'right_hand',
]
N_BODIES = len(BODY_NAMES)
BODY_INDEX = {name: i for i, name in enumerate(BODY_NAMES)}
HEAD_COLLIDER_BODY_INDEX = BODY_INDEX['torso']

# (half_length, radius) per body
HALF_LENGTHS = jnp.array([
    0.33, 0.20, 0.20, 0.145, 0.145, 0.15, 0.15, 0.16, 0.16,
])
RADII = jnp.array([
    0.1, 0.05, 0.05, 0.05, 0.05, 0.065, 0.065, 0.1, 0.1,
])

# Collision pairs as index tuples
COLLISION_PAIRS = [
    ('left_arm', 'right_arm'),
    ('left_arm', 'torso'),
    ('right_arm', 'torso'),
    ('left_arm', 'left_thigh'),
    ('left_arm', 'right_thigh'),
    ('right_arm', 'left_thigh'),
    ('right_arm', 'right_thigh'),
    ('left_shoulder', 'right_arm'),
    ('right_shoulder', 'left_arm'),
    ('left_hand', 'torso'),
    ('left_hand', 'left_thigh'),
    ('left_hand', 'right_thigh'),
    ('left_hand', 'right_arm'),
    ('left_hand', 'left_shoulder'),
    ('left_hand', 'right_shoulder'),
    ('right_hand', 'torso'),
    ('right_hand', 'left_thigh'),
    ('right_hand', 'right_thigh'),
    ('right_hand', 'left_arm'),
    ('right_hand', 'left_shoulder'),
    ('right_hand', 'right_shoulder'),
]
COLLISION_PAIR_INDICES = [
    (BODY_INDEX[a], BODY_INDEX[b]) for a, b in COLLISION_PAIRS
]
N_SELF_PAIRS = len(COLLISION_PAIR_INDICES)

# CONTROLLED_JOINTS (the CBF-controlled joint names) and
# CONTROLLED_JOINT_DEFAULTS are defined in g1_cbf.joints, which does not load
# JAX, and imported at the top of this file.
N_CONTROLLED_JOINTS = len(CONTROLLED_JOINTS)

# Joint limits (rad) of the controlled joints, from the URDF.
_CONTROLLED_JOINT_LIMITS = {
    'waist_yaw_joint': (-2.618, 2.618),
    'waist_roll_joint': (-0.52, 0.52),
    'waist_pitch_joint': (-0.52, 0.52),
    'left_shoulder_pitch_joint': (-3.0892, 2.6704),
    'left_shoulder_roll_joint': (-1.5882, 2.2515),
    'left_shoulder_yaw_joint': (-2.618, 2.618),
    'left_elbow_joint': (-1.0472, 2.0944),
    'right_shoulder_pitch_joint': (-3.0892, 2.6704),
    'right_shoulder_roll_joint': (-2.2515, 1.5882),
    'right_shoulder_yaw_joint': (-2.618, 2.618),
    'right_elbow_joint': (-1.0472, 2.0944),
}
# Range of the upper-body commands the policy was trained on: 80% of the
# joint limits (MJLab UPPER_BODY_JOINT_RANGES). Targets outside it are out of
# distribution for the policy and can push a joint into its mechanical stop.
CONTROLLED_JOINT_TARGET_LIMITS = np.array(
    [
        [0.8 * low, 0.8 * high]
        for low, high in (
            _CONTROLLED_JOINT_LIMITS[name] for name in CONTROLLED_JOINTS
        )
    ],
    dtype=np.float64,
)

# Leg joint names (for extracting from /joint_states)
LEG_JOINTS = [
    'left_hip_pitch_joint',
    'left_hip_roll_joint',
    'left_hip_yaw_joint',
    'right_hip_pitch_joint',
    'right_hip_roll_joint',
    'right_hip_yaw_joint',
]
N_LEG_JOINTS = len(LEG_JOINTS)

# Maximum human capsules (for fixed-size arrays). One human is 11 capsules
# (g1_human: 9 bodies + 2 shins; zedx human_mapping: 9 body + 2 hand
# capsules), so this is room for 100 humans. The upper-body QP holds only the
# nearest external_max_active_pairs robot-human pairs, but the broadphase
# that picks them ranks every slot, padded or not, so its cost grows with
# this cap rather than with the number of humans present.
N_HUMAN_CAPSULES = 1100


# ---------------------------------------------------------------------------
# Forward kinematics
# ---------------------------------------------------------------------------

# Joint frames whose origins joint_origins returns, in this order. The
# shoulder is the shoulder-roll joint: from there the upper arm is a rigid
# vector that turns with shoulder pitch and roll, which the shoulder-pitch
# origin (38 mm further in, on the tilted pitch axis) is not. The wrist is
# the wrist-roll joint and the hip the hip-pitch joint.
JOINT_ORIGIN_NAMES = (
    'left_shoulder', 'left_elbow', 'left_wrist',
    'right_shoulder', 'right_elbow', 'right_wrist',
    'left_hip', 'right_hip',
)

# Height above the pelvis origin of the point the torso leans about: midway
# between the waist roll and waist pitch joints.
WAIST_BEND_HEIGHT = float(
    _T_WAIST_YAW_TO_ROLL[2, 3] + 0.5 * _T_ROLL_TO_PITCH[2, 3]
)


def _fk_chain(q, q_legs):
    """Walk the kinematic chain once.

    Returns the collision body transforms of fk_body_transforms and the
    joint origins of joint_origins.
    """
    # Waist chain: pelvis → waist_yaw(q0) → waist_roll(q1) → waist_pitch(q2) → torso
    T = _T_PELVIS_TO_WAIST_YAW  # waist_yaw origin (identity)
    T = _joint_T_z(T, q[0])     # waist_yaw
    T = T @ _T_WAIST_YAW_TO_ROLL
    T = _joint_T_x(T, q[1])     # waist_roll
    T = T @ _T_ROLL_TO_PITCH
    T_torso_frame = _joint_T_y(T, q[2])  # waist_pitch → torso_link
    T_torso = T_torso_frame @ _OFFSET_TORSO

    # Left arm chain: torso → L_shoulder_pitch(q3) → L_shoulder_roll(q4) → L_shoulder_yaw(q5) → L_elbow(q6)
    T = T_torso_frame @ _T_TORSO_TO_L_PITCH
    T = _joint_T_y(T, q[3])     # left_shoulder_pitch
    T = T @ _T_L_PITCH_TO_L_ROLL
    T_l_shoulder_frame = _joint_T_x(T, q[4])  # left_shoulder_roll → left_shoulder_roll_link
    T_l_shoulder = T_l_shoulder_frame @ _OFFSET_L_SHOULDER

    T = T_l_shoulder_frame @ _T_L_ROLL_TO_L_YAW
    T = _joint_T_z(T, q[5])     # left_shoulder_yaw
    T = T @ _T_L_YAW_TO_L_ELBOW
    T_l_elbow_frame = _joint_T_y(T, q[6])  # left_elbow → left_elbow_link
    T_l_arm = T_l_elbow_frame @ _OFFSET_L_ARM
    T = T_l_elbow_frame @ _T_L_ELBOW_TO_WRIST_ROLL
    p_l_wrist = T[:3, 3]
    # left wrist roll/pitch/yaw are fixed at neutral for CBF geometry.
    T = T @ _T_L_WRIST_ROLL_TO_PITCH
    T = T @ _T_L_WRIST_PITCH_TO_YAW
    T_l_hand = T @ _T_L_WRIST_YAW_TO_HAND_BASE

    # Right arm chain: torso → R_shoulder_pitch(q7) → R_shoulder_roll(q8) → R_shoulder_yaw(q9) → R_elbow(q10)
    T = T_torso_frame @ _T_TORSO_TO_R_PITCH
    T = _joint_T_y(T, q[7])     # right_shoulder_pitch
    T = T @ _T_R_PITCH_TO_R_ROLL
    T_r_shoulder_frame = _joint_T_x(T, q[8])  # right_shoulder_roll → right_shoulder_roll_link
    T_r_shoulder = T_r_shoulder_frame @ _OFFSET_R_SHOULDER

    T = T_r_shoulder_frame @ _T_R_ROLL_TO_R_YAW
    T = _joint_T_z(T, q[9])     # right_shoulder_yaw
    T = T @ _T_R_YAW_TO_R_ELBOW
    T_r_elbow_frame = _joint_T_y(T, q[10])  # right_elbow → right_elbow_link
    T_r_arm = T_r_elbow_frame @ _OFFSET_R_ARM
    T = T_r_elbow_frame @ _T_R_ELBOW_TO_WRIST_ROLL
    p_r_wrist = T[:3, 3]
    # right wrist roll/pitch/yaw are fixed at neutral for CBF geometry.
    T = T @ _T_R_WRIST_ROLL_TO_PITCH
    T = T @ _T_R_WRIST_PITCH_TO_YAW
    T_r_hand = T @ _T_R_WRIST_YAW_TO_HAND_BASE

    # Left leg: pelvis → hip_pitch(q_legs[0]) → hip_roll(q_legs[1]) → hip_yaw(q_legs[2])
    T = _T_PELVIS_TO_L_HIP_PITCH
    T = _joint_T_y(T, q_legs[0])
    T = T @ _T_L_HIP_PITCH_TO_ROLL
    T = _joint_T_x(T, q_legs[1])
    T = T @ _T_L_HIP_ROLL_TO_YAW
    T_l_hip_yaw = _joint_T_z(T, q_legs[2])
    T_l_thigh = T_l_hip_yaw @ _OFFSET_L_THIGH

    # Right leg: pelvis → hip_pitch(q_legs[3]) → hip_roll(q_legs[4]) → hip_yaw(q_legs[5])
    T = _T_PELVIS_TO_R_HIP_PITCH
    T = _joint_T_y(T, q_legs[3])
    T = T @ _T_R_HIP_PITCH_TO_ROLL
    T = _joint_T_x(T, q_legs[4])
    T = T @ _T_R_HIP_ROLL_TO_YAW
    T_r_hip_yaw = _joint_T_z(T, q_legs[5])
    T_r_thigh = T_r_hip_yaw @ _OFFSET_R_THIGH

    bodies = (
        T_torso, T_l_arm, T_r_arm, T_l_shoulder, T_r_shoulder,
        T_l_thigh, T_r_thigh, T_l_hand, T_r_hand,
    )
    origins = (
        T_l_shoulder_frame[:3, 3], T_l_elbow_frame[:3, 3], p_l_wrist,
        T_r_shoulder_frame[:3, 3], T_r_elbow_frame[:3, 3], p_r_wrist,
        _T_PELVIS_TO_L_HIP_PITCH[:3, 3], _T_PELVIS_TO_R_HIP_PITCH[:3, 3],
    )
    return bodies, origins


def fk_body_transforms(q, q_legs):
    """Compute 4x4 world-frame transforms for each collision body's offset frame.

    Args:
        q: (11,) controlled joint positions.
        q_legs: (6,) leg joint positions [L_hip_pitch, L_hip_roll,
                L_hip_yaw, R_hip_pitch, R_hip_roll, R_hip_yaw].

    Returns:
        Tuple of transforms (4x4 each), ordered per BODY_NAMES.
    """
    return _fk_chain(q, q_legs)[0]


def joint_origins(q, q_legs=None):
    """Joint origins in the pelvis frame, for building a skeleton.

    Args:
        q: (11,) controlled joint positions.
        q_legs: (6,) leg joint positions, or None for zeros (neutral).

    Returns:
        (8, 3) positions, ordered per JOINT_ORIGIN_NAMES.
    """
    if q_legs is None:
        q_legs = jnp.zeros(N_LEG_JOINTS)
    return jnp.stack(_fk_chain(q, q_legs)[1])


def capsule_endpoints_all(q, q_legs=None):
    """Compute all capsule endpoints in the pelvis frame.

    Args:
        q: (11,) controlled joint positions.
        q_legs: (6,) leg joint positions, or None for zeros (neutral).

    Returns:
        a_all: (N_BODIES, 3) — endpoint a for each capsule.
        b_all: (N_BODIES, 3) — endpoint b for each capsule.
    """
    if q_legs is None:
        q_legs = jnp.zeros(N_LEG_JOINTS)
    transforms = fk_body_transforms(q, q_legs)

    a_list = []
    b_list = []
    for i, T in enumerate(transforms):
        center = T[:3, 3]
        z_axis = T[:3, 2]
        seg_half = HALF_LENGTHS[i] - RADII[i]
        a_list.append(center + seg_half * z_axis)
        b_list.append(center - seg_half * z_axis)

    return jnp.stack(a_list), jnp.stack(b_list)


def _joints_np_to_jnp(q_np, q_legs_np):
    q_legs_np = np.zeros(N_LEG_JOINTS) if q_legs_np is None else q_legs_np
    return (
        jnp.asarray(q_np, dtype=jnp.float64),
        jnp.asarray(q_legs_np, dtype=jnp.float64),
    )


# Run eagerly, the FK is dozens of separate JAX ops, about 14 ms per call on
# this CPU; compiled, it takes about 0.04 ms. The numpy wrappers below are
# called every tick by several nodes.
_capsule_endpoints_jit = jax.jit(capsule_endpoints_all)


def capsule_endpoints_np(q_np, q_legs_np=None):
    """Numpy wrapper of capsule_endpoints_all, compiled on first use.

    Args:
        q_np: (11,) numpy array of controlled joint positions.
        q_legs_np: (6,) numpy array of leg joint positions, or None for zeros.

    Returns:
        a_all: (N_BODIES, 3) numpy
        b_all: (N_BODIES, 3) numpy
        radii: (N_BODIES,) numpy
    """
    a, b = _capsule_endpoints_jit(*_joints_np_to_jnp(q_np, q_legs_np))
    return np.asarray(a), np.asarray(b), np.asarray(RADII)


def head_sphere_center(q, q_legs=None):
    """Return the head collider center in the pelvis frame."""
    a_all, _ = capsule_endpoints_all(q, q_legs)
    return a_all[HEAD_COLLIDER_BODY_INDEX]


_head_sphere_center_jit = jax.jit(head_sphere_center)


def head_sphere_center_np(q_np, q_legs_np=None):
    """Numpy wrapper for the head collider center, compiled on first use."""
    return np.asarray(
        _head_sphere_center_jit(*_joints_np_to_jnp(q_np, q_legs_np))
    )


# ---------------------------------------------------------------------------
# Sphere decomposition helpers
# ---------------------------------------------------------------------------

def compute_sphere_counts(interpolation_level=0):
    """Return n_spheres per body as a Python list (constant for JIT tracing).

    Args:
        interpolation_level: extra spheres inserted between each adjacent base pair.

    Returns:
        List of int, length N_BODIES.
    """
    hl = np.asarray(HALF_LENGTHS)
    r = np.asarray(RADII)
    counts = []
    for i in range(N_BODIES):
        L = 2.0 * float(hl[i])
        R = float(r[i])
        n_base = max(1, round(L / (2.0 * R)))
        n_total = n_base + max(0, n_base - 1) * interpolation_level
        counts.append(n_total)
    return counts


def compute_human_sphere_counts(human_half_lengths, human_radii, interpolation_level=0):
    """Per-capsule sphere counts for human capsules.

    Args:
        human_half_lengths: list of float, half-length per human capsule.
        human_radii: list of float, radius per human capsule.
        interpolation_level: extra spheres between each adjacent base pair.

    Returns:
        List of int, one per human capsule.
    """
    counts = []
    for hl, r in zip(human_half_lengths, human_radii):
        L = 2.0 * hl
        n_base = max(1, round(L / (2.0 * r)))
        n_total = n_base + max(0, n_base - 1) * interpolation_level
        counts.append(n_total)
    return counts


def sphere_centers(a, b, n):
    """Interpolate n sphere centers between capsule endpoints.

    Args:
        a: (3,) endpoint a (jnp).
        b: (3,) endpoint b (jnp).
        n: int, number of spheres (Python constant).

    Returns:
        (n, 3) jnp array of sphere centers.
    """
    if n == 1:
        return jnp.array([(a + b) / 2.0])
    t = jnp.linspace(0.0, 1.0, n)
    return (1.0 - t[:, None]) * b[None, :] + t[:, None] * a[None, :]
