"""Simulated ZED body-tracking skeletons (BODY_18) of the simulated humans.

The simulated humans publish what the ZED fusion node would publish for
them, a zed_msgs/ObjectsStamped, so zedx_driver_ros2's human_mapping selects
and retargets them like tracked people. The keypoints are joint origins of
the same G1 kinematics the capsules come from; knees and ankles are the ends
of the thigh and shin capsules of g1_human.human_body.

The hip keypoints are the exception. human_mapping reads the torso lean from
the line between the hip midpoint and the shoulders, and the G1 bends at its
waist joints, 0.15 m above its hip joints, so with the hips at the hip joints
a waist roll or pitch would come back at 0.65 or 0.6 of its size and leak
0.34 or 0.4 of it into the shoulder angles. The hip keypoints therefore keep the
hip joints' x and y, which give human_mapping the position and the heading,
but sit at the height of the waist joints (WAIST_BEND_HEIGHT), above the
tops of the thigh capsules.

Retargeted by human_mapping, the simulated human's waist, shoulder pitch,
roll and yaw and elbow then come back with a gain within 5% of 1 around
CONTROLLED_JOINT_DEFAULTS. Two limits come from the retargeting itself:

- Shoulder roll beyond about 1.2 rad: the upper arm is within 20 deg of the
  shoulder line, where the shoulder pitch is undefined and human_mapping
  holds the pitch it last estimated. Just below, the pitch target is up to
  0.1 rad off.
- Elbow beyond ELBOW_STRAIGHT: human_mapping's elbow is the unsigned angle
  between the upper arm and the forearm, and the G1's elbow joint goes
  0.29 rad past the straight arm, where that angle grows again. Above about
  1.03 rad the arm is within 20 deg of straight and human_mapping holds the
  shoulder yaw it last estimated.
"""

import jax
import jax.numpy as jnp
import numpy as np
from zed_msgs.msg import Object, ObjectsStamped

from g1_cbf.jax_kinematics import (
    BODY_NAMES,
    HALF_LENGTHS,
    N_LEG_JOINTS,
    RADII,
    WAIST_BEND_HEIGHT,
    capsule_endpoints_all,
    joint_origins,
)
from g1_human.human_body import (
    SHIN_HALF_LENGTH,
    SHIN_RADIUS,
    STANDING_KNEE_ANGLE,
    THIGH_SCALE,
)

# zed_msgs Object.body_format and tracking_state: sl::BODY_FORMAT::BODY_18
# and sl::OBJECT_TRACKING_STATE::OK.
BODY_18 = 0
TRACKING_STATE_OK = 1

# sl::BODY_18_PARTS. Left is the human's own left, +y of its pelvis frame.
BODY_18_NAMES = (
    'nose', 'neck',
    'right_shoulder', 'right_elbow', 'right_wrist',
    'left_shoulder', 'left_elbow', 'left_wrist',
    'right_hip', 'right_knee', 'right_ankle',
    'left_hip', 'left_knee', 'left_ankle',
    'right_eye', 'left_eye', 'right_ear', 'left_ear',
)
NUM_KEYPOINTS = len(BODY_18_NAMES)
# Skeleton3D always carries 70 slots; a BODY_18 skeleton fills the first 18.
NUM_KEYPOINT_SLOTS = 70

# G1 elbow angle [rad] at which the shoulder, elbow and wrist keypoints are
# closest to a line. human_control_gui stops its elbow sliders just below it.
ELBOW_STRAIGHT = 1.385

_THIGHS = jnp.array(
    [BODY_NAMES.index('left_thigh'), BODY_NAMES.index('right_thigh')]
)


def _knees_and_ankles(a_body, b_body, knee_angles, radius_scale):
    """Lower ends of the thigh and shin capsules, (2, 3) each, left first.

    The same construction as human_body.human_capsules, in JAX.
    """
    top = a_body[_THIGHS]
    bottom = b_body[_THIGHS]
    up = (top - bottom) / jnp.linalg.norm(top - bottom, axis=-1, keepdims=True)
    thigh_seg_half = jnp.maximum(
        0.0, THIGH_SCALE * HALF_LENGTHS[_THIGHS] - radius_scale * RADII[_THIGHS],
    )
    knees = 0.5 * (top + bottom) - thigh_seg_half[:, None] * up

    shin_length = 2.0 * jnp.maximum(
        0.0, SHIN_HALF_LENGTH - radius_scale * SHIN_RADIUS,
    )
    c = jnp.cos(knee_angles)
    s = jnp.sin(knee_angles)
    # The thigh direction turned backward by the knee angle about pelvis y.
    shin_up = jnp.stack([
        up[:, 0] * c + up[:, 2] * s,
        up[:, 1],
        up[:, 2] * c - up[:, 0] * s,
    ], axis=-1)
    return knees, knees - shin_length * shin_up


def body18_keypoints(q, q_legs, knee_angles, radius_scale=1.0):
    """BODY_18 keypoints of a simulated human in its pelvis frame.

    Args:
        q: (11,) controlled joint positions.
        q_legs: (6,) leg joint positions, as for capsule_endpoints_all.
        knee_angles: (2,) left and right knee flexion [rad].
        radius_scale: the human_radius_scale of the capsules; the thigh and
            shin segments shorten as their caps grow.

    Returns:
        (18, 3) in the order of BODY_18_NAMES. The neck is the midpoint of
        the shoulders, and the hips are at the height of the waist joints
        (see the module docstring). Nose, eyes and ears are NaN, the ZED
        SDK's mark for a keypoint it did not detect.
    """
    (
        left_shoulder, left_elbow, left_wrist,
        right_shoulder, right_elbow, right_wrist,
        left_hip, right_hip,
    ) = joint_origins(q, q_legs)
    a_body, b_body = capsule_endpoints_all(q, q_legs)
    knees, ankles = _knees_and_ankles(
        a_body, b_body, jnp.asarray(knee_angles), radius_scale,
    )
    raised = jnp.array([1.0, 1.0, 0.0])
    waist = jnp.array([0.0, 0.0, WAIST_BEND_HEIGHT])
    left_hip = left_hip * raised + waist
    right_hip = right_hip * raised + waist
    missing = jnp.full(3, jnp.nan)
    return jnp.stack([
        missing,
        0.5 * (left_shoulder + right_shoulder),
        right_shoulder, right_elbow, right_wrist,
        left_shoulder, left_elbow, left_wrist,
        right_hip, knees[1], ankles[1],
        left_hip, knees[0], ankles[0],
        missing, missing, missing, missing,
    ])


_body18_jit = jax.jit(body18_keypoints)
_body18_batch_jit = jax.jit(
    jax.vmap(body18_keypoints, in_axes=(0, 0, 0, None))
)


def _float64(*arrays):
    # NumPy arrays go into the compiled call as they are; converting each
    # with jnp.asarray first costs about 0.07 ms per array.
    return [np.asarray(array, dtype=np.float64) for array in arrays]


def body18_keypoints_np(q, q_legs=None, knee_angles=None, radius_scale=1.0):
    """NumPy wrapper of body18_keypoints, compiled on first use.

    q_legs defaults to zeros and knee_angles to the standing knee angle, the
    pose g1_human_node gives its human.
    """
    if q_legs is None:
        q_legs = np.zeros(N_LEG_JOINTS)
    if knee_angles is None:
        knee_angles = (STANDING_KNEE_ANGLE, STANDING_KNEE_ANGLE)
    return np.asarray(_body18_jit(
        *_float64(q, q_legs, knee_angles), float(radius_scale),
    ))


def body18_keypoints_batch_np(q, q_legs, knee_angles, radius_scale=1.0):
    """Keypoints of N humans in one compiled call: (N, 18, 3).

    Args are (N, 11), (N, 6) and (N, 2). The call compiles once per N.
    """
    return np.asarray(_body18_batch_jit(
        *_float64(q, q_legs, knee_angles), float(radius_scale),
    ))


class SkeletonMessageBuilder:
    """An ObjectsStamped of a fixed set of simulated humans, refilled per tick.

    Constructing an Object allocates its 70 2D and 70 3D keypoint messages,
    over 0.1 ms per human, so the message is created once and build() only
    rewrites the stamp, the positions and the 18 keypoints of each human.

    build() returns the same message object every time; publish or copy it
    before the next call.
    """

    def __init__(self, human_ids, confidences, frame_id='world'):
        human_ids = [int(human_id) for human_id in human_ids]
        confidences = [float(confidence) for confidence in confidences]
        if len(human_ids) != len(confidences):
            raise ValueError('one confidence is needed per human id')

        self._msg = ObjectsStamped()
        self._msg.header.frame_id = frame_id
        missing = np.full(3, np.nan, dtype=np.float32)
        for human_id, confidence in zip(human_ids, confidences):
            obj = Object()
            # As zedx_driver_ros2's fusion node labels a tracked body.
            obj.label = f'Body_{human_id}'
            obj.label_id = human_id
            obj.confidence = confidence
            obj.tracking_available = True
            obj.tracking_state = TRACKING_STATE_OK
            obj.skeleton_available = True
            obj.body_format = BODY_18
            for keypoint in obj.skeleton_3d.keypoints:
                keypoint.kp = missing
            self._msg.objects.append(obj)

    @property
    def num_humans(self):
        return len(self._msg.objects)

    def build(self, stamp, keypoints_world, pelvis_world):
        """Return the message for this tick.

        Args:
            stamp: builtin_interfaces/Time of the header.
            keypoints_world: (N, 18, 3), or (18, 3) for a single human, in
                the message's frame.
            pelvis_world: (N, 3) or (3,), the Object.position of each human.
        """
        keypoints = np.asarray(keypoints_world, dtype=np.float32).reshape(
            self.num_humans, NUM_KEYPOINTS, 3,
        )
        positions = np.asarray(pelvis_world, dtype=np.float32).reshape(
            self.num_humans, 3,
        )
        self._msg.header.stamp = stamp
        for obj, position, rows in zip(self._msg.objects, positions, keypoints):
            obj.position = position
            # zip stops after the 18 rows; the other 52 slots stay NaN.
            for keypoint, row in zip(obj.skeleton_3d.keypoints, rows):
                keypoint.kp = row
        return self._msg
