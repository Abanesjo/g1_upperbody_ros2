import importlib.util
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from rclpy.serialization import deserialize_message, serialize_message
from rclpy.time import Time
from zed_msgs.msg import ObjectsStamped

from g1_cbf.jax_kinematics import (
    CONTROLLED_JOINT_DEFAULTS,
    CONTROLLED_JOINTS,
    JOINT_ORIGIN_NAMES,
    LEG_JOINTS,
    WAIST_BEND_HEIGHT,
    capsule_endpoints_all,
    capsule_endpoints_np,
    joint_origins,
)
from g1_human.crowd import CrowdSimulator
from g1_human.human_body import (
    HUMAN_CAPSULE_NAMES,
    STANDING_KNEE_ANGLE,
    human_capsules,
)
from g1_human.skeleton import (
    BODY_18,
    BODY_18_NAMES,
    ELBOW_STRAIGHT,
    NUM_KEYPOINT_SLOTS,
    SkeletonMessageBuilder,
    body18_keypoints_batch_np,
    body18_keypoints_np,
)
from g1_human.skeleton_markers import valid_keypoints

_SCRIPTS = Path(__file__).parents[1] / 'scripts'

K = {name: index for index, name in enumerate(BODY_18_NAMES)}
MISSING = [K[name] for name in (
    'nose', 'right_eye', 'left_eye', 'right_ear', 'left_ear',
)]
MEASURED = [index for index in range(18) if index not in MISSING]
STAMP = Time(seconds=12.5).to_msg()


def _load_script(name):
    spec = importlib.util.spec_from_file_location(
        name, _SCRIPTS / f'{name}.py',
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _random_pose(seed):
    rng = np.random.default_rng(seed)
    q = CONTROLLED_JOINT_DEFAULTS + rng.uniform(-0.5, 0.5, 11)
    q_legs = rng.uniform(-0.4, 0.4, len(LEG_JOINTS))
    knee_angles = rng.uniform(0.0, 1.0, 2)
    return q, q_legs, knee_angles


def _keypoint_array(obj):
    return np.array([keypoint.kp for keypoint in obj.skeleton_3d.keypoints])


def _rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# --- keypoints -------------------------------------------------------------

def test_body_18_order():
    # sl::BODY_18_PARTS, the indices human_mapping's canonicalBodyPoints reads.
    assert BODY_18_NAMES == (
        'nose', 'neck', 'right_shoulder', 'right_elbow', 'right_wrist',
        'left_shoulder', 'left_elbow', 'left_wrist', 'right_hip',
        'right_knee', 'right_ankle', 'left_hip', 'left_knee', 'left_ankle',
        'right_eye', 'left_eye', 'right_ear', 'left_ear',
    )


def test_left_side_is_positive_y_and_mirrors_the_right():
    keypoints = body18_keypoints_np(CONTROLLED_JOINT_DEFAULTS)

    assert keypoints.shape == (18, 3)
    for part in ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle'):
        left = keypoints[K[f'left_{part}']]
        right = keypoints[K[f'right_{part}']]
        assert left[1] > 0.05, part
        assert right[1] < -0.05, part
        # The default pose is symmetric.
        np.testing.assert_allclose(left, right * [1.0, -1.0, 1.0], atol=1e-3)


def test_face_keypoints_are_missing_and_the_rest_are_finite():
    keypoints = body18_keypoints_np(*_random_pose(0))

    assert np.isnan(keypoints[MISSING]).all()
    assert np.isfinite(keypoints[MEASURED]).all()


def test_keypoints_are_the_joint_origins_of_the_fk():
    q, q_legs, knee_angles = _random_pose(1)
    origins = dict(zip(JOINT_ORIGIN_NAMES, np.asarray(joint_origins(q, q_legs))))

    keypoints = body18_keypoints_np(q, q_legs, knee_angles)

    for name, origin in origins.items():
        if name.endswith('hip'):
            # The hips keep the hip joints' x and y at the waist's height.
            origin = [origin[0], origin[1], WAIST_BEND_HEIGHT]
        np.testing.assert_allclose(keypoints[K[name]], origin, atol=1e-12)
    np.testing.assert_allclose(
        keypoints[K['neck']],
        0.5 * (origins['left_shoulder'] + origins['right_shoulder']),
        atol=1e-12,
    )


def test_arm_keypoints_lie_on_the_arm_capsules():
    q, q_legs, _ = _random_pose(2)
    a, b, radii = capsule_endpoints_np(q, q_legs)
    origins = dict(zip(JOINT_ORIGIN_NAMES, np.asarray(joint_origins(q, q_legs))))

    def distance_to_capsule_axis(point, body):
        index = HUMAN_CAPSULE_NAMES.index(body)
        axis = b[index] - a[index]
        t = np.clip((point - a[index]) @ axis / (axis @ axis), 0.0, 1.0)
        return np.linalg.norm(point - (a[index] + t * axis)), radii[index]

    for side in ('left', 'right'):
        # The shoulder and elbow joints are inside the upper-arm capsule, the
        # elbow and wrist joints inside the forearm capsule.
        for joint, body in (
            ('shoulder', 'shoulder'), ('elbow', 'shoulder'),
            ('elbow', 'arm'), ('wrist', 'arm'),
        ):
            distance, radius = distance_to_capsule_axis(
                origins[f'{side}_{joint}'], f'{side}_{body}',
            )
            assert distance < radius, (side, joint, body)


def test_hip_midpoint_is_under_the_shoulders():
    keypoints = body18_keypoints_np(CONTROLLED_JOINT_DEFAULTS)
    hip_midpoint = 0.5 * (keypoints[K['left_hip']] + keypoints[K['right_hip']])
    neck = keypoints[K['neck']]

    np.testing.assert_allclose(hip_midpoint[:2], [0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(neck[:2], hip_midpoint[:2], atol=0.02)
    assert 0.2 < neck[2] - hip_midpoint[2] < 0.35


def test_hips_are_at_the_height_the_torso_leans_about():
    # Between the waist roll (0.035 m) and waist pitch (0.054 m) joints.
    assert 0.035 < WAIST_BEND_HEIGHT < 0.054
    for seed in range(3):
        q, q_legs, knee_angles = _random_pose(seed)
        keypoints = body18_keypoints_np(q, q_legs, knee_angles)
        # Fixed in the pelvis, whatever the joints do.
        np.testing.assert_allclose(
            keypoints[[K['left_hip'], K['right_hip']]],
            [[0.0, 0.064452, WAIST_BEND_HEIGHT],
             [0.0, -0.064452, WAIST_BEND_HEIGHT]],
            atol=1e-12,
        )


@pytest.mark.parametrize('radius_scale', [1.0, 1.3])
@pytest.mark.parametrize('seed', [3, 4])
def test_knees_and_ankles_are_the_ends_of_the_leg_capsules(seed, radius_scale):
    q, q_legs, knee_angles = _random_pose(seed)
    a_body, b_body, _ = capsule_endpoints_np(q, q_legs)
    a, b, _, _ = human_capsules(a_body, b_body, knee_angles, radius_scale)

    keypoints = body18_keypoints_np(q, q_legs, knee_angles, radius_scale)

    for side in ('left', 'right'):
        thigh = HUMAN_CAPSULE_NAMES.index(f'{side}_thigh')
        shin = HUMAN_CAPSULE_NAMES.index(f'{side}_shin')
        np.testing.assert_allclose(
            keypoints[K[f'{side}_knee']], b[thigh], atol=1e-12,
        )
        np.testing.assert_allclose(
            keypoints[K[f'{side}_knee']], a[shin], atol=1e-12,
        )
        np.testing.assert_allclose(
            keypoints[K[f'{side}_ankle']], b[shin], atol=1e-12,
        )


def test_default_arguments_are_the_standing_human_of_g1_human_node():
    np.testing.assert_array_equal(
        body18_keypoints_np(CONTROLLED_JOINT_DEFAULTS),
        body18_keypoints_np(
            CONTROLLED_JOINT_DEFAULTS, np.zeros(6),
            (STANDING_KNEE_ANGLE, STANDING_KNEE_ANGLE), 1.0,
        ),
    )


def test_segment_lengths_are_plausible_and_constant_under_joint_motion():
    segments = {
        # name: (keypoints, plausible range [m], allowed change [m])
        'upper_arm': (('shoulder', 'elbow'), (0.15, 0.35), 1e-3),
        'forearm': (('elbow', 'wrist'), (0.08, 0.30), 1e-9),
        # The hip keypoint is above the hip joint, so the thigh's length
        # changes as the leg swings.
        'thigh': (('hip', 'knee'), (0.30, 0.50), 0.05),
        'shin': (('knee', 'ankle'), (0.25, 0.50), 1e-9),
    }
    rng = np.random.default_rng(5)
    lengths = {name: [] for name in segments}
    for _ in range(20):
        q = CONTROLLED_JOINT_DEFAULTS + rng.uniform(-0.8, 0.8, 11)
        # Hip pitch is the joint the crowd's gait moves.
        q_legs = np.zeros(len(LEG_JOINTS))
        q_legs[[0, 3]] = rng.uniform(-0.6, 0.6, 2)
        keypoints = body18_keypoints_np(q, q_legs, rng.uniform(0.0, 1.2, 2))
        for name, ((first, second), _, _) in segments.items():
            lengths[name].append([
                np.linalg.norm(
                    keypoints[K[f'{side}_{first}']]
                    - keypoints[K[f'{side}_{second}']]
                )
                for side in ('left', 'right')
            ])

    for name, (_, (shortest, longest), tolerance) in segments.items():
        values = np.array(lengths[name])
        assert (values > shortest).all() and (values < longest).all(), name
        # The shoulder yaw joint sits 6 mm off the upper arm's axis, so the
        # upper arm changes length by a fraction of a millimetre.
        assert np.ptp(values, axis=0).max() < tolerance, name


def test_batch_matches_single_humans():
    poses = [_random_pose(seed) for seed in range(6, 10)]
    q, q_legs, knee_angles = (np.stack(values) for values in zip(*poses))

    batch = body18_keypoints_batch_np(q, q_legs, knee_angles, 1.2)

    assert batch.shape == (4, 18, 3)
    for index, pose in enumerate(poses):
        np.testing.assert_allclose(
            batch[index], body18_keypoints_np(*pose, 1.2),
            atol=1e-12, equal_nan=True,
        )


# --- retargeting by human_mapping --------------------------------------------

def _unit(vector):
    return vector / np.linalg.norm(vector)


def _human_mapping_angles(keypoints):
    """NumPy mirror of zedx human_mapping's BODY_18 path.

    canonicalBodyPoints (pelvis = hip midpoint), buildTorsoFrame,
    estimateJointAngles and shoulderYaw, without their validity gates.
    Returns the raw angle estimates keyed by G1 joint name.
    """
    point = {name: keypoints[index] for name, index in K.items()}
    pelvis = 0.5 * (point['left_hip'] + point['right_hip'])
    up = _unit(0.5 * (point['left_shoulder'] + point['right_shoulder']) - pelvis)
    right = point['right_shoulder'] - point['left_shoulder']
    right = _unit(right - up * (right @ up))
    forward = _unit(np.cross(up, right))
    to_torso = np.stack([right, forward, up])

    world_up = np.array([0.0, 0.0, 1.0])
    hip_line = _unit((point['right_hip'] - point['left_hip']) * [1.0, 1.0, 0.0])
    shoulder_line = _unit(
        (point['right_shoulder'] - point['left_shoulder']) * [1.0, 1.0, 0.0]
    )
    angles = {
        'waist_yaw_joint': np.arctan2(
            world_up @ np.cross(hip_line, shoulder_line),
            hip_line @ shoulder_line,
        ),
        'waist_roll_joint': np.arctan2(
            -forward @ np.cross(world_up, up), world_up @ up,
        ),
        'waist_pitch_joint': np.arctan2(
            -right @ np.cross(world_up, up), world_up @ up,
        ),
    }
    for side in ('left', 'right'):
        upper = point[f'{side}_elbow'] - point[f'{side}_shoulder']
        forearm = point[f'{side}_wrist'] - point[f'{side}_elbow']
        u = to_torso @ upper
        angles[f'{side}_shoulder_pitch_joint'] = np.arctan2(u[1], -u[2])
        sign = -1.0 if side == 'left' else 1.0
        angles[f'{side}_shoulder_roll_joint'] = np.arctan2(
            sign * u[0], np.hypot(u[1], u[2]),
        )
        angles[f'{side}_elbow_joint'] = np.arccos(
            np.clip(_unit(upper) @ _unit(forearm), -1.0, 1.0)
        )

        upper_n = _unit(upper)
        lower_n = _unit(forearm)
        u_n = to_torso @ upper_n
        zero_bend = (forward * -u_n[2] + up * u_n[1]) / np.hypot(u_n[1], u_n[2])
        zero_bend = _unit(zero_bend - upper_n * (zero_bend @ upper_n))
        bend = _unit(lower_n - upper_n * (lower_n @ upper_n))
        angles[f'{side}_shoulder_yaw_joint'] = np.arctan2(
            -upper_n @ np.cross(zero_bend, bend), zero_bend @ bend,
        )
    return angles


# d(human_mapping estimate) / d(G1 joint). human_mapping.yaml's `signs` are
# these slopes, so a human in the G1's kinematics is retargeted onto itself.
EXPECTED_SLOPE = {
    'waist_yaw_joint': 1.0,
    'waist_roll_joint': -1.0,
    'waist_pitch_joint': 1.0,
    'left_shoulder_pitch_joint': -1.0,
    'left_shoulder_roll_joint': 1.0,
    'left_shoulder_yaw_joint': 1.0,
    'left_elbow_joint': -1.0,
    'right_shoulder_pitch_joint': -1.0,
    'right_shoulder_roll_joint': -1.0,
    'right_shoulder_yaw_joint': 1.0,
    'right_elbow_joint': -1.0,
}


@pytest.mark.parametrize('joint', sorted(EXPECTED_SLOPE))
def test_human_mapping_tracks_the_simulated_joints(joint):
    step = 1e-4
    delta = np.zeros(11)
    delta[CONTROLLED_JOINTS.index(joint)] = step

    def estimates(q):
        return _human_mapping_angles(body18_keypoints_np(q))

    above = estimates(CONTROLLED_JOINT_DEFAULTS + delta)
    below = estimates(CONTROLLED_JOINT_DEFAULTS - delta)
    slope = {
        name: (above[name] - below[name]) / (2.0 * step) for name in above
    }

    assert slope[joint] == pytest.approx(EXPECTED_SLOPE[joint], abs=0.05)
    # Nothing else moves, apart from the joints of the same arm.
    arm = joint.split('_')[0] if not joint.startswith('waist') else None
    for name, value in slope.items():
        if name != joint and not (arm and name.startswith(arm)):
            assert abs(value) < 0.06, name


def _retargeted(q):
    """q_home + signs * (estimate - neutral estimate), which human_mapping
    publishes after its neutral calibration, as a dict by joint name."""
    neutral = _human_mapping_angles(
        body18_keypoints_np(CONTROLLED_JOINT_DEFAULTS)
    )
    estimate = _human_mapping_angles(body18_keypoints_np(q))
    return {
        joint: CONTROLLED_JOINT_DEFAULTS[CONTROLLED_JOINTS.index(joint)]
        + sign * (estimate[joint] - neutral[joint])
        for joint, sign in EXPECTED_SLOPE.items()
    }


def _pose_with(**joints):
    q = CONTROLLED_JOINT_DEFAULTS.copy()
    for joint, value in joints.items():
        q[CONTROLLED_JOINTS.index(f'{joint}_joint')] = value
    return q


def test_poses_come_back_through_human_mapping():
    rng = np.random.default_rng(11)
    errors = []
    for _ in range(50):
        q = CONTROLLED_JOINT_DEFAULTS + rng.uniform(-0.3, 0.3, 11)
        retargeted = _retargeted(q)
        errors.append([
            retargeted[joint] - q[CONTROLLED_JOINTS.index(joint)]
            for joint in EXPECTED_SLOPE
        ])

    assert np.abs(errors).max() < 0.15
    assert np.abs(errors).mean() < 0.03


@pytest.mark.parametrize('joint, limit', [
    ('waist_roll', 0.416), ('waist_roll', -0.416),
    ('waist_pitch', 0.416), ('waist_pitch', -0.416),
])
def test_waist_lean_comes_back_without_moving_the_arms(joint, limit):
    q = _pose_with(**{joint: limit})

    retargeted = _retargeted(q)

    for name, value in retargeted.items():
        assert value == pytest.approx(
            q[CONTROLLED_JOINTS.index(name)], abs=0.04,
        ), name


@pytest.mark.parametrize('side', ['left', 'right'])
def test_elbow_comes_back_up_to_the_straight_arm(side):
    # human_control_gui's range: the G1's lower limit to its ELBOW_MAX.
    elbows = np.linspace(-0.838, 1.38, 40)
    retargeted = np.array([
        _retargeted(_pose_with(**{f'{side}_elbow': elbow}))[f'{side}_elbow_joint']
        for elbow in elbows
    ])

    assert (np.diff(retargeted) > 0.0).all()
    np.testing.assert_allclose(retargeted, elbows, atol=0.02)


def test_elbow_past_the_straight_arm_comes_back_bent():
    def flex(elbow):
        return _human_mapping_angles(
            body18_keypoints_np(_pose_with(left_elbow=elbow))
        )['left_elbow_joint']

    # The keypoints are closest to a line (within 1 deg) at ELBOW_STRAIGHT,
    # short of the 1.676 limit.
    elbows = np.linspace(1.2, 1.676, 477)
    straightest = elbows[np.argmin([flex(elbow) for elbow in elbows])]
    assert straightest == pytest.approx(ELBOW_STRAIGHT, abs=2e-3)
    assert flex(ELBOW_STRAIGHT) < 0.02
    assert (
        _retargeted(_pose_with(left_elbow=1.676))['left_elbow_joint']
        < _retargeted(_pose_with(left_elbow=1.3))['left_elbow_joint']
    )


def test_gui_elbow_sliders_stop_before_the_straight_arm():
    pytest.importorskip('PyQt5.QtWidgets')
    gui = _load_script('human_control_gui')

    upper_limits = {
        name: upper
        for joints in gui.JOINT_GROUPS.values()
        for name, _, upper, _ in joints
    }

    assert set(upper_limits) == set(CONTROLLED_JOINTS)
    assert upper_limits['left_elbow_joint'] < ELBOW_STRAIGHT
    assert upper_limits['right_elbow_joint'] < ELBOW_STRAIGHT


@pytest.mark.parametrize('side, outward', [('left', 1.0), ('right', -1.0)])
def test_shoulder_roll_comes_back_until_the_arm_nears_the_shoulder_line(
    side, outward,
):
    # Arm across the body (-0.5 rad) to 70 deg out to the side, where
    # human_mapping stops estimating the shoulder pitch; see skeleton.py.
    for roll in outward * np.linspace(-0.5, 1.2, 18):
        q = _pose_with(**{f'{side}_shoulder_roll': roll})
        retargeted = _retargeted(q)

        assert retargeted[f'{side}_shoulder_roll_joint'] == pytest.approx(
            roll, abs=0.02,
        )
        assert retargeted[f'{side}_shoulder_pitch_joint'] == pytest.approx(
            q[CONTROLLED_JOINTS.index(f'{side}_shoulder_pitch_joint')],
            abs=0.1,
        )


def test_hip_line_gives_the_heading():
    # human_mapping's heading: right = right hip - left hip,
    # forward = z x right.
    yaw = 0.7
    keypoints = body18_keypoints_np(CONTROLLED_JOINT_DEFAULTS) @ _rot_z(yaw).T

    right = keypoints[K['right_hip']] - keypoints[K['left_hip']]
    forward = np.cross([0.0, 0.0, 1.0], right)

    assert np.arctan2(forward[1], forward[0]) == pytest.approx(yaw)


# --- message -----------------------------------------------------------------

def _world_keypoints(count, seed=0):
    rng = np.random.default_rng(seed)
    keypoints = np.stack([
        body18_keypoints_np(*_random_pose(seed + index)) for index in range(count)
    ])
    pelvis = rng.uniform(-3.0, 3.0, (count, 3))
    return keypoints + pelvis[:, None, :], pelvis


def test_message_fields():
    keypoints, pelvis = _world_keypoints(2)
    builder = SkeletonMessageBuilder([0, 3], [90.0, 80.0], 'world')

    msg = builder.build(STAMP, keypoints, pelvis)

    assert isinstance(msg, ObjectsStamped)
    assert msg.header.frame_id == 'world'
    assert msg.header.stamp == STAMP
    assert [obj.label for obj in msg.objects] == ['Body_0', 'Body_3']
    assert [obj.label_id for obj in msg.objects] == [0, 3]
    assert [obj.confidence for obj in msg.objects] == [90.0, 80.0]
    for index, obj in enumerate(msg.objects):
        assert obj.tracking_available is True
        assert obj.tracking_state == 1
        assert obj.skeleton_available is True
        assert obj.body_format == BODY_18 == 0
        np.testing.assert_array_equal(
            obj.position, pelvis[index].astype(np.float32),
        )
        slots = _keypoint_array(obj)
        assert slots.shape == (NUM_KEYPOINT_SLOTS, 3)
        np.testing.assert_array_equal(
            slots[:18], keypoints[index].astype(np.float32),
        )
        assert np.isnan(slots[MISSING]).all()
        assert np.isfinite(slots[MEASURED]).all()
        assert np.isnan(slots[18:]).all()


def test_message_is_reused_and_refilled():
    builder = SkeletonMessageBuilder([4], [90.0])
    first_keypoints, first_pelvis = _world_keypoints(1, seed=1)
    second_keypoints, second_pelvis = _world_keypoints(1, seed=2)

    first = builder.build(STAMP, first_keypoints[0], first_pelvis[0])
    second_stamp = Time(seconds=13.0).to_msg()
    second = builder.build(second_stamp, second_keypoints, second_pelvis)

    assert second is first
    assert second.header.stamp == second_stamp
    np.testing.assert_array_equal(
        second.objects[0].position, second_pelvis[0].astype(np.float32),
    )
    np.testing.assert_array_equal(
        _keypoint_array(second.objects[0])[:18],
        second_keypoints[0].astype(np.float32),
    )


def test_message_survives_serialization():
    keypoints, pelvis = _world_keypoints(2, seed=3)
    builder = SkeletonMessageBuilder([0, 1], [90.0, 80.0])

    received = deserialize_message(
        serialize_message(builder.build(STAMP, keypoints, pelvis)),
        ObjectsStamped,
    )

    assert [obj.label_id for obj in received.objects] == [0, 1]
    for index, obj in enumerate(received.objects):
        np.testing.assert_array_equal(
            _keypoint_array(obj)[:18], keypoints[index].astype(np.float32),
        )
        np.testing.assert_array_equal(
            obj.position, pelvis[index].astype(np.float32),
        )


def test_skeleton_viz_draws_the_measured_keypoints():
    keypoints, pelvis = _world_keypoints(1, seed=4)
    msg = SkeletonMessageBuilder([0], [90.0]).build(STAMP, keypoints, pelvis)

    assert sorted(valid_keypoints(msg.objects[0])) == MEASURED


def test_builder_needs_one_confidence_per_human():
    with pytest.raises(ValueError):
        SkeletonMessageBuilder([0, 1], [90.0])


# --- nodes ---------------------------------------------------------------------

def _check_world_pose(obj, position, yaw):
    """The skeleton stands at `position`, facing `yaw`."""
    np.testing.assert_allclose(obj.position, position, atol=1e-6)
    keypoints = _keypoint_array(obj)
    left_hip = keypoints[K['left_hip']]
    right_hip = keypoints[K['right_hip']]
    np.testing.assert_allclose(
        0.5 * (left_hip + right_hip)[:2], position[:2], atol=1e-6,
    )
    assert left_hip[2] == pytest.approx(
        position[2] + WAIST_BEND_HEIGHT, abs=1e-6,
    )
    # The left hip is on the human's left: +y of its pelvis frame.
    np.testing.assert_allclose(
        _unit(left_hip - right_hip), _rot_z(yaw) @ [0.0, 1.0, 0.0], atol=1e-6,
    )


def test_human_node_publishes_its_skeleton_in_the_world_frame():
    module = _load_script('g1_human_node')
    published = {}
    parameters = {'human_radius_scale': 1.0, 'publish_viz': False}
    node = module.G1HumanNode.__new__(module.G1HumanNode)
    node.q_des = CONTROLLED_JOINT_DEFAULTS.copy()
    node._human_pose = {
        'x': 1.5, 'y': -0.5, 'z': 0.8, 'roll': 0.0, 'pitch': 0.0, 'yaw': 2.0,
    }
    node.get_parameter = lambda name: SimpleNamespace(value=parameters[name])
    node.get_clock = lambda: SimpleNamespace(now=lambda: Time(seconds=12.5))
    node.capsule_pub = SimpleNamespace(
        publish=lambda msg: published.setdefault('capsules', msg),
    )
    node._skeleton_builder = SkeletonMessageBuilder([2], [80.0], 'world')
    node._skeleton_pub = SimpleNamespace(
        active=True,
        publish=lambda msg: published.setdefault('skeletons', msg),
    )

    node._tick()

    msg = published['skeletons']
    assert msg.header.frame_id == 'world'
    assert msg.header.stamp == published['capsules'].header.stamp == STAMP
    assert [obj.label_id for obj in msg.objects] == [2]
    assert [obj.confidence for obj in msg.objects] == [80.0]
    _check_world_pose(msg.objects[0], np.array([1.5, -0.5, 0.8]), 2.0)

    # The knee keypoint is the lower end of the published thigh capsule.
    thigh = published['capsules'].capsules[
        HUMAN_CAPSULE_NAMES.index('left_thigh')
    ]
    np.testing.assert_allclose(
        _keypoint_array(msg.objects[0])[K['left_knee']],
        [thigh.b.x, thigh.b.y, thigh.b.z], atol=1e-6,
    )


def test_human_node_without_skeletons_publishes_only_capsules():
    module = _load_script('g1_human_node')
    published = []
    parameters = {'human_radius_scale': 1.0, 'publish_viz': False}
    node = module.G1HumanNode.__new__(module.G1HumanNode)
    node.q_des = CONTROLLED_JOINT_DEFAULTS.copy()
    node._human_pose = dict.fromkeys(
        ('x', 'y', 'z', 'roll', 'pitch', 'yaw'), 0.0,
    )
    node.get_parameter = lambda name: SimpleNamespace(value=parameters[name])
    node.get_clock = lambda: SimpleNamespace(now=lambda: Time(seconds=12.5))
    node.capsule_pub = SimpleNamespace(publish=published.append)
    node._skeleton_pub = None

    node._tick()

    assert len(published) == 1


def test_human_node_stops_its_skeleton_when_the_topic_is_taken():
    module = _load_script('g1_human_node')
    published = []
    parameters = {'human_radius_scale': 1.0, 'publish_viz': False}
    node = module.G1HumanNode.__new__(module.G1HumanNode)
    node.q_des = CONTROLLED_JOINT_DEFAULTS.copy()
    node._human_pose = dict.fromkeys(
        ('x', 'y', 'z', 'roll', 'pitch', 'yaw'), 0.0,
    )
    node.get_parameter = lambda name: SimpleNamespace(value=parameters[name])
    node.get_clock = lambda: SimpleNamespace(now=lambda: Time(seconds=12.5))
    node.capsule_pub = SimpleNamespace(publish=published.append)
    # An ExclusivePublisher that found another publisher on its topic.
    node._skeleton_pub = SimpleNamespace(active=False, publish=published.append)

    node._tick()

    assert len(published) == 1


def test_crowd_node_publishes_the_first_humans_with_human_zero_on_top():
    module = _load_script('human_crowd_node')
    published = {}
    node = module.HumanCrowdNode.__new__(module.HumanCrowdNode)
    node._crowd = CrowdSimulator(
        8, 10.0, rng=np.random.default_rng(0), max_pause_sec=0.0,
    )
    for _ in range(60):  # get everybody walking
        node._crowd.step(1.0 / 30.0)
    node._radius_scale = 1.0
    node._fk = jax.jit(jax.vmap(capsule_endpoints_all))
    node._capsule_names = [
        f'human_{i}/{name}' for i in range(8) for name in HUMAN_CAPSULE_NAMES
    ]
    node._period = 1.0 / 30.0
    node._last_tick = Time(seconds=12.5)  # so this tick does not move anyone
    node.get_clock = lambda: SimpleNamespace(now=lambda: Time(seconds=12.5))
    node._capsule_pub = SimpleNamespace(
        publish=lambda msg: published.setdefault('capsules', msg),
    )
    node._skeleton_builder = SkeletonMessageBuilder(
        range(5), [90.0, 60.0, 60.0, 60.0, 60.0], 'world',
    )
    node._skeleton_pub = SimpleNamespace(
        active=True,
        publish=lambda msg: published.setdefault('skeletons', msg),
    )

    node._tick()

    msg = published['skeletons']
    assert msg.header.frame_id == 'world'
    assert msg.header.stamp == published['capsules'].header.stamp == STAMP
    assert [obj.label_id for obj in msg.objects] == [0, 1, 2, 3, 4]
    assert [obj.confidence for obj in msg.objects] == [90.0, 60.0, 60.0, 60.0, 60.0]
    _, _, _, pelvis_height = node._crowd.walking_pose()
    for index, obj in enumerate(msg.objects):
        _check_world_pose(
            obj,
            np.array([*node._crowd.position[index], pelvis_height[index]]),
            node._crowd.heading[index],
        )
        # The ankle keypoint is the lower end of the published shin capsule.
        shin = published['capsules'].capsules[
            index * len(HUMAN_CAPSULE_NAMES)
            + HUMAN_CAPSULE_NAMES.index('right_shin')
        ]
        np.testing.assert_allclose(
            _keypoint_array(obj)[K['right_ankle']],
            [shin.b.x, shin.b.y, shin.b.z], atol=1e-6,
        )
