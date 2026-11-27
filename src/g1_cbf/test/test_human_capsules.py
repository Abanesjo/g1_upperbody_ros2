import math

import numpy as np
import pytest
from geometry_msgs.msg import TransformStamped
from rclpy.time import Time
from tf2_ros import Buffer, TransformException

from g1_cbf.human_capsules import (
    HumanPelvisVelocityTracker,
    capsule_arrays,
    human_data_is_fresh,
    human_data_time,
    human_pelvis_circles,
    is_torso_capsule,
    pad_human_pelvis_circles,
    transform_capsule_array,
)
from g1_cbf.jax_kinematics import BODY_NAMES, capsule_endpoints_np
from g1_cbf_msg.msg import Capsule, CapsuleArray


def _message(
    frame='world',
    stamp_sec=2,
    a=(1.0, 0.0, 0.0),
    b=(0.0, 1.0, 0.0),
    radius=0.25,
):
    msg = CapsuleArray()
    msg.header.frame_id = frame
    msg.header.stamp.sec = stamp_sec
    capsule = Capsule()
    capsule.a.x, capsule.a.y, capsule.a.z = a
    capsule.b.x, capsule.b.y, capsule.b.z = b
    capsule.radius = radius
    capsule.name = 'torso'
    msg.capsules.append(capsule)
    return msg


def _set_transform(buffer, stamp_sec, x, qz, qw):
    transform = TransformStamped()
    transform.header.frame_id = 'world'
    transform.child_frame_id = 'camera_optical'
    transform.header.stamp.sec = stamp_sec
    transform.transform.translation.x = x
    transform.transform.rotation.z = qz
    transform.transform.rotation.w = qw
    buffer.set_transform(transform, 'pytest')


def test_world_identity_does_not_require_tf():
    result = transform_capsule_array(_message(), 'world', Buffer())

    assert result.header.frame_id == 'world'
    assert result.header.stamp.sec == 2
    assert result.capsules[0].a.x == 1.0
    assert result.capsules[0].b.y == 1.0
    assert result.capsules[0].radius == 0.25
    assert result.capsules[0].name == 'torso'


def test_camera_frame_uses_transform_at_message_stamp():
    buffer = Buffer()
    _set_transform(buffer, 1, x=1.0, qz=0.0, qw=1.0)
    _set_transform(buffer, 3, x=3.0, qz=1.0, qw=0.0)

    result = transform_capsule_array(
        _message(frame='camera_optical'),
        'world',
        buffer,
    )

    capsule = result.capsules[0]
    assert (capsule.a.x, capsule.a.y, capsule.a.z) == pytest.approx(
        (2.0, 1.0, 0.0), abs=1e-12,
    )
    assert (capsule.b.x, capsule.b.y, capsule.b.z) == pytest.approx(
        (1.0, 0.0, 0.0), abs=1e-12,
    )


def test_zero_stamp_uses_latest_transform():
    buffer = Buffer()
    _set_transform(buffer, 1, x=1.0, qz=0.0, qw=1.0)
    _set_transform(buffer, 3, x=3.0, qz=1.0, qw=0.0)

    result = transform_capsule_array(
        _message(frame='camera_optical', stamp_sec=0),
        'world',
        buffer,
    )

    capsule = result.capsules[0]
    assert (capsule.a.x, capsule.a.y, capsule.a.z) == pytest.approx(
        (2.0, 0.0, 0.0), abs=1e-12,
    )
    assert (capsule.b.x, capsule.b.y, capsule.b.z) == pytest.approx(
        (3.0, -1.0, 0.0), abs=1e-12,
    )


def test_missing_transform_is_rejected():
    with pytest.raises(TransformException):
        transform_capsule_array(
            _message(frame='unconnected_camera'),
            'world',
            Buffer(),
        )


@pytest.mark.parametrize(
    ('frame', 'a_x', 'radius'),
    [
        ('', 0.0, 0.25),
        ('world', math.nan, 0.25),
        ('world', 0.0, 0.0),
        ('world', 0.0, math.inf),
    ],
)
def test_invalid_input_is_rejected(frame, a_x, radius):
    msg = _message(frame=frame, a=(a_x, 0.0, 0.0), radius=radius)
    with pytest.raises(ValueError):
        transform_capsule_array(msg, 'world', Buffer())


def test_human_timeout_is_inclusive():
    last_update = Time(seconds=10.0)

    assert human_data_is_fresh(last_update, Time(seconds=10.5), 0.5)
    assert not human_data_is_fresh(
        last_update,
        Time(seconds=10.500001),
        0.5,
    )
    assert not human_data_is_fresh(
        last_update,
        Time(seconds=9.0),
        0.5,
    )


def test_zero_measurement_time_uses_receipt_time():
    msg = _message(stamp_sec=0)
    receipt_time = Time(seconds=12.0)

    assert human_data_time(msg.header.stamp, receipt_time) == receipt_time


def test_empty_array_is_valid_without_tf_lookup():
    msg = CapsuleArray()
    msg.header.frame_id = 'camera_optical'

    result = transform_capsule_array(msg, 'world', Buffer())
    endpoints, radii = capsule_arrays(msg, 'world', Buffer())

    assert result.header.frame_id == 'world'
    assert not result.capsules
    assert endpoints.shape == (0, 2, 3)
    assert radii.shape == (0,)


def test_capsule_arrays_transform_every_capsule_at_the_message_stamp():
    yaw = 0.6
    buffer = Buffer()
    _set_transform(
        buffer, 2, x=1.0, qz=math.sin(0.5 * yaw), qw=math.cos(0.5 * yaw),
    )
    msg = _message(frame='camera_optical')
    second = Capsule()
    second.a.x, second.a.y, second.a.z = (0.5, -0.5, 1.0)
    second.b.z = 2.0
    second.radius = 0.1
    msg.capsules.append(second)

    endpoints, radii = capsule_arrays(msg, 'world', buffer)

    def world(x, y, z):
        return (
            1.0 + x * math.cos(yaw) - y * math.sin(yaw),
            x * math.sin(yaw) + y * math.cos(yaw),
            z,
        )

    assert endpoints.shape == (2, 2, 3)
    assert endpoints[0, 0] == pytest.approx(world(1.0, 0.0, 0.0))
    assert endpoints[0, 1] == pytest.approx(world(0.0, 1.0, 0.0))
    assert endpoints[1, 0] == pytest.approx(world(0.5, -0.5, 1.0))
    assert endpoints[1, 1] == pytest.approx(world(0.0, 0.0, 2.0))
    assert radii.tolist() == [0.25, 0.1]


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        ('torso', True),
        ('body7/torso', True),
        ('untracked0/torso', True),
        ('left_thigh', False),
        ('body7/left_thigh', False),
        ('torso_x', False),
        ('body7/torso_x', False),
        ('x_torso', False),
        ('torso/left_arm', False),
        ('Torso', False),
        ('', False),
    ],
)
def test_only_torso_and_prefixed_torso_names_mark_a_human(name, expected):
    assert is_torso_capsule(name) is expected


def test_one_pelvis_per_torso_capsule_at_its_lower_endpoint():
    # human_mapping puts the pelvis in endpoint a, the simulated humans in b.
    names = [
        'torso', 'left_arm', 'left_thigh',
        'body7/torso', 'body7/left_thigh',
        'untracked0/torso', 'torso_x',
    ]
    endpoints = np.array([
        [[1.0, 2.0, 0.9], [1.1, 2.1, 1.4]],     # pelvis is a
        [[9.0, 9.0, 0.1], [9.0, 9.0, 0.2]],
        [[9.0, 9.0, 0.1], [9.0, 9.0, 0.2]],
        [[3.3, 4.4, 1.5], [3.0, 4.0, 1.0]],     # pelvis is b
        [[9.0, 9.0, 0.1], [9.0, 9.0, 0.2]],
        [[-5.0, 6.0, 0.8], [-5.5, 6.5, 0.8]],   # level: endpoint a
        [[9.0, 9.0, 0.1], [9.0, 9.0, 0.2]],
    ])
    radii = np.array([0.10, 0.05, 0.065, 0.15, 0.0975, 0.12, 0.3])

    pelvis_xy, torso_radii = human_pelvis_circles(names, endpoints, radii)

    assert pelvis_xy.tolist() == [[1.0, 2.0], [3.0, 4.0], [-5.0, 6.0]]
    assert torso_radii.tolist() == [0.10, 0.15, 0.12]


def test_repeated_torso_names_are_separate_humans():
    # Every simulated human of g1_human names its trunk plain 'torso'.
    endpoints = np.array([
        [[0.0, 0.0, 1.4], [0.0, 0.0, 0.9]],
        [[2.0, 1.0, 1.4], [2.0, 1.0, 0.9]],
    ])

    pelvis_xy, torso_radii = human_pelvis_circles(
        ['torso', 'torso'], endpoints, np.array([0.1, 0.1]),
    )

    assert pelvis_xy.tolist() == [[0.0, 0.0], [2.0, 1.0]]
    assert torso_radii.tolist() == [0.1, 0.1]


def test_capsules_without_a_torso_give_no_human():
    pelvis_xy, torso_radii = human_pelvis_circles(
        ['left_thigh', 'torso_x'],
        np.zeros((2, 2, 3)),
        np.array([0.1, 0.1]),
    )
    no_capsules = human_pelvis_circles([], np.zeros((0, 2, 3)), np.zeros(0))

    assert pelvis_xy.shape == (0, 2)
    assert torso_radii.shape == (0,)
    assert no_capsules[0].shape == (0, 2)
    assert no_capsules[1].shape == (0,)


def test_names_must_match_the_capsules():
    with pytest.raises(ValueError):
        human_pelvis_circles(['torso'], np.zeros((2, 2, 3)), np.ones(2))


def test_lower_endpoint_is_chosen_after_the_transform_to_world():
    # The camera frame is upside down in world (half a turn about x), so the
    # endpoint with the larger camera z is the lower one in world.
    buffer = Buffer()
    transform = TransformStamped()
    transform.header.frame_id = 'world'
    transform.child_frame_id = 'camera_optical'
    transform.header.stamp.sec = 2
    transform.transform.translation.z = 2.0
    transform.transform.rotation.x = 1.0
    transform.transform.rotation.w = 0.0
    buffer.set_transform(transform, 'pytest')
    msg = _message(
        frame='camera_optical', a=(0.5, 0.3, 0.6), b=(0.7, -0.2, 1.1),
    )

    endpoints, radii = capsule_arrays(msg, 'world', buffer)
    pelvis_xy, torso_radii = human_pelvis_circles(
        [capsule.name for capsule in msg.capsules], endpoints, radii,
    )

    assert endpoints[0, :, 2] == pytest.approx([1.4, 0.9])
    assert pelvis_xy[0] == pytest.approx([0.7, 0.2])
    assert torso_radii.tolist() == [0.25]


def test_humans_are_padded_to_the_slot_count():
    pelvis_xy = np.array([[1.0, 2.0], [3.0, 4.0]])
    torso_radii = np.array([0.1, 0.15])

    points, radii, mask, dropped = pad_human_pelvis_circles(
        pelvis_xy, torso_radii, 4,
    )

    assert points.tolist() == [[1.0, 2.0], [3.0, 4.0], [0.0, 0.0], [0.0, 0.0]]
    assert radii.tolist() == [0.1, 0.15, 0.0, 0.0]
    assert mask.tolist() == [True, True, False, False]
    assert dropped == 0


def test_humans_beyond_the_slot_count_are_dropped_and_counted():
    pelvis_xy = np.arange(10.0).reshape(5, 2)
    torso_radii = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

    points, radii, mask, dropped = pad_human_pelvis_circles(
        pelvis_xy, torso_radii, 3,
    )

    assert points.tolist() == pelvis_xy[:3].tolist()
    assert radii.tolist() == [0.1, 0.2, 0.3]
    assert mask.all()
    assert dropped == 2


def test_no_humans_leave_every_slot_unused():
    points, radii, mask, dropped = pad_human_pelvis_circles(
        np.zeros((0, 2)), np.zeros(0), 3,
    )

    assert points.shape == (3, 2)
    assert radii.shape == (3,)
    assert not mask.any()
    assert dropped == 0


def test_torso_capsule_of_the_g1_model_ends_at_the_pelvis():
    # The simulated humans of g1_human are this collision model, and their
    # pelvis is read from the lower end of its torso capsule: 4 mm behind the
    # pelvis origin and 16 mm below it with the waist straight.
    a_all, b_all, _ = capsule_endpoints_np(np.zeros(11))
    torso = BODY_NAMES.index('torso')
    lower = min(a_all[torso], b_all[torso], key=lambda point: point[2])

    assert np.hypot(lower[0], lower[1]) < 0.005
    assert abs(lower[2]) < 0.02


def test_pelvis_velocity_tracker_filters_holds_repeated_stamps_and_rejects_jumps():
    tracker = HumanPelvisVelocityTracker(
        lpf_tau=0.05, decay_tau=0.3, max_speed=1.5, deadband=0.05, max_jump=0.45,
    )
    assert tracker.update([[1.0, 0.0]], ['torso'], 1.0).tolist() == [[0.0, 0.0]]

    # Human walks along -x at 0.5 m/s across two advancing stamps.
    v1 = tracker.update([[0.95, 0.0]], ['torso'], 1.1)
    assert v1[0, 0] < -0.3
    assert v1[0, 1] == pytest.approx(0.0)

    # Repeated stamp (60 Hz collider republish) holds velocity without zeroing.
    v_rep = tracker.update([[0.95, 0.0]], ['torso'], 1.1)
    np.testing.assert_allclose(v_rep, v1)

    # Decays smoothly while waiting for a newer measurement.
    decayed = tracker.decayed(v1, 1.4)
    assert abs(decayed[0, 0]) < abs(v1[0, 0])

    # Jump above max_jump resets that track's velocity to zero.
    v_jump = tracker.update([[3.0, 0.0]], ['torso'], 1.2)
    assert v_jump.tolist() == [[0.0, 0.0]]

    # Repeated 'torso' names (crowd sim) still track each human by proximity.
    tracker.reset()
    tracker.update([[0.0, 0.0], [2.0, 0.0]], ['torso', 'torso'], 2.0)
    v_crowd = tracker.update([[0.05, 0.0], [2.0, -0.05]], ['torso', 'torso'], 2.1)
    assert v_crowd[0, 0] > 0.3
    assert v_crowd[1, 1] < -0.3
