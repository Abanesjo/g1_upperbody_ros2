import math
import subprocess
import sys

import numpy as np
import pytest

from g1_cbf.joints import CONTROLLED_JOINT_DEFAULTS, CONTROLLED_JOINTS
from g1_cbf.mimic import (
    MIN_MIRROR_SEPARATION,
    MimicFollower,
    mirror_joint_targets,
    wrap_angle,
)


def _assert_angle(actual, expected):
    assert wrap_angle(actual - expected) == pytest.approx(0.0, abs=1e-9)


def _forward(yaw):
    return np.array([math.cos(yaw), math.sin(yaw)])


def _left(yaw):
    return np.array([-math.sin(yaw), math.cos(yaw)])


def _in_body(vector, yaw):
    """(forward, left) components of a world vector for a body heading."""
    return [float(np.dot(vector, _forward(yaw))),
            float(np.dot(vector, _left(yaw)))]


def test_follower_is_inactive_until_capture_and_after_reset():
    follower = MimicFollower(mirror=False)
    assert not follower.active
    with pytest.raises(RuntimeError):
        follower.target([0.0, 0.0], 0.0)

    assert follower.capture([1.0, 2.0], [4.0, 5.0])
    assert follower.active
    target_xy, _ = follower.target([1.0, 2.0], 0.3)
    assert target_xy == pytest.approx([4.0, 5.0])

    follower.reset()
    assert not follower.active
    with pytest.raises(RuntimeError):
        follower.target([1.0, 2.0], 0.3)


def test_mirror_is_on_by_default():
    assert MimicFollower().mirror


# --- without mirror: a plain copy in the world frame ----------------------

def test_displacement_is_copied_in_the_world_frame_without_mirror():
    follower = MimicFollower(mirror=False)
    follower.capture([10.0, 20.0], [2.0, 3.0])

    # Whatever way the human or the robot face, one metre along world +y for
    # the human is one metre along world +y for the robot.
    for human_yaw in (0.0, math.pi / 2, -2.5):
        target_xy, _ = follower.target([10.0, 21.0], human_yaw)
        assert target_xy == pytest.approx([2.0, 4.0])

    target_xy, _ = follower.target([9.5, 19.0], 0.0)
    assert target_xy == pytest.approx([1.5, 2.0])


def test_target_heading_is_the_human_world_heading_without_mirror():
    follower = MimicFollower(mirror=False)
    follower.capture([10.0, 20.0], [2.0, 3.0])

    # Nothing about the headings at the capture enters: there is no captured
    # heading to be relative to.
    for degrees in (0.0, 35.0, 170.0, -170.0, -90.0):
        _, target_yaw = follower.target([10.0, 20.0], math.radians(degrees))
        _assert_angle(target_yaw, math.radians(degrees))
        assert -math.pi <= target_yaw <= math.pi

    # Not after a re-anchor or a capped lead either.
    follower.reanchor([12.0, 20.0], [5.0, 5.0])
    follower.limit_lead([20.0, 20.0], [5.0, 5.0])
    _, target_yaw = follower.target([20.0, 20.0], 1.2)
    _assert_angle(target_yaw, 1.2)


def test_position_gain_scales_the_displacement_only():
    follower = MimicFollower(gain=2.0, mirror=False)
    follower.capture([1.0, 1.0], [5.0, 5.0])

    target_xy, target_yaw = follower.target([1.5, 1.0], 0.5)

    assert target_xy == pytest.approx([6.0, 5.0])
    _assert_angle(target_yaw, 0.5)


# --- with mirror ----------------------------------------------------------

def test_mirror_face_to_face():
    # The human at the origin faces +x; the robot stands 2 m in front of
    # them. The mirror is the plane x = const between them.
    follower = MimicFollower()
    assert follower.capture([0.0, 0.0], [2.0, 0.0])

    # The image of a human who faces the robot faces the human.
    target_xy, target_yaw = follower.target([0.0, 0.0], 0.0)
    assert target_xy == pytest.approx([2.0, 0.0])
    _assert_angle(target_yaw, math.pi)

    # The human steps to their right (world -y): the robot goes the same way
    # in the world, which is to its left.
    target_xy, _ = follower.target([0.0, -0.3], 0.0)
    assert target_xy == pytest.approx([2.0, -0.3])
    assert _in_body(target_xy - [2.0, 0.0], math.pi) == pytest.approx(
        [0.0, 0.3]
    )

    # The human walks forward (toward the mirror): so does the robot.
    target_xy, _ = follower.target([0.5, 0.0], 0.0)
    assert target_xy == pytest.approx([1.5, 0.0])
    assert _in_body(target_xy - [2.0, 0.0], math.pi) == pytest.approx(
        [0.5, 0.0]
    )

    # The human turns 30 degrees to their left: the robot turns 30 degrees
    # to its right.
    _, target_yaw = follower.target([0.0, 0.0], math.radians(30.0))
    _assert_angle(target_yaw, math.pi - math.radians(30.0))


def test_mirror_side_by_side():
    # Both face +x; the robot stands 2 m to the human's right. The mirror is
    # the plane y = const between them.
    follower = MimicFollower()
    assert follower.capture([0.0, 0.0], [0.0, -2.0])

    target_xy, target_yaw = follower.target([0.0, 0.0], 0.0)
    assert target_xy == pytest.approx([0.0, -2.0])
    _assert_angle(target_yaw, 0.0)

    # Human to their right (toward the robot): robot to its left (toward the
    # human).
    target_xy, _ = follower.target([0.0, -0.3], 0.0)
    assert target_xy == pytest.approx([0.0, -1.7])
    assert _in_body(target_xy - [0.0, -2.0], 0.0) == pytest.approx(
        [0.0, 0.3]
    )

    # Human forward: robot forward, alongside.
    target_xy, _ = follower.target([0.5, 0.0], 0.0)
    assert target_xy == pytest.approx([0.5, -2.0])

    # Human turns left: robot turns right.
    _, target_yaw = follower.target([0.0, 0.0], math.radians(30.0))
    _assert_angle(target_yaw, math.radians(-30.0))


def test_mirror_heading_depends_on_where_the_robot_stands():
    # The comments beside the mirror parameter describe these layouts; the
    # human at the origin faces +x in each.

    # Robot 2 m behind the human: its image heading points away from the
    # human, and the human walking forward (+x) sends it the other way (-x),
    # which is forward for the robot, so the two move apart.
    follower = MimicFollower()
    assert follower.capture([0.0, 0.0], [-2.0, 0.0])
    target_xy, target_yaw = follower.target([0.5, 0.0], 0.0)
    _assert_angle(target_yaw, math.pi)
    assert target_xy == pytest.approx([-2.5, 0.0])
    assert _in_body(target_xy - [-2.0, 0.0], target_yaw) == pytest.approx(
        [0.5, 0.0]
    )

    # Robot diagonally ahead, to the human's right: 90 degrees off.
    follower = MimicFollower()
    assert follower.capture([0.0, 0.0], [1.0, -1.0])
    _, target_yaw = follower.target([0.0, 0.0], 0.0)
    _assert_angle(target_yaw, math.pi / 2)

    # Without mirror the robot behind the human faces the way they do and
    # follows them.
    follower = MimicFollower(mirror=False)
    assert follower.capture([0.0, 0.0], [-2.0, 0.0])
    target_xy, target_yaw = follower.target([0.5, 0.0], 0.0)
    _assert_angle(target_yaw, 0.0)
    assert target_xy == pytest.approx([-1.5, 0.0])


@pytest.mark.parametrize('robot_xy', [
    [2.0, 0.0], [0.0, -2.0], [-1.0, 1.5], [0.3, 0.1],
])
@pytest.mark.parametrize('human_yaw', [0.0, 0.7, 2.9, -1.8])
def test_mirror_swaps_left_and_right_in_body_terms(robot_xy, human_yaw):
    # Wherever the robot stands and whichever way the human faces at the
    # capture, the robot is a mirror image: right becomes left, forward stays
    # forward, a left turn becomes a right turn.
    human_xy = np.array([4.0, -3.0])
    robot_xy = human_xy + robot_xy
    follower = MimicFollower()
    assert follower.capture(human_xy, robot_xy)
    _, robot_yaw = follower.target(human_xy, human_yaw)

    right_step = human_xy - 0.3 * _left(human_yaw)
    target_xy, _ = follower.target(right_step, human_yaw)
    assert _in_body(target_xy - robot_xy, robot_yaw) == pytest.approx(
        [0.0, 0.3], abs=1e-9
    )

    forward_step = human_xy + 0.4 * _forward(human_yaw)
    target_xy, _ = follower.target(forward_step, human_yaw)
    assert _in_body(target_xy - robot_xy, robot_yaw) == pytest.approx(
        [0.4, 0.0], abs=1e-9
    )

    _, turned = follower.target(human_xy, human_yaw + 0.25)
    _assert_angle(turned, robot_yaw - 0.25)


def test_mirror_gain_scales_the_reflected_displacement():
    follower = MimicFollower(gain=2.0)
    follower.capture([0.0, 0.0], [2.0, 0.0])

    target_xy, _ = follower.target([0.5, 0.25], 0.0)

    assert target_xy == pytest.approx([1.0, 0.5])


def test_mirror_capture_needs_the_human_and_robot_apart():
    assert MIN_MIRROR_SEPARATION == 0.2

    follower = MimicFollower()
    assert not follower.capture([1.0, 1.0], [1.0, 1.0])
    assert not follower.active
    assert not follower.capture([1.0, 1.0], [1.15, 1.1])
    assert not follower.active
    with pytest.raises(RuntimeError):
        follower.target([1.0, 1.0], 0.0)
    assert follower.capture([1.0, 1.0], [1.2, 1.1])
    assert follower.active

    # Without mirror there is no plane to define.
    follower = MimicFollower(mirror=False)
    assert follower.capture([1.0, 1.0], [1.0, 1.0])
    assert follower.active


def test_failed_mirror_capture_does_not_disturb_a_running_follower():
    follower = MimicFollower()
    follower.capture([0.0, 0.0], [2.0, 0.0])

    assert not follower.capture([5.0, 5.0], [5.0, 5.1])

    assert follower.active
    target_xy, _ = follower.target([0.5, 0.0], 0.0)
    assert target_xy == pytest.approx([1.5, 0.0])


def test_reanchor_resets_the_origins_and_keeps_the_mirror_plane():
    follower = MimicFollower()
    follower.capture([0.0, 0.0], [2.0, 0.0])
    far_xy, _ = follower.target([3.0, -2.0], 0.0)
    assert far_xy == pytest.approx([-1.0, -2.0])

    # Both have moved, and the robot is now to the human's side (world -y)
    # rather than in front.
    follower.reanchor([3.0, -2.0], [3.2, -4.0])

    assert follower.active
    target_xy, target_yaw = follower.target([3.0, -2.0], 0.4)
    assert target_xy == pytest.approx([3.2, -4.0])
    # The heading is still reflected in the plane from the capture, x = const.
    _assert_angle(target_yaw, math.pi - 0.4)
    # And so is the displacement: +x becomes -x, y is kept. A plane between
    # the positions at the re-anchor would flip y instead.
    target_xy, _ = follower.target([3.5, -1.8], 0.4)
    assert target_xy == pytest.approx([2.7, -3.8])


def test_reanchor_without_mirror_makes_the_target_the_robot_position():
    follower = MimicFollower(mirror=False)
    follower.capture([0.0, 0.0], [0.0, 0.0])

    follower.reanchor([3.0, -2.0], [0.4, 0.1])

    target_xy, target_yaw = follower.target([3.0, -2.0], 1.0)
    assert target_xy == pytest.approx([0.4, 0.1])
    _assert_angle(target_yaw, 1.0)
    target_xy, _ = follower.target([3.5, -2.0], 1.0)
    assert target_xy == pytest.approx([0.9, 0.1])


def test_a_new_capture_sets_a_new_mirror_plane():
    follower = MimicFollower()
    follower.capture([0.0, 0.0], [2.0, 0.0])
    follower.reset()
    follower.capture([0.0, 0.0], [0.0, -2.0])

    _, target_yaw = follower.target([0.0, 0.0], 0.0)
    _assert_angle(target_yaw, 0.0)


# --- position jump guard --------------------------------------------------

def test_single_position_jump_is_detected_while_it_is_in_the_window():
    follower = MimicFollower(max_jump=0.5, jump_window=0.25, mirror=False)
    follower.capture([0.0, 0.0], [0.0, 0.0], time_sec=10.0)

    assert not follower.jumped([0.4, 0.0], 10.02)
    assert follower.jumped([0.4, 0.6], 10.04)
    # Still a jump against the samples from before it.
    assert follower.jumped([0.4, 0.6], 10.06)
    # Once those have left the window, the new place is the reference.
    assert not follower.jumped([0.4, 0.6], 10.40)
    assert not follower.jumped([0.4, 0.9], 10.42)


def test_rate_limited_position_jump_is_detected_as_a_glide():
    follower = MimicFollower(max_jump=0.5, jump_window=0.25, mirror=False)
    follower.capture([0.0, 0.0], [0.0, 0.0], time_sec=0.0)

    # 3 m/s in 0.1 m steps: no step is a jump, 0.6 m within 0.2 s is.
    flags = [
        follower.jumped([0.1 * step, 0.0], step / 30.0)
        for step in range(1, 13)
    ]

    assert flags == [False] * 5 + [True] * 7


def test_walking_speed_is_not_a_jump():
    follower = MimicFollower(max_jump=0.5, jump_window=0.25, mirror=False)
    follower.capture([0.0, 0.0], [0.0, 0.0], time_sec=0.0)

    # 1.5 m/s for two seconds.
    assert not any(
        follower.jumped([0.05 * step, 0.0], step / 30.0)
        for step in range(1, 61)
    )


def test_previous_sample_is_compared_however_old_it_is():
    follower = MimicFollower(max_jump=0.5, jump_window=0.25, mirror=False)
    follower.capture([0.0, 0.0], [0.0, 0.0], time_sec=0.0)

    assert follower.jumped([0.6, 0.0], 0.45)
    assert not follower.jumped([0.7, 0.0], 0.47)


def test_clock_going_back_restarts_the_jump_check():
    follower = MimicFollower(max_jump=0.5, jump_window=0.25, mirror=False)
    follower.capture([0.0, 0.0], [0.0, 0.0], time_sec=50.0)

    assert not follower.jumped([2.0, 0.0], 1.0)
    assert not follower.jumped([2.1, 0.0], 1.02)
    assert follower.jumped([2.7, 0.0], 1.04)


def test_reanchor_keeps_the_jump_samples():
    follower = MimicFollower(max_jump=0.5, jump_window=0.25, mirror=False)
    follower.capture([0.0, 0.0], [0.0, 0.0], time_sec=0.0)
    assert follower.jumped([0.6, 0.0], 0.02)

    follower.reanchor([0.6, 0.0], [0.0, 0.0])

    # The jump is still inside the window.
    assert follower.jumped([0.7, 0.0], 0.04)


# --- position lead cap ----------------------------------------------------

def test_position_lead_beyond_the_limit_is_dropped():
    follower = MimicFollower(max_lead=1.0, mirror=False)
    follower.capture([0.0, 0.0], [0.0, 0.0])
    robot = [0.5, 0.0]

    assert not follower.limit_lead([1.5, 0.0], robot)
    assert follower.limit_lead([3.0, 4.0], robot)
    target_xy, _ = follower.target([3.0, 4.0], 0.0)
    lead = target_xy - np.array(robot)
    assert np.linalg.norm(lead) == pytest.approx(1.0)
    # The target stays in the same direction from the robot.
    assert lead / np.linalg.norm(lead) == pytest.approx(
        np.array([2.5, 4.0]) / np.linalg.norm([2.5, 4.0])
    )

    # The dropped part does not come back: the human's next step counts
    # from the capped target.
    target_xy, _ = follower.target([3.0, 4.2], 0.0)
    assert target_xy - np.array(robot) == pytest.approx(lead + [0.0, 0.2])


def test_position_lead_is_capped_on_the_mirrored_target():
    follower = MimicFollower(max_lead=1.0)
    follower.capture([0.0, 0.0], [2.0, 0.0])

    # The human walks 3 m toward the robot, which stands still: the mirrored
    # target is 3 m toward the human.
    assert follower.limit_lead([3.0, 0.0], [2.0, 0.0])

    target_xy, target_yaw = follower.target([3.0, 0.0], 0.0)
    assert target_xy == pytest.approx([1.0, 0.0])
    # The mirror plane is not moved by it.
    _assert_angle(target_yaw, math.pi)
    target_xy, _ = follower.target([3.0, 0.3], 0.0)
    assert target_xy == pytest.approx([1.0, 0.3])


# --- heading error across the +-180 degree wrap ---------------------------

def _error_deg(follower, target_deg, robot_deg=0.0):
    return math.degrees(
        follower.yaw_error(math.radians(target_deg), math.radians(robot_deg))
    )


def test_yaw_error_is_the_wrapped_difference_away_from_the_wrap():
    follower = MimicFollower(mirror=False)
    follower.capture([0.0, 0.0], [0.0, 0.0])

    assert _error_deg(follower, 30.0, 10.0) == pytest.approx(20.0)
    assert _error_deg(follower, -170.0, 175.0) == pytest.approx(15.0)
    assert _error_deg(follower, 100.0, -40.0) == pytest.approx(140.0)
    # Below the hysteresis threshold the sign is free to change.
    assert _error_deg(follower, -140.0) == pytest.approx(-140.0)
    assert _error_deg(follower, 140.0) == pytest.approx(140.0)


def test_yaw_error_keeps_its_sign_near_the_wrap():
    follower = MimicFollower(mirror=False)
    follower.capture([0.0, 0.0], [0.0, 0.0])

    # A target about 180 degrees away, with noise that crosses the wrap.
    assert _error_deg(follower, 179.0) == pytest.approx(179.0)
    assert _error_deg(follower, -179.0) == pytest.approx(181.0)
    assert _error_deg(follower, 178.0) == pytest.approx(178.0)
    assert _error_deg(follower, -176.0) == pytest.approx(184.0)
    # The target moves on past 180 degrees: still the same turn.
    assert _error_deg(follower, -155.0) == pytest.approx(205.0)
    # Past the threshold the short way wins.
    assert _error_deg(follower, -145.0) == pytest.approx(-145.0)

    # The same on the other side.
    assert _error_deg(follower, -179.0) == pytest.approx(-179.0)
    assert _error_deg(follower, 179.0) == pytest.approx(-181.0)
    assert _error_deg(follower, 155.0) == pytest.approx(-205.0)
    assert _error_deg(follower, 145.0) == pytest.approx(145.0)


def test_yaw_error_follows_the_robot_through_the_wrap():
    follower = MimicFollower(mirror=False)
    follower.capture([0.0, 0.0], [0.0, 0.0])

    # The robot turns left toward a target 185 degrees to its left; the
    # error shrinks steadily instead of jumping to the other side.
    assert _error_deg(follower, 175.0, 0.0) == pytest.approx(175.0)
    assert _error_deg(follower, 185.0, 0.0) == pytest.approx(185.0)
    assert _error_deg(follower, 185.0, 3.0) == pytest.approx(182.0)
    assert _error_deg(follower, 185.0, 8.0) == pytest.approx(177.0)


def test_yaw_error_memory_is_cleared_by_capture_and_reset():
    follower = MimicFollower(mirror=False)
    follower.capture([0.0, 0.0], [0.0, 0.0])
    assert _error_deg(follower, 179.0) == pytest.approx(179.0)

    follower.capture([0.0, 0.0], [0.0, 0.0])
    assert _error_deg(follower, -179.0) == pytest.approx(-179.0)

    assert _error_deg(follower, 179.0) == pytest.approx(-181.0)
    follower.reset()
    follower.capture([0.0, 0.0], [0.0, 0.0])
    assert _error_deg(follower, 179.0) == pytest.approx(179.0)

    # A re-anchor is about positions and leaves it alone.
    follower.reanchor([1.0, 0.0], [0.0, 0.0])
    assert _error_deg(follower, -179.0) == pytest.approx(181.0)


# --- mirrored joint targets -----------------------------------------------

def _named(positions):
    return dict(zip(CONTROLLED_JOINTS, positions))


def test_mirror_joint_targets_swaps_sides_and_flips_roll_and_yaw():
    positions = [0.1 * (index + 1) for index in range(len(CONTROLLED_JOINTS))]
    before = _named(positions)

    mirrored = mirror_joint_targets(CONTROLLED_JOINTS, positions)

    assert len(mirrored) == len(CONTROLLED_JOINTS)
    assert all(type(value) is float for value in mirrored)
    assert _named(mirrored) == pytest.approx({
        'waist_yaw_joint': -before['waist_yaw_joint'],
        'waist_roll_joint': -before['waist_roll_joint'],
        'waist_pitch_joint': before['waist_pitch_joint'],
        'left_shoulder_pitch_joint': before['right_shoulder_pitch_joint'],
        'left_shoulder_roll_joint': -before['right_shoulder_roll_joint'],
        'left_shoulder_yaw_joint': -before['right_shoulder_yaw_joint'],
        'left_elbow_joint': before['right_elbow_joint'],
        'right_shoulder_pitch_joint': before['left_shoulder_pitch_joint'],
        'right_shoulder_roll_joint': -before['left_shoulder_roll_joint'],
        'right_shoulder_yaw_joint': -before['left_shoulder_yaw_joint'],
        'right_elbow_joint': before['left_elbow_joint'],
    })
    # Mirroring twice gives the input back.
    assert mirror_joint_targets(CONTROLLED_JOINTS, mirrored) == pytest.approx(
        positions
    )


def test_right_arm_motion_becomes_left_arm_motion():
    positions = list(CONTROLLED_JOINT_DEFAULTS)
    positions[CONTROLLED_JOINTS.index('right_shoulder_pitch_joint')] = -1.2
    positions[CONTROLLED_JOINTS.index('right_shoulder_roll_joint')] = -0.9

    mirrored = _named(mirror_joint_targets(CONTROLLED_JOINTS, positions))
    defaults = _named(CONTROLLED_JOINT_DEFAULTS)

    assert mirrored['left_shoulder_pitch_joint'] == pytest.approx(-1.2)
    # Raising the right arm sideways is negative roll; for the left arm it
    # is positive.
    assert mirrored['left_shoulder_roll_joint'] == pytest.approx(0.9)
    for name in CONTROLLED_JOINTS:
        if name.startswith('right_') or name.startswith('waist_'):
            assert mirrored[name] == pytest.approx(defaults[name])


def test_default_pose_is_a_fixed_point_of_the_joint_mirror():
    mirrored = mirror_joint_targets(
        CONTROLLED_JOINTS, CONTROLLED_JOINT_DEFAULTS
    )

    assert mirrored == pytest.approx(list(CONTROLLED_JOINT_DEFAULTS))


def test_mirror_joint_targets_follows_the_order_of_the_names():
    names = [
        'right_elbow_joint',
        'waist_yaw_joint',
        'left_shoulder_roll_joint',
        'left_elbow_joint',
        'right_shoulder_roll_joint',
    ]

    mirrored = mirror_joint_targets(names, [0.5, 0.2, 0.3, 0.9, -0.4])

    assert mirrored == pytest.approx([0.9, -0.2, 0.4, 0.5, -0.3])


def test_mirror_joint_targets_rejects_a_missing_counterpart():
    with pytest.raises(ValueError, match='right_elbow_joint'):
        mirror_joint_targets(
            ['waist_pitch_joint', 'left_elbow_joint'], [0.1, 0.2]
        )
    with pytest.raises(ValueError, match='left_shoulder_yaw_joint'):
        mirror_joint_targets(['right_shoulder_yaw_joint'], [0.1])
    # Waist joints are their own counterpart.
    assert mirror_joint_targets(
        ['waist_pitch_joint', 'waist_roll_joint'], [0.1, 0.2]
    ) == pytest.approx([0.1, -0.2])


def test_mirror_joint_targets_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match='2 joint names for 3 positions'):
        mirror_joint_targets(
            ['left_elbow_joint', 'right_elbow_joint'], [0.1, 0.2, 0.3]
        )
    with pytest.raises(ValueError):
        mirror_joint_targets(CONTROLLED_JOINTS, [0.0] * 10)


# --- JAX-free joint constants ---------------------------------------------

def test_joint_constants_do_not_load_jax_and_have_one_definition():
    # In a fresh interpreter: this process may have JAX loaded already.
    script = (
        'import sys\n'
        'import g1_cbf.joints as joints\n'
        'import g1_cbf.mimic\n'
        "loaded = [m for m in sys.modules if m.split('.')[0] == 'jax']\n"
        'assert not loaded, loaded\n'
        'import g1_cbf.jax_kinematics as kinematics\n'
        "assert 'jax' in sys.modules\n"
        'assert kinematics.CONTROLLED_JOINTS is joints.CONTROLLED_JOINTS\n'
        'assert (kinematics.CONTROLLED_JOINT_DEFAULTS\n'
        '        is joints.CONTROLLED_JOINT_DEFAULTS)\n'
        'assert kinematics.N_CONTROLLED_JOINTS == 11\n'
    )
    result = subprocess.run(
        [sys.executable, '-c', script], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_controlled_joints_are_the_eleven_non_wrist_upper_body_joints():
    assert len(CONTROLLED_JOINTS) == 11
    assert CONTROLLED_JOINT_DEFAULTS.shape == (11,)
    assert not any('wrist' in name for name in CONTROLLED_JOINTS)


def test_transform_velocity_mirrors_and_copies_as_target_derivative():
    # Face-to-face mirror (normal along +x): vx flips, vy kept, yaw rate flips.
    mirror = MimicFollower(gain=1.5, mirror=True)
    assert mirror.capture([0.0, 0.0], [2.0, 0.0])
    vel, yaw_rate = mirror.transform_velocity([0.4, -0.2], 0.6)
    assert vel == pytest.approx([-0.6, -0.3])
    assert yaw_rate == pytest.approx(-0.6)

    # Unmirrored: scales linear velocity and keeps yaw rate sign.
    plain = MimicFollower(gain=2.0, mirror=False)
    assert plain.capture([0.0, 0.0], [2.0, 0.0])
    vel, yaw_rate = plain.transform_velocity([0.4, -0.2], 0.6)
    assert vel == pytest.approx([0.8, -0.4])
    assert yaw_rate == pytest.approx(0.6)
