import importlib.util
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from builtin_interfaces.msg import Time
from g1_cbf import tf_pose
from g1_cbf.joints import CONTROLLED_JOINT_DEFAULTS, CONTROLLED_JOINTS
from g1_cbf.mimic import MimicFollower
from g1_cbf_msg.msg import WorkspaceState
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from rclpy.time import Time as RclpyTime
from sensor_msgs.msg import JointState, Joy
from std_msgs.msg import String
from tf2_ros import LookupException


_SCRIPT = Path(__file__).parents[1] / 'scripts' / 'workspace_cmd_vel_node.py'
_SPEC = importlib.util.spec_from_file_location(
    'workspace_cmd_vel_node_script', _SCRIPT
)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


class _Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


def test_planar_reference_point_is_published_in_the_world_frame():
    publisher = _Publisher()
    node = SimpleNamespace(
        _world_frame='world',
        _planar_reference_pub=publisher,
        get_clock=lambda: SimpleNamespace(
            now=lambda: SimpleNamespace(to_msg=lambda: Time(sec=9))
        ),
    )
    target = np.array([1.0, 0.4])
    _MODULE.WorkspaceCmdVelNode._publish_planar_reference(node, target)

    msg = publisher.messages[0]
    assert msg.header.frame_id == 'world'
    assert msg.header.stamp.sec == 9
    assert [msg.point.x, msg.point.y, msg.point.z] == pytest.approx(
        [1.0, 0.4, 0.0]
    )


def test_workspace_to_body_supports_holonomic_motion():
    body = _MODULE.workspace_to_body(np.array([0.5, 0.2]), math.pi / 2)
    assert body == pytest.approx([0.2, -0.5])


def _center_node(goal_facing=False):
    return SimpleNamespace(
        get_clock=lambda: SimpleNamespace(now=lambda: None),
        _last_center_time=None,
        _center_position_deadzone=0.25,
        _center_kp_linear=0.5,
        _center_kd_linear=0.05,
        _center_yaw_deadzone=math.radians(2.0),
        _center_kp_yaw=1.0,
        _center_kd_yaw=0.05,
        _goal_facing=goal_facing,
        _goal_facing_distance=0.5,
        _max_linear_x=1.0,
        _max_reverse_x=0.5,
        _max_linear_y=0.5,
        _max_angular_z=1.0,
    )


def _center_command(node, x, y, yaw):
    return _MODULE.WorkspaceCmdVelNode._center_command(
        node, np.array([x, y]), yaw
    )


def test_center_command_clips_forward_and_reverse_separately():
    node = _center_node()

    # The centre is 5 m ahead, then 5 m behind: the P term asks for 2.5 m/s.
    ahead = _center_command(node, -5.0, 0.0, 0.0)
    behind = _center_command(node, 5.0, 0.0, 0.0)

    assert ahead.linear.x == pytest.approx(1.0)
    assert behind.linear.x == pytest.approx(-0.5)


def test_center_command_turns_back_to_the_captured_heading_by_default():
    # The centre is to the robot's left; without goal facing it strafes
    # there and turns back to heading 0.
    cmd = _center_command(_center_node(), 3.0, 0.0, math.pi / 2)

    assert cmd.linear.x == pytest.approx(0.0)
    assert cmd.linear.y == pytest.approx(0.5)
    assert cmd.angular.z == pytest.approx(-1.0)


def test_goal_facing_turns_toward_the_centre_while_walking_to_it():
    cmd = _center_command(_center_node(goal_facing=True), 3.0, 0.0, math.pi / 2)

    # It keeps walking left toward the centre and turns left to face it.
    assert cmd.linear.x == pytest.approx(0.0)
    assert cmd.linear.y == pytest.approx(0.5)
    assert cmd.angular.z == pytest.approx(1.0)


def test_goal_facing_walks_straight_at_the_centre_while_turning():
    # The centre is behind and slightly left. Clipping each axis would bend
    # the path; scaling keeps the velocity pointed at the centre.
    cmd = _center_command(_center_node(goal_facing=True), 4.0, -1.0, 0.0)

    assert math.atan2(cmd.linear.y, cmd.linear.x) == pytest.approx(
        math.atan2(1.0, -4.0)
    )
    assert cmd.linear.x == pytest.approx(-0.5)
    assert cmd.angular.z == pytest.approx(1.0)


def test_goal_facing_reaches_full_forward_speed_when_facing_the_centre():
    cmd = _center_command(_center_node(goal_facing=True), -5.0, 0.0, 0.0)

    assert cmd.linear.x == pytest.approx(1.0)
    assert cmd.linear.y == pytest.approx(0.0)
    assert cmd.angular.z == pytest.approx(0.0)


def test_goal_facing_zones_outside_half_metre_strafe_and_stop():
    node = _center_node(goal_facing=True)

    # Beyond 0.5 m (at +0.8 m, facing +y): centre is to the left, so it walks
    # left and turns left toward the centre.
    far = _center_command(node, 0.8, 0.0, math.pi / 2)
    assert far.linear.y == pytest.approx(0.4)
    assert far.angular.z == pytest.approx(1.0)

    # Within 0.5 m and beyond 0.25 m (at +0.4 m, facing +y): faces workspace +x
    # (turns right toward yaw=0) while strafing to the centre.
    near = _center_command(node, 0.4, 0.0, math.pi / 2)
    assert near.linear.x == pytest.approx(0.0)
    assert near.linear.y == pytest.approx(0.2)
    assert near.angular.z == pytest.approx(-1.0)

    # Within 0.25 m: linear velocity stops; aligns to workspace +x if outside
    # +-2 deg, and stops completely once within +-2 deg.
    turning_at_goal = _center_command(node, 0.2, 0.0, math.radians(10.0))
    assert (turning_at_goal.linear.x, turning_at_goal.linear.y) == (0.0, 0.0)
    assert turning_at_goal.angular.z == pytest.approx(-math.radians(10.0))

    arrived = _center_command(node, 0.2, 0.0, math.radians(1.5))
    assert (arrived.linear.x, arrived.linear.y, arrived.angular.z) == (
        0.0, 0.0, 0.0,
    )


def test_limit_planar_velocity_keeps_direction_and_per_direction_limits():
    forward = _MODULE.limit_planar_velocity(np.array([2.0, 0.5]), 0.5, 1.0, 0.5)
    reverse = _MODULE.limit_planar_velocity(np.array([-2.0, 0.0]), 0.5, 1.0, 0.5)
    inside = _MODULE.limit_planar_velocity(np.array([0.2, -0.1]), 0.5, 1.0, 0.5)

    assert forward == pytest.approx([1.0, 0.25])
    assert reverse == pytest.approx([-0.5, 0.0])
    assert inside == pytest.approx([0.2, -0.1])


class _Clock:
    def __init__(self, seconds=100.0):
        self.seconds = seconds

    def now(self):
        return RclpyTime(seconds=self.seconds)

    def advance(self, seconds):
        self.seconds += seconds


def _quat(roll=0.0, yaw=0.0):
    """Quaternion (x, y, z, w) of a roll about x followed by a yaw about z."""
    return np.array([
        math.cos(yaw / 2) * math.sin(roll / 2),
        math.sin(yaw / 2) * math.sin(roll / 2),
        math.sin(yaw / 2) * math.cos(roll / 2),
        math.cos(yaw / 2) * math.cos(roll / 2),
    ])


class _TfBuffer:
    """Stands in for the tf2 Buffer; holds the transforms that were set."""

    def __init__(self):
        self.transforms = {}
        self.calls = []

    def set(self, target, source, translation=(0.0, 0.0, 0.0), yaw=0.0,
            roll=0.0):
        self.transforms[(target, source)] = (
            np.array(translation, dtype=float), _quat(roll, yaw)
        )

    def lookup_transform(self, target, source, time):
        # No timeout argument: the node must not block on a missing frame.
        self.calls.append((target, source, time))
        if (target, source) not in self.transforms:
            raise LookupException(
                f'"{source}" passed to lookupTransform does not exist'
            )
        translation, quat = self.transforms[(target, source)]
        msg = TransformStamped()
        msg.header.frame_id = target
        msg.child_frame_id = source
        (
            msg.transform.translation.x,
            msg.transform.translation.y,
            msg.transform.translation.z,
        ) = (float(value) for value in translation)
        (
            msg.transform.rotation.x,
            msg.transform.rotation.y,
            msg.transform.rotation.z,
            msg.transform.rotation.w,
        ) = (float(value) for value in quat)
        return msg


class _Lookup:
    """Stands in for TfPoseLookup; poses are stamped when they are set."""

    def __init__(self, clock, description, buffer=None):
        self._clock = clock
        self._description = description
        self.buffer = buffer
        self.pose = None

    def set(self, x, y, yaw):
        self.pose = tf_pose.FramePose(
            position=np.array([x, y, 0.8]),
            quat=np.array([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]),
            stamp=self._clock.now(),
        )

    def lookup(self):
        if self.pose is None:
            return None, 'no transform'
        return self.pose, ''

    def age_sec(self, pose):
        return (self._clock.now() - pose.stamp).nanoseconds * 1e-9

    def describe(self):
        return self._description


def _node(workspace_enabled=True, workspace_cbf_available=True,
          mimic_upper_body=False, mirror=False):
    """A node without ROS. mirror is off unless a test is about it.

    The parameter defaults to true; most tests here are about behaviour that
    does not depend on it and read more easily as a plain world-frame copy.
    """
    cls = _MODULE.WorkspaceCmdVelNode
    node = cls.__new__(cls)
    clock = _Clock()
    node.clock = clock
    node.warnings = []
    node.get_clock = lambda: clock
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_args, **_kwargs: None,
        warn=lambda message, **_kwargs: node.warnings.append(message),
    )
    node._rate_hz = 50.0
    node._world_frame = 'world'
    node._authority = _MODULE.AUTHORITY_JOYSTICK
    node._orchestrator_required = True
    node._orchestrator_state = 'control'
    node._buttons_armed = True
    node._last_center_button = False
    node._last_mimic_button = False
    node._workspace_enabled = workspace_enabled
    node._workspace_cbf_available = workspace_cbf_available
    node._capture_pending = False
    node._capture_pause = False
    node._workspace_generation = 0
    node._await_tf_stamp_ns = None
    node._latest_joy_cmd = Twist()
    node._last_joy_cmd_time = None
    node._joy_cmd_timeout_sec = 0.5
    node._tf_stale_timeout_sec = 0.5
    node._human_pose_timeout_sec = 0.5
    node._max_linear_x = 1.0
    node._max_reverse_x = 0.5
    node._max_linear_y = 0.5
    node._max_angular_z = 1.0
    node._mimic_kp_linear = 1.5
    node._mimic_kd_linear = 0.05
    node._mimic_kff_linear = 0.0
    node._mimic_kp_yaw = 1.5
    node._mimic_kd_yaw = 0.05
    node._mimic_kff_yaw = 0.0
    node._mimic_position_deadzone = 0.05
    node._mimic_yaw_deadzone = math.radians(5.0)
    node._mirror = mirror
    node._mimic = MimicFollower(mirror=mirror)
    node._mimic_reanchor_due = False
    node._human_position = None
    node._human_quat = None
    node._human_frame = ''
    node._human_pose_time = None
    node._human_pose_stamp = None
    node.human_stamp_ns = 1_700_000_000_000_000_000
    node._mimic_upper_body = mimic_upper_body
    node._mimic_neutral_publish_sec = 0.5
    node._neutral_ticks_left = 0
    node._neutral_joint_names = list(CONTROLLED_JOINTS)
    node._neutral_positions = [float(v) for v in CONTROLLED_JOINT_DEFAULTS]
    node._reset_center_history()
    node._reset_mimic_history()
    node.tf = _TfBuffer()
    node._pose_lookup = _Lookup(clock, 'workspace -> pelvis', node.tf)
    node._world_pose_lookup = _Lookup(clock, 'world -> pelvis')
    node._cmd_pub = _Publisher()
    node._authority_pub = _Publisher()
    node._planar_reference_pub = _Publisher()
    node._upper_body_pub = _Publisher() if mimic_upper_body else None
    return node


def _joy(*buttons, axes=None):
    msg = Joy()
    msg.axes = list(axes) if axes is not None else [0.0] * 8
    msg.buttons = [0] * 11
    for button in buttons:
        msg.buttons[button] = 1
    return msg


def _press(node, *buttons):
    node._joy_cb(_joy(*buttons))
    node._joy_cb(_joy())


def _human(node, x, y, yaw, new_stamp=True, frame='world', z=0.9):
    msg = PoseStamped()
    msg.header.frame_id = frame
    # A stamp from another machine's clock: only whether it changed and the
    # receipt time count.
    if new_stamp:
        node.human_stamp_ns += 33_000_000
    msg.header.stamp.sec = node.human_stamp_ns // 1_000_000_000
    msg.header.stamp.nanosec = node.human_stamp_ns % 1_000_000_000
    msg.pose.position.x = float(x)
    msg.pose.position.y = float(y)
    msg.pose.position.z = float(z)
    msg.pose.orientation.z = math.sin(yaw / 2)
    msg.pose.orientation.w = math.cos(yaw / 2)
    node._human_pose_cb(msg)


def _robot(node, x, y, yaw):
    node._world_pose_lookup.set(x, y, yaw)


def _tick(node):
    node._tick()
    return node._cmd_pub.messages[-1]


def _advance(node, seconds):
    """Let time pass with the robot standing where it is, TF still fresh."""
    node.clock.advance(seconds)
    pose = node._world_pose_lookup.pose
    if pose is not None:
        pose.stamp = node.clock.now()


def _human_world(node):
    """The human pose the node would use now: (xy, yaw) or None."""
    return node._human_pose_in_world()[0]


def _mimic_node(human=(5.0, 5.0, 0.0), robot=(1.0, 2.0, 0.0), **kwargs):
    """A node in mimic; by default both face world +x, 5 m apart."""
    node = _node(**kwargs)
    _human(node, *human)
    _robot(node, *robot)
    _press(node, _MODULE.BUTTON_MIMIC)
    assert node._authority == _MODULE.AUTHORITY_MIMIC
    return node


def _velocity(cmd):
    return [cmd.linear.x, cmd.linear.y, cmd.angular.z]


def test_mimic_button_toggles_and_holding_does_not_retoggle():
    node = _node()
    _human(node, 0.0, 0.0, 0.0)
    _robot(node, 0.0, 0.0, 0.0)

    node._joy_cb(_joy(1))
    assert node._authority == _MODULE.AUTHORITY_MIMIC
    assert node._mimic.active
    node._joy_cb(_joy(1))
    assert node._authority == _MODULE.AUTHORITY_MIMIC
    node._joy_cb(_joy())
    assert node._authority == _MODULE.AUTHORITY_MIMIC

    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK
    assert not node._mimic.active
    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_MIMIC


def test_mimic_outranks_center_and_ignores_the_center_button():
    node = _node()
    _human(node, 0.0, 0.0, 0.0)
    _robot(node, 0.0, 0.0, 0.0)

    _press(node, 0)
    assert node._authority == _MODULE.AUTHORITY_CENTER
    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_MIMIC
    _press(node, 0)
    assert node._authority == _MODULE.AUTHORITY_MIMIC

    # Leaving mimic goes to the joystick, not back to the centre.
    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK

    # Mimic wins when both rising edges arrive in one sample.
    _press(node, 0, 1)
    assert node._authority == _MODULE.AUTHORITY_MIMIC


def test_center_button_still_toggles_center_from_the_joystick():
    node = _node()
    _press(node, 0)
    assert node._authority == _MODULE.AUTHORITY_CENTER
    _press(node, 0)
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK


def test_mimic_capture_is_rejected_without_a_fresh_human_pose():
    node = _node()
    _robot(node, 0.0, 0.0, 0.0)

    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK
    assert 'human/pose' in node.warnings[-1]

    _human(node, 0.0, 0.0, 0.0)
    node.clock.advance(0.6)
    _robot(node, 0.0, 0.0, 0.0)
    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK
    assert not node._mimic.active
    assert len(node.warnings) == 2


def test_mimic_capture_is_rejected_without_a_fresh_world_pose():
    node = _node()
    _human(node, 0.0, 0.0, 0.0)

    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK
    assert 'world -> pelvis unavailable' in node.warnings[-1]

    _robot(node, 0.0, 0.0, 0.0)
    node.clock.advance(0.6)
    _human(node, 0.0, 0.0, 0.0)
    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK
    assert 'stale' in node.warnings[-1]

    _robot(node, float('nan'), 0.0, 0.0)
    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK
    assert 'non-finite' in node.warnings[-1]


def test_rejected_mimic_capture_keeps_center_authority():
    node = _node()
    _press(node, 0)
    assert node._authority == _MODULE.AUTHORITY_CENTER

    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_CENTER
    assert len(node.warnings) == 1


def test_mimic_does_not_need_the_workspace():
    node = _node(workspace_enabled=False, workspace_cbf_available=False)
    _human(node, 0.0, 0.0, 0.0)
    _robot(node, 0.0, 0.0, 0.0)

    _press(node, 0)
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK
    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_MIMIC
    # Nothing would filter the base velocity against humans, so the base is
    # not moved in that case.
    assert len(node.warnings) == 1
    assert 'without the workspace CBF' in node.warnings[0]
    assert 'the base stays still' in node.warnings[0]


def test_mimic_without_the_workspace_keeps_the_base_still():
    node = _node(workspace_enabled=False, mimic_upper_body=True)
    _human(node, 5.0, 5.0, 0.0)
    _robot(node, 0.0, 0.0, 0.0)
    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_MIMIC

    # Neither the displacement nor the heading reaches the base.
    _human(node, 5.3, 5.2, 1.0)
    assert _velocity(_tick(node)) == pytest.approx((0.0, 0.0, 0.0))

    # The upper body is still copied.
    node._human_targets_cb(JointState(
        name=list(CONTROLLED_JOINTS),
        position=[0.1] * len(CONTROLLED_JOINTS),
    ))
    assert len(node._upper_body_pub.messages) == 1


def test_enabling_the_workspace_during_mimic_starts_from_where_they_are():
    node = _node(workspace_enabled=False)
    _human(node, 5.0, 5.0, 0.0)
    _robot(node, 0.0, 0.0, 0.0)
    _press(node, 1)
    _human(node, 5.3, 5.0, 0.0)
    assert _velocity(_tick(node)) == pytest.approx((0.0, 0.0, 0.0))

    # The 0.3 m walked while the base was held is not caught up on.
    node._workspace_state_cb(_workspace_state(1, True, stamp_sec=12))
    _human(node, 5.3, 5.0, 0.0)
    assert _velocity(_tick(node)) == pytest.approx((0.0, 0.0, 0.0))
    _human(node, 5.5, 5.0, 0.0)
    assert _velocity(_tick(node))[0] == pytest.approx(0.3)


def test_mimic_with_the_workspace_enabled_does_not_warn():
    node = _mimic_node()
    assert node.warnings == []


def test_center_button_is_ignored_when_workspace_disabled():
    node = _node(workspace_enabled=False)
    _press(node, 0)
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK


def test_center_button_is_ignored_when_workspace_cbf_is_unavailable():
    node = _node(workspace_cbf_available=False)
    _press(node, 0)
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK


def test_button_three_does_not_locally_infer_workspace_pending_state():
    node = _mimic_node()
    _press(node, 3)
    assert not node._capture_pause
    assert node._authority == _MODULE.AUTHORITY_MIMIC


def test_joystick_axes_never_change_authority():
    node = _node()
    node._joy_cb(_joy(axes=[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]))
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK


def _workspace_state(generation, enabled, capture_pending=False, stamp_sec=0):
    msg = WorkspaceState()
    msg.header.stamp.sec = stamp_sec
    msg.generation = generation
    msg.enabled = enabled
    msg.capture_pending = capture_pending
    return msg


def test_workspace_pending_and_generation_reset_behavior():
    node = _node()
    node._authority = _MODULE.AUTHORITY_CENTER

    node._workspace_state_cb(_workspace_state(0, False, capture_pending=True))
    assert node._authority == _MODULE.AUTHORITY_CENTER
    assert node._capture_pause

    node._workspace_state_cb(_workspace_state(1, True, stamp_sec=12))
    assert node._authority == _MODULE.AUTHORITY_CENTER
    assert not node._capture_pause
    assert node._await_tf_stamp_ns == 12_000_000_000

    node._workspace_state_cb(_workspace_state(1, False))
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK


def test_workspace_changes_do_not_end_or_move_mimic():
    node = _mimic_node()
    _human(node, 5.2, 5.0, 0.0)
    before = _velocity(_tick(node))
    assert before[0] == pytest.approx(0.3)

    node._workspace_state_cb(_workspace_state(0, False, capture_pending=True))
    node._workspace_state_cb(_workspace_state(1, True, stamp_sec=12))
    assert node._authority == _MODULE.AUTHORITY_MIMIC
    # Neither the capture pause nor the wait for the new workspace TF applies:
    # mimic works in the world frame.
    assert _velocity(_tick(node)) == pytest.approx(before)

    assert not node.warnings
    node._workspace_state_cb(_workspace_state(1, False))
    assert node._authority == _MODULE.AUTHORITY_MIMIC
    # Mimic stays on, but without the workspace the base is held.
    assert _velocity(_tick(node)) == pytest.approx((0.0, 0.0, 0.0))
    assert len(node.warnings) == 1
    assert 'Workspace CBF off during mimic' in node.warnings[0]


def test_control_transition_restores_joystick_and_requires_button_rearm():
    node = _mimic_node()
    node._orchestrator_state_cb(String(data='neutral'))
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK
    assert not node._mimic.active
    node._orchestrator_state_cb(String(data='control'))
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK
    assert not node._buttons_armed

    # A held mimic button at the transition cannot seize authority.
    node._joy_cb(_joy(1))
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK
    node._joy_cb(_joy())
    assert node._buttons_armed
    node._joy_cb(_joy(1))
    assert node._authority == _MODULE.AUTHORITY_MIMIC


def test_mimic_is_unavailable_outside_control():
    node = _node()
    _human(node, 0.0, 0.0, 0.0)
    _robot(node, 0.0, 0.0, 0.0)
    node._orchestrator_state_cb(String(data='neutral'))

    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]


def test_human_pose_keeps_xy_yaw_and_receipt_time():
    node = _node()
    _human(node, 1.5, -2.5, math.radians(100.0))

    xy, yaw = _human_world(node)
    assert xy == pytest.approx([1.5, -2.5])
    assert yaw == pytest.approx(math.radians(100.0))
    assert node._human_pose_time.nanoseconds == 100_000_000_000

    node.clock.advance(0.5)
    assert _human_world(node) is not None
    node.clock.advance(0.01)
    pose, reason = node._human_pose_in_world()
    assert pose is None
    assert reason == 'no fresh /human/pose'


def test_repeated_human_pose_stamp_is_not_new_data():
    node = _node()
    _human(node, 1.0, 0.0, 0.0)

    # The producer repeats its last result after it has lost the human.
    node.clock.advance(0.3)
    _human(node, 9.0, 9.0, 1.0, new_stamp=False)
    assert _human_world(node)[0] == pytest.approx([1.0, 0.0])
    assert node._human_pose_time.nanoseconds == 100_000_000_000
    node.clock.advance(0.3)
    _human(node, 9.0, 9.0, 1.0, new_stamp=False)
    assert _human_world(node) is None

    _human(node, 2.0, 0.0, 0.0)
    assert _human_world(node)[0] == pytest.approx([2.0, 0.0])


def test_invalid_human_pose_is_not_stored():
    node = _node()
    _human(node, float('nan'), 0.0, 0.0)
    assert node._human_pose_time is None
    # The height takes part in the transform into the world frame.
    _human(node, 0.0, 0.0, 0.0, z=float('inf'))
    assert node._human_pose_time is None

    msg = PoseStamped()
    msg.pose.orientation.w = 0.0
    node._human_pose_cb(msg)
    assert node._human_pose_time is None

    # An unnormalised yaw-only quaternion still gives the heading.
    msg.pose.orientation.z = 2.0 * math.sin(0.4)
    msg.pose.orientation.w = 2.0 * math.cos(0.4)
    node._human_pose_cb(msg)
    assert _human_world(node)[1] == pytest.approx(0.8)


def test_human_pose_in_the_world_frame_needs_no_tf():
    node = _node()

    # No transform is set, so any lookup would fail.
    for frame in ('world', '/world', ''):
        _human(node, 1.5, -2.5, 0.7, frame=frame)
        xy, yaw = _human_world(node)
        assert xy == pytest.approx([1.5, -2.5])
        assert yaw == pytest.approx(0.7)
    assert node.tf.calls == []


def test_human_pose_in_another_frame_is_transformed_into_the_world():
    node = _node()
    # fusion_world sits at (1, 2) in the world, turned 90 degrees left.
    node.tf.set(
        'world', 'fusion_world', translation=(1.0, 2.0, 0.5),
        yaw=math.pi / 2,
    )

    _human(node, 3.0, 0.5, math.radians(20.0), frame='fusion_world')
    xy, yaw = _human_world(node)

    assert xy == pytest.approx([0.5, 5.0])
    assert yaw == pytest.approx(math.radians(110.0))
    # The latest transform, into the world frame, without a timeout.
    target, source, time = node.tf.calls[-1]
    assert (target, source) == ('world', 'fusion_world')
    assert time.nanoseconds == 0


def test_human_pose_transform_is_looked_up_when_the_pose_is_used():
    node = _node()
    node.tf.set('world', 'fusion_world', translation=(1.0, 0.0, 0.0))
    _human(node, 3.0, 0.0, 0.0, frame='fusion_world')
    assert _human_world(node)[0] == pytest.approx([4.0, 0.0])

    # The frame is re-anchored after the pose arrived.
    node.tf.set('world', 'fusion_world', translation=(0.0, 2.0, 0.0))
    assert _human_world(node)[0] == pytest.approx([3.0, 2.0])


def test_tilted_human_frame_uses_the_full_transform():
    node = _node()
    tilt = math.radians(10.0)
    node.tf.set('world', 'fusion_world', roll=tilt)

    # One metre along +y and one metre up, facing +y.
    _human(node, 0.0, 1.0, math.pi / 2, frame='fusion_world', z=1.0)
    xy, yaw = _human_world(node)

    # The height leans into the world xy; the heading is the horizontal
    # direction of the tilted heading vector.
    assert xy == pytest.approx([0.0, math.cos(tilt) - math.sin(tilt)])
    assert yaw == pytest.approx(math.pi / 2)

    # A yaw taken from the composed quaternion alone would be off here.
    node.tf.set('world', 'fusion_world', roll=math.radians(40.0))
    _human(node, 0.0, 0.0, math.radians(45.0), frame='fusion_world')
    _, yaw = _human_world(node)
    assert yaw == pytest.approx(
        math.atan2(math.cos(math.radians(40.0)), 1.0)
    )


def test_human_pose_without_its_transform_is_unusable():
    node = _node()
    _human(node, 3.0, 0.0, 0.0, frame='fusion_world')

    pose, reason = node._human_pose_in_world()
    assert pose is None
    assert 'world -> fusion_world' in reason

    node.tf.set(
        'world', 'fusion_world', translation=(float('nan'), 0.0, 0.0)
    )
    pose, reason = node._human_pose_in_world()
    assert pose is None
    assert 'world -> fusion_world' in reason
    assert 'non-finite' in reason


def test_mimic_capture_is_rejected_without_the_human_frame_transform():
    node = _node()
    _robot(node, 0.0, 0.0, 0.0)
    _human(node, 3.0, 0.0, 0.0, frame='fusion_world')

    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK
    assert not node._mimic.active
    assert 'Mimic rejected' in node.warnings[-1]
    assert 'world -> fusion_world' in node.warnings[-1]

    node.tf.set('world', 'fusion_world', translation=(1.0, 0.0, 0.0))
    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_MIMIC


def test_mimic_follows_a_human_tracked_in_another_frame():
    node = _node()
    node.tf.set(
        'world', 'fusion_world', translation=(1.0, 2.0, 0.0),
        yaw=math.pi / 2,
    )
    # In the world the human stands at (1, 5) and faces +x, like the robot.
    _human(node, 3.0, 0.0, -math.pi / 2, frame='fusion_world')
    _robot(node, 1.0, 2.0, 0.0)
    _press(node, 1)
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]

    # 0.2 m along fusion_world -y is 0.2 m along world +x: forward.
    _human(node, 3.0, -0.2, -math.pi / 2, frame='fusion_world')
    assert _velocity(_tick(node)) == pytest.approx([0.3, 0.0, 0.0])
    reference = node._planar_reference_pub.messages[-1]
    assert reference.header.frame_id == 'world'
    assert [reference.point.x, reference.point.y] == pytest.approx([1.2, 2.0])


def test_losing_the_human_frame_transform_pauses_mimic_and_reanchors():
    node = _node()
    node.tf.set('world', 'fusion_world', translation=(1.0, 0.0, 0.0))
    _human(node, 4.0, 5.0, 0.0, frame='fusion_world')
    _robot(node, 1.0, 2.0, 0.0)
    _press(node, 1)
    _human(node, 4.2, 5.0, 0.0, frame='fusion_world')
    assert _tick(node).linear.x == pytest.approx(0.3)

    del node.tf.transforms[('world', 'fusion_world')]
    _human(node, 4.4, 5.0, 0.0, frame='fusion_world')
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]
    assert 'Mimic paused' in node.warnings[-1]
    assert 'world -> fusion_world' in node.warnings[-1]
    assert node._authority == _MODULE.AUTHORITY_MIMIC

    # Back, with the frame somewhere else: nothing to catch up on.
    _advance(node, 0.3)
    node.tf.set('world', 'fusion_world', translation=(2.0, 0.0, 0.0))
    _human(node, 4.4, 5.0, 0.0, frame='fusion_world')
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]
    _human(node, 4.6, 5.0, 0.0, frame='fusion_world')
    assert _velocity(_tick(node)) == pytest.approx([0.3, 0.0, 0.0])


def test_mimic_holds_still_until_the_human_moves():
    node = _mimic_node()

    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]
    reference = node._planar_reference_pub.messages[-1]
    assert reference.header.frame_id == 'world'
    assert [reference.point.x, reference.point.y] == pytest.approx([1.0, 2.0])


def test_mimic_copies_the_world_displacement_in_the_robot_body_frame():
    # Both face world +x.
    node = _mimic_node()

    _human(node, 5.2, 5.0, 0.0)
    forward = _tick(node)
    reference = node._planar_reference_pub.messages[-1]
    assert [reference.point.x, reference.point.y] == pytest.approx([1.2, 2.0])
    assert _velocity(forward) == pytest.approx([0.3, 0.0, 0.0])

    _human(node, 5.0, 5.2, 0.0)
    left = _tick(node)
    assert _velocity(left) == pytest.approx([0.0, 0.3, 0.0])

    # Once both have turned around, the same world error is behind the
    # robot: the error is rotated by its current heading.
    _robot(node, 1.0, 2.0, math.pi)
    _human(node, 5.2, 5.0, math.pi)
    turned = _tick(node)
    assert [turned.linear.x, turned.linear.y] == pytest.approx([-0.3, 0.0])


def test_headings_at_the_toggle_do_not_rotate_the_displacement():
    # The human faces +x and the robot +y when mimic starts. Positions are
    # copied in the world frame all the same.
    node = _mimic_node(robot=(1.0, 2.0, math.pi / 2))

    _human(node, 5.2, 5.0, 0.0)
    cmd = _tick(node)

    reference = node._planar_reference_pub.messages[-1]
    assert [reference.point.x, reference.point.y] == pytest.approx([1.2, 2.0])
    # World +x is to the right of a robot that faces +y.
    assert [cmd.linear.x, cmd.linear.y] == pytest.approx([0.0, -0.3])


def test_robot_turns_to_the_human_world_heading_right_after_the_toggle():
    # The heading is absolute: the robot (facing +y) is 90 degrees left of
    # the human (facing +x) and turns right at once, although nobody moved.
    node = _mimic_node(robot=(1.0, 2.0, math.pi / 2))

    cmd = _tick(node)
    assert [cmd.linear.x, cmd.linear.y] == [0.0, 0.0]
    assert cmd.angular.z == pytest.approx(-1.0)

    # The turn is toward the human's heading by the short way, whatever the
    # two headings at the toggle are.
    node = _mimic_node(
        human=(5.0, 5.0, math.radians(100.0)),
        robot=(1.0, 2.0, math.radians(80.0)),
    )
    assert _tick(node).angular.z == pytest.approx(1.5 * math.radians(20.0))
    node = _mimic_node(
        human=(5.0, 5.0, math.radians(-170.0)),
        robot=(1.0, 2.0, math.radians(160.0)),
    )
    assert _tick(node).angular.z == pytest.approx(1.5 * math.radians(30.0))


def test_mimic_velocity_is_scaled_into_the_limits_keeping_direction():
    node = _mimic_node()

    _human(node, 5.0 + 0.4, 5.0, 0.0)
    assert _velocity(_tick(node))[0] == pytest.approx(0.6)

    # A walk of 2 m/s ahead and 0.5 m/s to the left stays under the jump
    # limits; the error grows far beyond what the velocity limits allow.
    node = _mimic_node()
    for step in range(1, 6):
        _advance(node, 0.1)
        _human(node, 5.0 + 0.2 * step, 5.0 + 0.05 * step, 0.0)
        ahead = _tick(node)
    assert [ahead.linear.x, ahead.linear.y] == pytest.approx([1.0, 0.25])

    node = _mimic_node()
    for step in range(1, 6):
        _advance(node, 0.1)
        _human(node, 5.0 - 0.2 * step, 5.0, 0.0)
        behind = _tick(node)
    assert [behind.linear.x, behind.linear.y] == pytest.approx([-0.5, 0.0])


def test_mimic_damps_with_the_measured_robot_velocity():
    node = _mimic_node(robot=(0.0, 0.0, 0.0))
    _human(node, 5.2, 5.0, 0.0)
    _tick(node)

    # The robot moved 0.01 m in 0.02 s: 0.5 m/s toward the target.
    node.clock.advance(0.02)
    _robot(node, 0.01, 0.0, 0.0)
    _human(node, 5.2, 5.0, 0.0)
    cmd = _tick(node)

    assert cmd.linear.x == pytest.approx(1.5 * 0.19 - 0.05 * 0.5)


def test_mimic_position_deadzone_and_yaw_tracking():
    node = _mimic_node()

    _human(node, 5.03, 5.0, math.radians(3.0))
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]

    _human(node, 5.03, 5.0, math.radians(30.0))
    cmd = _tick(node)
    assert cmd.linear.x == 0.0
    assert cmd.angular.z == pytest.approx(1.5 * math.radians(30.0))

    _advance(node, 0.3)
    _human(node, 5.03, 5.0, math.radians(60.0))
    assert _tick(node).angular.z == pytest.approx(1.0)
    # Back the other way.
    for degrees in (30.0, 0.0, -30.0, -60.0):
        _advance(node, 0.3)
        _human(node, 5.03, 5.0, math.radians(degrees))
        cmd = _tick(node)
    assert cmd.angular.z == pytest.approx(-1.0)


def test_mimic_yaw_error_takes_the_short_way_across_the_wrap():
    node = _mimic_node(
        human=(0.0, 0.0, math.radians(175.0)),
        robot=(0.0, 0.0, math.radians(175.0)),
    )

    # The human faces -170 degrees: 15 degrees to the left through the wrap,
    # not 345 to the right.
    _human(node, 0.0, 0.0, math.radians(-170.0))
    assert _tick(node).angular.z == pytest.approx(1.5 * math.radians(15.0))


def test_heading_noise_about_180_degrees_does_not_flip_the_turn():
    # The human faces the opposite way to the robot, and the measured
    # heading wobbles across the wrap.
    node = _mimic_node(human=(5.0, 5.0, math.radians(179.0)))

    rates = []
    for degrees in (179.0, -179.0, 178.0, -177.0, 180.0, -178.0):
        _advance(node, 0.02)
        _human(node, 5.0, 5.0, math.radians(degrees))
        rates.append(_tick(node).angular.z)

    assert rates == pytest.approx([1.0] * 6)


def test_human_heading_step_is_followed_not_reanchored():
    # The heading is absolute, so there is nothing a step could re-anchor.
    node = _mimic_node()

    _human(node, 5.0, 5.0, math.radians(60.0))
    assert _velocity(_tick(node)) == pytest.approx([0.0, 0.0, 1.0])
    _advance(node, 0.3)
    _human(node, 5.0, 5.0, math.radians(80.0))
    assert _tick(node).angular.z == pytest.approx(1.0)
    # The robot gets there and stops.
    _robot(node, 1.0, 2.0, math.radians(80.0))
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]


def test_stale_human_pose_pauses_mimic_and_reanchors_when_it_returns():
    node = _mimic_node()
    _human(node, 5.2, 5.0, 0.0)
    assert _tick(node).linear.x == pytest.approx(0.3)

    node.clock.advance(0.6)
    _robot(node, 1.0, 2.1, 0.0)
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]
    assert 'human/pose' in node.warnings[-1]
    assert node._authority == _MODULE.AUTHORITY_MIMIC

    # The human reappears two metres away: nothing to catch up on.
    _human(node, 7.0, 6.0, 0.0)
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]
    reference = node._planar_reference_pub.messages[-1]
    assert [reference.point.x, reference.point.y] == pytest.approx([1.0, 2.1])

    # From there it follows again.
    _human(node, 7.2, 6.0, 0.0)
    assert _velocity(_tick(node)) == pytest.approx([0.3, 0.0, 0.0])


def test_reanchor_after_a_gap_does_not_reset_the_heading():
    node = _mimic_node()

    node.clock.advance(0.6)
    _robot(node, 1.0, 2.0, 0.0)
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]

    # The human reappears elsewhere and turned 30 degrees: the position
    # starts over, the heading is still the human's world heading.
    _human(node, 7.0, 6.0, math.radians(30.0))
    cmd = _tick(node)
    assert [cmd.linear.x, cmd.linear.y] == [0.0, 0.0]
    assert cmd.angular.z == pytest.approx(1.5 * math.radians(30.0))


def test_stale_world_pose_pauses_mimic_and_reanchors_when_it_returns():
    node = _mimic_node()

    node.clock.advance(0.6)
    _human(node, 5.3, 5.0, 0.0)
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]
    assert 'stale' in node.warnings[-1]

    _robot(node, 3.0, 3.0, 0.0)
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]
    _human(node, 5.5, 5.0, 0.0)
    assert _velocity(_tick(node)) == pytest.approx([0.3, 0.0, 0.0])


def test_human_position_jump_reanchors_instead_of_chasing():
    node = _mimic_node()

    _human(node, 6.0, 5.0, 0.0)
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]
    # Motion right after the jump is still part of it.
    _human(node, 6.2, 5.0, 0.0)
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]
    _advance(node, 0.3)
    _human(node, 6.4, 5.0, 0.0)
    assert _velocity(_tick(node)) == pytest.approx([0.3, 0.0, 0.0])


def _commanded(node, poses, dt):
    """Feed human poses dt apart; return the commands of each tick."""
    commands = []
    for x, y, yaw in poses:
        _advance(node, dt)
        _human(node, x, y, yaw)
        commands.append(_tick(node))
    return commands


def test_rate_limited_position_jump_reanchors_instead_of_chasing():
    # human_mapping limits its pelvis to 3 m/s, so a 3 m tracking jump
    # arrives as thirty 0.1 m steps at 30 Hz, each far below mimic_max_jump.
    node = _mimic_node()
    dt = 1.0 / 30.0
    glide = [(5.0 + 0.1 * step, 5.0, 0.0) for step in range(1, 31)]
    settled = [(8.0, 5.0, 0.0)] * 15

    commands = _commanded(node, glide + settled, dt)

    # It starts to follow for the 0.2 s the jump takes to show, then holds.
    assert sum(cmd.linear.x for cmd in commands) * dt < 0.1
    assert all(_velocity(cmd) == [0.0, 0.0, 0.0] for cmd in commands[6:])
    reference = node._planar_reference_pub.messages[-1]
    assert [reference.point.x, reference.point.y] == pytest.approx([1.0, 2.0])

    # Afterwards it follows from where the human ended up.
    _advance(node, dt)
    _human(node, 8.2, 5.0, 0.0)
    assert _velocity(_tick(node)) == pytest.approx([0.3, 0.0, 0.0])


def test_walking_human_is_followed_without_reanchoring():
    node = _mimic_node()
    dt = 1.0 / 30.0
    # 1.5 m/s for a second while turning at 90 degrees per second.
    walk = [
        (5.0 + 0.05 * step, 5.0, math.radians(3.0 * step))
        for step in range(1, 31)
    ]

    commands = _commanded(node, walk, dt)

    assert all(cmd.linear.x > 0.0 for cmd in commands[1:])
    assert commands[-1].linear.x == pytest.approx(1.0)
    assert commands[-1].angular.z == pytest.approx(1.0)


def test_target_lead_over_the_robot_is_capped():
    node = _mimic_node()
    # The human walks 3 m forward at 1 m/s while the robot stands still.
    walk = [(5.0 + 0.1 * step, 5.0, 0.0) for step in range(1, 31)]
    _commanded(node, walk, 0.1)

    reference = node._planar_reference_pub.messages[-1]
    assert [reference.point.x, reference.point.y] == pytest.approx([2.0, 2.0])

    # One metre on, the robot has nothing left to catch up on.
    _robot(node, 2.0, 2.0, 0.0)
    _human(node, 8.0, 5.0, 0.0)
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]


def test_human_turning_faster_than_the_robot_keeps_the_turn_direction():
    node = _mimic_node()
    # 195 degrees to the left at 150 degrees per second, robot standing: the
    # target passes 180 degrees from the robot, where the short way to it
    # becomes a right turn.
    turn = [
        (5.0, 5.0, math.radians(15.0 * step)) for step in range(1, 14)
    ]

    commands = _commanded(node, turn, 0.1)

    assert all(cmd.angular.z > 0.0 for cmd in commands)
    assert commands[-1].angular.z == pytest.approx(1.0)

    # The heading is absolute, so nothing of the turn is dropped: once the
    # robot has turned all the way, it is done.
    _robot(node, 1.0, 2.0, math.radians(195.0))
    _human(node, 5.0, 5.0, math.radians(195.0))
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]

    # A target less than 150 degrees away is reached the short way round.
    _advance(node, 0.1)
    _human(node, 5.0, 5.0, math.radians(75.0))
    assert _tick(node).angular.z == pytest.approx(-1.0)


def test_frozen_human_pose_pauses_mimic_and_reanchors_on_new_data():
    node = _mimic_node()
    _human(node, 5.2, 5.0, 0.0)
    assert _tick(node).linear.x == pytest.approx(0.3)

    # The producer keeps repeating that pose; it is stale after 0.5 s.
    for _ in range(6):
        _advance(node, 0.1)
        _human(node, 5.2, 5.0, 0.0, new_stamp=False)
        cmd = _tick(node)
    assert _velocity(cmd) == [0.0, 0.0, 0.0]
    assert 'human/pose' in node.warnings[-1]

    # The human is tracked again 0.4 m away: under the jump limit, and still
    # not something to catch up on.
    _advance(node, 0.3)
    _human(node, 5.6, 5.0, 0.0)
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]


def _mirror_node(human=(0.0, 0.0, 0.0), robot=(2.0, 0.0, math.pi)):
    """Mimic with mirror on; by default the two face each other 2 m apart."""
    return _mimic_node(human=human, robot=robot, mirror=True)


def test_mirrored_robot_already_facing_the_human_holds_still():
    node = _mirror_node()

    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]
    reference = node._planar_reference_pub.messages[-1]
    assert [reference.point.x, reference.point.y] == pytest.approx([2.0, 0.0])


def test_mirrored_robot_turns_to_face_a_human_who_faces_it():
    # The robot starts with its back to the human; the mirror image of a
    # human who faces the mirror faces the human.
    node = _mirror_node(robot=(2.0, 0.0, 0.0))
    assert abs(_tick(node).angular.z) == pytest.approx(1.0)

    node = _mirror_node(robot=(2.0, 0.0, math.radians(150.0)))
    assert _tick(node).angular.z == pytest.approx(1.5 * math.radians(30.0))


def test_mirror_face_to_face_right_is_left_and_forward_is_forward():
    node = _mirror_node()

    # The human steps 0.2 m to their right: the robot goes to its left.
    _human(node, 0.0, -0.2, 0.0)
    assert _velocity(_tick(node)) == pytest.approx([0.0, 0.3, 0.0])
    reference = node._planar_reference_pub.messages[-1]
    assert [reference.point.x, reference.point.y] == pytest.approx(
        [2.0, -0.2]
    )

    # The human steps forward, toward the robot: the robot steps forward,
    # toward the human.
    _human(node, 0.2, 0.0, 0.0)
    assert _velocity(_tick(node)) == pytest.approx([0.3, 0.0, 0.0])
    reference = node._planar_reference_pub.messages[-1]
    assert [reference.point.x, reference.point.y] == pytest.approx([1.8, 0.0])

    # The human turns 30 degrees to their left: the robot turns right.
    _human(node, 0.0, 0.0, math.radians(30.0))
    assert _velocity(_tick(node)) == pytest.approx(
        [0.0, 0.0, -1.5 * math.radians(30.0)]
    )


def test_mirror_side_by_side_right_is_left_and_forward_is_forward():
    # Both face +x, the robot 2 m to the human's right.
    node = _mirror_node(robot=(0.0, -2.0, 0.0))
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]

    _human(node, 0.0, -0.2, 0.0)
    assert _velocity(_tick(node)) == pytest.approx([0.0, 0.3, 0.0])

    _human(node, 0.2, 0.0, 0.0)
    assert _velocity(_tick(node)) == pytest.approx([0.3, 0.0, 0.0])

    _human(node, 0.0, 0.0, math.radians(30.0))
    assert _velocity(_tick(node)) == pytest.approx(
        [0.0, 0.0, -1.5 * math.radians(30.0)]
    )


def test_mirror_capture_is_rejected_when_the_human_is_too_close():
    node = _node(mirror=True)
    _human(node, 1.0, 1.0, 0.0)
    _robot(node, 1.1, 1.1, 0.0)

    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK
    assert not node._mimic.active
    assert 'Mimic rejected' in node.warnings[-1]
    assert '0.2 m' in node.warnings[-1]

    # Far enough apart it is accepted ...
    _robot(node, 1.3, 1.1, 0.0)
    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_MIMIC

    # ... and without mirror the distance does not matter.
    node = _node(mirror=False)
    _human(node, 1.0, 1.0, 0.0)
    _robot(node, 1.1, 1.1, 0.0)
    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_MIMIC
    assert node.warnings == []


def test_reanchor_after_a_gap_keeps_the_mirror_plane_of_the_toggle():
    node = _mirror_node()

    # The human is lost; meanwhile the robot ends up beside the human
    # (world -y of them) instead of in front.
    node.clock.advance(0.6)
    _robot(node, 3.0, -4.0, math.pi)
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]
    _human(node, 3.0, -2.0, 0.0)
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]
    reference = node._planar_reference_pub.messages[-1]
    assert [reference.point.x, reference.point.y] == pytest.approx(
        [3.0, -4.0]
    )

    # The mirror is still the plane x = const of the toggle: a step along
    # world -y is copied (to the left of a robot facing -x) and a step along
    # +x is reversed. A plane between the new positions would do the
    # opposite.
    _human(node, 3.0, -2.2, 0.0)
    assert _velocity(_tick(node)) == pytest.approx([0.0, 0.3, 0.0])
    _human(node, 3.2, -2.0, 0.0)
    assert _velocity(_tick(node)) == pytest.approx([0.3, 0.0, 0.0])


def test_leaving_and_reentering_mimic_takes_a_new_mirror_plane():
    node = _mirror_node()
    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK

    # Now side by side, both facing +x.
    _human(node, 0.0, 0.0, 0.0)
    _robot(node, 0.0, -2.0, 0.0)
    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_MIMIC

    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]


def _targets(*positions):
    msg = JointState()
    msg.name = list(CONTROLLED_JOINTS[:len(positions)])
    msg.position = [float(p) for p in positions]
    return msg


def test_human_targets_are_mirrored_when_mirror_is_on():
    node = _mirror_node()
    node._mimic_upper_body = True
    node._upper_body_pub = _Publisher()
    # The human raises their right arm: pitch -1.2, roll -0.9 (outward).
    positions = [float(v) for v in CONTROLLED_JOINT_DEFAULTS]
    positions[CONTROLLED_JOINTS.index('right_shoulder_pitch_joint')] = -1.2
    positions[CONTROLLED_JOINTS.index('right_shoulder_roll_joint')] = -0.9
    positions[CONTROLLED_JOINTS.index('waist_yaw_joint')] = 0.3
    msg = _targets(*positions)
    msg.header.stamp.sec = 42
    msg.header.frame_id = 'human'
    msg.velocity = [0.5] * len(positions)

    node._human_targets_cb(msg)

    (out,) = node._upper_body_pub.messages
    assert out is not msg
    assert out.header == msg.header
    assert list(out.name) == list(CONTROLLED_JOINTS)
    # Positions only.
    assert len(out.velocity) == 0 and len(out.effort) == 0
    mirrored = dict(zip(out.name, out.position))
    defaults = dict(zip(CONTROLLED_JOINTS, CONTROLLED_JOINT_DEFAULTS))
    # The robot raises its left arm, and twists the other way.
    assert mirrored['left_shoulder_pitch_joint'] == pytest.approx(-1.2)
    assert mirrored['left_shoulder_roll_joint'] == pytest.approx(0.9)
    assert mirrored['waist_yaw_joint'] == pytest.approx(-0.3)
    for name in CONTROLLED_JOINTS:
        if name.startswith('right_') or name in (
            'waist_roll_joint', 'waist_pitch_joint',
            'left_shoulder_yaw_joint', 'left_elbow_joint',
        ):
            assert mirrored[name] == pytest.approx(defaults[name])
    # The incoming message is left as it was.
    assert list(msg.position) == pytest.approx(positions)


def test_unmirrorable_human_targets_are_not_forwarded():
    node = _mirror_node()
    node._mimic_upper_body = True
    node._upper_body_pub = _Publisher()

    # The waist and the left shoulder pitch, without the right one.
    node._human_targets_cb(_targets(0.1, 0.2, 0.3, 0.4))
    assert node._upper_body_pub.messages == []
    assert 'right_shoulder_pitch_joint' in node.warnings[-1]

    # More positions than names.
    msg = _targets(*CONTROLLED_JOINT_DEFAULTS)
    msg.position = list(msg.position) + [0.0]
    node._human_targets_cb(msg)
    assert node._upper_body_pub.messages == []
    assert '11 joint names for 12 positions' in node.warnings[-1]

    # The waist alone mirrors onto itself.
    node._human_targets_cb(_targets(0.1, 0.2, 0.3))
    (out,) = node._upper_body_pub.messages
    assert list(out.position) == pytest.approx([-0.1, -0.2, 0.3])

    # With mirror off the same messages pass as they are.
    node = _mimic_node(mimic_upper_body=True)
    partial = _targets(0.1, 0.2, 0.3, 0.4)
    node._human_targets_cb(partial)
    node._human_targets_cb(msg)
    assert node._upper_body_pub.messages == [partial, msg]


def test_mirrored_targets_are_forwarded_only_while_in_mimic():
    node = _node(mimic_upper_body=True, mirror=True)
    _human(node, 0.0, 0.0, 0.0)
    _robot(node, 2.0, 0.0, math.pi)

    node._human_targets_cb(_targets(*CONTROLLED_JOINT_DEFAULTS))
    assert node._upper_body_pub.messages == []

    _press(node, 1)
    node._human_targets_cb(_targets(*CONTROLLED_JOINT_DEFAULTS))
    node._human_targets_cb(_targets(0.1, float('nan'), 0.0))
    assert len(node._upper_body_pub.messages) == 1
    # The default pose is its own mirror image.
    assert list(node._upper_body_pub.messages[0].position) == pytest.approx(
        list(CONTROLLED_JOINT_DEFAULTS)
    )

    _press(node, 1)
    node._human_targets_cb(_targets(*CONTROLLED_JOINT_DEFAULTS))
    assert len(node._upper_body_pub.messages) == 1


def test_human_targets_are_forwarded_unchanged_only_while_in_mimic():
    node = _node(mimic_upper_body=True)
    _human(node, 0.0, 0.0, 0.0)
    _robot(node, 0.0, 0.0, 0.0)

    node._human_targets_cb(_targets(0.1, 0.2))
    assert node._upper_body_pub.messages == []

    _press(node, 1)
    msg = _targets(0.1, 0.2, 0.3)
    node._human_targets_cb(msg)
    assert node._upper_body_pub.messages == [msg]

    node._human_targets_cb(_targets(0.1, float('nan')))
    node._human_targets_cb(_targets(float('inf')))
    node._human_targets_cb(JointState())
    assert node._upper_body_pub.messages == [msg]

    _press(node, 1)
    node._human_targets_cb(_targets(0.5))
    assert node._upper_body_pub.messages == [msg]


def test_leaving_mimic_publishes_the_default_pose_for_half_a_second():
    node = _mimic_node(mimic_upper_body=True)
    _tick(node)
    assert node._upper_body_pub.messages == []

    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK
    for _ in range(25):
        _tick(node)
    burst = node._upper_body_pub.messages
    assert len(burst) == 25
    for msg in burst:
        assert list(msg.name) == list(CONTROLLED_JOINTS)
        assert list(msg.position) == pytest.approx(
            list(CONTROLLED_JOINT_DEFAULTS)
        )

    # A late human target does not get through, and the node goes silent.
    node._human_targets_cb(_targets(0.5))
    for _ in range(10):
        _tick(node)
    assert len(node._upper_body_pub.messages) == 25
    # The velocity command kept flowing throughout.
    assert len(node._cmd_pub.messages) == 36


def test_orchestrator_exit_from_mimic_also_publishes_the_default_pose():
    node = _mimic_node(mimic_upper_body=True)

    node._orchestrator_state_cb(String(data='damp'))
    assert node._authority == _MODULE.AUTHORITY_JOYSTICK
    for _ in range(30):
        assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]
    assert len(node._upper_body_pub.messages) == 25


def test_reentering_mimic_cancels_the_default_pose_burst():
    node = _mimic_node(mimic_upper_body=True)
    _press(node, 1)
    _tick(node)
    assert len(node._upper_body_pub.messages) == 1

    _press(node, 1)
    assert node._authority == _MODULE.AUTHORITY_MIMIC
    _tick(node)
    assert len(node._upper_body_pub.messages) == 1


def test_base_only_mimic_never_publishes_upper_body_targets():
    node = _mimic_node(mimic_upper_body=False)
    _press(node, 1)

    # No publisher exists in this mode, so any publish would raise.
    assert node._upper_body_pub is None
    for _ in range(3):
        _tick(node)
    assert node._neutral_ticks_left == 0


def test_node_script_does_not_load_jax():
    # The joint names come from g1_cbf.joints; importing them from
    # jax_kinematics cost this node about 0.7 s and 580 MB.
    script = (
        'import importlib.util, sys\n'
        f'spec = importlib.util.spec_from_file_location("node", {str(_SCRIPT)!r})\n'
        'module = importlib.util.module_from_spec(spec)\n'
        'spec.loader.exec_module(module)\n'
        "loaded = [m for m in sys.modules if m.split('.')[0] == 'jax']\n"
        'assert not loaded, loaded\n'
        'assert len(module.CONTROLLED_JOINTS) == 11\n'
    )
    result = subprocess.run(
        [sys.executable, '-c', script], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_second_tf_lookup_shares_the_buffer_without_another_listener(
        monkeypatch):
    listeners = []
    monkeypatch.setattr(
        tf_pose,
        'TransformListener',
        lambda buffer, node, **kwargs: listeners.append(buffer) or 'listener',
    )

    first = tf_pose.TfPoseLookup(object(), 'workspace', 'pelvis', 0.0)
    second = tf_pose.TfPoseLookup(
        object(), 'world', 'pelvis', 0.0, buffer=first.buffer
    )

    assert listeners == [first.buffer]
    assert second.buffer is first.buffer
    assert second.describe() == 'world -> pelvis'


def test_mimic_feedforward_tracks_mirrored_glide_and_turn_and_resets_on_jump():
    # Side-by-side mirror: both face +x, robot at (0, -2), human at (0, 0).
    node = _mirror_node(human=(0.0, 0.0, 0.0), robot=(0.0, -2.0, 0.0))
    node._mimic_kff_linear = 1.0
    node._mimic_kff_yaw = 1.0

    # Human glides +x at 0.4 m/s and turns left at +0.5 rad/s while robot stays
    # right on the target pose (zero error -> output comes purely from FF!).
    dt = 0.05
    for step in range(1, 12):
        _advance(node, dt)
        x = 0.4 * step * dt
        yaw = 0.5 * step * dt
        _human(node, x, 0.0, yaw)
        _robot(node, x, -2.0, -yaw)
        cmd = _tick(node)

    # Mirrored: robot moves +x (forward) and turns RIGHT (negative yaw rate).
    assert cmd.linear.x > 0.25
    assert cmd.angular.z < -0.35

    # Position jump re-anchors and zeroes both linear and yaw feedforward.
    _advance(node, dt)
    _human(node, 5.0, 0.0, yaw)
    assert _velocity(_tick(node)) == [0.0, 0.0, 0.0]


def test_authority_topic_tracks_mimic_and_joystick_transitions():
    node = _node()
    _human(node, 0.0, 0.0, 0.0)
    _robot(node, 0.0, 0.0, 0.0)

    _press(node, 1)
    assert [m.data for m in node._authority_pub.messages] == ['mimic']

    _press(node, 1)
    assert [m.data for m in node._authority_pub.messages] == [
        'mimic', 'joystick',
    ]

    _press(node, 1)
    node._orchestrator_state_cb(String(data='neutral'))
    assert [m.data for m in node._authority_pub.messages] == [
        'mimic', 'joystick', 'mimic', 'joystick',
    ]
