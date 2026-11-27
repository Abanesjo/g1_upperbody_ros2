import importlib.util
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from geometry_msgs.msg import Twist
from g1_cbf.tf_pose import FramePose, TfPoseLookup
from g1_cbf_msg.msg import Capsule, CapsuleArray, WorkspaceState
from rclpy.clock import ClockType
from rclpy.time import Time
from std_msgs.msg import Float64


MODULE_PATH = (
    Path(__file__).parents[1] / 'scripts' / 'cmd_vel_cbf_node.py'
)
SPEC = importlib.util.spec_from_file_location('cmd_vel_cbf_node', MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
CmdVelCBFNode = MODULE.CmdVelCBFNode
N_SLOTS = MODULE.N_HUMAN_PELVIS_SLOTS

# The pelvis stays within 1.2 - 0.4 = 0.8 m of the workspace centre, and
# 0.3 + 0.1 + (torso radius) from a human's pelvis.
WORLD_CIRCLE_RADIUS = 1.2
WORKSPACE_MARGIN = 0.4
PELVIS_COLLIDER_RADIUS = 0.3
MARGIN = 0.1
GAMMA = 2.5
TORSO_RADIUS = 0.1
CLEARANCE = PELVIS_COLLIDER_RADIUS + TORSO_RADIUS + MARGIN
# The solver stops at a KKT residual of 1e-3.
QP_TOL = 5e-3


class _Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


def test_disabled_cbf_uses_clipped_passthrough_without_state_or_solver():
    node = CmdVelCBFNode.__new__(CmdVelCBFNode)
    node._workspace_state = (np.array([4.0, -2.0]), True, 2)
    node._latest_cmd = Twist()
    node._latest_cmd.linear.x = 3.0
    node._latest_cmd.linear.y = -2.0
    node._latest_cmd.linear.z = 0.4
    node._latest_cmd.angular.z = 0.7
    node._lin_vel_x_limits = [-1.0, 2.0]
    node._lin_vel_y_limits = [-1.0, 1.0]
    node._base_yaw_cbf = False
    node._cmd_pub = _Publisher()
    node.get_parameter = lambda _name: SimpleNamespace(value=True)

    def _unexpected_call(*_args):
        raise AssertionError('disabled CBF must not inspect state or solve')

    node._state_ready = _unexpected_call
    node._filter_planar_velocity = _unexpected_call

    state = WorkspaceState()
    state.transform.translation.x = 1.5
    state.transform.translation.y = -3.0
    state.enabled = False
    state.generation = 2
    node._workspace_state_cb(state)
    node._tick()

    center_xy, enabled, generation = node._workspace_state
    assert center_xy == pytest.approx([1.5, -3.0])
    assert not enabled
    assert generation == 2
    assert len(node._cmd_pub.messages) == 1
    safe = node._cmd_pub.messages[0]
    assert safe.linear.x == 2.0
    assert safe.linear.y == -1.0
    assert safe.linear.z == 0.4
    assert safe.angular.z == 0.7


def test_reenabled_cbf_returns_to_existing_missing_state_guard():
    node = CmdVelCBFNode.__new__(CmdVelCBFNode)
    node._workspace_state = (np.zeros(2), False, 0)
    node._latest_cmd = Twist()
    node._latest_cmd.linear.x = 0.8
    node._latest_cmd.angular.z = 0.3
    node._lin_vel_x_limits = [-1.0, 2.0]
    node._lin_vel_y_limits = [-1.0, 1.0]
    node._base_yaw_cbf = False
    node._cmd_pub = _Publisher()
    node.get_parameter = lambda _name: SimpleNamespace(value=True)
    node.get_logger = lambda: SimpleNamespace(
        warn=lambda *_args, **_kwargs: None,
    )

    state_checks = []

    def _missing_state():
        state_checks.append(True)
        return False, 'test state unavailable'

    def _unexpected_filter(_command):
        raise AssertionError('missing state must prevent the CBF solve')

    node._state_ready = _missing_state
    node._filter_planar_velocity = _unexpected_filter

    state = WorkspaceState()
    state.transform.translation.x = 4.0
    state.transform.translation.y = -2.0
    state.enabled = True
    state.generation = 1
    node._workspace_state_cb(state)
    node._tick()

    center_xy, enabled, generation = node._workspace_state
    assert center_xy == pytest.approx([4.0, -2.0])
    assert enabled
    assert generation == 1
    assert state_checks == [True]
    assert len(node._cmd_pub.messages) == 1
    safe = node._cmd_pub.messages[0]
    assert safe.linear.x == 0.0
    assert safe.linear.y == 0.0
    assert safe.angular.z == 0.3


def _ros_time(seconds):
    """A stamp on the clock the node compares message stamps with."""
    return Time(seconds=seconds, clock_type=ClockType.ROS_TIME)


class _Tf:
    """Stands in for TfPoseLookup with one world -> pelvis pose, or none."""

    buffer = None
    _future_tolerance_sec = 0.02

    def __init__(self, node, pose):
        self._node = node
        self._pose = pose

    def lookup(self):
        if self._pose is None:
            return None, 'no transform in the test'
        return self._pose, ''

    def age_sec(self, pose):
        return TfPoseLookup.age_sec(self, pose)

    def describe(self):
        return 'world -> pelvis'


def _pose(xy=(0.0, 0.0), yaw=0.0, stamp=4.99):
    return FramePose(
        position=np.array([xy[0], xy[1], 0.79]),
        quat=np.array([0.0, 0.0, np.sin(0.5 * yaw), np.cos(0.5 * yaw)]),
        stamp=_ros_time(stamp),
    )


@pytest.fixture(scope='module')
def cbf():
    """The node's own compiled QP, built by its warm-up call."""
    node = CmdVelCBFNode.__new__(CmdVelCBFNode)
    node._external_gamma = GAMMA
    node._external_margin_phi = MARGIN
    node._workspace_margin = WORKSPACE_MARGIN
    node._lin_vel_x_limits = [-0.5, 1.0]
    node._lin_vel_y_limits = [-0.5, 0.5]
    node._solver_tol = 1e-3
    node._max_iter = 200
    node._world_circle_radius = WORLD_CIRCLE_RADIUS
    node._pelvis_collider_radius = PELVIS_COLLIDER_RADIUS
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *_args, **_kwargs: None,
    )
    node._build_cbf()
    return node.cbf


def _node(cbf=None, pose=None, now=5.0, command=(0.5, 0.0)):
    """A node in `control` with the workspace enabled around the origin.

    It has what a filtered tick reads and nothing else: no joint state.
    """
    node = CmdVelCBFNode.__new__(CmdVelCBFNode)
    node.cbf = cbf
    node._workspace_state = (np.zeros(2), True, 1)
    node._latest_cmd = Twist()
    node._latest_cmd.linear.x = command[0]
    node._latest_cmd.linear.y = command[1]
    node._latest_cmd.angular.z = 0.3
    node._lin_vel_x_limits = [-0.5, 1.0]
    node._lin_vel_y_limits = [-0.5, 0.5]
    node._base_yaw_cbf = False
    node._world_frame = 'world'
    node._world_circle_radius = WORLD_CIRCLE_RADIUS
    node._pelvis_collider_radius = PELVIS_COLLIDER_RADIUS
    node._tf_stale_timeout_sec = 0.5
    node._human_timeout_sec = 0.5
    node._human_pelvis_xy = None
    node._human_pelvis_vel = None
    node._human_torso_radii = None
    node._human_mask = None
    node._human_vel_tracker = None
    node._last_human_time = None
    node._pelvis_position = None
    node._pelvis_quat = None
    node._tf_pose_lookup = _Tf(node, pose)
    node._cmd_pub = _Publisher()
    node.now = now
    node.warnings = []
    node.errors = []
    node.get_parameter = lambda _name: SimpleNamespace(value=True)
    node.get_clock = lambda: SimpleNamespace(now=lambda: _ros_time(node.now))
    node.get_logger = lambda: SimpleNamespace(
        warn=lambda message, **_kwargs: node.warnings.append(message),
        error=lambda message, **_kwargs: node.errors.append(message),
    )
    return node


def _colliders(capsules, stamp=4.95, frame='world'):
    """A /human/colliders message of (name, a, b, radius) capsules."""
    msg = CapsuleArray()
    msg.header.frame_id = frame
    msg.header.stamp = _ros_time(stamp).to_msg()
    for name, a, b, radius in capsules:
        capsule = Capsule()
        capsule.name = name
        capsule.a.x, capsule.a.y, capsule.a.z = a
        capsule.b.x, capsule.b.y, capsule.b.z = b
        capsule.radius = radius
        msg.capsules.append(capsule)
    return msg


def _human(x, y, name='torso', radius=TORSO_RADIUS):
    """The trunk of a standing human whose pelvis is at (x, y)."""
    return (name, (x, y, 0.9), (x + 0.05, y, 1.4), radius)


def _tick_linear(node):
    node._tick()
    assert len(node._cmd_pub.messages) == 1
    safe = node._cmd_pub.messages[0]
    assert safe.angular.z == pytest.approx(0.3)
    return safe.linear.x, safe.linear.y


def _barriers(pelvis_xy, center_xy=(0.0, 0.0), humans=(), enabled=True,
              workspace_margin=WORKSPACE_MARGIN,
              pelvis_collider_radius=PELVIS_COLLIDER_RADIUS):
    """h_1 of the config for humans given as (x, y, torso radius)."""
    config = MODULE.G1CmdVelCBFConfig.__new__(MODULE.G1CmdVelCBFConfig)
    config.external_margin_phi = MARGIN
    config.workspace_margin = workspace_margin
    points = np.zeros((N_SLOTS, 2))
    radii = np.zeros(N_SLOTS)
    mask = np.zeros(N_SLOTS, dtype=bool)
    for slot, (x, y, radius) in enumerate(humans):
        points[slot] = (x, y)
        radii[slot] = radius
        mask[slot] = True
    return np.asarray(config.h_1(
        jnp.array(pelvis_xy),
        jnp.array([0.0, 0.0, 0.0, 1.0]),
        jnp.array(center_xy),
        jnp.array(WORLD_CIRCLE_RADIUS),
        jnp.array(pelvis_collider_radius),
        jnp.array(enabled),
        jnp.array(points),
        jnp.array(radii),
        jnp.array(mask),
    ))


def test_workspace_and_human_rows_have_separate_margins():
    human = (0.0, 2.0, TORSO_RADIUS)
    base = _barriers((0.5, 0.0), humans=[human])

    # The pelvis radius moves the human row and leaves the workspace row.
    wide = _barriers((0.5, 0.0), humans=[human], pelvis_collider_radius=0.9)
    assert wide[0] == pytest.approx(base[0])
    assert wide[0] == pytest.approx(0.8 ** 2 - 0.5 ** 2)
    distance_sq = 0.5 ** 2 + 2.0 ** 2
    assert base[1] == pytest.approx(distance_sq - CLEARANCE ** 2)
    assert wide[1] == pytest.approx(
        distance_sq - (0.9 + TORSO_RADIUS + MARGIN) ** 2
    )

    # The workspace margin moves the workspace row and leaves the human row.
    tight = _barriers((0.5, 0.0), humans=[human], workspace_margin=0.6)
    assert tight[0] == pytest.approx(0.6 ** 2 - 0.5 ** 2)
    assert tight[1] == pytest.approx(base[1])


def test_workspace_margin_must_fit_inside_the_circle():
    with pytest.raises(ValueError, match='workspace_margin'):
        MODULE.G1CmdVelCBFConfig(workspace_margin=-0.1)


def test_workspace_row_is_translation_invariant():
    original = _barriers([0.5, -0.25], [0.2, -0.1])[0]
    shifted = _barriers([5.5, -3.25], [5.2, -3.1])[0]
    assert shifted == pytest.approx(original)


@pytest.mark.parametrize(
    ('distance', 'expected'),
    [
        (0.0, 0.64),
        (0.79, 0.8 ** 2 - 0.79 ** 2),
        (0.8, 0.0),
        (0.81, 0.8 ** 2 - 0.81 ** 2),
    ],
)
def test_workspace_row_is_zero_with_the_pelvis_0_8_m_from_the_centre(
        distance, expected):
    # Along a diagonal, away from a centre that is not the world origin.
    center = np.array([1.5, -3.0])
    pelvis = center + distance * np.array([0.6, -0.8])

    value = _barriers(pelvis, center)[0]

    assert value == pytest.approx(expected, abs=1e-9)
    assert np.sign(round(value, 9)) == np.sign(0.8 - distance)


def test_one_row_per_human_slot_after_the_workspace_row():
    humans = [(1.0, 0.0, 0.10), (0.0, -2.0, 0.15)]

    values = _barriers([0.0, 0.0], humans=humans)

    assert values.shape == (1 + N_SLOTS,)
    assert values[1] == pytest.approx(1.0 ** 2 - (0.3 + 0.10 + 0.1) ** 2)
    assert values[2] == pytest.approx(2.0 ** 2 - (0.3 + 0.15 + 0.1) ** 2)
    # Slots without a human are off.
    assert values[3:] == pytest.approx(np.ones(N_SLOTS - 2))


@pytest.mark.parametrize(
    ('distance', 'sign'), [(0.49, -1.0), (0.5, 0.0), (0.51, 1.0)],
)
def test_human_row_is_zero_at_the_clearance(distance, sign):
    value = _barriers(
        [2.0, 1.0], humans=[(2.0, 1.0 + distance, TORSO_RADIUS)],
    )[1]

    assert value == pytest.approx(distance ** 2 - CLEARANCE ** 2, abs=1e-9)
    assert np.sign(round(value, 9)) == sign


def test_disabled_barriers_are_all_off():
    values = _barriers(
        [3.0, 0.0], humans=[(3.0, 0.1, TORSO_RADIUS)], enabled=False,
    )

    assert values == pytest.approx(np.ones(1 + N_SLOTS))


def test_pelvis_xy_from_tf_is_the_solver_state():
    solver_calls = []

    def safety_filter(*args):
        solver_calls.append(args)
        return jnp.array([0.2, -0.1])

    node = _node(
        cbf=SimpleNamespace(safety_filter=safety_filter),
        pose=_pose(xy=(0.625, -1.125), yaw=0.4),
        command=(0.2, -0.1),
    )

    assert _tick_linear(node) == pytest.approx((0.2, -0.1))
    assert len(solver_calls) == 1
    z, u_des, quat, center, circle_radius, pelvis_radius = solver_calls[0][:6]
    assert np.asarray(z) == pytest.approx([0.625, -1.125])
    assert np.asarray(u_des) == pytest.approx([0.2, -0.1])
    assert np.asarray(quat) == pytest.approx(
        [0.0, 0.0, np.sin(0.2), np.cos(0.2)],
    )
    assert np.asarray(center) == pytest.approx([0.0, 0.0])
    assert float(circle_radius) == WORLD_CIRCLE_RADIUS
    assert float(pelvis_radius) == PELVIS_COLLIDER_RADIUS
    human_xy, human_radii, human_mask, human_vel = solver_calls[0][7:]
    assert np.asarray(human_xy).shape == (N_SLOTS, 2)
    assert np.asarray(human_radii).shape == (N_SLOTS,)
    assert not np.asarray(human_mask).any()
    assert np.asarray(human_vel).shape == (N_SLOTS, 2)
    assert not np.asarray(human_vel).any()


def test_node_filters_without_joint_states(cbf):
    # The state is the TF pose alone, so the node neither subscribes to
    # /joint_states nor waits for it.
    assert not hasattr(MODULE, 'JointState')
    assert not hasattr(CmdVelCBFNode, '_joint_states_cb')
    assert '/joint_states' not in MODULE_PATH.read_text()
    node = _node(cbf, _pose(xy=(0.3, 0.2)), command=(0.4, -0.2))

    assert node._state_ready() == (True, '')
    assert _tick_linear(node) == pytest.approx((0.4, -0.2), abs=QP_TOL)
    assert node.warnings == []
    assert node.errors == []


@pytest.mark.parametrize(
    ('distance', 'expected_vx'),
    [
        (0.3, 0.5),
        (0.79, GAMMA * (0.8 ** 2 - 0.79 ** 2) / (2 * 0.79)),
        (0.8, 0.0),
        (0.81, GAMMA * (0.8 ** 2 - 0.81 ** 2) / (2 * 0.81)),
    ],
    ids=['well-inside', 'just-inside', 'on-the-limit', 'just-outside'],
)
def test_outward_velocity_is_limited_at_the_workspace_boundary(
        cbf, distance, expected_vx):
    # The robot faces away from the centre and is told to walk on at 0.5 m/s
    # while stepping sideways, along the boundary.
    node = _node(cbf, _pose(xy=(distance, 0.0)), command=(0.5, 0.2))

    vx, vy = _tick_linear(node)

    assert vx == pytest.approx(expected_vx, abs=QP_TOL)
    assert vy == pytest.approx(0.2, abs=QP_TOL)


@pytest.mark.parametrize(
    ('distance', 'expected_vx'),
    [
        (1.0, 0.5),
        (0.51, GAMMA * (0.51 ** 2 - CLEARANCE ** 2) / (2 * 0.51)),
        (0.49, GAMMA * (0.49 ** 2 - CLEARANCE ** 2) / (2 * 0.49)),
    ],
    ids=['far', 'just-outside-clearance', 'just-inside-clearance'],
)
def test_human_pelvis_at_the_clearance_limits_the_approach(
        cbf, distance, expected_vx):
    # Off the workspace centre, so that only the human row can be active.
    node = _node(cbf, _pose(xy=(-0.3, 0.1)))
    node._human_colliders_cb(_colliders([_human(-0.3 + distance, 0.1)]))

    vx, vy = _tick_linear(node)

    assert vx == pytest.approx(expected_vx, abs=QP_TOL)
    assert vy == pytest.approx(0.0, abs=QP_TOL)
    # Outside the clearance the robot may still close in slowly; inside it
    # is backed away.
    assert (vx > 0.0) == (distance > CLEARANCE)


def test_velocity_is_filtered_in_the_body_frame(cbf):
    # The robot faces world +y, where the human stands, so forward is the
    # direction that is limited.
    node = _node(cbf, _pose(yaw=np.pi / 2))
    node._human_colliders_cb(_colliders([_human(0.0, 0.51)]))

    vx, vy = _tick_linear(node)

    assert vx == pytest.approx(
        GAMMA * (0.51 ** 2 - CLEARANCE ** 2) / (2 * 0.51), abs=QP_TOL,
    )
    assert vy == pytest.approx(0.0, abs=QP_TOL)


def test_a_wider_torso_keeps_the_robot_further_away(cbf):
    # 0.15 m is the torso radius of zedx_driver_ros2's human_mapping.
    node = _node(cbf, _pose())
    node._human_colliders_cb(_colliders([_human(0.56, 0.0, radius=0.15)]))

    vx, _ = _tick_linear(node)

    assert vx == pytest.approx(
        GAMMA * (0.56 ** 2 - 0.55 ** 2) / (2 * 0.56), abs=QP_TOL,
    )


def test_only_the_torso_of_a_human_enters_the_qp(cbf):
    # An arm reaching to 5 cm from the robot pelvis and a thigh beside it
    # belong to a human whose pelvis is 1 m away: the command passes.
    node = _node(cbf, _pose())
    node._human_colliders_cb(_colliders([
        _human(1.0, 0.0),
        ('left_arm', (0.6, 0.0, 1.2), (0.05, 0.0, 0.8), 0.05),
        ('left_thigh', (0.1, 0.1, 0.8), (0.1, 0.1, 0.4), 0.065),
        ('torso_x', (0.1, 0.0, 0.9), (0.1, 0.0, 1.4), 0.1),
    ]))

    assert node._human_mask.sum() == 1
    assert _tick_linear(node) == pytest.approx((0.5, 0.0), abs=QP_TOL)


def test_one_human_slot_per_torso_capsule_at_its_lower_endpoint():
    node = _node()

    node._human_colliders_cb(_colliders([
        # human_mapping: a is the pelvis keypoint, b the neck.
        ('torso', (1.0, 2.0, 0.9), (1.1, 2.1, 1.4), 0.15),
        ('left_thigh', (1.0, 2.1, 0.9), (1.0, 2.1, 0.5), 0.0975),
        # g1_human: a is the top of the trunk, b the pelvis end.
        ('body7/torso', (3.3, 4.4, 1.5), (3.0, 4.0, 1.0), 0.10),
        ('body7/left_arm', (3.0, 4.3, 1.2), (3.2, 4.5, 1.1), 0.05),
        ('untracked0/torso', (-5.0, 6.0, 0.8), (-5.1, 6.1, 1.3), 0.12),
        ('torso_x', (7.0, 7.0, 0.9), (7.0, 7.0, 1.4), 0.1),
    ]))

    assert node._human_mask.sum() == 3
    assert node._human_mask[:3].all()
    assert node._human_pelvis_xy.shape == (N_SLOTS, 2)
    assert node._human_pelvis_xy[:3].tolist() == [
        [1.0, 2.0], [3.0, 4.0], [-5.0, 6.0],
    ]
    assert node._human_torso_radii[:3] == pytest.approx([0.15, 0.10, 0.12])
    assert node._last_human_time == _ros_time(4.95)
    assert node.warnings == []


def test_colliders_without_a_torso_give_no_row_and_a_warning(cbf):
    node = _node(cbf, _pose())

    node._human_colliders_cb(_colliders([
        ('left_thigh', (0.2, 0.0, 0.8), (0.2, 0.0, 0.4), 0.065),
        ('pelvis', (0.2, 0.0, 0.9), (0.2, 0.0, 1.4), 0.1),
    ]))

    assert not node._human_mask.any()
    assert len(node.warnings) == 1
    assert '2 capsules' in node.warnings[0]
    assert "none named 'torso'" in node.warnings[0]
    assert 'not kept away' in node.warnings[0]
    # The base walks on as if nobody were there.
    assert _tick_linear(node) == pytest.approx((0.5, 0.0), abs=QP_TOL)


def test_humans_beyond_the_slots_are_dropped_with_a_warning():
    node = _node()

    node._human_colliders_cb(_colliders([
        _human(float(k), 1.0, name=f'body{k}/torso')
        for k in range(N_SLOTS + 3)
    ]))

    assert node._human_mask.all()
    assert node._human_pelvis_xy.shape == (N_SLOTS, 2)
    assert node._human_pelvis_xy[-1].tolist() == [N_SLOTS - 1, 1.0]
    assert len(node.warnings) == 1
    assert f'has {N_SLOTS + 3} humans' in node.warnings[0]
    assert f'first {N_SLOTS} only' in node.warnings[0]


def test_empty_colliders_remove_the_humans():
    node = _node()
    node._human_colliders_cb(_colliders([_human(0.4, 0.0)], stamp=4.9))

    node._human_colliders_cb(_colliders([], stamp=4.95))

    assert node._human_mask is None
    assert node._last_human_time == _ros_time(4.95)
    assert not node._human_args()[2].any()
    assert node.warnings == []


def test_invalid_colliders_keep_the_last_valid_humans():
    node = _node()
    node._human_colliders_cb(_colliders([_human(0.4, 0.0)], stamp=4.9))

    node._human_colliders_cb(
        _colliders([_human(2.0, 0.0, radius=0.0)], stamp=4.95),
    )

    assert node._human_pelvis_xy[0].tolist() == [0.4, 0.0]
    assert node._last_human_time == _ros_time(4.9)
    assert len(node.warnings) == 1


def test_stale_colliders_are_dropped_for_the_tick(cbf):
    node = _node(cbf, _pose(stamp=4.99))
    node._human_colliders_cb(_colliders([_human(0.51, 0.0)], stamp=4.95))
    limited = GAMMA * (0.51 ** 2 - CLEARANCE ** 2) / (2 * 0.51)

    # 0.45 s old, within human_timeout_sec: still used.
    node.now = 5.4
    node._tf_pose_lookup = _Tf(node, _pose(stamp=5.39))
    assert node._human_args()[2].sum() == 1
    assert _tick_linear(node)[0] == pytest.approx(limited, abs=QP_TOL)
    assert node.warnings == []

    # 0.55 s old: the human rows are off for the tick, with a warning.
    node.now = 5.5
    node._tf_pose_lookup = _Tf(node, _pose(stamp=5.49))
    node._cmd_pub = _Publisher()
    assert not node._human_args()[2].any()
    assert _tick_linear(node) == pytest.approx((0.5, 0.0), abs=QP_TOL)
    assert any('/human/colliders stale' in w for w in node.warnings)


@pytest.mark.parametrize(
    ('pose', 'reason'),
    [
        (None, 'unavailable'),
        (_pose(stamp=4.49), 'stale by 0.510s'),
        (_pose(stamp=5.03), 'stale by inf'),
    ],
    ids=['missing', 'stale', 'future-dated'],
)
def test_unusable_tf_zeroes_the_linear_velocity(pose, reason):
    solver_calls = []
    node = _node(
        cbf=SimpleNamespace(
            safety_filter=lambda *args: solver_calls.append(args),
        ),
        pose=pose,
    )

    assert _tick_linear(node) == (0.0, 0.0)
    assert solver_calls == []
    assert len(node.warnings) == 1
    assert 'zeroing linear velocity' in node.warnings[0]
    assert reason in node.warnings[0]


@pytest.mark.parametrize('stamp', [4.55, 5.015], ids=['old', 'ahead'])
def test_tf_within_the_stale_and_future_tolerances_is_used(cbf, stamp):
    # Up to tf_stale_timeout_sec (0.5 s) old, or up to 20 ms ahead of the
    # node clock, as /pose/pelvis is under simulation time.
    node = _node(cbf, _pose(stamp=stamp))

    assert _tick_linear(node) == pytest.approx((0.5, 0.0), abs=QP_TOL)
    assert node.warnings == []


def test_params_yaml_draws_the_disc_the_qp_uses():
    params = yaml.safe_load(
        (Path(__file__).parents[1] / 'config' / 'params.yaml').read_text()
    )
    upper = params['g1_cbf_node']['ros__parameters']
    qp = params['cmd_vel_cbf_node']['ros__parameters']
    viz = params['g1_cbf_viz_node']['ros__parameters']
    circle = params['pelvis_circle_publisher_node']['ros__parameters']

    # The values themselves are tuned on the robot, so only what must hold
    # between them is checked: the drawn disc is the QP's, and the disc and
    # the margin leave room inside the workspace circle.
    assert viz['pelvis_collider_radius'] == qp['pelvis_collider_radius']
    assert circle['world_circle_radius'] == qp['world_circle_radius']
    assert upper['base_yaw_cbf'] == qp['base_yaw_cbf']
    assert qp['world_circle_radius'] - qp['workspace_margin'] > 0.0
    assert qp['external_gamma'] > 0.0
    # Neither node reads these any more; a leftover line would look like a
    # setting.
    for section in (qp, viz):
        assert 'head_collider_radius' not in section
        assert 'state_timeout_sec' not in section


def test_approaching_human_triggers_proactive_retreat_and_receding_never_relaxes(
        cbf):
    # Robot at origin, human right on the clearance boundary (0.5 m ahead).
    # Stationary human allows vx <= 0; approaching at -0.4 m/s forces vx <= -0.4.
    node = _node(cbf, _pose(xy=(0.0, 0.0)), command=(0.5, 0.0))
    node._human_colliders_cb(_colliders([_human(CLEARANCE, 0.0)]))
    vel = np.zeros((N_SLOTS, 2), dtype=np.float64)
    vel[0] = [-0.4, 0.0]
    node._human_pelvis_vel = vel
    vx_approach, _ = _tick_linear(node)
    assert vx_approach == pytest.approx(-0.4, abs=QP_TOL)

    # Human receding at +0.4 m/s must NOT relax the static barrier (vx <= 0).
    node._cmd_pub = _Publisher()
    vel[0] = [0.4, 0.0]
    node._human_pelvis_vel = vel
    vx_recede, _ = _tick_linear(node)
    assert vx_recede == pytest.approx(0.0, abs=QP_TOL)


def _yaw_tick_node(yaw_rate_safe, received_at, base_yaw_cbf=True):
    """A node whose clock reads 5.0 s and whose command turns at 0.7 rad/s."""
    node = CmdVelCBFNode.__new__(CmdVelCBFNode)
    node._workspace_state = (np.zeros(2), False, 0)
    node._latest_cmd = Twist()
    node._latest_cmd.linear.x = 0.4
    node._latest_cmd.angular.z = 0.7
    node._lin_vel_x_limits = [-0.5, 1.0]
    node._lin_vel_y_limits = [-0.5, 0.5]
    node._base_yaw_cbf = base_yaw_cbf
    node._max_yaw_rate = 1.0
    node._yaw_rate_timeout_sec = 0.2
    node._yaw_rate_safe = yaw_rate_safe
    node._yaw_rate_safe_time = (
        None if received_at is None else Time(seconds=received_at)
    )
    node._cmd_pub = _Publisher()
    node.warnings = []
    node.get_parameter = lambda _name: SimpleNamespace(value=True)
    node.get_clock = lambda: SimpleNamespace(now=lambda: Time(seconds=5.0))
    node.get_logger = lambda: SimpleNamespace(
        warn=lambda message, **_kwargs: node.warnings.append(message),
    )
    return node


@pytest.mark.parametrize(
    ('yaw_rate_safe', 'received_at', 'base_yaw_cbf', 'expected'),
    [
        (-0.2, 4.95, True, -0.2),
        (-0.2, 4.8, True, -0.2),
        (3.0, 4.95, True, 1.0),
        (-3.0, 5.0, True, -1.0),
        (-0.2, 4.75, True, 0.7),
        (-0.2, 5.5, True, 0.7),
        (None, None, True, 0.7),
        (np.nan, 4.95, True, 0.7),
        (np.inf, 4.95, True, 0.7),
        (-0.2, 4.95, False, 0.7),
    ],
    ids=[
        'fresh', 'at-timeout', 'clamp-high', 'clamp-low', 'stale',
        'clock-went-back', 'never-received', 'nan', 'inf', 'parameter-off',
    ],
)
def test_safe_yaw_rate_replaces_angular_z_only_while_fresh_and_finite(
        yaw_rate_safe, received_at, base_yaw_cbf, expected):
    node = _yaw_tick_node(yaw_rate_safe, received_at, base_yaw_cbf)

    node._tick()

    assert len(node._cmd_pub.messages) == 1
    safe = node._cmd_pub.messages[0]
    assert safe.angular.z == pytest.approx(expected)
    assert safe.linear.x == pytest.approx(0.4)
    # Passing the command through with the yaw filter on is reported.
    fell_back = base_yaw_cbf and expected == 0.7
    assert len(node.warnings) == (1 if fell_back else 0)


def test_safe_yaw_rate_fallback_is_silent_for_a_zero_command():
    # In neutral and damp the command is zero and nothing publishes the QP
    # yaw rate.
    node = _yaw_tick_node(None, None)
    node._latest_cmd.angular.z = 0.0

    node._tick()

    assert node._cmd_pub.messages[0].angular.z == 0.0
    assert node.warnings == []


@pytest.mark.parametrize(
    ('timeout', 'valid'),
    [(0.2, True), (0.0, False), (-0.1, False), (np.nan, False)],
)
def test_yaw_rate_timeout_must_be_positive(timeout, valid):
    node = CmdVelCBFNode.__new__(CmdVelCBFNode)
    node._dt = 0.02
    node._external_margin_phi = 0.2
    node._workspace_margin = 0.4
    node._external_gamma = 2.5
    node._pelvis_collider_radius = 0.3
    node._world_circle_radius = 1.2
    node._human_timeout_sec = 0.5
    node._tf_stale_timeout_sec = 0.5
    node._max_iter = 200
    node._solver_tol = 1e-3
    node._lin_vel_x_limits = [-0.5, 1.0]
    node._lin_vel_y_limits = [-0.5, 0.5]
    node._max_yaw_rate = 1.0
    node._yaw_rate_timeout_sec = timeout

    if valid:
        node._validate_params()
    else:
        with pytest.raises(ValueError, match='yaw_rate_timeout_sec'):
            node._validate_params()


@pytest.mark.parametrize('path', ['passthrough', 'missing-state', 'filtered'])
def test_safe_yaw_rate_is_used_on_every_exit_path_of_the_tick(path):
    node = _yaw_tick_node(-0.2, 4.95)
    node._workspace_state = (np.zeros(2), path != 'passthrough', 1)
    node._state_ready = lambda: (path == 'filtered', 'test state unavailable')
    node._filter_planar_velocity = lambda _u_des, _center: np.array(
        [0.1, 0.0],
    )

    node._tick()

    assert len(node._cmd_pub.messages) == 1
    safe = node._cmd_pub.messages[0]
    assert safe.angular.z == pytest.approx(-0.2)
    assert safe.linear.x == pytest.approx(
        {'passthrough': 0.4, 'missing-state': 0.0, 'filtered': 0.1}[path]
    )


def test_safe_yaw_rate_is_stored_with_its_receipt_time():
    node = _yaw_tick_node(None, None)

    node._yaw_rate_safe_cb(Float64(data=0.45))

    assert node._yaw_rate_safe == 0.45
    assert node._yaw_rate_safe_time == Time(seconds=5.0)
