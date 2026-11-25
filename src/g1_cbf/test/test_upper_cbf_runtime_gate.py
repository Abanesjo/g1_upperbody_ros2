import importlib.util
import math
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
from g1_cbf import jax_kinematics, tf_pose
from g1_cbf_msg.msg import Capsule, CapsuleArray
from geometry_msgs.msg import Twist
from rclpy.time import Time
from std_msgs.msg import Bool


_SCRIPT = Path(__file__).parents[1] / 'scripts' / 'g1_cbf_node.py'
_SPEC = importlib.util.spec_from_file_location('g1_cbf_node_script', _SCRIPT)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


class _Publisher:
    def __init__(self, subscription_count=1):
        self.messages = []
        self.subscription_count = subscription_count

    def get_subscription_count(self):
        return self.subscription_count

    def publish(self, msg):
        self.messages.append(msg)


class _Logger:
    def __init__(self):
        self.messages = []

    def info(self, message, **_kwargs):
        self.messages.append(message)

    def warn(self, message, **_kwargs):
        self.messages.append(message)


def _world_human():
    """One human capsule as _human_cb stores it: endpoints in world."""
    return {
        'a': np.array([1.0, 0.0, 0.0]),
        'b': np.array([1.0, 0.0, 1.0]),
        'radius': 0.2,
    }


def test_disabled_tick_bypasses_qp_and_follows_measured_joints():
    measured = np.linspace(-0.5, 0.5, len(_MODULE.CONTROLLED_JOINTS))
    command_pub = _Publisher()
    active_pairs_pub = _Publisher()
    node = SimpleNamespace(
        q_ctrl=measured,
        q_des_latest=None,
        q_des_filtered=np.ones_like(measured),
        q_cbf_target=np.full_like(measured, 9.0),
        _cbf_enabled=False,
        cmd_pub=command_pub,
        active_pairs_pub=active_pairs_pub,
        get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=12.0)),
    )
    node._publish_empty_active_pairs = MethodType(
        _MODULE.G1CBFNode._publish_empty_active_pairs,
        node,
    )
    node._publish_disabled_command = MethodType(
        _MODULE.G1CBFNode._publish_disabled_command,
        node,
    )

    # The test double intentionally has no CBF solver or parameters. Reaching
    # either would fail, proving the disabled branch returns before the QP.
    _MODULE.G1CBFNode._tick(node)

    assert node.q_cbf_target == pytest.approx(measured)
    assert node.q_cbf_target is not measured
    assert node.q_des_filtered is None
    assert len(command_pub.messages) == 1
    command = command_pub.messages[0]
    assert command.name == list(_MODULE.CONTROLLED_JOINTS)
    assert command.position == pytest.approx(measured)
    assert command.velocity == pytest.approx(np.zeros_like(measured))

    assert len(active_pairs_pub.messages) == 1
    active_pairs = active_pairs_pub.messages[0]
    assert active_pairs.header.frame_id == 'pelvis'
    assert not active_pairs.robot_body_index
    assert not active_pairs.internal_body_a_index


def test_required_missing_localization_holds_before_filter_or_qp():
    measured = np.linspace(-0.4, 0.4, len(_MODULE.CONTROLLED_JOINTS))
    command_pub = _Publisher()
    active_pairs_pub = _Publisher()
    node = SimpleNamespace(
        q_ctrl=measured,
        q_des_latest=np.full_like(measured, 0.8),
        q_des_filtered=np.full_like(measured, 0.7),
        q_cbf_target=np.full_like(measured, 0.6),
        _cbf_enabled=True,
        _base_yaw_cbf=False,
        cmd_pub=command_pub,
        active_pairs_pub=active_pairs_pub,
        get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=12.0)),
        # A human to avoid is what makes world -> pelvis required.
        _active_human_capsules=lambda: [_world_human()],
        _lookup_pelvis_pose=lambda: None,
    )
    node._publish_empty_active_pairs = MethodType(
        _MODULE.G1CBFNode._publish_empty_active_pairs,
        node,
    )
    node._publish_disabled_command = MethodType(
        _MODULE.G1CBFNode._publish_disabled_command,
        node,
    )
    node._publish_localization_hold_command = MethodType(
        _MODULE.G1CBFNode._publish_localization_hold_command,
        node,
    )

    # There is deliberately no parameter accessor or CBF solver. The missing
    # required pose must return before either command filtering or the QP.
    _MODULE.G1CBFNode._tick(node)

    assert node.q_cbf_target == pytest.approx(measured)
    assert node.q_cbf_target is not measured
    assert node.q_des_filtered is None
    assert len(command_pub.messages) == 1
    command = command_pub.messages[0]
    assert command.position == pytest.approx(measured)
    assert command.velocity == pytest.approx(np.zeros_like(measured))
    assert len(active_pairs_pub.messages) == 1


@pytest.mark.parametrize(
    ('pose', 'age_sec', 'expected_pose', 'message_fragment'),
    [
        (None, None, None, 'TF lookup failed'),
        (
            SimpleNamespace(
                position=np.zeros(3),
                quat=np.array([0.0, 0.0, 0.0, 1.0]),
            ),
            0.501,
            None,
            'is stale by 0.501s',
        ),
        (
            SimpleNamespace(
                position=np.zeros(3),
                quat=np.array([0.0, 0.0, 0.0, 1.0]),
            ),
            math.inf,
            None,
            'is future-dated',
        ),
        (
            SimpleNamespace(
                position=np.zeros(3),
                quat=np.array([0.0, 0.0, 0.0, 1.0]),
            ),
            0.5,
            'same',
            None,
        ),
        (
            SimpleNamespace(
                position=np.zeros(3),
                quat=np.array([0.0, 0.0, 0.0, 1.0]),
            ),
            None,
            'same',
            None,
        ),
    ],
    ids=['missing', 'stale', 'future', 'fresh-boundary', 'zero-stamp'],
)
def test_pelvis_pose_lookup_rejects_unusable_localization(
        pose, age_sec, expected_pose, message_fragment):
    logger = _Logger()

    class _TfLookup:
        def lookup(self):
            return pose, 'not connected' if pose is None else ''

        def age_sec(self, _pose):
            return age_sec

        def describe(self):
            return 'world -> pelvis'

    node = SimpleNamespace(
        _tf_pose_lookup=_TfLookup(),
        _tf_stale_timeout_sec=0.5,
        get_logger=lambda: logger,
    )

    result = _MODULE.G1CBFNode._lookup_pelvis_pose(node)

    if expected_pose == 'same':
        assert result is pose
    else:
        assert result is expected_pose
    if message_fragment is None:
        assert logger.messages == []
    else:
        assert any(message_fragment in message for message in logger.messages)


def test_pelvis_pose_lookup_rejects_nonfinite_pose_and_disabled_age_gate():
    logger = _Logger()
    valid_pose = SimpleNamespace(
        position=np.zeros(3),
        quat=np.array([0.0, 0.0, 0.0, 1.0]),
    )

    class _TfLookup:
        def __init__(self, pose):
            self.pose = pose

        def lookup(self):
            return self.pose, ''

        def age_sec(self, _pose):
            return 10.0

        def describe(self):
            return 'world -> pelvis'

    node = SimpleNamespace(
        _tf_pose_lookup=_TfLookup(valid_pose),
        _tf_stale_timeout_sec=0.0,
        get_logger=lambda: logger,
    )
    assert _MODULE.G1CBFNode._lookup_pelvis_pose(node) is valid_pose

    invalid_pose = SimpleNamespace(
        position=np.array([np.nan, 0.0, 0.0]),
        quat=np.array([0.0, 0.0, 0.0, 1.0]),
    )
    node._tf_pose_lookup = _TfLookup(invalid_pose)
    assert _MODULE.G1CBFNode._lookup_pelvis_pose(node) is None
    assert any('non-finite' in message for message in logger.messages)


def test_tf_pose_future_stamp_maps_to_infinite_age_for_fail_closed_gates():
    lookup = _MODULE.TfPoseLookup.__new__(_MODULE.TfPoseLookup)
    lookup._node = SimpleNamespace(
        get_clock=lambda: SimpleNamespace(
            now=lambda: Time(seconds=10.0),
        ),
    )
    lookup._future_tolerance_sec = 0.02

    zero_stamp_pose = SimpleNamespace(stamp=Time())
    future_pose = SimpleNamespace(stamp=Time(seconds=10.1))
    past_pose = SimpleNamespace(stamp=Time(seconds=9.75))
    # Simulation-time pose stamps lead the node clock by a few milliseconds.
    slightly_future_pose = SimpleNamespace(stamp=Time(seconds=10.005))

    assert lookup.age_sec(zero_stamp_pose) is None
    assert math.isinf(lookup.age_sec(future_pose))
    assert lookup.age_sec(past_pose) == pytest.approx(0.25)
    assert lookup.age_sec(slightly_future_pose) == 0.0


def test_tf_listener_never_runs_on_the_control_nodes_executor(monkeypatch):
    # On the owning node's executor, control ticks starved /tf and lookups
    # returned poses 0.5 s old. spin_thread with the owning node would instead
    # spin the whole node, ticks included, on a second executor.
    calls = []
    monkeypatch.setattr(
        tf_pose,
        'TransformListener',
        lambda buffer, node, **kwargs: calls.append((node, kwargs)),
    )

    tf_pose.TfPoseLookup(object(), 'world', 'pelvis', 0.0)

    assert len(calls) == 1
    node, kwargs = calls[0]
    assert node is None
    assert kwargs['spin_thread'] is True
    assert kwargs['qos'].depth <= 10


def test_cbf_target_cannot_wind_up_past_the_trained_range():
    waist_pitch = _MODULE.CONTROLLED_JOINTS.index('waist_pitch_joint')
    lower, upper = _MODULE.CONTROLLED_JOINT_TARGET_LIMITS[waist_pitch]
    assert (lower, upper) == pytest.approx((-0.416, 0.416))

    # The waist sits at its -0.52 rad stop while a barrier keeps driving it
    # further; max_lead alone would let the target reach -2.02.
    measured = np.zeros(len(_MODULE.CONTROLLED_JOINTS))
    measured[waist_pitch] = -0.52
    target = measured.copy()
    target[waist_pitch] = -2.04

    clamped = _MODULE.clamp_cbf_target(target, measured, max_lead=1.5)

    assert clamped[waist_pitch] == pytest.approx(-0.416)
    np.testing.assert_allclose(np.delete(clamped, waist_pitch), 0.0)


def test_reenable_resets_filter_target_to_current_measurement():
    measured = np.linspace(-0.25, 0.25, len(_MODULE.CONTROLLED_JOINTS))
    latest_unsafe = np.linspace(0.5, 1.0, len(_MODULE.CONTROLLED_JOINTS))
    logger = _Logger()
    node = SimpleNamespace(
        _cbf_enabled=False,
        q_ctrl=measured,
        q_cbf_target=np.full_like(measured, 9.0),
        q_des_filtered=np.full_like(measured, 8.0),
        q_des_latest=latest_unsafe,
        get_logger=lambda: logger,
    )

    _MODULE.G1CBFNode._cbf_enabled_cb(node, Bool(data=True))

    assert node._cbf_enabled
    assert node.q_cbf_target == pytest.approx(measured)
    assert node.q_cbf_target is not measured
    assert node.q_des_filtered is None
    assert node.q_des_latest is latest_unsafe
    assert logger.messages == ['CBF safety filter enabled']


def test_external_reenable_reseeds_without_changing_overall_gate_or_command():
    measured = np.linspace(-0.3, 0.3, len(_MODULE.CONTROLLED_JOINTS))
    latest_unsafe = np.linspace(0.4, 0.9, len(_MODULE.CONTROLLED_JOINTS))
    logger = _Logger()
    node = SimpleNamespace(
        _cbf_enabled=True,
        _external_enabled=False,
        q_ctrl=measured,
        q_cbf_target=np.full_like(measured, 9.0),
        q_des_filtered=np.full_like(measured, 8.0),
        q_des_latest=latest_unsafe,
        get_logger=lambda: logger,
    )

    _MODULE.G1CBFNode._external_enabled_cb(node, Bool(data=True))

    assert node._external_enabled
    assert node._cbf_enabled
    assert node.q_cbf_target == pytest.approx(measured)
    assert node.q_cbf_target is not measured
    assert node.q_des_filtered is None
    assert node.q_des_latest is latest_unsafe
    assert logger.messages == ['External human-collision CBF enabled']


def test_external_disable_masks_cached_humans_without_mutating_other_targets():
    cached_humans = [{
        'a': np.array([1.0, 0.0, 0.0]),
        'b': np.array([1.0, 0.0, 1.0]),
        'radius': 0.2,
    }]
    q_target = np.linspace(-0.2, 0.2, len(_MODULE.CONTROLLED_JOINTS))
    q_filtered = np.linspace(0.1, 0.4, len(_MODULE.CONTROLLED_JOINTS))
    q_latest = np.linspace(0.3, 0.8, len(_MODULE.CONTROLLED_JOINTS))
    logger = _Logger()
    freshness_calls = []
    node = SimpleNamespace(
        _cbf_enabled=True,
        _external_enabled=True,
        _human_capsules=cached_humans,
        q_ctrl=np.zeros_like(q_target),
        q_cbf_target=q_target,
        q_des_filtered=q_filtered,
        q_des_latest=q_latest,
        get_logger=lambda: logger,
    )

    def current_humans():
        freshness_calls.append(True)
        return cached_humans

    node._current_human_capsules = current_humans
    _MODULE.G1CBFNode._external_enabled_cb(node, Bool(data=False))
    active = _MODULE.G1CBFNode._active_human_capsules(node)

    assert not node._external_enabled
    assert node._cbf_enabled
    assert active == []
    assert freshness_calls == []
    assert node._human_capsules is cached_humans
    assert node.q_cbf_target is q_target
    assert node.q_des_filtered is q_filtered
    assert node.q_des_latest is q_latest
    assert logger.messages == ['External human-collision CBF disabled']


def test_external_disabled_tick_keeps_internal_cbf_and_solver_active():
    joint_count = len(_MODULE.CONTROLLED_JOINTS)
    cached_humans = [{
        'a': np.array([1.0, 0.0, 0.0]),
        'b': np.array([1.0, 0.0, 1.0]),
        'radius': 0.2,
    }]
    calls = {
        'pack': [],
        'external_selector': 0,
        'internal_selector': 0,
        'solver': 0,
    }
    command_pub = _Publisher()

    class FakeCBF:
        def safety_filter(self, *args):
            calls['solver'] += 1
            (
                _z, _u_des, _q_legs, _human_caps, _pair_indices, pair_mask,
                _internal_indices, internal_mask,
            ) = args
            assert not np.asarray(pair_mask).any()
            assert np.asarray(internal_mask).all()
            return _MODULE.jnp.zeros(joint_count, dtype=_MODULE.jnp.float64)

    def pack_humans(pelvis_pose, humans):
        calls['pack'].append((pelvis_pose, humans))
        return (
            _MODULE.jnp.zeros(
                (_MODULE.N_HUMAN_CAPSULES, 7), dtype=_MODULE.jnp.float64,
            ),
            _MODULE.jnp.zeros(_MODULE.N_HUMAN_CAPSULES, dtype=bool),
        )

    def select_external(_z, _q_legs, _capsules, human_mask):
        calls['external_selector'] += 1
        assert not np.asarray(human_mask).any()
        return (
            _MODULE.jnp.zeros((1, 2), dtype=_MODULE.jnp.int32),
            _MODULE.jnp.zeros(1, dtype=bool),
            _MODULE.jnp.full(1, _MODULE.jnp.inf, dtype=_MODULE.jnp.float64),
        )

    def select_internal(_z, _q_legs):
        calls['internal_selector'] += 1
        return (
            _MODULE.jnp.zeros((1, 4), dtype=_MODULE.jnp.int32),
            _MODULE.jnp.ones(1, dtype=bool),
            _MODULE.jnp.zeros(1, dtype=_MODULE.jnp.float64),
        )

    parameters = {
        'dt': 0.01,
        'K': 1.0,
        'max_velocity': 1.0,
        'lpf_gain': 1.0,
        'evaluate_at_actual': True,
        'max_lead': 0.5,
    }
    node = SimpleNamespace(
        q_ctrl=np.zeros(joint_count),
        q_legs=np.zeros(_MODULE.N_LEG_JOINTS),
        q_des_latest=np.full(joint_count, 0.25),
        q_des_filtered=None,
        q_cbf_target=np.zeros(joint_count),
        _cbf_enabled=True,
        _external_enabled=False,
        _base_yaw_cbf=False,
        _human_capsules=cached_humans,
        cbf=FakeCBF(),
        cmd_pub=command_pub,
        get_parameter=lambda name: SimpleNamespace(value=parameters[name]),
        get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=7.0)),
        _current_human_capsules=lambda: pytest.fail(
            'disabled external CBF inspected the human cache'
        ),
        _lookup_pelvis_pose=lambda: pytest.fail(
            'empty active humans unexpectedly requested pelvis TF'
        ),
        _pack_human_capsules=pack_humans,
        _select_active_external_pairs=select_external,
        _select_active_internal_pairs=select_internal,
        _publish_active_pairs=lambda *_args: None,
    )
    node._active_human_capsules = MethodType(
        _MODULE.G1CBFNode._active_human_capsules,
        node,
    )

    _MODULE.G1CBFNode._tick(node)

    assert calls['pack'] == [(None, [])]
    assert calls['external_selector'] == 1
    assert calls['internal_selector'] == 1
    assert calls['solver'] == 1
    assert node._human_capsules is cached_humans
    assert len(command_pub.messages) == 1


def _targetless_tick_node(default_pose_without_targets):
    """A node in control that has received no target, with faked QP inputs."""
    joint_count = len(_MODULE.CONTROLLED_JOINTS)
    solver_u_des = []
    command_pub = _Publisher()
    logger = _Logger()

    class FakeCBF:
        def safety_filter(self, _z, u_des, *_args):
            solver_u_des.append(np.asarray(u_des))
            return _MODULE.jnp.zeros(joint_count, dtype=_MODULE.jnp.float64)

    parameters = {
        'default_pose_without_targets': default_pose_without_targets,
        'dt': 0.01,
        'K': 1.0,
        'max_velocity': 10.0,
        'lpf_gain': 1.0,
        'evaluate_at_actual': True,
        'max_lead': 2.0,
    }
    node = SimpleNamespace(
        q_ctrl=np.zeros(joint_count),
        q_legs=np.zeros(_MODULE.N_LEG_JOINTS),
        q_des_latest=None,
        q_des_filtered=None,
        q_cbf_target=None,
        _cbf_enabled=True,
        _base_yaw_cbf=False,
        _default_pose_logged=False,
        cbf=FakeCBF(),
        cmd_pub=command_pub,
        get_parameter=lambda name: SimpleNamespace(value=parameters[name]),
        get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=7.0)),
        get_logger=lambda: logger,
        _active_human_capsules=lambda: [],
        _pack_human_capsules=lambda _pose, _humans: (
            _MODULE.jnp.zeros(
                (_MODULE.N_HUMAN_CAPSULES, 7), dtype=_MODULE.jnp.float64,
            ),
            _MODULE.jnp.zeros(_MODULE.N_HUMAN_CAPSULES, dtype=bool),
        ),
        _select_active_external_pairs=lambda *_args: (
            _MODULE.jnp.zeros((1, 2), dtype=_MODULE.jnp.int32),
            _MODULE.jnp.zeros(1, dtype=bool),
            _MODULE.jnp.full(1, _MODULE.jnp.inf, dtype=_MODULE.jnp.float64),
        ),
        _select_active_internal_pairs=lambda *_args: (
            _MODULE.jnp.zeros((1, 4), dtype=_MODULE.jnp.int32),
            _MODULE.jnp.ones(1, dtype=bool),
            _MODULE.jnp.zeros(1, dtype=_MODULE.jnp.float64),
        ),
        _publish_active_pairs=lambda *_args: None,
    )
    return node, solver_u_des, command_pub, logger


def test_tick_without_targets_waits_by_default():
    node, solver_u_des, command_pub, _logger = _targetless_tick_node(False)

    _MODULE.G1CBFNode._tick(node)

    assert solver_u_des == []
    assert command_pub.messages == []


def test_tick_without_targets_tracks_the_default_pose_when_enabled():
    node, solver_u_des, command_pub, logger = _targetless_tick_node(True)

    _MODULE.G1CBFNode._tick(node)

    # With K = 1 and the measured pose at zero, the QP is asked to move
    # straight to the default pose.
    assert len(solver_u_des) == 1
    assert solver_u_des[0] == pytest.approx(_MODULE.CONTROLLED_JOINT_DEFAULTS)
    assert node.q_des_filtered == pytest.approx(
        _MODULE.CONTROLLED_JOINT_DEFAULTS
    )
    assert node.q_des_filtered is not _MODULE.CONTROLLED_JOINT_DEFAULTS
    assert len(command_pub.messages) == 1
    assert len(logger.messages) == 1
    # The fallback is not stored, so the first message still fills its
    # missing joints from the measured pose.
    assert node.q_des_latest is None


def test_human_capsules_are_packed_into_the_pelvis_frame():
    yaw = 0.6
    pelvis_pose = SimpleNamespace(
        position=np.array([1.0, -0.5, 0.8]),
        quat=np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)]),
    )
    # 1 m along the pelvis x axis, so it lands at (1, 0, 0) in the pelvis
    # frame.
    ahead = pelvis_pose.position + np.array([math.cos(yaw), math.sin(yaw), 0.0])
    rng = np.random.default_rng(0)
    humans = [{'a': ahead, 'b': pelvis_pose.position, 'radius': 0.05}] + [
        {'a': rng.normal(size=3), 'b': rng.normal(size=3), 'radius': 0.1}
        for _ in range(2)
    ]
    node = _MODULE.G1CBFNode.__new__(_MODULE.G1CBFNode)

    buf, mask = node._pack_human_capsules(pelvis_pose, humans)
    buf = np.asarray(buf)

    assert buf.shape == (_MODULE.N_HUMAN_CAPSULES, 7)
    assert np.asarray(mask).tolist() == (
        [True] * 3 + [False] * (_MODULE.N_HUMAN_CAPSULES - 3)
    )
    np.testing.assert_allclose(buf[0, :6], [1, 0, 0, 0, 0, 0], atol=1e-12)
    for k, human in enumerate(humans):
        np.testing.assert_allclose(
            buf[k, :3], node._world_to_pelvis(human['a'], pelvis_pose),
        )
        np.testing.assert_allclose(
            buf[k, 3:6], node._world_to_pelvis(human['b'], pelvis_pose),
        )
        assert buf[k, 6] == human['radius']
    np.testing.assert_array_equal(buf[3:], 0.0)


def test_human_capsules_beyond_the_cap_are_dropped_with_a_warning():
    logger = _Logger()
    node = SimpleNamespace(
        _world_frame='world',
        _tf_pose_lookup=SimpleNamespace(buffer=None),
        get_logger=lambda: logger,
        get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=5.0)),
    )
    msg = CapsuleArray()
    msg.header.frame_id = 'world'
    msg.header.stamp = Time(seconds=4.9).to_msg()
    for k in range(_MODULE.N_HUMAN_CAPSULES + 3):
        capsule = Capsule()
        capsule.a.x = capsule.b.x = float(k)
        capsule.b.z = 1.0
        capsule.radius = 0.1
        msg.capsules.append(capsule)

    _MODULE.G1CBFNode._human_cb(node, msg)

    assert len(node._human_capsules) == _MODULE.N_HUMAN_CAPSULES
    assert node._human_capsules[-1]['a'][0] == _MODULE.N_HUMAN_CAPSULES - 1
    assert any(
        f'has {_MODULE.N_HUMAN_CAPSULES + 3} capsules' in message
        for message in logger.messages
    )


def test_qp_external_rows_are_capped_by_max_active_pairs():
    every_pair = _MODULE.N_EXTERNAL_ROBOT_BODIES * _MODULE.N_HUMAN_CAPSULES

    assert _MODULE.external_pair_slot_count(385) == 385
    assert _MODULE.external_pair_slot_count(10 * every_pair) == every_pair
    assert _MODULE.external_pair_slot_count(0) == 1


def test_active_pairs_message_lists_the_active_prefix():
    publisher = _Publisher()
    node = SimpleNamespace(active_pairs_pub=publisher)

    _MODULE.G1CBFNode._publish_active_pairs(
        node,
        Time(seconds=3.0).to_msg(),
        np.array([[0, 3], [1, 7], [2, 9]], dtype=np.int32),
        np.array([True, True, False]),
        np.array([0.25, 0.5, np.inf]),
        np.array([[1, 0, 5, 1], [0, 0, 0, 0]], dtype=np.int32),
        np.array([True, False]),
        np.array([0.125, np.inf]),
    )

    msg = publisher.messages[0]
    assert msg.header.frame_id == 'pelvis'
    assert list(msg.robot_body_index) == [0, 1]
    assert list(msg.human_capsule_index) == [3, 7]
    assert list(msg.clearance) == [0.25, 0.5]
    assert list(msg.internal_body_a_index) == [1]
    assert list(msg.internal_sphere_a_index) == [0]
    assert list(msg.internal_body_b_index) == [5]
    assert list(msg.internal_sphere_b_index) == [1]
    assert list(msg.internal_clearance) == [0.125]


def _gated_tick_node(external_enabled, human_age_sec, pose):
    """A node in control whose tick runs the real human and pose gating.

    The clock reads 7.0 s. human_age_sec is the age of the cached
    /human/colliders sample, or None when none was received. The QP and the
    pair selectors are faked.
    """
    node, solver_u_des, command_pub, logger = _targetless_tick_node(True)
    lookups = []
    human_masks = []
    select_external = node._select_active_external_pairs

    def lookup_pelvis_pose():
        lookups.append(True)
        return pose

    def recording_select_external(z, q_legs, human_caps, human_mask):
        human_masks.append(np.asarray(human_mask))
        return select_external(z, q_legs, human_caps, human_mask)

    node.q_ctrl = np.linspace(-0.2, 0.2, len(_MODULE.CONTROLLED_JOINTS))
    node._external_enabled = external_enabled
    node._human_capsules = [] if human_age_sec is None else [_world_human()]
    node._last_human_time = (
        None if human_age_sec is None else Time(seconds=7.0 - human_age_sec)
    )
    node._human_timeout_sec = 0.5
    node._lookup_pelvis_pose = lookup_pelvis_pose
    node._select_active_external_pairs = recording_select_external
    node.active_pairs_pub = _Publisher()
    for name in (
        '_active_human_capsules',
        '_current_human_capsules',
        '_pack_human_capsules',
        '_world_to_pelvis',
        '_publish_empty_active_pairs',
        '_publish_disabled_command',
        '_publish_localization_hold_command',
    ):
        setattr(node, name, MethodType(getattr(_MODULE.G1CBFNode, name), node))
    node._quat_rotate_np = _MODULE.G1CBFNode._quat_rotate_np
    node._quat_conjugate_np = _MODULE.G1CBFNode._quat_conjugate_np
    return node, solver_u_des, command_pub, logger, lookups, human_masks


_PELVIS_POSE = SimpleNamespace(
    position=np.array([0.5, -0.25, 0.8]),
    quat=np.array([0.0, 0.0, 0.0, 1.0]),
)


@pytest.mark.parametrize(
    ('external_enabled', 'human_age_sec', 'pose'),
    [
        (False, 0.1, _PELVIS_POSE),
        (False, 0.1, None),
        (True, None, None),
        (True, 1.0, None),
    ],
    ids=[
        'external-off', 'external-off-without-pose', 'no-colliders',
        'stale-colliders',
    ],
)
def test_tick_without_humans_to_avoid_needs_no_pelvis_pose(
        external_enabled, human_age_sec, pose):
    # Self-collision is all that is left, and it does not depend on where
    # the robot stands: the QP runs with or without world -> pelvis. The
    # workspace circle is cmd_vel_cbf_node's constraint, so this node keeps
    # no workspace state that could make the pose required.
    node, solver_u_des, command_pub, logger, lookups, human_masks = (
        _gated_tick_node(external_enabled, human_age_sec, pose)
    )

    _MODULE.G1CBFNode._tick(node)

    assert lookups == []
    assert len(solver_u_des) == 1
    assert len(human_masks) == 1
    assert not human_masks[0].any()
    assert len(command_pub.messages) == 1
    stale_warnings = [m for m in logger.messages if 'stale by' in m]
    assert len(stale_warnings) == (1 if human_age_sec == 1.0 else 0)


def test_tick_with_fresh_humans_solves_with_them_in_the_pelvis_frame():
    node, solver_u_des, command_pub, _logger, lookups, human_masks = (
        _gated_tick_node(True, 0.1, _PELVIS_POSE)
    )
    packed = []
    pack = node._pack_human_capsules

    def recording_pack(pelvis_pose, humans):
        packed.append(pack(pelvis_pose, humans))
        return packed[-1]

    node._pack_human_capsules = recording_pack

    _MODULE.G1CBFNode._tick(node)

    assert lookups == [True]
    assert len(solver_u_des) == 1
    assert np.flatnonzero(human_masks[0]).tolist() == [0]
    human = _world_human()
    np.testing.assert_allclose(
        packed[0][0][0],
        np.concatenate([
            human['a'] - _PELVIS_POSE.position,
            human['b'] - _PELVIS_POSE.position,
            [human['radius']],
        ]),
    )
    assert len(command_pub.messages) == 1


@pytest.mark.parametrize('base_yaw_cbf', [False, True])
def test_tick_with_fresh_humans_and_no_pelvis_pose_holds_the_measured_joints(
        base_yaw_cbf):
    node, solver_u_des, command_pub, _logger, lookups, human_masks = (
        _gated_tick_node(True, 0.1, None)
    )
    node._base_yaw_cbf = base_yaw_cbf
    node.yaw_rate_pub = _Publisher()
    node.q_cbf_target = np.full_like(node.q_ctrl, 0.6)
    node.q_des_filtered = np.full_like(node.q_ctrl, 0.7)

    _MODULE.G1CBFNode._tick(node)

    # Neither the pair selection nor the QP ran.
    assert lookups == [True]
    assert solver_u_des == []
    assert human_masks == []
    assert node.q_cbf_target == pytest.approx(node.q_ctrl)
    assert node.q_des_filtered is None
    assert len(command_pub.messages) == 1
    command = command_pub.messages[0]
    assert command.position == pytest.approx(node.q_ctrl)
    assert command.velocity == pytest.approx(np.zeros_like(node.q_ctrl))
    # With the base yaw in the QP, the hold stops the turn as well.
    assert [msg.data for msg in node.yaw_rate_pub.messages] == (
        [0.0] if base_yaw_cbf else []
    )


# ----------------------------------------------------------------------
# Base yaw rate as a 12th control, and the weighted QP cost
# ----------------------------------------------------------------------

def _base_yaw_tick_node(solver_output):
    """A node in control with base_yaw_cbf on and a faked 12-control QP."""
    node, _solver_u_des, command_pub, _logger = _targetless_tick_node(True)
    solver_calls = []
    selector_states = []

    class FakeCBF:
        def safety_filter(self, z, u_des, yaw_limits, *args):
            # The 6 barrier arguments follow, as without the yaw control.
            assert len(args) == 6
            solver_calls.append(
                (np.asarray(z), np.asarray(u_des), np.asarray(yaw_limits))
            )
            return _MODULE.jnp.asarray(solver_output)

    select_external = node._select_active_external_pairs
    select_internal = node._select_active_internal_pairs

    def recording_select_external(z, *args):
        selector_states.append(np.asarray(z))
        return select_external(z, *args)

    def recording_select_internal(z, *args):
        selector_states.append(np.asarray(z))
        return select_internal(z, *args)

    node.cbf = FakeCBF()
    node.q_ctrl = np.linspace(-0.2, 0.2, len(_MODULE.CONTROLLED_JOINTS))
    node._select_active_external_pairs = recording_select_external
    node._select_active_internal_pairs = recording_select_internal
    node._base_yaw_cbf = True
    node._base_yaw_slow_only = True
    node._max_yaw_rate = 1.0
    node._yaw_cmd_timeout_sec = 0.2
    node._yaw_cmd = 0.8
    # The stub clock reads 7.0 s.
    node._yaw_cmd_time = Time(seconds=6.95)
    node.yaw_rate_pub = _Publisher()
    for name in ('_nominal_yaw_rate', '_yaw_limits'):
        setattr(node, name, MethodType(getattr(_MODULE.G1CBFNode, name), node))
    return node, solver_calls, selector_states, command_pub


def test_base_yaw_tick_solves_twelve_controls_and_integrates_eleven_joints():
    joint_count = len(_MODULE.CONTROLLED_JOINTS)
    solver_output = np.append(np.linspace(0.1, 1.1, joint_count), 0.37)
    node, solver_calls, selector_states, command_pub = _base_yaw_tick_node(
        solver_output,
    )
    measured = node.q_ctrl.copy()

    _MODULE.G1CBFNode._tick(node)

    assert len(solver_calls) == 1
    z, u_des, yaw_limits = solver_calls[0]
    # Full authority, and the yaw rate may only go from the command to zero.
    assert yaw_limits.dtype == np.float64
    assert yaw_limits == pytest.approx([1.0, 0.0, 0.8])
    assert z.shape == (joint_count + 1,)
    assert z[:joint_count] == pytest.approx(measured)
    assert z[joint_count] == 0.0
    assert u_des.shape == (joint_count + 1,)
    # K = 1 towards the default pose for the joints, /cmd_vel for the yaw.
    assert u_des[:joint_count] == pytest.approx(
        _MODULE.CONTROLLED_JOINT_DEFAULTS - measured
    )
    assert u_des[joint_count] == pytest.approx(0.8)
    # Pair selection keeps working on the joints alone.
    assert [state.shape for state in selector_states] == [(joint_count,)] * 2

    assert [msg.data for msg in node.yaw_rate_pub.messages] == [0.37]
    assert node.q_cbf_target.shape == (joint_count,)
    assert node.q_cbf_target == pytest.approx(
        measured + 0.01 * solver_output[:joint_count]
    )
    assert len(command_pub.messages) == 1
    command = command_pub.messages[0]
    assert command.name == list(_MODULE.CONTROLLED_JOINTS)
    assert command.position == pytest.approx(node.q_cbf_target)
    assert command.velocity == pytest.approx(solver_output[:joint_count])


@pytest.mark.parametrize('bad_index', [0, len(_MODULE.CONTROLLED_JOINTS)])
def test_base_yaw_rate_is_not_published_for_a_non_finite_solution(bad_index):
    solver_output = np.zeros(len(_MODULE.CONTROLLED_JOINTS) + 1)
    solver_output[bad_index] = np.nan
    node, solver_calls, _states, _command_pub = _base_yaw_tick_node(
        solver_output,
    )

    _MODULE.G1CBFNode._tick(node)

    assert len(solver_calls) == 1
    assert node.yaw_rate_pub.messages == []


@pytest.mark.parametrize(
    (
        'slow_only', 'yaw_cmd', 'subscribers', 'solver_yaw',
        'expected_limits', 'expected_yaw',
    ),
    [
        (True, 0.8, 1, -0.05, [1.0, 0.0, 0.8], 0.0),
        (True, 0.8, 1, 0.9, [1.0, 0.0, 0.8], 0.8),
        (True, -0.4, 1, -0.1, [1.0, -0.4, 0.0], -0.1),
        (True, -0.4, 1, 0.3, [1.0, -0.4, 0.0], 0.0),
        (True, 0.0, 1, 1e-4, [0.0, -1.0, 1.0], 0.0),
        (False, 0.0, 1, -0.6, [1.0, -1.0, 1.0], -0.6),
        (False, 0.8, 1, 1.2, [1.0, -1.0, 1.0], 1.0),
        (True, 0.8, 0, 0.8003, [0.0, -1.0, 1.0], 0.8),
        (False, 0.8, 0, 0.8003, [0.0, -1.0, 1.0], 0.8),
    ],
    ids=[
        'slow-only-cannot-reverse', 'slow-only-cannot-speed-up',
        'slow-only-negative-command', 'slow-only-negative-cannot-reverse',
        'slow-only-neutral-stick', 'free-starts-a-turn', 'free-clamped',
        'no-subscriber-slow-only', 'no-subscriber-free',
    ],
)
def test_base_yaw_authority_and_bounds(
        slow_only, yaw_cmd, subscribers, solver_yaw, expected_limits,
        expected_yaw):
    solver_output = np.append(
        np.zeros(len(_MODULE.CONTROLLED_JOINTS)), solver_yaw,
    )
    node, solver_calls, _states, _command_pub = _base_yaw_tick_node(
        solver_output,
    )
    node._base_yaw_slow_only = slow_only
    node._yaw_cmd = yaw_cmd
    node.yaw_rate_pub = _Publisher(subscription_count=subscribers)
    logger = node.get_logger()
    logged_before = len(logger.messages)

    _MODULE.G1CBFNode._tick(node)

    _z, u_des, yaw_limits = solver_calls[0]
    assert u_des[-1] == pytest.approx(yaw_cmd)
    assert yaw_limits == pytest.approx(expected_limits)
    assert [msg.data for msg in node.yaw_rate_pub.messages] == pytest.approx(
        [expected_yaw]
    )
    warnings = [
        message for message in logger.messages[logged_before:]
        if 'no subscriber' in message
    ]
    assert len(warnings) == (1 if subscribers == 0 else 0)


@pytest.mark.parametrize(
    ('cbf_enabled', 'expected_yaw'), [(False, []), (True, [0.0])],
    ids=['disabled', 'localization-hold'],
)
def test_base_yaw_rate_without_a_qp_solve(cbf_enabled, expected_yaw):
    """Silent while the CBF is off; a localization hold stops the turn."""
    measured = np.linspace(-0.4, 0.4, len(_MODULE.CONTROLLED_JOINTS))
    command_pub = _Publisher()
    yaw_rate_pub = _Publisher()
    node = SimpleNamespace(
        q_ctrl=measured,
        q_des_latest=np.full_like(measured, 0.8),
        q_des_filtered=None,
        q_cbf_target=None,
        _cbf_enabled=cbf_enabled,
        _base_yaw_cbf=True,
        cmd_pub=command_pub,
        yaw_rate_pub=yaw_rate_pub,
        active_pairs_pub=_Publisher(),
        get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=12.0)),
        _active_human_capsules=lambda: [_world_human()],
        _lookup_pelvis_pose=lambda: None,
    )
    for name in (
        '_publish_empty_active_pairs',
        '_publish_disabled_command',
        '_publish_localization_hold_command',
    ):
        setattr(node, name, MethodType(getattr(_MODULE.G1CBFNode, name), node))

    _MODULE.G1CBFNode._tick(node)

    assert len(command_pub.messages) == 1
    assert [msg.data for msg in yaw_rate_pub.messages] == expected_yaw


@pytest.mark.parametrize('value', [0.0, -0.2, math.nan, math.inf])
def test_require_positive_rejects_zero_negative_and_non_finite(value):
    # yaw_cmd_timeout_sec, max_yaw_rate and the QP weights go through it.
    with pytest.raises(ValueError, match='yaw_cmd_timeout_sec'):
        _MODULE.require_positive('yaw_cmd_timeout_sec', value)


def test_require_positive_returns_the_value():
    assert _MODULE.require_positive('yaw_cmd_timeout_sec', 0.2) == 0.2


@pytest.mark.parametrize(
    ('yaw_cmd', 'received_at', 'expected'),
    [
        (0.8, 6.95, 0.8),
        (-0.4, 6.8, -0.4),
        (3.0, 6.95, 1.0),
        (-3.0, 7.0, -1.0),
        (0.8, 6.75, 0.0),
        (0.8, None, 0.0),
        (0.8, 7.5, 0.0),
        (math.nan, 6.95, 0.0),
    ],
    ids=[
        'fresh', 'at-timeout', 'clamp-high', 'clamp-low', 'stale',
        'never-received', 'clock-went-back', 'non-finite',
    ],
)
def test_nominal_yaw_rate_is_the_fresh_clamped_command(
        yaw_cmd, received_at, expected):
    node = SimpleNamespace(
        _yaw_cmd=yaw_cmd,
        _yaw_cmd_time=None if received_at is None else Time(
            seconds=received_at,
        ),
        _yaw_cmd_timeout_sec=0.2,
        _max_yaw_rate=1.0,
        get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=7.0)),
    )

    assert _MODULE.G1CBFNode._nominal_yaw_rate(node) == pytest.approx(expected)


def test_cmd_vel_yaw_rate_is_stored_with_its_receipt_time():
    node = SimpleNamespace(
        _yaw_cmd=0.0,
        _yaw_cmd_time=None,
        get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=3.5)),
    )
    msg = Twist()
    msg.linear.x = 0.9
    msg.angular.z = -0.6

    _MODULE.G1CBFNode._cmd_vel_cb(node, msg)

    assert node._yaw_cmd == -0.6
    assert node._yaw_cmd_time == Time(seconds=3.5)


def _hand_scenario(side):
    """Raised arms and an upright human capsule ahead of one hand.

    side is +1 for the left hand and -1 for the right one; the two scenes
    are mirror images.
    """
    jnp = _MODULE.jnp
    z = np.array(_MODULE.CONTROLLED_JOINT_DEFAULTS)
    z[_MODULE.CONTROLLED_JOINTS.index('left_shoulder_roll_joint')] = 0.6
    z[_MODULE.CONTROLLED_JOINTS.index('right_shoulder_roll_joint')] = -0.6
    q_legs = np.zeros(_MODULE.N_LEG_JOINTS)
    human_capsules = np.zeros((_MODULE.N_HUMAN_CAPSULES, 7))
    human_capsules[0] = [
        0.25, side * 0.41, -0.32, 0.25, side * 0.41, 0.08, 0.08,
    ]
    hand = 'left_hand' if side > 0 else 'right_hand'
    args = (
        q_legs, human_capsules,
        np.array([[jax_kinematics.BODY_INDEX[hand], 0]], dtype=np.int32),
        np.array([True]),
        jnp.zeros((1, 4), dtype=jnp.int32), jnp.zeros(1, dtype=bool),
    )
    return z, args


def _weighted_joint_costs():
    """Unit weights, except 25 on the left shoulder pitch and right elbow."""
    joints = _MODULE.CONTROLLED_JOINTS
    weights = np.ones(len(joints))
    weights[joints.index('left_shoulder_pitch_joint')] = 25.0
    weights[joints.index('right_elbow_joint')] = 25.0
    return weights


_ONE_SLOT_CONFIG_ARGS = dict(
    external_margin_phi=0.05, external_pair_slots=1, solver_tol=1e-6,
)


@pytest.fixture(scope='module')
def weighted_filter():
    """The node's filter around a one-slot QP with the weighted joints."""
    config = _MODULE.G1CollisionCBFConfig(
        **_ONE_SLOT_CONFIG_ARGS,
        cost_weights=_weighted_joint_costs(),
        base_yaw_control=False,
        max_yaw_rate=0.5,
    )
    cbf = _MODULE.CBF.from_config(config)
    return cbf, _MODULE.make_safety_filter(cbf, 100)


def test_heavier_joint_moves_less_in_the_weighted_qp(weighted_filter):
    joints = _MODULE.CONTROLLED_JOINTS
    left_shoulder = joints.index('left_shoulder_pitch_joint')
    left_elbow = joints.index('left_elbow_joint')
    right_shoulder = joints.index('right_shoulder_pitch_joint')
    right_elbow = joints.index('right_elbow_joint')
    # Shoulder pitch and elbow can both move a hand away from the human.
    # The left arm pays 25 times more for its shoulder, the right arm for
    # its elbow, so one compiled QP shows both cases on mirrored scenes.
    weights = _weighted_joint_costs()
    cbf, safety_filter = weighted_filter
    z, left_args = _hand_scenario(1.0)
    _z, right_args = _hand_scenario(-1.0)
    no_motion = np.zeros(len(joints))

    left = np.asarray(safety_filter(z, no_motion, *left_args))
    right = np.asarray(safety_filter(z, no_motion, *right_args))

    assert abs(left[left_elbow]) > 0.1
    assert abs(right[right_shoulder]) > 0.1
    assert abs(left[left_shoulder]) < 0.2 * abs(right[right_shoulder])
    assert abs(right[right_elbow]) < 0.2 * abs(left[left_elbow])
    # With one active constraint each joint moves in proportion to its
    # sensitivity divided by its weight, so swapping the heavy joint changes
    # the shoulder-to-elbow ratio by 25 * 25.
    assert (
        (left[left_shoulder] / left[left_elbow])
        / (right[right_shoulder] / right[right_elbow])
    ) == pytest.approx(1.0 / 625.0, rel=1e-2)

    # A nominal velocity that does not satisfy the barrier: the solution is
    # the weighted projection onto the human constraint.
    nominal = np.full(len(joints), 0.05)
    solution = np.asarray(safety_filter(z, nominal, *left_args))
    _P, _q, _A, _b, G, h = cbf.qp_data(z, nominal, *left_args)
    row = jax_kinematics.N_SELF_PAIRS
    a = -np.asarray(G[row])
    shortfall = -float(h[row]) - a @ nominal
    assert shortfall > 0.0
    expected = nominal + shortfall * (a / weights) / (a @ (a / weights))
    assert solution == pytest.approx(expected, abs=1e-4)

    # The row layout make_safety_filter relies on for the yaw limits, which
    # _TinyCBF below copies: barriers, then u <= u_max, then -u <= -u_min.
    limit_rows = np.vstack([np.eye(len(joints)), -np.eye(len(joints))])
    np.testing.assert_array_equal(G[cbf.num_cbf:], limit_rows)
    np.testing.assert_array_equal(
        h[cbf.num_cbf:], np.concatenate([cbf.u_max, -np.asarray(cbf.u_min)]),
    )


def test_tick_hands_the_real_qp_its_barrier_arguments(weighted_filter):
    # The tick passes the barrier arguments positionally. With the compiled
    # QP in place of a fake, a human next to the left hand has to come out
    # as the solve of that scene, which it only does when every argument
    # lands in its place in G1CollisionCBFConfig.h_1.
    jnp = _MODULE.jnp
    joint_count = len(_MODULE.CONTROLLED_JOINTS)
    _cbf, safety_filter = weighted_filter
    z, barrier_args = _hand_scenario(1.0)
    _q_legs, capsules_pelvis, pair_indices, pair_mask = barrier_args[:4]
    # The same capsule as /human/colliders delivers it: in world, with the
    # pelvis away from the origin and turned.
    yaw = 0.5
    pose = SimpleNamespace(
        position=np.array([2.0, -1.0, 0.8]),
        quat=np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)]),
    )

    def to_world(point_pelvis):
        return pose.position + _MODULE.G1CBFNode._quat_rotate_np(
            pose.quat, point_pelvis,
        )

    node, _u_des, command_pub, _logger, lookups, _masks = _gated_tick_node(
        True, 0.1, pose,
    )
    node._human_capsules = [{
        'a': to_world(capsules_pelvis[0, :3]),
        'b': to_world(capsules_pelvis[0, 3:6]),
        'radius': capsules_pelvis[0, 6],
    }]
    node.cbf = SimpleNamespace(safety_filter=safety_filter)
    node.q_ctrl = z
    # Already at the target, so the nominal velocity is zero.
    node.q_des_latest = z.copy()
    node._select_active_external_pairs = lambda *_args: (
        pair_indices, pair_mask, np.zeros(1),
    )
    node._select_active_internal_pairs = lambda *_args: (
        jnp.zeros((1, 4), dtype=jnp.int32),
        jnp.zeros(1, dtype=bool),
        jnp.full(1, jnp.inf, dtype=jnp.float64),
    )

    _MODULE.G1CBFNode._tick(node)

    expected = np.asarray(
        safety_filter(z, np.zeros(joint_count), *barrier_args)
    )
    assert lookups == [True]
    assert np.abs(expected).max() > 0.1
    assert len(command_pub.messages) == 1
    np.testing.assert_allclose(
        command_pub.messages[0].velocity, expected, atol=1e-4,
    )


class _TinyCBF:
    """One barrier a . u >= required on a few controls, in cbfpy's QP layout.

    Small enough to compile in a second or two, so the yaw limits of
    make_safety_filter are solved for real against closed-form answers.
    """

    def __init__(self, barrier, weights, limit=1.5):
        self.barrier = np.asarray(barrier, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.m = len(self.weights)
        self.num_cbf = 1
        self.limit = limit
        self.solver_tol = 1e-8
        self.constraint_relaxation_penalties = (1e4,) + (1e5,) * (2 * self.m)

    def qp_data(self, z, u_des, required):
        del z
        jnp = _MODULE.jnp
        eye = jnp.eye(self.m)
        G = jnp.concatenate([-self.barrier[None], eye, -eye])
        h = jnp.concatenate([
            -jnp.atleast_1d(required), jnp.full(2 * self.m, self.limit),
        ])
        return (
            2.0 * jnp.diag(self.weights), -2.0 * self.weights * u_des,
            None, None, G, h,
        )

    def projection(self, nominal, required):
        """Closed-form solution while no control limit is active."""
        nominal = np.asarray(nominal, dtype=np.float64)
        step = self.barrier / self.weights
        shortfall = max(0.0, required - self.barrier @ nominal)
        return nominal + shortfall * step / (self.barrier @ step)


def test_yaw_limits_of_the_safety_filter_in_a_real_solve():
    # Two joints and the yaw rate; a positive yaw rate helps the barrier.
    with_yaw = _TinyCBF(barrier=[1.0, 0.5, 2.0], weights=[1.0, 4.0, 1.0])
    joints = _TinyCBF(barrier=[1.0, 0.5], weights=[1.0, 4.0])
    yaw_filter = _MODULE.make_safety_filter(with_yaw, 100, yaw_index=2)
    joint_filter = _MODULE.make_safety_filter(joints, 100)
    z = np.zeros(3)

    def solve(yaw_nominal, yaw_limits, required=1.0):
        return np.asarray(yaw_filter(
            z, np.array([0.0, 0.0, yaw_nominal]), np.array(yaw_limits),
            np.array(required),
        ))

    joints_only = np.asarray(joint_filter(z[:2], np.zeros(2), np.array(1.0)))
    assert joints_only == pytest.approx(
        joints.projection([0.0, 0.0], 1.0), abs=1e-5,
    )

    # Full authority and the config's limits: the base takes its share.
    free = solve(0.0, [1.0, -1.5, 1.5])
    assert free == pytest.approx(
        with_yaw.projection([0.0, 0.0, 0.0], 1.0), abs=1e-5,
    )
    assert free[2] > 0.3
    assert np.linalg.norm(free[:2]) < 0.5 * np.linalg.norm(joints_only)

    # No authority (nothing applies the yaw rate, or a neutral stick in
    # slow-only mode): the joints get the solution of the QP without the yaw
    # control and the yaw rate stays nominal, whichever way it turns.
    for yaw_nominal in (0.0, 0.3, -0.4):
        unused = solve(yaw_nominal, [0.0, -1.5, 1.5])
        assert unused[:2] == pytest.approx(joints_only, abs=1e-5)
        assert unused[2] == pytest.approx(yaw_nominal, abs=1e-5)

    # Slow-only bounds [min(0, nominal), max(0, nominal)]. A turn that hurts
    # is slowed as far as the barrier asks for...
    slowed = solve(-0.4, [1.0, -0.4, 0.0], required=-0.5)
    assert slowed == pytest.approx(
        with_yaw.projection([0.0, 0.0, -0.4], -0.5), abs=1e-5,
    )
    assert -0.4 < slowed[2] < -0.1
    # ...down to a stop but never reversed; the joints then do the rest.
    stopped = solve(-0.4, [1.0, -0.4, 0.0])
    assert stopped[2] == pytest.approx(0.0, abs=1e-5)
    assert stopped[:2] == pytest.approx(joints_only, abs=1e-5)
    # A turn that helps is kept, not sped up.
    kept = solve(0.2, [1.0, 0.0, 0.2])
    assert kept[2] == pytest.approx(0.2, abs=1e-5)
    assert kept[:2] == pytest.approx(
        joints.projection([0.0, 0.0], 1.0 - 2.0 * 0.2), abs=1e-5,
    )
    # The bounds replace the config's limits and do not shift other rows.
    capped = solve(0.0, [1.0, -0.1, 0.1])
    assert capped[2] == pytest.approx(0.1, abs=1e-5)
    assert capped[:2] == pytest.approx(
        joints.projection([0.0, 0.0], 1.0 - 2.0 * 0.1), abs=1e-5,
    )


def test_weights_and_the_base_yaw_switch_change_only_the_qp_objective(
        weighted_filter):
    joint_count = len(_MODULE.CONTROLLED_JOINTS)
    weighted_cbf, _filter = weighted_filter
    # Built without any of the new arguments.
    plain = _MODULE.CBF.from_config(
        _MODULE.G1CollisionCBFConfig(**_ONE_SLOT_CONFIG_ARGS)
    )
    z, args = _hand_scenario(1.0)
    u_des = np.linspace(-1.0, 1.0, joint_count)

    qp = plain.qp_data(z, u_des, *args)
    weighted_qp = weighted_cbf.qp_data(z, u_des, *args)

    np.testing.assert_array_equal(qp[0], 2.0 * np.eye(joint_count))
    np.testing.assert_array_equal(qp[1], -2.0 * u_des)
    weights = _weighted_joint_costs()
    np.testing.assert_array_equal(weighted_qp[0], 2.0 * np.diag(weights))
    np.testing.assert_array_equal(weighted_qp[1], -2.0 * weights * u_des)
    for got, expected in zip(weighted_qp[2:], qp[2:]):
        np.testing.assert_array_equal(got, expected)
