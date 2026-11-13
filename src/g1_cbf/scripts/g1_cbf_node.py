#!/usr/bin/env python3
"""CBF safety filter node for G1 humanoid collision avoidance.

Uses cbfpy (JAX-based CBF-QP) with hardcoded JAX forward kinematics.
The entire pipeline (FK → proximity → QP) runs on GPU via JAX.

Subscribes to /joint_commands_unsafe, applies CBF-QP filtering,
publishes safe commands on /joint_commands at a fixed rate.

With base_yaw_cbf the base yaw rate is a 12th control of the same QP: the
nominal value is angular.z of /cmd_vel and the filtered one is published on
/cbf/yaw_rate_safe for cmd_vel_cbf_node. The QP counts on that yaw rate
being applied, so it gets a say only while the topic has a subscriber.
"""

import array
import gc

import numpy as np
import jax
import jax.numpy as jnp
import qpax
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64
from tf2_ros import TransformException

from cbfpy import CBF
from functools import partial

from g1_cbf.active_pairs import (
    N_EXTERNAL_ROBOT_BODIES,
    make_internal_sphere_pair_indices,
    select_active_external_pairs_jax,
    select_active_internal_sphere_pairs_jax,
)
from g1_cbf.cbf_config import G1CollisionCBFConfig
from g1_cbf.human_capsules import (
    capsule_arrays,
    human_data_is_fresh,
    human_data_time,
)
from g1_cbf.jax_kinematics import (
    CONTROLLED_JOINTS,
    CONTROLLED_JOINT_DEFAULTS,
    CONTROLLED_JOINT_TARGET_LIMITS,
    LEG_JOINTS,
    N_HUMAN_CAPSULES,
    N_CONTROLLED_JOINTS,
    N_LEG_JOINTS,
    compute_sphere_counts,
)
from g1_cbf.tf_pose import (
    TfPoseLookup,
    normalize_frame,
    resolve_lookup_timeout_sec,
)
from g1_cbf_msg.msg import (
    ActiveCollisionPairs,
    CapsuleArray,
    WorkspaceState,
)

WORLD_FRAME = 'world'
PELVIS_FRAME = 'pelvis'


def _int32_array(values):
    return array.array('i', np.asarray(values, dtype=np.int32).tobytes())


def _float32_array(values):
    return array.array('f', np.asarray(values, dtype=np.float32).tobytes())


def external_pair_slot_count(max_active_pairs):
    """Robot-human pair rows in the QP, filled with the nearest pairs.

    Applies with and without the distance filter: every pair of
    N_HUMAN_CAPSULES (7 per capsule) would make each tick far too slow.
    """
    return max(1, min(
        int(max_active_pairs), N_EXTERNAL_ROBOT_BODIES * N_HUMAN_CAPSULES,
    ))


def clamp_cbf_target(target, q_actual, max_lead):
    """Keep the integrated CBF target near the measured joints and in range.

    Without the range limit the target winds up past a joint's mechanical
    stop whenever a barrier keeps pushing that joint (for example the waist
    holding the head inside the workspace circle), and the policy then sees a
    command far outside its training range.
    """
    target = np.clip(target, q_actual - max_lead, q_actual + max_lead)
    return np.clip(
        target,
        CONTROLLED_JOINT_TARGET_LIMITS[:, 0],
        CONTROLLED_JOINT_TARGET_LIMITS[:, 1],
    )


def require_positive(name, value):
    """The value as a float, or a ValueError unless it is finite and > 0."""
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f'{name} must be finite and positive')
    return value


def make_safety_filter(cbf, max_iter, yaw_index=None):
    """cbf.safety_filter with max_iter set, which cbfpy does not expose.

    With yaw_index, the index of the base yaw control, the filter takes
    yaw_limits = [authority, min, max] after u_des. The authority scales how
    much the yaw rate counts toward the barriers: at 0 the other controls
    get the solution of the QP without the yaw control and the yaw rate
    stays at its nominal value. min and max replace the yaw rate limits of
    the config for that solve.
    """

    def _solve(P, q, G, h):
        x_qp = qpax.solve_qp_elastic_primal(
            P, q, G, h,
            penalty=jnp.asarray(cbf.constraint_relaxation_penalties),
            solver_tol=cbf.solver_tol,
            max_iter=max_iter,
        )
        return x_qp[:cbf.m]

    if yaw_index is None:
        @jax.jit
        def _safety_filter(z, u_des, *args, **kwargs):
            P, q, A, b, G, h = cbf.qp_data(z, u_des, *args, **kwargs)
            return _solve(P, q, G, h)

        return _safety_filter

    # cbfpy stacks the rows as barriers, u <= u_max, -u <= -u_min.
    yaw_max_row = cbf.num_cbf + yaw_index
    yaw_min_row = yaw_max_row + cbf.m

    @jax.jit
    def _yaw_safety_filter(z, u_des, yaw_limits, *args, **kwargs):
        P, q, A, b, G, h = cbf.qp_data(z, u_des, *args, **kwargs)
        G = G.at[:cbf.num_cbf, yaw_index].multiply(yaw_limits[0])
        h = h.at[yaw_max_row].set(yaw_limits[2])
        h = h.at[yaw_min_row].set(-yaw_limits[1])
        return _solve(P, q, G, h)

    return _yaw_safety_filter


class G1CBFNode(Node):
    def __init__(self):
        super().__init__('g1_cbf_node')

        # Parameters
        self.declare_parameter('dt', 0.02)
        self.declare_parameter('internal_margin_phi', 0.001)
        self.declare_parameter('external_margin_phi', 0.001)
        self.declare_parameter('internal_gamma', 5.0)
        self.declare_parameter('external_gamma', 5.0)
        self.declare_parameter('K', 5.0)
        self.declare_parameter('max_velocity', 2.0)
        self.declare_parameter('lpf_gain', 0.0)
        self.declare_parameter('max_lead', 2.0)
        self.declare_parameter('evaluate_at_actual', True)
        self.declare_parameter('default_pose_without_targets', False)
        self.declare_parameter('collision_geometry', 'capsules')
        self.declare_parameter('sphere_interpolation_level', 0)
        self.declare_parameter('sphere_radius_gain', 1.0)
        self.declare_parameter('publish_viz', False)
        self.declare_parameter('max_iter', 100)
        self.declare_parameter('solver_tol', 1e-3)
        self.declare_parameter('human_half_lengths', [
            0.33, 0.20, 0.20, 0.145, 0.145, 0.225, 0.225,
            0.16, 0.16, 0.225, 0.225,
        ])
        self.declare_parameter('human_radii', [
            0.10, 0.05, 0.05, 0.05, 0.05, 0.065, 0.065,
            0.10, 0.10, 0.065, 0.065,
        ])
        self.declare_parameter('human_radius_scale', 1.0)
        self.declare_parameter('external_filter_enabled', True)
        self.declare_parameter('external_activation_distance', 0.35)
        self.declare_parameter('external_max_active_pairs', 385)
        self.declare_parameter('external_always_keep_nearest', 4)
        self.declare_parameter('external_torso_margin_phi', 0.1)
        self.declare_parameter('external_torso_gamma', 0.3)
        self.declare_parameter('internal_filter_enabled', True)
        self.declare_parameter('internal_activation_distance', 0.20)
        self.declare_parameter('internal_max_active_pairs', 48)
        self.declare_parameter('internal_always_keep_nearest', 12)
        self.declare_parameter('area_cbf', True)
        self.declare_parameter('head_circle_cbf_enabled', True)
        self.declare_parameter('head_collider_radius', 0.3)
        self.declare_parameter('world_circle_radius', 3.0)
        self.declare_parameter('world_frame', WORLD_FRAME)
        self.declare_parameter('pelvis_frame', PELVIS_FRAME)
        self.declare_parameter('human_timeout_sec', 0.5)
        self.declare_parameter('tf_lookup_timeout_sec', 0.0)
        self.declare_parameter('tf_timeout_sec', 0.0)
        self.declare_parameter('tf_stale_timeout_sec', 0.5)
        qp_weight_names = list(CONTROLLED_JOINTS) + ['base_yaw']
        for name in qp_weight_names:
            self.declare_parameter(f'qp_weights.{name}', 1.0)
        self.declare_parameter('base_yaw_cbf', False)
        self.declare_parameter('base_yaw_slow_only', False)
        self.declare_parameter('max_yaw_rate', 1.0)
        self.declare_parameter('yaw_cmd_timeout_sec', 0.2)

        dt = self.get_parameter('dt').value
        internal_gamma = float(self.get_parameter('internal_gamma').value)
        external_gamma = float(self.get_parameter('external_gamma').value)
        internal_margin_phi = float(
            self.get_parameter('internal_margin_phi').value
        )
        external_margin_phi = float(
            self.get_parameter('external_margin_phi').value
        )
        external_torso_margin_phi = float(
            self.get_parameter('external_torso_margin_phi').value
        )
        external_torso_gamma = float(
            self.get_parameter('external_torso_gamma').value
        )
        max_velocity = self.get_parameter('max_velocity').value
        head_collider_radius = float(
            self.get_parameter('head_collider_radius').value
        )
        world_circle_radius = float(
            self.get_parameter('world_circle_radius').value
        )
        area_cbf = bool(self.get_parameter('area_cbf').value)
        # Checked before the TF listener thread starts, which would keep the
        # process alive after a ValueError.
        self._base_yaw_cbf = bool(self.get_parameter('base_yaw_cbf').value)
        self._base_yaw_slow_only = bool(
            self.get_parameter('base_yaw_slow_only').value
        )
        self._max_yaw_rate = require_positive(
            'max_yaw_rate', self.get_parameter('max_yaw_rate').value,
        )
        # Zero is rejected, not read as "no timeout" like human_timeout_sec:
        # an old yaw command must never stay the nominal one.
        self._yaw_cmd_timeout_sec = require_positive(
            'yaw_cmd_timeout_sec',
            self.get_parameter('yaw_cmd_timeout_sec').value,
        )
        qp_weights = [
            require_positive(
                f'qp_weights.{name}',
                self.get_parameter(f'qp_weights.{name}').value,
            )
            for name in qp_weight_names
        ]
        if not self._base_yaw_cbf:
            qp_weights = qp_weights[:N_CONTROLLED_JOINTS]
        self._world_frame = normalize_frame(
            self.get_parameter('world_frame').value,
            WORLD_FRAME,
        )
        self._pelvis_frame = normalize_frame(
            self.get_parameter('pelvis_frame').value,
            PELVIS_FRAME,
        )
        self._human_timeout_sec = float(
            self.get_parameter('human_timeout_sec').value
        )
        if self._human_timeout_sec < 0.0:
            raise ValueError('human_timeout_sec must be non-negative')
        self._tf_stale_timeout_sec = float(
            self.get_parameter('tf_stale_timeout_sec').value
        )
        if (
            not np.isfinite(self._tf_stale_timeout_sec)
            or self._tf_stale_timeout_sec < 0.0
        ):
            raise ValueError(
                'tf_stale_timeout_sec must be finite and non-negative'
            )
        self._tf_pose_lookup = TfPoseLookup(
            self,
            self._world_frame,
            self._pelvis_frame,
            resolve_lookup_timeout_sec(self),
        )
        geom = str(self.get_parameter('collision_geometry').value).lower()
        if geom not in ('capsules', 'spheres'):
            raise ValueError(
                "collision_geometry must be 'capsules' or 'spheres'"
            )
        if head_collider_radius <= 0.0:
            raise ValueError('head_collider_radius must be positive')
        if world_circle_radius <= 0.0:
            raise ValueError('world_circle_radius must be positive')
        self.get_logger().info(
            f'CBF params: dt={dt}, '
            f'internal_gamma={internal_gamma}, '
            f'external_gamma={external_gamma}, '
            f'external_torso_gamma={external_torso_gamma}, '
            f'internal_margin_phi={internal_margin_phi}, '
            f'external_margin_phi={external_margin_phi}, '
            f'external_torso_margin_phi={external_torso_margin_phi}, '
            f'head_circle_radius={world_circle_radius}, '
            f'head_collider_radius={head_collider_radius}, '
            f'area_cbf={area_cbf}, '
            f'max_vel={max_velocity}, geometry={geom}, '
            f'base_yaw_cbf={self._base_yaw_cbf}, '
            f'base_yaw_slow_only={self._base_yaw_slow_only}, '
            f'qp_weights={qp_weights}'
        )
        if self.get_parameter('publish_viz').value:
            self.get_logger().warn(
                'publish_viz on g1_cbf_node is ignored. Launch '
                'g1_cbf_viz_node for isolated, rate-limited visualization.'
            )

        # Build CBF (triggers JAX JIT warmup)
        self.get_logger().info('Initializing cbfpy CBF (JAX JIT warmup)...')
        human_radius_scale = float(self.get_parameter('human_radius_scale').value)
        human_radii = [
            float(r) * human_radius_scale
            for r in self.get_parameter('human_radii').value
        ]
        sphere_interpolation_level = int(
            self.get_parameter('sphere_interpolation_level').value
        )
        sphere_radius_gain = float(
            self.get_parameter('sphere_radius_gain').value
        )
        self._external_pair_slots = external_pair_slot_count(
            self.get_parameter('external_max_active_pairs').value
        )

        self._internal_pair_slots = 1
        self._all_internal_sphere_pair_indices = jnp.zeros((1, 4), dtype=jnp.int32)
        self._sphere_counts = compute_sphere_counts(sphere_interpolation_level)
        if geom == 'spheres':
            self._all_internal_sphere_pair_indices = make_internal_sphere_pair_indices(
                self._sphere_counts,
            )
            full_internal_pairs = int(self._all_internal_sphere_pair_indices.shape[0])
            internal_filter_enabled = bool(
                self.get_parameter('internal_filter_enabled').value
            )
            internal_max_active_pairs = int(
                self.get_parameter('internal_max_active_pairs').value
            )
            if internal_filter_enabled:
                self._internal_pair_slots = max(
                    1, min(internal_max_active_pairs, full_internal_pairs)
                )
            else:
                self._internal_pair_slots = full_internal_pairs
        config = G1CollisionCBFConfig(
            internal_gamma=internal_gamma,
            external_gamma=external_gamma,
            internal_margin_phi=internal_margin_phi,
            external_margin_phi=external_margin_phi,
            max_velocity=max_velocity,
            collision_geometry=geom,
            sphere_interpolation_level=sphere_interpolation_level,
            sphere_radius_gain=sphere_radius_gain,
            solver_tol=self.get_parameter('solver_tol').value,
            human_half_lengths=list(self.get_parameter('human_half_lengths').value),
            human_radii=human_radii,
            external_torso_margin_phi=external_torso_margin_phi,
            external_torso_gamma=external_torso_gamma,
            external_pair_slots=self._external_pair_slots,
            internal_pair_slots=self._internal_pair_slots,
            cost_weights=qp_weights,
            base_yaw_control=self._base_yaw_cbf,
            max_yaw_rate=self._max_yaw_rate,
        )
        self.cbf = CBF.from_config(config)
        self._select_active_external_pairs_jit = jax.jit(partial(
            select_active_external_pairs_jax,
            external_pair_slots=self._external_pair_slots,
        ))
        self._select_active_internal_pairs_jit = None
        if geom == 'spheres':
            self._select_active_internal_pairs_jit = jax.jit(partial(
                select_active_internal_sphere_pairs_jax,
                all_pair_indices=self._all_internal_sphere_pair_indices,
                sphere_counts=tuple(self._sphere_counts),
                max_robot_spheres=max(self._sphere_counts),
                sphere_radius_gain=sphere_radius_gain,
                internal_pair_slots=self._internal_pair_slots,
            ))

        self.cbf.safety_filter = make_safety_filter(
            self.cbf, self.get_parameter('max_iter').value,
            yaw_index=N_CONTROLLED_JOINTS if self._base_yaw_cbf else None,
        )

        # Warmup call (JIT compilation)
        import time as _time
        _z = jnp.zeros(config.num_controls)
        _u = jnp.zeros(config.num_controls)
        _ql = jnp.zeros(N_LEG_JOINTS)
        _hc = jnp.zeros((N_HUMAN_CAPSULES, 7))
        _pairs = jnp.zeros((self._external_pair_slots, 2), dtype=jnp.int32)
        _pair_mask = jnp.zeros(self._external_pair_slots, dtype=bool)
        _internal_pairs = jnp.zeros((self._internal_pair_slots, 4), dtype=jnp.int32)
        _internal_mask = jnp.zeros(self._internal_pair_slots, dtype=bool)
        _pelvis_pos = jnp.zeros(3)
        _pelvis_quat = jnp.array([0.0, 0.0, 0.0, 1.0])
        _workspace_center_xy = jnp.zeros(2)
        _circle_radius = jnp.array(world_circle_radius, dtype=jnp.float64)
        _head_radius = jnp.array(head_collider_radius, dtype=jnp.float64)
        _head_circle_enabled = jnp.array(False)
        # The same argument types as in _tick, so the first tick does not
        # compile again.
        _yaw = (
            (np.array([1.0, -self._max_yaw_rate, self._max_yaw_rate]),)
            if self._base_yaw_cbf else ()
        )
        t0 = _time.monotonic()
        _ = self.cbf.safety_filter(
            _z, _u, *_yaw, _ql, _hc, _pairs, _pair_mask,
            _internal_pairs, _internal_mask, _pelvis_pos, _pelvis_quat,
            _workspace_center_xy, _circle_radius, _head_radius,
            _head_circle_enabled,
        )
        jit_time = _time.monotonic() - t0
        self.get_logger().info(
            f'CBF ready — {config.num_cbf} constraints '
            f'({geom} mode), external_pair_slots={self._external_pair_slots}, '
            f'internal_pair_slots={self._internal_pair_slots}, '
            f'JIT compiled in {jit_time:.1f}s'
        )

        # State
        self.q_ctrl = None   # (N_CONTROLLED_JOINTS,) current controlled joint positions
        self.q_legs = np.zeros(N_LEG_JOINTS)  # current leg joint positions
        self.q_des_latest = None
        self.q_des_filtered = None
        self.q_cbf_target = None
        self._cbf_enabled = False
        self._external_enabled = False
        self._workspace_state = (
            np.zeros(2, dtype=np.float64),
            False,
            0,
        )
        self._human_capsules = []
        self._last_human_time = None
        self._yaw_cmd = 0.0
        self._yaw_cmd_time = None
        self._default_pose_logged = False
        self._no_internal_pairs = (
            jnp.zeros((self._internal_pair_slots, 4), dtype=jnp.int32),
            jnp.zeros(self._internal_pair_slots, dtype=bool),
            jnp.full(self._internal_pair_slots, jnp.inf, dtype=jnp.float64),
        )

        # QoS: best-effort, volatile, depth 1
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        cbf_enabled_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Subscribers
        self.create_subscription(
            JointState, '/joint_states',
            self._joint_states_cb, sensor_qos,
        )
        self.create_subscription(
            JointState, '/joint_commands_unsafe',
            self._unsafe_cmd_cb, sensor_qos,
        )
        self.create_subscription(
            CapsuleArray, '/human/colliders',
            self._human_cb, sensor_qos,
        )
        self.create_subscription(
            Bool, '/cbf/enabled',
            self._cbf_enabled_cb, cbf_enabled_qos,
        )
        self.create_subscription(
            Bool, '/cbf/external_enabled',
            self._external_enabled_cb, cbf_enabled_qos,
        )
        self.create_subscription(
            WorkspaceState, '/cbf/workspace_state',
            self._workspace_state_cb, cbf_enabled_qos,
        )
        self.yaw_rate_pub = None
        if self._base_yaw_cbf:
            self.create_subscription(
                Twist, '/cmd_vel', self._cmd_vel_cb, sensor_qos,
            )
            self.yaw_rate_pub = self.create_publisher(
                Float64, '/cbf/yaw_rate_safe', sensor_qos,
            )

        # Publisher
        self.cmd_pub = self.create_publisher(
            JointState, '/joint_commands', sensor_qos,
        )
        self.active_pairs_pub = self.create_publisher(
            ActiveCollisionPairs, '/cbf/active_collision_pairs', sensor_qos,
        )

        # Timers
        self.create_timer(dt, self._tick)

        self.get_logger().info(
            f'g1_cbf_node ready — publishing at {1.0/dt:.0f} Hz'
        )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _joint_states_cb(self, msg: JointState):
        name_to_pos = dict(zip(msg.name, msg.position))
        q = CONTROLLED_JOINT_DEFAULTS.copy()
        for i, jname in enumerate(CONTROLLED_JOINTS):
            if jname in name_to_pos:
                q[i] = name_to_pos[jname]
        self.q_ctrl = q
        ql = np.zeros(N_LEG_JOINTS)
        for i, jname in enumerate(LEG_JOINTS):
            if jname in name_to_pos:
                ql[i] = name_to_pos[jname]
        self.q_legs = ql

    def _unsafe_cmd_cb(self, msg: JointState):
        name_to_pos = dict(zip(msg.name, msg.position))
        if self.q_des_latest is not None:
            q = self.q_des_latest.copy()
        elif self.q_ctrl is not None:
            q = self.q_ctrl.copy()
        else:
            q = CONTROLLED_JOINT_DEFAULTS.copy()

        updated = False
        for i, jname in enumerate(CONTROLLED_JOINTS):
            if jname in name_to_pos:
                q[i] = name_to_pos[jname]
                updated = True
        if not updated:
            self.get_logger().warn(
                '/joint_commands_unsafe contained no CBF-controlled joints',
                throttle_duration_sec=2.0,
            )
            return
        self.q_des_latest = q

    def _human_cb(self, msg: CapsuleArray):
        try:
            endpoints, radii = capsule_arrays(
                msg,
                self._world_frame,
                self._tf_pose_lookup.buffer,
            )
        except (TransformException, ValueError) as exc:
            self.get_logger().warn(
                f"Invalid /human/colliders transform from "
                f"'{msg.header.frame_id}' to '{self._world_frame}': {exc}; "
                'keeping the last valid capsules',
                throttle_duration_sec=2.0,
            )
            return

        if len(radii) > N_HUMAN_CAPSULES:
            self.get_logger().warn(
                f'/human/colliders has {len(radii)} capsules; '
                f'using the first {N_HUMAN_CAPSULES} (N_HUMAN_CAPSULES)',
                throttle_duration_sec=2.0,
            )
        self._human_capsules = [
            {'a': a, 'b': b, 'radius': float(radius)}
            for (a, b), radius in zip(
                endpoints[:N_HUMAN_CAPSULES], radii[:N_HUMAN_CAPSULES],
            )
        ]
        self._last_human_time = human_data_time(
            msg.header.stamp,
            self.get_clock().now(),
        )

    def _cmd_vel_cb(self, msg: Twist):
        self._yaw_cmd = float(msg.angular.z)
        self._yaw_cmd_time = self.get_clock().now()

    def _cbf_enabled_cb(self, msg: Bool):
        enabled = bool(msg.data)
        if enabled == self._cbf_enabled:
            return

        self._cbf_enabled = enabled
        if self.q_ctrl is not None:
            self.q_cbf_target = self.q_ctrl.copy()
        self.q_des_filtered = None
        state = 'enabled' if enabled else 'disabled'
        self.get_logger().info(f'CBF safety filter {state}')

    def _external_enabled_cb(self, msg: Bool):
        enabled = bool(msg.data)
        if enabled == self._external_enabled:
            return

        self._external_enabled = enabled
        if enabled:
            if self.q_ctrl is not None:
                self.q_cbf_target = self.q_ctrl.copy()
            self.q_des_filtered = None
        state = 'enabled' if enabled else 'disabled'
        self.get_logger().info(
            f'External human-collision CBF {state}'
        )

    def _workspace_state_cb(self, msg: WorkspaceState):
        center_xy = np.array([
            msg.transform.translation.x,
            msg.transform.translation.y,
        ], dtype=np.float64)
        self._workspace_state = (
            center_xy,
            bool(msg.enabled),
            int(msg.generation),
        )

    # ------------------------------------------------------------------
    # Main control loop
    # ------------------------------------------------------------------

    def _tick(self):
        if self.q_ctrl is None:
            return

        if not self._cbf_enabled:
            self._publish_disabled_command()
            return

        q_des = self.q_des_latest
        if q_des is None:
            if not self.get_parameter('default_pose_without_targets').value:
                return
            # Nothing has published targets yet. Track the policy's default
            # pose so the barriers act from the start. q_des_latest stays
            # empty, so the first message still fills its missing joints
            # from q_ctrl. The flag is not logger's once=True, which inspects
            # the call stack on every tick.
            if not self._default_pose_logged:
                self._default_pose_logged = True
                self.get_logger().info(
                    'No upper-body targets received yet; tracking the '
                    'default pose until they arrive',
                )
            q_des = CONTROLLED_JOINT_DEFAULTS

        human_capsules = self._active_human_capsules()
        workspace_state = self._workspace_state
        needs_pelvis_pose = self._needs_pelvis_pose(
            human_capsules,
            workspace_state,
        )
        pelvis_pose = (
            self._lookup_pelvis_pose()
            if needs_pelvis_pose
            else None
        )
        if needs_pelvis_pose and pelvis_pose is None:
            self._publish_localization_hold_command()
            return

        dt = self.get_parameter('dt').value
        K = self.get_parameter('K').value
        max_vel = self.get_parameter('max_velocity').value
        lpf = self.get_parameter('lpf_gain').value

        # Initialize on first tick
        if self.q_des_filtered is None:
            self.q_des_filtered = q_des.copy()
        if self.q_cbf_target is None:
            self.q_cbf_target = self.q_ctrl.copy()

        # Low-pass filter on desired position
        if 0 < lpf < 1:
            self.q_des_filtered += lpf * (q_des - self.q_des_filtered)
        else:
            self.q_des_filtered = q_des.copy()

        # Reference velocity: track desired from persistent target
        dq_ref = K * (self.q_des_filtered - self.q_cbf_target)
        dq_ref = np.clip(dq_ref, -max_vel, max_vel)

        # Pack for JAX — evaluate barriers at actual or target state. Jitted
        # functions take NumPy arrays directly; going through jnp.array first
        # costs an eager JAX call per argument, most of the tick on the Jetson.
        if self.get_parameter('evaluate_at_actual').value:
            z_np = self.q_ctrl
        else:
            z_np = self.q_cbf_target
        z = np.asarray(z_np, dtype=np.float64)
        u_des = np.asarray(dq_ref, dtype=np.float64)
        q_legs_jnp = np.asarray(self.q_legs, dtype=np.float64)
        human_caps, human_mask = self._pack_human_capsules(
            pelvis_pose,
            human_capsules,
        )
        pair_indices_jnp, pair_mask_jnp, pair_clearances_jnp = (
            self._select_active_external_pairs(
                z, q_legs_jnp, human_caps, human_mask,
            )
        )
        internal_indices_jnp, internal_mask_jnp, internal_clearances_jnp = (
            self._select_active_internal_pairs(z, q_legs_jnp)
        )
        (
            pelvis_position_jnp,
            pelvis_quat_jnp,
            workspace_center_xy_jnp,
            world_circle_radius_jnp,
            head_collider_radius_jnp,
            head_circle_enabled_jnp,
        ) = self._head_circle_args(pelvis_pose, workspace_state)

        barrier_args = (
            q_legs_jnp, human_caps, pair_indices_jnp,
            pair_mask_jnp, internal_indices_jnp, internal_mask_jnp,
            pelvis_position_jnp, pelvis_quat_jnp, workspace_center_xy_jnp,
            world_circle_radius_jnp, head_collider_radius_jnp,
            head_circle_enabled_jnp,
        )

        # Single CBF call — FK + proximity + QP all on GPU
        if self._base_yaw_cbf:
            # With the base yaw as 12th control, the state gets the yaw
            # measured from the current heading (0) and the nominal control
            # the commanded yaw rate. Pair selection above and the target
            # below stay 11 joints.
            yaw_nominal = self._nominal_yaw_rate()
            yaw_limits = self._yaw_limits(yaw_nominal)
            u_safe = np.asarray(self.cbf.safety_filter(
                np.append(z, 0.0), np.append(u_des, yaw_nominal), yaw_limits,
                *barrier_args,
            ))
            dq_safe = u_safe[:N_CONTROLLED_JOINTS]
            if np.all(np.isfinite(u_safe)):
                # Without authority the QP leaves the yaw rate nominal up to
                # the solver tolerance; the clip removes the same tolerance
                # at the bounds.
                yaw_safe = yaw_nominal if yaw_limits[0] == 0.0 else np.clip(
                    u_safe[N_CONTROLLED_JOINTS], yaw_limits[1], yaw_limits[2],
                )
                self.yaw_rate_pub.publish(Float64(data=float(yaw_safe)))
        else:
            dq_safe = np.asarray(
                self.cbf.safety_filter(z, u_des, *barrier_args)
            )

        # Integrate safe velocity into persistent target
        self.q_cbf_target += dq_safe * dt

        # Clamp target to stay near actual state and in the trained range
        self.q_cbf_target = clamp_cbf_target(
            self.q_cbf_target,
            self.q_ctrl,
            self.get_parameter('max_lead').value,
        )

        # Publish safe command
        safe_msg = JointState()
        safe_msg.header.stamp = self.get_clock().now().to_msg()
        self._publish_active_pairs(
            safe_msg.header.stamp,
            pair_indices_jnp,
            pair_mask_jnp,
            pair_clearances_jnp,
            internal_indices_jnp,
            internal_mask_jnp,
            internal_clearances_jnp,
        )

        safe_msg.name = list(CONTROLLED_JOINTS)
        safe_msg.position = self.q_cbf_target.tolist()
        safe_msg.velocity = dq_safe.tolist()

        self.cmd_pub.publish(safe_msg)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _nominal_yaw_rate(self):
        """Commanded yaw rate from /cmd_vel, or zero when it is not fresh."""
        if self._yaw_cmd_time is None or not np.isfinite(self._yaw_cmd):
            return 0.0
        age = (
            self.get_clock().now() - self._yaw_cmd_time
        ).nanoseconds * 1e-9
        if not 0.0 <= age <= self._yaw_cmd_timeout_sec:
            return 0.0
        return float(
            np.clip(self._yaw_cmd, -self._max_yaw_rate, self._max_yaw_rate)
        )

    def _yaw_limits(self, yaw_nominal):
        """[authority, min, max] of the yaw control for make_safety_filter."""
        limit = self._max_yaw_rate
        if self.yaw_rate_pub.get_subscription_count() == 0:
            # A yaw rate that nothing applies must not count toward the
            # barriers: the arms would avoid a human by less than they do
            # without base_yaw_cbf.
            self.get_logger().warn(
                'base_yaw_cbf is on, but /cbf/yaw_rate_safe has no '
                'subscriber (cmd_vel_cbf_node with base_yaw_cbf); the QP '
                'runs without the base yaw',
                throttle_duration_sec=5.0,
            )
            return np.array([0.0, -limit, limit])
        if not self._base_yaw_slow_only:
            return np.array([1.0, -limit, limit])
        if yaw_nominal == 0.0:
            # Nothing to slow down; [0, 0] bounds would leave the solver no
            # interior.
            return np.array([0.0, -limit, limit])
        return np.array([1.0, min(0.0, yaw_nominal), max(0.0, yaw_nominal)])

    def _publish_disabled_command(self):
        """Follow measured joints directly while bypassing every CBF."""
        self.q_cbf_target = self.q_ctrl.copy()
        self.q_des_filtered = None

        safe_msg = JointState()
        safe_msg.header.stamp = self.get_clock().now().to_msg()
        safe_msg.name = list(CONTROLLED_JOINTS)
        safe_msg.position = self.q_ctrl.tolist()
        safe_msg.velocity = np.zeros_like(self.q_ctrl).tolist()

        self._publish_empty_active_pairs(safe_msg.header.stamp)
        self.cmd_pub.publish(safe_msg)

    def _publish_localization_hold_command(self):
        """Hold measured joints when required world localization is unsafe."""
        self._publish_disabled_command()
        if self._base_yaw_cbf:
            # Stop the turn as well. Staying silent would make
            # cmd_vel_cbf_node fall back to the unfiltered yaw command while
            # the arms are held.
            self.yaw_rate_pub.publish(Float64(data=0.0))

    def _publish_empty_active_pairs(self, stamp):
        if self.active_pairs_pub.get_subscription_count() == 0:
            return
        msg = ActiveCollisionPairs()
        msg.header.stamp = stamp
        msg.header.frame_id = 'pelvis'
        self.active_pairs_pub.publish(msg)

    def _pack_human_capsules(self, pelvis_pose, human_capsules):
        """Pack human capsules into fixed-size jnp arrays."""
        buf = np.zeros((N_HUMAN_CAPSULES, 7))
        mask = np.zeros(N_HUMAN_CAPSULES, dtype=bool)
        count = min(len(human_capsules), N_HUMAN_CAPSULES)
        if count and pelvis_pose is None:
            self.get_logger().warn(
                '/human/colliders is in world frame, but TF '
                f'{self._tf_pose_lookup.describe()} is unavailable; '
                'external human CBF disabled for this tick',
                throttle_duration_sec=2.0,
            )
            return buf, mask
        if count:
            # One batched transform: a per-point loop costs milliseconds of
            # the tick once several humans are present.
            capsules = human_capsules[:count]
            buf[:count, :3] = self._world_to_pelvis(
                np.array([c['a'] for c in capsules]), pelvis_pose,
            )
            buf[:count, 3:6] = self._world_to_pelvis(
                np.array([c['b'] for c in capsules]), pelvis_pose,
            )
            buf[:count, 6] = [c['radius'] for c in capsules]
            mask[:count] = True
        return buf, mask

    def _world_to_pelvis(self, point_world, pelvis_pose):
        return self._quat_rotate_np(
            self._quat_conjugate_np(pelvis_pose.quat),
            point_world - pelvis_pose.position,
        )

    def _lookup_pelvis_pose(self):
        pose, reason = self._tf_pose_lookup.lookup()
        if pose is None:
            self.get_logger().warn(
                f'TF lookup failed for {self._tf_pose_lookup.describe()}: '
                f'{reason}; holding current joints with zero velocity',
                throttle_duration_sec=2.0,
            )
            return None

        values = np.concatenate([pose.position, pose.quat])
        if not np.all(np.isfinite(values)):
            self.get_logger().warn(
                f'TF {self._tf_pose_lookup.describe()} contains non-finite '
                'values; holding current joints with zero velocity',
                throttle_duration_sec=2.0,
            )
            return None

        age_sec = self._tf_pose_lookup.age_sec(pose)
        if age_sec is not None and not np.isfinite(age_sec):
            self.get_logger().warn(
                f'TF {self._tf_pose_lookup.describe()} is future-dated; '
                'holding current joints with zero velocity',
                throttle_duration_sec=2.0,
            )
            return None
        if (
            self._tf_stale_timeout_sec > 0.0
            and age_sec is not None
            and age_sec > self._tf_stale_timeout_sec
        ):
            self.get_logger().warn(
                f'TF {self._tf_pose_lookup.describe()} is stale by '
                f'{age_sec:.3f}s (limit '
                f'{self._tf_stale_timeout_sec:.3f}s); holding current '
                'joints with zero velocity',
                throttle_duration_sec=2.0,
            )
            return None
        return pose

    def _needs_pelvis_pose(self, human_capsules, workspace_state):
        _, workspace_enabled, _ = workspace_state
        head_circle_enabled = (
            workspace_enabled
            and bool(self.get_parameter('area_cbf').value)
            and bool(self.get_parameter('head_circle_cbf_enabled').value)
        )
        return head_circle_enabled or bool(human_capsules)

    def _current_human_capsules(self):
        if not self._human_capsules:
            return []
        now = self.get_clock().now()
        if human_data_is_fresh(
            self._last_human_time,
            now,
            self._human_timeout_sec,
        ):
            return self._human_capsules
        age = (now - self._last_human_time).nanoseconds * 1e-9
        self.get_logger().warn(
            f'/human/colliders stale by {age:.3f}s; '
            'external human CBF disabled for this tick',
            throttle_duration_sec=2.0,
        )
        return []

    def _active_human_capsules(self):
        if not self._external_enabled:
            return []
        return self._current_human_capsules()

    @staticmethod
    def _normalize_quat(q):
        q = np.asarray(q, dtype=np.float64)
        norm = np.linalg.norm(q)
        if norm < 1e-9:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        return q / norm

    @staticmethod
    def _quat_conjugate_np(q):
        q = G1CBFNode._normalize_quat(q)
        return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)

    @staticmethod
    def _quat_rotate_np(q, v):
        q = G1CBFNode._normalize_quat(q)
        xyz = q[:3]
        w = q[3]
        t = 2.0 * np.cross(xyz, v)
        return v + w * t + np.cross(xyz, t)

    def _select_active_external_pairs(self, z, q_legs, human_caps, human_mask):
        return self._select_active_external_pairs_jit(
            z,
            q_legs,
            human_caps,
            human_mask,
            np.asarray(
                self.get_parameter('external_activation_distance').value,
                dtype=np.float64,
            ),
            np.asarray(
                self.get_parameter('external_always_keep_nearest').value,
                dtype=np.int32,
            ),
            np.asarray(
                self.get_parameter('external_filter_enabled').value,
                dtype=bool,
            ),
        )

    def _select_active_internal_pairs(self, z, q_legs):
        if self._select_active_internal_pairs_jit is None:
            return self._no_internal_pairs
        return self._select_active_internal_pairs_jit(
            z,
            q_legs,
            jnp.array(
                self.get_parameter('internal_activation_distance').value,
                dtype=jnp.float64,
            ),
            jnp.array(
                self.get_parameter('internal_always_keep_nearest').value,
                dtype=jnp.int32,
            ),
            jnp.array(
                self.get_parameter('internal_filter_enabled').value,
                dtype=bool,
            ),
        )

    def _head_circle_args(self, pelvis_pose, workspace_state):
        workspace_center_xy, workspace_enabled, _ = workspace_state
        configured_enabled = (
            workspace_enabled
            and bool(self.get_parameter('area_cbf').value)
            and bool(self.get_parameter('head_circle_cbf_enabled').value)
        )
        enabled = configured_enabled and pelvis_pose is not None
        if configured_enabled and pelvis_pose is None:
            self.get_logger().warn(
                'head_circle_cbf_enabled is true, but TF '
                f'{self._tf_pose_lookup.describe()} is unavailable; '
                'head-circle CBF is disabled for this tick',
                throttle_duration_sec=2.0,
            )
        pelvis_position = (
            pelvis_pose.position if pelvis_pose is not None
            else np.zeros(3, dtype=np.float64)
        )
        pelvis_quat = (
            pelvis_pose.quat if pelvis_pose is not None
            else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        )
        return (
            np.asarray(pelvis_position, dtype=np.float64),
            np.asarray(pelvis_quat, dtype=np.float64),
            np.asarray(workspace_center_xy, dtype=np.float64),
            np.asarray(
                self.get_parameter('world_circle_radius').value,
                dtype=np.float64,
            ),
            np.asarray(
                self.get_parameter('head_collider_radius').value,
                dtype=np.float64,
            ),
            np.asarray(enabled, dtype=bool),
        )

    def _publish_active_pairs(self, stamp, pair_indices, pair_mask, clearances,
                              internal_indices, internal_mask,
                              internal_clearances):
        if self.active_pairs_pub.get_subscription_count() == 0:
            return
        pair_indices = np.asarray(pair_indices)
        pair_mask = np.asarray(pair_mask)
        clearances = np.asarray(clearances)
        active_count = int(np.count_nonzero(pair_mask))
        internal_indices = np.asarray(internal_indices)
        internal_mask = np.asarray(internal_mask)
        internal_clearances = np.asarray(internal_clearances)
        active_internal_count = int(np.count_nonzero(internal_mask))

        msg = ActiveCollisionPairs()
        msg.header.stamp = stamp
        msg.header.frame_id = 'pelvis'
        # The selectors sort active slots first, so the active ones are a
        # prefix. array.array skips the per-element checks rosidl runs on
        # lists, which cost milliseconds for hundreds of pairs.
        msg.robot_body_index = _int32_array(pair_indices[:active_count, 0])
        msg.human_capsule_index = _int32_array(pair_indices[:active_count, 1])
        msg.clearance = _float32_array(clearances[:active_count])
        internal = internal_indices[:active_internal_count]
        msg.internal_body_a_index = _int32_array(internal[:, 0])
        msg.internal_sphere_a_index = _int32_array(internal[:, 1])
        msg.internal_body_b_index = _int32_array(internal[:, 2])
        msg.internal_sphere_b_index = _int32_array(internal[:, 3])
        msg.internal_clearance = _float32_array(
            internal_clearances[:active_internal_count]
        )
        self.active_pairs_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = G1CBFNode()
    # Keep everything built at startup (JAX, the compiled CBF) out of the
    # garbage collector: full collections over it stalled the 100 Hz loop
    # for 70-120 ms each, several times a second with a crowd.
    gc.freeze()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
