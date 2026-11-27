#!/usr/bin/env python3
"""CBF safety filter for planar base velocity commands.

/cmd_vel -> /cmd_vel_safe. While the workspace is enabled, a QP over the
body-frame linear velocity keeps the robot pelvis, taken from the TF
world -> pelvis, inside the workspace circle and away from the pelvis of
every human on /human/colliders, all in the horizontal plane (see
G1CmdVelCBFConfig). The robot's joints play no part: arms and torso are the
upper-body CBF's job (g1_cbf_node).
"""

import gc
import time as _time

import jax
import jax.numpy as jnp
import numpy as np
import qpax
import rclpy
from cbfpy import CBF
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from std_msgs.msg import Float64
from tf2_ros import TransformException

from g1_cbf.cbf_config import G1CmdVelCBFConfig, N_HUMAN_PELVIS_SLOTS
from g1_cbf.human_capsules import (
    HumanPelvisVelocityTracker,
    capsule_arrays,
    human_data_is_fresh,
    human_data_time,
    human_pelvis_tracks,
    pad_human_pelvis_circles,
)
from g1_cbf.tf_pose import (
    TfPoseLookup,
    normalize_frame,
    resolve_lookup_timeout_sec,
)
from g1_cbf_msg.msg import CapsuleArray, WorkspaceState


WORLD_FRAME = 'world'
PELVIS_FRAME = 'pelvis'


class CmdVelCBFNode(Node):
    def __init__(self):
        super().__init__('cmd_vel_cbf_node')

        self.declare_parameter('dt', 0.02)
        self.declare_parameter('area_cbf', True)
        self.declare_parameter('cmd_vel_cbf_enabled', True)
        self.declare_parameter('external_gamma', 5.0)
        self.declare_parameter('external_margin_phi', 0.001)
        self.declare_parameter('workspace_margin', 0.4)
        # Radius of the horizontal disc around the pelvis that the QP keeps
        # inside the workspace circle and clear of every human's torso.
        self.declare_parameter('pelvis_collider_radius', 0.3)
        self.declare_parameter('world_circle_radius', 3.0)
        self.declare_parameter('cmd_vel_limits.lin_vel_x', [-1.0, 2.0])
        self.declare_parameter('cmd_vel_limits.lin_vel_y', [-1.0, 1.0])
        self.declare_parameter('human_timeout_sec', 0.5)
        self.declare_parameter('world_frame', WORLD_FRAME)
        self.declare_parameter('pelvis_frame', PELVIS_FRAME)
        self.declare_parameter('tf_lookup_timeout_sec', 0.0)
        self.declare_parameter('tf_stale_timeout_sec', 0.5)
        self.declare_parameter('tf_timeout_sec', 0.0)
        self.declare_parameter('max_iter', 100)
        self.declare_parameter('solver_tol', 1e-3)
        self.declare_parameter('base_yaw_cbf', False)
        self.declare_parameter('max_yaw_rate', 1.0)
        self.declare_parameter('yaw_rate_timeout_sec', 0.2)
        self.declare_parameter('human_vel_gain', 1.0)

        self._dt = float(self.get_parameter('dt').value)
        self._area_cbf = bool(self.get_parameter('area_cbf').value)
        self._external_gamma = float(
            self.get_parameter('external_gamma').value
        )
        self._workspace_margin = float(
            self.get_parameter('workspace_margin').value
        )
        self._external_margin_phi = float(
            self.get_parameter('external_margin_phi').value
        )
        self._pelvis_collider_radius = float(
            self.get_parameter('pelvis_collider_radius').value
        )
        self._world_circle_radius = float(
            self.get_parameter('world_circle_radius').value
        )
        self._lin_vel_x_limits = self._read_limit(
            'cmd_vel_limits.lin_vel_x'
        )
        self._lin_vel_y_limits = self._read_limit(
            'cmd_vel_limits.lin_vel_y'
        )
        self._human_timeout_sec = float(
            self.get_parameter('human_timeout_sec').value
        )
        self._tf_stale_timeout_sec = float(
            self.get_parameter('tf_stale_timeout_sec').value
        )
        self._world_frame = normalize_frame(
            self.get_parameter('world_frame').value,
            WORLD_FRAME,
        )
        self._pelvis_frame = normalize_frame(
            self.get_parameter('pelvis_frame').value,
            PELVIS_FRAME,
        )
        self._tf_pose_lookup = TfPoseLookup(
            self,
            self._world_frame,
            self._pelvis_frame,
            resolve_lookup_timeout_sec(self),
        )
        self._max_iter = int(self.get_parameter('max_iter').value)
        self._solver_tol = float(self.get_parameter('solver_tol').value)
        self._base_yaw_cbf = bool(self.get_parameter('base_yaw_cbf').value)
        self._max_yaw_rate = float(self.get_parameter('max_yaw_rate').value)
        self._yaw_rate_timeout_sec = float(
            self.get_parameter('yaw_rate_timeout_sec').value
        )
        self._human_vel_gain = float(
            self.get_parameter('human_vel_gain').value
        )

        self._validate_params()

        self.get_logger().info(
            'cmd_vel CBF params: '
            f'dt={self._dt}, gamma={self._external_gamma}, '
            f'margin={self._external_margin_phi}, '
            f'workspace_margin={self._workspace_margin}, '
            f'world_circle_radius={self._world_circle_radius}, '
            f'pelvis_collider_radius={self._pelvis_collider_radius}, '
            f'area_cbf={self._area_cbf}, '
            f'lin_vel_x={self._lin_vel_x_limits}, '
            f'lin_vel_y={self._lin_vel_y_limits}, '
            f'base_yaw_cbf={self._base_yaw_cbf}, '
            f'human_vel_gain={self._human_vel_gain}'
        )

        self._build_cbf()

        self._latest_cmd = Twist()
        self._pelvis_position = None
        self._pelvis_quat = None
        self._human_pelvis_xy = None
        self._human_pelvis_vel = None
        self._human_torso_radii = None
        self._human_mask = None
        self._human_vel_tracker = HumanPelvisVelocityTracker(
            timeout_sec=self._human_timeout_sec,
        )
        self._last_human_time = None
        self._yaw_rate_safe = None
        self._yaw_rate_safe_time = None
        self._workspace_state = (
            np.zeros(2, dtype=np.float64),
            False,
            0,
        )

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        workspace_state_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(Twist, '/cmd_vel', self._cmd_vel_cb, qos)
        self.create_subscription(
            CapsuleArray, '/human/colliders', self._human_colliders_cb, qos,
        )
        self.create_subscription(
            WorkspaceState, '/cbf/workspace_state',
            self._workspace_state_cb, workspace_state_qos,
        )
        if self._base_yaw_cbf:
            self.create_subscription(
                Float64, '/cbf/yaw_rate_safe', self._yaw_rate_safe_cb, qos,
            )
        self._cmd_pub = self.create_publisher(
            Twist, '/cmd_vel_safe', qos,
        )
        self.create_timer(self._dt, self._tick)

        self.get_logger().info(
            f'cmd_vel_cbf_node ready - publishing /cmd_vel_safe at '
            f'{1.0 / self._dt:.0f} Hz'
        )

    def _read_limit(self, name):
        values = list(self.get_parameter(name).value)
        if len(values) != 2:
            raise ValueError(f'{name} must have [min, max]')
        return [float(values[0]), float(values[1])]

    def _validate_params(self):
        if self._dt <= 0.0:
            raise ValueError('dt must be positive')
        if self._external_gamma <= 0.0:
            raise ValueError('external_gamma must be positive')
        if self._external_margin_phi < 0.0:
            raise ValueError('external_margin_phi must be non-negative')
        if not 0.0 <= self._workspace_margin < self._world_circle_radius:
            raise ValueError(
                'workspace_margin must be non-negative and below '
                'world_circle_radius'
            )
        if self._pelvis_collider_radius <= 0.0:
            raise ValueError('pelvis_collider_radius must be positive')
        if self._world_circle_radius <= 0.0:
            raise ValueError('world_circle_radius must be positive')
        if self._lin_vel_x_limits[0] > self._lin_vel_x_limits[1]:
            raise ValueError('cmd_vel_limits.lin_vel_x min must be <= max')
        if self._lin_vel_y_limits[0] > self._lin_vel_y_limits[1]:
            raise ValueError('cmd_vel_limits.lin_vel_y min must be <= max')
        if self._human_timeout_sec < 0.0:
            raise ValueError('human_timeout_sec must be non-negative')
        if self._tf_stale_timeout_sec < 0.0:
            raise ValueError('tf_stale_timeout_sec must be non-negative')
        if self._max_iter <= 0:
            raise ValueError('max_iter must be positive')
        if self._solver_tol <= 0.0:
            raise ValueError('solver_tol must be positive')
        if not np.isfinite(self._max_yaw_rate) or self._max_yaw_rate <= 0.0:
            raise ValueError('max_yaw_rate must be finite and positive')
        # Zero is rejected, not read as "no timeout" like human_timeout_sec
        # and tf_stale_timeout_sec: an old yaw rate must never stay in use.
        if (
            not np.isfinite(self._yaw_rate_timeout_sec)
            or self._yaw_rate_timeout_sec <= 0.0
        ):
            raise ValueError(
                'yaw_rate_timeout_sec must be finite and positive'
            )
        human_vel_gain = getattr(self, '_human_vel_gain', 1.0)
        if not np.isfinite(human_vel_gain) or human_vel_gain < 0.0:
            raise ValueError('human_vel_gain must be finite and non-negative')

    def _build_cbf(self):
        self.get_logger().info(
            'Initializing cmd_vel CBF (JAX JIT warmup)...'
        )
        config = G1CmdVelCBFConfig(
            external_gamma=self._external_gamma,
            external_margin_phi=self._external_margin_phi,
            workspace_margin=self._workspace_margin,
            lin_vel_x_limits=self._lin_vel_x_limits,
            lin_vel_y_limits=self._lin_vel_y_limits,
            solver_tol=self._solver_tol,
            human_vel_gain=getattr(self, '_human_vel_gain', 1.0),
        )
        self.cbf = CBF.from_config(config)
        cbf_ref = self.cbf
        max_iter = self._max_iter

        @jax.jit
        def _safety_filter(z, u_des, *args, **kwargs):
            P, q, A, b, G, h = cbf_ref.qp_data(z, u_des, *args, **kwargs)
            del A, b
            h = h.at[:cbf_ref.num_cbf].add(config.dh_dt(z, *args, **kwargs))
            x_qp = qpax.solve_qp_elastic_primal(
                P, q, G, h,
                penalty=jnp.asarray(cbf_ref.constraint_relaxation_penalties),
                solver_tol=cbf_ref.solver_tol,
                max_iter=max_iter,
            )
            return x_qp[:cbf_ref.m]

        self.cbf.safety_filter = _safety_filter

        t0 = _time.monotonic()
        _ = self.cbf.safety_filter(
            jnp.array([1.0, 0.0]),
            jnp.zeros(2),
            jnp.array([0.0, 0.0, 0.0, 1.0]),
            jnp.zeros(2),
            jnp.array(self._world_circle_radius, dtype=jnp.float64),
            jnp.array(self._pelvis_collider_radius, dtype=jnp.float64),
            jnp.array(True),
            jnp.zeros((N_HUMAN_PELVIS_SLOTS, 2), dtype=jnp.float64),
            jnp.zeros(N_HUMAN_PELVIS_SLOTS, dtype=jnp.float64),
            jnp.zeros(N_HUMAN_PELVIS_SLOTS, dtype=bool),
            jnp.zeros((N_HUMAN_PELVIS_SLOTS, 2), dtype=jnp.float64),
        )
        self.get_logger().info(
            f'cmd_vel CBF ready - JIT compiled in '
            f'{_time.monotonic() - t0:.1f}s'
        )

    def _cmd_vel_cb(self, msg: Twist):
        self._latest_cmd = msg

    def _yaw_rate_safe_cb(self, msg: Float64):
        self._yaw_rate_safe = float(msg.data)
        self._yaw_rate_safe_time = self.get_clock().now()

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

    def _human_colliders_cb(self, msg: CapsuleArray):
        try:
            endpoints, capsule_radii = capsule_arrays(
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

        if not len(capsule_radii):
            self._clear_humans()
            self._last_human_time = human_data_time(
                msg.header.stamp,
                self.get_clock().now(),
            )
            return

        pelvis_xy, torso_radii, torso_names = human_pelvis_tracks(
            [capsule.name for capsule in msg.capsules],
            endpoints,
            capsule_radii,
        )
        if not len(torso_radii):
            self.get_logger().warn(
                f'/human/colliders has {len(capsule_radii)} capsules but '
                "none named 'torso' or '<id>/torso', which is where a "
                "human's pelvis is read from; the base velocity is not "
                'kept away from these humans',
                throttle_duration_sec=2.0,
            )
        (
            self._human_pelvis_xy,
            self._human_torso_radii,
            self._human_mask,
            dropped,
        ) = pad_human_pelvis_circles(
            pelvis_xy, torso_radii, N_HUMAN_PELVIS_SLOTS,
        )
        if dropped:
            self.get_logger().warn(
                f'/human/colliders has {len(torso_radii)} humans (torso '
                'capsules); the base velocity is kept away from the first '
                f'{N_HUMAN_PELVIS_SLOTS} only (N_HUMAN_PELVIS_SLOTS)',
                throttle_duration_sec=2.0,
            )
        self._last_human_time = human_data_time(
            msg.header.stamp,
            self.get_clock().now(),
        )
        tracker = getattr(self, '_human_vel_tracker', None)
        vel_padded = np.zeros((N_HUMAN_PELVIS_SLOTS, 2), dtype=np.float64)
        if tracker is not None and len(pelvis_xy):
            vels = tracker.update(
                pelvis_xy, torso_names, self._last_human_time.nanoseconds * 1e-9,
            )
            count = min(len(vels), N_HUMAN_PELVIS_SLOTS)
            vel_padded[:count] = vels[:count]
        elif tracker is not None:
            tracker.reset()
        self._human_pelvis_vel = vel_padded

    def _tick(self):
        cmd = self._latest_cmd
        safe_msg = Twist()
        safe_msg.angular.x = cmd.angular.x
        safe_msg.angular.y = cmd.angular.y
        safe_msg.angular.z = self._safe_yaw_rate(cmd.angular.z)

        area_cbf = bool(self.get_parameter('area_cbf').value)
        cmd_vel_cbf_enabled = bool(
            self.get_parameter('cmd_vel_cbf_enabled').value
        )
        workspace_center_xy, workspace_enabled, _ = self._workspace_state
        if not workspace_enabled or not area_cbf or not cmd_vel_cbf_enabled:
            safe_xy = self._clip_planar_velocity(
                np.array([cmd.linear.x, cmd.linear.y], dtype=np.float64)
            )
            safe_msg.linear.x = float(safe_xy[0])
            safe_msg.linear.y = float(safe_xy[1])
            safe_msg.linear.z = cmd.linear.z
            self._cmd_pub.publish(safe_msg)
            return

        state_ready, reason = self._state_ready()
        if not state_ready:
            self.get_logger().warn(
                f'cmd_vel CBF missing state ({reason}); zeroing linear '
                'velocity on /cmd_vel_safe',
                throttle_duration_sec=2.0,
            )
            self._cmd_pub.publish(safe_msg)
            return

        safe_xy = self._filter_planar_velocity(
            np.array([cmd.linear.x, cmd.linear.y], dtype=np.float64),
            workspace_center_xy,
        )
        safe_msg.linear.x = float(safe_xy[0])
        safe_msg.linear.y = float(safe_xy[1])
        safe_msg.linear.z = cmd.linear.z
        self._cmd_pub.publish(safe_msg)

    def _safe_yaw_rate(self, commanded):
        """Yaw rate from the upper-body QP while fresh, else the command."""
        if not self._base_yaw_cbf:
            return commanded
        if (
            self._yaw_rate_safe_time is not None
            and np.isfinite(self._yaw_rate_safe)
        ):
            age = (
                self.get_clock().now() - self._yaw_rate_safe_time
            ).nanoseconds * 1e-9
            if 0.0 <= age <= self._yaw_rate_timeout_sec:
                return float(np.clip(
                    self._yaw_rate_safe,
                    -self._max_yaw_rate,
                    self._max_yaw_rate,
                ))
        if commanded != 0.0:
            self.get_logger().warn(
                'base_yaw_cbf is on, but /cbf/yaw_rate_safe is missing, '
                'stale or not finite; passing the commanded yaw rate '
                'through unfiltered',
                throttle_duration_sec=5.0,
            )
        return commanded

    def _state_ready(self):
        pose, reason = self._tf_pose_lookup.lookup()
        if pose is None:
            return (
                False,
                f'TF {self._tf_pose_lookup.describe()} unavailable: {reason}',
            )
        self._pelvis_position = pose.position
        self._pelvis_quat = pose.quat

        if self._tf_stale_timeout_sec > 0.0:
            pose_age = self._tf_pose_lookup.age_sec(pose)
            if pose_age is not None and pose_age > self._tf_stale_timeout_sec:
                return (
                    False,
                    f'TF {self._tf_pose_lookup.describe()} stale by '
                    f'{pose_age:.3f}s',
                )
        return True, ''

    def _filter_planar_velocity(self, u_des_np, workspace_center_xy):
        (
            human_pelvis_xy,
            human_torso_radii,
            human_mask,
            human_pelvis_vel,
        ) = self._human_args()
        try:
            safe_jnp = self.cbf.safety_filter(
                jnp.array(self._pelvis_position[:2], dtype=jnp.float64),
                jnp.array(u_des_np, dtype=jnp.float64),
                jnp.array(self._pelvis_quat, dtype=jnp.float64),
                jnp.array(workspace_center_xy, dtype=jnp.float64),
                jnp.array(self._world_circle_radius, dtype=jnp.float64),
                jnp.array(self._pelvis_collider_radius, dtype=jnp.float64),
                jnp.array(True),
                jnp.array(human_pelvis_xy, dtype=jnp.float64),
                jnp.array(human_torso_radii, dtype=jnp.float64),
                jnp.array(human_mask, dtype=bool),
                jnp.array(human_pelvis_vel, dtype=jnp.float64),
            )
            safe = np.asarray(safe_jnp, dtype=np.float64)
        except Exception as exc:
            self.get_logger().error(
                f'cmd_vel CBF solve failed; zeroing planar velocity: {exc}',
                throttle_duration_sec=2.0,
            )
            return np.zeros(2, dtype=np.float64)

        if safe.shape != (2,) or not np.all(np.isfinite(safe)):
            self.get_logger().error(
                'cmd_vel CBF returned invalid planar velocity; zeroing',
                throttle_duration_sec=2.0,
            )
            return np.zeros(2, dtype=np.float64)
        return safe

    def _human_args(self):
        """Human slots for this tick; all masked out without fresh humans."""
        zeros_vel = np.zeros((N_HUMAN_PELVIS_SLOTS, 2), dtype=np.float64)
        disabled = (
            np.zeros((N_HUMAN_PELVIS_SLOTS, 2), dtype=np.float64),
            np.zeros(N_HUMAN_PELVIS_SLOTS, dtype=np.float64),
            np.zeros(N_HUMAN_PELVIS_SLOTS, dtype=bool),
            zeros_vel,
        )
        if (
            self._human_pelvis_xy is None
            or self._human_torso_radii is None
            or self._human_mask is None
        ):
            return disabled

        now = self.get_clock().now()
        if not human_data_is_fresh(
            self._last_human_time,
            now,
            self._human_timeout_sec,
        ):
            age = (
                now - self._last_human_time
            ).nanoseconds * 1e-9
            self.get_logger().warn(
                f'/human/colliders stale by {age:.3f}s; '
                'pelvis-vs-human cmd_vel CBF disabled for this tick',
                throttle_duration_sec=2.0,
            )
            return disabled

        vel = getattr(self, '_human_pelvis_vel', None)
        if vel is None:
            vel = zeros_vel
        else:
            tracker = getattr(self, '_human_vel_tracker', None)
            if tracker is not None:
                vel = tracker.decayed(vel, now.nanoseconds * 1e-9)

        return (
            self._human_pelvis_xy,
            self._human_torso_radii,
            self._human_mask,
            vel,
        )

    def _clear_humans(self):
        self._human_pelvis_xy = None
        self._human_pelvis_vel = None
        self._human_torso_radii = None
        self._human_mask = None
        tracker = getattr(self, '_human_vel_tracker', None)
        if tracker is not None:
            tracker.reset()

    def _clip_planar_velocity(self, u_np):
        return np.array([
            np.clip(
                u_np[0],
                self._lin_vel_x_limits[0],
                self._lin_vel_x_limits[1],
            ),
            np.clip(
                u_np[1],
                self._lin_vel_y_limits[0],
                self._lin_vel_y_limits[1],
            ),
        ], dtype=np.float64)


def main(args=None):
    rclpy.init(args=args)
    node = CmdVelCBFNode()
    # As in g1_cbf_node: full garbage collections over the JAX objects built
    # at startup stall the control loop.
    gc.freeze()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
