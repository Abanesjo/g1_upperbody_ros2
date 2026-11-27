"""CBFConfig subclass for G1 upper-body collision avoidance.

Supports two collision geometry modes:
- capsules: dpax line-segment proximity (default)
- spheres: analytical sphere-sphere distance

State z = (11,) controlled joint positions.
Control u = (11,) joint velocities.
Dynamics: z_dot = u  (f=0, g=I, relative degree 1).

The barriers are the self-collision pairs followed by one slot per selected
robot-human pair. Everything is expressed in the pelvis frame, so the pose of
the pelvis in the world is not an input.

With base_yaw_control the state and the control get a 12th entry: the base
yaw psi about the pelvis z axis, measured from the current pelvis heading
(so it is evaluated at 0), and its rate. Turning the base moves the humans
in the pelvis frame, so psi acts on the robot-human barriers only.
"""

import jax
import jax.numpy as jnp
import numpy as np

from cbfpy import CBFConfig
from dpax.endpoints import proximity

from g1_cbf.active_pairs import N_EXTERNAL_ROBOT_BODIES
from g1_cbf.jax_kinematics import (
    capsule_endpoints_all,
    compute_sphere_counts,
    compute_human_sphere_counts,
    sphere_centers,
    COLLISION_PAIR_INDICES,
    N_SELF_PAIRS,
    N_HUMAN_CAPSULES,
    N_LEG_JOINTS,
    N_CONTROLLED_JOINTS,
    TORSO_BODY_INDEX,
    RADII,
)


class G1CollisionCBFConfig(CBFConfig):
    """CBF config for G1 collision avoidance with capsule/sphere modes."""

    def __init__(
        self,
        internal_gamma: float = 5.0,
        external_gamma: float = 5.0,
        internal_margin_phi: float = 0.001,
        external_margin_phi: float = 0.001,
        max_velocity: float = 2.0,
        collision_geometry: str = 'capsules',
        sphere_interpolation_level: int = 0,
        sphere_radius_gain: float = 1.0,
        solver_tol: float = 1e-3,
        human_half_lengths: list = None,
        human_radii: list = None,
        external_torso_margin_phi: float = None,
        external_torso_gamma: float = None,
        external_pair_slots: int = None,
        internal_pair_slots: int = None,
        cost_weights=None,
        base_yaw_control: bool = False,
        max_yaw_rate: float = 1.0,
    ):
        if internal_gamma <= 0.0 or external_gamma <= 0.0:
            raise ValueError('internal_gamma and external_gamma must be positive')
        if internal_margin_phi < 0.0 or external_margin_phi < 0.0:
            raise ValueError(
                'internal_margin_phi and external_margin_phi must be non-negative'
            )

        self.internal_gamma = internal_gamma
        self.external_gamma = external_gamma
        self.internal_margin_phi = internal_margin_phi
        self.external_margin_phi = external_margin_phi
        self.external_torso_margin_phi = (
            external_margin_phi
            if external_torso_margin_phi is None
            else float(external_torso_margin_phi)
        )
        self.external_torso_gamma = (
            external_gamma
            if external_torso_gamma is None
            else float(external_torso_gamma)
        )
        if self.external_torso_margin_phi < 0.0:
            raise ValueError('external_torso_margin_phi must be non-negative')
        if self.external_torso_gamma <= 0.0:
            raise ValueError('external_torso_gamma must be positive')
        self.geom = str(collision_geometry).lower()
        if self.geom not in ('capsules', 'spheres'):
            raise ValueError(
                "collision_geometry must be 'capsules' or 'spheres'"
            )
        self.radius_gain = sphere_radius_gain
        self.external_pair_slots = int(
            external_pair_slots or (
                N_EXTERNAL_ROBOT_BODIES * N_HUMAN_CAPSULES
            )
        )
        self.internal_pair_slots = 1

        # Compute barrier count based on geometry mode
        if self.geom == 'spheres':
            self.sphere_counts = compute_sphere_counts(sphere_interpolation_level)
            human_counts = compute_human_sphere_counts(
                human_half_lengths or [], human_radii or [],
                sphere_interpolation_level,
            )
            # The dimensions describe one human; every human in
            # /human/colliders repeats them.
            self.human_sphere_counts = [
                human_counts[k % len(human_counts)] if human_counts else 1
                for k in range(N_HUMAN_CAPSULES)
            ]
            self.sphere_counts_jnp = jnp.array(self.sphere_counts)
            self.human_sphere_counts_jnp = jnp.array(self.human_sphere_counts)
            self.max_robot_spheres = max(self.sphere_counts)
            self.max_human_spheres = max(self.human_sphere_counts)
            full_internal_pairs = sum(
                self.sphere_counts[i] * self.sphere_counts[j]
                for i, j in COLLISION_PAIR_INDICES
            )
            self.internal_pair_slots = int(
                internal_pair_slots or full_internal_pairs
            )
            self.num_internal_barriers = self.internal_pair_slots
            self.num_external_barriers = (
                self.external_pair_slots
                * self.max_robot_spheres
                * self.max_human_spheres
            )
        else:
            self.num_internal_barriers = N_SELF_PAIRS
            self.num_external_barriers = self.external_pair_slots

        self.base_yaw_control = bool(base_yaw_control)
        self.num_controls = N_CONTROLLED_JOINTS + int(self.base_yaw_control)
        u_max = max_velocity * np.ones(N_CONTROLLED_JOINTS)
        if self.base_yaw_control:
            max_yaw_rate = float(max_yaw_rate)
            if not np.isfinite(max_yaw_rate) or max_yaw_rate <= 0.0:
                raise ValueError('max_yaw_rate must be finite and positive')
            u_max = np.append(u_max, max_yaw_rate)

        # The QP minimizes sum_i w_i (u_i - u_des_i)^2, so a larger weight
        # makes that control deviate less from its nominal value. Set before
        # super().__init__, which evaluates P.
        if cost_weights is None:
            weights = np.ones(self.num_controls)
        else:
            weights = np.asarray(cost_weights, dtype=np.float64)
        if weights.shape != (self.num_controls,):
            raise ValueError(
                f'cost_weights must have {self.num_controls} entries, '
                f'got shape {weights.shape}'
            )
        if not np.all(np.isfinite(weights) & (weights > 0.0)):
            raise ValueError('cost_weights must be finite and positive')
        self.cost_weights = weights
        self._qp_P = jnp.asarray(2.0 * np.diag(weights))
        self._qp_q_gain = jnp.asarray(-2.0 * weights)

        self.alpha_gains = jnp.concatenate([
            internal_gamma * jnp.ones(self.num_internal_barriers),
            external_gamma * jnp.ones(self.num_external_barriers),
        ])

        # Dummy args for cbfpy validation
        dummy_legs = jnp.zeros(N_LEG_JOINTS)
        dummy_human = jnp.zeros((N_HUMAN_CAPSULES, 7))
        dummy_pair_indices = jnp.zeros((self.external_pair_slots, 2), dtype=jnp.int32)
        dummy_pair_mask = jnp.zeros(self.external_pair_slots, dtype=bool)
        dummy_internal_indices = jnp.zeros((self.internal_pair_slots, 4), dtype=jnp.int32)
        dummy_internal_mask = jnp.zeros(self.internal_pair_slots, dtype=bool)

        super().__init__(
            n=self.num_controls,
            m=self.num_controls,
            u_min=-u_max,
            u_max=u_max,
            relax_qp=True,
            cbf_relaxation_penalty=1e4,
            solver_tol=solver_tol,
            init_args=(
                dummy_legs,
                dummy_human,
                dummy_pair_indices,
                dummy_pair_mask,
                dummy_internal_indices,
                dummy_internal_mask,
            ),
        )

    def f(self, z, *args, **kwargs):
        return jnp.zeros(self.num_controls)

    def g(self, z, *args, **kwargs):
        return jnp.eye(self.num_controls)

    def P(self, z, u_des, *args, **kwargs):
        return self._qp_P

    def q(self, z, u_des, *args, **kwargs):
        return self._qp_q_gain * u_des

    def h_1(self, z, q_legs, human_capsules, active_pair_indices,
            active_pair_mask, active_internal_indices, active_internal_mask,
            **kwargs):
        """Barrier values: the self-collision rows, then the external slots.

        human_capsules is (N_HUMAN_CAPSULES, 7) rows of [a, b, radius] in
        the pelvis frame. active_pair_indices is (external_pair_slots, 2)
        rows of [robot body, human capsule]; a slot whose active_pair_mask
        is false returns 1.0. The active_internal_* arguments select the
        sphere pairs of sphere mode and are ignored in capsule mode.
        """
        if self.geom == 'spheres':
            return self._h1_spheres(
                z, q_legs, human_capsules, active_pair_indices,
                active_pair_mask, active_internal_indices, active_internal_mask,
            )
        else:
            return self._h1_capsules(
                z, q_legs, human_capsules, active_pair_indices,
                active_pair_mask,
            )

    def alpha(self, h, q_legs=None, human_capsules=None,
              active_pair_indices=None, active_pair_mask=None,
              active_internal_indices=None, active_internal_mask=None,
              **kwargs):
        del (
            q_legs, human_capsules, active_pair_mask,
            active_internal_indices, active_internal_mask, kwargs,
        )
        if active_pair_indices is None:
            return self.alpha_gains * h
        return self._alpha_gains_for_pairs(active_pair_indices) * h

    def _alpha_gains_for_pairs(self, active_pair_indices):
        external_pair_gains = jnp.where(
            active_pair_indices[:, 0] == TORSO_BODY_INDEX,
            self.external_torso_gamma,
            self.external_gamma,
        )
        if self.geom == 'spheres':
            external_gains = jnp.repeat(
                external_pair_gains,
                self.max_robot_spheres * self.max_human_spheres,
            )
        else:
            external_gains = external_pair_gains
        return jnp.concatenate([
            self.internal_gamma * jnp.ones(self.num_internal_barriers),
            external_gains,
        ])

    # ------------------------------------------------------------------
    # Capsule mode
    # ------------------------------------------------------------------

    def _h1_capsules(self, z, q_legs, human_capsules, active_pair_indices,
                     active_pair_mask):
        q, base_yaw = self._split_state(z)
        a_robot, b_robot = capsule_endpoints_all(q, q_legs)
        barriers = []

        for i, j in COLLISION_PAIR_INDICES:
            phi = self._capsule_barrier(
                RADII[i], a_robot[i], b_robot[i],
                RADII[j], a_robot[j], b_robot[j],
                self.internal_margin_phi,
            )
            barriers.append(phi)

        # One vectorized barrier per external slot, so tracing and compiling
        # do not grow with external_pair_slots (7 per human capsule when the
        # broadphase filter is off).
        i = active_pair_indices[:, 0]
        j = active_pair_indices[:, 1]
        margin = jnp.where(
            i == TORSO_BODY_INDEX,
            self.external_torso_margin_phi,
            self.external_margin_phi,
        )
        human_a = human_capsules[j, :3]
        human_b = human_capsules[j, 3:6]
        if base_yaw is not None:
            # The capsules are in the pelvis frame: when the base turns by
            # psi they turn by -psi in it.
            human_a = self._rotate_z(human_a, -base_yaw)
            human_b = self._rotate_z(human_b, -base_yaw)
        external = jax.vmap(self._capsule_barrier)(
            RADII[i], a_robot[i], b_robot[i],
            human_capsules[j, 6], human_a, human_b,
            margin,
        )
        external = jnp.where(active_pair_mask, external, 1.0)

        return jnp.concatenate([jnp.stack(barriers), external])

    # ------------------------------------------------------------------
    # Sphere mode
    # ------------------------------------------------------------------

    def _h1_spheres(self, z, q_legs, human_capsules, active_pair_indices,
                    active_pair_mask, active_internal_indices,
                    active_internal_mask):
        q, base_yaw = self._split_state(z)
        a_robot, b_robot = capsule_endpoints_all(q, q_legs)
        rg = self.radius_gain
        barriers = []

        # Human-robot: decompose both into spheres, check all pairs
        h_a = human_capsules[:, :3]
        h_b = human_capsules[:, 3:6]
        h_r = human_capsules[:, 6]
        if base_yaw is not None:
            h_a = self._rotate_z(h_a, -base_yaw)
            h_b = self._rotate_z(h_b, -base_yaw)
        robot_centers = self._padded_sphere_centers(
            a_robot, b_robot, self.sphere_counts, self.max_robot_spheres,
        )
        human_centers = self._padded_sphere_centers(
            h_a, h_b, self.human_sphere_counts, self.max_human_spheres,
        )

        # Self-collision: selected internal sphere-sphere pairs
        for slot in range(self.internal_pair_slots):
            i = active_internal_indices[slot, 0]
            si = active_internal_indices[slot, 1]
            j = active_internal_indices[slot, 2]
            sj = active_internal_indices[slot, 3]
            d_sq = jnp.sum((robot_centers[i, si] - robot_centers[j, sj]) ** 2)
            r_sum = (RADII[i] + RADII[j]) * rg + self.internal_margin_phi
            barriers.append(jnp.where(
                active_internal_mask[slot],
                d_sq - r_sum ** 2,
                1.0,
            ))

        for slot in range(self.external_pair_slots):
            i = active_pair_indices[slot, 0]
            j = active_pair_indices[slot, 1]
            ci = robot_centers[i]
            hj_centers = human_centers[j]
            ri = RADII[i] * rg
            margin = jnp.where(
                i == TORSO_BODY_INDEX,
                self.external_torso_margin_phi,
                self.external_margin_phi,
            )
            r_sum = ri + h_r[j] * rg + margin
            n_robot = self.sphere_counts_jnp[i]
            n_human = self.human_sphere_counts_jnp[j]
            for si in range(self.max_robot_spheres):
                for sj in range(self.max_human_spheres):
                    d_sq = jnp.sum((ci[si] - hj_centers[sj]) ** 2)
                    valid = (
                        active_pair_mask[slot]
                        & (si < n_robot)
                        & (sj < n_human)
                    )
                    barriers.append(jnp.where(
                        valid,
                        d_sq - r_sum ** 2,
                        1.0,
                    ))

        return jnp.array(barriers)

    def _split_state(self, z):
        """Joint positions and the base yaw (None without base_yaw_control)."""
        if self.base_yaw_control:
            return z[:N_CONTROLLED_JOINTS], z[N_CONTROLLED_JOINTS]
        return z, None

    @staticmethod
    def _rotate_z(points, angle):
        """Rotate (..., 3) points about the z axis."""
        c = jnp.cos(angle)
        s = jnp.sin(angle)
        x = points[..., 0]
        y = points[..., 1]
        return jnp.stack(
            [c * x - s * y, s * x + c * y, points[..., 2]], axis=-1,
        )

    @staticmethod
    def _padded_sphere_centers(a_all, b_all, counts, max_count):
        centers = []
        for i, count in enumerate(counts):
            c = sphere_centers(a_all[i], b_all[i], count)
            if count < max_count:
                pad = jnp.zeros((max_count - count, 3), dtype=c.dtype)
                c = jnp.concatenate([c, pad], axis=0)
            centers.append(c)
        return jnp.stack(centers)

    @staticmethod
    def _capsule_barrier(r1, a1, b1, r2, a2, b2, margin):
        expanded = 0.5 * margin
        return proximity(r1 + expanded, a1, b1, r2 + expanded, a2, b2)


# Human rows the base-velocity QP is compiled for, one per human. 128 holds
# the humans of a full /human/colliders message (N_HUMAN_CAPSULES, 1100
# capsules): a complete human is 9 capsules from zedx_driver_ros2's
# human_mapping and 11 from g1_human, so at most 122 of them.
N_HUMAN_PELVIS_SLOTS = 128


class G1CmdVelCBFConfig(CBFConfig):
    """CBF config for planar base velocity safety constraints.

    State z = (2,) XY of the robot pelvis in the world frame.
    Control u = (2,) planar velocity in the pelvis frame.
    Dynamics: z_dot = G u, the columns of G being the pelvis x and y axes
    in the world XY plane  (f=0, relative degree 1).

    Barrier 0 keeps the pelvis at least workspace_margin inside the workspace
    circle. Barriers 1..N_HUMAN_PELVIS_SLOTS keep it clear of one human each:
    the pelvis carries a horizontal disc of radius pelvis_collider_radius,
    the human's pelvis one of the human's torso radius, and
    external_margin_phi stays between the two. pelvis_collider_radius and
    external_margin_phi act on the human rows only, workspace_margin on the
    workspace row only. Nothing else of a human, and nothing of the robot
    above or below its pelvis, enters this QP. Every barrier uses
    external_gamma.
    """

    def __init__(
        self,
        external_gamma: float = 5.0,
        external_margin_phi: float = 0.001,
        lin_vel_x_limits: list = None,
        lin_vel_y_limits: list = None,
        solver_tol: float = 1e-3,
        workspace_margin: float = 0.4,
        human_vel_gain: float = 1.0,
    ):
        if external_gamma <= 0.0:
            raise ValueError('external_gamma must be positive')
        if external_margin_phi < 0.0:
            raise ValueError('external_margin_phi must be non-negative')
        if workspace_margin < 0.0:
            raise ValueError('workspace_margin must be non-negative')
        if not np.isfinite(human_vel_gain) or human_vel_gain < 0.0:
            raise ValueError('human_vel_gain must be finite and non-negative')

        lin_vel_x_limits = lin_vel_x_limits or [-0.5, 1.0]
        lin_vel_y_limits = lin_vel_y_limits or [-0.5, 0.5]
        if len(lin_vel_x_limits) != 2 or len(lin_vel_y_limits) != 2:
            raise ValueError('linear velocity limits must have [min, max]')
        if lin_vel_x_limits[0] > lin_vel_x_limits[1]:
            raise ValueError('lin_vel_x_limits min must be <= max')
        if lin_vel_y_limits[0] > lin_vel_y_limits[1]:
            raise ValueError('lin_vel_y_limits min must be <= max')

        self.external_gamma = external_gamma
        self.external_margin_phi = external_margin_phi
        self.workspace_margin = workspace_margin
        self.human_vel_gain = float(human_vel_gain)
        self.num_human_barriers = N_HUMAN_PELVIS_SLOTS
        self.alpha_gains = external_gamma * jnp.ones(
            1 + self.num_human_barriers,
        )

        dummy_pelvis_quat = jnp.array([0.0, 0.0, 0.0, 1.0])
        dummy_workspace_center_xy = jnp.zeros(2)
        dummy_world_circle_radius = jnp.array(3.0)
        dummy_pelvis_collider_radius = jnp.array(0.3)
        dummy_cbf_enabled = jnp.array(True)
        dummy_human_pelvis_xy = jnp.zeros((self.num_human_barriers, 2))
        dummy_human_torso_radii = jnp.zeros(self.num_human_barriers)
        dummy_human_mask = jnp.zeros(self.num_human_barriers, dtype=bool)
        dummy_human_pelvis_vel = jnp.zeros((self.num_human_barriers, 2))

        super().__init__(
            n=2,
            m=2,
            u_min=jnp.array([lin_vel_x_limits[0], lin_vel_y_limits[0]]),
            u_max=jnp.array([lin_vel_x_limits[1], lin_vel_y_limits[1]]),
            relax_qp=True,
            cbf_relaxation_penalty=1e4,
            solver_tol=solver_tol,
            init_args=(
                dummy_pelvis_quat,
                dummy_workspace_center_xy,
                dummy_world_circle_radius,
                dummy_pelvis_collider_radius,
                dummy_cbf_enabled,
                dummy_human_pelvis_xy,
                dummy_human_torso_radii,
                dummy_human_mask,
                dummy_human_pelvis_vel,
            ),
        )

    def f(self, z, *args, **kwargs):
        return jnp.zeros(2)

    def g(self, z, pelvis_quat, *args, **kwargs):
        body_x_world = self._quat_rotate(
            pelvis_quat,
            jnp.array([1.0, 0.0, 0.0]),
        )[:2]
        body_y_world = self._quat_rotate(
            pelvis_quat,
            jnp.array([0.0, 1.0, 0.0]),
        )[:2]
        return jnp.stack([body_x_world, body_y_world], axis=1)

    def h_1(self, z, pelvis_quat, workspace_center_xy,
            world_circle_radius, pelvis_collider_radius, cbf_enabled,
            human_pelvis_xy, human_torso_radii, human_mask,
            human_pelvis_vel=None, **kwargs):
        """Barrier values: the workspace row, then one row per human slot.

        Args:
            z: (2,) robot pelvis XY in the world frame.
            pelvis_quat: world orientation of the pelvis; only g reads it.
            workspace_center_xy: (2,) centre of the workspace circle.
            world_circle_radius: radius of the workspace circle.
            pelvis_collider_radius: radius of the disc around the pelvis
                that the humans stay out of.
            cbf_enabled: False turns every row off.
            human_pelvis_xy: (N_HUMAN_PELVIS_SLOTS, 2) pelvis XY per human.
            human_torso_radii: (N_HUMAN_PELVIS_SLOTS,) torso capsule radii.
            human_mask: (N_HUMAN_PELVIS_SLOTS,) True for the slots in use.
            human_pelvis_vel: optional (N_HUMAN_PELVIS_SLOTS, 2) world XY
                velocities; consumed by dh_dt, not h_1.

        A row that is off returns 1.0.
        """
        del pelvis_quat, human_pelvis_vel
        world_safe_radius = world_circle_radius - self.workspace_margin
        world_phi = (
            world_safe_radius ** 2
            - jnp.sum((z - workspace_center_xy) ** 2)
        )

        human_clearances = (
            pelvis_collider_radius
            + human_torso_radii
            + self.external_margin_phi
        )
        human_phi = (
            jnp.sum((z - human_pelvis_xy) ** 2, axis=1)
            - human_clearances ** 2
        )
        human_phi = jnp.where(cbf_enabled & human_mask, human_phi, 1.0)

        return jnp.concatenate([
            jnp.array([jnp.where(cbf_enabled, world_phi, 1.0)]),
            human_phi,
        ])

    def dh_dt(self, z, pelvis_quat, workspace_center_xy,
              world_circle_radius, pelvis_collider_radius, cbf_enabled,
              human_pelvis_xy, human_torso_radii, human_mask,
              human_pelvis_vel=None, **kwargs):
        """Conservative moving-human term <= 0: approaching tightens, receding never relaxes."""
        del (
            pelvis_quat, workspace_center_xy, world_circle_radius,
            pelvis_collider_radius, human_torso_radii, kwargs,
        )
        if human_pelvis_vel is None:
            return jnp.zeros(1 + self.num_human_barriers, dtype=z.dtype)
        raw = -2.0 * self.human_vel_gain * jnp.sum(
            (z[None, :] - human_pelvis_xy) * human_pelvis_vel, axis=1,
        )
        human_term = jnp.where(
            cbf_enabled & human_mask, jnp.minimum(raw, 0.0), 0.0,
        )
        return jnp.concatenate([jnp.array([0.0], dtype=z.dtype), human_term])

    def alpha(self, h, *args, **kwargs):
        return self.alpha_gains * h

    @staticmethod
    def _quat_rotate(quat_xyzw, vec):
        quat_xyzw = quat_xyzw / jnp.maximum(
            jnp.linalg.norm(quat_xyzw),
            1e-9,
        )
        q_vec = quat_xyzw[:3]
        q_w = quat_xyzw[3]
        t = 2.0 * jnp.cross(q_vec, vec)
        return vec + q_w * t + jnp.cross(q_vec, t)
