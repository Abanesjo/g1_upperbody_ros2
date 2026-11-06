"""Humans walking between random waypoints, with a walking gait.

The gait keeps the stance foot planted. Each leg spends half of the cycle in
stance, with its knee held, so it is a rigid link turning about the hip pitch
joint; the hip angle moves the foot backward under the pelvis exactly as fast
as the pelvis walks forward, and the pelvis rides over the stance foot at the
height that keeps that foot at a fixed height. In swing the foot returns
smoothly to the front, with the knee bent to clear the floor. Step frequency
grows with speed as in human walking, so slow walkers still step at about one
step per second, with short steps.
"""

import jax.numpy as jnp
import numpy as np

from g1_cbf.jax_kinematics import (
    CONTROLLED_JOINTS,
    CONTROLLED_JOINT_DEFAULTS,
    LEG_JOINTS,
    capsule_endpoints_all,
)
from g1_human.human_body import (
    HUMAN_CAPSULE_NAMES,
    PELVIS_HEIGHT,
    STANDING_KNEE_ANGLE,
    human_capsules,
)

ARRIVAL_RADIUS = 0.3        # [m] a waypoint closer than this is reached
MAX_TURN_RATE = 1.5         # [rad/s]
ACCELERATION = 1.0          # [m/s^2]

# Step frequency [Hz] = STEP_FREQUENCY_AT_REST + STEP_FREQUENCY_PER_SPEED * v:
# 80 steps/min at 0.5 m/s, 100 at 1 m/s and 120 at 1.5 m/s, as in adult
# walking. The step length follows as v / step frequency.
STEP_FREQUENCY_AT_REST = 1.0
STEP_FREQUENCY_PER_SPEED = 2.0 / 3.0
# The leg angle at heel strike is capped here (about 1.2 m/s); faster walkers
# slide their feet.
MAX_LEG_ANGLE = 0.6         # [rad]

# Swing amplitudes for a step of REFERENCE_STEP (the step at 1 m/s). They
# scale with the square root of the step length, so slow walkers still lift
# their feet and swing their arms visibly, and a human that stops returns to
# the standing pose.
REFERENCE_STEP = 1.0 / (STEP_FREQUENCY_AT_REST + STEP_FREQUENCY_PER_SPEED)
KNEE_SWING = 1.0            # [rad] extra knee flexion in mid-swing
ARM_SWING = 0.35            # [rad] shoulder pitch amplitude
ELBOW_SWING = 0.4           # [rad] extra elbow bend as the arm comes forward
WAIST_SWING = 0.1           # [rad] torso counter-rotation

_J = CONTROLLED_JOINTS.index
_WAIST_YAW = _J('waist_yaw_joint')
_SHOULDER_PITCH = (_J('left_shoulder_pitch_joint'),
                   _J('right_shoulder_pitch_joint'))
_ELBOW = (_J('left_elbow_joint'), _J('right_elbow_joint'))
_HIP_PITCH = (LEG_JOINTS.index('left_hip_pitch_joint'),
              LEG_JOINTS.index('right_hip_pitch_joint'))

# Arms hanging by the sides, elbows slightly bent. The G1 elbow is bent 90
# degrees at 0 and close to straight at pi/2.
STANDING_POSE = CONTROLLED_JOINT_DEFAULTS.copy()
STANDING_POSE[list(_SHOULDER_PITCH)] = 0.0
STANDING_POSE[list(_ELBOW)] = 1.2


def _leg_geometry():
    """Return the leg length and its forward lean at hip pitch 0.

    The leg runs, in the pelvis x-z plane, from the hip pitch joint to the
    centre of the sphere that ends the shin capsule, with the knee at
    STANDING_KNEE_ANGLE. With the knee held the leg turns rigidly about the
    hip pitch joint, so the joint is found from the shin end at two hip angles.
    """
    shin = HUMAN_CAPSULE_NAMES.index('left_shin')

    def shin_end(hip_pitch):
        q_legs = np.zeros(len(LEG_JOINTS))
        q_legs[_HIP_PITCH[0]] = hip_pitch
        a, b = capsule_endpoints_all(
            jnp.asarray(STANDING_POSE), jnp.asarray(q_legs),
        )
        _, b, _, _ = human_capsules(
            np.asarray(a), np.asarray(b), np.full(2, STANDING_KNEE_ANGLE),
        )
        return b[shin, [0, 2]]

    turn = 0.5
    c, s = np.cos(turn), np.sin(turn)
    rotation = np.array([[c, s], [-s, c]])  # about y, acting on (x, z)
    p0, p1 = shin_end(0.0), shin_end(turn)
    pivot = np.linalg.solve(np.eye(2) - rotation, p1 - rotation @ p0)
    x, z = p0 - pivot
    return float(np.hypot(x, z)), float(np.arctan2(x, -z))


# LEG_LEAN is the hip pitch that puts the foot straight under the hip joint.
LEG_LENGTH, LEG_LEAN = _leg_geometry()
STANDING_LEG_POSE = np.zeros(len(LEG_JOINTS))
STANDING_LEG_POSE[list(_HIP_PITCH)] = LEG_LEAN


def step_frequency(speed):
    """Steps per second at a walking speed [m/s]."""
    return STEP_FREQUENCY_AT_REST + STEP_FREQUENCY_PER_SPEED * np.asarray(speed)


def _wrap(angles):
    return (angles + np.pi) % (2.0 * np.pi) - np.pi


def _swing_path(s):
    """Fore-aft foot position over swing progress s in [0, 1].

    Goes from -1 (behind) to 1 (in front) with the slope of the stance phase
    at both ends, so the foot leaves and meets the floor at rest.
    """
    return ((-8.0 * s + 12.0) * s - 2.0) * s - 1.0


class CrowdSimulator:
    """Humans walking between random waypoints inside a square.

    Each human turns toward its waypoint at a limited rate and walks to it at
    its own speed, pauses there for a random time, then heads for a new
    waypoint with a new speed. Nobody leaves the square, and nobody starts
    within spawn_keepout_radius of its centre, where the robot starts.
    """

    def __init__(self, num_humans, side_length, center=(0.0, 0.0),
                 min_speed=0.4, max_speed=1.2, max_pause_sec=2.0,
                 spawn_keepout_radius=1.0, rng=None):
        if num_humans < 1:
            raise ValueError('num_humans must be at least 1')
        if side_length <= 0.0:
            raise ValueError('side_length must be positive')
        if not 0.0 < min_speed <= max_speed:
            raise ValueError('speeds must satisfy 0 < min_speed <= max_speed')
        if max_pause_sec < 0.0:
            raise ValueError('max_pause_sec must be non-negative')
        if not 0.0 <= spawn_keepout_radius < 0.5 * side_length:
            raise ValueError(
                'spawn_keepout_radius must be in [0, side_length / 2)'
            )

        self._rng = np.random.default_rng() if rng is None else rng
        self._center = np.asarray(center, dtype=np.float64)
        self._half = 0.5 * float(side_length)
        self._min_speed = float(min_speed)
        self._max_speed = float(max_speed)
        self._max_pause_sec = float(max_pause_sec)

        n = int(num_humans)
        self.position = self._spawn_positions(n, spawn_keepout_radius)
        self.heading = self._rng.uniform(-np.pi, np.pi, n)
        self.speed = np.zeros(n)
        self.target_speed = self._rng.uniform(min_speed, max_speed, n)
        self.waypoint = self._random_points(n)
        # Staggered starts, so the crowd does not set off in step.
        self.pause_left = self._rng.uniform(0.0, max_pause_sec, n)
        self.phase = self._rng.uniform(0.0, 2.0 * np.pi, n)

    @property
    def num_humans(self):
        return len(self.position)

    def step(self, dt):
        """Advance every human by dt seconds."""
        to_waypoint = self.waypoint - self.position
        arrived = (
            (self.pause_left <= 0.0)
            & (np.linalg.norm(to_waypoint, axis=1) < ARRIVAL_RADIUS)
        )
        count = int(np.count_nonzero(arrived))
        if count:
            self.pause_left[arrived] = self._rng.uniform(
                0.0, self._max_pause_sec, count,
            )
            self.waypoint[arrived] = self._random_points(count)
            self.target_speed[arrived] = self._rng.uniform(
                self._min_speed, self._max_speed, count,
            )
            to_waypoint = self.waypoint - self.position
        walking = self.pause_left <= 0.0
        self.pause_left = np.maximum(0.0, self.pause_left - dt)

        # Paused humans turn in place toward their next waypoint; walkers slow
        # down until they face it.
        bearing_error = _wrap(
            np.arctan2(to_waypoint[:, 1], to_waypoint[:, 0]) - self.heading
        )
        max_turn = MAX_TURN_RATE * dt
        self.heading = _wrap(
            self.heading + np.clip(bearing_error, -max_turn, max_turn)
        )
        goal_speed = np.where(
            walking,
            self.target_speed * np.clip(np.cos(bearing_error), 0.0, 1.0),
            0.0,
        )
        max_change = ACCELERATION * dt
        self.speed += np.clip(goal_speed - self.speed, -max_change, max_change)

        self.position += (self.speed * dt)[:, None] * np.column_stack([
            np.cos(self.heading), np.sin(self.heading),
        ])
        self.position = np.clip(
            self.position, self._center - self._half, self._center + self._half,
        )
        # A gait cycle is two steps.
        self.phase = (
            self.phase + np.pi * step_frequency(self.speed) * dt
        ) % (2.0 * np.pi)

    def walking_pose(self):
        """Joint angles of the walking gait at the current phase and speed.

        The phase is the left leg's: its heel strikes at 0, and it is in
        stance for the first half of the cycle. The right leg runs half a
        cycle behind.

        Returns q (N, 11) in CONTROLLED_JOINTS order, q_legs (N, 6) in
        LEG_JOINTS order, knee_angles (N, 2) (left, right) and the pelvis
        height (N,).
        """
        n = self.num_humans
        step = self.speed / step_frequency(self.speed)
        # Sine of the leg angle at heel strike: the foot lands half a step
        # ahead of the hip and leaves half a step behind it.
        reach = np.minimum(0.5 * step / LEG_LENGTH, np.sin(MAX_LEG_ANGLE))
        swing_scale = np.sqrt(np.clip(step / REFERENCE_STEP, 0.0, 1.2))

        cycle = (
            np.column_stack([self.phase, self.phase + np.pi]) / (2.0 * np.pi)
        ) % 1.0
        stance = cycle < 0.5
        swing_progress = np.clip(2.0 * cycle - 1.0, 0.0, 1.0)
        # Fore-aft foot position under the hip, -1 to 1. In stance it falls at
        # a constant rate, which keeps the foot still on the floor.
        foot = np.where(stance, 1.0 - 4.0 * cycle, _swing_path(swing_progress))
        leg_angle = np.arcsin(np.clip(foot * reach[:, None], -1.0, 1.0))

        # Negative hip pitch moves the leg forward. The knee bends in swing,
        # most at mid-swing, and is straight again when the heel strikes.
        q_legs = np.tile(STANDING_LEG_POSE, (n, 1))
        q_legs[:, list(_HIP_PITCH)] = LEG_LEAN - leg_angle
        knee_angles = STANDING_KNEE_ANGLE + np.where(
            stance,
            0.0,
            KNEE_SWING * swing_scale[:, None]
            * np.sin(np.pi * swing_progress) ** 2,
        )
        # The pelvis vaults over the stance leg, highest above the foot.
        stance_angle = np.where(stance[:, 0], leg_angle[:, 0], leg_angle[:, 1])
        pelvis_height = PELVIS_HEIGHT - LEG_LENGTH * (1.0 - np.cos(stance_angle))

        # Each arm swings against the leg on its own side: back while that
        # foot is in front. The elbow bends (its angle falls) as the arm comes
        # forward, and the torso turns against the pelvis.
        foot_ahead = np.cos(2.0 * np.pi * cycle)
        arm = swing_scale[:, None] * foot_ahead
        q = np.tile(STANDING_POSE, (n, 1))
        q[:, list(_SHOULDER_PITCH)] += ARM_SWING * arm
        q[:, list(_ELBOW)] -= ELBOW_SWING * np.maximum(0.0, -arm)
        q[:, _WAIST_YAW] += WAIST_SWING * arm[:, 0]
        return q, q_legs, knee_angles, pelvis_height

    def _random_points(self, count):
        return self._center + self._rng.uniform(
            -self._half, self._half, (count, 2),
        )

    def _spawn_positions(self, count, keepout_radius):
        positions = self._random_points(count)
        while True:
            too_close = (
                np.linalg.norm(positions - self._center, axis=1)
                < keepout_radius
            )
            if not too_close.any():
                return positions
            positions[too_close] = self._random_points(
                int(np.count_nonzero(too_close)),
            )
