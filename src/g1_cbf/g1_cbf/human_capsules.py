"""Validation, TF conversion and pelvis extraction for human capsules."""

import math

import numpy as np
from rclpy.duration import Duration
from rclpy.time import Time

from g1_cbf_msg.msg import Capsule, CapsuleArray

TORSO_CAPSULE_NAME = 'torso'
_VEL_LPF_TAU = 0.15
_VEL_DECAY_TAU = 0.30
_VEL_MAX_SPEED = 1.5
_VEL_DEADBAND = 0.05
_VEL_MAX_JUMP = 0.45


def capsule_arrays(msg, target_frame, tf_buffer):
    """Return the validated capsules of ``msg`` in ``target_frame`` as arrays.

    Returns endpoints (n, 2, 3) (a, b) and radii (n,). Each capsule is read
    once and all of them are validated and transformed together, which keeps
    a message with a crowd of humans cheap to parse.
    """
    source_frame = str(msg.header.frame_id).strip()
    target_frame = str(target_frame).strip()
    if not source_frame:
        raise ValueError('CapsuleArray.header.frame_id must not be empty')
    if not target_frame:
        raise ValueError('target frame must not be empty')

    values = np.array(
        [
            (c.a.x, c.a.y, c.a.z, c.b.x, c.b.y, c.b.z, c.radius)
            for c in msg.capsules
        ],
        dtype=np.float64,
    ).reshape(-1, 7)
    endpoints = values[:, :6].reshape(-1, 2, 3)
    radii = values[:, 6]
    if not np.all(np.isfinite(endpoints)):
        raise ValueError('capsule endpoints must be finite')
    if not np.all(np.isfinite(radii) & (radii > 0.0)):
        raise ValueError('capsule radius must be finite and positive')

    if len(radii) and source_frame != target_frame:
        transform = tf_buffer.lookup_transform(
            target_frame,
            source_frame,
            Time.from_msg(msg.header.stamp),
            timeout=Duration(),
        )
        endpoints = _transform_points(
            endpoints.reshape(-1, 3), transform,
        ).reshape(-1, 2, 3)
    return endpoints, radii


def is_torso_capsule(name):
    """Return whether a capsule name marks the trunk of one human.

    Every producer of /human/colliders names the trunk capsule ``torso``.
    Several humans in one message either repeat that name (the simulated
    humans of g1_human) or prefix it with whose it is, as in
    ``body7/torso`` and ``untracked0/torso`` (zedx_driver_ros2's
    human_mapping).
    """
    name = str(name)
    return name == TORSO_CAPSULE_NAME or name.endswith(
        '/' + TORSO_CAPSULE_NAME
    )


def human_pelvis_circles(names, endpoints, radii):
    """Return the pelvis XY and the torso radius of each human.

    One human is one torso capsule (see is_torso_capsule). Its pelvis is the
    lower of the capsule's two endpoints, the one with the smaller z, since
    the producers disagree on whether the pelvis is endpoint a or b; when
    both are at the same height it is endpoint a. For a human whose neck is
    below their pelvis the result is therefore the neck.

    Args:
        names: the name of each capsule, in message order.
        endpoints: (n, 2, 3) endpoints (a, b) in a frame whose z axis points
            up, as capsule_arrays returns them for the world frame.
        radii: (n,) capsule radii.

    Returns:
        pelvis_xy (h, 2) and torso_radii (h,), in message order. Both are
        empty when no capsule is a torso.
    """
    pelvis_xy, torso_radii, _ = human_pelvis_tracks(names, endpoints, radii)
    return pelvis_xy, torso_radii


def human_pelvis_tracks(names, endpoints, radii):
    """Like human_pelvis_circles, also returning each torso capsule's name."""
    endpoints = np.asarray(endpoints, dtype=np.float64).reshape(-1, 2, 3)
    radii = np.asarray(radii, dtype=np.float64).reshape(-1)
    if len(names) != len(radii) or len(endpoints) != len(radii):
        raise ValueError('names, endpoints and radii must have one length')

    torso = np.flatnonzero([is_torso_capsule(name) for name in names])
    torso_endpoints = endpoints[torso]
    lower = np.argmin(torso_endpoints[:, :, 2], axis=1)
    pelvis_xy = torso_endpoints[np.arange(len(torso)), lower, :2]
    torso_names = [str(names[int(i)]) for i in torso]
    return pelvis_xy, radii[torso], torso_names


class HumanPelvisVelocityTracker:
    """Filtered planar velocity per human pelvis from /human/colliders updates.

    Only differentiates when measurement time strictly advances, so republished
    colliders with repeated stamps hold and gently decay their velocity.
    """

    def __init__(
        self,
        lpf_tau=_VEL_LPF_TAU,
        decay_tau=_VEL_DECAY_TAU,
        max_speed=_VEL_MAX_SPEED,
        deadband=_VEL_DEADBAND,
        max_jump=_VEL_MAX_JUMP,
        timeout_sec=0.5,
    ):
        self._lpf_tau = float(lpf_tau)
        self._decay_tau = float(decay_tau)
        self._max_speed = float(max_speed)
        self._deadband = float(deadband)
        self._max_jump = float(max_jump)
        self._timeout_sec = float(timeout_sec)
        self._prev_time_sec = None
        self._prev_xy = np.zeros((0, 2), dtype=np.float64)
        self._prev_names = []
        self._prev_vel = np.zeros((0, 2), dtype=np.float64)

    def reset(self):
        self._prev_time_sec = None
        self._prev_xy = np.zeros((0, 2), dtype=np.float64)
        self._prev_names = []
        self._prev_vel = np.zeros((0, 2), dtype=np.float64)

    def update(self, pelvis_xy, names, time_sec):
        """Return (h, 2) filtered world-frame velocities for this update."""
        pelvis_xy = np.asarray(pelvis_xy, dtype=np.float64).reshape(-1, 2)
        names = [str(name) for name in names]
        time_sec = float(time_sec)
        count = len(pelvis_xy)
        if count == 0:
            self.reset()
            return np.zeros((0, 2), dtype=np.float64)

        if self._prev_time_sec is None or len(self._prev_xy) == 0:
            self._store(pelvis_xy, names, np.zeros((count, 2)), time_sec)
            return self._prev_vel.copy()

        dt = time_sec - self._prev_time_sec
        if dt < 0.0 or (self._timeout_sec > 0.0 and dt > self._timeout_sec):
            self._store(pelvis_xy, names, np.zeros((count, 2)), time_sec)
            return self._prev_vel.copy()
        if dt <= 1e-4:
            # Repeated stamp (e.g. 60 Hz collider republish of 30 Hz skeleton).
            return self._match_existing(pelvis_xy, names)

        alpha = 1.0 - math.exp(-dt / self._lpf_tau)
        matched = self._match_indices(pelvis_xy, names)
        velocities = np.zeros((count, 2), dtype=np.float64)
        for idx, prev_idx in enumerate(matched):
            if prev_idx is None:
                continue
            disp = pelvis_xy[idx] - self._prev_xy[prev_idx]
            if float(np.linalg.norm(disp)) > self._max_jump:
                continue
            vel = (1.0 - alpha) * self._prev_vel[prev_idx] + alpha * (disp / dt)
            speed = float(np.linalg.norm(vel))
            if speed > self._max_speed:
                vel = vel * (self._max_speed / speed)
            velocities[idx] = vel

        self._store(pelvis_xy, names, velocities, time_sec)
        return self._apply_deadband(velocities)

    def decayed(self, vel_padded, now_sec):
        """Decay padded velocities while no newer collider stamp has arrived."""
        if self._prev_time_sec is None or self._decay_tau <= 0.0:
            return vel_padded
        age = float(now_sec) - self._prev_time_sec
        if age <= 0.0:
            return vel_padded
        return vel_padded * math.exp(-age / self._decay_tau)

    def _store(self, pelvis_xy, names, velocities, time_sec):
        self._prev_xy = pelvis_xy.copy()
        self._prev_names = list(names)
        self._prev_vel = velocities.copy()
        self._prev_time_sec = time_sec

    def _match_existing(self, pelvis_xy, names):
        matched = self._match_indices(pelvis_xy, names)
        out = np.zeros((len(pelvis_xy), 2), dtype=np.float64)
        for idx, prev_idx in enumerate(matched):
            if prev_idx is not None:
                out[idx] = self._prev_vel[prev_idx]
        return self._apply_deadband(out)

    def _match_indices(self, pelvis_xy, names):
        # Match unique names directly (body7/torso); fall back to nearest
        # unmatched track within max_jump for repeated 'torso' crowd labels.
        prev_counts = {}
        for name in self._prev_names:
            prev_counts[name] = prev_counts.get(name, 0) + 1
        curr_counts = {}
        for name in names:
            curr_counts[name] = curr_counts.get(name, 0) + 1
        unique_prev = {
            name: i for i, name in enumerate(self._prev_names)
            if prev_counts[name] == 1
        }
        matched = [None] * len(names)
        used = set()
        for idx, name in enumerate(names):
            if curr_counts[name] == 1 and name in unique_prev:
                p_idx = unique_prev[name]
                matched[idx] = p_idx
                used.add(p_idx)
        for idx in range(len(names)):
            if matched[idx] is not None:
                continue
            best_idx = None
            best_dist = self._max_jump
            for p_idx in range(len(self._prev_xy)):
                if p_idx in used:
                    continue
                dist = float(np.linalg.norm(pelvis_xy[idx] - self._prev_xy[p_idx]))
                if dist <= best_dist:
                    best_dist = dist
                    best_idx = p_idx
            if best_idx is not None:
                matched[idx] = best_idx
                used.add(best_idx)
        return matched

    def _apply_deadband(self, velocities):
        if self._deadband <= 0.0 or len(velocities) == 0:
            return velocities.copy()
        speeds = np.linalg.norm(velocities, axis=1)
        return np.where(speeds[:, None] >= self._deadband, velocities, 0.0)


def pad_human_pelvis_circles(pelvis_xy, torso_radii, slot_count):
    """Fit the humans of human_pelvis_circles into a fixed number of slots.

    The base-velocity QP is compiled for ``slot_count`` human rows. Returns
    points (slot_count, 2), radii (slot_count,), a boolean mask of the slots
    in use and the number of humans that did not fit; the first
    ``slot_count`` humans are the ones kept.
    """
    points = np.zeros((slot_count, 2), dtype=np.float64)
    radii = np.zeros(slot_count, dtype=np.float64)
    mask = np.zeros(slot_count, dtype=bool)
    count = min(len(torso_radii), slot_count)
    points[:count] = pelvis_xy[:count]
    radii[:count] = torso_radii[:count]
    mask[:count] = True
    return points, radii, mask, len(torso_radii) - count


def transform_capsule_array(msg, target_frame, tf_buffer):
    """Return a validated copy of ``msg`` expressed in ``target_frame``."""
    endpoints, radii = capsule_arrays(msg, target_frame, tf_buffer)

    result = CapsuleArray()
    result.header.stamp = msg.header.stamp
    result.header.frame_id = str(target_frame).strip()

    for source, (a, b), radius in zip(msg.capsules, endpoints, radii):
        capsule = Capsule()
        capsule.a.x, capsule.a.y, capsule.a.z = a
        capsule.b.x, capsule.b.y, capsule.b.z = b
        capsule.radius = float(radius)
        capsule.name = source.name
        result.capsules.append(capsule)

    return result


def human_data_is_fresh(last_update, now, timeout_sec):
    """Return whether a successfully received human sample is still usable."""
    if last_update is None:
        return False
    if timeout_sec <= 0.0:
        return True
    age = (now - last_update).nanoseconds * 1e-9
    return 0.0 <= age <= timeout_sec


def human_data_time(header_stamp, receipt_time):
    """Use measurement time when provided, otherwise local receipt time."""
    measurement_time = Time.from_msg(header_stamp)
    if measurement_time.nanoseconds == 0:
        return receipt_time
    return measurement_time


def _transform_points(points, transform):
    translation = transform.transform.translation
    rotation = transform.transform.rotation
    offset = np.array([
        translation.x,
        translation.y,
        translation.z,
    ], dtype=np.float64)
    quat = np.array([
        rotation.x,
        rotation.y,
        rotation.z,
        rotation.w,
    ], dtype=np.float64)
    if not np.all(np.isfinite(offset)) or not np.all(np.isfinite(quat)):
        raise ValueError('TF transform must be finite')
    norm = np.linalg.norm(quat)
    if norm < 1e-9:
        raise ValueError('TF rotation quaternion must be nonzero')
    quat /= norm

    xyz = quat[:3]
    twice_cross = 2.0 * np.cross(xyz, points)
    rotated = points + quat[3] * twice_cross + np.cross(xyz, twice_cross)
    transformed = rotated + offset
    if not np.all(np.isfinite(transformed)):
        raise ValueError('transformed capsule endpoints must be finite')
    return transformed
