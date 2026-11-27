"""Reference for copying a human's planar motion with the robot base.

Everything here is expressed in one frame, the robot's world frame; the
caller transforms the human pose into it first.

Positions are relative: where the human and the robot stand when mimic is
switched on are the two origins, and the robot target is its origin plus the
human's displacement from theirs. The heading is absolute: the robot target
heading is a function of the human's current world heading alone, never of
the headings at the switch-on.

With mirror on, the robot is the human's image in a vertical mirror that
stands still in the world. The mirror plane is fixed at the switch-on,
perpendicular to the line from the human to the robot. The human's
displacement and heading are reflected in it, so a human who faces the robot
sees it face them, step to its left when they step to their right, come
closer when they come closer and turn right when they turn left. The image
of the human's heading depends on where the robot stands: a robot beside the
human faces the way they do, and a robot behind the human faces away from
them and walks away when they walk forward.
mirror_joint_targets does the same for the upper body: left and right swap.

This module has no ROS and no JAX in it.
"""

import math
from collections import deque

import numpy as np


# With mirror on, the human and the robot have to be at least this far apart
# (horizontally, in metres) at the capture: the mirror plane is perpendicular
# to the line between them, which has no direction when they coincide.
MIN_MIRROR_SEPARATION = 0.2

# Heading errors beyond this keep the sign of the previous one; see
# MimicFollower.yaw_error.
YAW_WRAP_HYSTERESIS = math.radians(150.0)


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def mirror_joint_targets(names, positions):
    """Left-right mirror image of joint targets, in the order of names.

    The value of a joint comes from its counterpart on the other side
    (left_x from right_x and the reverse; a joint without a side, such as
    the waist, from itself). Rotations about the roll and yaw axes change
    sign in a mirror image, pitch rotations (shoulder pitch, elbow, waist
    pitch) do not; the axis is read from the joint name.

    Raises ValueError when names and positions differ in length or a joint's
    counterpart is not among the names.
    """
    names = [str(name) for name in names]
    if len(names) != len(positions):
        raise ValueError(
            f'{len(names)} joint names for {len(positions)} positions'
        )
    index = {name: i for i, name in enumerate(names)}
    mirrored = []
    for name in names:
        source = _counterpart(name)
        if source not in index:
            raise ValueError(f'{name} has no {source} to mirror')
        sign = -1.0 if '_roll_' in name or '_yaw_' in name else 1.0
        mirrored.append(sign * float(positions[index[source]]))
    return mirrored


def _counterpart(name):
    if name.startswith('left_'):
        return 'right_' + name[len('left_'):]
    if name.startswith('right_'):
        return 'left_' + name[len('right_'):]
    return name


class MimicFollower:
    """Robot target for a human pose, both in the robot's world frame.

    Without mirror the target position is the robot's origin plus gain times
    the human's displacement from the human's origin, and the target heading
    is the human's heading. With mirror, the displacement and the heading are
    reflected in the mirror plane first (see the module docstring). The two
    origins are set by capture and moved by reanchor and limit_lead; the
    mirror plane is set by capture only.
    """

    def __init__(self, gain=1.0, max_jump=0.5, jump_window=0.25,
                 max_lead=1.0, mirror=True):
        self.gain = float(gain)
        self.max_jump = float(max_jump)
        self.jump_window = float(jump_window)
        self.max_lead = float(max_lead)
        self.mirror = bool(mirror)
        self._samples = deque()
        self.reset()

    def reset(self):
        self.active = False
        self._human_xy0 = None
        self._robot_xy0 = None
        self._normal = None
        self._last_yaw_error = None
        self._samples.clear()

    def capture(self, human_xy, robot_xy, time_sec=None):
        """Start following from the current positions; False if it cannot.

        The two positions become the origins. With mirror on, the mirror
        plane is fixed here: its normal points from the human to the robot.
        That fails, and nothing changes, when they are closer than
        MIN_MIRROR_SEPARATION. With time_sec the human position seeds the
        jump check.
        """
        normal = None
        if self.mirror:
            offset = (
                np.array(robot_xy, dtype=np.float64)
                - np.array(human_xy, dtype=np.float64)
            )
            distance = float(np.linalg.norm(offset))
            if not distance >= MIN_MIRROR_SEPARATION:
                return False
            normal = offset / distance
        self._normal = normal
        self.reanchor(human_xy, robot_xy)
        self._last_yaw_error = None
        self._samples.clear()
        if time_sec is not None:
            self._samples.append(
                (float(time_sec), np.array(human_xy, dtype=np.float64))
            )
        self.active = True
        return True

    def reanchor(self, human_xy, robot_xy):
        """Restart from the current positions: the robot stays where it is.

        Only the two origins move. The mirror plane stays as captured, and
        the target heading does not depend on any origin. The samples of the
        jump check are kept, so a jump that is still going on is reported
        again on the next sample.
        """
        self._human_xy0 = np.array(human_xy, dtype=np.float64)
        self._robot_xy0 = np.array(robot_xy, dtype=np.float64)

    def jumped(self, human_xy, time_sec):
        """Whether the human moved too far within jump_window.

        The producer rate-limits its poses, so a tracking jump arrives as a
        fast glide whose single steps are small; comparing against every
        sample of the window sees both that and a single large step. The
        previous sample is compared however old it is.
        """
        time_sec = float(time_sec)
        samples = self._samples
        if samples and time_sec < samples[-1][0]:
            # The clock went back (simulation restart).
            samples.clear()
        while len(samples) > 1 and samples[0][0] < time_sec - self.jump_window:
            samples.popleft()
        xy = np.array(human_xy, dtype=np.float64)
        jumped = any(
            float(np.linalg.norm(xy - old_xy)) > self.max_jump
            for _, old_xy in samples
        )
        samples.append((time_sec, xy))
        return jumped

    def limit_lead(self, human_xy, robot_xy):
        """Drop what the target position leads the robot by beyond max_lead.

        This bounds how far the robot still moves once the human stops. It
        moves the robot origin; the heading has no such limit, because it is
        absolute. Returns whether anything was dropped.
        """
        lead = self._target_xy(human_xy) - np.asarray(
            robot_xy, dtype=np.float64
        )
        distance = float(np.linalg.norm(lead))
        if distance <= self.max_lead:
            return False
        self._robot_xy0 = self._robot_xy0 - lead * (
            1.0 - self.max_lead / distance
        )
        return True

    def target(self, human_xy, human_yaw):
        """Robot target (xy, yaw) in the world frame for a human pose in it."""
        target_xy = self._target_xy(human_xy)
        if self._normal is None:
            return target_xy, wrap_angle(human_yaw)
        # Reflecting a direction of angle a in a plane whose normal has the
        # angle phi gives the angle 2 phi + pi - a.
        phi = math.atan2(self._normal[1], self._normal[0])
        return target_xy, wrap_angle(2.0 * phi + math.pi - human_yaw)

    def transform_velocity(self, human_vel_xy, human_yaw_rate):
        """Time derivative of target() for world-frame human velocity & yaw rate."""
        if not self.active:
            raise RuntimeError(
                'MimicFollower.transform_velocity called before capture'
            )
        vel = np.asarray(human_vel_xy, dtype=np.float64)
        yaw_rate = float(human_yaw_rate)
        if self._normal is None:
            return self.gain * vel, yaw_rate
        reflected = vel - 2.0 * float(np.dot(vel, self._normal)) * self._normal
        return self.gain * reflected, -yaw_rate

    def yaw_error(self, target_yaw, robot_yaw):
        """Heading error to turn by, steady across the +-180 degree wrap.

        The shortest turn to a target about 180 degrees away changes
        direction with every bit of noise. While the wrapped error is beyond
        YAW_WRAP_HYSTERESIS it therefore keeps the sign of the error returned
        before, which makes it up to 360 degrees minus that threshold in
        magnitude; the robot keeps turning the way it started. capture and
        reset clear the memory.
        """
        error = wrap_angle(target_yaw - robot_yaw)
        previous = self._last_yaw_error
        if (
            previous is not None
            and abs(error) > YAW_WRAP_HYSTERESIS
            and error * previous < 0.0
        ):
            error -= math.copysign(2.0 * math.pi, error)
        self._last_yaw_error = error
        return error

    def _target_xy(self, human_xy):
        if not self.active:
            raise RuntimeError('MimicFollower.target called before capture')
        displacement = (
            np.asarray(human_xy, dtype=np.float64) - self._human_xy0
        )
        if self._normal is not None:
            displacement = displacement - 2.0 * float(
                np.dot(displacement, self._normal)
            ) * self._normal
        return self._robot_xy0 + self.gain * displacement
