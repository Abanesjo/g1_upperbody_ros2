#!/usr/bin/env python3
"""Arbitrate joystick, human-mimic and centre-seeking velocity commands.

Button 1 toggles mimic of the tracked human on /human/pose. That pose may
arrive in any TF frame (its header.frame_id); it is transformed into the
world frame, where the whole mimic reference lives:

- Position: the human's and the robot's world positions at the toggle are
  the two origins. The robot target is its origin plus the human's
  displacement from theirs.
- Heading: absolute. The robot target heading follows the human's current
  world heading, whatever both headings were at the toggle, so the robot
  turns to it right after the toggle.
- mirror (parameter, default true): the robot is the human's image in a
  vertical mirror fixed in the world at the toggle, perpendicular to the line
  from the human to the robot. The displacement and the heading are reflected
  in it: a human who faces the robot and steps to their right sees the robot
  step to its left, and a left turn becomes a right turn. The heading the
  robot turns to at the toggle therefore depends on the layout: toward the
  human when they face the robot, parallel when side by side, but away from
  the human when the robot stands behind them (it then walks away as they
  walk forward). With mirror false the robot copies the world displacement
  and heading as they are, which is the mode for following from behind.

With mimic_upper_body the human's joint targets (/human/upper_body_targets)
are forwarded to the upper-body CBF during mimic, left and right swapped when
mirror is on. Button 0 toggles return-to-centre of the workspace.
"""

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped, Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from rclpy.time import Time
from sensor_msgs.msg import JointState, Joy
from std_msgs.msg import String
from tf2_ros import TransformException

from g1_cbf.joints import CONTROLLED_JOINT_DEFAULTS, CONTROLLED_JOINTS
from g1_cbf.mimic import (
    MIN_MIRROR_SEPARATION,
    MimicFollower,
    mirror_joint_targets,
)
from g1_cbf.tf_pose import (
    TfPoseLookup,
    normalize_frame,
    resolve_lookup_timeout_sec,
)
from g1_cbf_msg.msg import WorkspaceState


WORKSPACE_FRAME = 'workspace'
WORLD_FRAME = 'world'
PELVIS_FRAME = 'pelvis'
BUTTON_CENTER = 0
BUTTON_MIMIC = 1

AUTHORITY_JOYSTICK = 'joystick'
AUTHORITY_MIMIC = 'mimic'
AUTHORITY_CENTER = 'center'

_MIMIC_FF_LPF_TAU = 0.12
_MIMIC_FF_DECAY_TAU = 0.25
_MIMIC_FF_LINEAR_DEADBAND = 0.05
_MIMIC_FF_YAW_DEADBAND = 0.08

SENSOR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

STATE_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

REFERENCE_POINT_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
)


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quat(quat):
    x, y, z, w = quat
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def quat_rotate(quat, vector):
    """Rotate a 3D vector by a unit quaternion (x, y, z, w)."""
    axis = np.asarray(quat[:3], dtype=np.float64)
    vector = np.asarray(vector, dtype=np.float64)
    cross = np.cross(axis, vector)
    return vector + 2.0 * (quat[3] * cross + np.cross(axis, cross))


def workspace_to_body(vector, yaw):
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    return np.array([
        cos_yaw * vector[0] + sin_yaw * vector[1],
        -sin_yaw * vector[0] + cos_yaw * vector[1],
    ], dtype=np.float64)


def limit_planar_velocity(velocity, max_reverse_x, max_linear_x, max_linear_y):
    """Scale a body-frame velocity into the axis limits, keeping its direction."""
    limit_x = max_linear_x if velocity[0] >= 0.0 else max_reverse_x
    scale = min(
        1.0,
        limit_x / max(abs(velocity[0]), 1e-12),
        max_linear_y / max(abs(velocity[1]), 1e-12),
    )
    return np.asarray(velocity, dtype=np.float64) * scale


class WorkspaceCmdVelNode(Node):
    def __init__(self):
        super().__init__('workspace_cmd_vel_node')

        self.declare_parameter('rate_hz', 50.0)
        self.declare_parameter('workspace_frame', WORKSPACE_FRAME)
        self.declare_parameter('pelvis_frame', PELVIS_FRAME)
        self.declare_parameter('world_frame', WORLD_FRAME)
        self.declare_parameter('mimic_position_gain', 1.0)
        self.declare_parameter('mimic_kp_linear', 1.5)
        self.declare_parameter('mimic_kd_linear', 0.05)
        self.declare_parameter('mimic_kff_linear', 0.0)
        self.declare_parameter('mimic_kp_yaw', 1.5)
        self.declare_parameter('mimic_kd_yaw', 0.05)
        self.declare_parameter('mimic_kff_yaw', 0.0)
        self.declare_parameter('mimic_position_deadzone', 0.05)
        self.declare_parameter('mimic_yaw_deadzone_deg', 5.0)
        self.declare_parameter('mimic_max_jump', 0.5)
        self.declare_parameter('mimic_jump_window_sec', 0.25)
        self.declare_parameter('mimic_max_lead', 1.0)
        self.declare_parameter('mirror', True)
        self.declare_parameter('human_pose_timeout_sec', 0.5)
        self.declare_parameter('mimic_upper_body', False)
        self.declare_parameter('mimic_neutral_publish_sec', 0.5)
        self.declare_parameter('center_kp_linear', 0.5)
        self.declare_parameter('center_kd_linear', 0.05)
        self.declare_parameter('center_kp_yaw', 1.0)
        self.declare_parameter('center_kd_yaw', 0.05)
        self.declare_parameter('center_position_deadzone', 0.05)
        self.declare_parameter('center_yaw_deadzone_deg', 15.0)
        self.declare_parameter('goal_facing', False)
        self.declare_parameter('max_linear_x', 0.5)
        self.declare_parameter('max_reverse_x', 0.5)
        self.declare_parameter('max_linear_y', 0.5)
        self.declare_parameter('max_angular_z', 1.0)
        self.declare_parameter('workspace_cbf_available', True)
        self.declare_parameter('joy_cmd_timeout_sec', 0.5)
        self.declare_parameter('tf_lookup_timeout_sec', 0.0)
        self.declare_parameter('tf_stale_timeout_sec', 0.5)
        self.declare_parameter('tf_timeout_sec', 0.0)
        self.declare_parameter('orchestrator_required', True)

        self._read_params()
        self._validate_params()

        self._pose_lookup = TfPoseLookup(
            self,
            self._workspace_frame,
            self._pelvis_frame,
            resolve_lookup_timeout_sec(self),
        )
        # The mimic reference lives in the world frame, so a workspace
        # re-capture cannot move it. The shared buffer also transforms
        # /human/pose into that frame.
        self._world_pose_lookup = TfPoseLookup(
            self,
            self._world_frame,
            self._pelvis_frame,
            resolve_lookup_timeout_sec(self),
            buffer=self._pose_lookup.buffer,
        )
        self._mimic = MimicFollower(
            gain=self._mimic_position_gain,
            max_jump=self._mimic_max_jump,
            jump_window=self._mimic_jump_window_sec,
            max_lead=self._mimic_max_lead,
            mirror=self._mirror,
        )

        self._authority = AUTHORITY_JOYSTICK
        self._orchestrator_state = (
            None if self._orchestrator_required else 'control'
        )
        self._buttons_armed = not self._orchestrator_required
        self._last_center_button = False
        self._last_mimic_button = False
        self._latest_joy_cmd = Twist()
        self._last_joy_cmd_time = None
        self._workspace_enabled = False
        self._capture_pending = False
        self._workspace_generation = None
        self._capture_pause = False
        self._await_tf_stamp_ns = None
        self._last_center_xy = None
        self._last_center_yaw = None
        self._last_center_time = None
        # The latest /human/pose as received, in its own frame; it is
        # transformed into the world frame when it is used.
        self._human_position = None
        self._human_quat = None
        self._human_frame = ''
        self._human_pose_time = None
        self._human_pose_stamp = None
        self._mimic_reanchor_due = False
        self._last_mimic_xy = None
        self._last_mimic_yaw = None
        self._last_mimic_time = None
        self._reset_human_ff_history()
        self._neutral_ticks_left = 0
        self._neutral_joint_names = []
        self._neutral_positions = []

        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel', SENSOR_QOS)
        self._authority_pub = self.create_publisher(
            String, '/cmd_vel/authority', STATE_QOS
        )
        self._planar_reference_pub = self.create_publisher(
            PointStamped,
            '/cbf/planar_reference_point',
            REFERENCE_POINT_QOS,
        )
        self.create_subscription(
            Twist, '/cmd_vel_joy', self._joy_cmd_cb, SENSOR_QOS
        )
        self.create_subscription(Joy, '/joy', self._joy_cb, SENSOR_QOS)
        self.create_subscription(
            String,
            '/orchestrator/state',
            self._orchestrator_state_cb,
            STATE_QOS,
        )
        self.create_subscription(
            WorkspaceState,
            '/cbf/workspace_state',
            self._workspace_state_cb,
            STATE_QOS,
        )
        self.create_subscription(
            PoseStamped, '/human/pose', self._human_pose_cb, SENSOR_QOS
        )
        self._upper_body_pub = None
        if self._mimic_upper_body:
            self._neutral_joint_names = list(CONTROLLED_JOINTS)
            self._neutral_positions = [
                float(value) for value in CONTROLLED_JOINT_DEFAULTS
            ]
            self._upper_body_pub = self.create_publisher(
                JointState, '/upper_body_targets_unsafe', SENSOR_QOS
            )
            self.create_subscription(
                JointState,
                '/human/upper_body_targets',
                self._human_targets_cb,
                SENSOR_QOS,
            )
        self.create_timer(1.0 / self._rate_hz, self._tick)
        self._publish_authority()

        self.get_logger().info(
            'Workspace velocity authority ready: joystick default, '
            'buttons[1]=mimic toggle '
            f'({"base and upper body" if self._mimic_upper_body else "base"}'
            f', {"mirrored" if self._mirror else "not mirrored"})'
            ', buttons[0]=center toggle'
        )

    def _read_params(self):
        def value(name):
            return self.get_parameter(name).value
        self._rate_hz = float(value('rate_hz'))
        self._workspace_frame = normalize_frame(
            value('workspace_frame'), WORKSPACE_FRAME
        )
        self._pelvis_frame = normalize_frame(
            value('pelvis_frame'), PELVIS_FRAME
        )
        self._world_frame = normalize_frame(
            value('world_frame'), WORLD_FRAME
        )
        self._mimic_position_gain = float(value('mimic_position_gain'))
        self._mimic_kp_linear = float(value('mimic_kp_linear'))
        self._mimic_kd_linear = float(value('mimic_kd_linear'))
        self._mimic_kff_linear = float(value('mimic_kff_linear'))
        self._mimic_kp_yaw = float(value('mimic_kp_yaw'))
        self._mimic_kd_yaw = float(value('mimic_kd_yaw'))
        self._mimic_kff_yaw = float(value('mimic_kff_yaw'))
        self._mimic_position_deadzone = float(
            value('mimic_position_deadzone')
        )
        self._mimic_yaw_deadzone = math.radians(
            float(value('mimic_yaw_deadzone_deg'))
        )
        self._mimic_max_jump = float(value('mimic_max_jump'))
        self._mimic_jump_window_sec = float(value('mimic_jump_window_sec'))
        self._mimic_max_lead = float(value('mimic_max_lead'))
        self._mirror = bool(value('mirror'))
        self._human_pose_timeout_sec = float(value('human_pose_timeout_sec'))
        self._mimic_upper_body = bool(value('mimic_upper_body'))
        self._mimic_neutral_publish_sec = float(
            value('mimic_neutral_publish_sec')
        )
        self._center_kp_linear = float(value('center_kp_linear'))
        self._center_kd_linear = float(value('center_kd_linear'))
        self._center_kp_yaw = float(value('center_kp_yaw'))
        self._center_kd_yaw = float(value('center_kd_yaw'))
        self._center_position_deadzone = float(
            value('center_position_deadzone')
        )
        self._center_yaw_deadzone = math.radians(
            float(value('center_yaw_deadzone_deg'))
        )
        self._goal_facing = bool(value('goal_facing'))
        self._max_linear_x = float(value('max_linear_x'))
        self._max_reverse_x = float(value('max_reverse_x'))
        self._max_linear_y = float(value('max_linear_y'))
        self._max_angular_z = float(value('max_angular_z'))
        self._workspace_cbf_available = bool(
            value('workspace_cbf_available')
        )
        self._joy_cmd_timeout_sec = float(value('joy_cmd_timeout_sec'))
        self._tf_stale_timeout_sec = float(value('tf_stale_timeout_sec'))
        self._orchestrator_required = bool(value('orchestrator_required'))

    def _validate_params(self):
        positive = {
            'rate_hz': self._rate_hz,
            'mimic_position_gain': self._mimic_position_gain,
            'mimic_max_jump': self._mimic_max_jump,
            'mimic_max_lead': self._mimic_max_lead,
            'human_pose_timeout_sec': self._human_pose_timeout_sec,
            'max_linear_x': self._max_linear_x,
            'max_reverse_x': self._max_reverse_x,
            'max_linear_y': self._max_linear_y,
            'max_angular_z': self._max_angular_z,
        }
        for name, value in positive.items():
            if value <= 0.0:
                raise ValueError(f'{name} must be positive')
        nonnegative = {
            'mimic_jump_window_sec': self._mimic_jump_window_sec,
            'joy_cmd_timeout_sec': self._joy_cmd_timeout_sec,
            'tf_stale_timeout_sec': self._tf_stale_timeout_sec,
            'mimic_kp_linear': self._mimic_kp_linear,
            'mimic_kd_linear': self._mimic_kd_linear,
            'mimic_kff_linear': self._mimic_kff_linear,
            'mimic_kp_yaw': self._mimic_kp_yaw,
            'mimic_kd_yaw': self._mimic_kd_yaw,
            'mimic_kff_yaw': self._mimic_kff_yaw,
            'mimic_position_deadzone': self._mimic_position_deadzone,
            'mimic_yaw_deadzone_deg': self._mimic_yaw_deadzone,
            'mimic_neutral_publish_sec': self._mimic_neutral_publish_sec,
        }
        for name, value in nonnegative.items():
            if value < 0.0:
                raise ValueError(f'{name} must be non-negative')

    def _joy_cmd_cb(self, msg):
        self._latest_joy_cmd = msg
        self._last_joy_cmd_time = self.get_clock().now()

    def _human_pose_cb(self, msg):
        position = msg.pose.position
        orientation = msg.pose.orientation
        quat = np.array([
            orientation.x, orientation.y, orientation.z, orientation.w,
        ], dtype=np.float64)
        point = np.array(
            [position.x, position.y, position.z], dtype=np.float64
        )
        norm = float(np.linalg.norm(quat))
        if not (
            np.all(np.isfinite(point))
            and math.isfinite(norm)
            and norm > 1e-6
        ):
            return
        # The producer repeats its last pose for a while after it loses the
        # human, with the stamp of the skeleton it came from. Only a new
        # stamp is new data.
        stamp = (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))
        if stamp == self._human_pose_stamp:
            return
        self._human_pose_stamp = stamp
        self._human_position = point
        self._human_quat = quat / norm
        self._human_frame = normalize_frame(msg.header.frame_id)
        # Receipt time, not the header stamp: the producer runs on another
        # machine's clock.
        self._human_pose_time = self.get_clock().now()

    def _human_targets_cb(self, msg):
        if self._authority != AUTHORITY_MIMIC:
            return
        if len(msg.position) == 0 or not np.all(np.isfinite(msg.position)):
            return
        if not self._mirror:
            self._upper_body_pub.publish(msg)
            return
        try:
            positions = mirror_joint_targets(msg.name, msg.position)
        except ValueError as exc:
            self.get_logger().warn(
                f'Mimic upper-body targets not forwarded: {exc}',
                throttle_duration_sec=2.0,
            )
            return
        mirrored = JointState()
        mirrored.header = msg.header
        mirrored.name = list(msg.name)
        mirrored.position = positions
        self._upper_body_pub.publish(mirrored)

    def _joy_cb(self, msg):
        center_pressed = self._button_pressed(msg, BUTTON_CENTER)
        mimic_pressed = self._button_pressed(msg, BUTTON_MIMIC)
        center_event = center_pressed and not self._last_center_button
        mimic_event = mimic_pressed and not self._last_mimic_button
        self._last_center_button = center_pressed
        self._last_mimic_button = mimic_pressed

        if not self._control_available():
            return
        if not self._buttons_armed:
            if not center_pressed and not mimic_pressed:
                self._buttons_armed = True
            return

        if mimic_event:
            if self._authority == AUTHORITY_MIMIC:
                self._set_authority(AUTHORITY_JOYSTICK)
                return
            if self._capture_mimic():
                self._set_authority(AUTHORITY_MIMIC)
                return
        if self._authority == AUTHORITY_MIMIC:
            return

        center_eligible = (
            self._workspace_cbf_available
            and self._workspace_enabled
            and not self._capture_pending
        )
        if center_event:
            if self._authority == AUTHORITY_CENTER:
                self._set_authority(AUTHORITY_JOYSTICK)
            elif center_eligible:
                self._set_authority(AUTHORITY_CENTER)

    def _capture_mimic(self):
        human, reason = self._human_pose_in_world()
        if human is None:
            self.get_logger().warn(f'Mimic rejected: {reason}')
            return False
        pose, reason = self._lookup_world_pose()
        if pose is None:
            self.get_logger().warn(f'Mimic rejected: {reason}')
            return False
        # The positions become the two origins. The heading is not captured:
        # the target heading is the human's current one in the world frame.
        if not self._mimic.capture(
            human[0], pose.position[:2], time_sec=self._now_sec()
        ):
            self.get_logger().warn(
                'Mimic rejected: the human and the robot are less than '
                f'{MIN_MIRROR_SEPARATION} m apart, so there is no mirror '
                'plane between them (mirror is on)'
            )
            return False
        self._mimic_reanchor_due = False
        if not self._planar_cbf_on():
            self.get_logger().warn(
                'Mimic on without the workspace CBF: the base stays still '
                + (
                    'and only the upper body is copied'
                    if self._mimic_upper_body
                    else 'and nothing is copied'
                )
                + ' until the workspace is enabled (button 3)'
            )
        return True

    def _planar_cbf_on(self):
        # cmd_vel_cbf_node passes the velocity through until the workspace
        # is enabled, its human barriers included, so mimic moves the base
        # only while this is true.
        return self._workspace_cbf_available and self._workspace_enabled

    def _now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _orchestrator_state_cb(self, msg):
        new_state = str(msg.data)
        if new_state == self._orchestrator_state:
            return
        self._orchestrator_state = new_state
        self._set_authority(AUTHORITY_JOYSTICK)
        self._buttons_armed = False

    def _workspace_state_cb(self, msg):
        generation = int(msg.generation)
        generation_changed = (
            self._workspace_generation is not None
            and generation != self._workspace_generation
        )
        self._workspace_generation = generation
        self._workspace_enabled = bool(msg.enabled)
        self._capture_pending = bool(msg.capture_pending)

        if generation_changed:
            self._reset_center_history()
            self._await_tf_stamp_ns = (
                int(msg.header.stamp.sec) * 1_000_000_000
                + int(msg.header.stamp.nanosec)
            )

        self._capture_pause = self._capture_pending
        if self._capture_pending or self._workspace_enabled:
            return
        if self._authority == AUTHORITY_CENTER:
            self._set_authority(AUTHORITY_JOYSTICK)
        elif self._authority == AUTHORITY_MIMIC:
            self.get_logger().warn(
                'Workspace CBF off during mimic: the base stays still until '
                'it is enabled again',
                throttle_duration_sec=5.0,
            )

    def _set_authority(self, authority):
        if authority == self._authority:
            return
        leaving_mimic = self._authority == AUTHORITY_MIMIC
        self._authority = authority
        self._reset_center_history()
        self._reset_mimic_history()
        if leaving_mimic:
            self._mimic.reset()
            if self._mimic_upper_body:
                self._neutral_ticks_left = math.ceil(
                    self._mimic_neutral_publish_sec * self._rate_hz
                )
        elif authority == AUTHORITY_MIMIC:
            self._neutral_ticks_left = 0
        self._publish_authority()
        self.get_logger().info(f'cmd_vel authority: {authority}')

    def _publish_authority(self):
        pub = getattr(self, '_authority_pub', None)
        if pub is not None:
            pub.publish(String(data=self._authority))

    def _control_available(self):
        return (
            not self._orchestrator_required
            or self._orchestrator_state == 'control'
        )

    def _tick(self):
        self._publish_neutral_upper_body()
        cmd = Twist()
        if not self._control_available():
            self._cmd_pub.publish(cmd)
            return

        if self._authority == AUTHORITY_JOYSTICK:
            cmd = self._fresh_joy_command()
            self._cmd_pub.publish(cmd)
            return

        if self._authority == AUTHORITY_MIMIC:
            self._cmd_pub.publish(self._mimic_command())
            return

        if self._capture_pause:
            self._cmd_pub.publish(cmd)
            return

        pose, reason = self._lookup_pose()
        if pose is None:
            self.get_logger().warn(
                f'Autonomous cmd_vel paused: {reason}',
                throttle_duration_sec=2.0,
            )
            self._cmd_pub.publish(cmd)
            return

        cmd = self._center_command(
            pose.position[:2], yaw_from_quat(pose.quat)
        )
        self._cmd_pub.publish(cmd)

    def _fresh_joy_command(self):
        if self._last_joy_cmd_time is None:
            return Twist()
        age = (
            self.get_clock().now() - self._last_joy_cmd_time
        ).nanoseconds * 1e-9
        if self._joy_cmd_timeout_sec > 0.0 and age > self._joy_cmd_timeout_sec:
            return Twist()
        return self._copy_twist(self._latest_joy_cmd)

    def _human_pose_in_world(self):
        """The fresh human pose as ((xy, yaw), '') in the world frame.

        Returns (None, reason) when there is no fresh pose or it cannot be
        brought into the world frame.
        """
        if self._human_pose_time is None:
            return None, 'no fresh /human/pose'
        age = (
            self.get_clock().now() - self._human_pose_time
        ).nanoseconds * 1e-9
        # A negative age means the node clock went back (simulation restart).
        if age < 0.0 or age > self._human_pose_timeout_sec:
            return None, 'no fresh /human/pose'

        position = self._human_position
        # The heading is the direction the pose's x axis points in.
        heading = quat_rotate(self._human_quat, [1.0, 0.0, 0.0])
        frame = self._human_frame
        if frame and frame != self._world_frame:
            # Looked up now rather than on receipt, with the latest transform
            # and without waiting: on hardware this is the static
            # world -> fusion_world.
            try:
                transform = self._pose_lookup.buffer.lookup_transform(
                    self._world_frame, frame, Time()
                ).transform
            except TransformException as exc:
                return None, (
                    f'no TF {self._world_frame} -> {frame} for /human/pose: '
                    f'{exc}'
                )
            translation = np.array([
                transform.translation.x,
                transform.translation.y,
                transform.translation.z,
            ], dtype=np.float64)
            rotation = np.array([
                transform.rotation.x,
                transform.rotation.y,
                transform.rotation.z,
                transform.rotation.w,
            ], dtype=np.float64)
            norm = float(np.linalg.norm(rotation))
            if not (
                np.all(np.isfinite(translation))
                and math.isfinite(norm)
                and norm > 1e-6
            ):
                return None, (
                    f'TF {self._world_frame} -> {frame} for /human/pose is '
                    'non-finite'
                )
            rotation = rotation / norm
            position = translation + quat_rotate(rotation, position)
            heading = quat_rotate(rotation, heading)
        # Only the horizontal part counts, so a human frame that is tilted
        # against the world still gives a heading.
        if math.hypot(heading[0], heading[1]) < 1e-6:
            return None, '/human/pose heading is vertical in the world frame'
        return (
            position[:2].copy(),
            math.atan2(heading[1], heading[0]),
        ), ''

    def _fresh_tf_pose(self, lookup):
        pose, reason = lookup.lookup()
        if pose is None:
            return None, f'TF {lookup.describe()} unavailable: {reason}'
        values = np.concatenate([pose.position, pose.quat])
        if not np.all(np.isfinite(values)):
            return None, f'TF {lookup.describe()} is non-finite'
        if self._tf_stale_timeout_sec > 0.0:
            age = lookup.age_sec(pose)
            if age is not None and age > self._tf_stale_timeout_sec:
                return None, f'TF {lookup.describe()} stale by {age:.3f}s'
        return pose, ''

    def _lookup_world_pose(self):
        return self._fresh_tf_pose(self._world_pose_lookup)

    def _lookup_pose(self):
        pose, reason = self._fresh_tf_pose(self._pose_lookup)
        if pose is None:
            return None, reason
        if self._await_tf_stamp_ns is not None:
            if (
                pose.stamp.nanoseconds != 0
                and pose.stamp.nanoseconds < self._await_tf_stamp_ns
            ):
                return None, 'waiting for TF from the latest workspace capture'
            self._await_tf_stamp_ns = None
        return pose, ''

    def _mimic_command(self):
        cmd = Twist()
        if not self._planar_cbf_on():
            # Without the workspace nothing keeps the base away from humans,
            # so mimic leaves the base where it is; the upper body is still
            # forwarded. The human keeps moving meanwhile, so the position
            # origins are taken again when the workspace comes on.
            self._mimic_reanchor_due = True
            self._reset_mimic_history()
            return cmd
        human, human_reason = self._human_pose_in_world()
        pose, reason = self._lookup_world_pose()
        if human is None or pose is None:
            self.get_logger().warn(
                'Mimic paused: '
                + (human_reason if human is None else reason),
                throttle_duration_sec=2.0,
            )
            # The human or the robot may have moved while unobserved, so the
            # displacement since the capture is no longer something to catch
            # up on. The heading target needs no such reset: it is absolute.
            self._mimic_reanchor_due = True
            self._reset_mimic_history()
            return cmd

        human_xy, human_yaw = human
        position = pose.position[:2]
        yaw = yaw_from_quat(pose.quat)
        now = self.get_clock().now()
        # Evaluated on every tick, so the jump check sees every sample.
        jumped = self._mimic.jumped(human_xy, now.nanoseconds * 1e-9)
        if self._mimic_reanchor_due or jumped:
            # Positions only: the mirror plane stays as captured and the
            # heading target keeps following the human's world heading.
            self._mimic.reanchor(human_xy, position)
            self._mimic_reanchor_due = False
            self._reset_human_ff_history()
            self.get_logger().info(
                'Mimic re-anchored to the current human and robot positions',
                throttle_duration_sec=1.0,
            )
        elif self._mimic.limit_lead(human_xy, position):
            self.get_logger().info(
                'Mimic target is too far ahead of the robot: lead capped',
                throttle_duration_sec=2.0,
            )
        target_xy, target_yaw = self._mimic.target(human_xy, human_yaw)
        self._publish_planar_reference(target_xy)

        ff_world, ff_yaw = self._mimic_feedforward(human_xy, human_yaw, now)

        velocity_world = np.zeros(2, dtype=np.float64)
        yaw_rate_measured = 0.0
        if self._last_mimic_time is not None:
            dt = (now - self._last_mimic_time).nanoseconds * 1e-9
            if dt > 1e-6:
                velocity_world = (position - self._last_mimic_xy) / dt
                yaw_rate_measured = wrap_angle(
                    yaw - self._last_mimic_yaw
                ) / dt
        self._last_mimic_xy = position.copy()
        self._last_mimic_yaw = yaw
        self._last_mimic_time = now

        position_error = target_xy - position
        desired_world = ff_world.copy()
        if np.linalg.norm(position_error) > self._mimic_position_deadzone:
            desired_world = (
                desired_world
                + self._mimic_kp_linear * position_error
                - self._mimic_kd_linear * velocity_world
            )
        desired_body = limit_planar_velocity(
            workspace_to_body(desired_world, yaw),
            self._max_reverse_x,
            self._max_linear_x,
            self._max_linear_y,
        )
        # Not simply wrapped: near +-180 degrees the follower keeps the turn
        # direction it had, so noise cannot reverse it on every tick.
        yaw_error = self._mimic.yaw_error(target_yaw, yaw)
        desired_yaw_rate = ff_yaw
        if abs(yaw_error) > self._mimic_yaw_deadzone:
            desired_yaw_rate += (
                self._mimic_kp_yaw * yaw_error
                - self._mimic_kd_yaw * yaw_rate_measured
            )

        cmd.linear.x = float(desired_body[0])
        cmd.linear.y = float(desired_body[1])
        cmd.angular.z = float(np.clip(
            desired_yaw_rate, -self._max_angular_z, self._max_angular_z
        ))
        return cmd

    def _mimic_feedforward(self, human_xy, human_yaw, now):
        kff_lin = getattr(self, '_mimic_kff_linear', 0.0)
        kff_yaw = getattr(self, '_mimic_kff_yaw', 0.0)
        if kff_lin <= 0.0 and kff_yaw <= 0.0:
            return np.zeros(2, dtype=np.float64), 0.0

        stamp = self._human_pose_stamp
        if stamp != self._last_ff_human_stamp:
            if self._last_ff_human_time is not None:
                dt = (now - self._last_ff_human_time).nanoseconds * 1e-9
                if 1e-4 < dt <= self._human_pose_timeout_sec:
                    alpha = 1.0 - math.exp(-dt / _MIMIC_FF_LPF_TAU)
                    raw_vel = (human_xy - self._last_ff_human_xy) / dt
                    max_lin = max(
                        self._max_linear_x,
                        self._max_reverse_x,
                        self._max_linear_y,
                    )
                    vel_norm = float(np.linalg.norm(raw_vel))
                    if vel_norm > max_lin:
                        raw_vel = raw_vel * (max_lin / vel_norm)
                    self._human_vel_world = (
                        (1.0 - alpha) * self._human_vel_world + alpha * raw_vel
                    )
                    raw_yaw_rate = np.clip(
                        wrap_angle(human_yaw - self._last_ff_human_yaw) / dt,
                        -self._max_angular_z,
                        self._max_angular_z,
                    )
                    self._human_yaw_rate = (
                        (1.0 - alpha) * self._human_yaw_rate
                        + alpha * float(raw_yaw_rate)
                    )
                else:
                    self._human_vel_world = np.zeros(2, dtype=np.float64)
                    self._human_yaw_rate = 0.0
            self._last_ff_human_stamp = stamp
            self._last_ff_human_time = now
            self._last_ff_human_xy = human_xy.copy()
            self._last_ff_human_yaw = float(human_yaw)

        decay = 1.0
        if self._last_ff_human_time is not None:
            age = (now - self._last_ff_human_time).nanoseconds * 1e-9
            if age > 0.0:
                decay = math.exp(-age / _MIMIC_FF_DECAY_TAU)
        ff_world, ff_yaw = self._mimic.transform_velocity(
            self._human_vel_world * decay, self._human_yaw_rate * decay,
        )
        if np.linalg.norm(ff_world) < _MIMIC_FF_LINEAR_DEADBAND:
            ff_world = np.zeros(2, dtype=np.float64)
        if abs(ff_yaw) < _MIMIC_FF_YAW_DEADBAND:
            ff_yaw = 0.0
        return kff_lin * ff_world, kff_yaw * ff_yaw

    def _center_command(self, position, yaw):
        now = self.get_clock().now()
        velocity_ws = np.zeros(2, dtype=np.float64)
        yaw_rate_measured = 0.0
        if self._last_center_time is not None:
            dt = (now - self._last_center_time).nanoseconds * 1e-9
            if dt > 1e-6:
                velocity_ws = (
                    position - self._last_center_xy
                ) / dt
                yaw_rate_measured = wrap_angle(
                    yaw - self._last_center_yaw
                ) / dt

        position_error = -position
        desired_ws = np.zeros(2, dtype=np.float64)
        if np.linalg.norm(position_error) > self._center_position_deadzone:
            desired_ws = (
                self._center_kp_linear * position_error
                - self._center_kd_linear * velocity_ws
            )
        desired_body = workspace_to_body(desired_ws, yaw)

        if self._goal_facing:
            # Turn toward the centre while walking to it, as far as facing it
            # is faster: not at all while the commanded speed fits the slowest
            # direction's limit, fully once it needs the forward limit. Near
            # the centre, where the bearing gets noisy, the robot therefore
            # stops turning and keeps whatever heading it arrives with.
            yaw_error = wrap_angle(
                math.atan2(position_error[1], position_error[0]) - yaw
            )
            slow_limit = min(self._max_reverse_x, self._max_linear_y)
            turn_weight = 0.0
            if self._max_linear_x > slow_limit:
                turn_weight = float(np.clip(
                    (np.linalg.norm(desired_ws) - slow_limit)
                    / (self._max_linear_x - slow_limit),
                    0.0,
                    1.0,
                ))
        else:
            yaw_error = wrap_angle(-yaw)
            turn_weight = 1.0
        desired_yaw_rate = 0.0
        if abs(yaw_error) > self._center_yaw_deadzone:
            desired_yaw_rate = (
                self._center_kp_yaw * yaw_error
                - self._center_kd_yaw * yaw_rate_measured
            )

        self._last_center_xy = position.copy()
        self._last_center_yaw = yaw
        self._last_center_time = now

        cmd = Twist()
        if self._goal_facing:
            # Scaled as a whole rather than clipped per axis, so the robot
            # keeps walking straight at the centre while it turns and speeds
            # up as it comes to face it.
            desired_body = limit_planar_velocity(
                desired_body,
                self._max_reverse_x,
                self._max_linear_x,
                self._max_linear_y,
            )
        cmd.linear.x = float(np.clip(
            desired_body[0], -self._max_reverse_x, self._max_linear_x
        ))
        cmd.linear.y = float(np.clip(
            desired_body[1], -self._max_linear_y, self._max_linear_y
        ))
        cmd.angular.z = turn_weight * float(np.clip(
            desired_yaw_rate, -self._max_angular_z, self._max_angular_z
        ))
        return cmd

    def _reset_center_history(self):
        self._last_center_xy = None
        self._last_center_yaw = None
        self._last_center_time = None

    def _reset_mimic_history(self):
        self._last_mimic_xy = None
        self._last_mimic_yaw = None
        self._last_mimic_time = None
        self._reset_human_ff_history()

    def _reset_human_ff_history(self):
        self._last_ff_human_stamp = None
        self._last_ff_human_time = None
        self._last_ff_human_xy = None
        self._last_ff_human_yaw = None
        self._human_vel_world = np.zeros(2, dtype=np.float64)
        self._human_yaw_rate = 0.0

    def _publish_neutral_upper_body(self):
        """After mimic ends, hand the upper body back at the default pose."""
        if self._neutral_ticks_left <= 0:
            return
        self._neutral_ticks_left -= 1
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self._neutral_joint_names)
        msg.position = list(self._neutral_positions)
        self._upper_body_pub.publish(msg)

    def _publish_planar_reference(self, target):
        msg = PointStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._world_frame
        msg.point.x = float(target[0])
        msg.point.y = float(target[1])
        msg.point.z = 0.0
        self._planar_reference_pub.publish(msg)

    @staticmethod
    def _copy_twist(source):
        cmd = Twist()
        cmd.linear.x = source.linear.x
        cmd.linear.y = source.linear.y
        cmd.linear.z = source.linear.z
        cmd.angular.x = source.angular.x
        cmd.angular.y = source.angular.y
        cmd.angular.z = source.angular.z
        return cmd

    @staticmethod
    def _button_pressed(msg, index):
        return index < len(msg.buttons) and msg.buttons[index] != 0


def main(args=None):
    rclpy.init(args=args)
    node = WorkspaceCmdVelNode()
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
