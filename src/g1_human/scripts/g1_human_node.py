#!/usr/bin/env python3
"""Human capsule collider publisher.

Uses the same JAX FK as the CBF node to compute capsule endpoints,
applies a configurable world-frame human pelvis pose, and publishes all collision
capsules as a CapsuleArray on /human/colliders.

With publish_skeletons it also publishes the human as a ZED body-tracking
skeleton (zed_msgs/ObjectsStamped, BODY_18) on /human/skeletons, which the
launch files remap to the topic zedx_driver_ros2's human_mapping reads.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Point, Pose2D
from scipy.spatial.transform import Rotation as Rot
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Quaternion, Vector3
from std_msgs.msg import ColorRGBA

from g1_cbf.jax_kinematics import (
    capsule_endpoints_np,
    CONTROLLED_JOINTS, CONTROLLED_JOINT_DEFAULTS,
)
from g1_cbf_msg.msg import Capsule, CapsuleArray
from g1_human.human_body import (
    HUMAN_CAPSULE_NAMES, PELVIS_HEIGHT, STANDING_KNEE_ANGLE, human_capsules,
)
from g1_human.exclusive_publisher import ExclusivePublisher
from g1_human.skeleton import SkeletonMessageBuilder, body18_keypoints_np
from zed_msgs.msg import ObjectsStamped

DEFAULT_HUMAN_X = 0.5
DEFAULT_HUMAN_Y = 0.0
DEFAULT_HUMAN_Z = PELVIS_HEIGHT
DEFAULT_HUMAN_YAW = 0.0
WORLD_FRAME = 'world'

SENSOR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)


class G1HumanNode(Node):
    def __init__(self):
        super().__init__('g1_human_node')

        # Parameters
        self.declare_parameter('human_x', DEFAULT_HUMAN_X)
        self.declare_parameter('human_y', DEFAULT_HUMAN_Y)
        self.declare_parameter('human_z', DEFAULT_HUMAN_Z)
        self.declare_parameter('human_roll', 0.0)
        self.declare_parameter('human_pitch', 0.0)
        self.declare_parameter('human_yaw', DEFAULT_HUMAN_YAW)
        self.declare_parameter('rate', 50.0)
        self.declare_parameter('publish_viz', False)
        self.declare_parameter('collision_geometry', 'capsules')
        self.declare_parameter('sphere_interpolation_level', 0)
        self.declare_parameter('sphere_radius_gain', 1.0)
        self.declare_parameter('human_radius_scale', 1.0)
        # Every simulated human draws on /human/collider_markers, each in a
        # marker namespace of its own.
        self.declare_parameter('marker_namespace', 'human_colliders')
        self._marker_namespace = str(
            self.get_parameter('marker_namespace').value
        )
        self.declare_parameter('publish_skeletons', True)
        # The skeleton's tracking id (Object.label_id) and confidence.
        # human_mapping follows the most confident body.
        self.declare_parameter('human_id', 0)
        self.declare_parameter('skeleton_confidence', 90.0)

        # Joint state: 11 CBF-controlled joints, default MJLab home pose.
        self.q_controlled = CONTROLLED_JOINT_DEFAULTS.copy()
        self.q_des = CONTROLLED_JOINT_DEFAULTS.copy()
        self._human_pose = {
            'x': float(self.get_parameter('human_x').value),
            'y': float(self.get_parameter('human_y').value),
            'z': float(self.get_parameter('human_z').value),
            'roll': float(self.get_parameter('human_roll').value),
            'pitch': float(self.get_parameter('human_pitch').value),
            'yaw': float(self.get_parameter('human_yaw').value),
        }

        # Publishers
        self.capsule_pub = self.create_publisher(
            CapsuleArray, '/human/colliders', SENSOR_QOS,
        )
        self.viz_pub = self.create_publisher(
            MarkerArray, '/human/collider_markers', 10,
        )
        self._skeleton_pub = None
        if self.get_parameter('publish_skeletons').value:
            self._skeleton_builder = SkeletonMessageBuilder(
                [self.get_parameter('human_id').value],
                [self.get_parameter('skeleton_confidence').value],
                WORLD_FRAME,
            )
            body18_keypoints_np(self.q_des)  # compile now, not on a tick
            self._skeleton_pub = ExclusivePublisher(
                self, ObjectsStamped, '/human/skeletons', SENSOR_QOS,
            )

        # Subscriber for human joint commands
        self.create_subscription(
            JointState, '/human/joint_commands',
            self._joint_cmd_cb, SENSOR_QOS,
        )
        self.create_subscription(
            Pose2D, '/human/pose_command',
            self._pose_cmd_cb, 10,
        )

        # Timer
        rate = self.get_parameter('rate').value
        self.create_timer(1.0 / rate, self._tick)

        self.get_logger().info(
            f'g1_human_node ready — publishing world-frame human on '
            f'{self.capsule_pub.topic_name} at {rate:.0f} Hz'
        )

    def _get_world_transform(self):
        """Build rotation + translation from human pelvis to world."""
        tx = self._human_pose['x']
        ty = self._human_pose['y']
        tz = self._human_pose['z']
        roll = self._human_pose['roll']
        pitch = self._human_pose['pitch']
        yaw = self._human_pose['yaw']

        R = Rot.from_euler('xyz', [roll, pitch, yaw]).as_matrix()
        t = np.array([tx, ty, tz])
        return R, t

    def _joint_cmd_cb(self, msg: JointState):
        """Accept joint commands and carry missing controlled joints."""
        name_to_pos = dict(zip(msg.name, msg.position))
        q = self.q_des.copy()
        for i, jname in enumerate(CONTROLLED_JOINTS):
            if jname in name_to_pos:
                q[i] = name_to_pos[jname]
        self.q_des = q

    def _pose_cmd_cb(self, msg: Pose2D):
        """Accept world-frame x/y/yaw commands for the human pelvis."""
        self._human_pose['x'] = float(msg.x)
        self._human_pose['y'] = float(msg.y)
        self._human_pose['yaw'] = float(msg.theta)

    def _tick(self):
        q = self.q_des if self.q_des is not None else CONTROLLED_JOINT_DEFAULTS

        # FK via JAX (returns numpy), then the human's longer thighs and shins
        a_body, b_body, _ = capsule_endpoints_np(q)
        radius_scale = float(self.get_parameter('human_radius_scale').value)
        a_local, b_local, radii, half_lengths = human_capsules(
            a_body, b_body, (STANDING_KNEE_ANGLE, STANDING_KNEE_ANGLE),
            radius_scale,
        )

        R_world, t_world = self._get_world_transform()
        a_all = a_local @ R_world.T + t_world
        b_all = b_local @ R_world.T + t_world

        # Build capsule message + viz data
        capsule_msg = CapsuleArray()
        stamp = self.get_clock().now().to_msg()
        capsule_msg.header.stamp = stamp
        capsule_msg.header.frame_id = WORLD_FRAME

        capsule_data = []
        for name, r, hl, a_world, b_world in zip(
            HUMAN_CAPSULE_NAMES, radii, half_lengths, a_all, b_all,
        ):
            capsule = Capsule()
            capsule.a = Point(x=float(a_world[0]), y=float(a_world[1]), z=float(a_world[2]))
            capsule.b = Point(x=float(b_world[0]), y=float(b_world[1]), z=float(b_world[2]))
            capsule.radius = float(r)
            capsule.name = name
            capsule_msg.capsules.append(capsule)
            capsule_data.append((name, float(r), float(hl), a_world, b_world))

        self.capsule_pub.publish(capsule_msg)

        if self._skeleton_pub is not None and self._skeleton_pub.active:
            keypoints = body18_keypoints_np(q, radius_scale=radius_scale)
            self._skeleton_pub.publish(self._skeleton_builder.build(
                stamp, keypoints @ R_world.T + t_world, t_world,
            ))

        if self.get_parameter('publish_viz').value:
            geom = self.get_parameter('collision_geometry').value
            if geom == 'spheres':
                viz_msg = self._viz_spheres(stamp, capsule_data)
            elif geom == 'boxes':
                viz_msg = self._viz_boxes(stamp, capsule_data)
            else:
                viz_msg = self._viz_capsules(stamp, capsule_data)
            self.viz_pub.publish(viz_msg)

    _COLOR = (0.9, 0.5, 0.1, 0.3)  # orange for human

    def _viz_capsules(self, stamp, capsule_data):
        msg = MarkerArray()
        mid = 0
        for name, radius, half_length, a_world, b_world in capsule_data:
            diam = 2.0 * radius
            seg_half = max(0.0, half_length - radius)
            shaft_len = 2.0 * seg_half
            center = (a_world + b_world) / 2.0
            quat = self._axis_to_quat(a_world, b_world)

            msg.markers.append(self._make_marker(
                stamp, mid, Marker.CYLINDER, center, quat,
                diam, diam, shaft_len,
            ))
            mid += 1
            for endpoint in (a_world, b_world):
                msg.markers.append(self._make_marker(
                    stamp, mid, Marker.SPHERE, endpoint,
                    [0, 0, 0, 1], diam, diam, diam,
                ))
                mid += 1

        self._cleanup_stale(stamp, msg, mid)
        return msg

    def _axis_to_quat(self, a_world, b_world):
        axis = a_world - b_world
        length = np.linalg.norm(axis)
        if length > 1e-6:
            z_ax = axis / length
            up = np.array([0.0, 0.0, 1.0])
            if abs(np.dot(z_ax, up)) > 0.999:
                up = np.array([1.0, 0.0, 0.0])
            x_ax = np.cross(up, z_ax)
            x_ax /= np.linalg.norm(x_ax)
            y_ax = np.cross(z_ax, x_ax)
            R_viz = np.column_stack([x_ax, y_ax, z_ax])
        else:
            R_viz = np.eye(3)
        return Rot.from_matrix(R_viz).as_quat()

    def _make_marker(self, stamp, mid, marker_type, center, quat, sx, sy, sz):
        m = Marker()
        m.header.frame_id = WORLD_FRAME
        m.header.stamp = stamp
        m.ns = self._marker_namespace
        m.id = mid
        m.type = marker_type
        m.action = Marker.ADD
        m.pose.position = Point(
            x=float(center[0]), y=float(center[1]), z=float(center[2]),
        )
        m.pose.orientation = Quaternion(
            x=float(quat[0]), y=float(quat[1]),
            z=float(quat[2]), w=float(quat[3]),
        )
        m.scale = Vector3(x=float(sx), y=float(sy), z=float(sz))
        r, g, b, a = self._COLOR
        m.color = ColorRGBA(r=r, g=g, b=b, a=a)
        return m

    def _cleanup_stale(self, stamp, msg, mid):
        prev = getattr(self, '_prev_n_markers', 0)
        for j in range(mid, prev):
            m = Marker()
            m.header.frame_id = WORLD_FRAME
            m.header.stamp = stamp
            m.ns = self._marker_namespace
            m.id = j
            m.action = Marker.DELETE
            msg.markers.append(m)
        self._prev_n_markers = mid

    def _viz_boxes(self, stamp, capsule_data):
        msg = MarkerArray()
        mid = 0
        for name, radius, half_length, a_world, b_world in capsule_data:
            center = (a_world + b_world) / 2.0
            quat = self._axis_to_quat(a_world, b_world)
            msg.markers.append(self._make_marker(
                stamp, mid, Marker.CUBE, center, quat,
                2.0 * radius, 2.0 * radius, 2.0 * half_length,
            ))
            mid += 1
        self._cleanup_stale(stamp, msg, mid)
        return msg

    def _viz_spheres(self, stamp, capsule_data):
        interp = self.get_parameter('sphere_interpolation_level').value
        rg = self.get_parameter('sphere_radius_gain').value
        msg = MarkerArray()
        mid = 0
        identity_quat = [0.0, 0.0, 0.0, 1.0]

        for name, radius, half_length, a_world, b_world in capsule_data:
            L = 2.0 * half_length  # full capsule length, not segment
            n_base = max(1, round(L / (2.0 * radius)))
            n_total = n_base + max(0, n_base - 1) * interp
            diam = 2.0 * radius * rg

            if n_total == 1:
                t_values = [0.5]
            else:
                t_values = np.linspace(0.0, 1.0, n_total)

            for t in t_values:
                c = (1.0 - t) * b_world + t * a_world
                msg.markers.append(self._make_marker(
                    stamp, mid, Marker.SPHERE, c,
                    identity_quat, diam, diam, diam,
                ))
                mid += 1

        self._cleanup_stale(stamp, msg, mid)
        return msg


def main(args=None):
    rclpy.init(args=args)
    node = G1HumanNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
