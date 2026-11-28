
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
OpenArmX V10 - MoveIt + Closed-loop MoveIt Servo CSV Player

PURPOSE
-------
1. Load original 1_robot.csv.
2. Read TCP pose from world -> openarmx_left_hand_tcp.
3. Wait for TF callbacks before lookup.
4. Plan each CSV waypoint using MoveIt Cartesian planning.
5. Execute MoveIt trajectory sequentially when --execute is enabled.
6. Correct TCP pose using MoveIt Servo after MoveIt execution.
7. Verify every waypoint.

TARGET TOLERANCE
----------------
Position: <= 5 mm
Orientation: <= 3 degrees

DEFAULT
-------
DRY RUN. No physical motion.
"""

import os
import csv
import math
import time
import argparse
import traceback

from collections import OrderedDict

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.action import ActionClient

import tf2_ros

from geometry_msgs.msg import PoseStamped, TwistStamped, Point
from visualization_msgs.msg import Marker, MarkerArray
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Int8
from std_srvs.srv import Trigger

from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.srv import GetCartesianPath


# ============================================================
# Math utilities
# ============================================================

def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def quaternion_normalize(q):
    norm = math.sqrt(sum(v * v for v in q))

    if norm < 1e-12:
        raise ValueError("Invalid quaternion")

    return tuple(v / norm for v in q)


def quaternion_conjugate(q):
    return (-q[0], -q[1], -q[2], q[3])


def quaternion_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b

    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz
    )


def quaternion_error(target, actual):
    target = quaternion_normalize(target)
    actual = quaternion_normalize(actual)

    error = quaternion_multiply(
        target,
        quaternion_conjugate(actual)
    )

    if error[3] < 0.0:
        error = tuple(-v for v in error)

    return error


def quaternion_to_rotation_vector(q):
    q = quaternion_normalize(q)

    x, y, z, w = q
    w = clamp(w, -1.0, 1.0)

    angle = 2.0 * math.acos(w)
    s = math.sqrt(max(0.0, 1.0 - w * w))

    if s < 1e-8:
        return (2.0 * x, 2.0 * y, 2.0 * z)

    return (
        angle * x / s,
        angle * y / s,
        angle * z / s
    )


def rotate_vector_inverse(q, vector):
    """Rotate a world-frame vector into the command frame."""
    q = quaternion_normalize(q)

    vector_q = (
        vector[0],
        vector[1],
        vector[2],
        0.0
    )

    result = quaternion_multiply(
        quaternion_multiply(
            quaternion_conjugate(q),
            vector_q
        ),
        q
    )

    return result[:3]


def pose_errors(target, actual):
    dx = target[0] - actual[0]
    dy = target[1] - actual[1]
    dz = target[2] - actual[2]

    position_error = math.sqrt(
        dx * dx + dy * dy + dz * dz
    )

    q_error = quaternion_error(
        target[3:7],
        actual[3:7]
    )

    rotation_vector = quaternion_to_rotation_vector(
        q_error
    )

    orientation_error = math.sqrt(
        sum(v * v for v in rotation_vector)
    )

    return (
        position_error,
        orientation_error,
        (dx, dy, dz),
        rotation_vector
    )


# ============================================================
# Main ROS node
# ============================================================

class OpenArmXCSVCircle(Node):

    def __init__(self, execute=False):

        super().__init__("openarmx_csv_servo_player")

        # Robot configuration
        self.base_frame = "world"
        self.tcp_link = "openarmx_left_hand_tcp"
        self.command_frame = "openarmx_body_link0"
        self.group_name = "left_arm"

        self.joint_names = [
            f"openarmx_left_joint{i}"
            for i in range(1, 8)
        ]

        self.csv_path = os.path.expanduser(
            os.environ.get(
                "OPENARMX_CSV",
                "~/openarmx_ws/src/openarmx-painting-robot/"
                "scene/scripts/1_robot.csv"
            )
        )

        self.execute_enabled = execute

        # TF
        self.tf_wait_timeout = 15.0
        self.tf_poll_period = 0.02

        self.tf_buffer = tf2_ros.Buffer(
            cache_time=Duration(seconds=10.0)
        )

        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer,
            self
        )

        # Accuracy
        self.position_tolerance = 0.005
        self.orientation_tolerance = math.radians(3.0)

        # Cartesian planning
        self.cartesian_max_step = 0.0025
        self.cartesian_min_fraction = 0.999
        # Fast drawing: request full MoveIt velocity and acceleration scaling.
        # Actual speed remains
        # bounded by the robot/controller limits and collision checking.
        self.cartesian_velocity_scale = 1.00
        self.cartesian_acceleration_scale = 1.00

        # Lightly smooth interior samples to reduce small direction changes.
        # Endpoints are preserved and position correction is capped at 2 mm.
        self.path_smoothing_strength = 0.50
        self.path_smoothing_max_offset = 0.004
        self.max_csv_jump = 0.50

        # Servo endpoint correction.
        # Higher update rate and speed caps reduce correction latency.
        # The proportional correction law and endpoint-only workflow remain unchanged.
        self.servo_rate = 50.0
        self.servo_linear_gain = 0.8
        self.servo_angular_gain = 0.8
        self.max_linear_speed = 0.015
        self.max_angular_speed = 0.08
        self.max_correction_time = 15.0

        # Feedback freshness
        self.max_feedback_age = 0.5

        # Joint limits (rad)
        self.joint_limits = {
            self.joint_names[0]: (-1.25, 3.00),
            self.joint_names[1]: (-1.70, 1.70),
            self.joint_names[2]: (-1.57, 1.57),
            self.joint_names[3]: (0.00, 1.80),
            self.joint_names[4]: (-1.50, 1.50),
            self.joint_names[5]: (-0.75, 0.75),
            self.joint_names[6]: (-1.40, 1.40),
        }

        self.joint_limit_margin = 0.02

        # ROS state
        self.joint_state = None
        self.joint_state_received_at = None

        self.servo_status = None
        self.servo_status_received_at = None

        # Subscribers
        self.joint_sub = self.create_subscription(
            JointState,
            "/joint_states",
            self.joint_state_callback,
            20
        )

        self.servo_status_sub = self.create_subscription(
            Int8,
            "/servo_node/status",
            self.servo_status_callback,
            20
        )

        # Servo publisher
        self.servo_pub = self.create_publisher(
            TwistStamped,
            "/servo_node/delta_twist_cmds",
            10
        )

        # RViz path visualization. TRANSIENT_LOCAL retains the latest
        # marker arrays so RViz can subscribe after playback starts.
        path_qos = QoSProfile(depth=1)
        path_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL

        self.target_path_pub = self.create_publisher(
            MarkerArray,
            "/openarmx/target_path_markers",
            path_qos
        )
        self.actual_path_pub = self.create_publisher(
            MarkerArray,
            "/openarmx/actual_path_markers",
            path_qos
        )

        self.actual_path_recording = False
        self.actual_path_min_spacing = 0.0001  # 0.1 mm
        self.actual_path_max_points = 20000
        self.actual_path_marker = Marker()
        self.actual_path_marker.header.frame_id = self.base_frame
        self.actual_path_marker.ns = "actual_tcp_path"
        self.actual_path_marker.id = 0
        self.actual_path_marker.type = Marker.LINE_STRIP
        self.actual_path_marker.action = Marker.ADD
        self.actual_path_marker.scale.x = 0.003
        self.actual_path_marker.color.r = 1.0
        self.actual_path_marker.color.g = 0.10
        self.actual_path_marker.color.b = 0.10
        self.actual_path_marker.color.a = 1.0
        self.actual_path_timer = self.create_timer(
            0.02, self.update_actual_path  # sample at 50 Hz
        )

        # Services
        self.cartesian_client = self.create_client(
            GetCartesianPath,
            "/compute_cartesian_path"
        )

        self.start_servo_client = self.create_client(
            Trigger,
            "/servo_node/start_servo"
        )

        self.stop_servo_client = self.create_client(
            Trigger,
            "/servo_node/stop_servo"
        )

        # Action
        self.execute_client = ActionClient(
            self,
            ExecuteTrajectory,
            "/execute_trajectory"
        )

        self.get_logger().info(
            "OpenArmX CSV Servo Player initialized"
        )

        self.get_logger().info(
            f"Execution enabled: {self.execute_enabled}"
        )

    # ========================================================
    # ROS callbacks
    # ========================================================

    def joint_state_callback(self, msg):
        self.joint_state = msg
        self.joint_state_received_at = time.monotonic()

    def servo_status_callback(self, msg):
        self.servo_status = int(msg.data)
        self.servo_status_received_at = time.monotonic()

    # ========================================================
    # RViz target and measured TCP paths
    # ========================================================

    def publish_target_paths(self, groups):
        """Publish each CSV group as its own RViz line strip."""
        marker_array = MarkerArray()
        stamp = self.get_clock().now().to_msg()

        # Remove markers left by a previous run before drawing this run.
        clear_marker = Marker()
        clear_marker.header.frame_id = self.base_frame
        clear_marker.header.stamp = stamp
        clear_marker.action = Marker.DELETEALL
        marker_array.markers.append(clear_marker)

        for marker_id, (group_id, waypoints) in enumerate(groups.items()):
            marker = Marker()
            marker.header.frame_id = self.base_frame
            marker.header.stamp = stamp
            marker.ns = "csv_target_path"
            marker.id = marker_id
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.003
            marker.color.r = 0.10
            marker.color.g = 1.0
            marker.color.b = 0.10
            marker.color.a = 1.0

            for waypoint in waypoints:
                pose = waypoint["pose"]
                point = Point()
                point.x, point.y, point.z = pose[0], pose[1], pose[2]
                marker.points.append(point)

            # LINE_STRIP needs at least two points to be visible.
            if len(marker.points) == 1:
                marker.points.append(marker.points[0])

            marker_array.markers.append(marker)

        self.target_path_pub.publish(marker_array)
        self.get_logger().info(
            f"RViz target path published: {len(marker_array.markers)} "
            f"separate CSV groups on /openarmx/target_path_markers "
            f"(frame={self.base_frame})"
        )

    def start_actual_path_recording(self, initial_pose):
        """Begin a fresh measured TCP path using the current TF pose."""
        self.actual_path_marker.points = []
        self.actual_path_marker.header.stamp = self.get_clock().now().to_msg()
        self.actual_path_recording = True

        # Clear the previous run's red trace, then publish this run's start.
        clear_marker = Marker()
        clear_marker.header.frame_id = self.base_frame
        clear_marker.header.stamp = self.actual_path_marker.header.stamp
        clear_marker.action = Marker.DELETEALL

        point = Point()
        point.x, point.y, point.z = initial_pose[0:3]
        self.actual_path_marker.points.append(point)
        self.actual_path_pub.publish(
            MarkerArray(markers=[clear_marker, self.actual_path_marker])
        )
        self.get_logger().info(
            "RViz measured TCP path recording started: "
            "/openarmx/actual_path_markers (50 Hz TF sampling)"
        )

    def update_actual_path(self):
        """Sample world->TCP TF while MoveIt or Servo is executing."""
        if not self.actual_path_recording:
            return

        try:
            if not self.tf_buffer.can_transform(
                self.base_frame, self.tcp_link, Time()
            ):
                return

            transform = self.tf_buffer.lookup_transform(
                self.base_frame, self.tcp_link, Time()
            )
            p = transform.transform.translation
            values = (p.x, p.y, p.z)
            if not all(math.isfinite(v) for v in values):
                return

            if self.actual_path_marker.points:
                last = self.actual_path_marker.points[-1]
                distance = math.sqrt(
                    (p.x - last.x) ** 2
                    + (p.y - last.y) ** 2
                    + (p.z - last.z) ** 2
                )
                if distance < self.actual_path_min_spacing:
                    return

            point = Point()
            point.x, point.y, point.z = values
            self.actual_path_marker.points.append(point)
            if len(self.actual_path_marker.points) > self.actual_path_max_points:
                self.actual_path_marker.points = (
                    self.actual_path_marker.points[-self.actual_path_max_points:]
                )

            self.actual_path_marker.header.stamp = (
                self.get_clock().now().to_msg()
            )
            self.actual_path_pub.publish(
                MarkerArray(markers=[self.actual_path_marker])
            )

        except Exception as exc:
            self.get_logger().debug(
                f"Actual TCP path sampling skipped: {exc}"
            )

    # ========================================================
    # ROS spinning
    # ========================================================

    def spin_wait(self, duration):
        end_time = time.monotonic() + duration

        while rclpy.ok() and time.monotonic() < end_time:
            rclpy.spin_once(
                self,
                timeout_sec=min(
                    0.02,
                    max(0.0, end_time - time.monotonic())
                )
            )

    def wait_future(self, future, timeout, description):
        start = time.monotonic()

        while rclpy.ok() and not future.done():
            if time.monotonic() - start > timeout:
                raise RuntimeError(
                    f"Timeout waiting for {description}"
                )

            rclpy.spin_once(self, timeout_sec=0.02)

        if not future.done():
            raise RuntimeError(
                f"ROS shutdown while waiting for {description}"
            )

        return future.result()

    # ========================================================
    # TF
    # ========================================================

    def wait_for_tf(self, timeout=None):
        if timeout is None:
            timeout = self.tf_wait_timeout

        self.get_logger().info(
            f"Waiting for TF: {self.base_frame} -> {self.tcp_link}"
        )

        start = time.monotonic()

        while rclpy.ok():
            try:
                if self.tf_buffer.can_transform(
                    self.base_frame,
                    self.tcp_link,
                    Time()
                ):
                    self.get_logger().info("TCP TF is available")
                    return True

            except Exception as exc:
                self.get_logger().debug(str(exc))

            if time.monotonic() - start > timeout:
                raise RuntimeError(
                    f"Timed out waiting for TF: "
                    f"{self.base_frame} -> {self.tcp_link}"
                )

            self.spin_wait(self.tf_poll_period)

        raise RuntimeError("ROS shutdown while waiting for TF")

    def get_tcp_pose(self, timeout=None):
        if timeout is None:
            timeout = self.tf_wait_timeout

        start = time.monotonic()

        while rclpy.ok():
            try:
                if self.tf_buffer.can_transform(
                    self.base_frame,
                    self.tcp_link,
                    Time()
                ):
                    transform = self.tf_buffer.lookup_transform(
                        self.base_frame,
                        self.tcp_link,
                        Time()
                    )

                    p = transform.transform.translation
                    q = transform.transform.rotation

                    pose = (
                        p.x, p.y, p.z,
                        q.x, q.y, q.z, q.w
                    )

                    if not all(math.isfinite(v) for v in pose):
                        raise RuntimeError("Invalid TCP transform")

                    return pose

            except Exception as exc:
                self.get_logger().debug(
                    f"Waiting for TCP TF: {exc}"
                )

            if time.monotonic() - start > timeout:
                raise RuntimeError(
                    f"TCP TF lookup timeout: "
                    f"{self.base_frame} -> {self.tcp_link}"
                )

            self.spin_wait(self.tf_poll_period)

        raise RuntimeError("ROS shutdown during TCP TF lookup")

    def get_command_frame_orientation(self):
        start = time.monotonic()

        while rclpy.ok():
            try:
                if self.tf_buffer.can_transform(
                    self.base_frame,
                    self.command_frame,
                    Time()
                ):
                    transform = self.tf_buffer.lookup_transform(
                        self.base_frame,
                        self.command_frame,
                        Time()
                    )

                    q = transform.transform.rotation

                    return quaternion_normalize(
                        (q.x, q.y, q.z, q.w)
                    )

            except Exception as exc:
                self.get_logger().debug(str(exc))

            if time.monotonic() - start > self.tf_wait_timeout:
                raise RuntimeError(
                    f"Command frame TF unavailable: "
                    f"{self.command_frame}"
                )

            self.spin_wait(self.tf_poll_period)

        raise RuntimeError(
            "ROS shutdown while waiting for command frame"
        )

    # ========================================================
    # Joint feedback
    # ========================================================

    def wait_for_joint_state(self, timeout=10.0):
        start = time.monotonic()

        while rclpy.ok():
            if self.joint_state is not None:
                if self.joint_state_received_at is not None:
                    age = (
                        time.monotonic()
                        - self.joint_state_received_at
                    )
                    if age <= self.max_feedback_age:
                        return self.check_joint_state()

            if time.monotonic() - start > timeout:
                raise RuntimeError(
                    "Timed out waiting for fresh joint states"
                )

            self.spin_wait(0.02)

        raise RuntimeError(
            "ROS shutdown while waiting for joint states"
        )

    def check_joint_state(self):
        if self.joint_state is None:
            raise RuntimeError("No joint states received")

        age = (
            time.monotonic()
            - self.joint_state_received_at
        )

        if age > self.max_feedback_age:
            raise RuntimeError(
                f"Stale joint states: {age:.3f}s"
            )

        positions = dict(
            zip(
                self.joint_state.name,
                self.joint_state.position
            )
        )

        missing = [
            name for name in self.joint_names
            if name not in positions
        ]

        if missing:
            raise RuntimeError(
                f"Missing joints: {missing}"
            )

        for name in self.joint_names:
            if not math.isfinite(positions[name]):
                raise RuntimeError(
                    f"Invalid joint position: {name}"
                )

        return positions

    # ========================================================
    # Trajectory diagnostics
    # ========================================================

    def validate_trajectory(self, robot_trajectory):
        trajectory = robot_trajectory.joint_trajectory
        names = list(trajectory.joint_names)

        if names != self.joint_names:
            raise RuntimeError(
                "Unexpected trajectory joint names.\n"
                f"Expected: {self.joint_names}\n"
                f"Received: {names}"
            )

        if not trajectory.points:
            raise RuntimeError("Empty trajectory")

        previous_time = -1.0

        joint_min = {
            name: float("inf")
            for name in self.joint_names
        }

        joint_max = {
            name: float("-inf")
            for name in self.joint_names
        }

        for index, point in enumerate(trajectory.points):
            if len(point.positions) != len(self.joint_names):
                raise RuntimeError(
                    f"Invalid joint count at point {index}"
                )

            seconds = (
                point.time_from_start.sec
                + point.time_from_start.nanosec / 1e9
            )

            if seconds <= previous_time:
                raise RuntimeError(
                    "Trajectory time is not strictly increasing"
                )

            previous_time = seconds

            for name, position in zip(names, point.positions):
                if not math.isfinite(position):
                    raise RuntimeError(
                        f"Invalid position: {name}, point={index}"
                    )

                joint_min[name] = min(
                    joint_min[name],
                    position
                )

                joint_max[name] = max(
                    joint_max[name],
                    position
                )

        self.get_logger().info(
            "========== TRAJECTORY JOINT DIAGNOSTICS =========="
        )

        for name in self.joint_names:
            low, high = self.joint_limits[name]

            safe_low = low + self.joint_limit_margin
            safe_high = high - self.joint_limit_margin

            minimum = joint_min[name]
            maximum = joint_max[name]

            warning = (
                minimum < safe_low
                or maximum > safe_high
            )

            status = (
                "SAFETY MARGIN WARNING"
                if warning
                else "WITHIN SAFETY MARGIN"
            )

            self.get_logger().info(
                f"{name}: "
                f"min={minimum:.5f}, "
                f"max={maximum:.5f}, "
                f"physical=[{low:.5f}, {high:.5f}], "
                f"safe=[{safe_low:.5f}, {safe_high:.5f}], "
                f"status={status}"
            )

        self.get_logger().info(
            f"Trajectory points: {len(trajectory.points)}"
        )

        self.get_logger().info(
            f"Trajectory duration: {previous_time:.3f} sec"
        )

        self.get_logger().info(
            "=================================================="
        )

        # Diagnostic only. This method does NOT approve
        # a trajectory for physical execution.

    # ========================================================
    # CSV
    # ========================================================

    def load_csv(self):
        if not os.path.isfile(self.csv_path):
            raise FileNotFoundError(
                f"CSV file not found: {self.csv_path}"
            )

        groups = OrderedDict()

        required = [
            "t", "x", "y", "z",
            "qx", "qy", "qz", "qw",
            "group_id"
        ]

        with open(
            self.csv_path,
            "r",
            newline=""
        ) as file:
            reader = csv.DictReader(file)

            if reader.fieldnames is None:
                raise RuntimeError("CSV header missing")

            missing = [
                key for key in required
                if key not in reader.fieldnames
            ]

            if missing:
                raise RuntimeError(
                    f"CSV missing columns: {missing}"
                )

            previous_position = None

            for line_number, row in enumerate(reader, start=2):
                try:
                    x = float(row["x"])
                    y = float(row["y"])
                    z = float(row["z"])

                    q = quaternion_normalize((
                        float(row["qx"]),
                        float(row["qy"]),
                        float(row["qz"]),
                        float(row["qw"])
                    ))

                    timestamp = float(row["t"])
                    group_id = str(row["group_id"])

                except Exception as exc:
                    raise RuntimeError(
                        f"CSV line {line_number}: {exc}"
                    )

                pose = (
                    x, y, z,
                    q[0], q[1], q[2], q[3]
                )

                if not all(math.isfinite(v) for v in pose):
                    raise RuntimeError(
                        f"Invalid pose at line {line_number}"
                    )

                if previous_position is not None:
                    distance = math.sqrt(
                        sum(
                            (pose[i] - previous_position[i]) ** 2
                            for i in range(3)
                        )
                    )

                    if distance > self.max_csv_jump:
                        raise RuntimeError(
                            f"CSV jump at line {line_number}: "
                            f"{distance:.3f}m"
                        )

                groups.setdefault(group_id, []).append({
                    "t": timestamp,
                    "pose": pose,
                    "line": line_number
                })

                previous_position = pose[:3]

        if not groups:
            raise RuntimeError("No CSV waypoints found")

        total = sum(len(points) for points in groups.values())

        self.get_logger().info(
            f"CSV loaded: {total} waypoints, "
            f"{len(groups)} groups"
        )

        return groups

    # ========================================================
    # Pose conversion
    # ========================================================

    def pose_to_msg(self, pose):
        msg = PoseStamped()

        msg.header.frame_id = self.base_frame
        msg.header.stamp = self.get_clock().now().to_msg()

        msg.pose.position.x = pose[0]
        msg.pose.position.y = pose[1]
        msg.pose.position.z = pose[2]

        msg.pose.orientation.x = pose[3]
        msg.pose.orientation.y = pose[4]
        msg.pose.orientation.z = pose[5]
        msg.pose.orientation.w = pose[6]

        return msg

    # ========================================================
    # Cartesian path smoothing
    # ========================================================

    def smooth_group_waypoints(self, waypoints, group_id):
        """
        Apply a small, bounded moving-average correction to interior
        samples. The first/last two samples remain untouched so stroke
        entry/exit geometry is preserved.
        """
        if len(waypoints) < 5 or self.path_smoothing_strength <= 0.0:
            return waypoints

        weights = (1.0, 2.0, 3.0, 2.0, 1.0)
        weight_sum = sum(weights)
        smoothed = list(waypoints)
        max_applied_offset = 0.0
        changed = 0

        for index in range(2, len(waypoints) - 2):
            source = waypoints[index]
            neighbors = waypoints[index - 2:index + 3]

            average_position = [
                sum(weights[k] * neighbors[k]["pose"][axis]
                    for k in range(5)) / weight_sum
                for axis in range(3)
            ]

            original_position = source["pose"][:3]
            delta = [
                average_position[axis] - original_position[axis]
                for axis in range(3)
            ]
            offset = math.sqrt(sum(value * value for value in delta))

            if offset > self.path_smoothing_max_offset:
                scale = self.path_smoothing_max_offset / offset
                delta = [value * scale for value in delta]
                offset = self.path_smoothing_max_offset

            alpha = self.path_smoothing_strength
            new_position = tuple(
                original_position[axis] + alpha * delta[axis]
                for axis in range(3)
            )

            # Quaternion weighted average. Align signs to the center
            # quaternion because q and -q represent the same rotation.
            center_q = source["pose"][3:7]
            q_sum = [0.0, 0.0, 0.0, 0.0]

            for k, neighbor in enumerate(neighbors):
                q = neighbor["pose"][3:7]
                if sum(center_q[j] * q[j] for j in range(4)) < 0.0:
                    q = tuple(-value for value in q)
                for j in range(4):
                    q_sum[j] += weights[k] * q[j]

            average_q = quaternion_normalize(tuple(q_sum))
            if sum(center_q[j] * average_q[j] for j in range(4)) < 0.0:
                average_q = tuple(-value for value in average_q)

            dot = clamp(
                abs(sum(center_q[j] * average_q[j] for j in range(4))),
                -1.0,
                1.0
            )
            angular_difference = 2.0 * math.acos(dot)
            max_orientation_blend = math.radians(1.0)
            q_alpha = alpha
            if angular_difference > 1e-9:
                q_alpha = min(
                    alpha,
                    max_orientation_blend / angular_difference
                )

            blended_q = quaternion_normalize(tuple(
                (1.0 - q_alpha) * center_q[j]
                + q_alpha * average_q[j]
                for j in range(4)
            ))

            new_pose = new_position + blended_q
            smoothed[index] = dict(source, pose=new_pose)

            if offset > 1e-9:
                changed += 1
                max_applied_offset = max(
                    max_applied_offset,
                    alpha * offset
                )

        self.get_logger().info(
            f"Group {group_id} path smoothing: "
            f"{changed} interior samples, "
            f"max position adjustment={max_applied_offset * 1000:.2f} mm"
        )
        return smoothed

    # ========================================================
    # Cartesian planning
    # ========================================================

    def plan_cartesian_group(self, waypoints, group_id):
        if not waypoints:
            raise RuntimeError(
                f"Group {group_id} contains no waypoints"
            )

        if not self.cartesian_client.wait_for_service(
            timeout_sec=10.0
        ):
            raise RuntimeError(
                "/compute_cartesian_path unavailable"
            )

        request = GetCartesianPath.Request()

        request.header.frame_id = self.base_frame
        request.header.stamp = self.get_clock().now().to_msg()

        request.start_state.is_diff = True
        request.group_name = self.group_name
        request.link_name = self.tcp_link

        request.max_step = self.cartesian_max_step
        request.jump_threshold = 0.0
        request.avoid_collisions = True
        request.max_velocity_scaling_factor = (
            self.cartesian_velocity_scale
        )
        request.max_acceleration_scaling_factor = (
            self.cartesian_acceleration_scale
        )

        # Plan the complete stroke in one Cartesian request.
        # This avoids stopping/restarting at every CSV waypoint.
        request.waypoints = [
            self.pose_to_msg(waypoint["pose"]).pose
            for waypoint in waypoints
        ]

        self.get_logger().info(
            f"Planning continuous group {group_id}: "
            f"{len(waypoints)} waypoints, "
            f"velocity_scale={self.cartesian_velocity_scale:.2f}, "
            f"acceleration_scale={self.cartesian_acceleration_scale:.2f}"
        )

        future = self.cartesian_client.call_async(request)

        response = self.wait_future(
            future,
            60.0,
            f"Cartesian planning for group {group_id}"
        )

        if response is None:
            raise RuntimeError(
                "No Cartesian planning response"
            )

        if response.error_code.val != 1:
            raise RuntimeError(
                "Cartesian planning failed: "
                f"{response.error_code.val}"
            )

        fraction = float(response.fraction)

        self.get_logger().info(
            f"Group {group_id} Cartesian fraction: {fraction:.4f}"
        )

        if fraction < self.cartesian_min_fraction:
            raise RuntimeError(
                f"Group {group_id} path incomplete: {fraction:.4f}"
            )

        trajectory = response.solution
        self.validate_trajectory(trajectory)

        return trajectory

    # ========================================================
    # MoveIt execution
    # ========================================================

    def execute_moveit_trajectory(self, trajectory):
        if not self.execute_enabled:
            self.get_logger().warning(
                "DRY RUN: MoveIt execution skipped"
            )
            return

        if not self.execute_client.wait_for_server(
            timeout_sec=10.0
        ):
            raise RuntimeError(
                "/execute_trajectory unavailable"
            )

        goal = ExecuteTrajectory.Goal()

        # ROS 2 Humble installed API:
        # assign trajectory only. Do not assign trajectory_start.
        goal.trajectory = trajectory
        future = self.execute_client.send_goal_async(goal)

        goal_handle = self.wait_future(
            future,
            10.0,
            "ExecuteTrajectory goal response"
        )

        if goal_handle is None or not goal_handle.accepted:
            raise RuntimeError(
                "MoveIt rejected trajectory"
            )

        result_future = goal_handle.get_result_async()

        wrapped_result = self.wait_future(
            result_future,
            120.0,
            "MoveIt execution result"
        )

        if wrapped_result is None:
            raise RuntimeError(
                "MoveIt returned no result"
            )

        error_code = wrapped_result.result.error_code.val

        if error_code != 1:
            raise RuntimeError(
                f"MoveIt execution error: {error_code}"
            )

        self.get_logger().info(
            "MoveIt trajectory execution completed"
        )

    # ========================================================
    # Servo command frame conversion
    # ========================================================

    def publish_servo_velocity(
        self,
        linear_world,
        angular_world
    ):
        command_q = self.get_command_frame_orientation()

        linear_command = rotate_vector_inverse(
            command_q,
            linear_world
        )

        angular_command = rotate_vector_inverse(
            command_q,
            angular_world
        )

        msg = TwistStamped()

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.command_frame

        msg.twist.linear.x = linear_command[0]
        msg.twist.linear.y = linear_command[1]
        msg.twist.linear.z = linear_command[2]

        msg.twist.angular.x = angular_command[0]
        msg.twist.angular.y = angular_command[1]
        msg.twist.angular.z = angular_command[2]

        self.servo_pub.publish(msg)

    def publish_zero_velocity(self):
        for _ in range(5):
            self.publish_servo_velocity(
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0)
            )

            self.spin_wait(0.02)

    # ========================================================
    # Trigger services
    # ========================================================

    def call_trigger(self, client, service_name):
        if not client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError(
                f"Service unavailable: {service_name}"
            )

        future = client.call_async(Trigger.Request())

        response = self.wait_future(
            future,
            5.0,
            service_name
        )

        if response is None:
            raise RuntimeError(
                f"No response from {service_name}"
            )

        if not response.success:
            raise RuntimeError(
                f"{service_name} failed: {response.message}"
            )

        self.get_logger().info(
            f"{service_name}: {response.message}"
        )

        return response

    # ========================================================
    # Servo correction
    # ========================================================

    def servo_correct(self, target_pose):
        if not self.execute_enabled:
            self.get_logger().warning(
                "DRY RUN: Servo correction skipped"
            )
            return False

        self.check_joint_state()

        self.call_trigger(
            self.start_servo_client,
            "/servo_node/start_servo"
        )

        start_time = time.monotonic()
        period = 1.0 / self.servo_rate

        success = False

        try:
            while rclpy.ok():
                elapsed = time.monotonic() - start_time

                if elapsed > self.max_correction_time:
                    raise RuntimeError(
                        "Servo correction timeout"
                    )

                self.check_joint_state()

                actual_pose = self.get_tcp_pose()

                (
                    position_error,
                    orientation_error,
                    position_vector,
                    rotation_vector
                ) = pose_errors(target_pose, actual_pose)

                self.get_logger().info(
                    "TCP error: "
                    f"{position_error * 1000:.2f} mm, "
                    f"{math.degrees(orientation_error):.2f} deg"
                )

                if (
                    position_error <= self.position_tolerance
                    and
                    orientation_error <= self.orientation_tolerance
                ):
                    success = True
                    break

                linear = tuple(
                    clamp(
                        self.servo_linear_gain * value,
                        -self.max_linear_speed,
                        self.max_linear_speed
                    )
                    for value in position_vector
                )

                angular = tuple(
                    clamp(
                        self.servo_angular_gain * value,
                        -self.max_angular_speed,
                        self.max_angular_speed
                    )
                    for value in rotation_vector
                )

                self.publish_servo_velocity(
                    linear,
                    angular
                )

                self.spin_wait(period)

            return success

        finally:
            try:
                self.publish_zero_velocity()
            except Exception as exc:
                self.get_logger().error(
                    f"Zero velocity publish failed: {exc}"
                )

            try:
                self.call_trigger(
                    self.stop_servo_client,
                    "/servo_node/stop_servo"
                )
            except Exception as exc:
                self.get_logger().error(
                    f"Servo stop failed: {exc}"
                )

    # ========================================================
    # TCP pose diagnostics
    # ========================================================

    def log_tcp_pose(self, label, pose):
        self.get_logger().info(
            f"{label} [frame={self.base_frame}, tcp={self.tcp_link}]:\n"
            f"  Position [m]: "
            f"X={pose[0]:+.6f}, Y={pose[1]:+.6f}, Z={pose[2]:+.6f}\n"
            f"  Orientation [quaternion]: "
            f"qx={pose[3]:+.6f}, qy={pose[4]:+.6f}, "
            f"qz={pose[5]:+.6f}, qw={pose[6]:+.6f}"
        )

    def log_pose_comparison(self, label, target_pose, actual_pose):
        position_error, orientation_error, position_vector, rotation_vector = (
            pose_errors(target_pose, actual_pose)
        )

        self.get_logger().info(
            f"{label}:\n"
            f"  Position error [mm]: "
            f"X={position_vector[0] * 1000:+.3f}, "
            f"Y={position_vector[1] * 1000:+.3f}, "
            f"Z={position_vector[2] * 1000:+.3f}\n"
            f"  Position error norm: {position_error * 1000:.3f} mm\n"
            f"  Orientation error vector [deg]: "
            f"X={math.degrees(rotation_vector[0]):+.4f}, "
            f"Y={math.degrees(rotation_vector[1]):+.4f}, "
            f"Z={math.degrees(rotation_vector[2]):+.4f}\n"
            f"  Orientation error norm: "
            f"{math.degrees(orientation_error):.4f} deg"
        )

    # ========================================================
    # Waypoint processing
    # ========================================================

    def process_group(self, group_id, waypoints):
        if not waypoints:
            return

        self.get_logger().info(
            "================================================"
        )
        self.get_logger().info(
            f"GROUP {group_id}: continuous stroke, "
            f"{len(waypoints)} waypoints"
        )

        target_start = waypoints[0]["pose"]
        target_end = waypoints[-1]["pose"]

        self.log_tcp_pose(
            f"GROUP {group_id} TARGET START",
            target_start
        )
        self.log_tcp_pose(
            f"GROUP {group_id} TARGET END",
            target_end
        )

        actual = self.get_tcp_pose()
        self.log_tcp_pose(
            f"GROUP {group_id} TCP BEFORE PLANNING",
            actual
        )
        self.log_pose_comparison(
            f"GROUP {group_id} START OFFSET "
            "(actual before planning vs target start)",
            target_start,
            actual
        )

        # Smooth only the interior samples, preserving stroke endpoints.
        planning_waypoints = self.smooth_group_waypoints(
            waypoints,
            group_id
        )

        # One MoveIt Cartesian trajectory for the whole stroke.
        trajectory = self.plan_cartesian_group(
            planning_waypoints,
            group_id
        )

        self.execute_moveit_trajectory(trajectory)

        if not self.execute_enabled:
            return

        # Capture the real TCP pose immediately after MoveIt finishes,
        # before Servo correction changes the endpoint pose.
        arrived_pose = self.get_tcp_pose()
        self.log_tcp_pose(
            f"GROUP {group_id} ARRIVED AFTER MOVEIT (BEFORE CORRECTION)",
            arrived_pose
        )
        self.log_pose_comparison(
            f"GROUP {group_id} MOVEIT ARRIVAL ERROR "
            "(actual vs target end)",
            target_end,
            arrived_pose
        )

        # Servo is used only to trim the endpoint error after
        # the continuous drawing stroke, not at every CSV point.
        corrected = self.servo_correct(target_end)

        if not corrected:
            raise RuntimeError(
                f"Servo endpoint correction failed for group {group_id}"
            )

        # Read TCP feedback again after Servo has stopped.
        final_pose = self.get_tcp_pose()
        self.log_tcp_pose(
            f"GROUP {group_id} FINAL TCP AFTER SERVO CORRECTION",
            final_pose
        )
        self.log_pose_comparison(
            f"GROUP {group_id} FINAL CORRECTED ERROR "
            "(actual vs target end)",
            target_end,
            final_pose
        )
        self.log_pose_comparison(
            f"GROUP {group_id} SERVO CORRECTION DISPLACEMENT "
            "(final pose vs pre-correction arrival)",
            arrived_pose,
            final_pose
        )

        pe, oe, _, _ = pose_errors(target_end, final_pose)

        if (
            pe > self.position_tolerance
            or
            oe > self.orientation_tolerance
        ):
            raise RuntimeError(
                f"Group {group_id} endpoint tolerance verification failed"
            )

    # ========================================================
    # Main workflow
    # ========================================================

    def run(self):
        self.get_logger().info(
            "========== OPENARMX CSV SERVO PLAYER =========="
        )

        self.get_logger().info(f"CSV: {self.csv_path}")
        self.get_logger().info(f"Base frame: {self.base_frame}")
        self.get_logger().info(f"TCP frame: {self.tcp_link}")
        self.get_logger().info(
            f"Command frame: {self.command_frame}"
        )
        self.get_logger().info(
            f"MoveIt group: {self.group_name}"
        )

        self.get_logger().info(
            f"Position tolerance: "
            f"{self.position_tolerance * 1000:.1f} mm"
        )

        self.get_logger().info(
            f"Orientation tolerance: "
            f"{math.degrees(self.orientation_tolerance):.1f} deg"
        )

        if self.execute_enabled:
            self.get_logger().warning(
                "REAL EXECUTION ENABLED"
            )
        else:
            self.get_logger().warning(
                "DRY RUN ENABLED"
            )

        # 1. Joint feedback
        self.get_logger().info(
            "STEP 1: Waiting for joint states"
        )

        self.wait_for_joint_state()

        # 2. TF
        self.get_logger().info(
            "STEP 2: Waiting for TCP TF"
        )

        self.wait_for_tf()

        # 3. Initial pose
        initial_pose = self.get_tcp_pose()
        self.start_actual_path_recording(initial_pose)

        self.get_logger().info(
            "Initial TCP pose:\n"
            f"  x={initial_pose[0]:.6f}\n"
            f"  y={initial_pose[1]:.6f}\n"
            f"  z={initial_pose[2]:.6f}\n"
            f"  qx={initial_pose[3]:.6f}\n"
            f"  qy={initial_pose[4]:.6f}\n"
            f"  qz={initial_pose[5]:.6f}\n"
            f"  qw={initial_pose[6]:.6f}"
        )

        # 4. CSV
        self.get_logger().info("STEP 3: Loading CSV")

        groups = self.load_csv()
        self.publish_target_paths(groups)

        total = sum(
            len(points)
            for points in groups.values()
        )

        self.get_logger().info(
            f"Total waypoints: {total}"
        )

        # 5. Continuous stroke playback
        completed = 0

        for group_id, waypoints in groups.items():
            self.get_logger().info(
                f"========== GROUP {group_id} =========="
            )

            self.process_group(
                group_id,
                waypoints
            )

            completed += len(waypoints)

            self.get_logger().info(
                f"Progress: {completed}/{total}"
            )

        self.get_logger().info(
            "========== CSV PLAYBACK FINISHED =========="
        )

        self.get_logger().info(
            f"Completed: {completed}/{total}"
        )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="OpenArmX V10 MoveIt Servo CSV Player"
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Enable real robot execution"
    )

    args = parser.parse_args()

    rclpy.init()

    node = OpenArmXCSVCircle(
        execute=args.execute
    )

    exit_code = 0

    try:
        node.run()

    except KeyboardInterrupt:
        node.get_logger().warning(
            "Interrupted by user"
        )
        exit_code = 130

    except Exception as exc:
        node.get_logger().error(
            f"FATAL: {exc}"
        )

        node.get_logger().error(
            traceback.format_exc()
        )

        exit_code = 1

    finally:
        if args.execute:
            try:
                node.publish_zero_velocity()
            except Exception:
                pass

            try:
                node.call_trigger(
                    node.stop_servo_client,
                    "/servo_node/stop_servo"
                )
            except Exception:
                pass

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())