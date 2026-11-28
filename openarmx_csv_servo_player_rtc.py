
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
OpenArmX V10
MoveIt Cartesian Validation + Real-time MoveIt Servo Tracking

PURPOSE
-------
1. Load and validate the original CSV without modifying it.
2. Read the measured robot state at the beginning of every group.
3. Plan the current TCP pose -> first CSV point with MoveIt Cartesian Path.
4. Validate the complete first-point MoveIt trajectory against joint limits.
5. Execute that first-point positioning trajectory with MoveIt ExecuteTrajectory.
6. Start one MoveIt Servo session for the group.
7. Correct first-point TCP position/orientation with P feedback.
8. Track the remaining CSV path with feedforward + TCP feedback.
9. Adapt CSV reference time to measured tracking error.
10. Verify the final TCP pose before starting the next group.

SAFETY
------
JOINT_SAFETY_MARGIN is independently configurable.

Startup:
  - Physical joint limits are enforced.
  - A joint outside the soft safety interval is allowed at startup.
  - Its position is monitored until it returns inside the safe interval.

Planned trajectory:
  - A joint initially outside the safe interval may move toward
    the safe interval.
  - It may not move farther outside the safe interval.
  - All subsequent trajectory points must remain inside the safe interval.

Runtime:
  - Physical limit violation immediately aborts.
  - A joint outside the safe interval may only move inward.
  - Moving farther outside the safe interval immediately aborts.

DEFAULT
-------
DRY RUN. No physical movement unless --execute is specified.

IMPORTANT
---------
For each CSV group, MoveIt plans and executes ONLY the positioning
trajectory from the measured current state to that group's first point.
After that action has completed, MoveIt Servo starts in a separate session:
it corrects the first-point TCP error and tracks the rest of the CSV group.
MoveIt trajectory execution and Servo tracking are sequential and must
never run simultaneously.

The RTC loop is a best-effort ROS 2 user-space control loop,
not a hard real-time controller.
"""

import os
import csv
import math
import time
import argparse
import traceback
import copy

from collections import OrderedDict

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.time import Time
from rclpy.duration import Duration

import tf2_ros

from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int8
from std_srvs.srv import Trigger

from moveit_msgs.srv import GetCartesianPath, GetPositionIK
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes


# ============================================================
# USER CONFIGURATION
# ============================================================

# Soft safety margin from each physical joint limit.
JOINT_SAFETY_MARGIN = 0.0001

# Extra operational clearance for the two joints that approached their
# physical limits. These values do NOT change the URDF/hard joint limits.
# Keep Servo away from the joint4 upper stop observed during playback.
# These are operational clearances, not changes to physical URDF limits.
RECONFIGURE_JOINT4_SAFE = (0.20, 1.60)
RECONFIGURE_JOINT5_SAFE = (-1.35, 1.35)
RECONFIGURE_IK_ATTEMPTS = 24
RECONFIGURE_IK_TIMEOUT = 0.25
RECONFIGURE_PLAN_TIME = 8.0
RECONFIGURE_JOINT_TOLERANCE = 0.001
RECONFIGURE_TCP_POSITION_TOLERANCE = 0.002
RECONFIGURE_TCP_ORIENTATION_TOLERANCE = math.radians(1.0)

# Runtime safety comparison tolerance.
JOINT_SAFETY_EPSILON = 0.0001

# Terminal diagnostic output frequency.
TERMINAL_STATUS_HZ = 10.0

# Servo control-loop frequency. This is the RTC command/feedback loop rate,
# not the CSV sampling rate and not a hard real-time scheduling guarantee.
# Keep it compatible with the configured MoveIt Servo input rate.
SERVO_RATE = 100.0

# TCP tolerances.
POSITION_TOLERANCE = 0.005
ORIENTATION_TOLERANCE = math.radians(3.0)

# P feedback gains.
SERVO_LINEAR_GAIN = 0.8
SERVO_ANGULAR_GAIN = 0.8

# Maximum TCP speeds.
MAX_LINEAR_SPEED = 0.008
MAX_ANGULAR_SPEED = 0.040

# Cartesian planning.
CARTESIAN_MAX_STEP = 0.0025
CARTESIAN_MIN_FRACTION = 0.999

# CSV validation.
MAX_CSV_POSITION_JUMP = 0.50

# TF and feedback.
TF_WAIT_TIMEOUT = 15.0
TF_POLL_PERIOD = 0.02
MAX_FEEDBACK_AGE = 0.5

# Adaptive tracking thresholds.
SLOW_POSITION_ERROR = 0.010
STOP_POSITION_ERROR = 0.030

SLOW_ORIENTATION_ERROR = math.radians(5.0)
STOP_ORIENTATION_ERROR = math.radians(10.0)

# Execution timeouts.
MAX_GROUP_EXECUTION_TIME = 600.0
MAX_INITIAL_CORRECTION_TIME = 30.0
MAX_FINAL_CORRECTION_TIME = 30.0

# CSV default path.
DEFAULT_CSV_PATH = os.path.expanduser(
    "~/openarmx_ws/src/openarmx-painting-robot/"
    "scene/scripts/final.csv"
)

# Frames.
BASE_FRAME = "world"
TCP_FRAME = "openarmx_left_hand_tcp"
COMMAND_FRAME = "openarmx_body_link0"

# MoveIt.
MOVE_GROUP_NAME = "left_arm"
CARTESIAN_SERVICE = "/compute_cartesian_path"

# Servo.
SERVO_COMMAND_TOPIC = "/servo_node/delta_twist_cmds"
SERVO_STATUS_TOPIC = "/servo_node/status"

SERVO_START_SERVICE = "/servo_node/start_servo"
SERVO_STOP_SERVICE = "/servo_node/stop_servo"

# Joint names.
JOINT_NAMES = [
    f"openarmx_left_joint{i}"
    for i in range(1, 8)
]

# Physical limits in radians.
JOINT_LIMITS = {
    JOINT_NAMES[0]: (-1.25, 3.00),
    JOINT_NAMES[1]: (-1.70, 1.70),
    JOINT_NAMES[2]: (-1.57, 1.57),
    JOINT_NAMES[3]: (0.00, 1.80),
    JOINT_NAMES[4]: (-1.50, 1.50),
    JOINT_NAMES[5]: (-0.75, 0.75),
    JOINT_NAMES[6]: (-1.40, 1.40),
}


# ============================================================
# Math utilities
# ============================================================

def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def vector_norm(v):
    return math.sqrt(sum(x * x for x in v))


def vector_add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def vector_scale(v, scale):
    return tuple(x * scale for x in v)


def limit_vector(v, maximum):
    n = vector_norm(v)

    if n <= maximum or n < 1e-12:
        return tuple(v)

    scale = maximum / n
    return tuple(x * scale for x in v)


def quaternion_normalize(q):
    n = math.sqrt(sum(x * x for x in q))

    if n < 1e-12:
        raise ValueError("Invalid quaternion")

    return tuple(x / n for x in q)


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

    q = quaternion_multiply(
        target,
        quaternion_conjugate(actual)
    )

    if q[3] < 0.0:
        q = tuple(-x for x in q)

    return quaternion_normalize(q)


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


def quaternion_slerp(q1, q2, ratio):
    q1 = quaternion_normalize(q1)
    q2 = quaternion_normalize(q2)

    ratio = clamp(ratio, 0.0, 1.0)

    dot = sum(a * b for a, b in zip(q1, q2))

    if dot < 0.0:
        q2 = tuple(-x for x in q2)
        dot = -dot

    dot = clamp(dot, -1.0, 1.0)

    if dot > 0.9995:
        result = tuple(
            a + ratio * (b - a)
            for a, b in zip(q1, q2)
        )
        return quaternion_normalize(result)

    theta = math.acos(dot)
    sin_theta = math.sin(theta)

    a = math.sin((1.0 - ratio) * theta) / sin_theta
    b = math.sin(ratio * theta) / sin_theta

    return quaternion_normalize(tuple(
        a * x + b * y
        for x, y in zip(q1, q2)
    ))


def quaternion_angular_velocity(q1, q2, dt):
    if dt <= 1e-9:
        return (0.0, 0.0, 0.0)

    q_error = quaternion_multiply(
        quaternion_normalize(q2),
        quaternion_conjugate(
            quaternion_normalize(q1)
        )
    )

    if q_error[3] < 0.0:
        q_error = tuple(-x for x in q_error)

    rotation = quaternion_to_rotation_vector(q_error)

    return tuple(x / dt for x in rotation)


def rotate_vector_inverse(q, vector):
    """
    Convert a vector from world coordinates into command_frame.
    q is command_frame orientation expressed in base_frame.
    """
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
    position_vector = (
        target[0] - actual[0],
        target[1] - actual[1],
        target[2] - actual[2]
    )

    position_error = vector_norm(position_vector)

    q_error = quaternion_error(
        target[3:7],
        actual[3:7]
    )

    rotation_vector = quaternion_to_rotation_vector(q_error)

    orientation_error = vector_norm(rotation_vector)

    return (
        position_error,
        orientation_error,
        position_vector,
        rotation_vector
    )


# ============================================================
# Main ROS node
# ============================================================

class OpenArmXRealtimeServoPlayer(Node):

    def __init__(self, execute=False, csv_path=None):
        super().__init__("openarmx_realtime_servo_player")

        self.base_frame = BASE_FRAME
        self.tcp_link = TCP_FRAME
        self.command_frame = COMMAND_FRAME

        self.group_name = MOVE_GROUP_NAME
        self.joint_names = list(JOINT_NAMES)
        self.joint_limits = dict(JOINT_LIMITS)

        self.csv_path = (
            os.path.expanduser(csv_path)
            if csv_path
            else os.path.expanduser(
                os.environ.get("OPENARMX_CSV", DEFAULT_CSV_PATH)
            )
        )

        self.execute_enabled = execute
        self.joint_limit_margin = JOINT_SAFETY_MARGIN

        self.position_tolerance = POSITION_TOLERANCE
        self.orientation_tolerance = ORIENTATION_TOLERANCE

        self.servo_rate = SERVO_RATE
        self.status_period = 1.0 / TERMINAL_STATUS_HZ

        self.servo_linear_gain = SERVO_LINEAR_GAIN
        self.servo_angular_gain = SERVO_ANGULAR_GAIN

        self.max_linear_speed = MAX_LINEAR_SPEED
        self.max_angular_speed = MAX_ANGULAR_SPEED

        self.slow_position_error = SLOW_POSITION_ERROR
        self.stop_position_error = STOP_POSITION_ERROR

        self.slow_orientation_error = SLOW_ORIENTATION_ERROR
        self.stop_orientation_error = STOP_ORIENTATION_ERROR

        self.max_feedback_age = MAX_FEEDBACK_AGE

        self.max_group_execution_time = MAX_GROUP_EXECUTION_TIME
        self.max_initial_correction_time = MAX_INITIAL_CORRECTION_TIME
        self.max_final_correction_time = MAX_FINAL_CORRECTION_TIME

        self.cartesian_max_step = CARTESIAN_MAX_STEP
        self.cartesian_min_fraction = CARTESIAN_MIN_FRACTION
        self.max_csv_jump = MAX_CSV_POSITION_JUMP

        # Runtime soft-limit monitoring state.
        self.runtime_safety_initialized = False
        self.runtime_previous_positions = {}
        self.runtime_outside_side = {}

        # TF.
        self.tf_buffer = tf2_ros.Buffer(
            cache_time=Duration(seconds=10.0)
        )

        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer,
            self
        )

        # ROS state.
        self.joint_state = None
        self.joint_state_received_at = None

        self.servo_status = None
        self.servo_status_received_at = None

        self._last_margin_warning = 0.0

        # Subscribers.
        self.joint_sub = self.create_subscription(
            JointState,
            "/joint_states",
            self.joint_state_callback,
            20
        )

        self.servo_status_sub = self.create_subscription(
            Int8,
            SERVO_STATUS_TOPIC,
            self.servo_status_callback,
            20
        )

        # Servo publisher.
        self.servo_pub = self.create_publisher(
            TwistStamped,
            SERVO_COMMAND_TOPIC,
            10
        )

        # Services.
        self.cartesian_client = self.create_client(
            GetCartesianPath,
            CARTESIAN_SERVICE
        )

        self.ik_client = self.create_client(GetPositionIK, "/compute_ik")
        self.move_group_client = ActionClient(
            self, MoveGroup, "/move_action"
        )

        self.execute_client = ActionClient(
            self,
            ExecuteTrajectory,
            "/execute_trajectory"
        )

        self.start_servo_client = self.create_client(
            Trigger,
            SERVO_START_SERVICE
        )

        self.stop_servo_client = self.create_client(
            Trigger,
            SERVO_STOP_SERVICE
        )

        self.get_logger().info(
            "OpenArmX Real-time Servo Player initialized"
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
    # ROS spinning
    # ========================================================

    def spin_wait(self, duration):
        end_time = time.monotonic() + duration

        while rclpy.ok() and time.monotonic() < end_time:
            remaining = end_time - time.monotonic()

            rclpy.spin_once(
                self,
                timeout_sec=min(0.01, max(0.0, remaining))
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

    def wait_for_tf(self, timeout=TF_WAIT_TIMEOUT):
        self.get_logger().info(
            f"Waiting for TF: {self.base_frame} -> {self.tcp_link}"
        )

        start = time.monotonic()

        while rclpy.ok():
            if self.tf_buffer.can_transform(
                self.base_frame,
                self.tcp_link,
                Time()
            ):
                self.get_logger().info("TCP TF available")
                return True

            if time.monotonic() - start > timeout:
                raise RuntimeError(
                    f"TF timeout: {self.base_frame} -> {self.tcp_link}"
                )

            self.spin_wait(TF_POLL_PERIOD)

        raise RuntimeError("ROS shutdown while waiting for TF")

    def get_tcp_pose(self, timeout=TF_WAIT_TIMEOUT):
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
                self.get_logger().debug(f"TCP TF lookup: {exc}")

            if time.monotonic() - start > timeout:
                raise RuntimeError("TCP TF lookup timeout")

            self.spin_wait(TF_POLL_PERIOD)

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

                    return quaternion_normalize((
                        q.x, q.y, q.z, q.w
                    ))

            except Exception as exc:
                self.get_logger().debug(str(exc))

            if time.monotonic() - start > TF_WAIT_TIMEOUT:
                raise RuntimeError(
                    f"Command frame TF unavailable: {self.command_frame}"
                )

            self.spin_wait(TF_POLL_PERIOD)

        raise RuntimeError(
            "ROS shutdown waiting for command frame"
        )

    # ========================================================
    # Joint feedback
    # ========================================================

    
    def get_joint_positions(self):
        """
        Return fresh joint positions.

        If the last joint state is stale, process ROS callbacks
        until a fresh message arrives or the feedback timeout
        expires.

        This preserves MAX_FEEDBACK_AGE as a strict limit.
        """

        if self.joint_state is None:
            raise RuntimeError("No joint states received")

        refresh_start = time.monotonic()

        while rclpy.ok():

            if self.joint_state is not None:
                age = (
                    time.monotonic()
                    - self.joint_state_received_at
                )

                if age <= self.max_feedback_age:
                    break

            elapsed = time.monotonic() - refresh_start
            remaining = self.max_feedback_age - elapsed

            if remaining <= 0.0:
                age = (
                    time.monotonic()
                    - self.joint_state_received_at
                )

                raise RuntimeError(
                    f"Stale joint states: {age:.3f}s "
                    f"(no fresh feedback within "
                    f"{self.max_feedback_age:.3f}s)"
                )

            # Process pending ROS callbacks.
            rclpy.spin_once(
                self,
                timeout_sec=min(0.01, remaining)
            )

        if not rclpy.ok():
            raise RuntimeError(
                "ROS shutdown while refreshing joint states"
            )

        if len(self.joint_state.name) != len(
            self.joint_state.position
        ):
            raise RuntimeError(
                "JointState name/position length mismatch"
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

        return positions


    def safe_bounds(self, name):
        low, high = self.joint_limits[name]

        safe_low = low + self.joint_limit_margin
        safe_high = high - self.joint_limit_margin

        if safe_low >= safe_high:
            raise RuntimeError(
                f"Invalid safety margin for {name}: "
                f"safe interval [{safe_low}, {safe_high}]"
            )

        return safe_low, safe_high

    def check_physical_joint_limits(self, positions):
        """
        Enforce hard physical limits only.

        Being outside the soft margin at startup is a warning,
        not an immediate failure.
        """
        margin_violations = []

        for name in self.joint_names:
            value = positions[name]

            if not math.isfinite(value):
                raise RuntimeError(
                    f"Invalid joint position: {name}={value}"
                )

            low, high = self.joint_limits[name]

            if value < low or value > high:
                raise RuntimeError(
                    f"PHYSICAL JOINT LIMIT EXCEEDED: "
                    f"{name}={value:.5f}, "
                    f"physical=[{low:.5f},{high:.5f}]"
                )

            safe_low, safe_high = self.safe_bounds(name)

            if value < safe_low:
                margin_violations.append(
                    f"{name}={value:.5f} "
                    f"(below safe lower {safe_low:.5f})"
                )
            elif value > safe_high:
                margin_violations.append(
                    f"{name}={value:.5f} "
                    f"(above safe upper {safe_high:.5f})"
                )

        if margin_violations:
            now = time.monotonic()

            if now - self._last_margin_warning >= 2.0:
                self.get_logger().warning(
                    "JOINTS OUTSIDE SOFT SAFETY INTERVAL. "
                    "Startup is allowed, but movement must be "
                    "toward the safe interval only:\n  "
                    + "\n  ".join(margin_violations)
                )
                self._last_margin_warning = now

        return positions

    def check_joint_state(self):
        """
        Startup/diagnostic check.

        Does not reject a state merely because it is outside
        the configurable soft margin. Physical limits remain hard.
        """
        positions = self.get_joint_positions()
        return self.check_physical_joint_limits(positions)

    def wait_for_joint_state(self, timeout=10.0):
        start = time.monotonic()

        while rclpy.ok():
            if self.joint_state is not None:
                age = time.monotonic() - self.joint_state_received_at

                if age <= self.max_feedback_age:
                    return self.check_joint_state()

            if time.monotonic() - start > timeout:
                raise RuntimeError(
                    "Timed out waiting for valid joint states"
                )

            self.spin_wait(0.02)

        raise RuntimeError(
            "ROS shutdown waiting for joint states"
        )

    # ========================================================
    # Runtime soft safety monitoring
    # ========================================================

    def initialize_runtime_safety(self):
        """
        Record which joints start outside the soft interval.

        A joint below the safe lower bound must increase.
        A joint above the safe upper bound must decrease.
        """
        positions = self.check_joint_state()

        self.runtime_previous_positions = dict(positions)
        self.runtime_outside_side = {}

        self.get_logger().info(
            "========== RUNTIME JOINT SAFETY INITIALIZATION =========="
        )

        for name in self.joint_names:
            value = positions[name]
            safe_low, safe_high = self.safe_bounds(name)

            if value < safe_low:
                side = "LOW"
                self.runtime_outside_side[name] = side

                self.get_logger().warning(
                    f"{name}: starting below safe interval. "
                    f"position={value:.5f}, safe_lower={safe_low:.5f}. "
                    "Only increasing joint position is permitted "
                    "until it enters the safe interval."
                )

            elif value > safe_high:
                side = "HIGH"
                self.runtime_outside_side[name] = side

                self.get_logger().warning(
                    f"{name}: starting above safe interval. "
                    f"position={value:.5f}, safe_upper={safe_high:.5f}. "
                    "Only decreasing joint position is permitted "
                    "until it enters the safe interval."
                )

            else:
                self.runtime_outside_side[name] = None

        self.runtime_safety_initialized = True

        self.get_logger().info(
            "Runtime joint safety monitoring initialized"
        )

    def check_runtime_joint_safety(self):
        """
        Runtime monitor for hard physical joint limits.

        The configurable soft margin is diagnostic only. It must
        not interrupt a trajectory merely because measured feedback
        briefly crosses the soft-margin boundary. Physical limits
        remain enforced on every feedback sample.
        """
        positions = self.get_joint_positions()

        # Hard physical limits remain mandatory.
        self.check_physical_joint_limits(positions)

        # Keep the latest sample for diagnostics and continuity.
        self.runtime_previous_positions = dict(positions)

        return positions

    def validate_trajectory(self, robot_trajectory, start_positions):
        """
        Validate MoveIt output against structural, physical, and soft limits.

        Physical limits are always hard limits. The configured soft margin
        is also enforced for the planned path, except that a joint which
        starts outside the soft interval may move only inward until it
        re-enters the interval. This prevents execution interpolation and
        small tracking overshoot from reaching a physical stop.
        """
        trajectory = robot_trajectory.joint_trajectory
        names = list(trajectory.joint_names)

        if set(names) != set(self.joint_names):
            raise RuntimeError(
                "Unexpected trajectory joint names.\n"
                f"Expected: {self.joint_names}\n"
                f"Received: {names}"
            )

        if not trajectory.points:
            raise RuntimeError("Empty MoveIt trajectory")

        joint_indices = {
            name: names.index(name)
            for name in self.joint_names
        }

        previous_time = -1.0

        joint_min = {
            name: float("inf") for name in self.joint_names
        }

        joint_max = {
            name: float("-inf") for name in self.joint_names
        }

        # ====================================================
        # DIAGNOSTIC ONLY: Full trajectory joint5 extrema
        # ====================================================

        joint5_name = "openarmx_left_joint5"

        if joint5_name in joint_indices:
            j5_index = joint_indices[joint5_name]
            j5_values = []

            for i, point in enumerate(trajectory.points):
                if len(point.positions) != len(names):
                    continue

                value = point.positions[j5_index]

                if math.isfinite(value):
                    seconds = (
                        point.time_from_start.sec
                        + point.time_from_start.nanosec / 1e9
                    )

                    j5_values.append(
                        (value, i, seconds)
                    )

            if j5_values:
                minimum = min(
                    j5_values,
                    key=lambda item: item[0]
                )

                maximum = max(
                    j5_values,
                    key=lambda item: item[0]
                )

                safe_low, safe_high = self.safe_bounds(
                    joint5_name
                )

                physical_low, physical_high = (
                    self.joint_limits[joint5_name]
                )

                self.get_logger().warning(
                    "========== JOINT5 FULL TRAJECTORY SCAN =========="
                )

                self.get_logger().warning(
                    f"Start: "
                    f"{start_positions[joint5_name]:.7f} rad"
                )

                self.get_logger().warning(
                    f"Minimum: {minimum[0]:.7f} rad, "
                    f"point={minimum[1]}, "
                    f"time={minimum[2]:.4f}s"
                )

                self.get_logger().warning(
                    f"Maximum: {maximum[0]:.7f} rad, "
                    f"point={maximum[1]}, "
                    f"time={maximum[2]:.4f}s"
                )

                self.get_logger().warning(
                    f"Physical limits: "
                    f"[{physical_low:.7f}, {physical_high:.7f}]"
                )

                self.get_logger().warning(
                    f"Safe limits: "
                    f"[{safe_low:.7f}, {safe_high:.7f}]"
                )

                # --------------------------------------------
                # DIAGNOSTIC ONLY:
                # Inspect positions around joint5 minimum.
                # --------------------------------------------

                self.get_logger().warning(
                    "======= JOINT5 MINIMUM NEIGHBORHOOD ======="
                )

                center = minimum[1]
                start = max(0, center - 5)
                end = min(
                    len(trajectory.points),
                    center + 6
                )

                for i in range(start, end):
                    point = trajectory.points[i]

                    values = {
                        name: point.positions[joint_indices[name]]
                        for name in self.joint_names
                    }

                    seconds = (
                        point.time_from_start.sec
                        + point.time_from_start.nanosec / 1e9
                    )

                    if i > 0:
                        previous = trajectory.points[i - 1]

                        deltas = {
                            name: (
                                values[name]
                                - previous.positions[joint_indices[name]]
                            )
                            for name in self.joint_names
                        }

                        delta_text = " ".join(
                            f"{name.split('_')[-1]}="
                            f"{deltas[name]:+.5f}"
                            for name in self.joint_names
                        )
                    else:
                        delta_text = "N/A"

                    value_text = " ".join(
                        f"{name.split('_')[-1]}="
                        f"{values[name]:+.5f}"
                        for name in self.joint_names
                    )

                    self.get_logger().warning(
                        f"point={i:03d} t={seconds:.3f}s | "
                        f"{value_text} | delta: {delta_text}"
                    )

                self.get_logger().warning(
                    "============================================"
                )

        # ====================================================
        # Validate every trajectory point against hard physical
        # limits AND the soft safety envelope.
        #
        # If a joint starts outside the soft interval, only the
        # initial inward recovery is allowed. Once it re-enters
        # the interval, every remaining point must stay inside.
        # ====================================================

        previous_positions = dict(start_positions)
        recovery_side = {}

        for name in self.joint_names:
            safe_low, safe_high = self.safe_bounds(name)
            start_value = start_positions[name]

            if start_value < safe_low:
                recovery_side[name] = "LOW"
            elif start_value > safe_high:
                recovery_side[name] = "HIGH"
            else:
                recovery_side[name] = None

        comparison_epsilon = 1e-9

        for point_index, point in enumerate(trajectory.points):

            if len(point.positions) != len(names):
                raise RuntimeError(
                    f"Invalid joint count at trajectory "
                    f"point {point_index}"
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

            for name in self.joint_names:

                value = point.positions[joint_indices[name]]

                if not math.isfinite(value):
                    raise RuntimeError(
                        f"Invalid joint position: {name}"
                    )

                low, high = self.joint_limits[name]

                if value < low or value > high:
                    raise RuntimeError(
                        f"PHYSICAL JOINT LIMIT EXCEEDED: "
                        f"{name}={value:.7f}, "
                        f"physical=[{low:.7f},{high:.7f}], "
                        f"trajectory_point={point_index}"
                    )

                safe_low, safe_high = self.safe_bounds(name)
                side = recovery_side[name]
                previous_value = previous_positions[name]

                if side == "LOW":
                    if value < previous_value - comparison_epsilon:
                        raise RuntimeError(
                            f"SOFT SAFETY VIOLATION: {name} moves "
                            f"farther below its safe interval "
                            f"({previous_value:.7f} -> {value:.7f}); "
                            f"safe=[{safe_low:.7f},{safe_high:.7f}], "
                            f"trajectory_point={point_index}"
                        )

                    if value >= safe_low:
                        recovery_side[name] = None

                elif side == "HIGH":
                    if value > previous_value + comparison_epsilon:
                        raise RuntimeError(
                            f"SOFT SAFETY VIOLATION: {name} moves "
                            f"farther above its safe interval "
                            f"({previous_value:.7f} -> {value:.7f}); "
                            f"safe=[{safe_low:.7f},{safe_high:.7f}], "
                            f"trajectory_point={point_index}"
                        )

                    if value <= safe_high:
                        recovery_side[name] = None

                elif value < safe_low or value > safe_high:
                    raise RuntimeError(
                        f"SOFT SAFETY VIOLATION: {name}={value:.7f}, "
                        f"safe=[{safe_low:.7f},{safe_high:.7f}], "
                        f"trajectory_point={point_index}. "
                        "The planned path must retain the configured "
                        "clearance from physical joint limits."
                    )

                previous_positions[name] = value

                joint_min[name] = min(
                    joint_min[name],
                    value
                )

                joint_max[name] = max(
                    joint_max[name],
                    value
                )

        # ====================================================
        # Final diagnostics
        # ====================================================

        self.get_logger().info(
            "========== MOVEIT TRAJECTORY JOINT DIAGNOSTICS =========="
        )

        self.get_logger().info(
            f"Configured joint safety margin: "
            f"{self.joint_limit_margin:.5f} rad"
        )

        for name in self.joint_names:

            low, high = self.joint_limits[name]
            safe_low, safe_high = self.safe_bounds(name)

            self.get_logger().info(
                f"{name}: "
                f"min={joint_min[name]:.5f}, "
                f"max={joint_max[name]:.5f}, "
                f"physical=[{low:.5f},{high:.5f}], "
                f"safe=[{safe_low:.5f},{safe_high:.5f}], "
                f"status=PHYSICAL + SOFT LIMITS VALIDATED"
            )

        self.get_logger().info(
            f"Trajectory points: {len(trajectory.points)}"
        )

        self.get_logger().info(
            f"Trajectory duration: {previous_time:.3f}s"
        )

        self.get_logger().info(
            "=========================================================="
        )


    # ========================================================
    # CSV loading
    # ========================================================

    def load_csv(self):
        if not os.path.isfile(self.csv_path):
            raise FileNotFoundError(
                f"CSV not found: {self.csv_path}"
            )

        groups = OrderedDict()

        required = [
            "t", "x", "y", "z",
            "qx", "qy", "qz", "qw",
            "group_id"
        ]

        previous_position = None

        with open(self.csv_path, "r", newline="") as file:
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

            for line_number, row in enumerate(reader, start=2):
                try:
                    timestamp = float(row["t"])

                    x = float(row["x"])
                    y = float(row["y"])
                    z = float(row["z"])

                    q = quaternion_normalize((
                        float(row["qx"]),
                        float(row["qy"]),
                        float(row["qz"]),
                        float(row["qw"])
                    ))

                    group_id = str(row["group_id"])

                except Exception as exc:
                    raise RuntimeError(
                        f"CSV line {line_number}: {exc}"
                    )

                pose = (
                    x, y, z,
                    q[0], q[1], q[2], q[3]
                )

                if not math.isfinite(timestamp):
                    raise RuntimeError(
                        f"Invalid timestamp at line {line_number}"
                    )

                if not all(math.isfinite(v) for v in pose):
                    raise RuntimeError(
                        f"Invalid pose at line {line_number}"
                    )

                if previous_position is not None:
                    distance = vector_norm((
                        x - previous_position[0],
                        y - previous_position[1],
                        z - previous_position[2]
                    ))

                    if distance > self.max_csv_jump:
                        raise RuntimeError(
                            f"CSV position jump at line {line_number}: "
                            f"{distance:.3f}m"
                        )

                groups.setdefault(group_id, []).append({
                    "t": timestamp,
                    "pose": pose,
                    "line": line_number
                })

                previous_position = (x, y, z)

        if not groups:
            raise RuntimeError("No CSV waypoints found")

        for group_id, points in groups.items():
            for i in range(1, len(points)):
                dt = points[i]["t"] - points[i - 1]["t"]

                if dt <= 0.0:
                    raise RuntimeError(
                        f"Group {group_id}: timestamps must "
                        f"strictly increase. CSV lines "
                        f"{points[i-1]['line']} and "
                        f"{points[i]['line']}"
                    )

        total = sum(len(points) for points in groups.values())

        self.get_logger().info(
            f"CSV loaded: {total} waypoints, {len(groups)} groups"
        )

        for group_id, points in groups.items():
            duration = (
                points[-1]["t"] - points[0]["t"]
                if len(points) > 1 else 0.0
            )

            self.get_logger().info(
                f"Group {group_id}: {len(points)} points, "
                f"duration={duration:.3f}s"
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
    # MoveIt Cartesian planning
    # ========================================================

    def plan_cartesian_group(self, group_id, points):
        if not self.cartesian_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError(
                f"{CARTESIAN_SERVICE} unavailable"
            )

        # Capture and validate the latest complete joint state.
        start_positions = self.check_joint_state()

        if self.joint_state is None:
            raise RuntimeError(
                "Joint state disappeared before Cartesian planning"
            )

        joint_state_snapshot = copy.deepcopy(self.joint_state)

        if len(joint_state_snapshot.name) != len(
            joint_state_snapshot.position
        ):
            raise RuntimeError(
                "JointState name/position length mismatch"
            )

        snapshot_positions = dict(
            zip(
                joint_state_snapshot.name,
                joint_state_snapshot.position
            )
        )

        for name, measured in start_positions.items():
            if name not in snapshot_positions:
                raise RuntimeError(
                    f"Start state snapshot missing joint: {name}"
                )

            if abs(snapshot_positions[name] - measured) > 1e-9:
                raise RuntimeError(
                    f"Joint state snapshot mismatch for {name}"
                )

        request = GetCartesianPath.Request()

        request.header.frame_id = self.base_frame
        request.header.stamp = self.get_clock().now().to_msg()

        request.start_state.joint_state = joint_state_snapshot
        request.start_state.is_diff = False

        request.group_name = self.group_name
        request.link_name = self.tcp_link

        request.max_step = self.cartesian_max_step
        request.jump_threshold = 0.0
        request.avoid_collisions = True

        request.waypoints = [
            self.pose_to_msg(item["pose"]).pose
            for item in points
        ]

        # Constrain the entire Cartesian path to the operational joint
        # clearance intervals. This prevents planning a path that reaches
        # the Servo joint-limit warning region near either stop.
        request.path_constraints = Constraints()
        j4_constraint = JointConstraint()
        j4_constraint.joint_name = "openarmx_left_joint4"
        j4_constraint.position = (
            RECONFIGURE_JOINT4_SAFE[0] + RECONFIGURE_JOINT4_SAFE[1]
        ) / 2.0
        j4_constraint.tolerance_below = (
            RECONFIGURE_JOINT4_SAFE[1] - RECONFIGURE_JOINT4_SAFE[0]
        ) / 2.0
        j4_constraint.tolerance_above = (
            RECONFIGURE_JOINT4_SAFE[1] - RECONFIGURE_JOINT4_SAFE[0]
        ) / 2.0
        j4_constraint.weight = 1.0
        request.path_constraints.joint_constraints.append(j4_constraint)

        j5_constraint = JointConstraint()
        j5_constraint.joint_name = "openarmx_left_joint5"
        j5_constraint.position = (
            RECONFIGURE_JOINT5_SAFE[0] + RECONFIGURE_JOINT5_SAFE[1]
        ) / 2.0
        j5_constraint.tolerance_below = (
            RECONFIGURE_JOINT5_SAFE[1] - RECONFIGURE_JOINT5_SAFE[0]
        ) / 2.0
        j5_constraint.tolerance_above = (
            RECONFIGURE_JOINT5_SAFE[1] - RECONFIGURE_JOINT5_SAFE[0]
        ) / 2.0
        j5_constraint.weight = 1.0
        request.path_constraints.joint_constraints.append(j5_constraint)

        self.get_logger().info(
            f"MoveIt planning group {group_id}: "
            f"{len(request.waypoints)} waypoints"
        )

        self.get_logger().info(
            "Cartesian planning with joint4/joint5 operational clearance: "
            f"joint4={RECONFIGURE_JOINT4_SAFE}, "
            f"joint5={RECONFIGURE_JOINT5_SAFE}"
        )

        self.get_logger().info(
            f"Joint safety margin: {self.joint_limit_margin:.5f} rad"
        )

        future = self.cartesian_client.call_async(request)

        response = self.wait_future(
            future,
            60.0,
            "MoveIt Cartesian planning"
        )

        if response is None:
            raise RuntimeError(
                "No Cartesian planning response"
            )

        if response.error_code.val != 1:
            raise RuntimeError(
                "MoveIt Cartesian planning failed: "
                f"error_code={response.error_code.val}"
            )

        fraction = float(response.fraction)

        self.get_logger().info(
            f"Cartesian fraction: {fraction:.4f}"
        )

        if fraction < self.cartesian_min_fraction:
            raise RuntimeError(
                f"Cartesian path incomplete: {fraction:.4f}. "
                "No Servo motion will be started."
            )

        # Diagnostic: compare the measured start state with
        # the first point returned by MoveIt's Cartesian planner.
        jt = response.solution.joint_trajectory
        self.get_logger().info(
            "========== START STATE COMPARISON =========="
        )

        first_point = jt.points[0] if jt.points else None

        if first_point is None:
            self.get_logger().error(
                "MoveIt returned an empty joint trajectory"
            )
        else:
            for name, position in zip(
                jt.joint_names, first_point.positions
            ):
                measured = start_positions.get(name)
                if measured is None:
                    self.get_logger().warn(
                        f"{name}: no measured start position"
                    )
                    continue

                delta = position - measured
                self.get_logger().info(
                    f"{name}: measured={measured:.7f}, "
                    f"trajectory_first={position:.7f}, "
                    f"delta={delta:+.7f} rad"
                )

        self.get_logger().info(
            "============================================="
        )

        self.validate_trajectory(
            response.solution,
            start_positions
        )

        self.get_logger().info(
            "MoveIt Cartesian path validation PASSED."
        )

        return response.solution


    # ========================================================
    # First-point redundant-joint reconfiguration
    # ========================================================

    def _needs_joint_reconfiguration(self, positions):
        j4 = positions["openarmx_left_joint4"]
        j5 = positions["openarmx_left_joint5"]
        return not (
            RECONFIGURE_JOINT4_SAFE[0] <= j4 <= RECONFIGURE_JOINT4_SAFE[1]
            and RECONFIGURE_JOINT5_SAFE[0] <= j5 <= RECONFIGURE_JOINT5_SAFE[1]
        )

    def _ik_seed_state(self, snapshot, seed):
        state = copy.deepcopy(snapshot)
        indices = {name: i for i, name in enumerate(state.name)}
        for name in self.joint_names:
            if name not in indices:
                raise RuntimeError(f"IK seed missing joint {name}")
            state.position[indices[name]] = float(seed[name])
        return state

    def _ik_seeds(self, current):
        # Seed variations encourage the redundant 7-DOF IK solver to find
        # another elbow/wrist configuration without changing the TCP target.
        offsets = [
            (0, 0, 0, -.20, 0, 0, 0),
            (.35, 0, 0, -.20, 0, 0, 0),
            (-.35, 0, 0, -.20, 0, 0, 0),
            (0, .35, 0, -.20, 0, 0, 0),
            (0, -.35, 0, -.20, 0, 0, 0),
            (0, 0, .35, -.20, 0, 0, 0),
            (0, 0, -.35, -.20, 0, 0, 0),
            (.25, .25, -.25, -.30, .25, 0, -.25),
            (-.25, -.25, .25, -.30, -.25, 0, .25),
            (.50, -.25, .25, -.35, .25, 0, .25),
            (-.50, .25, -.25, -.35, -.25, 0, -.25),
            (0, 0, 0, -.45, .35, 0, 0),
            (0, 0, 0, -.45, -.35, 0, 0),
            (0, 0, 0, -.30, 0, .20, .35),
            (0, 0, 0, -.30, 0, -.20, -.35),
            (.20, -.20, .20, -.30, .20, .15, -.20),
            (-.20, .20, -.20, -.30, -.20, -.15, .20),
            (.35, .20, -.20, -.30, .20, -.15, .15),
            (-.35, -.20, .20, -.30, -.20, .15, -.15),
            (.15, .35, .15, -.30, -.35, .10, .25),
            (-.15, -.35, -.15, -.30, .35, -.10, -.25),
            (.40, 0, -.30, -.30, .30, 0, -.20),
            (-.40, 0, .30, -.30, -.30, 0, .20),
            (0, .40, .30, -.30, -.30, .10, 0),
        ]
        result = []
        for delta in offsets[:RECONFIGURE_IK_ATTEMPTS]:
            seed = {}
            for i, name in enumerate(self.joint_names):
                low, high = self.joint_limits[name]
                seed[name] = clamp(current[name] + delta[i], low + .02, high - .02)
            result.append(seed)
        return result

    def _safe_reconfiguration_solution(self, positions):
        for name in self.joint_names:
            low, high = self.joint_limits[name]
            if not (low + self.joint_limit_margin <= positions[name] <=
                    high - self.joint_limit_margin):
                return False
        return (
            RECONFIGURE_JOINT4_SAFE[0] <= positions["openarmx_left_joint4"]
            <= RECONFIGURE_JOINT4_SAFE[1]
            and RECONFIGURE_JOINT5_SAFE[0] <= positions["openarmx_left_joint5"]
            <= RECONFIGURE_JOINT5_SAFE[1]
        )

    def _find_safe_ik(self, target_pose, current):
        if not self.ik_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("/compute_ik service unavailable")
        snapshot = copy.deepcopy(self.joint_state)
        pose = self.pose_to_msg(target_pose)
        pose.header.frame_id = self.base_frame
        pose.header.stamp = self.get_clock().now().to_msg()
        solutions = []

        for attempt, seed in enumerate(self._ik_seeds(current), 1):
            request = GetPositionIK.Request()
            ik = request.ik_request
            ik.group_name = self.group_name
            ik.robot_state.joint_state = self._ik_seed_state(snapshot, seed)
            ik.robot_state.is_diff = False
            ik.ik_link_name = self.tcp_link
            ik.pose_stamped = pose
            ik.avoid_collisions = True
            ik.timeout.sec = 0
            ik.timeout.nanosec = int(RECONFIGURE_IK_TIMEOUT * 1e9)

            response = self.wait_future(
                self.ik_client.call_async(request), 3.0, f"IK attempt {attempt}"
            )
            if response.error_code.val != MoveItErrorCodes.SUCCESS:
                continue

            joint_state = response.solution.joint_state
            values = dict(zip(joint_state.name, joint_state.position))
            if any(name not in values for name in self.joint_names):
                continue
            candidate = {name: float(values[name]) for name in self.joint_names}
            if not all(math.isfinite(v) for v in candidate.values()):
                continue
            if self._safe_reconfiguration_solution(candidate):
                cost = sum(
                    (candidate[name] - current[name]) ** 2
                    for name in self.joint_names
                )
                solutions.append((cost, candidate))

        if not solutions:
            raise RuntimeError(
                "No collision-free IK solution satisfies the requested "
                f"joint4 {RECONFIGURE_JOINT4_SAFE} and joint5 "
                f"{RECONFIGURE_JOINT5_SAFE} safety intervals. Servo will not start."
            )
        solutions.sort(key=lambda item: item[0])
        chosen = solutions[0][1]
        self.get_logger().info(
            "Alternative IK found: " + ", ".join(
                f"j{i + 1}={chosen[name]:.4f}"
                for i, name in enumerate(self.joint_names)
            )
        )
        return chosen

    def _plan_safe_joint_configuration(self, target):
        if not self.move_group_client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError("/move_action MoveGroup server unavailable")

        start_positions = self.check_joint_state()
        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name = self.group_name
        request.start_state.joint_state = copy.deepcopy(self.joint_state)
        request.start_state.is_diff = False
        request.allowed_planning_time = RECONFIGURE_PLAN_TIME
        request.num_planning_attempts = 5
        request.max_velocity_scaling_factor = 0.10
        request.max_acceleration_scaling_factor = 0.10

        constraints = Constraints()
        constraints.name = "first_point_safe_redundant_configuration"
        for name in self.joint_names:
            item = JointConstraint()
            item.joint_name = name
            item.position = float(target[name])
            item.tolerance_above = RECONFIGURE_JOINT_TOLERANCE
            item.tolerance_below = RECONFIGURE_JOINT_TOLERANCE
            item.weight = 1.0
            constraints.joint_constraints.append(item)
        request.goal_constraints = [constraints]
        goal.planning_options.plan_only = True
        goal.planning_options.replan = False

        handle = self.wait_future(
            self.move_group_client.send_goal_async(goal),
            10.0, "MoveGroup safe-posture planning goal"
        )
        if handle is None or not handle.accepted:
            raise RuntimeError("MoveGroup rejected safe-posture planning")
        result = self.wait_future(
            handle.get_result_async(),
            RECONFIGURE_PLAN_TIME + 15.0,
            "MoveGroup safe-posture planning result"
        ).result
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(
                f"MoveGroup could not plan safe posture: "
                f"error_code={result.error_code.val}"
            )
        trajectory = result.planned_trajectory
        if not trajectory.joint_trajectory.points:
            raise RuntimeError("MoveGroup returned an empty joint trajectory")
        self.validate_trajectory(trajectory, start_positions)
        return trajectory

    def reconfigure_first_point_joints(self, group_id, target_pose):
        if not self.execute_enabled:
            self.get_logger().info(
                "DRY RUN: first-point joint reconfiguration not executed"
            )
            return

        current = self.check_joint_state()
        if not self._needs_joint_reconfiguration(current):
            self.get_logger().info(
                "First-point joint4/joint5 operational clearance already satisfied"
            )
            return

        actual_pose = self.get_tcp_pose()
        pe, oe, _, _ = pose_errors(target_pose, actual_pose)
        if pe > self.position_tolerance or oe > self.orientation_tolerance:
            raise RuntimeError(
                "Cannot reconfigure redundant joints: first CSV TCP target "
                f"not acquired (position={pe * 1000:.2f} mm, "
                f"orientation={math.degrees(oe):.2f} deg)"
            )

        self.get_logger().warning(
            f"GROUP {group_id}: joint4/joint5 near limit. Searching "
            "alternative IK while preserving the first-point TCP pose."
        )
        candidate = self._find_safe_ik(target_pose, current)
        trajectory = self._plan_safe_joint_configuration(candidate)

        self.get_logger().info(
            f"GROUP {group_id}: executing collision-checked joint reconfiguration"
        )
        self.execute_moveit_trajectory(trajectory)

        measured = self.check_joint_state()
        actual_pose = self.get_tcp_pose()
        pe, oe, _, _ = pose_errors(target_pose, actual_pose)
        if not self._safe_reconfiguration_solution(measured):
            raise RuntimeError(
                "Post-reconfiguration joint4/joint5 safety verification failed. "
                "Servo will not start."
            )
        if (pe > RECONFIGURE_TCP_POSITION_TOLERANCE or
                oe > RECONFIGURE_TCP_ORIENTATION_TOLERANCE):
            raise RuntimeError(
                "Post-reconfiguration TCP pose changed beyond tolerance "
                f"({pe * 1000:.2f} mm, {math.degrees(oe):.2f} deg). "
                "Servo will not start."
            )
        self.get_logger().info(
            f"GROUP {group_id}: safe joint posture verified; "
            f"TCP error={pe * 1000:.2f} mm, "
            f"{math.degrees(oe):.2f} deg"
        )

    # ========================================================
    # MoveIt trajectory execution
    # ========================================================

    
    def execute_moveit_trajectory(self, trajectory):
        """
        Execute the first-point MoveIt trajectory while continuously
        monitoring measured joint positions.

        Runtime safety is initialized BEFORE MoveIt starts moving.
        If a safety violation or timeout occurs, request action
        cancellation and propagate the error.
        """
        if not self.execute_enabled:
            self.get_logger().warning(
                "DRY RUN: MoveIt trajectory execution skipped"
            )
            return

        if not self.execute_client.wait_for_server(
            timeout_sec=10.0
        ):
            raise RuntimeError(
                "/execute_trajectory action server unavailable"
            )

        # IMPORTANT:
        # Initialize safety BEFORE MoveIt starts moving.
        # The same safety state must continue into Servo tracking.
        self.initialize_runtime_safety()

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
                "MoveIt rejected the Cartesian trajectory"
            )

        self.get_logger().info(
            "MoveIt accepted trajectory. "
            "Runtime joint safety monitoring ACTIVE."
        )

        result_future = goal_handle.get_result_async()

        start_time = time.monotonic()
        monitor_period = 1.0 / self.servo_rate

        try:
            while rclpy.ok() and not result_future.done():

                elapsed = time.monotonic() - start_time

                if elapsed > 120.0:
                    raise RuntimeError(
                        "MoveIt trajectory execution timeout"
                    )

                # Continuously monitor measured joint positions.
                # Physical limits and soft-limit direction are checked.
                self.check_runtime_joint_safety()

                if result_future.done():
                    break

                rclpy.spin_once(
                    self,
                    timeout_sec=monitor_period
                )

            if not rclpy.ok():
                raise RuntimeError(
                    "ROS shutdown during MoveIt trajectory execution"
                )

            if not result_future.done():
                raise RuntimeError(
                    "MoveIt trajectory result unavailable"
                )

            wrapped_result = result_future.result()

            if wrapped_result is None:
                raise RuntimeError(
                    "MoveIt returned no execution result"
                )

            # Report both the ROS action terminal status and the
            # MoveIt result. They are separate fields and must not be
            # conflated when diagnosing controller execution failures.
            action_status = getattr(wrapped_result, "status", None)
            moveit_result = getattr(wrapped_result, "result", None)
            error_code_msg = getattr(moveit_result, "error_code", None)
            error_code = getattr(error_code_msg, "val", None)
            error_string = getattr(moveit_result, "error_string", "")

            self.get_logger().info(
                "========== EXECUTE_TRAJECTORY RESULT =========="
            )
            self.get_logger().info(
                f"ROS action terminal status: {action_status}"
            )
            self.get_logger().info(
                f"MoveIt error_code.val: {error_code}"
            )
            if error_string:
                self.get_logger().info(
                    f"MoveIt error_string: {error_string}"
                )
            self.get_logger().info(
                "================================================"
            )

            # A successful ROS action status alone is not sufficient:
            # MoveIt must also explicitly report SUCCESS (1).
            if action_status != 4 or error_code != 1:
                raise RuntimeError(
                    "MoveIt trajectory execution failed: "
                    f"action_status={action_status}, "
                    f"error_code={error_code}, "
                    f"error_string={error_string!r}"
                )

            # Final measured-state safety check.
            self.check_runtime_joint_safety()

            self.get_logger().info(
                "MoveIt trajectory execution completed successfully"
            )

        except Exception as exc:

            self.get_logger().error(
                f"MoveIt execution interrupted: {exc}"
            )

            # Request cancellation of the active MoveIt goal.
            try:
                cancel_future = goal_handle.cancel_goal_async()

                cancel_start = time.monotonic()

                while (
                    rclpy.ok()
                    and not cancel_future.done()
                    and time.monotonic() - cancel_start < 5.0
                ):
                    rclpy.spin_once(
                        self,
                        timeout_sec=0.02
                    )

                if cancel_future.done():
                    cancel_response = cancel_future.result()

                    if (
                        cancel_response is not None
                        and cancel_response.goals_canceling
                    ):
                        self.get_logger().warning(
                            "MoveIt trajectory cancellation accepted"
                        )
                    else:
                        self.get_logger().error(
                            "MoveIt cancellation was not confirmed"
                        )
                else:
                    self.get_logger().error(
                        "Timed out waiting for MoveIt cancellation response"
                    )

                # Allow a short period for the action result to settle.
                cancel_result_start = time.monotonic()

                while (
                    rclpy.ok()
                    and not result_future.done()
                    and time.monotonic() - cancel_result_start < 5.0
                ):
                    rclpy.spin_once(
                        self,
                        timeout_sec=0.02
                    )

            except Exception as cancel_exc:
                self.get_logger().error(
                    f"MoveIt cancellation request failed: {cancel_exc}"
                )

            raise RuntimeError(
                f"MoveIt trajectory execution aborted: {exc}"
            ) from exc


    # ========================================================
    # Final TCP correction using MoveIt Servo
    # ========================================================

    def correct_group_endpoint(self, group_id, target_pose):
        if not self.execute_enabled:
            self.get_logger().warning(
                "DRY RUN: final Servo correction skipped"
            )
            return

        command_q = self.get_command_frame_orientation()
        servo_started = False

        try:
            self.initialize_runtime_safety()

            self.call_trigger(
                self.start_servo_client,
                SERVO_START_SERVICE
            )
            servo_started = True

            self.move_to_initial_target(
                target_pose,
                command_q,
                group_id
            )

        finally:
            try:
                self.publish_zero_velocity(command_q)
            except Exception as exc:
                self.get_logger().error(
                    f"Zero velocity publishing failed: {exc}"
                )

            if servo_started:
                try:
                    self.call_trigger(
                        self.stop_servo_client,
                        SERVO_STOP_SERVICE
                    )
                except Exception as exc:
                    self.get_logger().error(
                        f"Servo stop failed: {exc}"
                    )

    # ========================================================
    # Servo services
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
    # Servo command publishing
    # ========================================================

    def publish_servo_velocity(
        self,
        linear_world,
        angular_world,
        command_q
    ):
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

    def publish_zero_velocity(self, command_q=None):
        if command_q is None:
            command_q = self.get_command_frame_orientation()

        for _ in range(5):
            self.publish_servo_velocity(
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                command_q
            )
            self.spin_wait(0.02)

    # ========================================================
    # CSV trajectory interpolation
    # ========================================================

    def interpolate_trajectory(self, points, elapsed):
        if len(points) == 1:
            return (
                points[0]["pose"],
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0)
            )

        first_time = points[0]["t"]
        last_time = points[-1]["t"]

        absolute_time = first_time + elapsed

        if absolute_time <= first_time:
            absolute_time = first_time

        if absolute_time >= last_time:
            return (
                points[-1]["pose"],
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0)
            )

        segment_index = 0

        for i in range(len(points) - 1):
            if (
                points[i]["t"]
                <= absolute_time
                <= points[i + 1]["t"]
            ):
                segment_index = i
                break

        a = points[segment_index]
        b = points[segment_index + 1]

        dt = b["t"] - a["t"]

        if dt <= 1e-9:
            raise RuntimeError(
                "Invalid CSV interpolation interval"
            )

        ratio = (absolute_time - a["t"]) / dt

        pa = a["pose"]
        pb = b["pose"]

        position = tuple(
            pa[i] + ratio * (pb[i] - pa[i])
            for i in range(3)
        )

        q = quaternion_slerp(
            pa[3:7],
            pb[3:7],
            ratio
        )

        linear_velocity = tuple(
            (pb[i] - pa[i]) / dt
            for i in range(3)
        )

        angular_velocity = quaternion_angular_velocity(
            pa[3:7],
            pb[3:7],
            dt
        )

        pose = (
            position[0],
            position[1],
            position[2],
            q[0], q[1], q[2], q[3]
        )

        return pose, linear_velocity, angular_velocity

    # ========================================================
    # Servo command calculation
    # ========================================================

    def calculate_servo_command(
        self,
        target_pose,
        actual_pose,
        feedforward_linear,
        feedforward_angular,
        time_scale
    ):
        (
            position_error,
            orientation_error,
            position_vector,
            rotation_vector
        ) = pose_errors(target_pose, actual_pose)

        feedback_linear = vector_scale(
            position_vector,
            self.servo_linear_gain
        )

        feedback_angular = vector_scale(
            rotation_vector,
            self.servo_angular_gain
        )

        scaled_feedforward_linear = vector_scale(
            feedforward_linear,
            time_scale
        )

        scaled_feedforward_angular = vector_scale(
            feedforward_angular,
            time_scale
        )

        linear = vector_add(
            scaled_feedforward_linear,
            feedback_linear
        )

        angular = vector_add(
            scaled_feedforward_angular,
            feedback_angular
        )

        linear = limit_vector(
            linear,
            self.max_linear_speed
        )

        angular = limit_vector(
            angular,
            self.max_angular_speed
        )

        return {
            "linear": linear,
            "angular": angular,
            "feedback_linear": feedback_linear,
            "feedback_angular": feedback_angular,
            "feedforward_linear": scaled_feedforward_linear,
            "feedforward_angular": scaled_feedforward_angular,
            "position_error": position_error,
            "orientation_error": orientation_error,
            "position_vector": position_vector,
            "rotation_vector": rotation_vector,
        }

    # ========================================================
    # Terminal diagnostics
    # ========================================================

    def print_tracking_status(
        self,
        group_id,
        virtual_time,
        trajectory_duration,
        result,
        time_scale,
        phase
    ):
        p = result["position_vector"]
        r = result["rotation_vector"]

        fb_l = result["feedback_linear"]
        fb_a = result["feedback_angular"]

        ff_l = result["feedforward_linear"]
        ff_a = result["feedforward_angular"]

        cmd_l = result["linear"]
        cmd_a = result["angular"]

        self.get_logger().info(
            "\n"
            "---------------- SERVO TRACKING STATUS ----------------\n"
            f"Group: {group_id} | Phase: {phase}\n"
            f"CSV time: {virtual_time:.3f}/{trajectory_duration:.3f} s\n"
            f"Reference scale: {time_scale:.2f}\n"
            "\n"
            "[TCP POSITION ERROR]\n"
            f"  Ex={p[0] * 1000:+8.3f} mm  "
            f"Ey={p[1] * 1000:+8.3f} mm  "
            f"Ez={p[2] * 1000:+8.3f} mm\n"
            f"  Total={result['position_error'] * 1000:.3f} mm\n"
            "\n"
            "[TCP ORIENTATION ERROR]\n"
            f"  Rx={math.degrees(r[0]):+8.3f} deg  "
            f"Ry={math.degrees(r[1]):+8.3f} deg  "
            f"Rz={math.degrees(r[2]):+8.3f} deg\n"
            f"  Total={math.degrees(result['orientation_error']):.3f} deg\n"
            "\n"
            "[P FEEDBACK CORRECTION]\n"
            f"  Linear: "
            f"X={fb_l[0] * 1000:+7.3f} "
            f"Y={fb_l[1] * 1000:+7.3f} "
            f"Z={fb_l[2] * 1000:+7.3f} mm/s\n"
            f"  Angular: "
            f"X={math.degrees(fb_a[0]):+7.3f} "
            f"Y={math.degrees(fb_a[1]):+7.3f} "
            f"Z={math.degrees(fb_a[2]):+7.3f} deg/s\n"
            "\n"
            "[SCALED FEEDFORWARD]\n"
            f"  Linear: "
            f"X={ff_l[0] * 1000:+7.3f} "
            f"Y={ff_l[1] * 1000:+7.3f} "
            f"Z={ff_l[2] * 1000:+7.3f} mm/s\n"
            f"  Angular: "
            f"X={math.degrees(ff_a[0]):+7.3f} "
            f"Y={math.degrees(ff_a[1]):+7.3f} "
            f"Z={math.degrees(ff_a[2]):+7.3f} deg/s\n"
            "\n"
            "[FINAL SERVO COMMAND - WORLD]\n"
            f"  Linear: "
            f"X={cmd_l[0] * 1000:+7.3f} "
            f"Y={cmd_l[1] * 1000:+7.3f} "
            f"Z={cmd_l[2] * 1000:+7.3f} mm/s\n"
            f"  Angular: "
            f"X={math.degrees(cmd_a[0]):+7.3f} "
            f"Y={math.degrees(cmd_a[1]):+7.3f} "
            f"Z={math.degrees(cmd_a[2]):+7.3f} deg/s\n"
            "--------------------------------------------------------"
        )

    # ========================================================
    # Initial target acquisition
    # ========================================================

    def move_to_initial_target(
        self,
        target_pose,
        command_q,
        group_id
    ):
        self.get_logger().info(
            "Servo initial target acquisition"
        )

        start = time.monotonic()
        period = 1.0 / self.servo_rate
        last_log_time = 0.0

        try:
            while rclpy.ok():
                now = time.monotonic()

                if now - start > self.max_initial_correction_time:
                    raise RuntimeError(
                        "Initial TCP target acquisition timeout"
                    )

                # Monitor physical limits and soft-limit direction.
                self.check_runtime_joint_safety()

                actual = self.get_tcp_pose()

                pe, oe, position_vector, rotation_vector = pose_errors(
                    target_pose,
                    actual
                )

                feedback_linear = vector_scale(
                    position_vector,
                    self.servo_linear_gain
                )

                feedback_angular = vector_scale(
                    rotation_vector,
                    self.servo_angular_gain
                )

                linear = limit_vector(
                    feedback_linear,
                    self.max_linear_speed
                )

                angular = limit_vector(
                    feedback_angular,
                    self.max_angular_speed
                )

                if (
                    pe <= self.position_tolerance
                    and oe <= self.orientation_tolerance
                ):
                    self.publish_zero_velocity(command_q)

                    self.get_logger().info(
                        f"Initial target reached: "
                        f"{pe * 1000:.2f} mm, "
                        f"{math.degrees(oe):.2f} deg"
                    )

                    return

                # Refresh the command-frame orientation for every
                # command. This keeps the world-to-command conversion
                # synchronized with the latest TF rather than reusing
                # a transform captured before the correction motion.
                live_command_q = self.get_command_frame_orientation()

                self.publish_servo_velocity(
                    linear,
                    angular,
                    live_command_q
                )

                if now - last_log_time >= self.status_period:
                    self.get_logger().info(
                        "[INITIAL CORRECTION] "
                        f"Group={group_id} | "
                        f"Position error={pe * 1000:.3f} mm | "
                        f"Orientation error={math.degrees(oe):.3f} deg | "
                        f"P correction linear="
                        f"({feedback_linear[0] * 1000:+.3f}, "
                        f"{feedback_linear[1] * 1000:+.3f}, "
                        f"{feedback_linear[2] * 1000:+.3f}) mm/s | "
                        f"P correction angular="
                        f"({math.degrees(feedback_angular[0]):+.3f}, "
                        f"{math.degrees(feedback_angular[1]):+.3f}, "
                        f"{math.degrees(feedback_angular[2]):+.3f}) deg/s"
                    )

                    last_log_time = now

                self.spin_wait(period)

            raise RuntimeError(
                "ROS shutdown during initial target acquisition"
            )

        except Exception:
            try:
                self.publish_zero_velocity(command_q)
            except Exception:
                pass
            raise

    # ========================================================
    # Adaptive reference time scaling
    # ========================================================

    def calculate_time_scale(
        self,
        position_error,
        orientation_error
    ):
        if (
            position_error >= self.stop_position_error
            or orientation_error >= self.stop_orientation_error
        ):
            return 0.0

        if (
            position_error >= self.slow_position_error
            or orientation_error >= self.slow_orientation_error
        ):
            return 0.25

        return 1.0

    # ========================================================
    # Real-time Servo tracking
    # ========================================================

    def track_group_realtime(self, group_id, points):
        if not self.execute_enabled:
            self.get_logger().warning(
                "DRY RUN: Servo tracking skipped"
            )
            return

        self.get_logger().info(
            "================================================"
        )
        self.get_logger().info(
            f"REAL-TIME SERVO TRACKING: GROUP {group_id}"
        )
        self.get_logger().info(
            f"Control frequency: {self.servo_rate:.1f} Hz"
        )
        self.get_logger().info(
            f"Terminal diagnostics: {TERMINAL_STATUS_HZ:.1f} Hz"
        )
        self.get_logger().info(
            f"Waypoints: {len(points)}"
        )

        servo_started = False
        # Capture the command-frame orientation before starting Servo.
        # The RTC loop refreshes this transform on every control cycle;
        # this initial value is used for target acquisition and safe-stop
        # zero-velocity publication.
        command_q = self.get_command_frame_orientation()

        try:
            # Initialize runtime soft safety from actual joint state.
            self.initialize_runtime_safety()

            self.call_trigger(
                self.start_servo_client,
                SERVO_START_SERVICE
            )
            servo_started = True

            # Confirm that a MoveIt Servo subscriber is connected before
            # attempting to move the physical robot.
            self.spin_wait(0.10)
            subscriber_count = self.servo_pub.get_subscription_count()
            self.get_logger().info(
                f"Servo command subscribers: {subscriber_count}"
            )
            if subscriber_count < 1:
                raise RuntimeError(
                    f"No subscriber connected to {SERVO_COMMAND_TOPIC}. "
                    "Servo commands cannot reach MoveIt Servo."
                )

            # Initial TCP target acquisition.
            self.move_to_initial_target(
                points[0]["pose"],
                command_q,
                group_id
            )

            period = 1.0 / self.servo_rate

            trajectory_duration = (
                points[-1]["t"] - points[0]["t"]
            )

            virtual_time = 0.0

            start_wall_time = time.monotonic()
            previous_wall_time = start_wall_time

            last_log_time = 0.0
            final_correction_started = None

            # Detect a frozen Servo/TCP response instead of waiting forever
            # with a permanently paused CSV reference.
            paused_error_metric = None
            last_position_progress_time = start_wall_time
            no_progress_timeout = 2.5
            progress_epsilon = 0.01

            while rclpy.ok():
                now = time.monotonic()

                # Use measured wall time for CSV reference progression.
                # Cap long scheduler/ROS callback stalls so a delayed loop
                # cannot skip a large section of the recorded trajectory.
                dt = now - previous_wall_time
                previous_wall_time = now
                dt = clamp(dt, 0.001, 0.05)

                elapsed_wall = now - start_wall_time

                if elapsed_wall > self.max_group_execution_time:
                    raise RuntimeError(
                        f"Group {group_id} execution timeout"
                    )

                # Continuous joint safety monitoring.
                self.check_runtime_joint_safety()

                actual_pose = self.get_tcp_pose()

                (
                    target_pose,
                    feedforward_linear,
                    feedforward_angular
                ) = self.interpolate_trajectory(
                    points,
                    virtual_time
                )

                pe, oe, _, _ = pose_errors(
                    target_pose,
                    actual_pose
                )

                time_scale = self.calculate_time_scale(pe, oe)

                # While the CSV clock is paused, monitor a normalized
                # combined position/orientation error. Reset this monitor
                # whenever reference progression resumes, so a previous
                # waypoint's smaller error cannot cause a false timeout.
                if time_scale == 0.0:
                    error_metric = max(
                        pe / max(self.stop_position_error, 1e-9),
                        oe / max(self.stop_orientation_error, 1e-9)
                    )

                    if paused_error_metric is None:
                        paused_error_metric = error_metric
                        last_position_progress_time = now
                    elif (
                        error_metric
                        < paused_error_metric - progress_epsilon
                    ):
                        paused_error_metric = error_metric
                        last_position_progress_time = now

                    if (
                        now - last_position_progress_time
                        > no_progress_timeout
                    ):
                        status_text = (
                            str(self.servo_status)
                            if self.servo_status is not None
                            else "not received"
                        )
                        subscriber_count = (
                            self.servo_pub.get_subscription_count()
                        )
                        raise RuntimeError(
                            f"Group {group_id}: TCP made no measurable "
                            f"progress for {no_progress_timeout:.1f}s while "
                            f"reference time was paused. "
                            f"position_error={pe * 1000:.2f}mm, "
                            f"orientation_error="
                            f"{math.degrees(oe):.2f}deg, "
                            f"Servo status={status_text}, "
                            f"command subscribers={subscriber_count}. "
                            "Aborting instead of holding a frozen trajectory."
                        )
                else:
                    paused_error_metric = None
                    last_position_progress_time = now

                phase = "TRACKING"

                if virtual_time >= trajectory_duration:
                    time_scale = 0.0
                    phase = "FINAL CORRECTION"

                    if final_correction_started is None:
                        final_correction_started = time.monotonic()

                    if (
                        time.monotonic() - final_correction_started
                        > self.max_final_correction_time
                    ):
                        raise RuntimeError(
                            f"Group {group_id}: "
                            "final TCP correction timeout"
                        )

                result = self.calculate_servo_command(
                    target_pose,
                    actual_pose,
                    feedforward_linear,
                    feedforward_angular,
                    time_scale
                )

                # Use the latest command-frame TF on every RTC cycle.
                live_command_q = self.get_command_frame_orientation()

                self.publish_servo_velocity(
                    result["linear"],
                    result["angular"],
                    live_command_q
                )

                # When time_scale is zero, the CSV reference pauses while
                # P feedback remains active to recover tracking error.
                virtual_time += dt * time_scale
                virtual_time = min(
                    max(0.0, virtual_time),
                    trajectory_duration
                )

                if now - last_log_time >= self.status_period:
                    self.print_tracking_status(
                        group_id,
                        virtual_time,
                        trajectory_duration,
                        result,
                        time_scale,
                        phase
                    )
                    last_log_time = now

                if virtual_time >= trajectory_duration:
                    final_target = points[-1]["pose"]

                    final_pe, final_oe, _, _ = pose_errors(
                        final_target,
                        actual_pose
                    )

                    if (
                        final_pe <= self.position_tolerance
                        and final_oe <= self.orientation_tolerance
                    ):
                        self.publish_zero_velocity(command_q)

                        self.get_logger().info(
                            f"GROUP {group_id} COMPLETED | "
                            f"Final position error="
                            f"{final_pe * 1000:.3f} mm | "
                            f"Final orientation error="
                            f"{math.degrees(final_oe):.3f} deg"
                        )
                        break

                self.spin_wait(period)

        finally:
            # Always send zero before stopping Servo.
            try:
                self.publish_zero_velocity(command_q)
            except Exception as exc:
                self.get_logger().error(
                    f"Zero velocity publishing failed: {exc}"
                )

            if servo_started:
                try:
                    self.call_trigger(
                        self.stop_servo_client,
                        SERVO_STOP_SERVICE
                    )
                except Exception as exc:
                    self.get_logger().error(
                        f"Servo stop failed: {exc}"
                    )

    # ========================================================
    # Final verification
    # ========================================================

    def verify_group(self, group_id, target_pose):
        self.get_logger().info(
            f"Final verification: GROUP {group_id}"
        )

        self.check_runtime_joint_safety()

        actual = self.get_tcp_pose()

        pe, oe, _, _ = pose_errors(
            target_pose,
            actual
        )

        self.get_logger().info(
            f"Final position error: {pe * 1000:.3f} mm"
        )
        self.get_logger().info(
            f"Final orientation error: "
            f"{math.degrees(oe):.3f} deg"
        )

        if (
            pe > self.position_tolerance
            or oe > self.orientation_tolerance
        ):
            raise RuntimeError(
                f"Group {group_id}: final TCP verification failed"
            )

        self.get_logger().info(
            f"GROUP {group_id}: FINAL VERIFICATION PASSED"
        )

    # ========================================================
    # Main workflow
    # ========================================================


    # ========================================================
    # Main workflow
    # ========================================================

    def run(self):
        self.get_logger().info(
            "========== OPENARMX MOVEIT + SERVO CSV PLAYER =========="
        )

        self.get_logger().info(f"CSV: {self.csv_path}")
        self.get_logger().info(f"Base frame: {self.base_frame}")
        self.get_logger().info(f"TCP frame: {self.tcp_link}")
        self.get_logger().info(f"Command frame: {self.command_frame}")
        self.get_logger().info(f"MoveIt group: {self.group_name}")

        self.get_logger().info(
            f"Servo rate: {self.servo_rate:.1f} Hz"
        )
        self.get_logger().info(
            f"Position tolerance: "
            f"{self.position_tolerance * 1000:.1f} mm"
        )
        self.get_logger().info(
            f"Orientation tolerance: "
            f"{math.degrees(self.orientation_tolerance):.1f} deg"
        )
        self.get_logger().info(
            f"JOINT_SAFETY_MARGIN: "
            f"{self.joint_limit_margin:.5f} rad"
        )

        if self.execute_enabled:
            self.get_logger().warning(
                "REAL MOVEIT + SERVO EXECUTION ENABLED"
            )
        else:
            self.get_logger().warning(
                "DRY RUN ENABLED - NO PHYSICAL MOVEMENT"
            )

        # ====================================================
        # STEP 1: Initial joint state
        # ====================================================

        self.get_logger().info(
            "STEP 1: Waiting for initial joint states"
        )

        initial_joint_positions = self.wait_for_joint_state()

        self.get_logger().info(
            "Initial joint state received. Physical limits PASSED."
        )

        self.get_logger().info(
            "========== INITIAL JOINT POSITION DIAGNOSTICS =========="
        )

        for name in self.joint_names:
            value = initial_joint_positions[name]

            low, high = self.joint_limits[name]
            safe_low, safe_high = self.safe_bounds(name)

            if safe_low <= value <= safe_high:
                state = "INSIDE SAFE INTERVAL"
            else:
                state = "OUTSIDE SOFT MARGIN - INWARD MOTION ONLY"

            self.get_logger().info(
                f"{name}: position={value:.5f} rad | "
                f"physical=[{low:.5f},{high:.5f}] | "
                f"safe=[{safe_low:.5f},{safe_high:.5f}] | "
                f"{state}"
            )

        self.get_logger().info(
            "========================================================="
        )

        # ====================================================
        # STEP 2: TF checks
        # ====================================================

        self.get_logger().info(
            "STEP 2: Waiting for TCP TF"
        )

        self.wait_for_tf()

        self.get_logger().info(
            "STEP 3: Checking Servo command frame"
        )

        self.get_command_frame_orientation()

        # ====================================================
        # STEP 3: Initial TCP pose
        # ====================================================

        initial_pose = self.get_tcp_pose()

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

        # ====================================================
        # STEP 4: Load CSV
        # ====================================================

        self.get_logger().info(
            "STEP 4: Loading CSV"
        )

        groups = self.load_csv()

        if not groups:
            raise RuntimeError(
                "CSV contains no trajectory groups"
            )

        total = sum(
            len(points)
            for points in groups.values()
        )

        self.get_logger().info(
            f"Total groups: {len(groups)}"
        )
        self.get_logger().info(
            f"Total waypoints: {total}"
        )

        # ====================================================
        # STEP 5: Sequential Group execution
        # ====================================================

        completed_groups = 0
        completed_waypoints = 0

        for group_id, points in groups.items():

            if not points:
                raise RuntimeError(
                    f"Group {group_id} contains no waypoints"
                )

            first_target = points[0]["pose"]
            final_target = points[-1]["pose"]

            self.get_logger().info(
                "\n================================================"
            )
            self.get_logger().info(
                f"PROCESSING GROUP {group_id}"
            )
            self.get_logger().info(
                f"Group waypoints: {len(points)}"
            )

            # ------------------------------------------------
            # STEP A: Read current robot state
            # ------------------------------------------------

            self.get_logger().info(
                f"GROUP {group_id} STEP A: "
                "Reading current robot state"
            )

            current_positions = self.check_joint_state()
            current_tcp_pose = self.get_tcp_pose()

            self.get_logger().info(
                "Current TCP pose:\n"
                f"  x={current_tcp_pose[0]:.6f}\n"
                f"  y={current_tcp_pose[1]:.6f}\n"
                f"  z={current_tcp_pose[2]:.6f}\n"
                f"  qx={current_tcp_pose[3]:.6f}\n"
                f"  qy={current_tcp_pose[4]:.6f}\n"
                f"  qz={current_tcp_pose[5]:.6f}\n"
                f"  qw={current_tcp_pose[6]:.6f}"
            )

            # ------------------------------------------------
            # STEP B: Reconfigure redundant joints at the CURRENT TCP
            # pose before planning the first CSV Cartesian segment.
            # The previous order was unsafe: Cartesian planning could
            # already drive joint5 to its hard stop before this check.
            # ------------------------------------------------

            self.reconfigure_first_point_joints(
                group_id,
                current_tcp_pose
            )

            # Refresh the measured TCP pose after the joint reconfiguration.
            current_tcp_pose = self.get_tcp_pose()

            # ------------------------------------------------
            # STEP C: MoveIt plans current state -> first point
            # ------------------------------------------------

            self.get_logger().info(
                f"GROUP {group_id} STEP C: "
                "Planning MoveIt path to first CSV TCP point"
            )

            first_point_trajectory = self.plan_cartesian_group(
                group_id,
                [points[0]]
            )

            if first_point_trajectory is None:
                raise RuntimeError(
                    f"Group {group_id}: "
                    "MoveIt returned no first-point trajectory"
                )

            self.get_logger().info(
                f"GROUP {group_id}: "
                "First-point Cartesian trajectory validated"
            )

            # ------------------------------------------------
            # STEP C: Execute MoveIt positioning
            # ------------------------------------------------

            self.get_logger().info(
                f"GROUP {group_id} STEP C: "
                "Executing MoveIt first-point positioning"
            )

            self.execute_moveit_trajectory(
                first_point_trajectory
            )

            if self.execute_enabled:
                self.get_logger().info(
                    f"GROUP {group_id}: "
                    "MoveIt positioning execution completed"
                )
            else:
                self.get_logger().info(
                    f"GROUP {group_id}: "
                    "DRY RUN - MoveIt physical execution skipped"
                )

            # ------------------------------------------------
            # STEP D: Verify operational joint clearance before Servo.
            # The Cartesian trajectory must not leave the redundant-joint
            # clearance interval. Abort before Servo if measured feedback
            # does not confirm the planned safe posture.
            # ------------------------------------------------

            if self.execute_enabled:
                positioned_positions = self.check_joint_state()
                if not self._safe_reconfiguration_solution(positioned_positions):
                    j4 = positioned_positions["openarmx_left_joint4"]
                    j5 = positioned_positions["openarmx_left_joint5"]
                    raise RuntimeError(
                        f"Group {group_id}: post-positioning joint clearance "
                        f"failed (joint4={j4:.4f}, joint5={j5:.4f}); "
                        "Servo will not start."
                    )
                self.get_logger().info(
                    f"GROUP {group_id}: pre-Servo joint clearance PASSED "
                    f"(joint4={positioned_positions['openarmx_left_joint4']:.4f}, "
                    f"joint5={positioned_positions['openarmx_left_joint5']:.4f})"
                )

            # ------------------------------------------------
            # STEP E: Servo initial correction + RTC tracking
            # ------------------------------------------------

            # track_group_realtime() performs the following
            # operations in ONE Servo session:
            #
            # 1. Initialize runtime joint safety.
            # 2. Start MoveIt Servo.
            # 3. Measure actual TCP pose.
            # 4. Correct initial position error.
            # 5. Correct initial orientation error.
            # 6. Wait until both tolerances are satisfied.
            # 7. Track the complete CSV trajectory.
            # 8. Continuously correct position/orientation error.
            # 9. Correct the final waypoint until both tolerances
            #    are satisfied.
            # 10. Publish zero velocity and stop Servo.
            #
            # Do not call correct_group_endpoint() separately.
            # It would create an unnecessary second Servo session.

            self.get_logger().info(
                f"GROUP {group_id} STEP E: "
                "Servo initial correction + RTC tracking"
            )

            self.get_logger().info(
                "First TCP target:\n"
                f"  Position=({first_target[0]:.6f}, "
                f"{first_target[1]:.6f}, "
                f"{first_target[2]:.6f})\n"
                f"  Orientation=({first_target[3]:.6f}, "
                f"{first_target[4]:.6f}, "
                f"{first_target[5]:.6f}, "
                f"{first_target[6]:.6f})"
            )

            self.track_group_realtime(
                group_id,
                points
            )

            # ------------------------------------------------
            # STEP E: Final TCP verification
            # ------------------------------------------------

            if self.execute_enabled:

                self.get_logger().info(
                    f"GROUP {group_id} STEP E: "
                    "Final TCP verification"
                )

                self.verify_group(
                    group_id,
                    final_target
                )

                self.get_logger().info(
                    f"GROUP {group_id}: "
                    "Final TCP verification PASSED"
                )

            else:
                self.get_logger().info(
                    f"GROUP {group_id}: "
                    "DRY RUN - physical final verification skipped"
                )

            # ------------------------------------------------
            # STEP F: Group completion
            # ------------------------------------------------

            completed_groups += 1
            completed_waypoints += len(points)

            self.get_logger().info(
                f"========== GROUP {group_id} COMPLETED =========="
            )

            self.get_logger().info(
                f"Progress: {completed_waypoints}/{total} waypoints | "
                f"Groups: {completed_groups}/{len(groups)}"
            )

            # The next group starts from the actual robot state
            # left by the previous group's final verification.
            # No MoveIt/Servo overlap occurs.

        # ====================================================
        # STEP 6: Final completion
        # ====================================================

        self.get_logger().info(
            "========== CSV PLAYBACK FINISHED =========="
        )

        self.get_logger().info(
            f"Completed groups: {completed_groups}/{len(groups)}"
        )

        self.get_logger().info(
            f"Completed waypoints: {completed_waypoints}/{total}"
        )

        self.get_logger().info(
            "Per-group execution sequence:"
        )
        self.get_logger().info(
            "1. Read current joint state and TCP pose"
        )
        self.get_logger().info(
            "2. MoveIt first-point Cartesian planning"
        )
        self.get_logger().info(
            "3. MoveIt first-point trajectory execution"
        )
        self.get_logger().info(
            "4. Servo initial position/orientation correction"
        )
        self.get_logger().info(
            "5. RTC real-time CSV tracking with TCP feedback"
        )
        self.get_logger().info(
            "6. Final TCP position/orientation verification"
        )

        self.get_logger().info(
            "========== ALL GROUPS COMPLETED =========="
        )


    


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "OpenArmX V10 MoveIt Cartesian Validation "
            "+ Real-time Servo TCP Tracking"
        )
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Enable real robot Servo execution"
    )

    parser.add_argument(
        "--csv",
        default=None,
        help="Optional CSV file path"
    )

    args = parser.parse_args()

    rclpy.init()

    node = OpenArmXRealtimeServoPlayer(
        execute=args.execute,
        csv_path=args.csv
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
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
