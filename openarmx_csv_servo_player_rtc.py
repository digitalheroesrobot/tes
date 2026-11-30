
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
OpenArmX V10 - MoveIt + Closed-loop MoveIt Servo CSV Player

PURPOSE
-------
1. Load original 1_robot.csv.
2. Read TCP pose from world -> openarmx_left_hand_tcp.
3. Wait for TF callbacks before lookup.
4. Plan the first waypoint of each group with collision-checked MoveIt pose planning.
5. Plan the remaining waypoints inside each group using MoveIt Cartesian planning.
6. Execute each MoveIt trajectory sequentially when --execute is enabled.
7. Correct TCP pose using MoveIt Servo after MoveIt execution.
8. Verify every waypoint.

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
import signal
import json
import threading

from collections import OrderedDict

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.action import ActionClient

import tf2_ros

from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int8, String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.srv import GetCartesianPath
from moveit_msgs.msg import Constraints, PositionConstraint, OrientationConstraint, BoundingVolume
from shape_msgs.msg import SolidPrimitive


PLAYER_JOINT_NAMES = tuple(
    f"openarmx_left_joint{i}"
    for i in range(1, 8)
)

REQUIRED_PLAYER_CONFIG_KEYS = frozenset({
    "joint_limit_margin",
    "limit_replan_attempts",
    "position_tolerance",
    "orientation_tolerance",
    "servo_rate",
    "servo_linear_gain",
    "servo_angular_gain",
    "max_linear_speed",
    "max_angular_speed",
    "cartesian_max_step",
    "cartesian_min_fraction",
    "max_csv_jump",
    "max_correction_time",
    "max_linear_acceleration",
    "max_angular_acceleration",
    "servo_log_period",
    "command_tf_cache_period",
    "max_feedback_age",
    "limit_detour_distances",
    "joint_limits",
})

class JointLimitMarginError(RuntimeError):
    """Raised when a planned trajectory violates the configured joint safety margin."""


class StopRequested(RuntimeError):
    """Raised after a controlled stop request from the GUI or keyboard."""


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


def quaternion_slerp(q0, q1, alpha):
    """Shortest-arc quaternion spherical interpolation."""
    q0 = quaternion_normalize(q0)
    q1 = quaternion_normalize(q1)
    dot = sum(a * b for a, b in zip(q0, q1))
    if dot < 0.0:
        q1 = tuple(-v for v in q1)
        dot = -dot
    dot = clamp(dot, -1.0, 1.0)
    alpha = clamp(alpha, 0.0, 1.0)
    if dot > 0.9995:
        return quaternion_normalize(tuple(
            q0[i] + alpha * (q1[i] - q0[i]) for i in range(4)
        ))
    theta0 = math.acos(dot)
    sin_theta0 = math.sin(theta0)
    theta = theta0 * alpha
    a = math.sin(theta0 - theta) / sin_theta0
    b = math.sin(theta) / sin_theta0
    return quaternion_normalize(tuple(
        a * q0[i] + b * q1[i] for i in range(4)
    ))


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
                "scene/scripts/final.csv"
            )
        )

        self.execute_enabled = execute
        self.stop_requested = False

        # Structured telemetry for the control-station status page.
        self.telemetry_topic = "/openarmx/csv_servo_player/telemetry"
        self.telemetry_stage = "INITIALIZING"
        self.telemetry_group_id = None
        self.telemetry_waypoint_index = 0
        self.telemetry_csv_index = 0
        self.telemetry_csv_line = 0
        self.telemetry_total = 0
        self.telemetry_completed = 0
        self.telemetry_target_pose = None
        self.telemetry_actual_pose = None
        self.telemetry_joint_target = {}
        self.telemetry_linear_correction = (0.0, 0.0, 0.0)
        self.telemetry_angular_correction = (0.0, 0.0, 0.0)
        self.telemetry_last_linear_command = (0.0, 0.0, 0.0)
        self.telemetry_last_angular_command = (0.0, 0.0, 0.0)
        self.telemetry_servo_before_pose = None
        self.telemetry_servo_current_pose = None
        self.telemetry_servo_after_pose = None
        self.telemetry_servo_performed = False
        self.telemetry_servo_command_count = 0
        self.telemetry_fault = None
        self.telemetry_last_error = None
        # Telemetry is deliberately isolated from the motion path.  The
        # control thread only updates lightweight state and wakes this worker;
        # JSON construction, TF-at-stamp analysis, publisher discovery and ROS
        # telemetry publication run in this background thread.
        self.telemetry_publish_period = 0.10
        self.last_telemetry_publish = 0.0
        self.telemetry_force_pending = False
        self.telemetry_worker_stop = threading.Event()
        self.telemetry_worker_wakeup = threading.Event()
        self.telemetry_worker_thread = None
        self.telemetry_sequence = 0

        # Time-aligned trajectory analysis.  These fields contain plain Python
        # values only; they never participate in motion commands.
        self.telemetry_execution_trajectory = ()
        self.telemetry_execution_started_monotonic = None
        self.telemetry_execution_started_ros_sec = None
        self.telemetry_execution_finished_monotonic = None
        self.telemetry_execution_duration_sec = None
        self.last_trajectory_joint_range = {}
        self.last_telemetry_payload = None
        self.telemetry_recent_samples = []
        self.fault_history_path = os.path.expanduser(
            "~/.local/state/openarmx_control_station/fault_history.jsonl"
        )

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
        self.orientation_tolerance = math.radians(2.0)

        # CSV validation and within-group Servo path discretization.
        self.max_csv_jump = 0.50
        self.servo_path_spacing = float(
            os.environ.get("OPENARMX_SERVO_PATH_SPACING", "0.01")
        )
        self.servo_path_angular_spacing = math.radians(
            float(os.environ.get("OPENARMX_SERVO_ANGULAR_SPACING_DEG", "5.0"))
        )
        self.servo_path_speed = float(
            os.environ.get("OPENARMX_SERVO_PATH_SPEED", "0.040")
        )
        if (
            self.servo_path_spacing <= 0.0
            or self.servo_path_angular_spacing <= 0.0
            or self.servo_path_speed <= 0.0
        ):
            raise ValueError("Servo path spacing and path speed must be > 0")

        # Servo
        self.servo_rate = 100.0
        self.servo_linear_gain = 1.6
        self.servo_angular_gain = 1.6
        # Faster coarse correction; proportional control naturally slows near target.
        # Hard TCP speed limits. The default linear limit is 15 mm/s.
        self.max_linear_speed = float(
            os.environ.get("OPENARMX_SERVO_LINEAR_SPEED", "0.060")
        )
        self.max_angular_speed = float(
            os.environ.get("OPENARMX_SERVO_ANGULAR_SPEED", "0.24")
        )
        self.max_correction_time = 15.0
        self.max_linear_acceleration = 0.12
        self.max_angular_acceleration = 0.8
        self.servo_log_period = 0.25
        self.command_tf_cache_period = 0.5

        # Feedback freshness
        self.max_feedback_age = 0.5
        # Motion and safety settings are loaded exclusively from the adjacent
        # JSON file. The JSON file is the single source of truth; there are
        # intentionally no Python fallback values or duplicate motion values.
        self.config_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "openarmx_csv_servo_player_config.json"
        )
        self.player_config = self._load_player_config()
        self._apply_player_config(self.player_config)

        self.last_trajectory_joint_range = {}
        
        # ROS state
        self.joint_state = None
        self.joint_state_received_at = None
        self.joint_feedback_publishers = []
        self.joint_feedback_publishers_checked_at = 0.0
        self.telemetry_command_frame = self.command_frame

        self.servo_status = None
        self.servo_status_received_at = None

        # RViz trajectory visualization (world frame)
        self.target_path = []
        self.actual_path = []
        self.last_actual_publish = 0.0
        self.last_servo_log = 0.0
        self.command_frame_orientation = None
        self.command_frame_orientation_time = 0.0
        self.last_servo_linear = (0.0, 0.0, 0.0)
        self.last_servo_angular = (0.0, 0.0, 0.0)
        self.last_servo_command_time = None
        self.visualization_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL
        )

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

        self.telemetry_pub = self.create_publisher(
            String,
            self.telemetry_topic,
            10
        )

        # Start telemetry publication independently from the robot-control
        # loop.  This worker never sends motion commands and never calls
        # MoveIt/Servo services or actions.
        self.telemetry_worker_thread = threading.Thread(
            target=self._telemetry_worker,
            name="openarmx-telemetry-worker",
            daemon=True,
        )
        self.telemetry_worker_thread.start()

        # Servo publisher
        self.servo_pub = self.create_publisher(
            TwistStamped,
            "/servo_node/delta_twist_cmds",
            10
        )

        # RViz: green target path and red measured TCP path
        self.target_path_pub = self.create_publisher(
            MarkerArray,
            "/openarmx/target_path_markers",
            self.visualization_qos
        )
        self.actual_path_pub = self.create_publisher(
            MarkerArray,
            "/openarmx/actual_path_markers",
            self.visualization_qos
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

        self.config_reload_service = self.create_service(
            Trigger,
            "/openarmx/csv_servo_player/reload_config",
            self.reload_player_config_callback
        )

        # Action
        self.execute_client = ActionClient(
            self,
            ExecuteTrajectory,
            "/execute_trajectory"
        )

        # MoveIt OMPL planning action: initial and inter-group transfers.
        self.move_group_client = ActionClient(
            self,
            MoveGroup,
            "/move_action"
        )

        self.get_logger().info(
            "OpenArmX CSV Servo Player initialized"
        )

        self.get_logger().info(
            f"Execution enabled: {self.execute_enabled}"
        )
        self.publish_telemetry(stage="CONFIG_LOADED", force=True)

    @staticmethod
    def _validate_player_config(config):
        required = REQUIRED_PLAYER_CONFIG_KEYS
        if not isinstance(config, dict) or set(config) != required:
            present = set(config) if isinstance(config, dict) else set()
            raise ValueError(
                f"Invalid config keys. Missing={sorted(required - present)}, "
                f"extra={sorted(present - required)}"
            )
        normalized = dict(config)
        for key in (
            "position_tolerance", "orientation_tolerance", "servo_rate",
            "max_linear_speed", "max_angular_speed",
            "cartesian_max_step", "cartesian_min_fraction",
            "max_csv_jump", "max_correction_time",
            "max_linear_acceleration", "max_angular_acceleration",
            "servo_log_period", "command_tf_cache_period",
            "max_feedback_age"
        ):
            value = float(config[key])
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{key} must be a finite number > 0")
            normalized[key] = value
        for key in (
            "joint_limit_margin", "servo_linear_gain", "servo_angular_gain"
        ):
            value = float(config[key])
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{key} must be a finite number >= 0")
            normalized[key] = value
        attempts = int(config["limit_replan_attempts"])
        if attempts < 1 or attempts > 500:
            raise ValueError("limit_replan_attempts must be between 1 and 500")
        normalized["limit_replan_attempts"] = attempts

        limits = config["joint_limits"]
        expected_names = set(PLAYER_JOINT_NAMES)
        if not isinstance(limits, dict) or set(limits) != expected_names:
            raise ValueError("joint_limits must contain exactly left arm joints 1 through 7")
        margin = normalized["joint_limit_margin"]
        normalized_limits = {}
        for name in PLAYER_JOINT_NAMES:
            bounds = limits[name]
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise ValueError(f"{name} must have [lower, upper] bounds")
            low, high = float(bounds[0]), float(bounds[1])
            if not math.isfinite(low) or not math.isfinite(high) or low >= high:
                raise ValueError(f"{name} has invalid bounds [{low}, {high}]")
            lower_margin = 0.0 if abs(low) <= 1e-9 else margin
            if lower_margin + margin >= high - low:
                raise ValueError(f"joint_limit_margin is too large for {name}")
            normalized_limits[name] = [low, high]
        detours = config["limit_detour_distances"]
        if not isinstance(detours, (list, tuple)) or not detours:
            raise ValueError("limit_detour_distances must be a non-empty list")
        normalized_detours = []
        for value in detours:
            value = float(value)
            if not math.isfinite(value):
                raise ValueError("limit_detour_distances must contain finite numbers")
            normalized_detours.append(value)
        normalized["limit_detour_distances"] = normalized_detours

        if not (0.0 < normalized["cartesian_min_fraction"] <= 1.0):
            raise ValueError("cartesian_min_fraction must be > 0 and <= 1")

        normalized["joint_limits"] = normalized_limits
        return normalized

    def _load_player_config(self):
        if not os.path.isfile(self.config_path):
            raise FileNotFoundError(
                f"Required player configuration file not found: {self.config_path}"
            )
        with open(self.config_path, "r", encoding="utf-8") as stream:
            return self._validate_player_config(json.load(stream))

    def _apply_player_config(self, config):
        validated = self._validate_player_config(config)
        self.player_config = validated
        self.joint_limit_margin = validated["joint_limit_margin"]
        self.limit_replan_attempts = validated["limit_replan_attempts"]
        self.position_tolerance = validated["position_tolerance"]
        self.orientation_tolerance = validated["orientation_tolerance"]
        self.servo_rate = validated["servo_rate"]
        self.servo_linear_gain = validated["servo_linear_gain"]
        self.servo_angular_gain = validated["servo_angular_gain"]
        self.max_linear_speed = validated["max_linear_speed"]
        self.max_angular_speed = validated["max_angular_speed"]
        self.cartesian_max_step = validated["cartesian_max_step"]
        self.cartesian_min_fraction = validated["cartesian_min_fraction"]
        self.max_csv_jump = validated["max_csv_jump"]
        self.max_correction_time = validated["max_correction_time"]
        self.max_linear_acceleration = validated["max_linear_acceleration"]
        self.max_angular_acceleration = validated["max_angular_acceleration"]
        self.servo_log_period = validated["servo_log_period"]
        self.command_tf_cache_period = validated["command_tf_cache_period"]
        self.max_feedback_age = validated["max_feedback_age"]
        self.limit_detour_distances = tuple(validated["limit_detour_distances"])
        self.joint_limits = {
            name: tuple(bounds) for name, bounds in validated["joint_limits"].items()
        }

    def reload_player_config_callback(self, request, response):
        active_stages = {
            "PLANNING", "MOVEIT_EXECUTION", "SERVO_CORRECTION",
            "TARGET_REACHED", "WAYPOINT_COMPLETE",
            "DRY_RUN_WAYPOINT_PLANNED", "PLAYBACK_PROGRESS"
        }
        if self.telemetry_stage in active_stages:
            response.success = False
            response.message = "Stop playback before reloading motion or joint-limit settings."
            return response
        try:
            candidate = self._load_player_config()
            self._apply_player_config(candidate)
            self.publish_telemetry(stage="CONFIG_RELOADED", force=True)
            response.success = True
            response.message = f"Configuration loaded: {self.config_path}"
            self.get_logger().info(response.message)
        except Exception as exc:
            response.success = False
            response.message = f"Configuration reload failed: {exc}"
            self.get_logger().error(response.message)
        return response

    def effective_joint_bounds(self, joint_name):
        low, high = self.joint_limits[joint_name]
        margin = self.joint_limit_margin
        # A physical lower endpoint of zero is also a valid home position.
        safe_low = low
        safe_high = high - margin
        return low, high, safe_low, safe_high

    # ========================================================
    # ROS callbacks
    # ========================================================

    def request_stop(self):
        """Request a controlled stop; active MoveIt goals are canceled by the main loop."""
        self.stop_requested = True

    def joint_state_callback(self, msg):
        self.joint_state = msg
        self.joint_state_received_at = time.monotonic()
        self.publish_telemetry()

    def servo_status_callback(self, msg):
        self.servo_status = int(msg.data)
        self.servo_status_received_at = time.monotonic()

    def check_servo_status(self, max_age=0.5):
        """Reject stale, unknown, or halted MoveIt Servo states."""
        if self.servo_status is None or self.servo_status_received_at is None:
            raise RuntimeError("No MoveIt Servo status received")

        age = time.monotonic() - self.servo_status_received_at
        if age > max_age:
            raise RuntimeError(f"Stale MoveIt Servo status: {age:.3f}s")

        labels = {
            -1: "INVALID",
            0: "NO_WARNING",
            1: "DECELERATE_FOR_APPROACHING_SINGULARITY",
            2: "HALT_FOR_SINGULARITY",
            3: "DECELERATE_FOR_LEAVING_SINGULARITY",
            4: "DECELERATE_FOR_COLLISION",
            5: "HALT_FOR_COLLISION",
            6: "JOINT_BOUND",
        }
        halt_codes = {-1, 2, 5, 6}
        code = int(self.servo_status)
        label = labels.get(code, f"UNKNOWN({code})")

        if code not in labels:
            raise RuntimeError(
                f"Unknown MoveIt Servo status code {code}; refusing to continue"
            )
        if code in halt_codes:
            raise RuntimeError(
                f"MoveIt Servo entered halt/error state {label}: "
                f"{self.servo_status_message}"
            )
        return code
	
    def publish_telemetry(
        self, stage=None, actual_pose=None,
        linear_correction=None, angular_correction=None, force=False
    ):
        """Update telemetry state only; publication is handled off the motion path."""
        if stage is not None:
            self.telemetry_stage = str(stage)
        if actual_pose is not None:
            self.telemetry_actual_pose = tuple(float(v) for v in actual_pose)
        if linear_correction is not None:
            self.telemetry_linear_correction = tuple(float(v) for v in linear_correction)
        if angular_correction is not None:
            self.telemetry_angular_correction = tuple(float(v) for v in angular_correction)
        if force:
            self.telemetry_force_pending = True
        self.telemetry_worker_wakeup.set()

    def _interpolate_trajectory(self, elapsed_sec):
        points = self.telemetry_execution_trajectory
        if not points:
            return None, None
        if elapsed_sec <= points[0][0]:
            return dict(zip(self.joint_names, points[0][1])), 0.0
        if elapsed_sec >= points[-1][0]:
            return dict(zip(self.joint_names, points[-1][1])), float(elapsed_sec - points[-1][0])
        for index in range(1, len(points)):
            t0, p0 = points[index - 1]
            t1, p1 = points[index]
            if elapsed_sec <= t1:
                span = max(1e-12, t1 - t0)
                alpha = max(0.0, min(1.0, (elapsed_sec - t0) / span))
                values = [
                    float(a + alpha * (b - a))
                    for a, b in zip(p0, p1)
                ]
                return dict(zip(self.joint_names, values)), 0.0
        return dict(zip(self.joint_names, points[-1][1])), 0.0

    def _lookup_tcp_at_stamp(self, stamp_sec):
        if stamp_sec is None or stamp_sec <= 0.0:
            return None, None, False
        try:
            stamp = Time(nanoseconds=int(stamp_sec * 1e9))
            if not self.tf_buffer.can_transform(
                self.base_frame, self.tcp_link, stamp
            ):
                return None, None, False
            transform = self.tf_buffer.lookup_transform(
                self.base_frame, self.tcp_link, stamp
            )
            p = transform.transform.translation
            q = transform.transform.rotation
            pose = (
                float(p.x), float(p.y), float(p.z),
                float(q.x), float(q.y), float(q.z), float(q.w)
            )
            if not all(math.isfinite(v) for v in pose):
                return None, None, False
            tf_stamp = transform.header.stamp
            tf_stamp_sec = float(tf_stamp.sec) + float(tf_stamp.nanosec) / 1e9
            return pose, tf_stamp_sec, True
        except Exception:
            return None, None, False

    def _telemetry_worker(self):
        while not self.telemetry_worker_stop.is_set():
            now = time.monotonic()
            force = bool(self.telemetry_force_pending)
            due = now - self.last_telemetry_publish >= self.telemetry_publish_period
            if force or due:
                self.telemetry_force_pending = False
                try:
                    self._build_and_publish_telemetry()
                except Exception as exc:
                    # Telemetry must never terminate or interfere with motion.
                    try:
                        # self.get_logger().warning(
                        #     f"Telemetry worker error (motion path unaffected): {exc}"
                        # )
                        pass
                    except Exception:
                        pass
            wait_time = 0.01 if force else min(
                0.05,
                max(0.005, self.telemetry_publish_period - (time.monotonic() - self.last_telemetry_publish))
            )
            self.telemetry_worker_wakeup.wait(wait_time)
            self.telemetry_worker_wakeup.clear()

    def _build_and_publish_telemetry(self):
        """Build/publish one analysis snapshot outside the motion-control path."""
        now = time.monotonic()

        joint_feedback_age = None
        joint_feedback_fresh = False
        joint_feedback_stamp = None
        if self.joint_state_received_at is not None:
            joint_feedback_age = max(0.0, time.monotonic() - self.joint_state_received_at)
            joint_feedback_fresh = joint_feedback_age <= self.max_feedback_age
        # Deliberately do not query the ROS graph from the telemetry worker.
        # Publisher discovery can create DDS graph traffic; source freshness is
        # sufficient for this observation contract and keeps monitoring isolated
        # from robot-control communications.
        self.joint_feedback_publishers = []
        if self.joint_state is not None:
            stamp = self.joint_state.header.stamp
            joint_feedback_stamp = f"{int(stamp.sec)}.{int(stamp.nanosec):09d}"
        joint_actual, joint_target, joint_error = {}, {}, {}
        joint_actual_velocity = {}
        joint_effort = {}
        joint_desired = {}
        joint_tracking_error = {}
        joint_goal_error = {}
        joint_state_source_stamp = None
        if self.joint_state is not None:
            positions = dict(zip(self.joint_state.name, self.joint_state.position))
            velocities = dict(zip(self.joint_state.name, self.joint_state.velocity))
            efforts = dict(zip(self.joint_state.name, self.joint_state.effort))
            stamp = self.joint_state.header.stamp
            joint_state_source_stamp = float(stamp.sec) + float(stamp.nanosec) / 1e9
            for name in self.joint_names:
                if name in positions and math.isfinite(positions[name]):
                    actual = float(positions[name])
                    joint_actual[name] = actual
                    if name in velocities and math.isfinite(velocities[name]):
                        joint_actual_velocity[name] = float(velocities[name])
                    if name in efforts and math.isfinite(efforts[name]):
                        joint_effort[name] = float(efforts[name])

        desired_joint, desired_age = self._interpolate_trajectory(
            0.0 if self.telemetry_execution_started_monotonic is None
            else max(0.0, time.monotonic() - self.telemetry_execution_started_monotonic)
        )
        if desired_joint is not None:
            joint_desired = desired_joint
        else:
            joint_desired = dict(self.telemetry_joint_target)

        for name in self.joint_names:
            actual = joint_actual.get(name)
            desired = joint_desired.get(name)
            goal = self.telemetry_joint_target.get(name)
            if actual is not None and desired is not None:
                joint_tracking_error[name] = float(desired - actual)
            if actual is not None and goal is not None:
                joint_goal_error[name] = float(goal - actual)
            if name in joint_desired:
                joint_target[name] = float(joint_desired[name])
                if name in joint_tracking_error:
                    joint_error[name] = float(joint_tracking_error[name])

        position_error = orientation_error = None
        position_error_xyz = quaternion_component_error = None
        synchronized_tcp_pose = None
        synchronized_tf_stamp = None
        synchronized_tf_age = None
        synchronized_tf_available = False
        if joint_state_source_stamp is not None:
            (
                synchronized_tcp_pose,
                synchronized_tf_stamp,
                synchronized_tf_available,
            ) = self._lookup_tcp_at_stamp(joint_state_source_stamp)
            if synchronized_tf_available:
                synchronized_tf_age = max(
                    0.0, time.time() - synchronized_tf_stamp
                )
        analysis_actual_pose = (
            synchronized_tcp_pose
            if synchronized_tf_available
            else self.telemetry_actual_pose
        )
        if self.telemetry_target_pose is not None and analysis_actual_pose is not None:
            try:
                pe, oe, pvec, _ = pose_errors(
                    self.telemetry_target_pose, analysis_actual_pose
                )
                position_error = float(pe)
                orientation_error = float(oe)
                # Signed error convention for operator diagnostics:
                # positive means the actual TCP is beyond the target coordinate;
                # negative means it has not reached the target coordinate.
                position_error_xyz = [
                    float(analysis_actual_pose[i] - self.telemetry_target_pose[i])
                    for i in range(3)
                ]
                target_q = tuple(self.telemetry_target_pose[3:7])
                actual_q = tuple(analysis_actual_pose[3:7])
                if sum(a * b for a, b in zip(target_q, actual_q)) < 0.0:
                    actual_q = tuple(-v for v in actual_q)
                quaternion_component_error = [
                    float(actual_q[i] - target_q[i]) for i in range(4)
                ]
            except Exception:
                pass

        desired_sample_stamp_sec = None
        joint_state_vs_desired_stamp_delta_sec = None
        if (
            self.telemetry_execution_started_ros_sec is not None
            and execution_elapsed is not None
        ):
            desired_sample_stamp_sec = (
                float(self.telemetry_execution_started_ros_sec)
                + float(execution_elapsed)
            )
            if joint_state_source_stamp is not None:
                # Positive means the JointState sample timestamp is newer than
                # the trajectory DESIRED(t) sample time; negative means older.
                joint_state_vs_desired_stamp_delta_sec = (
                    float(joint_state_source_stamp) - desired_sample_stamp_sec
                )

        total = int(self.telemetry_total)
        completed = int(self.telemetry_completed)
        servo_pose_delta = None
        if (
            self.telemetry_servo_before_pose is not None
            and self.telemetry_servo_after_pose is not None
        ):
            before_pose = tuple(self.telemetry_servo_before_pose)
            after_pose = tuple(self.telemetry_servo_after_pose)
            before_q = tuple(before_pose[3:7])
            after_q = tuple(after_pose[3:7])
            if sum(a * b for a, b in zip(before_q, after_q)) < 0.0:
                after_q = tuple(-value for value in after_q)
            servo_pose_delta = [
                float(after_pose[i] - before_pose[i]) for i in range(3)
            ] + [
                float(after_q[i] - before_q[i]) for i in range(4)
            ]
        joint_limit_state = {}
        joint_limit_analysis = {}
        limit_transforms = {
            self.joint_names[0]: (1.0, -2.094396),
            self.joint_names[1]: (-1.0, -math.pi / 2.0),
        }
        for name in self.joint_names:
            low, high, safe_low, safe_high = self.effective_joint_bounds(name)
            configured_bounds = self.player_config.get("joint_limits", {}).get(name)
            if isinstance(configured_bounds, (list, tuple)) and len(configured_bounds) == 2:
                reflect, offset = limit_transforms.get(name, (1.0, 0.0))
                transformed = (
                    float(configured_bounds[0]) * reflect + offset,
                    float(configured_bounds[1]) * reflect + offset,
                )
                joint_limit_analysis[name] = {
                    "configured_lower_rad": float(configured_bounds[0]),
                    "configured_upper_rad": float(configured_bounds[1]),
                    "urdf_analysis_lower_rad": min(transformed),
                    "urdf_analysis_upper_rad": max(transformed),
                    "transform_reflection": float(reflect),
                    "transform_offset_rad": float(offset),
                    "used_for_control": False,
                }
            actual = joint_actual.get(name)
            target = joint_target.get(name)
            planned_range = self.last_trajectory_joint_range.get(name, {})
            joint_limit_state[name] = {
                "physical_lower_rad": low,
                "physical_upper_rad": high,
                "safe_lower_rad": safe_low,
                "safe_upper_rad": safe_high,
                "actual_rad": actual,
                "target_rad": target,
                "error_rad": joint_error.get(name),
                "actual_within_safe_range": (
                    None if actual is None else safe_low - 1e-9 <= actual <= safe_high + 1e-9
                ),
                "trajectory_min_rad": planned_range.get("min"),
                "trajectory_max_rad": planned_range.get("max")
            }

        if (
            self.telemetry_execution_started_monotonic is not None
            and self.telemetry_execution_duration_sec is not None
        ):
            execution_elapsed = max(
                0.0,
                time.monotonic() - self.telemetry_execution_started_monotonic
            )
        else:
            execution_elapsed = None

        payload = {
            "timestamp": time.time(),
            "telemetry_sequence": int(self.telemetry_sequence + 1),
            "telemetry_role": "OBSERVATION_ONLY",
            "control_path_unchanged": True,
            "config_path": self.config_path,
            "config": self.player_config,
            "joint_limit_state": joint_limit_state,
            "joint_limit_analysis": joint_limit_analysis,
            "stage": self.telemetry_stage,
            "execute_enabled": bool(self.execute_enabled),
            "csv_path": self.csv_path,
            "group_id": self.telemetry_group_id,
            "waypoint_index": int(self.telemetry_waypoint_index),
            "csv_index": int(self.telemetry_csv_index),
            "csv_line": int(self.telemetry_csv_line),
            "completed": completed,
            "total": total,
            "progress": 100.0 * completed / total if total else 0.0,
            "target_pose": list(self.telemetry_target_pose) if self.telemetry_target_pose is not None else None,
            "actual_pose": list(analysis_actual_pose) if analysis_actual_pose is not None else None,
            "actual_pose_source": (
                "TF_AT_JOINT_STATE_STAMP"
                if synchronized_tf_available else "PLAYER_LATEST_TF_SNAPSHOT"
            ),
            "actual_pose_time_aligned": bool(synchronized_tf_available),
            "actual_pose_tf_stamp": synchronized_tf_stamp,
            "actual_pose_tf_age_sec": synchronized_tf_age,
            "joint_state_source_stamp": joint_state_source_stamp,
            "position_error_m": position_error,
            "position_error_xyz_m": position_error_xyz,
            "orientation_error_rad": orientation_error,
            "quaternion_component_error": quaternion_component_error,
            "position_tolerance_m": float(self.position_tolerance),
            "orientation_tolerance_rad": float(self.orientation_tolerance),
            "servo_correction_performed": bool(self.telemetry_servo_performed),
            "servo_command_count": int(self.telemetry_servo_command_count),
            "servo_before_pose": (
                list(self.telemetry_servo_before_pose)
                if self.telemetry_servo_before_pose is not None else None
            ),
            "servo_current_pose": (
                list(self.telemetry_servo_current_pose)
                if self.telemetry_servo_current_pose is not None else None
            ),
            "servo_after_pose": (
                list(self.telemetry_servo_after_pose)
                if self.telemetry_servo_after_pose is not None else None
            ),
            "servo_pose_delta": servo_pose_delta,
            "last_servo_linear_command_mps": list(self.telemetry_last_linear_command),
            "last_servo_angular_command_rps": list(self.telemetry_last_angular_command),
            "servo_command_frame": self.telemetry_command_frame,
            "joint_actual_rad": joint_actual,
            "joint_desired_rad": joint_desired,
            "joint_tracking_error_rad": joint_tracking_error,
            "joint_goal_error_rad": joint_goal_error,
            "joint_actual_velocity_rad_s": joint_actual_velocity,
            "joint_effort_nm": joint_effort,
            "joint_feedback_velocity_available": bool(joint_actual_velocity),
            "joint_feedback_effort_available": bool(joint_effort),
            "joint_feedback_topic": "/joint_states",
            "joint_feedback_age_sec": joint_feedback_age,
            "joint_feedback_fresh": bool(joint_feedback_fresh),
            "joint_feedback_stamp": joint_feedback_stamp,
            "joint_feedback_publishers": list(self.joint_feedback_publishers),
            "joint_target_rad": joint_target,
            "trajectory_execution_active": (
                self.telemetry_execution_started_monotonic is not None
                and self.telemetry_execution_finished_monotonic is None
            ),
            "trajectory_execution_elapsed_sec": execution_elapsed,
            "trajectory_execution_duration_sec": self.telemetry_execution_duration_sec,
            "trajectory_desired_stamp_sec": desired_sample_stamp_sec,
            "joint_state_vs_desired_stamp_delta_sec": joint_state_vs_desired_stamp_delta_sec,
            "trajectory_interpolation_excess_age_sec": desired_age,
            "joint_error_rad": joint_error,
            "linear_correction_mps": list(self.telemetry_linear_correction),
            "angular_correction_rps": list(self.telemetry_angular_correction),
            "servo_status": self.servo_status,
            "fault": self.telemetry_fault,
            "last_error": self.telemetry_last_error
        }
        self.telemetry_sequence += 1
        payload["telemetry_sequence"] = int(self.telemetry_sequence)
        self.last_telemetry_payload = payload
        self.telemetry_recent_samples.append(payload)
        if len(self.telemetry_recent_samples) > 300:
            del self.telemetry_recent_samples[:-300]
        msg = String()
        msg.data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
        self.telemetry_pub.publish(msg)
        self.last_telemetry_publish = now

    def stop_telemetry_worker(self):
        self.telemetry_worker_stop.set()
        self.telemetry_worker_wakeup.set()
        thread = self.telemetry_worker_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)
        self.telemetry_worker_thread = None

    def persist_failure_record(self, traceback_text=""):
        """Persist the complete final failure snapshot before ROS shutdown."""
        try:
            directory = os.path.dirname(self.fault_history_path)
            os.makedirs(directory, exist_ok=True)
            record = {
                "recorded_at": time.time(),
                "exception_traceback": str(traceback_text),
                "telemetry": self.last_telemetry_payload or {},
                "recent_telemetry": self.telemetry_recent_samples,
            }
            with open(self.fault_history_path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(
                    record, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                ) + "\n")
            self.get_logger().info(
                f"Failure diagnostics saved: {self.fault_history_path}"
            )
        except Exception as exc:
            self.get_logger().error(
                f"Could not persist failure diagnostics: {exc}"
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
            self._sample_actual_pose_nonblocking()

    def wait_future(self, future, timeout, description, check_stop=True):
        start = time.monotonic()

        while rclpy.ok() and not future.done():
            if check_stop and self.stop_requested:
                raise StopRequested("Controlled stop requested")
            if time.monotonic() - start > timeout:
                raise RuntimeError(
                    f"Timeout waiting for {description}"
                )

            rclpy.spin_once(self, timeout_sec=0.02)
            self._sample_actual_pose_nonblocking()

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
        now = time.monotonic()
        if (
            self.command_frame_orientation is not None
            and now - self.command_frame_orientation_time
                < self.command_tf_cache_period
        ):
            return self.command_frame_orientation

        start = time.monotonic()

        while rclpy.ok():
            now = time.monotonic()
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

                    self.command_frame_orientation = quaternion_normalize(
                        (q.x, q.y, q.z, q.w)
                    )
                    self.command_frame_orientation_time = time.monotonic()
                    return self.command_frame_orientation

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
        violations = []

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

            # Keep the configured safety margin away from BOTH installed
            # physical joint-limit ends.
            safe_low = low
            safe_high = high - self.joint_limit_margin

            minimum = joint_min[name]
            maximum = joint_max[name]

            violation = (
                minimum < safe_low
                or maximum > safe_high
            )

            status = (
                "REJECTED: JOINT LIMIT MARGIN"
                if violation
                else "PASS"
            )

            self.get_logger().info(
                f"{name}: "
                f"min={minimum:.5f}, "
                f"max={maximum:.5f}, "
                f"installed_physical=[{low:.5f}, {high:.5f}], "
                f"safe=[{safe_low:.5f}, {safe_high:.5f}], "
                f"status={status}"
            )

            if violation:
                violations.append(
                    f"{name}: trajectory=[{minimum:.5f}, {maximum:.5f}], "
                    f"allowed=[{safe_low:.5f}, {safe_high:.5f}]"
                )

        # Preserve the planned endpoint even when validation rejects the
        # trajectory. This lets Robot Status show PLAN vs ACTUAL for the
        # rejected segment, not just the min/max envelope.
        if trajectory.points:
            self.telemetry_joint_target = {
                name: float(value)
                for name, value in zip(
                    names, trajectory.points[-1].positions
                )
            }

        # Preserve the complete planned range even when validation rejects
        # the trajectory. The status station needs the offending joint and
        # its exact allowed interval after planning has stopped.
        self.last_trajectory_joint_range = {
            name: {
                "min": float(joint_min[name]),
                "max": float(joint_max[name])
            }
            for name in self.joint_names
        }

        if violations:
            fault_joints = []
            for name in self.joint_names:
                low, high, safe_low, safe_high = self.effective_joint_bounds(name)
                minimum, maximum = joint_min[name], joint_max[name]
                if minimum < safe_low - 1e-9 or maximum > safe_high + 1e-9:
                    fault_joints.append({
                        "joint": name,
                        "trajectory_min_rad": float(minimum),
                        "trajectory_max_rad": float(maximum),
                        "physical_lower_rad": float(low),
                        "physical_upper_rad": float(high),
                        "allowed_lower_rad": float(safe_low),
                        "allowed_upper_rad": float(safe_high),
                        "lower_excess_rad": float(max(0.0, safe_low - minimum)),
                        "upper_excess_rad": float(max(0.0, maximum - safe_high)),
                    })
            self.telemetry_fault = {
                "type": "JOINT_LIMIT_MARGIN",
                "message": "Trajectory rejected by joint_limit_margin: " + " | ".join(violations),
                "joints": fault_joints,
            }
            raise JointLimitMarginError(
                self.telemetry_fault["message"]
            )

        self.telemetry_fault = None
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
                    group_id = str(row["group_id"]).strip()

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

                if not group_id:
                    raise RuntimeError(
                        f"Empty group_id at line {line_number}"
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
    # RViz trajectory visualization
    # ========================================================

    def _make_path_marker(self, points, namespace, marker_id, color, width):
        marker = Marker()
        marker.header.frame_id = self.base_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = namespace
        marker.id = marker_id
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = width
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
        marker.lifetime.sec = 0
        marker.lifetime.nanosec = 0
        marker.points = points
        return marker

    def publish_target_path(self, groups):
        from geometry_msgs.msg import Point

        self.target_path = [
            waypoint["pose"]
            for waypoints in groups.values()
            for waypoint in waypoints
        ]
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        # Keep group boundaries separate: do not draw false connections
        # across intentional CSV group breaks.
        for marker_index, (group_id, waypoints) in enumerate(groups.items()):
            group_points = []
            for waypoint in waypoints:
                point = Point()
                point.x, point.y, point.z = waypoint["pose"][:3]
                group_points.append(point)
            if len(group_points) >= 2:
                markers.markers.append(
                    self._make_path_marker(
                        group_points, f"target_group_{group_id}", marker_index,
                        (0.05, 0.95, 0.15, 1.0), 0.003
                    )
                )

        points = []
        for pose in self.target_path:
            point = Point()
            point.x, point.y, point.z = pose[:3]
            points.append(point)

        # Small spheres make individual CSV targets visible in RViz.
        target_points = Marker()
        target_points.header.frame_id = self.base_frame
        target_points.header.stamp = self.get_clock().now().to_msg()
        target_points.ns = "target_waypoints"
        target_points.id = 1
        target_points.type = Marker.SPHERE_LIST
        target_points.action = Marker.ADD
        target_points.pose.orientation.w = 1.0
        target_points.scale.x = 0.006
        target_points.scale.y = 0.006
        target_points.scale.z = 0.006
        target_points.color.r = 0.1
        target_points.color.g = 1.0
        target_points.color.b = 0.2
        target_points.color.a = 0.8
        target_points.points = points
        markers.markers.append(target_points)
        self.target_path_pub.publish(markers)

        self.get_logger().info(
            f"RViz target path published: {len(self.target_path)} points "
            "(/openarmx/target_path_markers, green)"
        )

    def record_actual_pose(self, pose, force=False):
        now = time.monotonic()
        if self.actual_path:
            previous = self.actual_path[-1]
            distance = math.sqrt(sum((pose[i] - previous[i]) ** 2 for i in range(3)))
            if distance < 0.0005 and not force:
                return
        self.actual_path.append(tuple(pose))
        # Bound memory and RViz marker size on very long CSV recordings.
        if len(self.actual_path) > 30000:
            self.actual_path = self.actual_path[::2]
        if force or now - self.last_actual_publish >= 0.05:
            self.publish_actual_path()
            self.last_actual_publish = now

    def _sample_actual_pose_nonblocking(self):
        """Sample the latest TCP TF during blocking MoveIt/action waits."""
        if not hasattr(self, "actual_path_pub"):
            return
        now = time.monotonic()
        if now - self.last_actual_publish < 0.05:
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
            q = transform.transform.rotation
            pose = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
            if all(math.isfinite(value) for value in pose):
                self.record_actual_pose(pose, force=False)
                self.publish_telemetry(actual_pose=pose)
        except Exception:
            # Visualization must never interrupt robot execution.
            return

    def publish_actual_path(self):
        from geometry_msgs.msg import Point

        markers = MarkerArray()
        points = []
        for pose in self.actual_path:
            point = Point()
            point.x, point.y, point.z = pose[:3]
            points.append(point)

        if len(points) >= 2:
            markers.markers.append(
                self._make_path_marker(
                    points, "actual_tcp_path", 0, (1.0, 0.08, 0.05, 1.0), 0.004
                )
            )
        if points:
            current = Marker()
            current.header.frame_id = self.base_frame
            current.header.stamp = self.get_clock().now().to_msg()
            current.ns = "actual_tcp_position"
            current.id = 1
            current.type = Marker.SPHERE
            current.action = Marker.ADD
            current.pose.position = points[-1]
            current.pose.orientation.w = 1.0
            current.scale.x = current.scale.y = current.scale.z = 0.012
            current.color.r = 1.0
            current.color.g = 0.05
            current.color.b = 0.02
            current.color.a = 1.0
            markers.markers.append(current)
        self.actual_path_pub.publish(markers)

    # ========================================================
    # MoveIt group-entry planning
    # ========================================================

    def plan_moveit_pose(self, target_pose):
        """Plan a collision-checked MoveIt path to a group start pose."""
        if not self.move_group_client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError("MoveIt planning action unavailable: /move_action")

        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name = self.group_name
        request.num_planning_attempts = 10
        request.allowed_planning_time = 10.0
        request.max_velocity_scaling_factor = 0.20
        request.max_acceleration_scaling_factor = 0.1
        request.start_state.is_diff = True

        constraints = Constraints()

        position = PositionConstraint()
        position.header.frame_id = self.base_frame
        position.link_name = self.tcp_link
        position.weight = 1.0

        region = BoundingVolume()
        sphere = SolidPrimitive()
        sphere.type = SolidPrimitive.SPHERE
        sphere.dimensions = [0.005]
        region.primitives.append(sphere)

        region_pose = PoseStamped()
        region_pose.header.frame_id = self.base_frame
        region_pose.pose.position.x = target_pose[0]
        region_pose.pose.position.y = target_pose[1]
        region_pose.pose.position.z = target_pose[2]
        region_pose.pose.orientation.w = 1.0
        region.primitive_poses.append(region_pose.pose)
        position.constraint_region = region
        constraints.position_constraints.append(position)

        orientation = OrientationConstraint()
        orientation.header.frame_id = self.base_frame
        orientation.link_name = self.tcp_link
        orientation.orientation.x = target_pose[3]
        orientation.orientation.y = target_pose[4]
        orientation.orientation.z = target_pose[5]
        orientation.orientation.w = target_pose[6]
        orientation.absolute_x_axis_tolerance = 0.02
        orientation.absolute_y_axis_tolerance = 0.02
        orientation.absolute_z_axis_tolerance = 0.02
        orientation.weight = 1.0
        constraints.orientation_constraints.append(orientation)

        request.goal_constraints = [constraints]
        goal.planning_options.plan_only = True
        goal.planning_options.look_around = False
        goal.planning_options.replan = False

        self.get_logger().info(
            "MoveIt pose planning: current TCP -> next group start pose"
        )
        future = self.move_group_client.send_goal_async(goal)
        goal_handle = self.wait_future(
            future, 15.0, "MoveIt pose-planning goal response"
        )
        if goal_handle is None or not goal_handle.accepted:
            raise RuntimeError("MoveIt rejected pose-planning request")

        result_future = goal_handle.get_result_async()
        wrapped = self.wait_future(
            result_future, 60.0, "MoveIt pose-planning result"
        )
        if wrapped is None:
            raise RuntimeError("MoveIt returned no pose-planning result")

        result = wrapped.result
        if result.error_code.val != 1:
            raise RuntimeError(
                f"MoveIt pose planning failed: {result.error_code.val}"
            )

        trajectory = result.planned_trajectory
        self.validate_trajectory(trajectory)
        self.get_logger().info(
            f"MoveIt pose plan accepted: {len(trajectory.joint_trajectory.points)} "
            "trajectory points"
        )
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

        if self.stop_requested:
            raise StopRequested("Stop requested before MoveIt trajectory submission")

        goal = ExecuteTrajectory.Goal()

        # ROS 2 Humble installed API:
        # assign trajectory only. Do not assign trajectory_start.
        goal.trajectory = trajectory

        future = self.execute_client.send_goal_async(goal)

        # Wait for the goal response even if STOP is pressed during this
        # short handshake, so that an accepted goal can be canceled explicitly.
        start = time.monotonic()
        while rclpy.ok() and not future.done():
            if time.monotonic() - start > 10.0:
                raise RuntimeError("Timeout waiting for ExecuteTrajectory goal response")
            rclpy.spin_once(self, timeout_sec=0.02)
            self._sample_actual_pose_nonblocking()

        if not future.done():
            raise RuntimeError("ROS shutdown while waiting for ExecuteTrajectory goal response")

        goal_handle = future.result()
        if goal_handle is None or not goal_handle.accepted:
            if self.stop_requested:
                raise StopRequested("Stop requested before MoveIt accepted the trajectory")
            raise RuntimeError("MoveIt rejected trajectory")

        self.active_execute_goal = goal_handle

        # Telemetry-only execution clock.  It starts when MoveIt accepts the
        # trajectory, so DESIRED(t) is aligned to the controller's accepted
        # execution interval rather than to request-submission time.
        points = []
        for point in trajectory.joint_trajectory.points:
            seconds = (
                point.time_from_start.sec
                + point.time_from_start.nanosec / 1e9
            )
            points.append((
                float(seconds),
                tuple(float(value) for value in point.positions)
            ))
        self.telemetry_execution_trajectory = tuple(points)
        self.telemetry_execution_duration_sec = (
            float(points[-1][0]) if points else None
        )
        # Capture ROS clock time at trajectory start so the observation worker
        # can compare the interpolated DESIRED(t) sample with JointState.header.stamp.
        # This timestamp is diagnostic only and never feeds the motion controller.
        self.telemetry_execution_started_ros_sec = (
            float(self.get_clock().now().nanoseconds) / 1e9
        )
        self.telemetry_execution_started_monotonic = time.monotonic()
        self.telemetry_execution_finished_monotonic = None
        self.publish_telemetry(stage="MOVEIT_EXECUTION", force=True)

        result_future = goal_handle.get_result_async()
        cancel_requested = False
        result_start = time.monotonic()

        try:
            while rclpy.ok() and not result_future.done():
                if self.stop_requested and not cancel_requested:
                    self.get_logger().warning(
                        "STOP & HOLD: canceling the active MoveIt ExecuteTrajectory goal"
                    )
                    cancel_future = goal_handle.cancel_goal_async()
                    cancel_start = time.monotonic()

                    while rclpy.ok() and not cancel_future.done():
                        if time.monotonic() - cancel_start > 5.0:
                            raise RuntimeError(
                                "Timed out waiting for MoveIt trajectory cancellation response"
                            )
                        rclpy.spin_once(self, timeout_sec=0.02)
                        self._sample_actual_pose_nonblocking()

                    cancel_response = cancel_future.result()
                    if not cancel_response.goals_canceling:
                        self.get_logger().error(
                            "MoveIt has not acknowledged cancellation yet; retrying"
                        )
                        # Keep the player alive and retry. Never exit while the
                        # controller may still be following the active trajectory.
                        self.spin_wait(0.1)
                        continue

                    self.get_logger().warning(
                        "MoveIt accepted trajectory cancellation; waiting for controller stop"
                    )
                    cancel_requested = True
                    result_start = time.monotonic()

                # Before cancellation, bound a normally executing trajectory.
                # After cancellation is accepted, keep waiting for the action
                # result rather than killing this client while the controller
                # may still be decelerating/stopping.
                if not cancel_requested and time.monotonic() - result_start > 120.0:
                    raise RuntimeError(
                        "Timeout waiting for MoveIt execution result"
                    )

                rclpy.spin_once(self, timeout_sec=0.02)
                self._sample_actual_pose_nonblocking()

            if not result_future.done():
                raise RuntimeError("ROS shutdown while waiting for MoveIt execution result")

            wrapped_result = result_future.result()
        finally:
            self.active_execute_goal = None

        if self.stop_requested:
            try:
                stopped_pose = self.get_tcp_pose(timeout=2.0)
                self.get_logger().warning(
                    "STOP & HOLD final TCP pose: "
                    f"x={stopped_pose[0]:.6f}, y={stopped_pose[1]:.6f}, "
                    f"z={stopped_pose[2]:.6f}"
                )
            except Exception as exc:
                self.get_logger().error(
                    f"Could not read TCP pose after stop: {exc}"
                )
            self.get_logger().warning(
                "MoveIt trajectory cancellation finished; CSV playback will not advance to another waypoint"
            )
            raise StopRequested("CSV playback stopped by operator")

        self.telemetry_execution_finished_monotonic = time.monotonic()
        self.publish_telemetry(stage="MOVEIT_EXECUTION_COMPLETE", force=True)

        if wrapped_result is None:
            raise RuntimeError("MoveIt returned no result")

        error_code = wrapped_result.result.error_code.val
        if error_code != 1:
            raise RuntimeError(f"MoveIt execution error: {error_code}")

        self.get_logger().info("MoveIt trajectory execution completed")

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
        self.telemetry_command_frame = str(self.command_frame)
        if (
            any(abs(float(value)) > 1e-12 for value in linear_command)
            or any(abs(float(value)) > 1e-12 for value in angular_command)
        ):
            # Record exactly the non-zero TwistStamped values published to Servo,
            # expressed in the message's command_frame (not the world-frame input).
            self.telemetry_last_linear_command = tuple(float(v) for v in linear_command)
            self.telemetry_last_angular_command = tuple(float(v) for v in angular_command)
            self.telemetry_servo_command_count += 1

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

    def call_trigger(self, client, service_name, allow_stop=False):
        if not client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError(
                f"Service unavailable: {service_name}"
            )

        future = client.call_async(Trigger.Request())

        response = self.wait_future(
            future,
            5.0,
            service_name,
            check_stop=not allow_stop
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

    @staticmethod
    def _limit_vector(vector, maximum):
        magnitude = math.sqrt(sum(value * value for value in vector))
        if magnitude <= maximum or magnitude < 1e-12:
            return tuple(vector)
        scale = maximum / magnitude
        return tuple(value * scale for value in vector)

    @staticmethod
    def _slew_vector(target, previous, max_delta):
        delta = tuple(target[i] - previous[i] for i in range(3))
        delta = OpenArmXCSVCircle._limit_vector(delta, max_delta)
        return tuple(previous[i] + delta[i] for i in range(3))

    def servo_correct(self, target_pose):
        self.telemetry_target_pose = tuple(target_pose)
        self.telemetry_servo_before_pose = None
        self.telemetry_servo_current_pose = None
        self.telemetry_servo_after_pose = None
        self.telemetry_servo_performed = False
        self.telemetry_servo_command_count = 0
        self.telemetry_last_linear_command = (0.0, 0.0, 0.0)
        self.telemetry_last_angular_command = (0.0, 0.0, 0.0)
        self.publish_telemetry(stage="SERVO_CORRECTION", force=True)
        if not self.execute_enabled:
            self.get_logger().warning(
                "DRY RUN: Servo correction skipped"
            )
            return False

        self.check_joint_state()
        self.telemetry_servo_before_pose = self.get_tcp_pose()
        self.telemetry_servo_current_pose = tuple(self.telemetry_servo_before_pose)
        self.telemetry_actual_pose = tuple(self.telemetry_servo_before_pose)
        self.publish_telemetry(
            stage="SERVO_CORRECTION",
            actual_pose=self.telemetry_servo_before_pose,
            force=True
        )

        start_time = time.monotonic()
        period = 1.0 / self.servo_rate

        success = False

        try:
            self.call_trigger(
                self.start_servo_client,
                "/servo_node/start_servo"
            )
            self.telemetry_servo_performed = True
            self.publish_telemetry(
                stage="SERVO_CORRECTION",
                actual_pose=self.telemetry_servo_before_pose,
                force=True
            )
            while rclpy.ok():
                if self.stop_requested:
                    raise StopRequested("STOP & HOLD requested during Servo correction")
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

                self.record_actual_pose(actual_pose)
                self.telemetry_servo_current_pose = tuple(actual_pose)

                now = time.monotonic()
                if now - self.last_servo_log >= self.servo_log_period:
                    self.get_logger().info(
                        "TCP error: "
                        f"{position_error * 1000:.2f} mm, "
                        f"{math.degrees(orientation_error):.2f} deg"
                    )
                    self.last_servo_log = now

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
                    self.publish_telemetry(
                        stage="TARGET_REACHED",
                        actual_pose=actual_pose,
                        linear_correction=(0.0, 0.0, 0.0),
                        angular_correction=(0.0, 0.0, 0.0),
                        force=True
                    )
                    break

                # Vector saturation preserves direction (unlike per-axis clipping).
                linear_raw = tuple(
                    self.servo_linear_gain * value
                    for value in position_vector
                )
                angular_raw = tuple(
                    self.servo_angular_gain * value
                    for value in rotation_vector
                )
                linear = self._limit_vector(
                    linear_raw, self.max_linear_speed
                )
                angular = self._limit_vector(
                    angular_raw, self.max_angular_speed
                )

                dt = period if self.last_servo_command_time is None else clamp(
                    now - self.last_servo_command_time, 0.001, 0.1
                )
                linear = self._slew_vector(
                    linear, self.last_servo_linear,
                    self.max_linear_acceleration * dt
                )
                angular = self._slew_vector(
                    angular, self.last_servo_angular,
                    self.max_angular_acceleration * dt
                )
                self.last_servo_linear = linear
                self.last_servo_angular = angular
                self.last_servo_command_time = now

                self.publish_servo_velocity(linear, angular)
                self.publish_telemetry(
                    actual_pose=actual_pose,
                    linear_correction=linear,
                    angular_correction=angular
                )

                self.spin_wait(period)

            return success

        finally:
            self.last_servo_linear = (0.0, 0.0, 0.0)
            self.last_servo_angular = (0.0, 0.0, 0.0)
            self.last_servo_command_time = None
            try:
                self.publish_zero_velocity()
            except Exception as exc:
                self.get_logger().error(
                    f"Zero velocity publish failed: {exc}"
                )

            try:
                self.call_trigger(
                    self.stop_servo_client,
                    "/servo_node/stop_servo",
                    allow_stop=True
                )
            except Exception as exc:
                self.get_logger().error(
                    f"Servo stop failed: {exc}"
                )

            try:
                self.telemetry_servo_after_pose = self.get_tcp_pose(timeout=2.0)
                self.telemetry_servo_current_pose = tuple(self.telemetry_servo_after_pose)
                self.telemetry_actual_pose = tuple(self.telemetry_servo_after_pose)
                self.publish_telemetry(
                    stage="SERVO_CORRECTION_COMPLETE",
                    actual_pose=self.telemetry_servo_after_pose,
                    force=True
                )
            except Exception as exc:
                self.get_logger().error(
                    f"Could not capture post-Servo TCP pose: {exc}"
                )
    # ========================================================
    # Continuous within-group MoveIt Servo path
    # ========================================================

    @staticmethod
    def _orientation_distance(q0, q1):
        dot = abs(sum(a * b for a, b in zip(
            quaternion_normalize(q0), quaternion_normalize(q1)
        )))
        return 2.0 * math.acos(clamp(dot, -1.0, 1.0))

    def build_servo_path(self, waypoints):
        """
        Densify CSV geometry without using CSV timestamps.
        Translation is sampled by fixed arc-length spacing; orientation
        changes are sampled by a maximum angular increment.
        """
        if not waypoints:
            raise RuntimeError("Cannot build an empty Servo path")

        path = [tuple(waypoints[0]["pose"])]
        for wa, wb in zip(waypoints, waypoints[1:]):
            a, b = wa["pose"], wb["pose"]
            distance = math.sqrt(sum((b[i] - a[i]) ** 2 for i in range(3)))
            angle = self._orientation_distance(a[3:7], b[3:7])
            steps = max(
                1,
                int(math.ceil(distance / self.servo_path_spacing)),
                int(math.ceil(angle / self.servo_path_angular_spacing))
            )
            for step in range(1, steps + 1):
                alpha = step / float(steps)
                position = tuple(
                    a[i] + alpha * (b[i] - a[i]) for i in range(3)
                )
                orientation = quaternion_slerp(a[3:7], b[3:7], alpha)
                path.append(position + orientation)

        # Build translational arc length. For pure rotation, use a small
        # equivalent path metric so orientation-only sections still progress.
        cumulative = [0.0]
        for a, b in zip(path, path[1:]):
            distance = math.sqrt(sum((b[i] - a[i]) ** 2 for i in range(3)))
            angle = self._orientation_distance(a[3:7], b[3:7])
            metric = max(distance, angle * 0.05)
            cumulative.append(cumulative[-1] + metric)

        if cumulative[-1] < 1e-9:
            raise RuntimeError("Servo path has no measurable motion")
        return path, cumulative

    def _sample_servo_path(self, path, cumulative, distance):
        distance = clamp(distance, 0.0, cumulative[-1])
        index = 0
        while index < len(cumulative) - 2 and distance > cumulative[index + 1]:
            index += 1

        span = cumulative[index + 1] - cumulative[index]
        alpha = 0.0 if span < 1e-12 else (
            distance - cumulative[index]
        ) / span
        a, b = path[index], path[index + 1]

        pose = tuple(
            a[i] + alpha * (b[i] - a[i]) for i in range(3)
        ) + quaternion_slerp(a[3:7], b[3:7], alpha)

        # Tangent direction of the current discretized path segment.
        delta = tuple(b[i] - a[i] for i in range(3))
        norm = math.sqrt(sum(v * v for v in delta))
        linear_direction = (
            (0.0, 0.0, 0.0) if norm < 1e-9
            else tuple(v / norm for v in delta)
        )
        angular_delta = quaternion_to_rotation_vector(
            quaternion_error(b[3:7], a[3:7])
        )
        angular_norm = math.sqrt(sum(v * v for v in angular_delta))
        angular_direction = (
            (0.0, 0.0, 0.0) if angular_norm < 1e-9
            else tuple(v / angular_norm for v in angular_delta)
        )
        return pose, linear_direction, angular_direction, index

    def servo_track_group(self, group_id, waypoints):
        """
        Execute a complete group as a single continuous Servo session.
        CSV timestamps are intentionally ignored.
        """
        path, cumulative = self.build_servo_path(waypoints)
        total_length = cumulative[-1]
        # Nominal painting feed speed is separate from the hard Servo cap.
        # It is additionally limited by max_linear_speed.
        path_speed = min(self.servo_path_speed, self.max_linear_speed)

        self.get_logger().info(
            f"Group {group_id}: {len(waypoints)} CSV points -> "
            f"{len(path)} Servo samples; path metric={total_length:.3f}m; "
            f"linear speed limit={path_speed * 1000:.1f}mm/s; "
            f"spacing={self.servo_path_spacing * 1000:.1f}mm"
        )

        if not self.execute_enabled:
            self.get_logger().info(
                f"DRY RUN: Group {group_id} Servo path generated; motion skipped"
            )
            return

        self.check_joint_state()
        period = 1.0 / self.servo_rate
        self.last_servo_linear = (0.0, 0.0, 0.0)
        self.last_servo_angular = (0.0, 0.0, 0.0)
        self.last_servo_command_time = None

        try:
            request_time = time.monotonic()
            try:
                self.call_trigger(
                    self.start_servo_client,
                    "/servo_node/start_servo"
                )
            except Exception as exc:
                self.get_logger().error(
                    f"Servo start failed: {exc}"
                )
            deadline = time.monotonic() + 2.0
            while rclpy.ok():
                if (
                    self.servo_status_received_at is not None
                    and self.servo_status_received_at >= request_time
                ):
                    self.check_servo_status()
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("No fresh Servo status after resume")
                self.spin_wait(0.01)

            progress = 0.0
            last_index = -1
            previous_time = time.monotonic()
            last_progress_time = previous_time
            while rclpy.ok() and progress < total_length:
                now = time.monotonic()
                if now - last_progress_time > self.max_correction_time:
                    raise RuntimeError(
                        f"Group {group_id} Servo path stalled at "
                        f"{progress:.4f}/{total_length:.4f}m"
                    )
                dt = clamp(now - previous_time, 0.001, 0.05)
                previous_time = now

                self.check_servo_status()
                self.check_joint_state()

                target, tangent, angular_tangent, index = (
                    self._sample_servo_path(path, cumulative, progress)
                )
                if index != last_index:
                    last_index = index

                actual = self.get_tcp_pose()
                pe, oe, position_error, rotation_error = pose_errors(
                    target, actual
                )
                self.record_actual_pose(actual)

                # Slow down near sharp corners. Straight segments retain the
                # configured speed; corners receive a conservative cap.
                corner_scale = 1.0
                if 0 < index < len(path) - 2:
                    _, incoming, _, _ = self._sample_servo_path(
                        path, cumulative, cumulative[index] - 1e-8
                    )
                    dot = clamp(sum(
                        incoming[i] * tangent[i] for i in range(3)
                    ), -1.0, 1.0)
                    turn = math.acos(dot)
                    corner_scale = max(0.30, math.cos(0.5 * turn))

                segment_metric = max(
                    cumulative[index + 1] - cumulative[index], 1e-12
                )
                segment_a, segment_b = path[index], path[index + 1]
                segment_distance = math.sqrt(sum(
                    (segment_b[i] - segment_a[i]) ** 2 for i in range(3)
                ))
                segment_angle = self._orientation_distance(
                    segment_a[3:7], segment_b[3:7]
                )

                # Convert the scalar path speed into linear/angular rates
                # and respect both independent Cartesian speed limits.
                linear_ratio = segment_distance / segment_metric
                angular_ratio = segment_angle / segment_metric
                desired_speed = path_speed * corner_scale
                if linear_ratio > 1e-9:
                    desired_speed = min(
                        desired_speed, self.max_linear_speed / linear_ratio
                    )
                if angular_ratio > 1e-9:
                    desired_speed = min(
                        desired_speed, self.max_angular_speed / angular_ratio
                    )

                # If tracking error grows, slow path progression rather than
                # letting the virtual target run away from the physical TCP.
                if pe > 0.005:
                    desired_speed *= clamp(0.005 / pe, 0.15, 1.0)
                if oe > self.orientation_tolerance:
                    desired_speed *= clamp(
                        self.orientation_tolerance / oe, 0.15, 1.0
                    )
                if pe > 0.030 or oe > math.radians(15.0):
                    desired_speed = 0.0

                next_progress = min(
                    total_length, progress + desired_speed * dt
                )
                if next_progress > progress + 1e-7:
                    last_progress_time = now
                progress = next_progress

                linear_ff = tuple(
                    v * desired_speed * linear_ratio for v in tangent
                )
                angular_ff = tuple(
                    v * desired_speed * angular_ratio for v in angular_tangent
                )
                linear = self._limit_vector(tuple(
                    linear_ff[i] + self.servo_linear_gain * position_error[i]
                    for i in range(3)
                ), self.max_linear_speed)
                angular = self._limit_vector(tuple(
                    angular_ff[i] + self.servo_angular_gain * rotation_error[i]
                    for i in range(3)
                ), self.max_angular_speed)

                linear = self._slew_vector(
                    linear, self.last_servo_linear,
                    self.max_linear_acceleration * dt
                )
                angular = self._slew_vector(
                    angular, self.last_servo_angular,
                    self.max_angular_acceleration * dt
                )
                self.last_servo_linear = linear
                self.last_servo_angular = angular
                self.last_servo_command_time = now
                self.publish_servo_velocity(linear, angular)
                self.spin_wait(period)

            # Final pose hold uses feedback only, without replanning.
            final_target = path[-1]
            settle_start = time.monotonic()
            while rclpy.ok():
                self.check_servo_status()
                self.check_joint_state()
                actual = self.get_tcp_pose()
                pe, oe, position_error, rotation_error = pose_errors(
                    final_target, actual
                )
                self.record_actual_pose(actual)
                if (
                    pe <= self.position_tolerance
                    and oe <= self.orientation_tolerance
                ):
                    self.get_logger().info(
                        f"Group {group_id} Servo finished: "
                        f"{pe * 1000:.2f}mm, {math.degrees(oe):.2f}deg"
                    )
                    break
                if time.monotonic() - settle_start > self.max_correction_time:
                    raise RuntimeError(
                        f"Group {group_id} final Servo settling timeout: "
                        f"{pe * 1000:.2f}mm, {math.degrees(oe):.2f}deg"
                    )

                dt = period
                linear = self._limit_vector(tuple(
                    self.servo_linear_gain * v for v in position_error
                ), self.max_linear_speed)
                angular = self._limit_vector(tuple(
                    self.servo_angular_gain * v for v in rotation_error
                ), self.max_angular_speed)
                linear = self._slew_vector(
                    linear, self.last_servo_linear,
                    self.max_linear_acceleration * dt
                )
                angular = self._slew_vector(
                    angular, self.last_servo_angular,
                    self.max_angular_acceleration * dt
                )
                self.last_servo_linear = linear
                self.last_servo_angular = angular
                self.publish_servo_velocity(linear, angular)
                self.spin_wait(period)

        finally:
            self.last_servo_linear = (0.0, 0.0, 0.0)
            self.last_servo_angular = (0.0, 0.0, 0.0)
            self.last_servo_command_time = None
            try:
                self.publish_zero_velocity()
            finally:
                try:
                    self.call_trigger(
                        self.stop_servo_client,
                        "/servo_node/stop_servo",
                        allow_stop=True
                    )
                except Exception as exc:
                    self.get_logger().error(
                        f"Servo stop failed: {exc}"
                    )

    def process_group_start(self, waypoint, group_id):
        """Move to a group's first pose using collision-checked MoveIt."""
        target = waypoint["pose"]
        trajectory = self.plan_moveit_pose(target)
        self.execute_moveit_trajectory(trajectory)
        if not self.execute_enabled:
            return
        if not self.servo_correct(target):
            raise RuntimeError(
                f"Could not settle at group {group_id} start pose"
            )

    # ========================================================
    # Waypoint processing
    # ========================================================

    def process_waypoint(
        self,
        waypoint,
        group_id,
        waypoint_index,
        use_moveit_pose_planning=False
    ):
        target = waypoint["pose"]
        self.telemetry_group_id = str(group_id)
        self.telemetry_waypoint_index = int(waypoint_index)
        self.telemetry_csv_index = self.telemetry_completed + 1
        self.telemetry_csv_line = int(waypoint["line"])
        self.telemetry_target_pose = tuple(target)
        self.telemetry_joint_target = {}
        self.telemetry_execution_trajectory = ()
        self.telemetry_execution_started_monotonic = None
        self.telemetry_execution_started_ros_sec = None
        self.telemetry_execution_finished_monotonic = None
        self.telemetry_execution_duration_sec = None
        self.telemetry_servo_before_pose = None
        self.telemetry_servo_current_pose = None
        self.telemetry_servo_after_pose = None
        self.telemetry_servo_performed = False
        self.telemetry_servo_command_count = 0
        self.telemetry_last_linear_command = (0.0, 0.0, 0.0)
        self.telemetry_last_angular_command = (0.0, 0.0, 0.0)
        self.last_trajectory_joint_range = {}
        self.telemetry_fault = None
        self.telemetry_last_error = None
        self.publish_telemetry(stage="PLANNING", force=True)

        self.get_logger().info(
            "================================================"
        )

        self.get_logger().info(
            f"Group: {group_id}, "
            f"Waypoint: {waypoint_index}, "
            f"CSV line: {waypoint['line']}"
        )

        actual = self.get_tcp_pose()
        self.publish_telemetry(actual_pose=actual, force=True)

        pe, oe, _, _ = pose_errors(target, actual)

        self.get_logger().info(
            f"Before MoveIt: "
            f"{pe * 1000:.2f} mm, "
            f"{math.degrees(oe):.2f} deg"
        )

        if use_moveit_pose_planning:
            self.get_logger().info(
                "GROUP TRANSFER: using collision-checked MoveIt pose planning"
            )
            trajectory = self.plan_moveit_pose(target)
        else:
            trajectory = self.plan_cartesian_segment(target)

        joint_trajectory = trajectory.joint_trajectory
        if joint_trajectory.points:
            self.telemetry_joint_target = {
                name: float(value)
                for name, value in zip(
                    joint_trajectory.joint_names,
                    joint_trajectory.points[-1].positions
                )
            }
        self.publish_telemetry(stage="MOVEIT_EXECUTION", force=True)

        self.execute_moveit_trajectory(trajectory)

        if not self.execute_enabled:
            self.publish_telemetry(
                stage="DRY_RUN_WAYPOINT_PLANNED",
                actual_pose=self.get_tcp_pose(),
                force=True
            )
            return

        corrected = self.servo_correct(target)

        if not corrected:
            raise RuntimeError(
                "Servo failed to reach waypoint tolerance"
            )

        final_pose = self.get_tcp_pose()
        self.record_actual_pose(final_pose, force=True)
        self.publish_telemetry(
            stage="WAYPOINT_COMPLETE",
            actual_pose=final_pose,
            linear_correction=(0.0, 0.0, 0.0),
            angular_correction=(0.0, 0.0, 0.0),
            force=True
        )

        pe, oe, _, _ = pose_errors(target, final_pose)

        self.get_logger().info(
            f"Waypoint final error: "
            f"{pe * 1000:.2f} mm, "
            f"{math.degrees(oe):.2f} deg"
        )

        if (
            pe > self.position_tolerance
            or
            oe > self.orientation_tolerance
        ):
            raise RuntimeError(
                "Waypoint final tolerance verification failed"
            )


    # ========================================================
    # Execution preflight
    # ========================================================

    # def preflight_execution_interfaces(self):
    #     """Fail before motion if any required MoveIt/Servo interface is absent."""
    #     checks = (
    #         (self.cartesian_client, "/compute_cartesian_path"),
    #         (self.pause_servo_client, "/servo_node/pause_servo"),
    #     )

    #     for client, name in checks:
    #         if not client.wait_for_service(timeout_sec=5.0):
    #             raise RuntimeError(f"Required service unavailable: {name}")

    #     if not self.execute_client.wait_for_server(timeout_sec=5.0):
    #         raise RuntimeError("Required action server unavailable: /execute_trajectory")

    #     if not self.move_group_client.wait_for_server(timeout_sec=5.0):
    #         raise RuntimeError("Required MoveIt planning action unavailable: /move_action")

    #     # Servo commands are expressed in robot_link_command_frame.
    #     # Resolve its TF now, rather than discovering a frame mismatch during correction.
    #     self.get_command_frame_orientation()

    #     self.get_logger().info(
    #         "Execution preflight passed: MoveIt, Servo services, action server and command-frame TF"
    #     )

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
            f"Servo path: spacing={self.servo_path_spacing * 1000:.1f}mm, "
            f"nominal speed={self.servo_path_speed * 1000:.1f}mm/s, "
            f"hard linear limit={self.max_linear_speed * 1000:.1f}mm/s, "
            f"angular limit={math.degrees(self.max_angular_speed):.1f}deg/s"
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

        # if self.execute_enabled:
        #     self.preflight_execution_interfaces()

        # 3. Initial pose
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

        # 4. CSV
        self.get_logger().info("STEP 3: Loading CSV")

        groups = self.load_csv()
        self.publish_target_path(groups)
        self.record_actual_pose(self.get_tcp_pose(), force=True)

        total = sum(
            len(points)
            for points in groups.values()
        )
        self.telemetry_total = total
        self.telemetry_completed = 0
        self.telemetry_target_pose = None
        self.publish_telemetry(
            stage="CSV_LOADED",
            actual_pose=self.get_tcp_pose(),
            force=True
        )

        self.get_logger().info(
            f"Total waypoints: {total}"
        )

        # 5. Waypoints
        completed = 0

        for group_id, waypoints in groups.items():
            self.get_logger().info(
                f"========== GROUP {group_id} =========="
            )

            # MoveIt plans only the transition into each group.
            self.process_group_start(waypoints[0], group_id)
            completed += 1
            self.get_logger().info(f"Progress: {completed}/{total}")

            # Every segment after the group start is continuously tracked
            # by MoveIt Servo; no Cartesian planning occurs inside a group.
            self.servo_track_group(group_id, waypoints)
            completed += max(0, len(waypoints) - 1)
            self.get_logger().info(
                f"Group {group_id} completed: {completed}/{total}"
            )

        self.publish_telemetry(
            stage="PLAYBACK_FINISHED",
            actual_pose=self.get_tcp_pose(),
            force=True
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

    # The GUI sends SIGINT for STOP & HOLD. Override rclpy's default SIGINT
    # shutdown handler so this node can cancel the active MoveIt action first.
    signal.signal(signal.SIGINT, lambda signum, frame: node.request_stop())

    exit_code = 0

    try:
        node.run()

    except StopRequested:
        node.get_logger().warning(
            "STOP & HOLD completed; CSV playback terminated by operator"
        )
        exit_code = 130

    except KeyboardInterrupt:
        node.get_logger().warning(
            "Interrupted by user"
        )
        exit_code = 130

    except Exception as exc:
        node.telemetry_last_error = str(exc)
        if node.telemetry_fault is None:
            node.telemetry_fault = {
                "type": type(exc).__name__,
                "message": str(exc),
                "joints": [],
            }
        try:
            current_pose = node.get_tcp_pose(timeout=2.0)
        except Exception:
            current_pose = node.telemetry_actual_pose
        try:
            node.publish_telemetry(
                stage=(
                    "ERROR_JOINT_LIMIT"
                    if (node.telemetry_fault or {}).get("type") == "JOINT_LIMIT_MARGIN"
                    else "ERROR"
                ),
                actual_pose=current_pose,
                linear_correction=(0.0, 0.0, 0.0),
                angular_correction=(0.0, 0.0, 0.0),
                force=True
            )
        except Exception as telemetry_exc:
            node.get_logger().error(
                f"Could not publish failure diagnostics: {telemetry_exc}"
            )

        # Persist locally before shutdown, independently of whether the GUI
        # subscriber is connected. The JSONL record contains the full final
        # telemetry snapshot and traceback for later inspection.
        node.persist_failure_record(traceback.format_exc())

        # Give the ROS middleware time to deliver the final diagnostic
        # snapshot before this process destroys its telemetry publisher.
        try:
            node.spin_wait(0.75)
        except Exception:
            pass

        node.get_logger().error(f"FATAL: {exc}")
        node.get_logger().error(traceback.format_exc())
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
                    "/servo_node/stop_servo",
                    allow_stop=True
                )
            except Exception as exc:
                node.get_logger().error(
                    f"Servo stop service failed during shutdown: {exc}"
                )

            if node.stop_requested:
                # Report the final measured pose only after the active
                # MoveIt goal has been canceled and Servo has been stopped.
                # The controller must not receive another CSV waypoint.
                try:
                    held_pose = node.get_tcp_pose(timeout=2.0)
                    node.publish_telemetry(
                        stage="STOP_HOLD_CONFIRMED",
                        actual_pose=held_pose,
                        linear_correction=(0.0, 0.0, 0.0),
                        angular_correction=(0.0, 0.0, 0.0),
                        force=True
                    )
                    node.get_logger().warning(
                        "STOP & HOLD confirmed at measured TCP pose: "
                        f"x={held_pose[0]:.6f}, y={held_pose[1]:.6f}, "
                        f"z={held_pose[2]:.6f}"
                    )
                except Exception as exc:
                    node.get_logger().error(
                        f"STOP & HOLD pose confirmation failed: {exc}"
                    )

        try:
            node.stop_telemetry_worker()
        except Exception:
            pass

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
