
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
import signal
import json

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

from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.srv import GetCartesianPath


DEFAULT_PLAYER_CONFIG = {
    "joint_limit_margin": 0.02,
    "limit_replan_attempts": 25,
    "position_tolerance": 0.005,
    "orientation_tolerance": 0.05235987755982989,
    "servo_rate": 100,
    "servo_linear_gain": 0.8,
    "servo_angular_gain": 0.8,
    "max_linear_speed": 0.015,
    "max_angular_speed": 0.08,
    "joint_limits": {
        "openarmx_left_joint1": [
            -1.25,
            3
        ],
        "openarmx_left_joint2": [
            -1.7,
            1.7
        ],
        "openarmx_left_joint3": [
            -1.57,
            1.57
        ],
        "openarmx_left_joint4": [
            0,
            1.8
        ],
        "openarmx_left_joint5": [
            -1.5,
            1.5
        ],
        "openarmx_left_joint6": [
            -0.75,
            0.75
        ],
        "openarmx_left_joint7": [
            -1.4,
            1.4
        ]
    }
}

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
        self.telemetry_publish_period = 0.10
        self.last_telemetry_publish = 0.0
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

        # Motion and safety settings are loaded from the adjacent JSON file.
        self.config_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "openarmx_csv_servo_player_config.json"
        )
        self.player_config = self._load_player_config()
        self._apply_player_config(self.player_config)

        # Cartesian planning
        self.cartesian_max_step = 0.0025
        self.cartesian_min_fraction = 0.999
        self.max_csv_jump = 0.50

        # Servo timing and acceleration limits remain internal controller safeguards.
        self.max_correction_time = 15.0
        self.max_linear_acceleration = 0.12
        self.max_angular_acceleration = 0.8
        self.servo_log_period = 0.25
        self.command_tf_cache_period = 0.5

        # Feedback freshness
        self.max_feedback_age = 0.5

        # Cartesian route search geometry is intentionally not exposed as a GUI setting.
        self.limit_detour_distances = (0.04, 0.08, 0.12)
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

        self.get_logger().info(
            "OpenArmX CSV Servo Player initialized"
        )

        self.get_logger().info(
            f"Execution enabled: {self.execute_enabled}"
        )
        self.publish_telemetry(stage="CONFIG_LOADED", force=True)

    @staticmethod
    def _validate_player_config(config):
        required = set(DEFAULT_PLAYER_CONFIG)
        if not isinstance(config, dict) or set(config) != required:
            present = set(config) if isinstance(config, dict) else set()
            raise ValueError(
                f"Invalid config keys. Missing={sorted(required - present)}, "
                f"extra={sorted(present - required)}"
            )
        normalized = dict(config)
        for key in (
            "position_tolerance", "orientation_tolerance", "servo_rate",
            "max_linear_speed", "max_angular_speed"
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
        expected_names = set(DEFAULT_PLAYER_CONFIG["joint_limits"])
        if not isinstance(limits, dict) or set(limits) != expected_names:
            raise ValueError("joint_limits must contain exactly left arm joints 1 through 7")
        margin = normalized["joint_limit_margin"]
        normalized_limits = {}
        for name in DEFAULT_PLAYER_CONFIG["joint_limits"]:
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
        normalized["joint_limits"] = normalized_limits
        return normalized

    def _load_player_config(self):
        if not os.path.isfile(self.config_path):
            raise FileNotFoundError(
                f"Required player configuration file not found: {self.config_path}"
            )
        with open(self.config_path, "r", encoding="utf-8") as stream:
            return self._validate_player_config(json.load(stream))

    @staticmethod
    def _left_urdf_joint_bounds(joint_name, raw_bounds):
        """Apply the exact left-arm V10 Xacro joint-limit transform.

        J1: openarmx-limits uses offset=-2.094396, with default reflect=+1.
        J2: left arm explicitly uses reflect=-1 and offset=-pi/2.
        J3-J7: the Xacro passes YAML bounds without reflect or offset.
        """
        raw_low, raw_high = (float(raw_bounds[0]), float(raw_bounds[1]))
        if joint_name.endswith("joint1"):
            offset = -2.094396
            return raw_low + offset, raw_high + offset
        if joint_name.endswith("joint2"):
            reflect = -1.0
            offset = -math.pi / 2.0
            first = raw_low * reflect + offset
            second = raw_high * reflect + offset
            return min(first, second), max(first, second)
        return min(raw_low, raw_high), max(raw_low, raw_high)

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
        # JSON config stores the untransformed joint_limits.yaml values.
        # Convert them into the actual left-arm joint coordinates used by URDF/MoveIt.
        self.config_joint_limits = {
            name: tuple(bounds) for name, bounds in validated["joint_limits"].items()
        }
        self.joint_limits = {
            name: self._left_urdf_joint_bounds(name, bounds)
            for name, bounds in self.config_joint_limits.items()
        }
        self.get_logger().info(
            "LEFT ARM JOINT LIMITS (RAW YAML -> URDF/MOVEIT): " + "; ".join(
                f"{name} raw=[{self.config_joint_limits[name][0]:.6f}, "
                f"{self.config_joint_limits[name][1]:.6f}] -> "
                f"urdf=[{bounds[0]:.6f}, {bounds[1]:.6f}] rad"
                for name, bounds in self.joint_limits.items()
            )
        )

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
        safe_low = low if abs(low) <= 1e-9 else low + margin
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

    def publish_telemetry(
        self, stage=None, actual_pose=None,
        linear_correction=None, angular_correction=None, force=False
    ):
        """Publish a compact JSON snapshot without blocking robot control."""
        now = time.monotonic()
        if not force and now - self.last_telemetry_publish < self.telemetry_publish_period:
            return
        if stage is not None:
            self.telemetry_stage = str(stage)
        if actual_pose is not None:
            self.telemetry_actual_pose = tuple(float(v) for v in actual_pose)
        if linear_correction is not None:
            self.telemetry_linear_correction = tuple(float(v) for v in linear_correction)
        if angular_correction is not None:
            self.telemetry_angular_correction = tuple(float(v) for v in angular_correction)

        joint_feedback_age = None
        joint_feedback_fresh = False
        joint_feedback_stamp = None
        if self.joint_state_received_at is not None:
            joint_feedback_age = max(0.0, time.monotonic() - self.joint_state_received_at)
            joint_feedback_fresh = joint_feedback_age <= self.max_feedback_age
        if now - self.joint_feedback_publishers_checked_at >= 1.0:
            try:
                self.joint_feedback_publishers = sorted({
                    info.node_name
                    for info in self.get_publishers_info_by_topic("/joint_states")
                })
            except Exception:
                self.joint_feedback_publishers = []
            self.joint_feedback_publishers_checked_at = now
        if self.joint_state is not None:
            stamp = self.joint_state.header.stamp
            joint_feedback_stamp = f"{int(stamp.sec)}.{int(stamp.nanosec):09d}"
        joint_actual, joint_target, joint_error = {}, {}, {}
        if self.joint_state is not None:
            positions = dict(zip(self.joint_state.name, self.joint_state.position))
            for name in self.joint_names:
                if name in positions and math.isfinite(positions[name]):
                    actual = float(positions[name])
                    joint_actual[name] = actual
                    if name in self.telemetry_joint_target:
                        target = float(self.telemetry_joint_target[name])
                        joint_target[name] = target
                        joint_error[name] = target - actual

        position_error = orientation_error = None
        position_error_xyz = quaternion_component_error = None
        if self.telemetry_target_pose is not None and self.telemetry_actual_pose is not None:
            try:
                pe, oe, pvec, _ = pose_errors(
                    self.telemetry_target_pose, self.telemetry_actual_pose
                )
                position_error = float(pe)
                orientation_error = float(oe)
                # Signed error convention for operator diagnostics:
                # positive means the actual TCP is beyond the target coordinate;
                # negative means it has not reached the target coordinate.
                position_error_xyz = [
                    float(self.telemetry_actual_pose[i] - self.telemetry_target_pose[i])
                    for i in range(3)
                ]
                target_q = tuple(self.telemetry_target_pose[3:7])
                actual_q = tuple(self.telemetry_actual_pose[3:7])
                if sum(a * b for a, b in zip(target_q, actual_q)) < 0.0:
                    actual_q = tuple(-v for v in actual_q)
                quaternion_component_error = [
                    float(actual_q[i] - target_q[i]) for i in range(4)
                ]
            except Exception:
                pass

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
        for name in self.joint_names:
            low, high, safe_low, safe_high = self.effective_joint_bounds(name)
            actual = joint_actual.get(name)
            target = joint_target.get(name)
            planned_range = self.last_trajectory_joint_range.get(name, {})
            trajectory_min = planned_range.get("min")
            trajectory_max = planned_range.get("max")
            actual_excess = (
                max(safe_low - float(actual), float(actual) - safe_high, 0.0)
                if actual is not None else 0.0
            )
            plan_excess_candidates = []
            if target is not None:
                plan_excess_candidates.append(
                    max(safe_low - float(target), float(target) - safe_high, 0.0)
                )
            if trajectory_min is not None:
                plan_excess_candidates.append(max(safe_low - float(trajectory_min), 0.0))
            if trajectory_max is not None:
                plan_excess_candidates.append(max(float(trajectory_max) - safe_high, 0.0))
            plan_excess = max(plan_excess_candidates, default=0.0)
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
                "trajectory_min_rad": trajectory_min,
                "trajectory_max_rad": trajectory_max,
                "actual_limit_excess_rad": actual_excess,
                "plan_limit_excess_rad": plan_excess,
                "plan_limit_violation": plan_excess > 1e-6
            }

        payload = {
            "timestamp": time.time(),
            "config_path": self.config_path,
            "config": self.player_config,
            "joint_limit_state": joint_limit_state,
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
            "actual_pose": list(self.telemetry_actual_pose) if self.telemetry_actual_pose is not None else None,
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
            "joint_feedback_topic": "/joint_states",
            "joint_feedback_age_sec": joint_feedback_age,
            "joint_feedback_fresh": bool(joint_feedback_fresh),
            "joint_feedback_stamp": joint_feedback_stamp,
            "joint_feedback_publishers": list(self.joint_feedback_publishers),
            "joint_target_rad": joint_target,
            "joint_error_rad": joint_error,
            "linear_correction_mps": list(self.telemetry_linear_correction),
            "angular_correction_rps": list(self.telemetry_angular_correction),
            "servo_status": self.servo_status,
            "fault": self.telemetry_fault,
            "last_error": self.telemetry_last_error
        }
        self.last_telemetry_payload = payload
        self.telemetry_recent_samples.append(payload)
        if len(self.telemetry_recent_samples) > 300:
            del self.telemetry_recent_samples[:-300]
        msg = String()
        msg.data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
        self.telemetry_pub.publish(msg)
        self.last_telemetry_publish = now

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
            low, high, safe_low, safe_high = self.effective_joint_bounds(name)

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
                f"physical=[{low:.5f}, {high:.5f}], "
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
    # Cartesian planning
    # ========================================================

    def _make_limit_detour_poses(self, start_pose, target_pose):
        """Generate deterministic Cartesian via-points around the direct segment."""
        # Midpoint orientation uses a normalized quaternion blend.
        q0 = tuple(start_pose[3:7])
        q1 = tuple(target_pose[3:7])
        if sum(a * b for a, b in zip(q0, q1)) < 0.0:
            q1 = tuple(-v for v in q1)
        q_mid = quaternion_normalize(
            tuple(0.5 * (a + b) for a, b in zip(q0, q1))
        )

        midpoint = tuple(
            0.5 * (start_pose[k] + target_pose[k])
            for k in range(3)
        )

        # Axial and face-diagonal offsets explore different Cartesian corridors.
        directions = [
            (1, 0, 0), (-1, 0, 0),
            (0, 1, 0), (0, -1, 0),
            (0, 0, 1), (0, 0, -1),
            (1, 1, 0), (1, -1, 0),
            (-1, 1, 0), (-1, -1, 0),
            (1, 0, 1), (1, 0, -1),
            (-1, 0, 1), (-1, 0, -1),
            (0, 1, 1), (0, 1, -1),
            (0, -1, 1), (0, -1, -1),
        ]

        candidates = []
        for distance in self.limit_detour_distances:
            for direction in directions:
                norm = math.sqrt(sum(v * v for v in direction))
                offset = tuple(distance * v / norm for v in direction)
                via = (
                    midpoint[0] + offset[0],
                    midpoint[1] + offset[1],
                    midpoint[2] + offset[2],
                    q_mid[0], q_mid[1], q_mid[2], q_mid[3]
                )
                candidates.append(via)

        return candidates

    def plan_cartesian_segment(self, target_pose):
        if not self.cartesian_client.wait_for_service(
            timeout_sec=10.0
        ):
            raise RuntimeError(
                "/compute_cartesian_path unavailable"
            )

        start_pose = self.get_tcp_pose()
        detours = self._make_limit_detour_poses(
            start_pose, target_pose
        )
        candidates = [None] + detours
        candidates = candidates[:self.limit_replan_attempts]

        last_error = None

        for attempt, via_pose in enumerate(candidates, start=1):
            route_name = (
                "DIRECT"
                if via_pose is None
                else f"DETOUR-{attempt - 1}"
            )

            try:
                request = GetCartesianPath.Request()

                request.header.frame_id = self.base_frame
                request.header.stamp = self.get_clock().now().to_msg()

                request.start_state.is_diff = True
                request.group_name = self.group_name
                request.link_name = self.tcp_link

                request.max_step = self.cartesian_max_step
                request.jump_threshold = 0.0
                request.avoid_collisions = True

                if via_pose is None:
                    waypoint_poses = [target_pose]
                else:
                    waypoint_poses = [via_pose, target_pose]

                request.waypoints = [
                    self.pose_to_msg(pose).pose
                    for pose in waypoint_poses
                ]

                self.get_logger().info(
                    f"Cartesian route search {attempt}/"
                    f"{len(candidates)}: {route_name}"
                )

                future = self.cartesian_client.call_async(request)
                response = self.wait_future(
                    future,
                    30.0,
                    f"Cartesian planning ({route_name})"
                )

                if response is None:
                    raise RuntimeError(
                        f"No Cartesian planning response ({route_name})"
                    )

                if response.error_code.val != 1:
                    raise RuntimeError(
                        f"Cartesian planning failed ({route_name}): "
                        f"{response.error_code.val}"
                    )

                fraction = float(response.fraction)
                self.get_logger().info(
                    f"{route_name} Cartesian fraction: {fraction:.4f}"
                )

                if fraction < self.cartesian_min_fraction:
                    raise RuntimeError(
                        f"{route_name} path incomplete: {fraction:.4f}"
                    )

                trajectory = response.solution
                self.validate_trajectory(trajectory)

                self.get_logger().info(
                    f"VALID ROUTE FOUND: {route_name} "
                    f"(attempt {attempt}/{len(candidates)})"
                )
                return trajectory

            except JointLimitMarginError as exc:
                last_error = exc
                self.get_logger().warning(
                    f"{route_name} rejected by joint_limit_margin: {exc}"
                )

            except RuntimeError as exc:
                last_error = exc
                self.get_logger().warning(
                    f"{route_name} unavailable; trying another route: {exc}"
                )

        raise RuntimeError(
            "NO SAFE CARTESIAN ROUTE FOUND. "
            f"All {len(candidates)} route attempts failed. "
            "Robot motion was not started for this waypoint. "
            f"Last error: {last_error}"
        )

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
    # Waypoint processing
    # ========================================================

    def process_waypoint(
        self,
        waypoint,
        group_id,
        waypoint_index
    ):
        target = waypoint["pose"]
        self.telemetry_group_id = str(group_id)
        self.telemetry_waypoint_index = int(waypoint_index)
        self.telemetry_csv_index = self.telemetry_completed + 1
        self.telemetry_csv_line = int(waypoint["line"])
        self.telemetry_target_pose = tuple(target)
        self.telemetry_joint_target = {}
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

            for index, waypoint in enumerate(
                waypoints,
                start=1
            ):
                self.process_waypoint(
                    waypoint,
                    group_id,
                    index
                )

                completed += 1
                self.telemetry_completed = completed
                self.publish_telemetry(
                    stage="PLAYBACK_PROGRESS",
                    actual_pose=self.get_tcp_pose(),
                    force=True
                )

                self.get_logger().info(
                    f"Progress: {completed}/{total}"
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

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
