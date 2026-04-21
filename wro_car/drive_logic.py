import math
from typing import Dict, List, Optional

from .config import (
    DEFAULT_CRUISE_SPEED,
    FRAME_WIDTH,
    MAX_SPEED,
    MIN_SPEED,
    NEUTRAL_SERVO_ANGLE,
    SERVO_MAX_ANGLE,
    SERVO_MIN_ANGLE,
)
from .models import Detection, DriveCommand
from .pid import PIDController
from .utils import clamp


class DriveLogic:
    def __init__(
        self,
        frame_width: int = FRAME_WIDTH,
        neutral_angle: int = NEUTRAL_SERVO_ANGLE,
        servo_min_angle: int = SERVO_MIN_ANGLE,
        servo_max_angle: int = SERVO_MAX_ANGLE,
        deadzone_px: int = 20,
        cruise_speed: int = DEFAULT_CRUISE_SPEED,
    ) -> None:
        self.frame_width = frame_width
        self.frame_center_x = frame_width / 2.0
        self.neutral_angle = neutral_angle
        self.servo_min_angle = servo_min_angle
        self.servo_max_angle = servo_max_angle
        self.deadzone_px = deadzone_px
        self.cruise_speed = cruise_speed

        self.pid = PIDController(kp=0.10, ki=0.0, kd=0.015, integral_limit=400.0)
        self.heading_pid = PIDController(kp=1.4, ki=0.0, kd=0.02, integral_limit=100.0)
        self.heading_lock: Optional[float] = None

    def _choose_primary_detection(self, detections: List[Detection]) -> Optional[Detection]:
        if not detections:
            return None
        return min(
            detections,
            key=lambda item: item.distance_cm if item.distance_cm is not None else float("inf"),
        )

    def _distance_factor(self, distance_cm: Optional[float]) -> float:
        if distance_cm is None:
            return 0.5
        return clamp((140.0 - distance_cm) / 100.0, 0.0, 1.0)

    def _compute_avoidance_target_x(self, detection: Detection) -> float:
        distance_factor = self._distance_factor(detection.distance_cm)
        clearance_px = 70.0 + 140.0 * distance_factor

        if detection.color == "green":
            target_x = detection.center_x - clearance_px
        else:
            target_x = detection.center_x + clearance_px

        return clamp(target_x, 0.0, float(self.frame_width - 1))

    def _compute_speed(self, distance_cm: Optional[float], steering_delta: float) -> int:
        if distance_cm is None:
            speed = self.cruise_speed - min(abs(steering_delta) * 0.2, 20.0)
            return int(clamp(speed, MIN_SPEED, MAX_SPEED))

        distance_factor = self._distance_factor(distance_cm)
        speed = self.cruise_speed - 35.0 * distance_factor - min(abs(steering_delta) * 0.25, 18.0)
        return int(clamp(speed, MIN_SPEED, MAX_SPEED))

    def _heading_correction(self, telemetry: Dict[str, float], timestamp: float) -> float:
        gyro_yaw = telemetry.get("yaw")
        if gyro_yaw is None:
            self.heading_lock = None
            self.heading_pid.reset()
            return 0.0

        if self.heading_lock is None:
            self.heading_lock = gyro_yaw
            self.heading_pid.reset()
            return 0.0

        heading_error = self.heading_lock - gyro_yaw
        heading_error = math.atan2(math.sin(math.radians(heading_error)), math.cos(math.radians(heading_error)))
        heading_error_deg = math.degrees(heading_error)
        return self.heading_pid.update(heading_error_deg, timestamp)

    def compute_command(
        self,
        detections: List[Detection],
        telemetry: Dict[str, float],
        timestamp: float,
    ) -> DriveCommand:
        primary = self._choose_primary_detection(detections)

        if primary is None:
            steering_delta = self._heading_correction(telemetry, timestamp)
            servo = int(clamp(self.neutral_angle + steering_delta, self.servo_min_angle, self.servo_max_angle))
            return DriveCommand(
                servo_angle=servo,
                speed=self.cruise_speed,
                reason="Нет столбиков, удержание курса",
                error_x=0.0,
                target_x=self.frame_center_x,
                active_color=None,
            )

        self.heading_lock = telemetry.get("yaw", self.heading_lock)
        target_x = self._compute_avoidance_target_x(primary)
        error_x = target_x - self.frame_center_x

        if abs(error_x) < self.deadzone_px:
            error_x = 0.0

        steering_delta = self.pid.update(error_x, timestamp)
        servo = int(clamp(self.neutral_angle + steering_delta, self.servo_min_angle, self.servo_max_angle))
        speed = self._compute_speed(primary.distance_cm, steering_delta)

        reason = "Зелёный столбик, объезд слева" if primary.color == "green" else "Красный столбик, объезд справа"
        return DriveCommand(
            servo_angle=servo,
            speed=speed,
            reason=reason,
            error_x=error_x,
            target_x=target_x,
            active_color=primary.color,
        )
