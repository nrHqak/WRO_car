from typing import Dict, List

import cv2
import numpy as np

from .config import FRAME_HEIGHT
from .models import Detection, DriveCommand


def draw_debug_overlay(
    frame: np.ndarray,
    command: DriveCommand,
    telemetry: Dict[str, float],
    detections: List[Detection],
    fps: float,
) -> None:
    cv2.line(frame, (int(command.target_x), 0), (int(command.target_x), FRAME_HEIGHT), (0, 255, 255), 2)

    status_lines = [
        f"Mode: {command.reason}",
        f"Servo: {command.servo_angle} deg  Speed: {command.speed}",
        f"ErrorX: {command.error_x:.1f}px  TargetX: {command.target_x:.1f}px",
        f"Yaw: {telemetry.get('yaw', float('nan')):.2f}" if "yaw" in telemetry else "Yaw: n/a",
        f"Objects: {len(detections)}  FPS: {fps:.2f}",
    ]

    for idx, line in enumerate(status_lines):
        cv2.putText(
            frame,
            line,
            (10, 28 + idx * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
