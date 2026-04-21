from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class Detection:
    color: str
    bbox: Tuple[int, int, int, int]
    area: float
    center_x: int
    center_y: int
    distance_cm: Optional[float]


@dataclass
class DriveCommand:
    servo_angle: int
    speed: int
    reason: str
    error_x: float
    target_x: float
    active_color: Optional[str]
