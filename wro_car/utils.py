from typing import Optional

import numpy as np

from .config import RGB_HORIZONTAL_FOV_DEG


def clamp(value: float, min_value: float, max_value: float) -> float:
    return max(min_value, min(max_value, value))


def nothing(_: int) -> None:
    pass


def get_focal_length_px(frame_width: int) -> float:
    half_fov_rad = np.deg2rad(RGB_HORIZONTAL_FOV_DEG / 2.0)
    return frame_width / (2.0 * np.tan(half_fov_rad))


def estimate_distance_cm(box_height_px: int, real_object_height_cm: float, focal_length_px: float) -> Optional[float]:
    if box_height_px <= 0 or real_object_height_cm <= 0:
        return None
    return (real_object_height_cm * focal_length_px) / float(box_height_px)
