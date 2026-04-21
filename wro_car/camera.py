import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import depthai as dai
import numpy as np

from .config import (
    FRAME_CENTER_X,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    GREEN_OBJECT_HEIGHT_CM,
    HSV_CONFIG_PATH,
    MIN_AREA,
    RED_OBJECT_HEIGHT_CM,
)
from .models import Detection
from .utils import estimate_distance_cm, get_focal_length_px, nothing


class CameraHandler:
    def __init__(
        self,
        frame_width: int = FRAME_WIDTH,
        frame_height: int = FRAME_HEIGHT,
        min_area: int = MIN_AREA,
        config_path: Path = HSV_CONFIG_PATH,
    ) -> None:
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.min_area = min_area
        self.config_path = config_path
        self.focal_length_px = get_focal_length_px(frame_width)
        self.pipeline: Optional[dai.Pipeline] = None
        self.q_rgb = None
        self.hsv_config = {
            "red": {
                "h1_min": 0,
                "h1_max": 10,
                "h2_min": 160,
                "h2_max": 180,
                "s_min": 100,
                "v_min": 100,
            },
            "green": {
                "h_min": 40,
                "h_max": 80,
                "s_min": 80,
                "v_min": 60,
            },
        }
        self.load_hsv_config(silent=True)
        self._create_trackbars()

    def _create_trackbars(self) -> None:
        cv2.namedWindow("RED Settings")
        cv2.namedWindow("GREEN Settings")

        cv2.createTrackbar("R H Min1", "RED Settings", 0, 180, nothing)
        cv2.createTrackbar("R H Max1", "RED Settings", 10, 180, nothing)
        cv2.createTrackbar("R H Min2", "RED Settings", 160, 180, nothing)
        cv2.createTrackbar("R H Max2", "RED Settings", 180, 180, nothing)
        cv2.createTrackbar("R S Min", "RED Settings", 100, 255, nothing)
        cv2.createTrackbar("R V Min", "RED Settings", 100, 255, nothing)

        cv2.createTrackbar("G H Min", "GREEN Settings", 40, 180, nothing)
        cv2.createTrackbar("G H Max", "GREEN Settings", 80, 180, nothing)
        cv2.createTrackbar("G S Min", "GREEN Settings", 80, 255, nothing)
        cv2.createTrackbar("G V Min", "GREEN Settings", 60, 255, nothing)

        self.apply_hsv_to_trackbars()

    def apply_hsv_to_trackbars(self) -> None:
        red = self.hsv_config["red"]
        green = self.hsv_config["green"]

        cv2.setTrackbarPos("R H Min1", "RED Settings", red["h1_min"])
        cv2.setTrackbarPos("R H Max1", "RED Settings", red["h1_max"])
        cv2.setTrackbarPos("R H Min2", "RED Settings", red["h2_min"])
        cv2.setTrackbarPos("R H Max2", "RED Settings", red["h2_max"])
        cv2.setTrackbarPos("R S Min", "RED Settings", red["s_min"])
        cv2.setTrackbarPos("R V Min", "RED Settings", red["v_min"])

        cv2.setTrackbarPos("G H Min", "GREEN Settings", green["h_min"])
        cv2.setTrackbarPos("G H Max", "GREEN Settings", green["h_max"])
        cv2.setTrackbarPos("G S Min", "GREEN Settings", green["s_min"])
        cv2.setTrackbarPos("G V Min", "GREEN Settings", green["v_min"])

    def read_hsv_from_trackbars(self) -> Dict[str, Dict[str, int]]:
        return {
            "red": {
                "h1_min": cv2.getTrackbarPos("R H Min1", "RED Settings"),
                "h1_max": cv2.getTrackbarPos("R H Max1", "RED Settings"),
                "h2_min": cv2.getTrackbarPos("R H Min2", "RED Settings"),
                "h2_max": cv2.getTrackbarPos("R H Max2", "RED Settings"),
                "s_min": cv2.getTrackbarPos("R S Min", "RED Settings"),
                "v_min": cv2.getTrackbarPos("R V Min", "RED Settings"),
            },
            "green": {
                "h_min": cv2.getTrackbarPos("G H Min", "GREEN Settings"),
                "h_max": cv2.getTrackbarPos("G H Max", "GREEN Settings"),
                "s_min": cv2.getTrackbarPos("G S Min", "GREEN Settings"),
                "v_min": cv2.getTrackbarPos("G V Min", "GREEN Settings"),
            },
        }

    def save_hsv_config(self) -> None:
        self.hsv_config = self.read_hsv_from_trackbars()
        self.config_path.write_text(json.dumps(self.hsv_config, indent=2), encoding="utf-8")
        print(f"HSV-настройки сохранены в {self.config_path.resolve()}")

    def load_hsv_config(self, silent: bool = False) -> None:
        if not self.config_path.exists():
            if not silent:
                print(f"Файл {self.config_path} не найден, используются значения по умолчанию.")
            return

        try:
            self.hsv_config = json.loads(self.config_path.read_text(encoding="utf-8"))
            if not silent:
                print(f"HSV-настройки загружены из {self.config_path.resolve()}")
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Не удалось загрузить HSV-конфиг: {exc}")

    def setup_pipeline(self) -> None:
        self.pipeline = dai.Pipeline()
        camera = self.pipeline.create(dai.node.Camera).build()
        self.q_rgb = camera.requestOutput(
            (self.frame_width, self.frame_height),
            dai.ImgFrame.Type.BGR888p,
        ).createOutputQueue()
        self.pipeline.start()

    def get_frame(self) -> Optional[np.ndarray]:
        if self.q_rgb is None:
            return None
        in_rgb = self.q_rgb.get()
        if in_rgb is None:
            return None
        return in_rgb.getCvFrame()

    def _extract_contours(
        self,
        frame: np.ndarray,
        mask: np.ndarray,
        color: str,
        real_height_cm: float,
        draw_color: Tuple[int, int, int],
    ) -> List[Detection]:
        detections: List[Detection] = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area == 0:
                continue

            solidity = area / hull_area
            if solidity < 0.5:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / float(h)
            if aspect_ratio > 4.0 or aspect_ratio < 0.25:
                continue

            distance_cm = estimate_distance_cm(h, real_height_cm, self.focal_length_px)
            center_x = x + w // 2
            center_y = y + h // 2
            detections.append(
                Detection(
                    color=color,
                    bbox=(x, y, w, h),
                    area=area,
                    center_x=center_x,
                    center_y=center_y,
                    distance_cm=distance_cm,
                )
            )

            distance_text = f"{distance_cm / 100.0:.2f}m" if distance_cm is not None else "n/a"
            cv2.rectangle(frame, (x, y), (x + w, y + h), draw_color, 2)
            cv2.circle(frame, (center_x, center_y), 4, draw_color, -1)
            cv2.putText(
                frame,
                f"{color.upper()} {int(area)}px {distance_text}",
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                draw_color,
                2,
            )

        return detections

    def detect_objects(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Detection], Dict[str, np.ndarray]]:
        self.hsv_config = self.read_hsv_from_trackbars()
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

        red_cfg = self.hsv_config["red"]
        green_cfg = self.hsv_config["green"]

        mask_red1 = cv2.inRange(
            hsv,
            np.array([red_cfg["h1_min"], red_cfg["s_min"], red_cfg["v_min"]]),
            np.array([red_cfg["h1_max"], 255, 255]),
        )
        mask_red2 = cv2.inRange(
            hsv,
            np.array([red_cfg["h2_min"], red_cfg["s_min"], red_cfg["v_min"]]),
            np.array([red_cfg["h2_max"], 255, 255]),
        )
        mask_red = cv2.bitwise_or(mask_red1, mask_red2)
        mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, kernel)
        mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)

        mask_green = cv2.inRange(
            hsv,
            np.array([green_cfg["h_min"], green_cfg["s_min"], green_cfg["v_min"]]),
            np.array([green_cfg["h_max"], 255, 255]),
        )
        mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_CLOSE, kernel)
        mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel)
        mask_green = cv2.GaussianBlur(mask_green, (7, 7), 0)
        _, mask_green = cv2.threshold(mask_green, 127, 255, cv2.THRESH_BINARY)

        detections: List[Detection] = []
        detections.extend(self._extract_contours(frame, mask_red, "red", RED_OBJECT_HEIGHT_CM, (0, 0, 255)))
        detections.extend(self._extract_contours(frame, mask_green, "green", GREEN_OBJECT_HEIGHT_CM, (0, 255, 0)))

        cv2.line(frame, (FRAME_CENTER_X, 0), (FRAME_CENTER_X, self.frame_height), (255, 255, 255), 1)
        return frame, detections, {"red": mask_red, "green": mask_green}

    def print_current_hsv(self) -> None:
        cfg = self.read_hsv_from_trackbars()
        print("\n=== ФИНАЛЬНЫЕ ЗНАЧЕНИЯ HSV ===")
        print(f"RED_LOWER_1 = np.array([{cfg['red']['h1_min']}, {cfg['red']['s_min']}, {cfg['red']['v_min']}])")
        print(f"RED_UPPER_1 = np.array([{cfg['red']['h1_max']}, 255, 255])")
        print(f"RED_LOWER_2 = np.array([{cfg['red']['h2_min']}, {cfg['red']['s_min']}, {cfg['red']['v_min']}])")
        print(f"RED_UPPER_2 = np.array([{cfg['red']['h2_max']}, 255, 255])")
        print(f"GREEN_LOWER = np.array([{cfg['green']['h_min']}, {cfg['green']['s_min']}, {cfg['green']['v_min']}])")
        print(f"GREEN_UPPER = np.array([{cfg['green']['h_max']}, 255, 255])")
