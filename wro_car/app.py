import time

import cv2

from .camera import CameraHandler
from .config import NEUTRAL_SERVO_ANGLE, SERIAL_BAUDRATE, SERIAL_PORT, SERIAL_RECONNECT_DELAY
from .drive_logic import DriveLogic
from .serial_comm import SerialComm
from .ui import draw_debug_overlay


def main() -> None:
    camera_handler = CameraHandler()
    drive_logic = DriveLogic()
    serial_comm = SerialComm(
        port=SERIAL_PORT,
        baudrate=SERIAL_BAUDRATE,
        reconnect_delay=SERIAL_RECONNECT_DELAY,
    )

    serial_comm.start()
    camera_handler.setup_pipeline()

    start_time = time.monotonic()
    frame_counter = 0

    print("Система запущена.")
    print("Q или ESC - выход")
    print("S - сохранить HSV в json")
    print("L - загрузить HSV из json")
    print("Используется текстовый протокол: S:<angle> и V:<speed>")

    try:
        while camera_handler.pipeline is not None and camera_handler.pipeline.isRunning():
            frame = camera_handler.get_frame()
            if frame is None:
                continue

            timestamp = time.monotonic()
            frame_counter += 1

            annotated_frame, detections, masks = camera_handler.detect_objects(frame)
            telemetry = serial_comm.get_telemetry_snapshot()
            command = drive_logic.compute_command(detections, telemetry, timestamp)
            serial_comm.send_drive_command(command.servo_angle, command.speed)

            fps = frame_counter / max(timestamp - start_time, 1e-6)
            draw_debug_overlay(annotated_frame, command, telemetry, detections, fps)

            cv2.imshow("Mask RED", masks["red"])
            cv2.imshow("Mask GREEN", masks["green"])
            cv2.imshow("OAK-1 WRO Drive", annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("s"), ord("ы")):
                camera_handler.save_hsv_config()
            if key in (ord("l"), ord("д")):
                camera_handler.load_hsv_config()
                camera_handler.apply_hsv_to_trackbars()

    finally:
        serial_comm.send_drive_command(NEUTRAL_SERVO_ANGLE, 0)
        time.sleep(0.05)
        serial_comm.stop()
        camera_handler.print_current_hsv()
        cv2.destroyAllWindows()
