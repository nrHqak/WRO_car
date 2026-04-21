import queue
import threading
import time
from typing import Dict, Optional

import serial
from serial import SerialException


class SerialComm:
    def __init__(self, port: str, baudrate: int, reconnect_delay: float = 2.0) -> None:
        self.port = port
        self.baudrate = baudrate
        self.reconnect_delay = reconnect_delay
        self.command_queue: "queue.Queue[str]" = queue.Queue()
        self.serial_conn: Optional[serial.Serial] = None
        self.worker: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.telemetry: Dict[str, float] = {}

    def start(self) -> None:
        self.worker = threading.Thread(target=self._worker_loop, daemon=True, name="serial-worker")
        self.worker.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.worker is not None:
            self.worker.join(timeout=2.0)
        self._close_serial()

    def _open_serial(self) -> bool:
        try:
            self.serial_conn = serial.Serial(self.port, self.baudrate, timeout=0.02, write_timeout=0.02)
            print(f"Serial подключен: {self.port} @ {self.baudrate}")
            return True
        except (SerialException, OSError) as exc:
            print(f"Не удалось открыть serial {self.port}: {exc}")
            self.serial_conn = None
            return False

    def _close_serial(self) -> None:
        if self.serial_conn is not None:
            try:
                self.serial_conn.close()
            except (SerialException, OSError):
                pass
        self.serial_conn = None

    def _parse_telemetry_line(self, raw_line: str) -> None:
        for token in raw_line.strip().split(";"):
            if ":" not in token:
                continue
            key, value = token.split(":", 1)
            key = key.strip().lower()
            value = value.strip()
            try:
                parsed_value = float(value)
            except ValueError:
                continue
            with self.lock:
                self.telemetry[key] = parsed_value

    def get_telemetry_snapshot(self) -> Dict[str, float]:
        with self.lock:
            return dict(self.telemetry)

    def send_servo(self, angle: int) -> None:
        self.command_queue.put(f"S:{int(angle)}\n")

    def send_speed(self, speed: int) -> None:
        self.command_queue.put(f"V:{int(speed)}\n")

    def send_drive_command(self, angle: int, speed: int) -> None:
        self.send_servo(angle)
        self.send_speed(speed)

    def _worker_loop(self) -> None:
        while not self.stop_event.is_set():
            if self.serial_conn is None and not self._open_serial():
                time.sleep(self.reconnect_delay)
                continue

            assert self.serial_conn is not None
            try:
                try:
                    command = self.command_queue.get(timeout=0.02)
                    self.serial_conn.write(command.encode("ascii"))
                except queue.Empty:
                    pass

                if self.serial_conn.in_waiting:
                    raw_line = self.serial_conn.readline().decode("utf-8", errors="ignore").strip()
                    if raw_line:
                        self._parse_telemetry_line(raw_line)
            except (SerialException, OSError) as exc:
                print(f"Serial ошибка, пробую переподключиться: {exc}")
                self._close_serial()
                time.sleep(self.reconnect_delay)
