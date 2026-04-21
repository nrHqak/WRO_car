from typing import Optional

from .utils import clamp


class PIDController:
    def __init__(self, kp: float, ki: float = 0.0, kd: float = 0.0, integral_limit: float = 1000.0) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_time: Optional[float] = None

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_time = None

    def update(self, error: float, timestamp: float) -> float:
        if self.prev_time is None:
            dt = 0.0
        else:
            dt = max(timestamp - self.prev_time, 1e-3)

        self.integral += error * dt
        self.integral = clamp(self.integral, -self.integral_limit, self.integral_limit)
        derivative = 0.0 if dt == 0.0 else (error - self.prev_error) / dt

        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.prev_error = error
        self.prev_time = timestamp
        return output
