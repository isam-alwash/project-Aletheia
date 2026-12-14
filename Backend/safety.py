import threading
from dataclasses import dataclass
from config import CFG


@dataclass
class StepCommand:
    motor: int
    steps: int


class SafetyGuard:
    """Thread-safe E-STOP interlock, sequence generator, and motor soft-limit guard."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._estop = False
        self._joint_steps = {1: 0, 2: 0}
        self._seq = 0

    @property
    def estop(self) -> bool:
        with self._lock:
            return self._estop

    def engage_estop(self) -> None:
        with self._lock:
            self._estop = True

    def reset_estop(self) -> None:
        with self._lock:
            self._estop = False

    def next_seq(self) -> int:
        with self._lock:
            self._seq = (self._seq + 1) & 0xFFFF
            return self._seq

    def current_seq(self) -> int:
        with self._lock:
            return self._seq

    def joints(self) -> dict[str, int]:
        with self._lock:
            return {"m1": self._joint_steps[1], "m2": self._joint_steps[2]}

    def reset_joint_counters(self) -> None:
        with self._lock:
            self._joint_steps[1] = 0
            self._joint_steps[2] = 0

    def validate_and_clamp(
        self, motor: int, steps: int
    ) -> tuple[bool, StepCommand | None, str]:
        with self._lock:
            if self._estop:
                return False, None, "E-STOP active"

            if motor not in (1, 2):
                return False, None, "Invalid motor id"

            if not isinstance(steps, int) or isinstance(steps, bool) or steps == 0:
                return False, None, "Steps must be a non-zero integer"

            clamped = max(-CFG.max_jog_steps, min(CFG.max_jog_steps, steps))
            min_bound = CFG.m1_min_steps if motor == 1 else CFG.m2_min_steps
            max_bound = CFG.m1_max_steps if motor == 1 else CFG.m2_max_steps

            current = self._joint_steps[motor]
            target_pos = max(min_bound, min(max_bound, current + clamped))
            allowed_delta = target_pos - current

            if allowed_delta == 0:
                return False, None, f"Motor {motor} at soft limit"

            self._joint_steps[motor] = target_pos
            return True, StepCommand(motor=motor, steps=allowed_delta), "OK"
