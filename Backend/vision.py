import threading
import time
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - allows headless unit checks without OpenCV
    cv2 = None  # type: ignore[assignment]


class VisionTracker:
    """
    Host-side vision processor for frames captured by the Lenovo D33 / phone
    WebRTC camera. Tracks both the arm end-effector LED and the live
    demonstration marker without any V4L2 or external overhead camera dependency.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_frame_ts: float = 0.0
        self._camera_facing: str = "environment"
        self._led_state: dict[str, float | bool] = {
            "x": 0.5,
            "y": 0.5,
            "detected": False,
        }
        self._demo_state: dict[str, float | bool] = {
            "x": 0.5,
            "y": 0.5,
            "vx": 0.0,
            "vy": 0.0,
            "detected": False,
        }
        self._prev_demo_pos: tuple[float, float] | None = None

        # HSV bounds for end-effector LED (bright warm/red-amber or high-value point)
        self._led_lower = np.array([0, 120, 180], dtype=np.uint8)
        self._led_upper = np.array([180, 255, 255], dtype=np.uint8)

        # HSV bounds for live demonstration marker (green/cyan marker)
        self._demo_lower = np.array([35, 90, 90], dtype=np.uint8)
        self._demo_upper = np.array([95, 255, 255], dtype=np.uint8)

    @staticmethod
    def _find_centroid(
        hsv: np.ndarray, lower: np.ndarray, upper: np.ndarray, w: int, h: int
    ) -> tuple[bool, float, float]:
        if cv2 is None or w <= 0 or h <= 0:
            return False, 0.5, 0.5
        mask = cv2.inRange(hsv, lower, upper)
        moments = cv2.moments(mask)
        if moments["m00"] > 25:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
            nx = float(np.clip(cx / w, 0.0, 1.0))
            ny = float(np.clip(cy / h, 0.0, 1.0))
            return True, nx, ny
        return False, 0.5, 0.5

    def set_camera_facing(self, facing: str) -> None:
        with self._lock:
            self._camera_facing = facing

    def set_hsv_bounds(
        self,
        target: str,
        lower: list[int] | tuple[int, int, int],
        upper: list[int] | tuple[int, int, int],
    ) -> None:
        lo = np.array(lower, dtype=np.uint8)
        hi = np.array(upper, dtype=np.uint8)
        with self._lock:
            if target == "led":
                self._led_lower = lo
                self._led_upper = hi
            elif target == "demo":
                self._demo_lower = lo
                self._demo_upper = hi

    def process_jpeg_frame(
        self, jpeg_bytes: bytes, facing: str | None = None
    ) -> tuple[dict[str, float | bool], dict[str, float | bool]]:
        """Decode a JPEG frame from the browser WebRTC canvas and update LED & demo states."""
        if cv2 is None or not jpeg_bytes:
            return self.get_latest_states()

        buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame is None:
            return self.get_latest_states()

        h, w, _ = frame.shape
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        with self._lock:
            led_lower, led_upper = self._led_lower, self._led_upper
            demo_lower, demo_upper = self._demo_lower, self._demo_upper

        led_ok, lx, ly = self._find_centroid(hsv, led_lower, led_upper, w, h)
        demo_ok, dx, dy = self._find_centroid(hsv, demo_lower, demo_upper, w, h)

        return self._update_states(
            led_ok=led_ok,
            lx=lx,
            ly=ly,
            demo_ok=demo_ok,
            dx=dx,
            dy=dy,
            facing=facing,
        )

    def ingest_client_tracking(
        self,
        led: dict[str, float | bool] | None,
        demo: dict[str, float | bool] | None,
        facing: str | None = None,
    ) -> tuple[dict[str, float | bool], dict[str, float | bool]]:
        """Accept pre-computed normalized detections as a lightweight fallback."""
        led_ok = bool(led and led.get("detected"))
        lx = float(np.clip(float(led["x"]), 0.0, 1.0)) if led_ok and led else 0.5
        ly = float(np.clip(float(led["y"]), 0.0, 1.0)) if led_ok and led else 0.5

        demo_ok = bool(demo and demo.get("detected"))
        dx = float(np.clip(float(demo["x"]), 0.0, 1.0)) if demo_ok and demo else 0.5
        dy = float(np.clip(float(demo["y"]), 0.0, 1.0)) if demo_ok and demo else 0.5

        return self._update_states(
            led_ok=led_ok,
            lx=lx,
            ly=ly,
            demo_ok=demo_ok,
            dx=dx,
            dy=dy,
            facing=facing,
        )

    def _update_states(
        self,
        led_ok: bool,
        lx: float,
        ly: float,
        demo_ok: bool,
        dx: float,
        dy: float,
        facing: str | None = None,
    ) -> tuple[dict[str, float | bool], dict[str, float | bool]]:
        with self._lock:
            vx, vy = 0.0, 0.0
            if demo_ok and self._prev_demo_pos is not None:
                vx = float(np.clip(dx - self._prev_demo_pos[0], -0.25, 0.25))
                vy = float(np.clip(dy - self._prev_demo_pos[1], -0.25, 0.25))
            self._prev_demo_pos = (dx, dy) if demo_ok else None

            self._led_state = {
                "x": lx,
                "y": ly,
                "detected": led_ok,
            }
            self._demo_state = {
                "x": dx,
                "y": dy,
                "vx": vx,
                "vy": vy,
                "detected": demo_ok,
            }
            self._last_frame_ts = time.monotonic()
            if facing:
                self._camera_facing = facing
            return dict(self._led_state), dict(self._demo_state)

    def reset_states(self) -> None:
        with self._lock:
            self._led_state = {"x": 0.5, "y": 0.5, "detected": False}
            self._demo_state = {
                "x": 0.5,
                "y": 0.5,
                "vx": 0.0,
                "vy": 0.0,
                "detected": False,
            }
            self._prev_demo_pos = None
            self._last_frame_ts = 0.0

    def is_vision_active(self, stale_sec: float = 1.0) -> bool:
        with self._lock:
            return self._last_frame_ts > 0.0 and (
                time.monotonic() - self._last_frame_ts
            ) <= stale_sec

    def get_latest_states(
        self,
    ) -> tuple[dict[str, float | bool], dict[str, float | bool]]:
        with self._lock:
            return dict(self._led_state), dict(self._demo_state)


def compute_tracking_error(
    led: dict[str, float | bool],
    goal: dict[str, float] | None,
) -> float | None:
    if not led.get("detected") or goal is None:
        return None
    dx = float(led["x"]) - float(goal["x"])
    dy = float(led["y"]) - float(goal["y"])
    return float(np.hypot(dx, dy))


def compute_replication_reward(
    led: dict[str, float | bool],
    goal: dict[str, float] | None,
    prev_dist: float | None,
) -> tuple[float, float | None, float | None]:
    dist = compute_tracking_error(led, goal)
    if dist is None:
        return -0.25, prev_dist, None

    proximity = max(0.0, 1.0 - dist)
    delta_term = (prev_dist - dist) * 5.0 if prev_dist is not None else 0.0
    reward = delta_term + (proximity * 0.5) - 0.05
    return reward, dist, dist
