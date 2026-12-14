import json
import os
import sys
import threading
import time
from typing import Any, Callable
import numpy as np

from config import CFG
from safety import SafetyGuard
from uart_link import UartLink
from vision import (
    VisionTracker,
    compute_replication_reward,
    compute_tracking_error,
)

_NN_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "NeuralNetwork")
)
if _NN_DIR not in sys.path:
    sys.path.insert(0, _NN_DIR)

from NeuralNetwork import NeuralNetwork  # noqa: E402


class NeuralNetAdapter:
    """Thread-safe adapter wiring the custom pure-NumPy NeuralNetwork into RL control."""

    # Discrete motion primitives: (motor_id, direction), where (0, 0) = HOLD
    ACTIONS: tuple[tuple[int, int], ...] = (
        (1, 1),
        (1, -1),
        (2, 1),
        (2, -1),
        (3, 1),
        (3, -1),
        (0, 0),
    )

    def __init__(self, weights_path: str = CFG.default_weights_path) -> None:
        self.weights_path = weights_path
        self.epsilon = 1.0
        self._lock = threading.Lock()
        self._rng = np.random.default_rng()
        self._nn = NeuralNetwork(
            input_dim=CFG.nn_input_dim,
            hidden_layers=list(CFG.nn_hidden_layers),
            output_dim=CFG.nn_output_dim,
            lr=CFG.nn_learning_rate,
            weights_file=weights_path,
            auto_save_init=False,
        )

    def architecture(self) -> list[int]:
        with self._lock:
            return list(self._nn.layer_sizes)

    def select_action(self, state: list[float]) -> tuple[int, int, int]:
        """
        Choose an action using epsilon-greedy exploration over the NumPy NN policy.
        State vector: [arm_x, arm_y, goal_x, goal_y, demo_vx, demo_vy]
        Returns: (motor_id [0|1|2|3], signed_steps [-50..50], action_index [0..6])
        """
        arr = np.asarray(state, dtype=float).reshape(1, -1)
        err = float(np.hypot(state[0] - state[2], state[1] - state[3]))
        step_mag = max(
            5, min(CFG.max_jog_steps, int(round(8 + 38 * min(1.0, err * 1.4))))
        )

        with self._lock:
            if self._rng.random() < self.epsilon:
                action_idx = int(self._rng.integers(0, len(self.ACTIONS)))
            else:
                q_vals = self._nn.predict(arr)[0]
                action_idx = int(np.argmax(q_vals))

        motor, direction = self.ACTIONS[action_idx]
        return motor, direction * step_mag, action_idx

    def update(
        self,
        state: list[float],
        action_idx: int,
        reward: float,
        next_state: list[float],
    ) -> float:
        """Online single-step pure-NumPy TD/Q backpropagation update."""
        s_arr = np.asarray(state, dtype=float).reshape(1, -1)
        ns_arr = np.asarray(next_state, dtype=float).reshape(1, -1)

        with self._lock:
            q_curr = self._nn.predict(s_arr)[0]
            q_next = self._nn.predict(ns_arr)[0]

            norm_r = float(np.tanh(reward)) * 0.45
            td_target = float(
                np.clip(
                    0.5 + norm_r + CFG.nn_gamma * 0.4 * (float(np.max(q_next)) - 0.5),
                    0.02,
                    0.98,
                )
            )
            target_vec = q_curr.copy()
            target_vec[action_idx] = td_target
            return self._nn.online_step(s_arr, target_vec.reshape(1, -1))

    def reset(self) -> None:
        with self._lock:
            self._nn.reset_weights()

    def load_from_file(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.import_weights(data)

    def import_weights(self, weights_obj: dict[str, Any]) -> None:
        with self._lock:
            self._nn.import_dict(weights_obj)

    def export_weights(self) -> dict[str, Any]:
        with self._lock:
            return self._nn.export_dict()


class ControllerEngine:
    """Coordinates phone vision, custom NumPy NN loop, safety, ESP-NOW bridge, and telemetry."""

    def __init__(
        self,
        safety: SafetyGuard,
        uart: UartLink,
        vision: VisionTracker,
        broadcast: Callable[[dict[str, Any]], None],
    ) -> None:
        self.safety = safety
        self.uart = uart
        self.vision = vision
        self.broadcast = broadcast
        self.nn = NeuralNetAdapter()

        self._lock = threading.Lock()
        self._running = False
        self._stop_thread = False
        self._epoch = 1
        self._step = 0
        self._cum_reward = 0.0
        self._prev_dist: float | None = None
        self._last_loss: float = 0.0
        self._waypoints: list[dict[str, float]] = []
        self._wp_idx = 0
        self._thread: threading.Thread | None = None

    def start_loop_thread(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_thread = False
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop_loop_thread(self) -> None:
        self._stop_thread = True
        if self._thread:
            self._thread.join(timeout=2.0)

    def is_running(self) -> bool:
        with self._lock:
            return self._running and not self.safety.estop

    def set_running(self, running: bool) -> None:
        with self._lock:
            if running and self.safety.estop:
                return
            self._running = running

    def set_epsilon(self, val: float) -> None:
        with self._lock:
            self.nn.epsilon = max(0.0, min(1.0, float(val)))

    def set_template(self, points: list[dict[str, float]]) -> None:
        with self._lock:
            self._waypoints = points
            self._wp_idx = 0
            self._prev_dist = None

    def reset_tracking_baseline(self) -> None:
        with self._lock:
            self._prev_dist = None

    def reset_nn(self) -> None:
        with self._lock:
            self.nn.reset()
            self._epoch += 1
            self._step = 0
            self._cum_reward = 0.0
            self._prev_dist = None
            self._last_loss = 0.0

    def _resolve_goal(self, demo: dict[str, Any]) -> dict[str, float] | None:
        """Prefer live visual demonstration marker; fall back to canvas template waypoint."""
        if demo.get("detected"):
            return {
                "x": float(demo["x"]),
                "y": float(demo["y"]),
                "vx": float(demo.get("vx", 0.0)),
                "vy": float(demo.get("vy", 0.0)),
            }
        if self._waypoints:
            n_pts = len(self._waypoints)
            idx = self._wp_idx % n_pts
            pt = self._waypoints[idx]
            vx, vy = 0.0, 0.0
            if n_pts > 1:
                next_pt = self._waypoints[(idx + 1) % n_pts]
                vx = float(
                    np.clip(float(next_pt["x"]) - float(pt["x"]), -0.25, 0.25)
                )
                vy = float(
                    np.clip(float(next_pt["y"]) - float(pt["y"]), -0.25, 0.25)
                )
            return {"x": float(pt["x"]), "y": float(pt["y"]), "vx": vx, "vy": vy}
        return None

    def _run_loop(self) -> None:
        interval = 1.0 / max(1, CFG.target_fps)
        while not self._stop_thread:
            t0 = time.monotonic()
            led, demo = self.vision.get_latest_states()
            vision_active = self.vision.is_vision_active(CFG.vision_stale_sec)

            with self._lock:
                running = self._running and not self.safety.estop
                goal = self._resolve_goal(demo)
                eps = self.nn.epsilon

            reward_delta = 0.0
            tracking_error = compute_tracking_error(led, goal)
            bridge_status = self.uart.status()
            last_hex = str(bridge_status["last_hex"])
            last_ack = bool(bridge_status["last_ack"])
            last_seq = int(bridge_status["last_seq"])
            packet_sent = False

            if running:
                gx = goal["x"] if goal else 0.5
                gy = goal["y"] if goal else 0.5
                gvx = goal["vx"] if goal else 0.0
                gvy = goal["vy"] if goal else 0.0

                state = [
                    float(led["x"]),
                    float(led["y"]),
                    gx,
                    gy,
                    gvx,
                    gvy,
                ]
                motor, raw_steps, action_idx = self.nn.select_action(state)

                if motor in (1, 2, 3) and raw_steps != 0:
                    ok, cmd, _ = self.safety.validate_and_clamp(motor, int(raw_steps))
                    if ok and cmd:
                        last_seq = self.safety.next_seq()
                        last_hex, last_ack = self.uart.send_motor_steps(
                            cmd.motor, cmd.steps, seq=last_seq
                        )
                        packet_sent = True

                next_led, next_demo = self.vision.get_latest_states()
                with self._lock:
                    next_goal = self._resolve_goal(next_demo)
                    ngx = next_goal["x"] if next_goal else 0.5
                    ngy = next_goal["y"] if next_goal else 0.5
                    ngvx = next_goal["vx"] if next_goal else 0.0
                    ngvy = next_goal["vy"] if next_goal else 0.0

                    next_state = [
                        float(next_led["x"]),
                        float(next_led["y"]),
                        ngx,
                        ngy,
                        ngvx,
                        ngvy,
                    ]

                    reward_delta, self._prev_dist, tracking_error = (
                        compute_replication_reward(
                            next_led, next_goal, self._prev_dist
                        )
                    )
                    self._cum_reward += reward_delta
                    self._step += 1
                    if (
                        not next_demo.get("detected")
                        and len(self._waypoints) > 1
                        and (
                            (tracking_error is not None and tracking_error < 0.05)
                            or self._step % 25 == 0
                        )
                    ):
                        self._wp_idx = (self._wp_idx + 1) % len(self._waypoints)
                        self._prev_dist = None

                    self._last_loss = self.nn.update(
                        state, action_idx, reward_delta, next_state
                    )
                    epoch = self._epoch
                    step = self._step
                    cum_reward = self._cum_reward
                    nn_loss = self._last_loss
                led = next_led
                demo = next_demo
                goal = next_goal
            else:
                with self._lock:
                    epoch = self._epoch
                    step = self._step
                    cum_reward = self._cum_reward
                    nn_loss = self._last_loss

            self.broadcast(
                {
                    "type": "telemetry",
                    "epoch": epoch,
                    "step": step,
                    "reward": round(cum_reward, 3),
                    "reward_delta": round(reward_delta, 4),
                    "tracking_error": (
                        round(tracking_error, 4)
                        if tracking_error is not None
                        else None
                    ),
                    "nn_loss": round(nn_loss, 5),
                    "epsilon": round(eps, 3),
                    "running": running,
                    "estop": self.safety.estop,
                    "vision_active": vision_active,
                    "led": led,
                    "demo": demo,
                    "target": goal,
                    "demo_active": bool(demo.get("detected")),
                    "uart": {
                        "hex": last_hex,
                        "ack": last_ack,
                        "seq": last_seq,
                        "sent": packet_sent,
                        "connected": self.uart.is_connected(),
                    },
                    "joints": self.safety.joints(),
                }
            )

            elapsed = time.monotonic() - t0
            if elapsed < interval:
                time.sleep(interval - elapsed)
