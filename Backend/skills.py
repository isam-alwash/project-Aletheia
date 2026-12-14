from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Callable

from config import CFG
from drawing_engine import Stroke, preset_strokes, resample_strokes, svg_to_strokes, text_to_strokes
from kinematics import ArticulatedArmKinematics, plan_coordinated_chunks
from rubiks import compile_moves_to_arm_plan, solve_cube
from safety import SafetyGuard
from uart_link import UartLink


class SkillEngine:
    """
    Modular task & skill runner for the 4-motor articulated arm + M4 claw:
      - Drawing & handwriting (multi-stroke IK + pen-up/pen-down)
      - SVG vector tracing
      - Pick & place
      - Teach-and-replay custom macro sequences ("do anything" builder)
      - Rubik's cube solution execution plan
    """

    def __init__(
        self,
        safety: SafetyGuard,
        uart: UartLink,
        kinematics: ArticulatedArmKinematics,
        broadcast: Callable[[dict[str, Any]], None],
        pause_rl: Callable[[], None],
        macros_path: str = "weights/macros.json",
    ) -> None:
        self.safety = safety
        self.uart = uart
        self.kin = kinematics
        self.broadcast = broadcast
        self.pause_rl = pause_rl
        self.macros_path = macros_path

        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._active = False
        self._skill_name = "idle"
        self._progress = 0.0
        self._detail = ""
        self._pen_down = False
        self._macros: dict[str, list[dict[str, Any]]] = self._load_macros()

    def _load_macros(self) -> dict[str, list[dict[str, Any]]]:
        if self.macros_path and os.path.exists(self.macros_path):
            try:
                with open(self.macros_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return {
                        str(k): list(v)
                        for k, v in data.items()
                        if isinstance(v, list)
                    }
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        return {}

    def _save_macros(self) -> None:
        if not self.macros_path:
            return
        parent = os.path.dirname(self.macros_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.macros_path, "w", encoding="utf-8") as f:
            json.dump(self._macros, f, indent=2)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self._active,
                "name": self._skill_name,
                "progress": round(self._progress, 3),
                "detail": self._detail,
                "pen_down": self._pen_down,
            }

    def list_macros(self) -> dict[str, list[dict[str, Any]]]:
        with self._lock:
            return {k: list(v) for k, v in self._macros.items()}

    def save_macro(self, name: str, steps: list[dict[str, Any]]) -> None:
        clean = name.strip()
        if not clean:
            raise ValueError("Macro name required")
        with self._lock:
            self._macros[clean] = list(steps)
            self._save_macros()

    def delete_macro(self, name: str) -> bool:
        with self._lock:
            removed = self._macros.pop(name.strip(), None) is not None
            if removed:
                self._save_macros()
            return removed

    def stop(self) -> None:
        self._cancel_event.set()

    def is_active(self) -> bool:
        with self._lock:
            return self._active

    def _set_status(
        self,
        *,
        active: bool | None = None,
        name: str | None = None,
        progress: float | None = None,
        detail: str | None = None,
        pen_down: bool | None = None,
    ) -> None:
        with self._lock:
            if active is not None:
                self._active = active
            if name is not None:
                self._skill_name = name
            if progress is not None:
                self._progress = max(0.0, min(1.0, float(progress)))
            if detail is not None:
                self._detail = detail
            if pen_down is not None:
                self._pen_down = pen_down

    def _emit_step_telemetry(
        self,
        hex_str: str,
        ack: bool,
        seq: int,
        sent: bool,
    ) -> None:
        joints = self.safety.joints()
        fx, fy, fz = self.kin.forward_kinematics(
            joints["m1"], joints["m2"], joints["m3"]
        )
        nx, ny = self.kin.world_mm_to_normalized(fx, fy)
        st = self.status()
        self.broadcast(
            {
                "type": "telemetry",
                "skill": st,
                "fk": {
                    "x": round(nx, 4),
                    "y": round(ny, 4),
                    "x_mm": round(fx, 1),
                    "y_mm": round(fy, 1),
                    "z_mm": round(fz, 1),
                    "pen_down": st["pen_down"],
                },
                "uart": {
                    "hex": hex_str,
                    "ack": ack,
                    "seq": seq,
                    "sent": sent,
                    "connected": self.uart.is_connected(),
                },
                "joints": joints,
            }
        )

    def _check_abort(self) -> bool:
        return self._cancel_event.is_set() or self.safety.estop

    def _dispatch_motor(self, motor: int, steps: int, pace_sec: float = 0.015) -> bool:
        if self._check_abort():
            return False
        ok, cmd, reason = self.safety.validate_and_clamp(motor, steps)
        if not ok or cmd is None:
            self._set_status(detail=reason)
            return False
        seq = self.safety.next_seq()
        hex_str, ack = self.uart.send_motor_steps(cmd.motor, cmd.steps, seq=seq)
        self._emit_step_telemetry(hex_str, ack, seq, sent=True)
        if pace_sec > 0:
            time.sleep(pace_sec)
        return True

    def move_to_joints_3dof(
        self, target_m1: int, target_m2: int, target_m3: int, pace_sec: float = 0.015
    ) -> bool:
        joints = self.safety.joints()
        curr = (joints["m1"], joints["m2"], joints["m3"])
        target = (int(target_m1), int(target_m2), int(target_m3))
        chunks = plan_coordinated_chunks(curr, target, max_chunk=CFG.max_jog_steps)
        for motor, steps in chunks:
            if not self._dispatch_motor(motor, steps, pace_sec=pace_sec):
                return False
        return True

    def move_to_xyz(self, x_mm: float, y_mm: float, z_mm: float, pace_sec: float = 0.015) -> bool:
        ik = self.kin.inverse_kinematics(x_mm, y_mm, z_mm)
        return self.move_to_joints_3dof(ik.m1_steps, ik.m2_steps, ik.m3_steps, pace_sec=pace_sec)

    def move_claw_to(self, target_steps: int, pace_sec: float = 0.015) -> bool:
        target = max(CFG.m4_min_steps, min(CFG.m4_max_steps, int(target_steps)))
        while not self._check_abort():
            curr = self.safety.joint_position(4)
            diff = target - curr
            if diff == 0:
                return True
            chunk = max(-CFG.max_jog_steps, min(CFG.max_jog_steps, diff))
            if not self._dispatch_motor(4, chunk, pace_sec=pace_sec):
                return False
        return False

    def _launch(self, name: str, fn: Callable[[], None]) -> tuple[bool, str]:
        if self.safety.estop:
            return False, "E-STOP active"
        with self._lock:
            if self._active:
                return False, f"Skill '{self._skill_name}' already running"
            self._active = True
            self._skill_name = name
            self._progress = 0.0
            self._detail = "Starting"
            self._cancel_event.clear()

        self.pause_rl()

        def runner() -> None:
            try:
                fn()
            except Exception as exc:
                self._set_status(detail=f"Error: {exc}")
            finally:
                with self._lock:
                    was_cancelled = self._cancel_event.is_set() or self.safety.estop
                    self._active = False
                    self._pen_down = False
                    if was_cancelled and "Error" not in self._detail:
                        self._detail = "Stopped"
                st = self.status()
                self.broadcast({"type": "skill_state", "skill": st, "joints": self.safety.joints()})

        self._worker = threading.Thread(target=runner, daemon=True)
        self._worker.start()
        return True, "Started"

    # --- Public Skill Launchers ---
    def start_draw_strokes(
        self, strokes: list[Stroke], job_name: str = "draw"
    ) -> tuple[bool, str]:
        dense = resample_strokes(strokes)
        if not dense:
            return False, "No drawing strokes provided"

        def task() -> None:
            total_pts = max(1, sum(len(s) for s in dense))
            done_pts = 0
            for s_idx, stroke in enumerate(dense):
                if self._check_abort():
                    break
                first = stroke[0]
                # Pen up -> rapid travel to stroke start -> pen down
                self._set_status(pen_down=False, detail=f"Stroke {s_idx + 1}/{len(dense)}: travel")
                tx, ty, tz = self.kin.normalized_to_world_mm(first["x"], first["y"], pen_down=False)
                if not self.move_to_xyz(tx, ty, tz, pace_sec=0.012):
                    break

                self._set_status(pen_down=True, detail=f"Stroke {s_idx + 1}/{len(dense)}: draw")
                dx, dy, dz = self.kin.normalized_to_world_mm(first["x"], first["y"], pen_down=True)
                if not self.move_to_xyz(dx, dy, dz, pace_sec=0.012):
                    break
                done_pts += 1
                self._set_status(progress=done_pts / total_pts)

                for pt in stroke[1:]:
                    if self._check_abort():
                        break
                    px, py, pz = self.kin.normalized_to_world_mm(pt["x"], pt["y"], pen_down=True)
                    if not self.move_to_xyz(px, py, pz, pace_sec=0.010):
                        break
                    done_pts += 1
                    self._set_status(progress=done_pts / total_pts)

                # Pen up after stroke
                last = stroke[-1]
                self._set_status(pen_down=False)
                ux, uy, uz = self.kin.normalized_to_world_mm(last["x"], last["y"], pen_down=False)
                self.move_to_xyz(ux, uy, uz, pace_sec=0.010)

            if not self._check_abort():
                self._set_status(progress=1.0, detail="Drawing complete", pen_down=False)

        return self._launch(job_name, task)

    def start_write_text(self, text: str, max_cols: int = 8) -> tuple[bool, str, list[Stroke]]:
        strokes = text_to_strokes(text, max_cols=max_cols)
        if not strokes:
            return False, "Text produced no drawable strokes", []
        ok, msg = self.start_draw_strokes(strokes, job_name=f"write:{text[:16]}")
        return ok, msg, strokes

    def start_draw_svg(self, svg_text: str) -> tuple[bool, str, list[Stroke]]:
        strokes = svg_to_strokes(svg_text)
        if not strokes:
            return False, "SVG/path produced no drawable strokes", []
        ok, msg = self.start_draw_strokes(strokes, job_name="draw_svg")
        return ok, msg, strokes

    def start_draw_preset(self, preset_name: str) -> tuple[bool, str, list[Stroke]]:
        strokes = preset_strokes(preset_name)
        if not strokes:
            return False, f"Unknown preset '{preset_name}'", []
        ok, msg = self.start_draw_strokes(strokes, job_name=f"preset:{preset_name}")
        return ok, msg, strokes

    def start_claw_action(self, action: str, target_steps: int | None = None) -> tuple[bool, str]:
        act = action.strip().lower()
        if act == "open":
            goal = CFG.claw_open_steps
        elif act == "close":
            goal = CFG.claw_closed_steps
        elif act == "set" and target_steps is not None:
            goal = int(target_steps)
        else:
            return False, "Action must be open, close, or set with steps"

        def task() -> None:
            self._set_status(detail=f"Claw -> {goal} steps")
            if self.move_claw_to(goal, pace_sec=0.012):
                self._set_status(progress=1.0, detail=f"Claw at {goal} steps")

        return self._launch(f"claw:{act}", task)

    def start_pick_and_place(
        self,
        pick_xy: tuple[float, float],
        place_xy: tuple[float, float],
    ) -> tuple[bool, str]:
        def task() -> None:
            px, py, z_draw = self.kin.normalized_to_world_mm(pick_xy[0], pick_xy[1], pen_down=True)
            _, _, z_travel = self.kin.normalized_to_world_mm(pick_xy[0], pick_xy[1], pen_down=False)
            dx, dy, _ = self.kin.normalized_to_world_mm(place_xy[0], place_xy[1], pen_down=True)

            stages: list[tuple[str, Callable[[], bool]]] = [
                ("Open claw", lambda: self.move_claw_to(CFG.claw_open_steps)),
                ("Approach pick", lambda: self.move_to_xyz(px, py, z_travel)),
                ("Descend to object", lambda: self.move_to_xyz(px, py, z_draw)),
                ("Grip object (M4)", lambda: self.move_claw_to(CFG.claw_closed_steps)),
                ("Lift object", lambda: self.move_to_xyz(px, py, z_travel)),
                ("Carry to target", lambda: self.move_to_xyz(dx, dy, z_travel)),
                ("Lower object", lambda: self.move_to_xyz(dx, dy, z_draw)),
                ("Release claw (M4)", lambda: self.move_claw_to(CFG.claw_open_steps)),
                ("Retract", lambda: self.move_to_xyz(dx, dy, z_travel)),
            ]
            for idx, (label, fn) in enumerate(stages):
                if self._check_abort():
                    return
                self._set_status(detail=label, progress=idx / len(stages))
                if not fn():
                    return
            self._set_status(progress=1.0, detail="Pick & place complete")

        return self._launch("pick_and_place", task)

    def start_macro(self, steps: list[dict[str, Any]], name: str = "macro") -> tuple[bool, str]:
        if not steps:
            return False, "Macro has no steps"

        def task() -> None:
            total = len(steps)
            for idx, step in enumerate(steps):
                if self._check_abort():
                    return
                stype = str(step.get("type", "")).lower()
                self._set_status(
                    progress=idx / total,
                    detail=f"Step {idx + 1}/{total}: {stype}",
                )
                if stype == "joints":
                    m1 = int(step.get("m1", self.safety.joint_position(1)))
                    m2 = int(step.get("m2", self.safety.joint_position(2)))
                    m3 = int(step.get("m3", self.safety.joint_position(3)))
                    if not self.move_to_joints_3dof(m1, m2, m3):
                        return
                    if "m4" in step:
                        if not self.move_claw_to(int(step["m4"])):
                            return
                elif stype == "xyz":
                    x = float(step.get("x_mm", self.kin.geo.workplane_center_x_mm))
                    y = float(step.get("y_mm", self.kin.geo.workplane_center_y_mm))
                    z = float(step.get("z_mm", self.kin.geo.travel_z_mm))
                    if not self.move_to_xyz(x, y, z):
                        return
                elif stype == "claw":
                    act = str(step.get("action", "open")).lower()
                    target = (
                        CFG.claw_open_steps
                        if act == "open"
                        else (
                            CFG.claw_closed_steps
                            if act == "close"
                            else int(step.get("steps", 0))
                        )
                    )
                    if not self.move_claw_to(target):
                        return
                elif stype == "wait":
                    dur = max(0.0, min(10.0, float(step.get("sec", 0.3))))
                    end_t = time.monotonic() + dur
                    while time.monotonic() < end_t:
                        if self._check_abort():
                            return
                        time.sleep(0.05)
                elif stype == "home":
                    if not self.move_to_joints_3dof(0, 0, 0):
                        return
                    if not self.move_claw_to(0):
                        return
            self._set_status(progress=1.0, detail="Macro complete")

        return self._launch(f"macro:{name}", task)

    def start_rubiks_plan(self, facelets: str) -> tuple[bool, str, dict[str, Any]]:
        moves = solve_cube(facelets)
        plan = compile_moves_to_arm_plan(moves)

        def task() -> None:
            if not plan:
                self._set_status(progress=1.0, detail="Cube already solved")
                return
            total = len(plan)
            # Execute calibrated cradle-assisted move sequence (approach, grip, turn, release)
            for idx, item in enumerate(plan):
                if self._check_abort():
                    return
                mv = item["move"]
                deg = item["degrees"]
                self._set_status(
                    progress=idx / total,
                    detail=f"Cube {idx + 1}/{total}: {mv} ({deg:+d}°)",
                )
                # Move to cube cradle engage zone -> grip with M4 claw -> rotate base/wrist proxy -> release
                cx = self.kin.geo.workplane_center_x_mm
                cy = self.kin.geo.workplane_center_y_mm
                if not self.move_claw_to(CFG.claw_open_steps, pace_sec=0.008):
                    return
                if not self.move_to_xyz(cx, cy, self.kin.geo.travel_z_mm, pace_sec=0.008):
                    return
                if not self.move_to_xyz(cx, cy, self.kin.geo.draw_z_mm, pace_sec=0.008):
                    return
                if not self.move_claw_to(CFG.claw_closed_steps, pace_sec=0.008):
                    return
                # Twist step offset scaled to degrees (calibrated cradle turn)
                turn_steps = int(round((deg / 90.0) * 80))
                if turn_steps != 0:
                    curr_m1 = self.safety.joint_position(1)
                    if not self.move_to_joints_3dof(
                        curr_m1 + turn_steps,
                        self.safety.joint_position(2),
                        self.safety.joint_position(3),
                        pace_sec=0.008,
                    ):
                        return
                if not self.move_claw_to(CFG.claw_open_steps, pace_sec=0.008):
                    return
                if not self.move_to_xyz(cx, cy, self.kin.geo.travel_z_mm, pace_sec=0.008):
                    return
            self._set_status(progress=1.0, detail=f"Cube plan complete ({total} moves)")

        ok, msg = self._launch("rubiks_solve", task)
        return ok, msg, {"moves": moves, "plan": plan}
