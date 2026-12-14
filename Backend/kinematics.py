import math
from dataclasses import dataclass
from typing import Any
from config import CFG


@dataclass(frozen=True)
class ArmGeometry:
    """Calibrated geometry and workplane configuration for the 3-DOF articulated arm."""

    base_height_mm: float = CFG.arm_base_height_mm
    upper_length_mm: float = CFG.arm_upper_length_mm
    forearm_length_mm: float = CFG.arm_forearm_length_mm
    m1_steps_per_rad: float = CFG.m1_steps_per_rad
    m2_steps_per_rad: float = CFG.m2_steps_per_rad
    m3_steps_per_rad: float = CFG.m3_steps_per_rad
    home_theta2_rad: float = math.pi / 2.0
    home_theta3_rad: float = -math.pi / 2.0
    workplane_center_x_mm: float = CFG.workplane_center_x_mm
    workplane_center_y_mm: float = CFG.workplane_center_y_mm
    workplane_width_mm: float = CFG.workplane_width_mm
    workplane_height_mm: float = CFG.workplane_height_mm
    draw_z_mm: float = CFG.workplane_draw_z_mm
    travel_z_mm: float = CFG.workplane_travel_z_mm


@dataclass(frozen=True)
class IKResult:
    """Analytical inverse kinematics result for (M1 yaw, M2 shoulder, M3 elbow)."""

    reachable: bool
    clamped: bool
    m1_steps: int
    m2_steps: int
    m3_steps: int
    theta1_rad: float
    theta2_rad: float
    theta3_rad: float


class ArticulatedArmKinematics:
    """
    Analytical forward & inverse kinematics for an articulated 3-DOF arm:
      - M1: Base yaw around Z
      - M2: Shoulder pitch
      - M3: Elbow pitch (elbow-up configuration for downward pen/claw reach)
      - M4: Claw / gripper (handled separately in tool/skill layer)
    """

    def __init__(self, geometry: ArmGeometry | None = None) -> None:
        self.geo = geometry or ArmGeometry()

    def update_geometry(self, updates: dict[str, Any]) -> ArmGeometry:
        allowed = {
            "base_height_mm",
            "upper_length_mm",
            "forearm_length_mm",
            "m1_steps_per_rad",
            "m2_steps_per_rad",
            "m3_steps_per_rad",
            "workplane_center_x_mm",
            "workplane_center_y_mm",
            "workplane_width_mm",
            "workplane_height_mm",
            "draw_z_mm",
            "travel_z_mm",
        }
        kwargs = dict(self.geo.__dict__)
        for key, val in updates.items():
            if key in allowed and isinstance(val, (int, float)) and not isinstance(val, bool):
                if math.isfinite(float(val)):
                    kwargs[key] = float(val)
        self.geo = ArmGeometry(**kwargs)
        return self.geo

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.geo.__dict__.items()}

    def steps_to_angles(
        self, m1: int, m2: int, m3: int
    ) -> tuple[float, float, float]:
        theta1 = m1 / self.geo.m1_steps_per_rad
        theta2 = self.geo.home_theta2_rad + (m2 / self.geo.m2_steps_per_rad)
        theta3 = self.geo.home_theta3_rad + (m3 / self.geo.m3_steps_per_rad)
        return theta1, theta2, theta3

    def angles_to_steps(
        self, theta1: float, theta2: float, theta3: float
    ) -> tuple[int, int, int]:
        m1 = int(round(theta1 * self.geo.m1_steps_per_rad))
        m2 = int(round((theta2 - self.geo.home_theta2_rad) * self.geo.m2_steps_per_rad))
        m3 = int(round((theta3 - self.geo.home_theta3_rad) * self.geo.m3_steps_per_rad))
        return m1, m2, m3

    def forward_kinematics(self, m1: int, m2: int, m3: int) -> tuple[float, float, float]:
        """Compute Cartesian (x_mm, y_mm, z_mm) from joint step counters."""
        theta1, theta2, theta3 = self.steps_to_angles(m1, m2, m3)
        l2 = self.geo.upper_length_mm
        l3 = self.geo.forearm_length_mm
        r = l2 * math.cos(theta2) + l3 * math.cos(theta2 + theta3)
        z = self.geo.base_height_mm + l2 * math.sin(theta2) + l3 * math.sin(theta2 + theta3)
        x = r * math.cos(theta1)
        y = r * math.sin(theta1)
        return x, y, z

    def inverse_kinematics(self, x_mm: float, y_mm: float, z_mm: float) -> IKResult:
        """
        Compute elbow-up IK joint steps for target (x_mm, y_mm, z_mm).
        Out-of-reach targets are softly projected onto the reachable annulus.
        """
        l2 = self.geo.upper_length_mm
        l3 = self.geo.forearm_length_mm
        theta1 = math.atan2(y_mm, x_mm)
        r = math.hypot(x_mm, y_mm)
        dz = z_mm - self.geo.base_height_mm
        dist = math.hypot(r, dz)

        min_reach = abs(l2 - l3) + 1.0
        max_reach = (l2 + l3) - 1.0
        reachable = min_reach <= dist <= max_reach
        clamped = not reachable

        if dist < 1e-6:
            r = min_reach
            dz = 0.0
            dist = min_reach
        elif dist < min_reach:
            scale = min_reach / dist
            r *= scale
            dz *= scale
            dist = min_reach
        elif dist > max_reach:
            scale = max_reach / dist
            r *= scale
            dz *= scale
            dist = max_reach

        cos_t3 = (dist * dist - l2 * l2 - l3 * l3) / (2.0 * l2 * l3)
        cos_t3 = max(-1.0, min(1.0, cos_t3))
        theta3 = -math.acos(cos_t3)  # elbow-up
        theta2 = math.atan2(dz, r) - math.atan2(
            l3 * math.sin(theta3), l2 + l3 * math.cos(theta3)
        )

        m1, m2, m3 = self.angles_to_steps(theta1, theta2, theta3)
        return IKResult(
            reachable=reachable,
            clamped=clamped,
            m1_steps=m1,
            m2_steps=m2,
            m3_steps=m3,
            theta1_rad=theta1,
            theta2_rad=theta2,
            theta3_rad=theta3,
        )

    def normalized_to_world_mm(
        self, nx: float, ny: float, pen_down: bool = True
    ) -> tuple[float, float, float]:
        """Map UI canvas [0..1]x[0..1] coordinates into physical workplane mm."""
        nx_c = max(0.0, min(1.0, float(nx)))
        ny_c = max(0.0, min(1.0, float(ny)))
        # Canvas X maps to robot lateral Y (left->right), canvas Y maps forward/back on X
        x_mm = self.geo.workplane_center_x_mm + (0.5 - ny_c) * self.geo.workplane_height_mm
        y_mm = self.geo.workplane_center_y_mm + (nx_c - 0.5) * self.geo.workplane_width_mm
        z_mm = self.geo.draw_z_mm if pen_down else self.geo.travel_z_mm
        return x_mm, y_mm, z_mm

    def world_mm_to_normalized(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        """Inverse mapping of physical workplane mm back into [0..1]x[0..1] UI coords."""
        w = max(1e-6, self.geo.workplane_width_mm)
        h = max(1e-6, self.geo.workplane_height_mm)
        nx = 0.5 + (y_mm - self.geo.workplane_center_y_mm) / w
        ny = 0.5 - (x_mm - self.geo.workplane_center_x_mm) / h
        return max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny))


def plan_coordinated_chunks(
    current: tuple[int, int, int],
    target: tuple[int, int, int],
    max_chunk: int = CFG.max_jog_steps,
) -> list[tuple[int, int]]:
    """
    Interleave multi-axis step commands into bounded single-motor packets
    (motor_id, signed_steps) so M1, M2, and M3 progress proportionally.
    """
    deltas = [target[0] - current[0], target[1] - current[1], target[2] - current[2]]
    max_abs = max(abs(d) for d in deltas)
    if max_abs == 0:
        return []

    chunk_limit = max(1, min(CFG.max_jog_steps, int(max_chunk)))
    segments = max(1, math.ceil(max_abs / chunk_limit))
    commands: list[tuple[int, int]] = []
    sent = [0, 0, 0]

    for seg in range(1, segments + 1):
        frac = seg / segments
        for idx, motor_id in enumerate((1, 2, 3)):
            desired_cum = int(round(deltas[idx] * frac))
            step_delta = desired_cum - sent[idx]
            if step_delta != 0:
                step_delta = max(-chunk_limit, min(chunk_limit, step_delta))
                commands.append((motor_id, step_delta))
                sent[idx] += step_delta

    # Flush any rounding remainder
    for idx, motor_id in enumerate((1, 2, 3)):
        rem = deltas[idx] - sent[idx]
        while rem != 0:
            step = max(-chunk_limit, min(chunk_limit, rem))
            commands.append((motor_id, step))
            rem -= step

    return commands
