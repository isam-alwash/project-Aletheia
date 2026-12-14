import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    host: str = os.getenv("ALETHEIA_HOST", "127.0.0.1")
    port: int = int(os.getenv("ALETHEIA_PORT", "8000"))
    auth_token: str = os.getenv("ALETHEIA_TOKEN", "change-me-in-env")

    # USB/Serial bridge to ESP32-C3 Mini (forwards encrypted ESP-NOW to ESP32-WROOM-32U)
    serial_port: str = os.getenv("ALETHEIA_SERIAL_PORT", "auto")
    baud_rate: int = int(os.getenv("ALETHEIA_BAUD", "115200"))
    serial_timeout: float = 0.05
    espnow_watchdog_ms: int = int(os.getenv("ALETHEIA_WATCHDOG_MS", "500"))

    # Host WebRTC camera vision & control loop pacing (Lenovo D33 / tablet-phone host)
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = int(os.getenv("ALETHEIA_TARGET_FPS", "20"))
    vision_stale_sec: float = 1.0

    # Soft limits (cumulative step bounds per motor & max single command)
    # M1: Base yaw, M2: Shoulder pitch, M3: Elbow pitch, M4: Claw/gripper
    max_jog_steps: int = 50
    m1_min_steps: int = -1200
    m1_max_steps: int = 1200
    m2_min_steps: int = -1200
    m2_max_steps: int = 1200
    m3_min_steps: int = -1200
    m3_max_steps: int = 1200
    m4_min_steps: int = -600
    m4_max_steps: int = 600
    claw_open_steps: int = 0
    claw_closed_steps: int = 240

    # Articulated 3-DOF Arm Kinematics (millimeters & steps/radian)
    arm_base_height_mm: float = float(os.getenv("ALETHEIA_BASE_Z_MM", "80.0"))
    arm_upper_length_mm: float = float(os.getenv("ALETHEIA_L2_MM", "140.0"))
    arm_forearm_length_mm: float = float(os.getenv("ALETHEIA_L3_MM", "140.0"))
    m1_steps_per_rad: float = float(os.getenv("ALETHEIA_M1_SPR", "509.2958"))
    m2_steps_per_rad: float = float(os.getenv("ALETHEIA_M2_SPR", "509.2958"))
    m3_steps_per_rad: float = float(os.getenv("ALETHEIA_M3_SPR", "509.2958"))
    workplane_center_x_mm: float = float(os.getenv("ALETHEIA_WP_X_MM", "160.0"))
    workplane_center_y_mm: float = float(os.getenv("ALETHEIA_WP_Y_MM", "0.0"))
    workplane_width_mm: float = float(os.getenv("ALETHEIA_WP_W_MM", "120.0"))
    workplane_height_mm: float = float(os.getenv("ALETHEIA_WP_H_MM", "120.0"))
    workplane_draw_z_mm: float = float(os.getenv("ALETHEIA_DRAW_Z_MM", "15.0"))
    workplane_travel_z_mm: float = float(os.getenv("ALETHEIA_TRAVEL_Z_MM", "45.0"))

    # Custom NumPy Neural Network configuration
    nn_input_dim: int = 6
    nn_hidden_layers: tuple[int, ...] = (16, 16)
    nn_output_dim: int = 7
    nn_learning_rate: float = 0.05
    nn_gamma: float = 0.90
    default_weights_path: str = os.getenv(
        "ALETHEIA_WEIGHTS_PATH", "weights/base_nn.json"
    )


CFG = Config()
