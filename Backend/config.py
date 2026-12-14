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
    max_jog_steps: int = 50
    m1_min_steps: int = -1200
    m1_max_steps: int = 1200
    m2_min_steps: int = -1200
    m2_max_steps: int = 1200

    # Custom NumPy Neural Network configuration
    nn_input_dim: int = 6
    nn_hidden_layers: tuple[int, ...] = (16, 16)
    nn_output_dim: int = 5
    nn_learning_rate: float = 0.05
    nn_gamma: float = 0.90
    default_weights_path: str = os.getenv(
        "ALETHEIA_WEIGHTS_PATH", "weights/base_nn.json"
    )


CFG = Config()
