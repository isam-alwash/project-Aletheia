# Aletheia

Zero-framework edge reinforcement learning robotic arm control system built for a Computer and Controls engineering graduation project.

## Overview

**Aletheia** runs entirely on a **Lenovo D33** (no external or headless server), pairing a browser WebRTC (`getUserMedia`) camera preview, a **Liquid Glass** control dashboard, and a custom pure-**NumPy** online RL loop with a dual-ESP32 encrypted **ESP-NOW** actuation pipeline:

- **Local Host (Lenovo D33):** Runs on `127.0.0.1:8000` to serve the dashboard, process WebRTC camera frames (front/rear switching) with OpenCV HSV tracking, run the custom NumPy neural network (`[6 -> 16 -> 16 -> 5]`), enforce safety soft limits, and render real-time trajectories and learning curves.
- **Bridge Node (ESP32-C3 Mini, firmware pending):** Connects directly to the Lenovo D33 over USB/Serial (`115,200` baud) and forwards 7-byte checksummed/sequence-numbered commands over CCMP-encrypted ESP-NOW.
- **Actuator Node (ESP32-WROOM-32U, firmware pending):** Mounted on the robotic arm (external U.FL antenna), verifying encrypted ESP-NOW frames, monotonic sequence counters, and E-STOP watchdog timeouts before driving `Nema 17` steppers via `A4988` drivers.

## Build Checklist

- [x] **Custom NumPy Neural Network (`NeuralNetwork/NeuralNetwork.py`):** Pure-NumPy `[6 -> 16 -> 16 -> 5]` MLP with online TD backpropagation and `.json` weight import/export/reset.
- [x] **Local Control Host (`Backend/`):** Local Flask + `flask-sock` + `flask-cors` app, WebRTC frame ingestion, HSV LED/demo tracking, `SafetyGuard`, cross-platform ESP32-C3 serial bridge framing, and online RL loop.
- [x] **Liquid Glass Dashboard (`Frontend/`):** Frosted translucent dark-and-gold/cyan UI (`index.html`, `style.css`, `app.ts`, `app.js`) with front/rear WebRTC camera preview, 2D Arm & Demonstration Path canvas, $e(k)$ & cumulative reward curves, ESP-NOW packet log, touch-friendly jog D-pad, and dual-channel `E-STOP`.
- [ ] **ESP32 Firmware:** ESP32-C3 Mini USB/Serial-to-ESP-NOW bridge and ESP32-WROOM-32U encrypted ESP-NOW stepper controller (to be implemented next).
- [ ] **Hardware Integration:** Mount `Nema 17` + `A4988` drivers with isolated motor power rails (`12V-24V` + `100uF` `VMOT`-`GND` capacitors) and verify end-to-end closed-loop tracing.

## Installation & Running Locally on Lenovo D33

1. Install Python dependencies:

```bash
pip install -r requirements.txt
```

2. Start the local host application from the project root:

```bash
# Linux / macOS
ALETHEIA_TOKEN="your-secret-token" python3 Backend/app.py
```

```powershell
# Windows (PowerShell)
$env:ALETHEIA_TOKEN="your-secret-token"
python Backend/app.py
```

3. Open `http://127.0.0.1:8000` in the browser on the Lenovo D33, enter the same token, and click **CONNECT**.

### Optional Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `ALETHEIA_HOST` | `127.0.0.1` | Local bind address |
| `ALETHEIA_PORT` | `8000` | Local HTTP/WebSocket port |
| `ALETHEIA_TOKEN` | `change-me-in-env` | REST & WebSocket auth token |
| `ALETHEIA_SERIAL_PORT` | `auto` | ESP32-C3 Mini serial port (`auto`, `COM3`, `/dev/ttyACM0`, etc.) |
| `ALETHEIA_BAUD` | `115200` | USB/Serial baud rate |
| `ALETHEIA_TARGET_FPS` | `20` | Control & telemetry loop rate |
| `ALETHEIA_WEIGHTS_PATH` | `weights/base_nn.json` | Default `.json` weights file path |

## Frontend Compilation

Compile `Frontend/app.ts` to `Frontend/app.js` using TypeScript (`tsc`):

```bash
tsc Frontend/app.ts --target ES2022 --module ES2022 --strict
```
