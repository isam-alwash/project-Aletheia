# Aletheia

Zero-framework edge reinforcement learning robotic arm control system built for a Computer and Controls engineering graduation project.

## Overview

**Aletheia** pairs a headless Arch Linux server running Python, OpenCV, and a custom NumPy neural network with a bare-metal ATmega328P microcontroller executing AVR Assembly over a 4-byte binary UART link. An overhead fixed-focus USB camera tracks an LED mounted on the end-effector to provide live visual feedback for online learning and tracing tasks, while a dark-and-gold web dashboard handles live telemetry, target templates, weight management, manual jogging, and emergency stop (`E-STOP`) safety interlocks.

## System Architecture

- **Brain / Edge Server:** Intel Core i3 thin client / mini PC (8 GB RAM, SSD) running headless Arch Linux.
- **Neural Network:** Custom zero-framework NumPy network (`[4 -> 16 -> 16 -> 5]`) with built-in `.json` weight handling and live online updates.
- **Vision & Feedback:** Overhead `v4l2`-locked USB camera (PS3 Eye or Logitech C270) with OpenCV LED centroid tracking and reward calculation.
- **Motion Controller:** ATmega328P running bare-metal AVR Assembly with timer-interrupt stepper pulses and `0x06` `ACK` responses.
- **Transport & Security:** 115,200-baud 4-byte binary UART protocol, token-authenticated WebSockets/REST API, server-side kinematic soft limits, and `nftables` firewall rules.

## Build Checklist

- [x] **Neural Network:** Custom zero-framework NumPy network and `.json` weight import/export ready.
- [x] **Frontend Dashboard:** Modular dark-and-gold web UI (`index.html`, `styles.css`, `app.ts` / `app.js`) with MJPEG viewport, canvas overlay, telemetry, jog controls, and dual-channel E-STOP.
- [ ] **Backend Service (`backend/`):** Wire Flask + `flask-sock`, token auth, MJPEG streaming, `/api/*` routes, and the main vision-to-RL loop.
- [ ] **Safety & UART Link (`safety.py`, `uart_link.py`):** Enforce kinematic soft limits, E-STOP state, 4-byte binary packet framing, and `0x06` `ACK` handling.
- [ ] **AVR Firmware (`firmware/avr/`):** Implement bare-metal AVR Assembly timer-interrupt stepper control, UART parser, and `0x06` `ACK` replies.
- [ ] **Hardware & Vision Rig:** Mount overhead camera rigidly with `v4l2-ctl` locked settings, isolate motor power rails (`12V-24V` + `100uF` `VMOT`-`GND` capacitors), and verify end-to-end tracing.

## Frontend Compilation

Compile `frontend/app.ts` to `frontend/app.js` using TypeScript (`tsc`):

```bash
cd frontend
tsc app.ts --target ES2022 --module ES2022 --strict

