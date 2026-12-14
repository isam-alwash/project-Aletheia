import base64
import binascii
import json
import os
import threading
from functools import wraps
from typing import Any
from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS
from flask_sock import Sock

from config import CFG
from rl_loop import ControllerEngine
from safety import SafetyGuard
from uart_link import UartLink
from vision import VisionTracker

FRONTEND_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "Frontend")
)

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
CORS(app)
sock = Sock(app)

safety = SafetyGuard()
uart = UartLink()
vision = VisionTracker()

ws_clients: set[Any] = set()
ws_lock = threading.Lock()


def is_authorized() -> bool:
    token_param = request.args.get("token", "")
    auth_header = request.headers.get("Authorization", "")
    bearer = (
        auth_header.removeprefix("Bearer ").strip()
        if auth_header.startswith("Bearer ")
        else ""
    )
    return token_param == CFG.auth_token or bearer == CFG.auth_token


def require_auth(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not is_authorized():
            return jsonify({"error": "unauthorized"}), 401
        return fn(*args, **kwargs)

    return wrapper


def broadcast(payload: dict[str, Any]) -> None:
    msg = json.dumps(payload)
    dead = []
    with ws_lock:
        for client in ws_clients:
            try:
                client.send(msg)
            except Exception:
                dead.append(client)
        for client in dead:
            ws_clients.discard(client)


def _decode_base64_image(raw_image: str) -> bytes | None:
    if not raw_image:
        return None
    b64_part = raw_image.split(",", 1)[1] if "," in raw_image else raw_image
    try:
        return base64.b64decode(b64_part, validate=False)
    except (binascii.Error, ValueError):
        return None


engine = ControllerEngine(
    safety=safety, uart=uart, vision=vision, broadcast=broadcast
)


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/api/status", methods=["GET"])
@require_auth
def api_status():
    return jsonify(
        {
            "bridge": uart.status(),
            "estop": safety.estop,
            "joints": safety.joints(),
            "running": engine.is_running(),
            "vision_active": vision.is_vision_active(CFG.vision_stale_sec),
            "architecture": engine.nn.architecture(),
        }
    )


@app.route("/api/bridge/reconnect", methods=["POST"])
@require_auth
def api_bridge_reconnect():
    uart.close()
    connected = uart.connect()
    return jsonify({"ok": connected, "bridge": uart.status()})


@app.route("/api/vision/frame", methods=["POST"])
@require_auth
def api_vision_frame():
    jpg_bytes: bytes | None = None
    facing: str | None = None

    if request.content_type and "application/json" in request.content_type:
        body = request.get_json(silent=True) or {}
        raw_img = body.get("image")
        facing_val = body.get("facing")
        facing = facing_val if isinstance(facing_val, str) else None
        if isinstance(raw_img, str):
            jpg_bytes = _decode_base64_image(raw_img)
    else:
        jpg_bytes = request.get_data() or None

    if not jpg_bytes:
        return jsonify({"error": "valid JPEG frame required"}), 400

    led, demo = vision.process_jpeg_frame(jpg_bytes, facing=facing)
    return jsonify({"ok": True, "led": led, "demo": demo})


@app.route("/api/jog", methods=["POST"])
@require_auth
def api_jog():
    body = request.get_json(silent=True) or {}
    motor = body.get("motor")
    steps = body.get("steps")

    if (
        not isinstance(motor, int)
        or isinstance(motor, bool)
        or not isinstance(steps, int)
        or isinstance(steps, bool)
    ):
        return jsonify({"error": "motor and steps must be integers"}), 400

    ok, cmd, reason = safety.validate_and_clamp(motor, steps)
    if not ok or cmd is None:
        return jsonify({"error": reason}), 409

    seq = safety.next_seq()
    hex_str, ack = uart.send_motor_steps(cmd.motor, cmd.steps, seq=seq)
    broadcast(
        {
            "type": "telemetry",
            "uart": {
                "hex": hex_str,
                "ack": ack,
                "seq": seq,
                "sent": True,
                "connected": uart.is_connected(),
            },
            "joints": safety.joints(),
        }
    )
    return jsonify(
        {
            "ok": True,
            "hex": hex_str,
            "ack": ack,
            "seq": seq,
            "joints": safety.joints(),
        }
    )


@app.route("/api/weights/import", methods=["POST"])
@require_auth
def api_weights_import():
    body = request.get_json(silent=True) or {}
    weights = body.get("weights")
    if not isinstance(weights, dict):
        return jsonify({"error": "weights object required"}), 400
    try:
        engine.nn.import_weights(weights)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"ok": True, "architecture": engine.nn.architecture()})


@app.route("/api/weights/export", methods=["GET"])
@require_auth
def api_weights_export():
    data = engine.nn.export_weights()
    return Response(
        json.dumps(data, indent=2),
        mimetype="application/json",
        headers={
            "Content-Disposition": "attachment; filename=aletheia_weights.json"
        },
    )


@app.route("/api/estop", methods=["POST"])
@require_auth
def api_estop():
    safety.engage_estop()
    engine.set_running(False)
    seq = safety.next_seq()
    hex_str, ack = uart.send_estop(seq=seq)
    broadcast(
        {
            "type": "estop_state",
            "estop": True,
            "uart": {
                "hex": hex_str,
                "ack": ack,
                "seq": seq,
                "sent": True,
                "connected": uart.is_connected(),
            },
        }
    )
    return jsonify({"ok": True, "estop": True, "hex": hex_str, "ack": ack})


@app.route("/api/estop/reset", methods=["POST"])
@require_auth
def api_estop_reset():
    safety.reset_estop()
    broadcast({"type": "estop_state", "estop": False})
    return jsonify({"ok": True, "estop": False})


@sock.route("/ws")
def ws_endpoint(ws):
    token = request.args.get("token", "")
    if token != CFG.auth_token:
        ws.close(reason=1008)
        return

    with ws_lock:
        ws_clients.add(ws)

    try:
        ws.send(
            json.dumps(
                {
                    "type": "estop_state",
                    "estop": safety.estop,
                    "joints": safety.joints(),
                    "uart": {
                        "hex": uart.status()["last_hex"],
                        "ack": uart.status()["last_ack"],
                        "seq": uart.status()["last_seq"],
                        "sent": False,
                        "connected": uart.is_connected(),
                    },
                }
            )
        )
    except Exception:
        pass

    try:
        while True:
            raw = ws.receive()
            if raw is None:
                break
            msg = json.loads(raw)
            msg_type = msg.get("type")

            if msg_type == "camera_frame":
                facing = msg.get("facing")
                facing_str = facing if isinstance(facing, str) else None
                raw_img = msg.get("image")
                if isinstance(raw_img, str):
                    jpg_bytes = _decode_base64_image(raw_img)
                    if jpg_bytes:
                        vision.process_jpeg_frame(jpg_bytes, facing=facing_str)
                elif "led" in msg or "demo" in msg:
                    vision.ingest_client_tracking(
                        msg.get("led"), msg.get("demo"), facing=facing_str
                    )
            elif msg_type == "training":
                action = msg.get("action")
                if action == "start":
                    engine.set_running(True)
                elif action == "pause":
                    engine.set_running(False)
                elif action == "reset_weights":
                    engine.reset_nn()
            elif msg_type == "epsilon":
                engine.set_epsilon(float(msg.get("value", 1.0)))
            elif msg_type == "template":
                pts = msg.get("points")
                if isinstance(pts, list):
                    engine.set_template(pts)
            elif msg_type == "home":
                safety.reset_joint_counters()
                seq = safety.next_seq()
                hex_str, ack = uart.send_home(seq=seq)
                broadcast(
                    {
                        "type": "telemetry",
                        "uart": {
                            "hex": hex_str,
                            "ack": ack,
                            "seq": seq,
                            "sent": True,
                            "connected": uart.is_connected(),
                        },
                        "joints": safety.joints(),
                    }
                )
            elif msg_type == "estop":
                safety.engage_estop()
                engine.set_running(False)
                seq = safety.next_seq()
                hex_str, ack = uart.send_estop(seq=seq)
                broadcast(
                    {
                        "type": "estop_state",
                        "estop": True,
                        "uart": {
                            "hex": hex_str,
                            "ack": ack,
                            "seq": seq,
                            "sent": True,
                            "connected": uart.is_connected(),
                        },
                    }
                )
    finally:
        with ws_lock:
            ws_clients.discard(ws)


def boot_hardware() -> None:
    uart.connect()
    engine.start_loop_thread()


if __name__ == "__main__":
    boot_hardware()
    app.run(host=CFG.host, port=CFG.port, threaded=True)
