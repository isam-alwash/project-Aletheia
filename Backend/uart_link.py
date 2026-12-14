import glob
import threading
import serial
from config import CFG

try:
    from serial.tools import list_ports
except ImportError:  # pragma: no cover
    list_ports = None  # type: ignore[assignment]

ACK_BYTE = 0x06
SOF_BYTE = 0xAA
EOF_BYTE = 0x55

CMD_MOTOR_1 = 0x01
CMD_MOTOR_2 = 0x02
CMD_MOTOR_3 = 0x03
CMD_MOTOR_4 = 0x04  # Claw / gripper stepper
CMD_HEARTBEAT = 0xFD
CMD_HOME = 0xFE
CMD_ESTOP = 0xFF


class UartLink:
    """
    Thread-safe USB/Serial bridge to the ESP32-C3 Mini node.

    The ESP32-C3 Mini forwards these framed commands over CCMP-encrypted ESP-NOW
    to the arm-mounted ESP32-WROOM-32U actuator node and relays ACK status back.

    7-byte Wire Frame:
      [0] SOF (0xAA)
      [1] Cmd / Motor ID (0x01..0x04 motors, 0xFD HEARTBEAT, 0xFE HOME, 0xFF ESTOP)
      [2] Signed step delta clamped to int8 (-127..127)
      [3] Sequence high byte (uint16 big-endian)
      [4] Sequence low byte  (uint16 big-endian)
      [5] XOR checksum over bytes [1..4]
      [6] EOF (0x55)
    """

    def __init__(self, port: str = CFG.serial_port, baud: int = CFG.baud_rate) -> None:
        self._port = port
        self._baud = baud
        self._lock = threading.Lock()
        self._ser: serial.Serial | None = None
        self._active_port: str = port
        self._last_hex: str = "-- -- -- -- -- -- --"
        self._last_ack: bool = False
        self._last_seq: int = 0

    def _candidate_ports(self) -> list[str]:
        candidates: list[str] = []
        if self._port and self._port.lower() != "auto":
            candidates.append(self._port)

        if list_ports is not None:
            try:
                ports = list(list_ports.comports())
                # Prioritize Espressif / USB-Serial bridge adapters
                ports.sort(
                    key=lambda p: (
                        0
                        if any(
                            tag in f"{p.description} {p.manufacturer or ''}".lower()
                            for tag in ("espressif", "esp32", "cp210", "ch340", "usb serial", "jtag")
                        )
                        else 1,
                        p.device,
                    )
                )
                for p in ports:
                    if p.device and p.device not in candidates:
                        candidates.append(p.device)
            except Exception:
                pass

        for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*"):
            for found in sorted(glob.glob(pattern)):
                if found not in candidates:
                    candidates.append(found)
        return candidates

    def connect(self) -> bool:
        with self._lock:
            if self._ser and self._ser.is_open:
                return True
            for port in self._candidate_ports():
                try:
                    self._ser = serial.Serial(
                        port, self._baud, timeout=CFG.serial_timeout
                    )
                    self._active_port = port
                    return True
                except serial.SerialException:
                    self._ser = None
            return False

    def close(self) -> None:
        with self._lock:
            if self._ser and self._ser.is_open:
                self._ser.close()
            self._ser = None

    def is_connected(self) -> bool:
        with self._lock:
            return bool(self._ser and self._ser.is_open)

    def status(self) -> dict[str, str | int | bool]:
        with self._lock:
            return {
                "connected": bool(self._ser and self._ser.is_open),
                "port": self._active_port,
                "baud": self._baud,
                "last_hex": self._last_hex,
                "last_ack": self._last_ack,
                "last_seq": self._last_seq,
            }

    @staticmethod
    def pack_frame(cmd: int, steps: int = 0, seq: int = 0) -> bytes:
        clamped_steps = max(-127, min(127, int(steps)))
        step_byte = clamped_steps & 0xFF
        seq_hi = (int(seq) >> 8) & 0xFF
        seq_lo = int(seq) & 0xFF
        cmd_byte = int(cmd) & 0xFF
        checksum = cmd_byte ^ step_byte ^ seq_hi ^ seq_lo
        return bytes(
            [SOF_BYTE, cmd_byte, step_byte, seq_hi, seq_lo, checksum, EOF_BYTE]
        )

    @staticmethod
    def pack_motor_cmd(motor: int, steps: int, seq: int = 0) -> bytes:
        return UartLink.pack_frame(motor, steps, seq)

    def _transmit(self, packet: bytes, seq: int) -> tuple[str, bool]:
        hex_str = " ".join(f"{b:02X}" for b in packet)
        with self._lock:
            self._last_hex = hex_str
            self._last_seq = int(seq) & 0xFFFF
            if not self._ser or not self._ser.is_open:
                self._last_ack = False
                return hex_str, False
            try:
                self._ser.reset_input_buffer()
                self._ser.write(packet)
                self._ser.flush()
                resp = self._ser.read(1)
                ack = len(resp) == 1 and resp[0] == ACK_BYTE
                self._last_ack = ack
                return hex_str, ack
            except serial.SerialException:
                self._last_ack = False
                return hex_str, False

    def send_motor_steps(
        self, motor: int, steps: int, seq: int = 0
    ) -> tuple[str, bool]:
        packet = self.pack_motor_cmd(motor, steps, seq)
        return self._transmit(packet, seq)

    def send_estop(self, seq: int = 0) -> tuple[str, bool]:
        packet = self.pack_frame(CMD_ESTOP, 0, seq)
        return self._transmit(packet, seq)

    def send_home(self, seq: int = 0) -> tuple[str, bool]:
        packet = self.pack_frame(CMD_HOME, 0, seq)
        return self._transmit(packet, seq)

    def send_heartbeat(self, seq: int = 0) -> tuple[str, bool]:
        packet = self.pack_frame(CMD_HEARTBEAT, 0, seq)
        return self._transmit(packet, seq)


EspNowBridgeLink = UartLink
