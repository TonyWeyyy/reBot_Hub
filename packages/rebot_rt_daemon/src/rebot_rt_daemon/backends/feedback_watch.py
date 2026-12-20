"""Receive-only SocketCAN freshness check. MotorBridge MotorState lacks timestamps."""
import socket
import struct
import time


class FeedbackWatch:
    def __init__(self, cfg):
        self.not_before = time.time()
        self.rx = {m.motor_id: 0. for m in cfg.motors}
        if len(self.rx) != 7:
            raise ValueError("需要七个独立电机 ID")
        self.sock = sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        try:
            # RobStride extended frame type 2, host ID in low byte.
            sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                            struct.pack("=II", 0x82000000 | cfg.host_id, 0xFF0000FF))
            sock.setsockopt(socket.SOL_SOCKET, 35, 1)  # Linux SO_TIMESTAMPNS (64-bit)
            sock.bind((cfg.can_channel,))
            sock.setblocking(False)
        except Exception:
            sock.close()
            raise

    def fresh_ids(self):
        now = time.time()
        return tuple(mid for mid, ts in self.rx.items() if ts >= self.not_before and 0 <= now - ts <= .020)

    def recent(self):
        try:
            for _ in range(64):
                raw, anc, _, _ = self.sock.recvmsg(16, 64)
                mid = (struct.unpack_from("=I", raw)[0] >> 8) & 255
                if len(raw) != 16 or raw[4] != 8 or mid not in self.rx:
                    continue
                for level, kind, stamp in anc:
                    if level == socket.SOL_SOCKET and kind == 35:
                        sec, ns = struct.unpack("=qq", stamp)
                        self.rx[mid] = sec + ns * 1e-9
        except BlockingIOError:
            return len(self.fresh_ids()) == 7
        except (OSError, struct.error):
            pass
        return False
