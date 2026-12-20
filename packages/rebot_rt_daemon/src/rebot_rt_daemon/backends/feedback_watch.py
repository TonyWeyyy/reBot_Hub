"""Receive-only SocketCAN freshness check. MotorBridge MotorState lacks timestamps."""
import socket
import struct
import time


class FeedbackWatch:
    MAX_DRAIN_FRAMES = 512

    def __init__(self, cfg):
        self.not_before = time.time()
        self._mono_not_before = time.monotonic()
        self.rx = {m.motor_id: 0. for m in cfg.motors}
        self._mono_rx = {m.motor_id: 0. for m in cfg.motors}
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
        mono_now = time.monotonic() if hasattr(self, "_mono_rx") else 0.0
        mono_rx = getattr(self, "_mono_rx", None)
        mono_nb = getattr(self, "_mono_not_before", 0.0)
        fresh = []
        for mid, ts in self.rx.items():
            if ts >= self.not_before and 0 <= now - ts <= .020:
                fresh.append(mid)
            elif mono_rx is not None and (now < self.not_before or now < ts):
                # Fallback to monotonic receive time only when CLOCK_REALTIME jumped backward (NTP step).
                mts = mono_rx.get(mid, 0.0)
                if mts >= mono_nb and 0 <= mono_now - mts <= .020:
                    fresh.append(mid)
        return tuple(fresh)

    def recent(self):
        mono_rx = getattr(self, "_mono_rx", None)
        try:
            for _ in range(self.MAX_DRAIN_FRAMES):
                raw, anc, _, _ = self.sock.recvmsg(16, 64)
                mid = (struct.unpack_from("=I", raw)[0] >> 8) & 255
                if len(raw) != 16 or raw[4] != 8 or mid not in self.rx:
                    continue
                for level, kind, stamp in anc:
                    if level == socket.SOL_SOCKET and kind == 35:
                        sec, ns = struct.unpack("=qq", stamp)
                        self.rx[mid] = sec + ns * 1e-9
                        if mono_rx is not None:
                            mono_rx[mid] = time.monotonic()
        except BlockingIOError:
            return len(self.fresh_ids()) == 7
        except (OSError, struct.error):
            return False
        # Reached drain cap without BlockingIOError: evaluate latest timestamps instead of dropping to False.
        return len(self.fresh_ids()) == 7
