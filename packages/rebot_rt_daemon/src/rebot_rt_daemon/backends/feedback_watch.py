"""Receive-only SocketCAN freshness check. MotorBridge MotorState lacks timestamps."""
import socket
import struct
import time


class FeedbackWatch:
    MAX_DRAIN_FRAMES = 512
    CAN_EFF_FLAG = 0x80000000
    CAN_RTR_FLAG = 0x40000000
    # Match EFF=1, RTR=0, RobStride comm_type (bits 28..24 = 0x02), and host_id (bits 7..0).
    # Bit 29 (CAN_ERR_FLAG = 0x20000000) MUST remain 0 in can_mask or Linux SocketCAN drops all data frames.
    CAN_FILTER_MASK = CAN_EFF_FLAG | CAN_RTR_FLAG | 0x1F000000 | 0x000000FF  # 0xDF0000FF

    def __init__(self, cfg):
        self.not_before = time.time()
        self._mono_not_before = time.monotonic()
        self.drive_status = {}
        self.rx = {m.motor_id: 0. for m in cfg.motors}
        self._mono_rx = {m.motor_id: 0. for m in cfg.motors}
        if len(self.rx) != 7:
            raise ValueError("需要七个独立电机 ID")
        self.sock = sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        try:
            # RobStride extended frame type 2, host ID in low byte.
            sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                            struct.pack("=II", self.CAN_EFF_FLAG | 0x02000000 | cfg.host_id, self.CAN_FILTER_MASK))
            sock.setsockopt(socket.SOL_SOCKET, 35, 1)  # Linux SO_TIMESTAMPNS (64-bit)
            sock.bind((cfg.can_channel,))
            sock.setblocking(False)
        except Exception:
            sock.close()
            raise

    def fresh_ids(self, max_age_s: float = 0.020):
        now = time.time()
        mono_now = time.monotonic() if hasattr(self, "_mono_rx") else 0.0
        mono_rx = getattr(self, "_mono_rx", None)
        mono_nb = getattr(self, "_mono_not_before", 0.0)
        limit = max(0.0, float(max_age_s))
        fresh = []
        for mid, ts in self.rx.items():
            if ts >= self.not_before and 0 <= now - ts <= limit:
                fresh.append(mid)
            elif mono_rx is not None and (now < self.not_before or now < ts):
                # Fallback to monotonic receive time only when CLOCK_REALTIME jumped backward (NTP step).
                mts = mono_rx.get(mid, 0.0)
                if mts >= mono_nb and 0 <= mono_now - mts <= limit:
                    fresh.append(mid)
        return tuple(fresh)

    def ages_s(self) -> dict[int, float]:
        now = time.time()
        mono_now = time.monotonic() if hasattr(self, "_mono_rx") else 0.0
        mono_rx = getattr(self, "_mono_rx", None)
        mono_nb = getattr(self, "_mono_not_before", 0.0)
        ages: dict[int, float] = {}
        for mid, ts in self.rx.items():
            if ts >= self.not_before and now >= ts:
                ages[mid] = float(now - ts)
            elif mono_rx is not None and (now < self.not_before or now < ts):
                mts = mono_rx.get(mid, 0.0)
                ages[mid] = float(mono_now - mts) if (mts >= mono_nb and mono_now >= mts) else float("inf")
            else:
                ages[mid] = float("inf")
        return ages

    def recent(self):
        mono_rx = getattr(self, "_mono_rx", None)
        try:
            for _ in range(self.MAX_DRAIN_FRAMES):
                raw, anc, _, _ = self.sock.recvmsg(16, 128)
                mid = (struct.unpack_from("=I", raw)[0] >> 8) & 255
                if len(raw) != 16 or raw[4] != 8 or mid not in self.rx:
                    continue
                for level, kind, stamp in anc:
                    if level == socket.SOL_SOCKET and kind == 35:
                        sec, ns = struct.unpack("=qq", stamp)
                        self.rx[mid] = sec + ns * 1e-9
                        # Type 2 extended ID: bits 23..22 drive mode, 21..16 faults.
                        if hasattr(self, "drive_status"):
                            self.drive_status[mid] = (struct.unpack_from("=I", raw)[0] >> 16) & 255
                        if mono_rx is not None:
                            mono_rx[mid] = time.monotonic()
        except BlockingIOError:
            return len(self.fresh_ids()) == 7
        except (OSError, struct.error):
            return False
        # Reached drain cap without BlockingIOError: evaluate latest timestamps instead of dropping to False.
        return len(self.fresh_ids()) == 7
