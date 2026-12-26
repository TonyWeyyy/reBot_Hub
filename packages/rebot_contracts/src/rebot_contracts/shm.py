"""Zero-copy POSIX Shared Memory seqlock channels and camera ring buffers.

Implements tear-free single-writer / multi-reader IPC using POSIX shared memory
(``multiprocessing.shared_memory.SharedMemory``) and odd/even sequence counters
(seqlock protocol) so L0 RT control, L1 sensor capture, and upper plugins never
serialize high-rate telemetry or RGB-D frames over JSON.
"""

from __future__ import annotations

import json
import struct
import threading
import time
from multiprocessing import resource_tracker, shared_memory
from typing import Any

import numpy as np

from .types import (
    CameraFrameMeta,
    ControlMode,
    JointState,
    ObstacleField,
    RTCommandPacket,
    TactileFrame,
)

# ── Fixed binary layouts ──────────────────────────────────────────────────
# Header: uint64 seqlock (even=stable, odd=writing), int64 monotonic_ns, uint64 frame_seq
_SEQLOCK_FMT = "<QqQ"
_SEQLOCK_SIZE = struct.calcsize(_SEQLOCK_FMT)

# JointState payload:
# 6 q_act, 6 q_cmd, 6 dq_act, 6 tau_act, 6 tau_ext_gmo, 7 t_mos,
# 3 tcp_pos, 4 tcp_quat, 2 gripper(deg, tau), 1 thermal_scale,
# 6 tau_cmd, 6 tau_ff = 59 float64
# + 4 int32 flags (active_mode, motors_enabled, m6_fault, estop_latched)
# + 1 int64 safety_fault_epoch
_STATE_PAYLOAD_FMT = "<59d4iq"
_STATE_PAYLOAD_SIZE = struct.calcsize(_STATE_PAYLOAD_FMT)
_STATE_TOTAL_SIZE = _SEQLOCK_SIZE + _STATE_PAYLOAD_SIZE

# TactileFrame payload:
# 32 left_4x8 + 32 right_4x8 + 9 scalars (total, left, right, peak, cop_l_r, cop_l_c, cop_r_r, cop_r_c, bal)
# = 73 float32 + 2 int32 (slip, sensor_ok) + 24s force_tier utf8
_TACTILE_PAYLOAD_FMT = "<73f2i24s"
_TACTILE_PAYLOAD_SIZE = struct.calcsize(_TACTILE_PAYLOAD_FMT)
_TACTILE_TOTAL_SIZE = _SEQLOCK_SIZE + _TACTILE_PAYLOAD_SIZE

# RTCommandPacket payload:
# 6 q_des, 6 dq_des, 3 tcp_pos, 4 tcp_quat, 3 osc_force, 3 osc_stiff,
# 1 gripper_deg, 1 max_speed, 3 exempt_center, 1 gripper_max_rate_deg_s = 31 float64
# + 7 int32 (mode, cbf_enabled, has_exempt, deadman_pressed, armed, heartbeat_seq, tactile_guard_enabled)
# + 32s lease_id + 24s tactile_force_tier
_CMD_PAYLOAD_FMT = "<31d7i32s24s"
_CMD_PAYLOAD_SIZE = struct.calcsize(_CMD_PAYLOAD_FMT)
_CMD_TOTAL_SIZE = _SEQLOCK_SIZE + _CMD_PAYLOAD_SIZE

# Camera ring slot header:
# uint64 seqlock, int64 monotonic_ns, uint64 frame_seq,
# 2 int32 (width, height), 6 float64 (fx, fy, cx, cy, dmin, dmax), 16 float64 (T_cam2base),
# 1 int32 (has_depth), 32s cam_id, 32s frame_id, 16s role
_CAM_SLOT_HDR_FMT = "<QqQ2i6d16di32s32s16s"
_CAM_SLOT_HDR_SIZE = struct.calcsize(_CAM_SLOT_HDR_FMT)

# World channel (JSON UTF-8 payload in fixed 64 KB buffer with seqlock)
_WORLD_MAX_BYTES = 65536
_WORLD_HDR_FMT = "<QqQI"
_WORLD_HDR_SIZE = struct.calcsize(_WORLD_HDR_FMT)
_WORLD_TOTAL_SIZE = _WORLD_HDR_SIZE + _WORLD_MAX_BYTES


# multiprocessing tracks names as a set. An embedded reader must not
# unregister its local writer, which still owns cleanup at unlink time.
_local_shm_owners: set[str] = set()
_shm_lifecycle_lock = threading.RLock()


def _open_or_create_shm(name: str, size: int, create: bool) -> shared_memory.SharedMemory:
    clean_name = name.lstrip("/")
    if create:
        try:
            existing = shared_memory.SharedMemory(name=clean_name, create=False)
            existing.close()
            existing.unlink()
        except FileNotFoundError:
            pass
        shm = shared_memory.SharedMemory(name=clean_name, create=True, size=size)
        shm.buf[:size] = bytes(size)
        _local_shm_owners.add(clean_name)
        return shm
    shm = shared_memory.SharedMemory(name=clean_name, create=False)
    if clean_name in _local_shm_owners:
        return shm
    # Non-creator processes must NOT unlink the owner's SHM segment on exit via Python's resource_tracker.
    try:
        resource_tracker.unregister(shm._name, "shared_memory")  # type: ignore[attr-defined]
    except Exception:
        pass
    return shm


class _BaseShmChannel:
    def __init__(self, name: str, size: int, create: bool = False) -> None:
        self.name = name.lstrip("/")
        self.size = size
        self._creator = create
        with _shm_lifecycle_lock:
            self._shm = _open_or_create_shm(self.name, size=size, create=create)
        self._local_ver = 0

    def close(self) -> None:
        try:
            self._shm.close()
        except Exception:
            pass

    def unlink(self) -> None:
        with _shm_lifecycle_lock:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
            finally:
                _local_shm_owners.discard(self.name)

    def __enter__(self) -> "_BaseShmChannel":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
        if self._creator:
            self.unlink()


class ShmStateChannel(_BaseShmChannel):
    """500 Hz single-writer / multi-reader JointState channel."""

    def __init__(self, robot_id: str = "b601_rs_primary", create: bool = False, prefix: str = "rebot_shm_state") -> None:
        self.robot_id = robot_id
        super().__init__(f"{prefix}_{robot_id}", _STATE_TOTAL_SIZE, create=create)

    def write(self, state: JointState) -> None:
        buf = self._shm.buf
        ts = state.monotonic_ns or time.monotonic_ns()
        payload = struct.pack(
            _STATE_PAYLOAD_FMT,
            *state.q_act_rad,
            *state.q_cmd_rad,
            *state.dq_act_rad_s,
            *state.tau_act_nm,
            *state.tau_ext_gmo_nm,
            *state.t_mos_c[:7],
            *state.tcp_pos_m,
            *state.tcp_quat_wxyz,
            float(state.gripper_deg),
            float(state.gripper_torque_nm),
            float(state.thermal_speed_scale),
            *state.tau_cmd_nm,
            *state.tau_ff_nm,
            int(state.active_mode),
            int(state.motors_enabled),
            int(state.m6_fault_latched),
            int(state.estop_latched),
            int(state.safety_fault_epoch),
        )
        ver = struct.unpack_from("<Q", buf, 0)[0]
        if ver % 2 == 1:
            ver += 1
        # Mark odd (write in progress)
        struct.pack_into("<Q", buf, 0, ver + 1)
        try:
            struct.pack_into("<qQ", buf, 8, ts, int(state.seq))
            buf[_SEQLOCK_SIZE:_STATE_TOTAL_SIZE] = payload
        finally:
            # Mark even (consistent)
            struct.pack_into("<Q", buf, 0, ver + 2)

    def read(self, max_retries: int = 64, max_wait_s: float = 0.005) -> JointState | None:
        buf = self._shm.buf
        deadline = time.monotonic() + max(0.0, float(max_wait_s))
        for attempt in range(max_retries):
            v1 = struct.unpack_from("<Q", buf, 0)[0]
            if v1 == 0:
                return None
            if v1 % 2 == 1:
                if time.monotonic() >= deadline:
                    return None
                if attempt < 8:
                    time.sleep(0)
                else:
                    time.sleep(0.0002)
                continue
            ts, seq = struct.unpack_from("<qQ", buf, 8)
            raw = bytes(buf[_SEQLOCK_SIZE:_STATE_TOTAL_SIZE])
            v2 = struct.unpack_from("<Q", buf, 0)[0]
            if v1 == v2:
                vals = struct.unpack(_STATE_PAYLOAD_FMT, raw)
                return JointState(
                    robot_id=self.robot_id,
                    q_act_rad=list(vals[0:6]),
                    q_cmd_rad=list(vals[6:12]),
                    dq_act_rad_s=list(vals[12:18]),
                    tau_act_nm=list(vals[18:24]),
                    tau_ext_gmo_nm=list(vals[24:30]),
                    t_mos_c=list(vals[30:37]),
                    tcp_pos_m=(vals[37], vals[38], vals[39]),
                    tcp_quat_wxyz=(vals[40], vals[41], vals[42], vals[43]),
                    gripper_deg=vals[44],
                    gripper_torque_nm=vals[45],
                    thermal_speed_scale=vals[46],
                    tau_cmd_nm=list(vals[47:53]),
                    tau_ff_nm=list(vals[53:59]),
                    active_mode=ControlMode(vals[59]),
                    motors_enabled=bool(vals[60]),
                    m6_fault_latched=bool(vals[61]),
                    estop_latched=bool(vals[62]),
                    safety_fault_epoch=int(vals[63]),
                    seq=int(seq),
                    monotonic_ns=int(ts),
                )
            if time.monotonic() >= deadline:
                return None
            if attempt >= 8:
                time.sleep(0.0002)
        return None


class ShmTactileChannel(_BaseShmChannel):
    """50 Hz dual-finger 4x8 SEN0705 tactile SHM channel."""

    def __init__(self, robot_id: str = "b601_rs_primary", create: bool = False, prefix: str = "rebot_shm_tactile") -> None:
        self.robot_id = robot_id
        super().__init__(f"{prefix}_{robot_id}", _TACTILE_TOTAL_SIZE, create=create)

    def write(self, frame: TactileFrame) -> None:
        buf = self._shm.buf
        flat_l = [float(x) for row in frame.left_4x8 for x in row]
        flat_r = [float(x) for row in frame.right_4x8 for x in row]
        # Inverted flags default to legacy fresh/valid for old producers. Bit 0
        # also drops on invalid pairs so old consumers fail closed.
        healthy = frame.sensor_ok and frame.sample_fresh and frame.pair_valid and not frame.sensor_error
        flags = (int(healthy) | (2 if healthy and frame.v13_verified else 0)
                 | (0 if frame.raw_changed else 4) | (0 if frame.sample_fresh else 8)
                 | (0 if frame.pair_valid else 16)
                 | (min(1023,max(0,round(frame.pair_skew_ms*10))) << 5)
                 | ((frame.calibration_tag & 65535) << 15))
        # Invalid pairs carry a diagnostic in the unused tier slot. Keep the 324 byte ABI.
        tag = "!" + frame.sensor_error if not healthy and frame.sensor_error else frame.force_tier
        tier_bytes = tag.encode("utf-8")[:24].ljust(24, b"\x00")
        payload = struct.pack(
            _TACTILE_PAYLOAD_FMT,
            *flat_l,
            *flat_r,
            float(frame.total_force_adc),
            float(frame.left_force_adc),
            float(frame.right_force_adc),
            float(frame.peak_cell_adc),
            float(frame.cop_left_rc[0]),
            float(frame.cop_left_rc[1]),
            float(frame.cop_right_rc[0]),
            float(frame.cop_right_rc[1]),
            float(frame.balance_ratio),
            int(frame.slip_detected),
            flags,
            tier_bytes,
        )
        ver = struct.unpack_from("<Q", buf, 0)[0]
        if ver % 2 == 1:
            ver += 1
        struct.pack_into("<Q", buf, 0, ver + 1)
        try:
            struct.pack_into("<qQ", buf, 8, int(frame.monotonic_ns), int(frame.seq))
            buf[_SEQLOCK_SIZE:_TACTILE_TOTAL_SIZE] = payload
        finally:
            struct.pack_into("<Q", buf, 0, ver + 2)

    def read(self, max_retries: int = 64, max_wait_s: float = 0.005) -> TactileFrame | None:
        buf = self._shm.buf
        deadline = time.monotonic() + max(0.0, float(max_wait_s))
        for attempt in range(max_retries):
            v1 = struct.unpack_from("<Q", buf, 0)[0]
            if v1 == 0:
                return None
            if v1 % 2 == 1:
                if time.monotonic() >= deadline:
                    return None
                if attempt < 8:
                    time.sleep(0)
                else:
                    time.sleep(0.0002)
                continue
            ts, seq = struct.unpack_from("<qQ", buf, 8)
            raw = bytes(buf[_SEQLOCK_SIZE:_TACTILE_TOTAL_SIZE])
            v2 = struct.unpack_from("<Q", buf, 0)[0]
            if v1 == v2:
                vals = struct.unpack(_TACTILE_PAYLOAD_FMT, raw)
                l_flat = vals[0:32]
                r_flat = vals[32:64]
                left = [list(l_flat[i * 8 : (i + 1) * 8]) for i in range(4)]
                right = [list(r_flat[i * 8 : (i + 1) * 8]) for i in range(4)]
                tier = vals[75].rstrip(b"\x00").decode("utf-8", errors="ignore")
                return TactileFrame(
                    robot_id=self.robot_id,
                    left_4x8=left,
                    right_4x8=right,
                    total_force_adc=float(vals[64]),
                    left_force_adc=float(vals[65]),
                    right_force_adc=float(vals[66]),
                    peak_cell_adc=float(vals[67]),
                    cop_left_rc=(float(vals[68]), float(vals[69])),
                    cop_right_rc=(float(vals[70]), float(vals[71])),
                    balance_ratio=float(vals[72]),
                    slip_detected=bool(vals[73]),
                    sensor_ok=bool(vals[74] & 1),
                    v13_verified=bool(vals[74] & 2),
                    raw_changed=not bool(vals[74] & 4),
                    sample_fresh=not bool(vals[74] & 8),
                    pair_valid=not bool(vals[74] & 16),
                    pair_skew_ms=((vals[74] >> 5) & 1023)/10.,
                    calibration_tag=(vals[74] >> 15) & 65535,
                    sensor_error=tier[1:] if tier.startswith("!") else "",
                    force_tier="L4_standard" if tier.startswith("!") else tier or "L4_standard",
                    seq=int(seq),
                    monotonic_ns=int(ts),
                )
            if time.monotonic() >= deadline:
                return None
            if attempt >= 8:
                time.sleep(0.0002)
        return None


class ShmCommandChannel(_BaseShmChannel):
    """High-rate streaming command channel from active lease holder to L0 daemon."""

    def __init__(self, robot_id: str = "b601_rs_primary", create: bool = False, prefix: str = "rebot_shm_cmd") -> None:
        self.robot_id = robot_id
        super().__init__(f"{prefix}_{robot_id}", _CMD_TOTAL_SIZE, create=create)

    def write(self, cmd: RTCommandPacket) -> None:
        buf = self._shm.buf
        has_exempt = 1 if cmd.exempt_grasp_center_m is not None else 0
        exempt = cmd.exempt_grasp_center_m or (0.0, 0.0, 0.0)
        lease_b = cmd.lease_id.encode("utf-8")[:32].ljust(32, b"\x00")
        tier_b = cmd.tactile_force_tier.encode("utf-8")[:24].ljust(24, b"\x00")
        payload = struct.pack(
            _CMD_PAYLOAD_FMT,
            *cmd.q_des_rad,
            *cmd.dq_des_rad_s,
            *cmd.tcp_pos_des_m,
            *cmd.tcp_quat_des_wxyz,
            *cmd.osc_force_des_n,
            *cmd.osc_stiffness_xyz,
            float(cmd.gripper_deg),
            float(cmd.max_speed_rad_s),
            *exempt,
            float(getattr(cmd, "gripper_max_rate_deg_s", 0.0) or 0.0),
            int(cmd.mode),
            int(cmd.cbf_enabled),
            has_exempt,
            int(cmd.deadman_pressed),
            int(cmd.armed),
            int(cmd.heartbeat_seq),
            int(cmd.tactile_guard_enabled),
            lease_b,
            tier_b,
        )
        ver = struct.unpack_from("<Q", buf, 0)[0]
        if ver % 2 == 1:
            ver += 1
        struct.pack_into("<Q", buf, 0, ver + 1)
        try:
            struct.pack_into("<qQ", buf, 8, int(cmd.monotonic_ns), int(cmd.heartbeat_seq))
            buf[_SEQLOCK_SIZE:_CMD_TOTAL_SIZE] = payload
        finally:
            struct.pack_into("<Q", buf, 0, ver + 2)

    def read(self, max_retries: int = 64, max_wait_s: float = 0.005) -> RTCommandPacket | None:
        buf = self._shm.buf
        deadline = time.monotonic() + max(0.0, float(max_wait_s))
        for attempt in range(max_retries):
            v1 = struct.unpack_from("<Q", buf, 0)[0]
            if v1 == 0:
                return None
            if v1 % 2 == 1:
                if time.monotonic() >= deadline:
                    return None
                if attempt < 8:
                    time.sleep(0)
                else:
                    time.sleep(0.0002)
                continue
            ts, _ = struct.unpack_from("<qQ", buf, 8)
            raw = bytes(buf[_SEQLOCK_SIZE:_CMD_TOTAL_SIZE])
            v2 = struct.unpack_from("<Q", buf, 0)[0]
            if v1 == v2:
                vals = struct.unpack(_CMD_PAYLOAD_FMT, raw)
                has_exempt = bool(vals[33])
                lease_id = vals[38].rstrip(b"\x00").decode("utf-8", errors="ignore")
                tactile_tier = vals[39].rstrip(b"\x00").decode("utf-8", errors="ignore")
                return RTCommandPacket(
                    robot_id=self.robot_id,
                    lease_id=lease_id,
                    mode=ControlMode(vals[31]),
                    q_des_rad=list(vals[0:6]),
                    dq_des_rad_s=list(vals[6:12]),
                    tcp_pos_des_m=(vals[12], vals[13], vals[14]),
                    tcp_quat_des_wxyz=(vals[15], vals[16], vals[17], vals[18]),
                    osc_force_des_n=(vals[19], vals[20], vals[21]),
                    osc_stiffness_xyz=(vals[22], vals[23], vals[24]),
                    gripper_deg=vals[25],
                    max_speed_rad_s=vals[26],
                    exempt_grasp_center_m=(vals[27], vals[28], vals[29]) if has_exempt else None,
                    gripper_max_rate_deg_s=float(vals[30]),
                    cbf_enabled=bool(vals[32]),
                    deadman_pressed=bool(vals[34]),
                    armed=bool(vals[35]),
                    heartbeat_seq=int(vals[36]),
                    tactile_guard_enabled=bool(vals[37]),
                    tactile_force_tier=tactile_tier,
                    monotonic_ns=int(ts),
                )
            if time.monotonic() >= deadline:
                return None
            if attempt >= 8:
                time.sleep(0.0002)
        return None


class ShmCameraRingBuffer(_BaseShmChannel):
    """4-slot zero-copy RGB (uint8) + metric depth_m (float32) SHM ring buffer."""

    def __init__(
        self,
        cam_id: str,
        width: int = 848,
        height: int = 480,
        slots: int = 4,
        create: bool = False,
        prefix: str = "rebot_shm_cam",
    ) -> None:
        self.cam_id = cam_id
        self.width = int(width)
        self.height = int(height)
        self.slots = int(slots)
        self._rgb_nbytes = self.width * self.height * 3
        self._depth_nbytes = self.width * self.height * 4
        self._slot_stride = _CAM_SLOT_HDR_SIZE + self._rgb_nbytes + self._depth_nbytes
        # Global 16-byte directory header: uint64 latest_slot, uint64 total_frames
        self._dir_size = 16
        total_size = self._dir_size + self.slots * self._slot_stride
        super().__init__(f"{prefix}_{cam_id}", total_size, create=create)
        if not create and self._shm.size < total_size:
            self.close()
            raise ValueError(
                f"SHM camera ring '{self.name}' size mismatch: buffer is {self._shm.size} bytes, "
                f"reader expected >= {total_size} bytes for {self.width}x{self.height}x{self.slots}"
            )

    def _slot_offset(self, slot_idx: int) -> int:
        return self._dir_size + (slot_idx % self.slots) * self._slot_stride

    def write(self, rgb: np.ndarray, depth_m: np.ndarray | None, meta: CameraFrameMeta) -> None:
        if rgb.shape != (self.height, self.width, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Expected rgb ({self.height},{self.width},3) uint8, got {rgb.shape} {rgb.dtype}")
        if depth_m is not None:
            if depth_m.shape != (self.height, self.width) or depth_m.dtype != np.float32:
                raise ValueError(
                    f"Expected depth_m ({self.height},{self.width}) float32, got {depth_m.shape} {depth_m.dtype}"
                )

        buf = self._shm.buf
        _, total = struct.unpack_from("<QQ", buf, 0)
        slot_idx = int(total % self.slots)
        off = self._slot_offset(slot_idx)

        ver = struct.unpack_from("<Q", buf, off)[0]
        if ver % 2 == 1:
            ver += 1
        struct.pack_into("<Q", buf, off, ver + 1)

        cam_b = meta.cam_id.encode("utf-8")[:32].ljust(32, b"\x00")
        frm_b = meta.frame_id.encode("utf-8")[:32].ljust(32, b"\x00")
        role_b = str(meta.role).encode("utf-8")[:16].ljust(16, b"\x00")
        struct.pack_into(
            _CAM_SLOT_HDR_FMT,
            buf,
            off,
            ver + 1,
            int(meta.monotonic_ns),
            int(meta.seq),
            self.width,
            self.height,
            float(meta.fx),
            float(meta.fy),
            float(meta.cx),
            float(meta.cy),
            float(meta.depth_valid_min_m),
            float(meta.depth_valid_max_m),
            *[float(x) for x in meta.t_cam2base_flat16[:16]],
            1 if (depth_m is not None and meta.has_depth) else 0,
            cam_b,
            frm_b,
            role_b,
        )
        rgb_off = off + _CAM_SLOT_HDR_SIZE
        depth_off = rgb_off + self._rgb_nbytes
        buf[rgb_off:depth_off] = memoryview(np.ascontiguousarray(rgb)).cast("B")
        if depth_m is not None:
            buf[depth_off : depth_off + self._depth_nbytes] = memoryview(np.ascontiguousarray(depth_m)).cast("B")

        # Finalize seqlock and publish latest slot index
        struct.pack_into("<Q", buf, off, ver + 2)
        struct.pack_into("<QQ", buf, 0, slot_idx, total + 1)

    def _unpack_meta(self, hdr: tuple[Any, ...]) -> CameraFrameMeta:
        role_raw = hdr[30].rstrip(b"\x00").decode("utf-8", errors="ignore")
        role_val = "eye_to_hand" if role_raw == "eye_to_hand" else "eye_in_hand"
        return CameraFrameMeta(
            cam_id=hdr[28].rstrip(b"\x00").decode("utf-8", errors="ignore") or self.cam_id,
            role=role_val,  # type: ignore[arg-type]
            frame_id=hdr[29].rstrip(b"\x00").decode("utf-8", errors="ignore") or "cam_color_optical",
            width=int(hdr[3]),
            height=int(hdr[4]),
            fx=float(hdr[5]),
            fy=float(hdr[6]),
            cx=float(hdr[7]),
            cy=float(hdr[8]),
            depth_valid_min_m=float(hdr[9]),
            depth_valid_max_m=float(hdr[10]),
            t_cam2base_flat16=[float(x) for x in hdr[11:27]],
            has_depth=bool(hdr[27]),
            seq=int(hdr[2]),
            monotonic_ns=int(hdr[1]),
        )

    def read_latest_meta(self, max_retries: int = 8, max_age_s: float | None = None) -> CameraFrameMeta | None:
        """Zero-copy header-only read (avoids copying multi-MB RGB+Depth buffers on 25 Hz belief sync)."""
        try:
            buf = self._shm.buf
            if buf is None:
                return None
            for _ in range(max_retries):
                slot_idx, total = struct.unpack_from("<QQ", buf, 0)
                if total == 0:
                    return None
                off = self._slot_offset(int(slot_idx))
                v1 = struct.unpack_from("<Q", buf, off)[0]
                if v1 == 0 or v1 % 2 == 1:
                    continue
                hdr = struct.unpack_from(_CAM_SLOT_HDR_FMT, buf, off)
                v2 = struct.unpack_from("<Q", buf, off)[0]
                if v1 == v2:
                    meta = self._unpack_meta(hdr)
                    if meta.width != self.width or meta.height != self.height:
                        raise ValueError(
                            f"SHM camera ring '{self.name}' geometry mismatch: writer={meta.width}x{meta.height}, "
                            f"reader={self.width}x{self.height}"
                        )
                    if max_age_s is not None and meta.monotonic_ns > 0:
                        age_s = (time.monotonic_ns() - meta.monotonic_ns) * 1e-9
                        if age_s > max_age_s:
                            return None
                    return meta
        except (TypeError, BufferError):
            return None
        return None

    def read_latest(
        self, max_retries: int = 8, max_age_s: float | None = None, *, include_depth: bool = True
    ) -> tuple[np.ndarray, np.ndarray | None, CameraFrameMeta] | None:
        try:
            buf = self._shm.buf
            if buf is None:
                return None
            for _ in range(max_retries):
                slot_idx, total = struct.unpack_from("<QQ", buf, 0)
                if total == 0:
                    return None
                off = self._slot_offset(int(slot_idx))
                v1 = struct.unpack_from("<Q", buf, off)[0]
                if v1 == 0 or v1 % 2 == 1:
                    continue
                hdr = struct.unpack_from(_CAM_SLOT_HDR_FMT, buf, off)
                rgb_off = off + _CAM_SLOT_HDR_SIZE
                depth_off = rgb_off + self._rgb_nbytes
                has_depth = bool(hdr[27])
                rgb = np.frombuffer(buf, dtype=np.uint8, count=self._rgb_nbytes, offset=rgb_off).reshape(
                    (self.height, self.width, 3)
                ).copy()
                depth = (
                    np.frombuffer(buf, dtype=np.float32, count=self.width * self.height, offset=depth_off).reshape(
                        (self.height, self.width)
                    ).copy()
                    if (has_depth and include_depth)
                    else None
                )
                v2 = struct.unpack_from("<Q", buf, off)[0]
                if v1 == v2:
                    meta = self._unpack_meta(hdr)
                    if meta.width != self.width or meta.height != self.height:
                        raise ValueError(
                            f"SHM camera ring '{self.name}' geometry mismatch: writer={meta.width}x{meta.height}, "
                            f"reader={self.width}x{self.height}"
                        )
                    if max_age_s is not None and meta.monotonic_ns > 0:
                        age_s = (time.monotonic_ns() - meta.monotonic_ns) * 1e-9
                        if age_s > max_age_s:
                            return None
                    return rgb, depth, meta
        except (TypeError, BufferError):
            return None
        return None


class ShmWorldChannel(_BaseShmChannel):
    """Seqlock JSON channel for shared ObstacleField / world belief snapshots."""

    def __init__(self, name: str = "rebot_shm_world", create: bool = False) -> None:
        super().__init__(name, _WORLD_TOTAL_SIZE, create=create)
        self._cached_ver: int = -1
        self._cached_field: ObstacleField | None = None

    def write_obstacles(self, field: ObstacleField) -> None:
        raw = field.model_dump_json().encode("utf-8")
        if len(raw) > _WORLD_MAX_BYTES:
            raise ValueError(f"ObstacleField payload exceeds {_WORLD_MAX_BYTES} bytes")
        buf = self._shm.buf
        ver = struct.unpack_from("<Q", buf, 0)[0]
        if ver % 2 == 1:
            ver += 1
        struct.pack_into(_WORLD_HDR_FMT, buf, 0, ver + 1, int(field.monotonic_ns), int(field.seq), len(raw))
        try:
            buf[_WORLD_HDR_SIZE : _WORLD_HDR_SIZE + len(raw)] = raw
        finally:
            struct.pack_into("<Q", buf, 0, ver + 2)

    def read_obstacles(self, max_retries: int = 64, max_wait_s: float = 0.005) -> ObstacleField | None:
        buf = self._shm.buf
        deadline = time.monotonic() + max(0.0, float(max_wait_s))
        for attempt in range(max_retries):
            v1 = struct.unpack_from("<Q", buf, 0)[0]
            if v1 == 0:
                return None
            if v1 % 2 == 1:
                if time.monotonic() >= deadline:
                    return None
                if attempt < 8:
                    time.sleep(0)
                else:
                    time.sleep(0.0002)
                continue
            if v1 == self._cached_ver and self._cached_field is not None:
                return self._cached_field
            _, _, _, length = struct.unpack_from(_WORLD_HDR_FMT, buf, 0)
            if length == 0 or length > _WORLD_MAX_BYTES:
                if time.monotonic() >= deadline:
                    return None
                if attempt >= 8:
                    time.sleep(0.0002)
                continue
            raw = bytes(buf[_WORLD_HDR_SIZE : _WORLD_HDR_SIZE + length])
            v2 = struct.unpack_from("<Q", buf, 0)[0]
            if v1 == v2:
                parsed = ObstacleField.model_validate(json.loads(raw.decode("utf-8")))
                self._cached_ver = v1
                self._cached_field = parsed
                return parsed
            if time.monotonic() >= deadline:
                return None
            if attempt >= 8:
                time.sleep(0.0002)
        return None


_JPEG_PREVIEW_MAX_BYTES = 1_048_576
_JPEG_PREVIEW_HDR_FMT = "<QqQI"
_JPEG_PREVIEW_HDR_SIZE = struct.calcsize(_JPEG_PREVIEW_HDR_FMT)
_JPEG_PREVIEW_TOTAL_SIZE = _JPEG_PREVIEW_HDR_SIZE + _JPEG_PREVIEW_MAX_BYTES


class ShmJpegPreviewChannel(_BaseShmChannel):
    """Single-slot seqlock JPEG channel for decoupled high-fps Hub popup preview."""

    def __init__(self, name: str = "rebot_shm_palm_preview", create: bool = False) -> None:
        super().__init__(name, _JPEG_PREVIEW_TOTAL_SIZE, create=create)

    def write_jpeg(self, data: bytes, seq: int) -> None:
        n = len(data)
        if n <= 0 or n > _JPEG_PREVIEW_MAX_BYTES:
            return
        buf = self._shm.buf
        ver = struct.unpack_from("<Q", buf, 0)[0]
        if ver % 2 == 1:
            ver += 1
        struct.pack_into(_JPEG_PREVIEW_HDR_FMT, buf, 0, ver + 1, time.monotonic_ns(), int(seq), n)
        try:
            buf[_JPEG_PREVIEW_HDR_SIZE : _JPEG_PREVIEW_HDR_SIZE + n] = data
        finally:
            struct.pack_into("<Q", buf, 0, ver + 2)

    def read_jpeg(self, last_seq: int = 0, max_retries: int = 16) -> tuple[int, bytes] | None:
        buf = self._shm.buf
        for attempt in range(max_retries):
            v1 = struct.unpack_from("<Q", buf, 0)[0]
            if v1 == 0:
                return None
            if v1 % 2 == 1:
                if attempt < 6:
                    time.sleep(0)
                else:
                    time.sleep(0.0002)
                continue
            _, _, seq, length = struct.unpack_from(_JPEG_PREVIEW_HDR_FMT, buf, 0)
            if seq == 0 or seq == last_seq or length == 0 or length > _JPEG_PREVIEW_MAX_BYTES:
                return None
            raw = bytes(buf[_JPEG_PREVIEW_HDR_SIZE : _JPEG_PREVIEW_HDR_SIZE + length])
            v2 = struct.unpack_from("<Q", buf, 0)[0]
            if v1 == v2:
                return int(seq), raw
            if attempt >= 6:
                time.sleep(0.0002)
        return None
