"""Zero-GIL, lightweight 50 Hz POSIX SHM trajectory streamer for Stage-2 dynamic SysID.

Runs as a standalone subprocess spawned by `HubRuntimeBridge.stream_joint_trajectory`
BEFORE acquiring the L0 motion lease so Python GC / FastAPI / camera / rendering load
in the Hub process can never stall the 50 Hz reference cadence against L0's strict
`MAX_REFERENCE_GAP = 55 ms` safety gate.

Keep imports strictly minimal (stdlib + numpy only; no pydantic/fastapi/cv2/mujoco/pinocchio).
"""

from __future__ import annotations

import ctypes
import gc
import json
import math
import os
import select
import signal
import struct
import sys
import tempfile
import time
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path
from typing import Any

import numpy as np

# Exact binary layouts matching `rebot_contracts/shm.py` (verified by unit tests).
_SEQLOCK_FMT = "<QqQ"
_SEQLOCK_SIZE = struct.calcsize(_SEQLOCK_FMT)  # 24

_STATE_PAYLOAD_FMT = "<59d4iq"
_STATE_PAYLOAD_SIZE = struct.calcsize(_STATE_PAYLOAD_FMT)  # 496
_STATE_TOTAL_SIZE = _SEQLOCK_SIZE + _STATE_PAYLOAD_SIZE  # 520

_CMD_PAYLOAD_FMT = "<31d7i32s24s"
_CMD_PAYLOAD_SIZE = struct.calcsize(_CMD_PAYLOAD_FMT)  # 332
_CMD_TOTAL_SIZE = _SEQLOCK_SIZE + _CMD_PAYLOAD_SIZE  # 356

_STATE_PACKER = struct.Struct(_STATE_PAYLOAD_FMT)
_CMD_PACKER = struct.Struct(_CMD_PAYLOAD_FMT)
_SEQLOCK_HDR = struct.Struct(_SEQLOCK_FMT)
_U64 = struct.Struct("<Q")

_ZERO24 = b"\x00" * 24


def _arm_parent_death_signal() -> None:
    """Ask the Linux kernel to send SIGTERM if the parent Hub process dies unexpectedly."""
    if sys.platform != "linux":
        return
    try:
        pr_set_pdeathsig = 1
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(pr_set_pdeathsig, signal.SIGTERM, 0, 0, 0)
    except Exception:
        pass


def _attach_shm(name: str, expected_size: int) -> shared_memory.SharedMemory:
    clean = name.lstrip("/")
    shm = shared_memory.SharedMemory(name=clean, create=False)
    try:
        # Never unlink L0's SHM segment when this short-lived helper exits.
        resource_tracker.unregister(shm._name, "shared_memory")  # type: ignore[attr-defined]
    except Exception:
        pass
    if shm.size < expected_size:
        shm.close()
        raise RuntimeError(f"SHM '{clean}' size {shm.size} < expected {expected_size}")
    return shm


def _read_state(
    buf: memoryview,
    *,
    max_retries: int = 64,
    max_wait_s: float = 0.005,
) -> tuple[int, int, tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...], float, int, bool, bool, bool, int] | None:
    deadline = time.monotonic() + max_wait_s
    for attempt in range(max_retries):
        v1 = _U64.unpack_from(buf, 0)[0]
        if v1 == 0:
            return None
        if v1 & 1:
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.0 if attempt < 8 else 0.0002)
            continue
        _, ts_ns, seq = _SEQLOCK_HDR.unpack_from(buf, 0)
        raw = bytes(buf[_SEQLOCK_SIZE:_STATE_TOTAL_SIZE])
        v2 = _U64.unpack_from(buf, 0)[0]
        if v1 == v2:
            vals = _STATE_PACKER.unpack(raw)
            return (
                int(ts_ns),
                int(seq),
                vals[0:6],     # q_act
                vals[6:12],    # q_cmd
                vals[12:18],   # dq_act
                vals[18:24],   # tau_act
                float(vals[44]),  # gripper_deg
                int(vals[59]),    # active_mode
                bool(vals[60]),   # motors_enabled
                bool(vals[61]),   # m6_fault_latched
                bool(vals[62]),   # estop_latched
                int(vals[63]),    # safety_fault_epoch
            )
        if time.monotonic() >= deadline:
            return None
        if attempt >= 8:
            time.sleep(0.0002)
    return None


def _write_cmd(
    buf: memoryview,
    *,
    q_des: tuple[float, ...] | list[float],
    dq_des: tuple[float, ...] | list[float],
    gripper_deg: float,
    max_speed_rad_s: float,
    mode: int,
    hb_seq: int,
    ts_ns: int,
    lease_bytes: bytes,
) -> None:
    payload = _CMD_PACKER.pack(
        float(q_des[0]), float(q_des[1]), float(q_des[2]),
        float(q_des[3]), float(q_des[4]), float(q_des[5]),
        float(dq_des[0]), float(dq_des[1]), float(dq_des[2]),
        float(dq_des[3]), float(dq_des[4]), float(dq_des[5]),
        0.0, 0.0, 0.0,       # tcp_pos_des_m
        1.0, 0.0, 0.0, 0.0,  # tcp_quat_des_wxyz
        0.0, 0.0, 0.0,       # osc_force_des_n
        0.0, 0.0, 0.0,       # osc_stiffness_xyz
        float(gripper_deg),
        float(max_speed_rad_s),
        0.0, 0.0, 0.0,       # exempt_grasp_center_m
        0.0,                 # gripper_max_rate_deg_s
        int(mode),
        0,                   # cbf_enabled
        0,                   # has_exempt
        0,                   # deadman_pressed
        1,                   # armed
        int(hb_seq),
        0,                   # tactile_guard_enabled
        lease_bytes,
        _ZERO24,
    )
    ver = _U64.unpack_from(buf, 0)[0]
    if ver & 1:
        ver += 1
    _U64.pack_into(buf, 0, ver + 1)
    try:
        _SEQLOCK_HDR.pack_into(buf, 0, ver + 1, int(ts_ns), int(hb_seq))
        buf[_SEQLOCK_SIZE:_CMD_TOTAL_SIZE] = payload
    finally:
        _U64.pack_into(buf, 0, ver + 2)


def _read_fd_line(stdin_fd: int) -> bytes:
    """Read one newline-terminated line directly from the raw fd (no userspace over-buffering)."""
    chunks: list[bytes] = []
    while True:
        ch = os.read(stdin_fd, 1)
        if not ch:
            break
        chunks.append(ch)
        if ch == b"\n":
            break
    return b"".join(chunks)


def _check_stdin_event(stdin_fd: int) -> str:
    try:
        readable, _, _ = select.select([stdin_fd], [], [], 0.0)
        if not readable:
            return ""
        data = os.read(stdin_fd, 128)
        if not data:
            return "eof"
        low = data.lower()
        if (b"C" in data) or (b"c" in data) or (b"abort" in low):
            return "cancel"
        if (b"R" in data) or (b"r" in data) or (b"released" in low):
            return "release"
        return ""
    except OSError:
        return "eof"


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _gap_stats(gaps_ms: list[float]) -> tuple[float, float]:
    if not gaps_ms:
        return 0.0, 0.0
    s = sorted(gaps_ms)
    idx = min(len(s) - 1, int(len(s) * 0.99))
    return round(float(s[-1]), 3), round(float(s[idx]), 3)


def _save_recording_atomic(
    record_path: str,
    rec_t: list[float],
    rec_q: list[tuple[float, ...]],
    rec_dq: list[tuple[float, ...]],
    rec_tau: list[tuple[float, ...]],
) -> None:
    dest = Path(record_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), suffix=".npz")
    os.close(fd)
    try:
        np.savez(
            tmp_name,
            time=np.asarray(rec_t, dtype=np.float64),
            q=np.asarray(rec_q, dtype=np.float64),
            dq=np.asarray(rec_dq, dtype=np.float64),
            tau=np.asarray(rec_tau, dtype=np.float64),
        )
        os.replace(tmp_name, str(dest))
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def main() -> int:
    _arm_parent_death_signal()
    shm_state: shared_memory.SharedMemory | None = None
    shm_cmd: shared_memory.SharedMemory | None = None
    cancelled = False

    def _on_term(_signum: int, _frame: Any) -> None:
        nonlocal cancelled
        cancelled = True

    signal.signal(signal.SIGTERM, _on_term)

    try:
        stdin_fd = sys.stdin.fileno()
        init_line = _read_fd_line(stdin_fd)
        if not init_line:
            _emit({"ok": False, "steps": 0, "arrived": False, "error": "missing_init"})
            return 1
        cfg = json.loads(init_line.decode("utf-8"))
        robot_id = str(cfg["robot_id"])
        shm_prefix = str(cfg["shm_prefix"])
        waypoints_path = str(cfg["waypoints_path"])
        gripper_deg = float(cfg.get("gripper_deg", 285.2))
        mode = int(cfg["mode"])
        max_speed = float(cfg["max_speed_rad_s"])
        dt_s = float(cfg.get("dt_s", 0.02))
        send_vel_ff = bool(cfg.get("send_vel_ff", True))
        wait_for_arrival = bool(cfg.get("wait_for_arrival", True))
        arrival_tol_rad = float(cfg.get("arrival_tol_rad", 0.04))
        require_arrival = bool(cfg.get("require_arrival", True))
        check_gripper_arrival = bool(cfg.get("check_gripper_arrival", False))
        is_real = bool(cfg.get("is_real", False))
        record_path = str(cfg.get("record_path") or "")
        hold_until_released = bool(cfg.get("hold_until_released", False))

        waypoints = np.load(waypoints_path, allow_pickle=False).astype(np.float64, copy=False)
        if waypoints.ndim != 2 or waypoints.shape[1] < 6 or len(waypoints) == 0:
            _emit({"ok": False, "steps": 0, "arrived": False, "error": "invalid_waypoints"})
            return 1
        waypoints = np.ascontiguousarray(waypoints[:, :6], dtype=np.float64)

        shm_state = _attach_shm(f"{shm_prefix}_state_{robot_id}", _STATE_TOTAL_SIZE)
        shm_cmd = _attach_shm(f"{shm_prefix}_cmd_{robot_id}", _CMD_TOTAL_SIZE)
        state_buf = shm_state.buf
        cmd_buf = shm_cmd.buf

        gc.collect()
        gc.disable()

        # Phase 1 complete: ready BEFORE parent acquires the L0 motion lease.
        _emit({"ready": True})

        go_line = _read_fd_line(stdin_fd)
        if not go_line:
            _emit({"ok": False, "steps": 0, "arrived": False, "error": "aborted_before_go"})
            return 0
        go = json.loads(go_line.decode("utf-8"))
        if go.get("abort"):
            _emit({"ok": False, "steps": 0, "arrived": False, "error": "aborted_before_go"})
            return 0

        lease_id = str(go["lease_id"])
        lease_bytes = lease_id.encode("utf-8")[:32].ljust(32, b"\x00")
        hb_seq = int(go.get("start_hb_seq", 0))
        expected_epoch_raw = go.get("expected_safety_epoch")
        expected_epoch = int(expected_epoch_raw) if expected_epoch_raw is not None else None

        speed_cap = max(0.05, min(max_speed, 1.0))
        executed = 0
        arrived = False
        last_joint_err = float("inf")
        last_grip_err = float("inf")
        send_gaps_ms: list[float] = []
        last_send_ns = 0

        rec_enabled = bool(record_path)
        rec_t: list[float] = []
        rec_q: list[tuple[float, ...]] = []
        rec_dq: list[tuple[float, ...]] = []
        rec_tau: list[tuple[float, ...]] = []
        last_rec_ns = 0
        rec_t0_s: float | None = None

        def _maybe_record(st: tuple[Any, ...]) -> None:
            nonlocal last_rec_ns, rec_t0_s
            if not rec_enabled or executed < 1:
                return
            st_ts = st[0]
            if st_ts <= last_rec_ns:
                return
            if is_real:
                now_ns = time.monotonic_ns()
                if not st[8] or st[9] or st[10] or not (0 <= now_ns - st_ts <= 100_000_000):
                    return
            last_rec_ns = st_ts
            t_s = (st_ts * 1e-9) if is_real else time.monotonic()
            if rec_t0_s is None:
                rec_t0_s = t_s
            rec_t.append(t_s - rec_t0_s)
            rec_q.append(st[2])
            rec_dq.append(st[4])
            rec_tau.append(st[5])

        zeros6 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        def _send_hold_pkt(q_hold: list[float]) -> float:
            nonlocal hb_seq, last_send_ns
            hb_seq += 1
            ts_ns_h = time.monotonic_ns()
            _write_cmd(
                cmd_buf,
                q_des=q_hold,
                dq_des=zeros6,
                gripper_deg=gripper_deg,
                max_speed_rad_s=speed_cap,
                mode=mode,
                hb_seq=hb_seq,
                ts_ns=ts_ns_h,
                lease_bytes=lease_bytes,
            )
            if last_send_ns > 0:
                send_gaps_ms.append((ts_ns_h - last_send_ns) * 1e-6)
            last_send_ns = ts_ns_h
            return ts_ns_h * 1e-9

        def _hold_until_released(q_hold: list[float]) -> str:
            """Keep refreshing 50 Hz hold packets until parent releases the L0 lease."""
            sent_s_h = _send_hold_pkt(q_hold)
            next_hold = sent_s_h + dt_s
            hold_deadline = time.monotonic() + 5.0
            _emit({"holding": True, "steps": executed, "arrived": arrived, "last_hb_seq": hb_seq})
            while time.monotonic() < hold_deadline:
                if cancelled:
                    break
                ev = _check_stdin_event(stdin_fd)
                if ev in ("release", "eof"):
                    break
                st_h = _read_state(state_buf, max_retries=4, max_wait_s=0.0005)
                if st_h is not None:
                    if expected_epoch is not None and st_h[11] > 0 and st_h[11] != expected_epoch:
                        return "safety_epoch_changed"
                    if st_h[10] or st_h[9]:
                        return "estop_or_m6_latched"
                    if st_h[7] != mode:
                        break
                if time.monotonic() >= next_hold:
                    sent_s_h = _send_hold_pkt(q_hold)
                    next_hold = max(next_hold + dt_s, sent_s_h + 0.95 * dt_s)
                rem_h = next_hold - time.monotonic()
                if rem_h > 0.0005:
                    time.sleep(min(0.002, rem_h))
                else:
                    time.sleep(0.0)
            return ""

        def _finish_cancelled(q_hold: list[float], *, hold: bool) -> int:
            if hold and hold_until_released and executed >= 1:
                hold_err = _hold_until_released(q_hold)
                if hold_err:
                    return _finish(False, hold_err)
            return _finish(False, "cancelled")

        def _finish(ok: bool, err: str = "") -> int:
            # Never block on .npz disk I/O during failure/cancel paths, and on ok=True
            # only save after _hold_until_released() confirms L0 has released the lease.
            if ok and rec_enabled and rec_t:
                _save_recording_atomic(record_path, rec_t, rec_q, rec_dq, rec_tau)
            gap_max, gap_p99 = _gap_stats(send_gaps_ms)
            _emit({
                "ok": ok,
                "steps": executed,
                "arrived": arrived,
                "final_joint_err_rad": round(last_joint_err, 4) if math.isfinite(last_joint_err) else None,
                "final_gripper_err_deg": round(last_grip_err, 2) if math.isfinite(last_grip_err) else None,
                "error": err,
                "last_hb_seq": hb_seq,
                "send_gap_max_ms": gap_max,
                "send_gap_p99_ms": gap_p99,
                "recorded_samples": len(rec_t),
            })
            return 0

        if abs(dt_s - 0.02) > 1e-9:
            return _finish(False, "dynamic_period_invalid")

        st0 = _read_state(state_buf)
        if is_real and (
            st0 is None
            or not st0[8]
            or not (0 <= time.monotonic_ns() - st0[0] <= 100_000_000)
        ):
            return _finish(False, "missing_joint_state")

        if st0 is not None:
            q_prev = list(st0[2])
        else:
            q_prev = [float(v) for v in waypoints[0]]

        next_send = time.monotonic()
        n_wp = len(waypoints)

        for idx in range(n_wp):
            if cancelled:
                return _finish_cancelled(q_prev, hold=False)
            ev_loop = _check_stdin_event(stdin_fd)
            if ev_loop in ("cancel", "eof"):
                return _finish_cancelled(q_prev, hold=(ev_loop == "cancel"))
            q_row = waypoints[idx]
            q_arr = [float(q_row[0]), float(q_row[1]), float(q_row[2]),
                     float(q_row[3]), float(q_row[4]), float(q_row[5])]
            seg_disp = max(abs(q_arr[j] - q_prev[j]) for j in range(6))
            if idx == 0:
                if seg_disp > 0.06:
                    return _finish(False, "dynamic_start_mismatch")
                q_prev = q_arr
            elif seg_disp > speed_cap * dt_s + 1e-8:
                return _finish(False, "dynamic_speed_limit")

            st_chk = _read_state(state_buf)
            if st_chk is None:
                return _finish(False, "missing_joint_state")
            if expected_epoch is not None and st_chk[11] > 0 and st_chk[11] != expected_epoch:
                return _finish(False, "safety_epoch_changed")
            if st_chk[10] or st_chk[9]:
                return _finish(False, "estop_or_m6_latched")
            if executed >= 2 and st_chk[7] != mode:
                return _finish(False, "mode_changed")

            if send_vel_ff:
                inv_dt = 1.0 / dt_s
                dq_sub = [
                    max(-speed_cap, min(speed_cap, (q_arr[j] - q_prev[j]) * inv_dt))
                    for j in range(6)
                ]
            else:
                dq_sub = zeros6

            hb_seq += 1
            ts_ns = time.monotonic_ns()
            _write_cmd(
                cmd_buf,
                q_des=q_arr,
                dq_des=dq_sub,
                gripper_deg=gripper_deg,
                max_speed_rad_s=speed_cap,
                mode=mode,
                hb_seq=hb_seq,
                ts_ns=ts_ns,
                lease_bytes=lease_bytes,
            )
            if last_send_ns > 0:
                send_gaps_ms.append((ts_ns - last_send_ns) * 1e-6)
            last_send_ns = ts_ns
            executed += 1
            _maybe_record(st_chk)

            q_prev = q_arr
            sent_s = ts_ns * 1e-9
            next_send = max(next_send + dt_s, sent_s + 0.95 * dt_s)

            # Hybrid precision wait: sleep coarsely, spin/yield final 1.5 ms, record live SHM samples.
            while True:
                if cancelled:
                    return _finish_cancelled(q_prev, hold=False)
                ev_w = _check_stdin_event(stdin_fd)
                if ev_w in ("cancel", "eof"):
                    return _finish_cancelled(q_prev, hold=(ev_w == "cancel"))
                rem = next_send - time.monotonic()
                if rem <= 0.0:
                    break
                st_rec = _read_state(state_buf, max_retries=4, max_wait_s=0.0005)
                if st_rec is not None:
                    _maybe_record(st_rec)
                    if expected_epoch is not None and st_rec[11] > 0 and st_rec[11] != expected_epoch:
                        return _finish(False, "safety_epoch_changed")
                    if st_rec[10] or st_rec[9]:
                        return _finish(False, "estop_or_m6_latched")
                rem = next_send - time.monotonic()
                if rem > 0.0015:
                    time.sleep(min(0.004, rem - 0.0012))
                elif rem > 0.0:
                    time.sleep(0.0)

        last_q = q_prev
        if wait_for_arrival and not cancelled:
            wait_start = time.monotonic()
            base_wait_s = min(6.0, max(2.0, 2.5 / speed_cap))
            max_wait_s = base_wait_s
            initial_err: float | None = None
            best_err = float("inf")
            last_prog = wait_start

            while True:
                if cancelled:
                    return _finish_cancelled(last_q, hold=False)
                ev_a = _check_stdin_event(stdin_fd)
                if ev_a in ("cancel", "eof"):
                    return _finish_cancelled(last_q, hold=(ev_a == "cancel"))
                now_wait = time.monotonic()
                if now_wait >= wait_start + base_wait_s:
                    if now_wait >= wait_start + max_wait_s:
                        break
                    if (now_wait - last_prog) > 3.0:
                        break

                st = _read_state(state_buf)
                if st is None:
                    return _finish(False, "missing_joint_state")
                if expected_epoch is not None and st[11] > 0 and st[11] != expected_epoch:
                    return _finish(False, "safety_epoch_changed")
                if st[10] or st[9]:
                    return _finish(False, "estop_or_m6_latched")
                if executed >= 2 and st[7] != mode:
                    return _finish(False, "mode_changed")
                if is_real and (not st[8] or not (0 <= time.monotonic_ns() - st[0] <= 100_000_000)):
                    return _finish(False, "missing_joint_state")

                _maybe_record(st)
                last_joint_err = max(abs(st[2][j] - last_q[j]) for j in range(6))
                last_grip_err = abs(st[6] - gripper_deg)
                if initial_err is None:
                    initial_err = last_joint_err
                    max_wait_s = min(25.0, max(base_wait_s, initial_err / 0.025 + 4.0))
                    best_err = last_joint_err
                    last_prog = now_wait
                elif last_joint_err < best_err - 0.008:
                    best_err = last_joint_err
                    last_prog = now_wait

                cmd_err = max(abs(st[3][j] - last_q[j]) for j in range(6))
                max_dq = max(abs(st[4][j]) for j in range(6))
                settled = cmd_err <= 0.004 and max_dq < 0.30
                if settled and last_joint_err <= arrival_tol_rad and (not check_gripper_arrival or last_grip_err <= 4.0):
                    arrived = True
                    break

                sent_s = _send_hold_pkt(last_q)
                next_send = max(next_send + dt_s, sent_s + 0.95 * dt_s)
                while True:
                    if cancelled:
                        return _finish_cancelled(last_q, hold=False)
                    ev_a2 = _check_stdin_event(stdin_fd)
                    if ev_a2 in ("cancel", "eof"):
                        return _finish_cancelled(last_q, hold=(ev_a2 == "cancel"))
                    rem = next_send - time.monotonic()
                    if rem <= 0.0:
                        break
                    if rem > 0.0015:
                        time.sleep(min(0.004, rem - 0.0012))
                    else:
                        time.sleep(0.0)

        if wait_for_arrival and require_arrival and not arrived:
            if hold_until_released:
                hold_err = _hold_until_released(last_q)
                if hold_err:
                    return _finish(False, hold_err)
            return _finish(
                False,
                f"trajectory_not_arrived(joint_err={last_joint_err:.3f}rad,grip_err={last_grip_err:.1f}deg)",
            )
        if hold_until_released:
            hold_err = _hold_until_released(last_q)
            if hold_err:
                return _finish(False, hold_err)
        return _finish(True, "")
    except Exception as exc:
        _emit({"ok": False, "steps": 0, "arrived": False, "error": f"streamer_exception:{exc}"})
        return 1
    finally:
        if shm_cmd is not None:
            shm_cmd.close()
        if shm_state is not None:
            shm_state.close()


if __name__ == "__main__":
    raise SystemExit(main())
