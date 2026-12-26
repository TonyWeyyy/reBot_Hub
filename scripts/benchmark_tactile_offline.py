"""Exercise a private mock AUTO controller with concurrent tactile SHM and Unix status RPC."""

import gc
import tempfile
import threading
import time
from pathlib import Path
from uuid import uuid4
import numpy as np

from rebot_contracts import ControlMode, RTCommandPacket, TactileFrame, get_hub_root, load_profile, v13
from rebot_contracts.shm import ShmCommandChannel, ShmTactileChannel
from rebot_rt_daemon.backends.mock import MockArmBackend
from rebot_rt_daemon.daemon import RTDaemonClient, ReBotRTDaemon


def benchmark(directory, steps=3000):
    prefix = "bench_" + uuid4().hex
    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    rt = ReBotRTDaemon(
        profile,
        backend_override="mock",
        enable_keyboard_evdev=False,
        socket_path=directory / "bench.sock",
        shm_prefix=prefix,
    )
    if type(rt.backend) is not MockArmBackend:
        raise RuntimeError("simulation only")
    rt.backend.connect()
    rt.shm_cmd = ShmCommandChannel(rt.robot_id, create=True, prefix=prefix + "_cmd")
    rt.shm_tactile = ShmTactileChannel(rt.robot_id, create=True, prefix=prefix + "_tac")
    stop = threading.Event()
    threads = []
    rpc = []

    def publish():
        i = 0
        while not stop.is_set():
            i += 1
            total = 200 + min(i, 20) * 10 if i < 20 else 550 + 2 * (i // 2 % 2)
            matrix = [[total / 64] * 8 for _ in range(4)]
            rt.shm_tactile.write(
                TactileFrame(
                    seq=i,
                    v13_verified=True,
                    calibration_tag=v13.TAG,
                    left_4x8=matrix,
                    right_4x8=matrix,
                    left_force_adc=total / 2,
                    right_force_adc=total / 2,
                    total_force_adc=total,
                    peak_cell_adc=total / 64,
                    raw_changed=i % 2 == 0,
                )
            )
            stop.wait(0.01)

    def read():
        client = RTDaemonClient(rt.socket_path)
        while not stop.wait(0.05):
            rpc.append(client.call(dict(op="get_tactile_guard_status"))["phase"])

    try:
        # Match ReBotRTDaemon.start() GC thresholds in this standalone simulation.
        rt._saved_gc_threshold = gc.get_threshold()
        gc.collect()
        gc.set_threshold(50000, 50, 50)
        rt.backend.q = np.array(rt.robot_cfg.home_joints_rad)
        rt.backend.gripper_deg = rt._gripper_cmd_deg = 120.0
        rt.enable_motors()
        rt.tactile_guard.require_verified = True
        lease = rt.acquire_lease("grasp_pick_close", ControlMode.TRAJ_TRACK)
        rt._bind_rpc_socket()
        for work in (publish, rt._rpc_loop, read):
            thread = threading.Thread(target=work, daemon=True)
            thread.start()
            threads.append(thread)
        time.sleep(0.025)
        result = rt.set_tactile_config(begin=True, calibration_version=v13.VERSION, lease_id=lease.lease_id)
        if not result.get("session_id"):
            raise RuntimeError(result)
        samples = []
        started = time.monotonic()
        for i in range(steps + 200):
            rt.shm_cmd.write(
                RTCommandPacket(
                    robot_id=rt.robot_id,
                    lease_id=lease.lease_id,
                    mode=ControlMode.TRAJ_TRACK,
                    q_des_rad=list(rt.robot_cfg.home_joints_rad),
                    gripper_deg=0.0,
                    armed=True,
                    tactile_guard_enabled=True,
                    tactile_force_tier="auto",
                    heartbeat_seq=i + 1,
                )
            )
            begin = time.perf_counter_ns()
            with rt._model_lock:
                rt._control_step(0.005)
            elapsed = (time.perf_counter_ns() - begin) * 1e-6
            if i >= 200:
                if rt._estop_latched or rt.get_tactile_guard_status()["phase"] != "HOLDING":
                    raise RuntimeError(rt.get_tactile_guard_status())
                samples.append(elapsed)
            time.sleep(max(0.0, started + (i + 1) * 0.005 - time.monotonic()))
        print(
            "AUTO ms p50/p95/p99/max",
            np.round(np.percentile(samples, [50, 95, 99, 100]), 3),
            ">=5 ms",
            sum(x >= 5 for x in samples),
            "/",
            steps,
            "RPC",
            len(rpc),
        )
        if len(rpc) < steps / 20 or "HOLDING" not in rpc or max(samples) >= 5:
            raise RuntimeError("control or status deadline missed")
    finally:
        stop.set()
        rt._stop_evt.set()
        for thread in threads:
            thread.join(1)
        rt.backend.disable(force=True)
        for ch in (rt.shm_tactile, rt.shm_cmd):
            ch.close()
            ch.unlink()
        rt.shm_tactile = rt.shm_cmd = None
        rt.stop()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        benchmark(Path(temp))
