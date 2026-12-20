"""Measure protected, stationary simulated control steps. No CAN, IPC or servo threads."""
import time
import numpy as np

from rebot_contracts import ControlMode, get_hub_root, load_profile
from rebot_rt_daemon.backends.mock import MockArmBackend
from rebot_rt_daemon.backends.mujoco import MuJoCoArmBackend
from rebot_rt_daemon.daemon import ReBotRTDaemon


def measure(kind):
    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    rt = ReBotRTDaemon(profile, backend_override=kind, enable_keyboard_evdev=False)
    if type(rt.backend) not in (MockArmBackend, MuJoCoArmBackend):
        raise RuntimeError("Only offline simulation is allowed")
    rt.backend.connect()
    try:
        rt.enable_motors()
        lease = rt.acquire_lease("auto_gravity_sysid", ControlMode.TRAJ_TRACK)
        samples = []
        for i in range(3200):
            # Emulate a local source at rest without a shared memory transport.
            rt._last_cmd_rx_mono = time.monotonic()
            begin = time.perf_counter_ns()
            rt._control_step(.005)
            elapsed = (time.perf_counter_ns() - begin) / 1e6
            if (not rt._guarded or rt._wall_status[2] is None or rt._estop_latched
                    or rt._lease.lease_id != lease.lease_id or rt.supervisor.latched):
                raise RuntimeError((i, rt._wall_status, rt._mode))
            if i >= 200:
                samples.append(elapsed)
        print(kind, "ms p50/p95/p99/max", np.round(np.percentile(samples, [50,95,99,100]), 3),
              ">= 5 ms", sum(v >= 5 for v in samples), "/", len(samples), flush=True)
    finally:
        rt.backend.disable(force=True)
        rt.stop()


if __name__ == "__main__":
    for backend in ("mock", "mujoco"):
        measure(backend)
