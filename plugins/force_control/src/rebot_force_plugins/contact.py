"""Frame-bound tabletop selection, checked motion plans and feedback-driven contact skills."""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
import time
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from rebot_contracts import v13, ControlMode, ExecutionMode, RTCommandPacket
from rebot_contracts.env_guard import get_assets_root
from rebot_core import PluginResult
from rebot_core.dynamic_scene import frame_geometry
from rebot_core.field_release import field_ready
from rebot_core.se3_eskf import rotmat_to_quat
from rebot_grasp_plugins.ik_solver import ChainedPinocchioIK


class ContactSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    mode: Literal["saved", "region", "current", "taught", "point", "corners"] = "saved"
    region: tuple[float, float, float, float, float] | None = None
    speed_m_s: float = Field(0.035, ge=0.005, le=0.08)
    normal_force_n: float = Field(2, ge=1, le=8)
    cycles: int = Field(1, ge=1, le=5)
    tool_width_m: float = Field(0.045, ge=0.015, le=0.12)
    tool_offset_m: float = Field(0.055, ge=0.015, le=0.15)
    tool_mass_kg: float = Field(0.05, ge=0.001, le=0.5)
    half_extent_x_m: float = Field(0.04, ge=0.015, le=0.25)
    half_extent_y_m: float = Field(0.07, ge=0.015, le=0.25)
    direction: Literal["x", "y"] = "x"
    strategy: Literal["fragile", "standard", "heavy"] = "standard"
    resume_index: int = Field(0, ge=0, le=100)
    clearance_m: float = Field(0.0, ge=0, le=0.10)
    confirmed: bool = False

    def check_mode(self, task):
        allowed = {
            "patrol": {"saved", "region"},
            "wipe": {"saved", "region", "corners"},
            "place": {"saved", "current", "point", "taught"},
        }
        if self.mode not in allowed[task] or (
            self.mode in ("point", "region", "corners") and not self.region
        ):
            raise ValueError("请先确认当前任务的落点、示教视点或选区")
        if self.region and min(self.region[3:]) <= 0:
            raise ValueError("区域长宽必须大于零")


def select_surface(frame, uv, *, point=False):
    """Return a conservative axis-aligned rectangle inside the selected camera polygon."""
    _, depth, meta = frame
    K, T = frame_geometry(meta)
    if depth is None or len(uv) != 4 or not all(0 <= x <= 1 for x in uv):
        raise ValueError("请在实时深度画面内选区")
    h, w = depth.shape
    x1, y1, x2, y2 = np.rint(np.array(uv) * [w - 1, h - 1, w - 1, h - 1]).astype(int)
    if point:
        x1, y1, x2, y2 = max(0, x1 - 8), max(0, y1 - 8), min(w - 1, x1 + 8), min(h - 1, y1 + 8)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    if min(x2 - x1, y2 - y1) < 8:
        raise ValueError("选区太小")
    yy, xx = np.mgrid[y1:y2:2, x1:x2:2]
    z = depth[yy, xx]
    valid = np.isfinite(z) & (z > meta.depth_valid_min_m) & (z < meta.depth_valid_max_m)
    if valid.mean() < 0.85:
        raise ValueError("深度缺失过多，请避开反光、边缘或遮挡")
    rays = np.stack((xx[valid], yy[valid], np.ones(valid.sum())), axis=1) @ np.linalg.inv(K).T
    pts = (rays * z[valid, None]) @ T[:3, :3].T + T[:3, 3]
    floor = float(np.median(pts[:, 2]))
    if (
        np.mean(abs(pts[:, 2] - floor) > 0.009) > 0.05
        or np.count_nonzero(abs(pts[:, 2] - floor) > 0.018) >= 3
    ):
        raise ValueError("选区包含障碍物、台阶或斜面，请缩小到平整区域")
    corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]])
    rays = corners @ np.linalg.inv(K).T @ T[:3, :3].T
    if np.any(abs(rays[:, 2]) < 0.10):
        raise ValueError("相机过于倾斜")
    poly = (T[:3, 3] + rays * ((floor - T[2, 3]) / rays[:, 2])[:, None])[:, :2].astype("float32")
    center = poly.mean(axis=0)
    size = np.ptp(poly, axis=0) / 2
    for _ in range(40):
        if all(
            cv2.pointPolygonTest(poly, tuple(map(float, p)), False) >= 0
            for p in center + size * np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        ):
            return [*map(float, center), floor, *map(float, size)]
        size *= 0.93
    raise ValueError("无法确定安全内接区域")


def surface_below_tcp(ctx, tcp):
    from rebot_contracts.camera_binding import bound_handeye

    cam = next((c for c in ctx.profile.cameras if c.cam_id == "wrist_rgbd"), None)
    frame = ctx.bridge.read_camera("wrist_rgbd", max_age_s=0.2)
    st = _state(ctx)
    if (
        not cam
        or not frame
        or not bound_handeye(ctx.profile, cam)
        or ctx.profile.primary_robot().calibration_status.handeye_stale
        or abs(frame[2].monotonic_ns - st.monotonic_ns) > 100_000_000
        or max(map(abs, st.dq_act_rad_s)) > 0.03
    ):
        raise ValueError("需要静止、已标定的腕部深度画面")
    K, T = frame_geometry(frame[2])
    floor = ctx.profile.primary_robot().safety_shield.table_z_m
    point = T[:3, :3].T @ (np.array([*tcp[:2], floor]) - T[:3, 3])
    if point[2] <= 0 or frame[1] is None:
        raise ValueError("下方承托面不可见，请点选或示教")
    h, w = frame[1].shape
    uv = (K @ point)[:2] / point[2] / [w - 1, h - 1]
    selected = select_surface(frame, [*uv, *uv], point=True)
    if abs(selected[2] - floor) > 0.012 or np.linalg.norm(selected[:2] - tcp[:2]) > 0.01:
        raise ValueError("下方深度偏离已配置桌面，请点选或示教")
    return selected[2]


def raster(center, half, width, cycles, direction="x"):
    c = np.asarray(center, float)
    a, b = np.asarray(half, float) - width / 2 - 0.005
    if min(a, b) <= 0:
        raise ValueError("选区不足以容纳工具与边缘余量")
    if direction == "y":
        a, b = b, a
    n = int(np.ceil(2 * b / (width * 0.75))) + 1
    path = []
    for i, y in enumerate(np.linspace(-b, b, n)):
        for x in (-a, a) if i % 2 == 0 else (a, -a):
            path.append(c + ([x, y, 0] if direction == "x" else [y, x, 0]))
    return [p for i in range(cycles) for p in (path if i % 2 == 0 else path[::-1])]


def contact_jacobian(J, offset):
    # Contact lies below TCP in the base frame. Include the wrist moment arm.
    skew = np.array([[0, offset, 0], [-offset, 0, 0], [0, 0, 0]])
    return J[:3] - skew @ J[3:]


def estimate_force(J, torque):
    # Damped least squares in base axes. A side impact or a joint residual is not support.
    A = np.asarray(J[:3], float).T
    if not np.isfinite(A).all() or np.linalg.cond(A) > 60:
        raise ValueError("接近奇异姿态，无法可靠估计法向力")
    f = np.linalg.solve(A.T @ A + 1e-5 * np.eye(3), A.T @ torque)
    if not np.isfinite(f).all() or np.linalg.norm(A @ f - torque) > 0.65:
        raise ValueError("外力无法归因于工具接触")
    return f


def release_allowed(samples):
    return len(samples) >= 5 and all(
        0.6 <= fz <= 6 and lateral < 1.5 and abs(vz) < 0.008 and abs(dz) < 0.012
        for fz, lateral, vz, dz in samples[-5:]
    )


def _plan(ctx, task, args, ws, st, ik):
    cfg = ContactSettings.model_validate({k: v for k, v in args.items() if k in ContactSettings.model_fields})
    q = np.array(st.q_act_rad)
    p, R, _ = ik.dyn.fk_and_jacobian(q)
    rotation = rotmat_to_quat(R)
    down = [2**-0.5, 0, 2**-0.5, 0]
    way = []
    region = cfg.region
    cfg.check_mode(task)
    if task == "patrol":
        if cfg.mode == "region" and region:
            x, y, z, a, b = region
            # Overlapping views for a downward-facing wrist camera, checked individually below.
            nx, ny = [max(1, int(np.ceil(2 * v / 0.12))) for v in (a, b)]
            if nx * ny > 30:
                raise ValueError("巡检区域太大")
            for j in range(ny):
                for i in range(nx) if j % 2 == 0 else reversed(range(nx)):
                    way.append(
                        (
                            "inspect",
                            [
                                x - a + (2 * i + 1) * a / nx,
                                y - b + (2 * j + 1) * b / ny,
                                z + 0.23 + cfg.clearance_m,
                            ],
                            down,
                            None,
                        )
                    )
        elif args.get("waypoints_m") or args.get("goal_pos_m"):
            way = [("inspect", v, rotation, None) for v in args.get("waypoints_m") or [args["goal_pos_m"]]]
        else:
            for wp in ws.get("patrol_waypoints", []):
                joints = wp.get("q_rad")
                if joints is not None:
                    pos, rot, _ = ik.dyn.fk_and_jacobian(np.asarray(joints))
                    way.append(("inspect", pos, rotmat_to_quat(rot), joints))
                else:
                    way.append(("inspect", wp["pos_m"], [3**0.5 / 2, 0, 0.5, 0], None))
        way = way[cfg.resume_index :]
        if cfg.clearance_m and way:
            via = np.array(way[0][1], float)
            via[2] = max(p[2], via[2]) + cfg.clearance_m
            way.insert(0, ("approach", via, way[0][2], None))
    else:
        if task == "place":
            target = args.get("place_pos_m")
            if target is None:
                if cfg.mode == "point" and region:
                    target = [*region[:2], region[2] + cfg.tool_offset_m]
                elif cfg.mode == "taught" or (cfg.mode == "saved" and not args.get("use_current_xy", True)):
                    if not args.get("has_taught_spot"):
                        raise ValueError("缺少示教落点")
                    target = args["pos_m"]
                else:
                    if ctx.bridge.backend_name == "real" and "target_z_m" not in args:
                        surface = surface_below_tcp(ctx, p)
                        target = [*p[:2], surface + cfg.tool_offset_m]
                    else:
                        target = [*p[:2], args.get("target_z_m", args.get("pos_m", [0, 0, 0.04])[2])]
            stroke = [np.asarray(target, float)]
        else:
            if region and cfg.mode in ("region", "corners"):
                center = [*region[:2], region[2] + cfg.tool_offset_m]
                half = region[3:]
            else:
                center = args.get("center_m", [0.26, 0, 0.055])
                half = [args.get("half_extent_x_m", 0.05), args.get("half_extent_y_m", 0.07)]
            stroke = raster(center, half, cfg.tool_width_m, cfg.cycles, cfg.direction)
        hover = stroke[0] + [0, 0, 0.06]
        if (
            task == "place"
            and np.linalg.norm(hover[:2] - p[:2]) < 0.001
            and p[2] > hover[2]
            and ctx.bridge.backend_name != "mock"
        ):
            hover = p
        if not -0.001 <= hover[2] - stroke[0][2] <= 0.12:
            raise ValueError("接触搜索距离异常，请重新靠近")
        quat = down if task == "wipe" or ctx.bridge.backend_name == "mock" else rotation
        way = [("approach", hover, quat, None), ("search", stroke[0] - [0, 0, 0.008], quat, None)]
        if task == "wipe":
            way.extend(("wipe", v, quat, None) for v in stroke)
        way.append(("lift", stroke[-1] + [0, 0, 0.06], quat, None))
    if not way:
        raise ValueError("请先设置可用视点或区域")
    path = []
    sh = ctx.profile.primary_robot().safety_shield
    for phase, goal, quat, joints in way:
        goal = np.asarray(goal, float)
        if (
            not np.isfinite(goal).all()
            or np.any(goal < sh.workspace_min_m)
            or np.any(goal > sh.workspace_max_m)
            or np.linalg.norm(goal) > sh.workspace_max_radius_m
            or goal[2] < sh.table_z_m + sh.table_clearance_m
        ):
            raise ValueError(f"{phase} 超出工作空间")
        # Approach and taught joints are executed in joint space. Densify contact lines in Cartesian space.
        n = 1 if phase in ("approach", "inspect") else max(1, int(np.ceil(np.linalg.norm(goal - p) / 0.01)))
        for v in np.linspace(p, goal, n + 1)[1:]:
            if joints is not None:
                sol = np.asarray(joints, float)
                ok = sol.shape == (6,) and np.all(sol >= ik.q_min) and np.all(sol <= ik.q_max)
            else:
                ok, sol, _ = ik.solve(
                    v, quat, q_seed=q if path else ik.q_home, pos_tol_m=0.002, rot_tol_rad=0.045
                )
            if not ok or not ik.segment_clear(q, sol):
                raise ValueError(f"{phase} 第 {len(path) + 1} 段不可达或自碰撞 {ik.last_collision}")
            path.append((phase, v, sol, quat))
            q = sol
        p = goal
    return cfg, path


def _state(ctx):
    st = ctx.bridge.read_joint_state()
    if ctx.cancel_event.is_set() or st is None or st.estop_latched or st.m6_fault_latched:
        raise ValueError("任务取消或关节反馈异常")
    if ctx.bridge.backend_name == "real" and (
        not st.motors_enabled or not 0 <= time.monotonic_ns() - st.monotonic_ns < 100_000_000
    ):
        raise ValueError("缺少有效使能反馈")
    return st


def _touch(ctx):
    t = ctx.bridge.read_tactile()
    if (
        not t
        or not t.sensor_ok
        or t.slip_detected
        or not 0 <= time.monotonic_ns() - t.monotonic_ns < 150_000_000
        or (ctx.bridge.backend_name == "real" and not t.v13_verified)
    ):
        raise ValueError("触觉异常或工具滑移")
    return t


def _report(ctx, data):
    ctx.belief.contact_progress = dict(data)


def _execute_contact(ctx, task, cfg, path, ik, data, args):
    bridge = ctx.bridge
    ee = ctx.profile.primary_robot().end_effector

    def grasped():
        t = _touch(ctx)
        if min(t.left_force_adc, t.right_force_adc) <= 0:
            raise ValueError("未检测到双指稳定夹持")
        if bridge.backend_name == "real":
            guard = bridge.get_tactile_guard_status() if hasattr(bridge, "get_tactile_guard_status") else {}
            if guard.get("session_id"):
                if (
                    guard.get("phase") != "HOLDING"
                    or not v13.ready(t)
                    or min(t.left_force_adc, t.right_force_adc) < v13.LEVELS["L1_ultra_fragile"]["touch"]
                ):
                    raise ValueError("未检测到双指稳定夹持（无级力控）")
            else:
                vg_snap = ctx.vision_config_store.snapshot() if getattr(ctx, "vision_config_store", None) else {}
                active_tier = str(args.get("force_tier") or guard.get("active_tier") or v13.resolve_force(args, vg_snap))
                if active_tier == "auto" or active_tier not in v13.LEVELS:
                    active_tier = "L1_ultra_fragile" if active_tier == "auto" else "L4_standard"
                if not v13.safe_contact(t, active_tier):
                    raise ValueError(f"未检测到双指稳定夹持（档位={active_tier}）")

    grasped()
    _, hover, q, quat = path[0]
    st = _state(ctx)
    result = bridge.stream_joint_trajectory(
        [q.tolist()],
        gripper_deg=st.gripper_deg,
        holder="contact_approach",
        mode=ControlMode.TRAJ_TRACK,
        cbf_enabled=True,
        tactile_guard_enabled=True,
        require_arrival=True,
        require_settled=True,
        arrival_tol_rad=0.018,
        max_speed_rad_s=0.18,
        dt_s=0.02,
        dry_run=False,
        cancel_event=ctx.cancel_event,
    )
    if not result.get("ok") or not result.get("arrived", False):
        raise ValueError("未到达接触搜索起点")
    bias = []
    for _ in range(15):
        grasped()
        st = _state(ctx)
        if max(map(abs, st.dq_act_rad_s)) > 0.08:
            raise ValueError("起点未静止")
        bias.append(st.tau_ext_gmo_nm)
        time.sleep(0.01)
    bias = np.median(bias, axis=0)
    _, _, J0 = ik.dyn.fk_and_jacobian(np.asarray(st.q_act_rad))
    weight = np.array([0.0, 0.0, -9.80665 * cfg.tool_mass_kg])
    bias -= contact_jacobian(J0, cfg.tool_offset_m).T @ weight
    samples = []
    deadline = time.monotonic() + 120
    last_seq = -1
    pos = np.asarray(st.tcp_pos_m)
    contact_z = None
    ff = 0.0
    released = False
    target_force = cfg.normal_force_n
    search_z = next(v[2] for phase, v, *_ in reversed(path) if phase == "search") + 0.008
    search_start = time.monotonic()
    if not -0.01 <= hover[2] - search_z <= 0.12:
        raise ValueError("接触搜索距离异常，请重新靠近")

    def tick(goal, pressure=0.0):
        nonlocal last_seq
        st = _state(ctx)
        if time.monotonic() > deadline or last_seq == st.seq:
            raise ValueError("接触任务超时或反馈停滞")
        last_seq = st.seq
        if not released:
            grasped()
        _, R, J = ik.dyn.fk_and_jacobian(np.asarray(st.q_act_rad))
        if abs(rotmat_to_quat(R) @ np.asarray(quat)) < 0.996:
            raise ValueError("工具姿态偏差过大")
        A = contact_jacobian(J, cfg.tool_offset_m)
        residual = np.asarray(st.tau_ext_gmo_nm) - bias
        if not released:
            residual -= A.T @ weight
        f = estimate_force(A, residual)
        actual = np.asarray(st.tcp_pos_m)
        if (
            np.linalg.norm(residual) > float(args.get("contact_torque_nm", 2.2))
            or np.linalg.norm(f[:2]) > 2.5
            or abs(f[2]) > max(6, target_force + 2)
            or np.linalg.norm(actual - goal) > 0.025
        ):
            raise ValueError("侧碰、超力或跟随误差过大")
        bridge.send_rt_command(
            RTCommandPacket(
                robot_id=bridge.robot_id,
                lease_id=lease.lease_id,
                mode=ControlMode.GMO_OSC,
                armed=True,
                tcp_pos_des_m=goal,
                tcp_quat_des_wxyz=quat,
                q_des_rad=st.q_act_rad,
                gripper_deg=ee.open_deg if released else st.gripper_deg,
                osc_stiffness_xyz=(180, 180, float(args.get("stiffness_z", 80))),
                osc_force_des_n=(0, 0, -pressure),
                max_speed_rad_s=0.20,
                tactile_guard_enabled=not released,
                cbf_enabled=True,
            )
        )
        data.update(
            grip_state="释放中" if released else "夹持",
            descent_m=round(float(hover[2] - actual[2]), 4),
            estimated_force_n=round(float(f[2]), 3),
            force_trace=(data.get("force_trace", []) + [round(float(f[2]), 2)])[-100:],
        )
        _report(ctx, data)
        time.sleep(0.02)
        return actual, f, float(J[2] @ st.dq_act_rad_s)

    lease = bridge.acquire_motion_lease("contact_" + task, ControlMode.GMO_OSC)
    unloading = False
    try:
        for index, (phase, v, _, _) in enumerate(path[1:], 1):
            if phase == "search" and contact_z is not None:
                continue
            data.update(phase=phase, progress=index / len(path))
            goal = v.copy()
            if phase == "wipe":
                if contact_z is None:
                    raise ValueError("未接触，禁止擦拭")
                goal[2] = contact_z
            if phase == "lift" and not unloading:
                unloading = True
                if contact_z is None:
                    raise ValueError("未确认承托，保持夹持")
                for value in np.linspace(ff, 0, 12):
                    tick(pos, float(value))
                if task == "place":
                    for _ in range(6):
                        actual, f, vz = tick(pos)
                        samples.append((f[2], np.linalg.norm(f[:2]), vz, actual[2] - search_z))
                    if not release_allowed(samples) or not bridge.gripper_force_release().get("ok"):
                        raise ValueError("承托不稳定或退出保压失败")
                    released = True
                    confirmations = 0
                    last_pair = None
                    for _ in range(100):
                        tick(pos)
                        t = _touch(ctx)
                        if t.seq != last_pair:
                            last_pair = t.seq
                            open_ok = (
                                abs(_state(ctx).gripper_deg - ee.open_deg) < 3 and t.total_force_adc < 50
                            )
                            confirmations = confirmations + 1 if open_ok else 0
                        if confirmations >= 3:
                            break
                    else:
                        raise ValueError("未确认释放")
                    ctx.belief.set_held_object(None)
                    data.update(released=True, grip_state="已释放")
                ff = 0.0
            if phase == "lift" and goal[2] <= pos[2]:
                continue
            speed = min(cfg.speed_m_s, 0.012 if phase == "search" else 0.05)
            if task == "place":
                speed = min(speed, {"fragile": 0.006, "standard": 0.012, "heavy": 0.009}[cfg.strategy])
            count = max(1, int(np.ceil(np.linalg.norm(goal - pos) / (0.02 * speed))))
            for point in np.linspace(pos, goal, count + 1)[1:]:
                if phase == "search" and (time.monotonic() - search_start > 24 or hover[2] - point[2] > 0.13):
                    raise ValueError("承托搜索超限，保持夹持")
                actual, f, vz = tick(point, ff)
                pos = point
                if phase == "search":
                    samples.append((f[2], np.linalg.norm(f[:2]), vz, actual[2] - search_z))
                    if release_allowed(samples):
                        contact_z = float(actual[2])
                        data.update(contact_detected=True, contact_z_m=contact_z)
                        if task == "wipe":
                            for _ in range(100):
                                _, force, _ = tick(pos, ff)
                                ff = float(
                                    np.clip(
                                        ff + np.clip(0.15 * (target_force - force[2]), -0.1, 0.1),
                                        0,
                                        target_force + 1,
                                    )
                                )
                                if abs(force[2] - target_force) < 0.4:
                                    break
                            else:
                                raise ValueError("未能建立稳定接触压力")
                        break
                elif phase == "wipe":
                    ff = float(
                        np.clip(ff + np.clip(0.15 * (target_force - f[2]), -0.1, 0.1), 0, target_force + 1)
                    )
                    if f[2] < 0.2 and ff > 1.0:
                        raise ValueError("擦拭失去接触")
        if np.linalg.norm(np.asarray(_state(ctx).tcp_pos_m) - pos) > 0.012:
            raise ValueError("抬升未到位")
        data.update(released=released, cycles_completed=cfg.cycles if task == "wipe" else 0)
    finally:
        bridge.release_motion_lease(lease.lease_id)


def run(ctx, task, params):
    ws = ctx.skill_config_store.snapshot() if ctx.skill_config_store else {}
    args = {
        **ws.get({"place": "place_spot", "wipe": "wipe_patch"}.get(task, ""), {}),
        **ws.get("contact_tasks", {}).get(task, {}),
        **params,
    }
    data = dict(task=task, phase="preflight", contact_detected=False, progress=0, waypoints_visited=0)
    try:
        st = ctx.bridge.read_joint_state()
        if st is None:
            raise ValueError("无关节起点")
        ik = ChainedPinocchioIK(ctx.profile)
        cfg, path = _plan(ctx, task, args, ws, st, ik)
        shadow = [list(st.q_act_rad)] + [q.tolist() for _, _, q, _ in path]
        tcp = [list(st.tcp_pos_m)] + [v.tolist() for _, v, _, _ in path]
        data.update(normal_force_n=cfg.normal_force_n, steps=len(path), tcp=tcp)
        dry = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
        real = ctx.bridge.backend_name == "real"
        if dry:
            ctx.belief.set_shadow_trajectory(shadow, tcp)
            data.update(phase="preview", dry_run=True)
        else:
            if real:
                if ctx.execution_mode not in (ExecutionMode.REAL_STEP, ExecutionMode.REAL_AUTO):
                    raise ValueError("真机只能通过真机审批执行")
                if not field_ready(ctx.profile, task) or ctx.bridge.mock_sensors:
                    raise ValueError("未完成当前装配现场验收，仅允许预演")
                if not cfg.confirmed or not ctx.bridge.get_safety_status().motors_enabled:
                    raise ValueError("请确认实际点位、工具和工作区净空")
                if (
                    task == "patrol"
                    and cfg.mode != "region"
                    and any(not w.get("q_rad") for w in ws.get("patrol_waypoints", []))
                ):
                    raise ValueError("请使用已示教视点或框选区域")
                if task == "wipe" and cfg.mode == "saved" and not args.get("has_taught_center"):
                    raise ValueError("请示教擦拭中心或框选区域")
                if np.max(np.abs(np.array(_state(ctx).q_act_rad) - st.q_act_rad)) > 0.02:
                    raise ValueError("起点已变化")
            with monitor_environment(ctx, cfg, data):
                if task == "patrol":
                    _patrol(
                        ctx,
                        cfg,
                        path,
                        data,
                        float(args.get("collision_torque_nm", ws.get("patrol_collision_torque_nm", 2.8))),
                    )
                else:
                    _execute_contact(ctx, task, cfg, path, ik, data, args)
            if ctx.cancel_event.is_set():
                raise ValueError("操作取消")
            data.update(phase="done", progress=1.0)
        _report(ctx, data)
        return PluginResult(
            ok=True,
            summary="预演完成，请确认实体净空" if dry else "已完成",
            data=data,
            shadow_trajectory=shadow,
            shadow_tcp_path=tcp,
        )
    except Exception as exc:
        reason = data.get("guard_error") or str(exc)
        data.update(phase="stopped", reason=reason)
        _report(ctx, data)
        return PluginResult(ok=False, error=reason, summary="已停止，" + reason, data=data)
    finally:
        if data.get("report"):
            from pathlib import Path

            try:
                Path(data["report"]).write_text(
                    json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8"
                )
            except OSError:
                data["report_error"] = "报告写入失败"


def _patrol(ctx, cfg, path, data, threshold):
    from rebot_perception_plugins.detector_3d import detect_scene_objects, update_obstacle_field

    if not np.isfinite(threshold) or not 1.2 <= threshold <= 6:
        raise ValueError("巡检阈值超出范围")
    root = get_assets_root() / "recordings" / "inspection" / str(time.time_ns())
    root.mkdir(parents=True)
    data.update(report=str(root / "report.json"), views=[], phase="巡检")
    bridge = ctx.bridge
    for i, (phase, _, q, _) in enumerate(path):
        _report(ctx, data)
        st = _state(ctx)
        if not detect_scene_objects(ctx, {"cam_id": "wrist_rgbd"}).ok:
            raise ValueError("巡检场景检测失败")
        if not update_obstacle_field(ctx, {"cam_id": "wrist_rgbd"}).ok:
            raise ValueError("无法建立障碍物地图")
        start = np.asarray(st.q_act_rad)
        cap = min(0.25, cfg.speed_m_s / 0.35)
        knots = np.linspace(start, q, max(2, int(np.ceil(max(abs(q - start)) / (cap * 0.02))) + 1))

        def probe(*_):
            try:
                js = _state(ctx)
            except ValueError as exc:
                data.update(guard_error=str(exc))
                ctx.cancel_event.set()
                return
            torque = float(np.linalg.norm(js.tau_ext_gmo_nm))
            if not np.isfinite(torque) or torque >= threshold:
                data.update(
                    contact_detected=True,
                    impact_pos_m=list(js.tcp_pos_m),
                    resume_index=cfg.resume_index + data["waypoints_visited"],
                    suggested_clearance_m=0.04,
                )
                ctx.cancel_event.set()

        try:
            probe()
            if ctx.cancel_event.is_set():
                raise ValueError("巡检开始前检测到碰撞或取消")
            res = bridge.stream_joint_trajectory(
                knots.tolist(),
                gripper_deg=st.gripper_deg,
                holder="contact_patrol",
                mode=ControlMode.TRAJ_TRACK,
                max_speed_rad_s=cap,
                cbf_enabled=True,
                tactile_guard_enabled=True,
                require_arrival=True,
                require_settled=True,
                cancel_event=ctx.cancel_event,
                on_progress=probe,
            )
            probe()
            if (
                ctx.cancel_event.is_set()
                or data["contact_detected"]
                or not res.get("ok")
                or not res.get("arrived")
            ):
                raise ValueError("巡检中断，请检查现场后预演绕行")
            if max(abs(np.asarray(_state(ctx).q_act_rad) - q)) > 0.025:
                raise ValueError("巡检视点偏差超限")
            if phase != "inspect":
                continue
            now = time.monotonic_ns()
            frame = None
            for _ in range(15):
                frame = bridge.read_camera("wrist_rgbd", max_age_s=0.2)
                if frame and frame[2].monotonic_ns >= now:
                    break
                time.sleep(0.02)
            else:
                raise ValueError("未获取到位后相机帧")
            result = detect_scene_objects(ctx, {"cam_id": "wrist_rgbd", "_capture": frame})
            if not result.ok:
                raise ValueError(result.summary)
            name = f"view-{i + 1}.jpg"
            if not cv2.imwrite(str(root / name), cv2.cvtColor(frame[0], cv2.COLOR_RGB2BGR)):
                raise ValueError("保存照片失败")
            data["views"].append(
                dict(
                    image=name,
                    seq=frame[2].seq,
                    q_rad=list(_state(ctx).q_act_rad),
                    objects=[ob.model_dump(mode="json") for ob in ctx.belief.detected_objects],
                )
            )
            data.update(waypoints_visited=len(data["views"]), progress=(i + 1) / len(path))
        finally:
            (root / "report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


@contextmanager
def monitor_environment(ctx, cfg, data):
    """Guard the full arm on RGB-D updates, publishing nearest obstacles to L0."""
    if ctx.bridge.backend_name != "real":
        yield
        return
    from rebot_contracts import ObstacleField, ObstacleSphere
    from rebot_contracts.camera_binding import bound_handeye
    from rebot_core.dynamic_scene import DynamicSettings, scene_config
    from rebot_core.dynamic_cbf.avoidance import ObstacleAvoidanceModule

    robot = ctx.profile.primary_robot()
    cam = next((c for c in ctx.profile.cameras if c.cam_id == "wrist_rgbd"), None)
    if not cam or robot.calibration_status.handeye_stale or not bound_handeye(ctx.profile, cam):
        raise ValueError("需要当前装配的有效腕部手眼标定")
    conf, kin = scene_config(robot, DynamicSettings(), "")
    guard = ObstacleAvoidanceModule.from_config(conf, kin)
    done = threading.Event()
    seq = None

    def scan():
        nonlocal seq
        frame = ctx.bridge.read_camera(cam.cam_id, max_age_s=0.2)
        st = _state(ctx)
        if not frame or frame[1] is None or abs(frame[2].monotonic_ns - st.monotonic_ns) > 100_000_000:
            raise ValueError("缺少同步环境深度")
        rgb, depth, meta = frame
        if seq == meta.seq:
            return
        seq = meta.seq
        K, T = frame_geometry(meta)
        valid = np.isfinite(depth) & (depth > meta.depth_valid_min_m) & (depth < meta.depth_valid_max_m)
        if valid.mean() < 0.25:
            raise ValueError("环境深度无效")
        mm = (np.where(valid, depth, 0) * 1000).astype(np.uint16)
        q = np.asarray(st.q_act_rad) + robot.joint_offset_rad
        obs = guard.update_from_depth(
            mm,
            K,
            T,
            q,
            meta.monotonic_ns * 1e-9,
            color_bgr=cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            T_ee=kin.get_ee_pose(q),
            check_rgb_motion=True,
        )
        if obs.near_lens_occluded or not obs.obs_query:
            raise ValueError("环境遮挡或多连杆避障不可用")
        dq = np.array(st.dq_act_rad_s)
        res = guard.filter_velocity(q, dq, max_vel_rad_s=0.25)
        data.update(
            obstacle_distance_m=float(obs.min_clearance_m) if np.isfinite(obs.min_clearance_m) else None,
            control_quality="constrained" if res.cbf_active else "nominal",
        )
        if (
            not res.solver_ok
            or max(res.slack_obs, res.slack_table) > 0.001
            or not np.isfinite(res.dq_safe).all()
            or max(abs(res.dq_safe - dq)) > 0.025
            or obs.min_clearance_m < 0.01
        ):
            raise ValueError("多连杆避障约束触发，需重新检查路线")
        field = ctx.belief.obstacles
        spheres = [s for s in field.spheres if s.label != "contact_depth"]
        for near in obs.obs_query.per_cp_obstacles.values():
            if near:
                o = min(near, key=lambda p: p.surface_clearance)
                spheres.append(
                    ObstacleSphere(
                        center_m=o.obstacle_point,
                        radius_m=max(0.005, o.obs_radius),
                        velocity_m_s=o.obstacle_vel,
                        label="contact_depth",
                        is_dynamic=True,
                    )
                )
        if not done.is_set():
            ctx.bridge.write_obstacles(
                ObstacleField(
                    spheres=spheres,
                    boxes=field.boxes,
                    table_z_m=robot.safety_shield.table_z_m,
                    seq=field.seq + 1,
                    monotonic_ns=meta.monotonic_ns,
                )
            )

    def loop():
        try:
            while not done.wait(0.03):
                scan()
        except Exception as exc:
            if not done.is_set():
                data["guard_error"] = str(exc)
                ctx.cancel_event.set()

    scan()
    worker = threading.Thread(target=loop, name="contact-rgbd-guard", daemon=True)
    worker.start()
    try:
        yield
    finally:
        done.set()
        worker.join(timeout=0.5)
        field = ctx.belief.obstacles
        if any(s.label == "contact_depth" for s in field.spheres):
            ctx.bridge.write_obstacles(
                field.model_copy(
                    update={
                        "seq": field.seq + 1,
                        "spheres": [s for s in field.spheres if s.label != "contact_depth"],
                    }
                )
            )
