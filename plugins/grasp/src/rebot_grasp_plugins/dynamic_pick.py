"""Dynamic interception through Hub leases only. Planning never writes an RT command."""

from __future__ import annotations

import time
from threading import Thread

import numpy as np
from rebot_contracts import v13, ControlMode, ExecutionMode, RTCommandPacket
from rebot_core import PluginResult
from rebot_core.dynamic_scene import DynamicSettings
from rebot_core.field_release import field_ready
from rebot_core.se3_eskf import rotmat_to_quat
from .ik_solver import ChainedPinocchioIK


def configured(store, overrides=None):
    ws = store.snapshot()
    raw = {**ws.get("dynamic_grasp", {}), **(overrides or {})}
    mode = raw.pop("force_control_mode",None)
    if mode or raw.get("force_tier", "inherit") == "inherit":
        prefs = getattr(store, "force_preferences", dict)()
        choice = {"force_control_mode":mode}
        if mode and (overrides or {}).get("force_tier") not in ("inherit",None):
            choice["force_tier"] = overrides["force_tier"]
        tier = v13.resolve_force(choice,prefs)
        raw["force_tier"] = "L4_standard" if tier in ("L5_heavy", "L6_firm") else tier
    opts = DynamicSettings(**raw)
    if opts.placement == "taught":
        if not ws["place_spot"].get("has_taught_spot"):
            raise ValueError("请先示教放置点")
        opts.place_xyz = tuple(ws["place_spot"]["pos_m"])
    if opts.placement == "container":
        if (not opts.container.strip() and not opts.container_uv) or (
            opts.container.strip() and opts.container.strip() == opts.target.strip()
        ):
            raise ValueError("请指定与目标不同的容器")
        if opts.backend in ("aruco", "icp", "pca_icp"):
            raise ValueError("视觉容器需要 YOLOE 或 FoundationPose，请切换追踪方式或使用固定落点")
    elif opts.place_xyz is None:
        raise ValueError("请设置放置坐标")
    if (
        opts.backend in ("auto", "yoloe_icp", "foundationpose")
        and not opts.target.strip()
        and not opts.target_uv
    ):
        raise ValueError("请先指定目标物体")
    return opts


def scene_snapshot(sess):
    scene = sess._scene
    if (
        not sess._dynamic
        or not sess._active
        or not scene
        or not scene.last
        or sess._scene_key != sess._generation
        or sess._last_error
    ):
        raise ValueError(sess._last_error or "请先启动动态追踪并等待新帧")
    data = scene.last
    if not data or data.get("track") is None or data["track"] != scene.track_id:
        raise ValueError("追踪已失效，请重新规划")
    if not 0 <= time.monotonic() - data["ts"] <= 0.20:
        raise ValueError("场景数据过期")
    if data["obs"].near_lens_occluded or not data["obs"].corridor_clear:
        raise ValueError("镜头遮挡或抓取通道受阻")
    if not data["measured"] or "pca" in data.get("source", "").lower():
        raise ValueError("目标丢失，预测帧不能授权运动")
    if data["place"] is None:
        raise ValueError("尚未确认放置位置")
    if data["plan"] is None:
        raise ValueError("等待有效 AnyGrasp 抓取候选 " + scene.grasp.status_text)
    return scene, data


def preview(session):
    """Use a private planning context, never block acquisition on A* or MuJoCo."""
    from rebot_core.dynamic_cbf.planning import VoxelPathPlanner
    from rebot_core.dynamic_scene import scene_config

    with session._frame_lock:
        scene, snap = scene_snapshot(session)
        points = scene.paths.get_grasp_obstacle_points()
        points = points.copy() if points is not None else np.empty((0, 3))
        scene.plan_path = None
    cfg, kin = scene_config(scene.robot, scene.settings, session.fp_client.base_url)
    planner = VoxelPathPlanner.from_config(cfg, kin)
    planner.update_obstacles(points)
    checker = ChainedPinocchioIK(session.profile)
    offset = np.asarray(scene.robot.joint_offset_rad)
    q = snap["q"] - offset
    ee = kin.get_ee_pose(q + offset)
    q_path, tcp = [q.tolist()], [ee[:3, 3].tolist()]
    place = snap["place"]
    phases = []
    for label, goal, holding in [
        ("接近", snap["pre"], False),
        ("拦截夹持", snap["grasp"], False),
        ("提起", snap["pre"], True),
        ("搬运", place.T_pre_place, True),
        ("放置", place.T_place, True),
        ("退出", place.T_pre_place, False),
    ]:
        route = planner.plan_path(
            ee[:3, 3],
            goal[:3, 3],
            q_curr=q + offset,
            R_start=ee[:3, :3],
            R_goal=goal[:3, :3],
            is_holding=holding,
            held_object_size_m=snap["extents"],
        )
        if not route.success:
            raise ValueError(f"{label}路径受阻 {route.reason}")
        targets = list(route.waypoints)[1:-1] + [goal[:3, 3]]
        for xyz in targets:
            sh = scene.robot.safety_shield
            if (
                not np.isfinite(xyz).all()
                or np.any(xyz < cfg.intercept.target_workspace_min_m)
                or np.any(xyz > cfg.intercept.target_workspace_max_m)
                or np.linalg.norm(xyz) > sh.workspace_max_radius_m
            ):
                raise ValueError(f"{label}超出当前装配工作空间")
            ok, sol, _ = checker.solve(xyz, rotmat_to_quat(goal[:3, :3]), q_seed=q)
            if not ok or not checker.segment_clear(q, sol):
                raise ValueError(f"{label}不可达或自碰撞 {checker.last_collision}")
            q = sol
            q_path.append(q.tolist())
            tcp.append(np.asarray(xyz).tolist())
        ee = goal
        phases.append(dict(label=label, end=len(q_path) - 1, detour=bool(route.is_detour)))
    with session._lock:
        if not session._active or scene is not session._scene or scene.track_id != snap["track"]:
            raise ValueError("目标或追踪会话已变化")
        scene.plan_path = np.asarray(tcp)
        session.belief.set_shadow_trajectory(q_path, tcp)
    return dict(
        ok=True, phases=phases, frame_seq=snap["seq"], track=snap["track"], trajectory=q_path, tcp=tcp
    )


def run_dynamic(ctx, params):
    session = ctx.eskf_session
    if session is None:
        return PluginResult(ok=False, error="session_missing", summary="未连接动态追踪服务")
    reserved = False
    try:
        # Graph-wide controls are separate from the persisted vision model.
        options = dict(params)
        options.pop("cbf_enabled", None)
        options.pop("tactile_guard", None)
        limit = float(options.pop("max_speed_rad_s", 0.35))
        if not np.isfinite(limit) or limit < 0.05:
            raise ValueError("无效的图速度限制")
        settings = configured(ctx.skill_config_store, options)
        with session._lock:
            if (
                session._executing
                or not session._active
                or not session._scene
                or session._scene.settings != settings
                or not session._dynamic
            ):
                raise ValueError("请在空闲时保存动态抓放配置并启动追踪")
            session._motion_stop.clear()
            session._motion_cancel = ctx.cancel_event
            reserved = session._executing = True
        result = preview(session)
        if session._motion_stop.is_set() or ctx.cancel_event.is_set():
            raise ValueError("预演已取消")
        if ctx.execution_mode == ExecutionMode.REAL_DRY_RUN:
            return PluginResult(
                ok=True,
                summary="动态抓放预演完成，请核对实体墙及盲区净空",
                shadow_trajectory=result["trajectory"],
                shadow_tcp_path=result["tcp"],
                data=result,
            )
        if ctx.bridge.backend_name == "real":
            if ctx.execution_mode not in (ExecutionMode.REAL_STEP, ExecutionMode.REAL_AUTO):
                raise ValueError("真机只能通过真机审批执行")
            if not field_ready(ctx.profile, "dynamic") or ctx.bridge.mock_sensors:
                raise ValueError("动态抓放尚未完成现场验收，仅支持预演")
            if settings.placement == "soft" and not field_ready(ctx.profile, "place"):
                raise ValueError("轻放尚未完成测力验收")
        scene, snap = scene_snapshot(session)
        if (
            ctx.cancel_event.is_set()
            or session._motion_stop.is_set()
            or result["track"] != snap["track"]
            or np.max(np.abs(snap["q"] - scene.robot.joint_offset_rad - result["trajectory"][0])) > 0.02
            or np.linalg.norm(snap["place"].T_place[:3, 3] - result["tcp"][result["phases"][-2]["end"]])
            > 0.02
        ):
            raise ValueError("预演后目标、放置点或起点已变化，或已停止")
        return _intercept(
            ctx, session, settings.model_copy(update={"speed": min(settings.speed, limit)}), scene, snap
        )
    except Exception as exc:
        return PluginResult(ok=False, error=str(exc), summary=f"动态抓放已停止，{exc}")

    finally:
        if reserved:
            with session._lock:
                session._motion_cancel = None
                session._executing = False
                session._phase = "IDLE"
                stopped = session._motion_stop.is_set()
            if stopped:
                session.stop()


def _intercept(ctx, session, settings, scene, snap):
    from rebot_core.dynamic_cbf.planning import InterceptPlanner, VoxelPathPlanner
    from rebot_core.dynamic_cbf.avoidance import ObstacleAvoidanceModule, ArmKinematics

    bridge = ctx.bridge
    robot = ctx.profile.primary_robot()
    ee = robot.end_effector
    cfg = scene.cfg
    planner = InterceptPlanner(cfg.intercept, cfg.robot, place_cfg=cfg.place)
    kin = ArmKinematics(cfg.robot.urdf_path, cfg.robot.ee_frame, control_points=cfg.cbf_qp.control_points)
    shield = ObstacleAvoidanceModule.from_config(cfg, kin)
    paths = VoxelPathPlanner.from_config(cfg, kin)
    ready = kin.get_ee_pose(snap["q"])
    prior_seq = None
    place = snap["place"]
    track = snap["track"]
    start = last = time.monotonic()
    closed = holding = released = False
    transfer_to_soft_place = False
    stable, last_pair = 0, -1
    use_pads = v13.installed(ctx.profile)
    auto=settings.force_tier=="auto"
    sid=None
    if auto and (not use_pads or not robot.tactile_dynamic_auto):
        raise ValueError("动态 AUTO 未通过工作站启用检查")
    if ctx.belief.held_object:
        raise ValueError("夹爪已持物，请先完成放置")
    if snap["extents"] is None or not np.all(np.isfinite(snap["extents"])) or min(snap["extents"]) <= 0:
        raise ValueError("缺少可靠的持物尺寸")
    if settings.placement == "soft" and not ctx.skill_config_store.snapshot().get("contact_tasks", {}).get(
        "place", {}
    ).get("confirmed"):
        raise ValueError("请先确认轻放设置")
    dq_prev = np.zeros(6)
    priors = []
    if auto:
        from .force_policy import ForcePolicyMapper

        mapper = ForcePolicyMapper(v13=True)
        label, size = settings.target or scene.kind, list(map(float, snap["extents"]))
        priors.append(mapper.build_grasp_prior(label, size, enabled=False).model_dump())
        store = getattr(ctx, "vision_config_store", None)
        if store and store.snapshot().get("vlm_prior_enabled", True):
            # Never block the servo loop. Freeze the most recent prior at first close.
            def infer():
                priors.append(mapper.build_grasp_prior(label, size).model_dump())

            Thread(target=infer, daemon=True, name="dynamic-grasp-prior").start()
    lease = None
    try:
        paths.start_async()
        lease = bridge.acquire_motion_lease("grasp_dynamic", ControlMode.VISUAL_SERVO)
        while True:
            now = time.monotonic()
            if ctx.cancel_event.is_set() or session._motion_stop.is_set() or now - start > 45:
                raise ValueError("操作取消或拦截超时")
            st = bridge.read_joint_state()
            if (
                st is None
                or st.estop_latched
                or st.m6_fault_latched
                or not st.motors_enabled
                or not 0 <= time.monotonic() - st.monotonic_ns * 1e-9 < 0.10
                or now - last > 0.10
            ):
                raise ValueError("关节反馈或控制周期异常")
            if (
                prior_seq is None
                and np.max(abs(np.asarray(st.q_act_rad) + robot.joint_offset_rad - snap["q"])) > 0.02
            ):
                raise ValueError("真实起点偏离预演起点")
            tactile = bridge.read_tactile()
            if (
                not tactile
                or not tactile.sensor_ok
                or (tactile.slip_detected and not (sid and closed and not released))
                or not 0 <= time.monotonic_ns() - tactile.monotonic_ns < 150_000_000
                or (bridge.backend_name == "real" and not tactile.v13_verified)
            ):
                raise ValueError("触觉未验证、滑移或掉线")
            if not closed and not released and tactile.total_force_adc >= 50:
                raise ValueError("预张开前检测到夹爪接触，请确认夹爪为空")
            if closed and not released and sid:
                status = bridge.get_tactile_guard_status()
                if status.get("session_id") != sid or status.get("phase") == "FAULT_HOLD":
                    raise ValueError("动态触觉会话失效或触发保护")
                if status.get("phase") == "HOLDING" and status.get("settled"):
                    holding = True
                    ctx.belief.set_held_object(settings.target or scene.kind)
            elif closed and not released and use_pads:
                level = v13.LEVELS[settings.force_tier]
                _, peak, limit = level["effective"]
                if (
                    not v13.ready(tactile)
                    or tactile.peak_cell_adc >= peak
                    or tactile.total_force_adc >= limit
                ):
                    raise ValueError("触觉无效或超过夹持上限")
                if tactile.seq != last_pair:
                    last_pair = tactile.seq
                    reached, _ = v13.target_reached(tactile, settings.force_tier)
                    stable = stable + 1 if reached else 0
                if holding and not v13.safe_contact(tactile, settings.force_tier):
                    raise ValueError("双指接触丢失")
                if stable >= 3:
                    holding = True
                    ctx.belief.set_held_object(settings.target or scene.kind)
            elif closed and not released:
                status = bridge.gripper_force_status()
                if status.get("slipped") or (holding and not status.get("is_holding")):
                    raise ValueError("夹持失效")
                holding = bool(
                    status.get("is_holding")
                    and status.get("grasped")
                    and min(tactile.left_force_adc, tactile.right_force_adc) > 0
                )
                if holding:
                    ctx.belief.set_held_object(settings.target or scene.kind)
            q = np.asarray(st.q_act_rad) + robot.joint_offset_rad
            data = scene.last
            if (
                scene is not session._scene
                or session._last_error
                or not 0 <= time.monotonic() - data["ts"] < 0.18
                or data["obs"].near_lens_occluded
            ):
                raise ValueError("实时感知中断")
            if holding:
                scene.payload_size = snap["extents"]
                if (
                    data["place"] is None
                    or np.linalg.norm(data["place"].T_place[:3, 3] - place.T_place[:3, 3]) > 0.02
                ):
                    raise ValueError("放置目标丢失或移动")
            if not holding and not released and not closed:
                _, data = scene_snapshot(session)
                if (
                    track != data["track"]
                    or np.linalg.norm(data["place"].T_place[:3, 3] - place.T_place[:3, 3]) > 0.02
                ):
                    raise ValueError("目标或容器发生变化")
            if not data["obs"].obs_query or not data["ekf"]:
                raise ValueError("无有效障碍或预测状态")
            if prior_seq != data["seq"]:
                query = data["obs"].obs_query
                shield.set_observation(query)
                paths.update_obstacles(
                    query.obstacle_points_base,
                    query.obstacle_velocities_base,
                    data["ts"],
                    is_holding=holding,
                    held_object_size_m=snap["extents"] if holding else None,
                    allow_persist=False,
                )
                prior_seq = data["seq"]
            T, J = kin.get_ee_pose_and_jacobian(q)
            cmd = planner.step(
                now,
                T,
                J[:3] @ st.dq_act_rad_s,
                data["ekf"],
                data["obs"].min_clearance_m,
                ready,
                grasp_plan=data["plan"] or snap["plan"],
                gripper_grasp_done=holding if closed else None,
                target_corridor_clear=data["obs"].corridor_clear,
                place_plan=place,
                is_holding_object=holding,
            )
            phase = cmd.state.value
            if phase in ("RETREAT", "PLACE_APPROACH", "PLACE_DESCEND") and not holding:
                raise ValueError("未确认可靠持物，禁止提起")
            session._phase = scene.phase = phase
            if phase == "ABORTED":
                raise ValueError(cmd.reason)
            if phase in ("PLACE_RETRACT", "DONE") and (
                not released or tactile.total_force_adc >= 50 or abs(st.gripper_deg - ee.open_deg) > 4
            ):
                raise ValueError("未确认释放，禁止撤离")
            if phase == "DONE":
                if (
                    not released
                    or abs(st.gripper_deg - ee.open_deg) > 4
                    or max(map(abs, st.dq_act_rad_s)) > 0.1
                ):
                    raise ValueError("释放或退出未确认")
                ctx.belief.set_held_object(None)
                return PluginResult(ok=True, summary="已完成一次动态抓放")
            if phase == "PLACE_DESCEND" and settings.placement == "soft":
                transfer_to_soft_place = True
                break
            guide = paths.guide_command(
                cmd.state, T, q, cmd.T_des, cmd.v_ff, cmd.omega_ff, now, dq_prev=dq_prev
            )
            if guide.status_text == "PP:blocked_cbf":
                raise ValueError("绕障路线不可行")
            if guide.waypoints is not None:
                scene.plan_path = guide.waypoints.copy()
            safe = shield.compute_safe_velocity(
                q,
                guide.T_des,
                v_ff=guide.v_ff,
                omega_ff=guide.omega_ff,
                dq_prev=dq_prev,
                dt_step=max(0.001, min(0.02, now - last)),
                max_vel_rad_s=settings.speed,
            )
            if (
                not safe.solver_ok
                or not np.isfinite(safe.dq_safe).all()
                or max(safe.slack_obs, safe.slack_table) > 0.001
            ):
                raise ValueError("实时避障约束不可行")
            if safe.min_table_clearance_m < 0 or safe.min_obstacle_clearance_m < 0:
                raise ValueError("工具或连杆净空不足")
            dq_prev = safe.dq_safe
            if holding and not data["payload"]:
                dq_prev = np.zeros(6)
            session._control_stats = dict(
                control_hz=round(1 / max(0.001, now - last), 1),
                solve_ms=round(safe.solve_time_ms, 3),
                constraints=int(safe.num_constraints),
                clearance_m=float(safe.min_obstacle_clearance_m)
                if np.isfinite(safe.min_obstacle_clearance_m)
                else None,
            )
            if session._motion_stop.is_set() or ctx.cancel_event.is_set() or time.monotonic() - now > 0.05:
                raise ValueError("任务停止或规划响应超时")
            if phase == "GRASP_CLOSE" and not holding:
                intrusion, why = scene.grasp.check_early_grasp_close_intrusion(
                    cmd.state,
                    is_holding=False,
                    gripper_state_label="CLOSE",
                    near_lens_occluded=data["obs"].near_lens_occluded,
                    near_lens_reason=data["obs"].near_lens_reason,
                    latest_obs=data["obs"].obs_query,
                    obs_clr=data["obs"].min_clearance_m,
                    target_mask_p=data["target_pos"],
                    dyn_target_top_z_m=data["target_top_z_m"],
                )
                if (
                    intrusion
                    or not data["obs"].corridor_clear
                    or not data["measured"]
                    or data["track"] != track
                ):
                    raise ValueError("夹持期间目标丢失或检测到侵入 " + str(why))
            if phase == "GRASP_CLOSE" and not closed:
                if auto:
                    res = bridge.set_tactile_config(
                        begin=True,
                        lease_id=lease.lease_id,
                        calibration_version=v13.VERSION,
                        ceiling_tier="L4_standard",
                        grasp_prior=priors[-1],
                    )
                    sid = res.get("session_id")
                    if not sid:
                        raise ValueError("无法启动动态 AUTO 探针")
                if not use_pads and not bridge.gripper_force_close(force_tier=settings.force_tier).get("ok"):
                    raise ValueError("夹持失败")
                closed = True
            if phase == "PLACE_RELEASE" and not released:
                if (
                    not holding
                    or (sid and not status.get("settled"))
                    or np.linalg.norm(T[:3, 3] - place.T_place[:3, 3]) > 0.01
                ):
                    raise ValueError("未到达已确认放置点")
                if not bridge.gripper_force_release().get("ok"):
                    raise ValueError("退出保压失败")
                released, holding = True, False
                scene.payload_size = None
            last = now
            if session._motion_stop.is_set() or ctx.cancel_event.is_set():
                raise ValueError("停止")
            aperture = min(ee.open_deg, max(ee.closed_deg, np.degrees(snap["plan"].gripper_open_rad)))
            grip = ee.open_deg if released else st.gripper_deg if closed else aperture
            if closed and use_pads and not sid and not holding and not released and stable == 0:
                grip = max(ee.closed_deg, st.gripper_deg - 0.6)
            if time.monotonic() - now > 0.05:
                raise ValueError("规划响应超时")
            bridge.send_rt_command(
                RTCommandPacket(
                    robot_id=bridge.robot_id,
                    lease_id=lease.lease_id,
                    mode=ControlMode.VISUAL_SERVO,
                    armed=True,
                    cbf_enabled=True,
                    tactile_guard_enabled=not released,
                    max_speed_rad_s=settings.speed,
                    q_des_rad=(np.asarray(st.q_act_rad) + dq_prev * 0.01).tolist(),
                    dq_des_rad_s=dq_prev.tolist(),
                    gripper_deg=grip,
                    tactile_force_tier="L4_standard" if auto and not sid else settings.force_tier,
                    gripper_max_rate_deg_s=60.0,
                )
            )
            time.sleep(max(0.0, 0.01 - (time.monotonic() - now)))
    finally:
        if lease:
            bridge.release_motion_lease(lease.lease_id)
            if sid and not released and not transfer_to_soft_place:
                bridge.set_tactile_config(session_id=sid,cancel=True)
        scene.payload_size = None
        scene.phase = ""
        paths.stop()
    placed = False
    try:
        if session._motion_stop.is_set() or ctx.cancel_event.is_set():
            raise ValueError("轻放前停止")
        from rebot_force_plugins.skills import force_compliant_place

        result = force_compliant_place(ctx, {"place_pos_m": place.T_place[:3, 3].tolist()})
        placed = result.ok
        return result
    finally:
        if sid and not placed:
            bridge.set_tactile_config(session_id=sid, cancel=True)
