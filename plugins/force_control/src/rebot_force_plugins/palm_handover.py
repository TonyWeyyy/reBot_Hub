"""Observe one recipient independently of pinch teleoperation. Fail closed on lost evidence."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import threading
import time

import numpy as np

from rebot_contracts import ControlMode, ExecutionMode, RTCommandPacket, v13
from rebot_contracts.camera_binding import bound_handeye
from rebot_core import PluginResult
from rebot_core.dynamic_scene import frame_geometry
from rebot_core.field_release import field_ready
from rebot_grasp_plugins.ik_solver import ChainedPinocchioIK
from .contact import _state, _touch, _report, estimate_force, contact_jacobian, release_allowed


def palm_center(frame, landmarks, side):
    _, depth, meta = frame
    K, T = frame_geometry(meta)
    if not landmarks or side not in ("Left", "Right") or depth is None:
        raise ValueError("请伸出一只手，掌心向上，保持手指张开")
    h, w = depth.shape
    px = np.array([(l.x*w, l.y*h) for l in landmarks])
    if px.shape != (21,2) or not np.isfinite(px).all() or np.any(px < 4) or np.any(px >= [w-4,h-4]):
        raise ValueError("请将整只手放在画面内")
    for i in (5,9,13,17):
        a,b = px[i+1]-px[i], px[i+3]-px[i+1]
        if a@b <= 0.65*np.linalg.norm(a)*np.linalg.norm(b) or (px[i]-px[0])@b <= 0:
            raise ValueError("请伸直四指")
    pts = []
    for x,y in np.rint(px[[0,5,9,13,17]]).astype(int):
        z = depth[y-3:y+4,x-3:x+4]
        z = z[np.isfinite(z) & (z>meta.depth_valid_min_m) & (z<meta.depth_valid_max_m)]
        if len(z)<30 or np.ptp(np.percentile(z,[10,90]))>0.014:
            raise ValueError("手掌深度不稳定，请移开遮挡")
        pts.append(T[:3,:3] @ np.linalg.solve(K,[x,y,1]) * np.median(z) + T[:3,3])
    p = np.array(pts)
    # MediaPipe labels assume mirrored RGB. The native wrist frame is unmirrored.
    normal = np.cross(p[1]-p[0],p[4]-p[0]) * (1 if side=="Left" else -1)
    if not 0.038 < np.linalg.norm(p[4]-p[1]) < 0.115 or np.linalg.norm(normal)<0.0018:
        raise ValueError("手掌尺寸或深度异常")
    normal /= np.linalg.norm(normal)
    if normal[2]<0.90 or np.max(abs((p-p[0])@normal))>0.014:
        raise ValueError("请保持掌心向上、掌面水平")
    return 0.45*p[0]+0.55*p[1:].mean(axis=0)


class Recipient:
    def __init__(self):
        self.window = deque(maxlen=7)
        self.anchor = self.latest = None
        self.lock = threading.Lock()
        self.failure = ""

    def update(self, ns, side, pos):
        with self.lock:
            if self.failure:
                return
            if self.window and (side!=self.window[-1][1] or not 0<ns-self.window[-1][0]<180_000_000
                                or np.linalg.norm(pos-self.window[-1][2])>0.012):
                self.window.clear()
                if self.anchor is not None:
                    self.failure = "接物手变化或移动过快"
                    return
            self.window.append((ns,side,pos))
            if self.anchor is None and len(self.window)==7 and ns-self.window[0][0]>=120_000_000:
                median = np.median([r[2] for r in self.window],axis=0)
                if all(np.linalg.norm(r[2]-median)<0.007 for r in self.window):
                    self.anchor = median
            if self.anchor is not None:
                delta = pos-self.anchor
                if np.linalg.norm(delta[:2])>0.012 or not -0.008<delta[2]<0.016:
                    self.failure = "掌面偏离交接位置"
            self.latest = (ns,pos)

    def check(self):
        with self.lock:
            if self.failure:
                raise ValueError(self.failure)
            if self.anchor is None:
                return None
            if not 0 <= time.monotonic_ns()-self.latest[0] < 180_000_000:
                raise ValueError("手掌观测超时")
            return self.latest


@contextmanager
def observe(ctx):
    from rebot_teleop_plugins.v14_core.palm_detection import PalmDetector
    track = Recipient()
    stop = threading.Event()

    def worker():
        detector = None
        try:
            detector = PalmDetector(single_recipient=True)
            last = -1
            while not stop.wait(0.005):
                f = ctx.bridge.read_camera("wrist_rgbd",max_age_s=0.15)
                if f is not None and f[2].monotonic_ns==last:
                    continue
                try:
                    if f is None:
                        raise ValueError("腕部相机断流")
                    last = f[2].monotonic_ns
                    if abs(last-_state(ctx).monotonic_ns)>100_000_000:
                        raise ValueError("手掌图像与关节状态不同步")
                    _,_,lm = detector.detect_rgb(f[0])
                    track.update(last,detector.handedness,palm_center(f,lm,detector.handedness))
                except ValueError as exc:
                    with track.lock:
                        track.window.clear()
                        if track.anchor is not None:
                            track.failure = str(exc)
                            return
        except Exception as exc:
            with track.lock:
                track.failure = str(exc)
        finally:
            if detector:
                detector.close()
    thread = threading.Thread(target=worker,daemon=True)
    thread.start()
    try:
        yield track
    finally:
        stop.set()
        thread.join(timeout=1)


def checked_path(ctx,ik,st,goals,radius,offset):
    sh = ctx.profile.primary_robot().safety_shield
    q, p = np.asarray(st.q_act_rad),np.asarray(st.tcp_pos_m)
    obstacles = ctx.belief.obstacles
    paths = []
    for goal in goals:
        section = []
        for v in np.linspace(p,goal,max(2,int(np.ceil(np.linalg.norm(p-goal)/0.008))+1))[1:]:
            if (not np.isfinite(v).all() or np.any(v<sh.workspace_min_m) or np.any(v>sh.workspace_max_m)
                or np.linalg.norm(v)>sh.workspace_max_radius_m or v[2]-offset<sh.table_z_m+sh.table_clearance_m):
                raise ValueError("交接位置超出净空或工作范围")
            mid = v-[0,0,offset/2]
            if (any(np.linalg.norm(mid-o.center_m)<o.radius_m+radius for o in obstacles.spheres)
                or any(np.linalg.norm(mid-o.center_m)<np.linalg.norm(o.half_extents_m)+radius for o in obstacles.boxes)):
                raise ValueError("递物路径有障碍，请调整交接位置")
            ok,sol,_ = ik.solve(v,st.tcp_quat_wxyz,q_seed=q,pos_tol_m=0.002,rot_tol_rad=0.045)
            if not ok or not ik.segment_clear(q,sol) or max(abs(sol-q))>0.18:
                raise ValueError("交接路径不可达或发生碰撞")
            n = int(np.ceil(max(np.linalg.norm(p-v)/0.00055,max(abs(sol-q))/0.003,1)))
            section.extend(np.linspace(q,sol,n+1)[1:])
            q,p = sol,v
        paths.append(section)
    return paths


class Support:
    """Count distinct synchronized samples only. Partial unload alone never opens jaws."""
    def __init__(self):
        self.window = deque(maxlen=6)
        self.prev = None

    def update(self, stamps, force, ratio, speed, gap):
        if self.prev and any(b<a for a,b in zip(self.prev,stamps)):
            raise ValueError("承托采样时钟回退")
        if self.prev and stamps[-1]-self.prev[-1]>180_000_000:
            self.window.clear()
        sample = (force[2],np.linalg.norm(force[:2]),speed,gap)
        if not 0.5<=ratio<=0.93 or not release_allowed([sample]*5):
            self.window.clear()
            return False
        if self.prev and any(b==a for a,b in zip(self.prev,stamps)):
            return False
        self.prev = stamps
        self.window.append(stamps[-1])
        return len(self.window)==6 and self.window[-1]-self.window[0]>=80_000_000


def deliver(ctx,params):
    if ctx.execution_mode==ExecutionMode.REAL_DRY_RUN:
        return PluginResult(ok=True,summary="已保留抓取预演。实际递送路径需在抬升后根据手掌重新检查，预演不会松爪。",
                            data={"dry_run":True,"released":False})
    bridge = ctx.bridge
    released = opening = False
    def report(message):
        _report(ctx,dict(task="handover",message=message,released=released))
        ctx.log_fn("info",message)
    try:
        robot = ctx.profile.primary_robot()
        cam = next((c for c in ctx.profile.cameras if c.cam_id=="wrist_rgbd"),None)
        if bridge.backend_name=="real":
            if not field_ready(ctx.profile,"palm_handover"):
                raise ValueError("需先完成承托夹具验收")
            if bridge.mock_sensors or not cam or robot.calibration_status.handeye_stale or not bound_handeye(ctx.profile,cam):
                raise ValueError("缺少匹配的腕部深度相机标定")
        if not ctx.belief.held_object or not getattr(ctx.belief,"held_geometry",None):
            raise ValueError("缺少稳定夹持与桌面抓取记录")
        obj,grip,quat = ctx.belief.held_geometry
        offset = grip[2]-robot.safety_shield.table_z_m
        shift = np.array([*(np.subtract(grip[:2],obj.position_base_m[:2])),offset])
        if not 0.014<offset<0.15 or np.linalg.norm(shift[:2])>0.035 or max(obj.size_3d_m[:2])>0.105:
            raise ValueError("夹持偏移或物体尺寸不适合手掌递送")
        timeout = float(np.clip(params.get("wait_timeout_s",15),1,60))
        if not np.isfinite(timeout):
            raise ValueError("接物等待时间无效")
        ik = ChainedPinocchioIK(ctx.profile)
        guard = bridge.get_tactile_guard_status()
        sid = guard.get("session_id")
        tier = guard.get("v13_held")
        if not tier or (sid and guard.get("phase")!="HANDOVER_WAIT" and not guard.get("settled")):
            raise ValueError("未确认稳定持物")
        if sid and guard.get("phase")!="HANDOVER_WAIT" and not bridge.set_tactile_config(session_id=sid,handover=True).get("ok"):
            raise ValueError("无法锁定触觉保持")
        def feedback():
            st,t = _state(ctx),_touch(ctx)
            if (not np.isfinite([*st.q_act_rad,*st.tcp_pos_m,*st.tau_ext_gmo_nm,*st.dq_act_rad_s,st.gripper_deg]).all()
                or np.linalg.norm(st.tau_ext_gmo_nm)>=2.6 or abs(np.dot(st.tcp_quat_wxyz,quat))<0.996
                or v13.frame_error(t,exact_tag=True)):
                raise ValueError("外力、夹持姿态或触觉反馈异常")
            if not opening:
                g = bridge.get_tactile_guard_status()
                if (not v13.safe_contact(t,tier) or g.get("v13_held")!=tier or g.get("session_id")!=sid
                    or g.get("object_dropped") or (sid and g.get("phase")!="HANDOVER_WAIT")):
                    raise ValueError("双指接触或持物状态异常")
            return st,t
        feedback()
        report("已抬升。请在腕部画面中伸出一只手，掌心向上，保持不动。")
        with observe(ctx) as track:
            deadline = time.monotonic()+timeout
            while track.check() is None:
                feedback()
                if time.monotonic()>=deadline:
                    raise ValueError("未锁定稳定张开的手掌，请检查深度和遮挡")
                time.sleep(0.025)
            st,_ = feedback()
            goal = track.anchor+shift+[0,0,0.009]
            current_bottom = np.subtract(st.tcp_pos_m,shift)
            if (current_bottom[2] < track.anchor[2]+.05 and
                    np.linalg.norm(current_bottom[:2]-track.anchor[:2]) < .10):
                raise ValueError("起点离手掌过近，请将手移至侧前方再试")
            high = goal+[0,0,0.065]
            high[2] = max(high[2],st.tcp_pos_m[2])
            above = np.array([*st.tcp_pos_m[:2],high[2]])
            radius = 0.018+np.linalg.norm(obj.size_3d_m)/2+np.linalg.norm(shift[:2])
            up,across,down,back = checked_path(ctx,ik,st,[above,high,goal,high],radius,offset)
            def send(q,lease,grip_deg):
                bridge.send_rt_command(RTCommandPacket(
                    robot_id=bridge.robot_id,lease_id=lease.lease_id,mode=ControlMode.TRAJ_TRACK,
                    q_des_rad=list(q),gripper_deg=grip_deg,gripper_max_rate_deg_s=45,
                    max_speed_rad_s=0.18,cbf_enabled=True,tactile_guard_enabled=True,armed=True))
            def move(path):
                lease = bridge.acquire_motion_lease("force_handover_approach",ControlMode.TRAJ_TRACK)
                try:
                    for q in path+[path[-1]]*20:
                        cur,_ = feedback()
                        track.check()
                        if max(abs(q-cur.q_act_rad))>0.065:
                            raise ValueError("关节跟随误差过大")
                        send(q,lease,cur.gripper_deg)
                        time.sleep(0.02)
                    cur,_ = feedback()
                    if max(abs(q-cur.q_act_rad))>0.015 or max(map(abs,cur.dq_act_rad_s))>0.035:
                        raise ValueError("未到位或尚未停稳")
                finally:
                    bridge.release_motion_lease(lease.lease_id)
            report("手掌已锁定，低速接近中。请保持掌心不动。")
            move(up+across+down)
            baseline = []
            for _ in range(15):
                st,t = feedback()
                _,pos = track.check()
                if (np.linalg.norm(goal-st.tcp_pos_m)>0.005 or max(map(abs,st.dq_act_rad_s))>0.02
                    or st.tcp_pos_m[2]-offset-pos[2]<0.004):
                    raise ValueError("尚未停稳或已提前接触掌面")
                baseline.append([*st.tau_ext_gmo_nm,t.total_force_adc])
                time.sleep(0.02)
            bias = np.median(baseline,axis=0)
            if bias[-1]<=0 or np.ptp(baseline,axis=0)[:6].max()>0.12:
                raise ValueError("外力基线不稳定")
            report("请轻轻向上托住物体底部，保持承托，不要拉扯夹爪。")
            support = Support()
            deadline = time.monotonic()+timeout
            while time.monotonic()<deadline:
                st,t = feedback()
                ns,pos = track.check()
                _,_,J = ik.dyn.fk_and_jacobian(np.array(st.q_act_rad))
                A = contact_jacobian(J,offset)
                force = estimate_force(A,np.asarray(st.tau_ext_gmo_nm)-bias[:-1])
                diff = np.subtract(st.tcp_pos_m,shift)-pos
                if np.linalg.norm(diff[:2])>0.014 or np.linalg.norm(force[:2])>1.5 or abs(force[2])>6:
                    raise ValueError("掌面偏移或接触外力异常")
                if support.update((st.monotonic_ns,t.monotonic_ns,ns),force,t.total_force_adc/bias[-1],
                                  np.linalg.norm(A@st.dq_act_rad_s),diff[2]):
                    break
                time.sleep(0.018)
            else:
                raise ValueError("承托证据不足，请确认手掌确实托住物体")
            lease = bridge.acquire_motion_lease("force_handover_release",ControlMode.TRAJ_TRACK)
            try:
                cur,t = feedback()
                _,pos = track.check()
                force = estimate_force(A,np.asarray(cur.tau_ext_gmo_nm)-bias[:-1])
                diff = np.subtract(cur.tcp_pos_m,shift)-pos
                sample = (force[2], np.linalg.norm(force[:2]), np.linalg.norm(A@cur.dq_act_rad_s),diff[2])
                if (time.monotonic_ns()-ns>150_000_000 or not release_allowed([sample]*5)
                    or np.linalg.norm(diff[:2])>.014 or not .5<=t.total_force_adc/bias[-1]<=.93):
                    raise ValueError("松爪前承托已变化")
                if not bridge.gripper_force_release().get("ok"):
                    raise ValueError("保持状态异常")
                opening = True
                deadline = time.monotonic()+6
                empty = set()
                while time.monotonic()<deadline:
                    cur,t = feedback()
                    track.check()
                    send(st.q_act_rad,lease,robot.end_effector.open_deg)
                    if abs(cur.gripper_deg-robot.end_effector.open_deg)<2 and max(t.left_force_adc,t.right_force_adc)<v13.LEVELS[tier]["touch"]:
                        empty.add(t.monotonic_ns)
                        if len(empty)>=4:
                            break
                    else:
                        empty.clear()
                    time.sleep(0.02)
                else:
                    raise ValueError("未确认张爪到位和双指卸载")
            finally:
                bridge.release_motion_lease(lease.lease_id)
            released = True
            ctx.belief.set_held_object(None)
            report("已确认松开，正在向上撤离。请暂时保持手掌不动。")
            if params.get("retreat_after",True):
                move(back)
        report("递送完成，可以移开手掌。")
        return PluginResult(ok=True,summary="承托及松爪已确认，递送完成",data={"released":True})
    except Exception as exc:
        status = "已松开，撤离中断" if released else ("松爪中断，请检查承托和夹持" if opening else "停止递送，未发出松爪指令")
        message = f"{status}。{exc}"
        report(message)
        return PluginResult(ok=False,error="handover_stopped",summary=message,data={"released":released,"opening_started":opening})
