"""B601 workcell invariant in base coordinates. This is independent of TCP/CBF policy."""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import tempfile
import time
from pathlib import Path
import threading

import numpy as np

from .env_guard import resolve_asset_path, get_assets_root

from enum import Enum
from contextvars import ContextVar
from contextlib import contextmanager


class MotionSafetyScope(str, Enum):
    NORMAL = "normal"
    TEACH_REPLAY = "teach_replay"
    GRASP = "visual_grasp"
    CALIBRATION = "dynamics_calibration"


task_scope = ContextVar("motion_safety_scope", default=MotionSafetyScope.NORMAL)


def motion_scope(holder: str, inherited=None) -> MotionSafetyScope:
    if MotionSafetyScope(inherited if inherited is not None else task_scope.get()) == MotionSafetyScope.CALIBRATION:
        return MotionSafetyScope.CALIBRATION
    if holder == "teach_replay":
        return MotionSafetyScope.TEACH_REPLAY
    if holder.startswith(("grasp_", "vision_grasp")):
        return MotionSafetyScope.GRASP
    if holder.startswith(("auto_gravity_sysid", "gravity_comp_", "dynamic_sdp_sysid")):
        return MotionSafetyScope.CALIBRATION
    return MotionSafetyScope(inherited if inherited is not None else task_scope.get())


@contextmanager
def visual_grasp_scope():
    token = task_scope.set(motion_scope("vision_grasp"))
    try:
        yield
    finally:
        task_scope.reset(token)


def graph_scope(plugins):
    ids = set(plugins)
    if ids.intersection({"calibration.auto_gravity_friction", "calibration.dynamic_sdp_sysid",
                         "calibration.gravity_comp_test"}):
        return MotionSafetyScope.CALIBRATION
    if any((s or "").startswith(("grasp.", "sorting.")) for s in ids):
        return motion_scope("vision_grasp")
    return task_scope.get()


RIGHT_WALL_ENABLED = False
RIGHT_LIMIT = 0.340
MARGIN = 0.020  # legacy constant retained for import compatibility
CALIBRATION_VELOCITY_NOISE = .20
CALIBRATION_TRACKING_LEAD_S = .16
CALIBRATION_TRACKING_OFFSET_RAD = .003
SIGNS = np.array(list(itertools.product((-1., 1.), repeat=3)))


def assembly_gravity_signature(robot) -> str:
    """Fast deterministic SHA-256 of arm/URDF/MJCF/offset/payload parameters affecting gravity.

    Deliberately excludes gripper open/closed travel limits and RIGHT_LIMIT so recalibrating
    gripper stroke never invalidates verified gravity compensation.
    """
    mjcf_path = resolve_asset_path(robot.assets.mjcf)
    urdf_path = resolve_asset_path(robot.assets.urdf)
    offset = np.asarray(robot.joint_offset_rad, float).reshape(6)
    fingerprint = hashlib.sha256()
    for data in (
        mjcf_path.read_bytes(),
        urdf_path.read_bytes(),
        offset.tobytes(),
        str(robot.assets.compiled_hash).encode(),
        robot.urdf_variant.encode(),
        str(robot.control_hz).encode(),
    ):
        fingerprint.update(data)
    arm_motors = [
        (m.name, m.motor_id, m.model, float(m.torque_soft_nm), float(m.torque_hard_nm))
        for m in robot.motors[:6]
    ]
    fingerprint.update(
        repr(
            (
                float(robot.mit_v15.gravity_payload_mass_kg),
                tuple(float(x) for x in robot.mit_v15.gravity_payload_com_link6_m),
                arm_motors,
            )
        ).encode()
    )
    return fingerprint.hexdigest()


def gravity_digest(signature, config):
    # A simulation fit, manual change or assembly change cannot certify a physical model.
    params = {k: v for k, v in config.model_dump(mode="json").items() if k.startswith("gravity_")}
    return hashlib.sha256(json.dumps([signature, params], sort_keys=True, allow_nan=False).encode()).hexdigest()


class RightWall:
    """Support of all visuals AND collisions along -Y, over the entire finger stroke.

    Data is private per thread. An interval is accepted only when the nearest
    endpoint's worst-case joint-arc displacement fits inside its clearance.
    """
    def __init__(self, model, offsets=None):
        import mujoco as mj
        from scipy.spatial import ConvexHull
        self.mj = mj
        self.m = m = model
        self._local = threading.local()
        self.offset = np.zeros(6) if offsets is None else np.asarray(offsets, float).reshape(6).copy()
        joints = [m.joint(f"joint{j}").id for j in range(1, 7)]
        self.joints = joints
        self.idx = m.jnt_qposadr[joints]
        self.margin, self.delay, self.decel = MARGIN, .025, 4.
        self.accepted = True
        self.acceptance_reason = ""
        self.signature = ""
        clouds = {}
        for i in range(m.ngeom):
            b = int(m.geom_bodyid[i])
            if not b:
                continue
            g = m.geom_type[i]
            if g == mj.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[i]
                a = m.mesh_vertadr[k]
                v = m.mesh_vert[a:a + m.mesh_vertnum[k]].astype(float)
            elif g == mj.mjtGeom.mjGEOM_BOX:
                v = SIGNS * m.geom_size[i]
            elif g in (mj.mjtGeom.mjGEOM_CAPSULE, mj.mjtGeom.mjGEOM_CYLINDER,
                       mj.mjtGeom.mjGEOM_SPHERE, mj.mjtGeom.mjGEOM_ELLIPSOID):
                v = SIGNS * m.geom_rbound[i]
            else:
                raise ValueError(f"无法确认附件外形 {m.geom(i).name}")
            rot = np.empty(9)
            mj.mju_quat2Mat(rot, m.geom_quat[i])
            clouds.setdefault(b, []).append(v @ rot.reshape(3, 3).T + m.geom_pos[i])
        self.names = [m.body(i).name for i in clouds]
        if not {"base_link", "gripper_end", "gripper_left", "gripper_right",
                *(f"link{i}" for i in range(1,7))}.issubset(self.names):
            raise ValueError("整机安全模型缺少连杆或手指")
        self.parts = []
        self.radii = np.zeros((len(clouds), 6))
        for row, (b, vs) in enumerate(clouds.items()):
            if m.body(b).name == "attach_wrist_camera":
                # Include connector and cable routing reserve in camera coordinates.
                vs.append(SIGNS * [.085, .085, .085])
            elif m.body(b).name.startswith("attach_") and m.body(b).name != "attach_sen0705_tactile_pads":
                # CAD mounts already have their mesh and hull. Preserve legacy proxies.
                if not any(m.body(i).name == "attach_wrist_camera" and m.body_parentid[i] == b for i in clouds):
                    vs.append(SIGNS * [.085, .085, .085])
            v = np.concatenate(vs)
            if not np.isfinite(v).all():
                raise ValueError("nonfinite mesh")
            v = v[ConvexHull(v).vertices]
            # Express both finger travel extremes in their zero-pose local frame.
            for j in np.where(m.jnt_bodyid == b)[0]:
                if j not in joints:
                    if m.jnt_type[j] != mj.mjtJoint.mjJNT_SLIDE or not m.jnt_limited[j]:
                        raise ValueError("unsupported attachment motion")
                    v = np.concatenate([v + m.jnt_axis[j] * s for s in m.jnt_range[j]])
            self.parts.append((b, v))
            radius = np.linalg.norm(v, axis=1).max()
            child = b
            while child:
                for col, j in enumerate(joints):
                    if m.jnt_bodyid[j] == child:
                        self.radii[row, col] = radius + np.linalg.norm(m.jnt_pos[j])
                radius += np.linalg.norm(m.body_pos[child])
                child = int(m.body_parentid[child])
        for j in range(m.njnt):
            if j in joints:
                if m.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE:
                    raise ValueError("invalid arm joint")
            elif m.joint(j).name not in ("joint7","joint_left","joint_right") or np.any(m.body_parentid == m.jnt_bodyid[j]):
                raise ValueError("unsupported articulated attachment")

    @classmethod
    def from_robot(cls, robot):
        import mujoco as mj
        path = resolve_asset_path(robot.assets.mjcf)
        obj = cls(mj.MjModel.from_xml_path(str(path)), robot.joint_offset_rad)
        obj.signature = assembly_gravity_signature(robot)
        obj.accepted = True
        obj.acceptance_reason = ""
        obj.asset_pair_ok = obj.m.names.split(bytes(1), 1)[0].decode() == "rebot_b601_rs_" + robot.assets.compiled_hash
        return obj

    @staticmethod
    def config_key(robot) -> tuple:
        return (
            robot.assets.mjcf,
            robot.assets.urdf,
            robot.assets.compiled_hash,
            robot.urdf_variant,
            float(robot.control_hz),
            tuple(float(x) for x in robot.joint_offset_rad),
            float(robot.mit_v15.gravity_payload_mass_kg),
            tuple(float(x) for x in robot.mit_v15.gravity_payload_com_link6_m),
            tuple((m.name, m.motor_id, m.model, float(m.torque_soft_nm), float(m.torque_hard_nm)) for m in robot.motors[:6]),
        )

    @staticmethod
    def acceptance_path(robot):
        return get_assets_root() / "calibrations" / robot.robot_id / "right_wall_acceptance.json"

    def validate_acceptance(self, robot, rec):
        if not getattr(self, "asset_pair_ok", False) or not self.signature or not robot.assets.compiled_hash:
            raise ValueError("实时安全模型与当前装配不一致，请重新生成并应用装配")
        if not isinstance(rec, dict) or not rec.get("signature"):
            raise ValueError("验收记录缺少装配签名")
        if rec["signature"] != self.signature:
            raise ValueError("验收记录与当前装配签名不符，换装或零偏改变后需重新验收")
        for key, label in (("minus_y_confirmed", "右侧 −Y 方向"), ("envelope_confirmed", "整机全行程外缘"),
                           ("loaded_stop_verified", "带载停止能力")):
            if rec.get(key) is not True:
                raise ValueError(f"尚未核验{label}")
        values = []
        for key, label in (("margin_m", "向内余量"), ("latency_s", "延迟上界"),
                           ("min_decel_rad_s2", "带载减速度下界")):
            value = rec.get(key)
            if type(value) not in (int, float) or not np.isfinite(float(value)):
                raise ValueError(f"{label}缺少有效实测值")
            values.append(float(value))
        margin, delay, decel = values
        if not MARGIN <= margin < RIGHT_LIMIT:
            raise ValueError("向内余量须至少 20 mm 且小于 340 mm")
        if not .025 <= delay <= .5:
            raise ValueError("延迟上界须在 25～500 ms 内")
        if not 0 < decel <= 4:
            raise ValueError("带载减速度下界须大于 0 且不超过 4 rad/s²")
        return margin, delay, decel

    def check_acceptance(self, robot):
        """Right-wall restriction is disabled; always report accepted when disabled."""
        if not RIGHT_WALL_ENABLED:
            self.acceptance_reason = ""
            self.accepted = True
            return True
        try:
            rec = json.loads(self.acceptance_path(robot).read_text())
            self.margin, self.delay, self.decel = self.validate_acceptance(robot, rec)
        except FileNotFoundError:
            self.acceptance_reason = "当前工作站没有右侧 340 mm 现场验收记录"
        except (json.JSONDecodeError, UnicodeError, OverflowError):
            self.acceptance_reason = "现场验收记录格式损坏"
        except OSError:
            self.acceptance_reason = "现场验收记录无法读取，请检查文件权限"
        except ValueError as exc:
            self.acceptance_reason = str(exc)
        else:
            self.acceptance_reason = ""
        self.accepted = not self.acceptance_reason
        return self.accepted

    def save_acceptance(self, robot, rec):
        """Called only by the disabled RT service after the local operator submits measurements."""
        values = self.validate_acceptance(robot, rec)
        path = self.acceptance_path(robot)
        now = time.time_ns()
        payload = dict(rec, recorded_ns=now, assembly_hash=robot.assets.compiled_hash)
        data = json.dumps(payload, allow_nan=False, ensure_ascii=False, indent=2)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            archive = path.parent / "right_wall_history"
            archive.mkdir(exist_ok=True)
            (archive / f"{now}.json").write_bytes(path.read_bytes())
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            staged = Path(tmp.name)
            try:
                tmp.write(data.encode())
                tmp.flush()
                os.fsync(tmp.fileno())
                staged.replace(path)
            finally:
                staged.unlink(missing_ok=True)
        self.margin, self.delay, self.decel = values
        self.acceptance_reason = ""
        self.accepted = True

    def clearances(self, q):
        d = getattr(self._local, "data", None)
        if d is None:
            d = self._local.data = self.mj.MjData(self.m)
            d.qpos[:] = 0.
        q = np.asarray(q, float).reshape(6) + self.offset
        if not np.isfinite(q).all():
            raise ValueError("nonfinite joints")
        d.qpos[self.idx] = q
        self.mj.mj_kinematics(self.m, d)
        return np.array([RIGHT_LIMIT + d.xpos[i, 1] + (v @ d.xmat[i, 3:6]).min()
                         for i, v in self.parts])

    def segment_safe(self, a, b, margin=None):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            return False
        if not RIGHT_WALL_ENABLED:
            return True
        reserve = self.margin if margin is None else max(self.margin, margin)
        stack = [(a, b, self.clearances(a), self.clearances(b), 0)]
        while stack:
            x, y, cx, cy, depth = stack.pop()
            clearance = np.minimum(cx, cy) - reserve
            if not np.all(clearance > 0):
                return False
            if np.all(clearance > self.radii @ np.abs(x-y) * .5):
                continue
            if depth >= 13:
                return False
            z = (x+y)*.5
            cz = self.clearances(z)
            stack.extend(((x,z,cx,cz,depth+1), (z,y,cz,cy,depth+1)))
        return True

    def require_path(self, start, points):
        prev = np.asarray(start, float)[:6]
        if not np.isfinite(prev).all():
            raise ValueError("nonfinite joints")
        for i, point in enumerate(points):
            q = np.asarray(point, float)[:6]
            if not np.isfinite(q).all():
                raise ValueError(f"nonfinite joints at segment {i+1}")
            if RIGHT_WALL_ENABLED and not self.segment_safe(prev, q):
                raise ValueError(f"right_wall: 第 {i+1} 段无法保证整机在右侧 340 mm 边界内")
            prev = q

    def predict(self, q, dq, target, velocity, dt):
        current = self.clearances(q)
        # Telescope distal to proximal. Ancestors have not moved when each
        # rotation is applied, so its original world axis is still exact.
        axes = self._local.data.xaxis[self.joints]
        projection = np.hypot(axes[:, 0], axes[:, 2])
        goal = self.clearances(target)
        speed = np.maximum(np.abs(dq), np.abs(velocity))
        travel = speed * max(self.delay, dt*2) + speed**2 / (2*self.decel)
        # Include the tracking gap, not just the two endpoint geometries.
        future = np.minimum(goal, current - self.radii @ (projection * (travel + np.abs(target-q))))
        if not np.isfinite(future).all():
            raise ValueError("invalid stop estimate")
        k = int(current.argmin())
        return float(current[k]), self.names[k], float(future.min()), self.names[int(future.argmin())]

    def preview_calibration_segment(self, start, end, speed):
        """Evaluate a calibration leg with the same stopping model used by RT.

        The preview includes a bounded tracking lead and encoder velocity
        uncertainty. RT remains authoritative for measured feedback.
        """
        a, b = np.asarray(start, float).reshape(6), np.asarray(end, float).reshape(6)
        if not np.isfinite([a, b]).all() or not np.isfinite(speed) or speed <= 0:
            raise ValueError("无效标定轨迹或速度")
        delta = b - a
        span = float(np.max(np.abs(delta)))
        velocity = delta / max(span, 1e-12) * float(speed)
        if not RIGHT_WALL_ENABLED:
            return {
                "ok": True,
                "reason": "",
                "predicted_clearance_m": float("inf"),
                "limiting_link": "",
                "min_clearance_m": float("inf"),
                "velocity_rad_s": velocity.tolist(),
                "speed_rad_s": float(speed),
            }
        if not self.segment_safe(a, b):
            return {"ok": False, "reason": "right_wall_geometry"}
        # Allow for position lag and raw velocity excursions in RS feedback.
        # These are planning budgets; the live predictor is never relaxed.
        steps = max(1, int(np.ceil(span / 0.025)))
        minimum, min_current, limiting = float("inf"), float("inf"), ""
        for i in range(steps + 1):
            q = a + delta * (i / steps)
            remaining = b - q
            lead = np.sign(remaining) * np.minimum(np.abs(remaining), np.abs(velocity) * CALIBRATION_TRACKING_LEAD_S + CALIBRATION_TRACKING_OFFSET_RAD)
            dq_bound = np.abs(velocity) + CALIBRATION_VELOCITY_NOISE
            current, _, predicted, link = self.predict(q, dq_bound, q + lead, velocity, .005)
            min_current = min(min_current, current)
            if predicted < minimum:
                minimum, limiting = predicted, link
        return {"ok": minimum > self.margin, "reason": "" if minimum > self.margin else "right_wall_stop",
                "predicted_clearance_m": float(minimum), "limiting_link": limiting,
                "min_clearance_m": float(min_current), "velocity_rad_s": velocity.tolist(),
                "speed_rad_s": float(speed)}

    def choose_safe_j1_brake_direction(
        self,
        q_start,
        q_min,
        q_max,
        stroke_rad: float = 0.24,
        min_clearance_m: float = 0.120,
        max_drop_m: float = 0.005,
    ) -> tuple[int, float, str]:
        """Select a J1 rotation direction strictly staying away from the right wall."""
        q0 = np.asarray(q_start, float).reshape(6)
        qmin = np.asarray(q_min, float).reshape(6)
        qmax = np.asarray(q_max, float).reshape(6)
        c_start = float(self.clearances(q0).min())
        if c_start < min_clearance_m:
            return (
                0,
                c_start,
                f"当前距右侧 340 mm 警戒面仅 {int(c_start * 1000)} mm，需至少 {int(min_clearance_m * 1000)} mm（距 35 cm 右墙约 13 cm）才能安全自测",
            )
        best_d = 0
        best_seg_min = -float("inf")
        floor = max(min_clearance_m - 0.005, min(c_start, 0.200) - max_drop_m)
        for d in (-1, 1):
            q_end = q0.copy()
            q_end[0] = q0[0] + d * stroke_rad
            if not (qmin[0] + 0.08 <= q_end[0] <= qmax[0] - 0.08):
                continue
            seg_min = min(float(self.clearances(q0 + s * (q_end - q0)).min()) for s in np.linspace(0.0, 1.0, 9))
            if seg_min >= floor and seg_min > best_seg_min + 1e-9:
                best_d = d
                best_seg_min = seg_min
        if best_d == 0:
            return (
                0,
                c_start,
                "当前 J1 接近关节限位或左右微转均会靠近右侧墙面，请先将机械臂调整至中前方安全区后再自测",
            )
        return best_d, best_seg_min, ""
