"""B601 workcell invariant in base coordinates. This is independent of TCP/CBF policy."""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
import threading

import numpy as np

from .env_guard import resolve_asset_path, get_assets_root

from enum import Enum
from contextvars import ContextVar
from contextlib import contextmanager


class MotionSafetyScope(str, Enum):
    NORMAL = "normal"
    GRASP = "visual_grasp"
    CALIBRATION = "dynamics_calibration"


task_scope = ContextVar("motion_safety_scope", default=MotionSafetyScope.NORMAL)


def motion_scope(holder: str, inherited=None) -> MotionSafetyScope:
    if holder.startswith(("grasp_", "vision_grasp")):
        return MotionSafetyScope.GRASP
    if holder.startswith(("auto_gravity_sysid", "gravity_comp_", "dynamic_sdp_sysid")):
        return MotionSafetyScope.CALIBRATION
    return MotionSafetyScope(inherited if inherited is not None else task_scope.get())


@contextmanager
def visual_grasp_scope():
    token = task_scope.set(MotionSafetyScope.GRASP)
    try:
        yield
    finally:
        task_scope.reset(token)


def graph_scope(plugins):
    ids = set(plugins)
    if any((s or "").startswith("grasp.") for s in ids):
        return MotionSafetyScope.GRASP
    if ids.intersection({"calibration.auto_gravity_friction", "calibration.dynamic_sdp_sysid",
                         "calibration.gravity_comp_test"}):
        return MotionSafetyScope.CALIBRATION
    return task_scope.get()


RIGHT_LIMIT = 0.340
MARGIN = 0.020  # minimum inboard planning reserve, never an outward allowance
SIGNS = np.array(list(itertools.product((-1., 1.), repeat=3)))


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
        self.accepted = False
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
            if m.body(b).name.startswith("attach_") and m.body(b).name != "attach_sen0705_tactile_pads":
                # Extra conservative proxy around simplified wrist mount, including cable exit.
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
        urdf = resolve_asset_path(robot.assets.urdf)
        fingerprint = hashlib.sha256()
        for data in (path.read_bytes(), urdf.read_bytes(), obj.m.mesh_vert.tobytes(),
                     obj.offset.tobytes(), str(robot.assets.compiled_hash).encode(),
                     robot.urdf_variant.encode(), str(robot.control_hz).encode()):
            fingerprint.update(data)
        # Changing payload, offsets or a camera mount invalidates commissioning.
        fingerprint.update(repr((robot.mit_v15.gravity_payload_mass_kg,
                                 robot.mit_v15.gravity_payload_com_link6_m,
                                 robot.end_effector.open_deg, robot.end_effector.closed_deg,
                                 [(m.name, m.motor_id, m.model, m.torque_soft_nm, m.torque_hard_nm) for m in robot.motors],
                                 RIGHT_LIMIT)).encode())
        obj.signature = fingerprint.hexdigest()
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
            float(robot.end_effector.open_deg),
            float(robot.end_effector.closed_deg),
            float(robot.mit_v15.gravity_payload_mass_kg),
            tuple(float(x) for x in robot.mit_v15.gravity_payload_com_link6_m),
            tuple((m.name, m.motor_id, m.model, float(m.torque_soft_nm), float(m.torque_hard_nm)) for m in robot.motors),
        )

    def check_acceptance(self, robot):
        """Only a local commissioning record for the exact physical configuration permits a protected task."""
        path = get_assets_root() / "calibrations" / robot.robot_id / "right_wall_acceptance.json"
        if not path.is_file():
            self.accepted = False
            return False
        try:
            rec = json.loads(path.read_text())
            if not getattr(self, "asset_pair_ok", False) or rec["signature"] != self.signature or not self.signature or not robot.assets.compiled_hash:
                self.accepted = False
                return False
            if not all(rec[k] is True for k in ("minus_y_confirmed","envelope_confirmed","loaded_stop_verified")):
                self.accepted = False
                return False
            raw_vals = [rec[k] for k in ("margin_m", "latency_s", "min_decel_rad_s2")]
            if any(isinstance(v, bool) for v in raw_vals):
                self.accepted = False
                return False
            margin, delay, decel = (float(v) for v in raw_vals)
            if not (MARGIN <= margin < RIGHT_LIMIT and .025 <= delay <= .5 and 0 < decel <= 4):
                self.accepted = False
                return False
            self.margin, self.delay, self.decel = margin, delay, decel
            self.accepted = True
        except (OSError, KeyError, TypeError, ValueError):
            self.accepted = False
            return False
        return True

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
        reserve = self.margin if margin is None else max(self.margin, margin)
        a, b = np.asarray(a, float), np.asarray(b, float)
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
        for i, point in enumerate(points):
            q = np.asarray(point, float)[:6]
            if not self.segment_safe(prev, q):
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
