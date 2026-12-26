"""Capture-local RGB-D fusion. Archived maps never enter the live control channel."""
import base64
import json
import time
import uuid

import cv2
import numpy as np
from scipy.spatial import cKDTree
from rebot_contracts import get_assets_root, ObstacleBox, ObstacleSphere
from rebot_contracts.workspace import RightWall


def path_for(robot, simulated):
    name = "simulation" if simulated else "physical"
    return get_assets_root() / "scans" / robot.robot_id / f"latest_{name}.json"


def load_scan(robot, simulated):
    path = path_for(robot, simulated)
    if not path.is_file():
        return dict(ok=False, count=0, source="no_scan")
    return json.loads(path.read_text())


class SceneMap:
    def __init__(self, robot, simulated):
        self.robot, self.simulated = robot, simulated
        self.wall = None if simulated else RightWall.from_robot(robot)
        self.clouds, self.views = [], []
        sh = robot.safety_shield
        self.low, self.high = np.array(sh.workspace_min_m), np.array(sh.workspace_max_m)
        self.table = sh.table_z_m
        self.low[2] = self.table - .01

    def add(self, frame, state):
        if frame is None or frame[1] is None or state is None:
            raise ValueError("未收到 RGB-D 或关节反馈，请检查相机")
        rgb, depth, m = frame
        T = np.asarray(m.t_cam2base_flat16).reshape(4,4)
        if not self.simulated and (self.robot.calibration_status.handeye_stale or
                abs(m.monotonic_ns-state.monotonic_ns) > 100_000_000 or np.allclose(T, np.eye(4))
                or not 0 <= time.monotonic_ns()-m.monotonic_ns < 250_000_000
                or not np.all(np.abs(state.dq_act_rad_s) < .08)):
            raise ValueError("视点未停稳、标定失效或时间不同步，未更新避障模型")
        if (not np.isfinite(T).all() or not np.allclose(T[:3,:3].T @ T[:3,:3],np.eye(3),atol=1e-4)
                or not np.isclose(np.linalg.det(T[:3,:3]),1,atol=1e-4) or min(m.fx,m.fy)<=0):
            raise ValueError("相机参数无效")
        z = cv2.medianBlur(depth.astype(np.float32), 3)
        mask = np.isfinite(depth) & (np.abs(z-depth) < .012) & (z>m.depth_valid_min_m) & (z<m.depth_valid_max_m)
        v,u = np.nonzero(mask[::3,::3])
        v,u = v*3,u*3
        d = z[v,u]
        xyz = np.column_stack(((u-m.cx)*d/m.fx, (v-m.cy)*d/m.fy, d)) @ T[:3,:3].T + T[:3,3]
        keep = ((xyz>=self.low) & (xyz<=self.high)).all(1)
        if self.wall is not None:
            wall = self.wall
            data = wall.mj.MjData(wall.m)
            data.qpos[wall.idx] = np.asarray(state.q_act_rad) + wall.offset
            wall.mj.mj_kinematics(wall.m, data)
            for body, vertices in wall.parts:
                local = (xyz-data.xpos[body]) @ data.xmat[body].reshape(3,3)
                keep &= ~((local >= vertices.min(0)-.006) & (local <= vertices.max(0)+.006)).all(1)
        if np.count_nonzero(keep)<80:
            raise ValueError("桌面有效点过少，请调整视点后重新扫描")
        self.clouds.append(np.column_stack((xyz[keep],rgb[v[keep],u[keep]])))
        self.views.append(T[:3,3].tolist())

    def fuse(self):
        cloud = np.vstack(self.clouds)
        _, inv = np.unique(np.floor(cloud[:,:3]/.005).astype(int),axis=0,return_inverse=True)
        inv = inv.ravel()
        avg = np.column_stack([np.bincount(inv,weights=c)/np.bincount(inv) for c in cloud.T])
        valid = cKDTree(avg[:,:3]).query_ball_point(avg[:,:3],.014,return_length=True) >= 3
        self.xyz, self.rgb = avg[valid,:3], avg[valid,3:]
        if len(self.xyz) < 80:
            raise ValueError("融合后有效点过少，保留上次扫描")
        # Unknown cells denote missing observations, never free space.
        cells = np.floor((self.xyz[:,:2]-self.low[:2])/.05).astype(int)
        seen = set(map(tuple,cells))
        self.unseen = [[*(self.low[:2]+(np.array(ij)+.5)*.05), self.table]
                       for ij in np.ndindex(*np.ceil((self.high-self.low)[:2]/.05).astype(int)) if ij not in seen]

    def geometry(self, objects, expires):
        above = self.xyz[self.xyz[:,2] > self.table+.018]
        for obj in objects:
            within = np.abs(above - obj.position_base_m) <= np.asarray(obj.size_3d_m)*.5+.01
            above = above[~within.all(1)]
        if not len(above):
            return [], []
        indices = np.floor((above[:,:2]-self.low[:2])/.012).astype(int)
        grid = np.zeros(indices.max(0)+1, np.uint8)
        grid[tuple(indices.T)] = 1
        _, labels = cv2.connectedComponents(grid)
        ids = labels[tuple(indices.T)]
        boxes, spheres = [], []
        for key in np.unique(ids):
            points = above[ids==key]
            if len(points)<12:
                continue
            lo, hi = points.min(0), points.max(0)
            lo[2] = self.table
            center, extent = (lo+hi)/2, (hi-lo)/2+.01
            label = f"未分类障碍 {key}"
            boxes.append(ObstacleBox(label=label, center_m=center,half_extents_m=extent,expires_monotonic_ns=expires))
            spheres.append(ObstacleSphere(label=label,center_m=center,radius_m=float(np.linalg.norm(extent))))
        return boxes, spheres

    def archive(self, field, objects):
        indices = np.linspace(0,len(self.xyz)-1,min(len(self.xyz),24000),dtype=int)
        points = self.xyz[indices].astype("<f4")
        colors = self.rgb[indices].astype(np.uint8)
        record = dict(ok=True,count=len(points),frame="base",timestamp=time.time(),
                      source="simulation_scan" if self.simulated else "archived_scan",
                      positions_b64=base64.b64encode(points.tobytes()).decode(),
                      colors_b64=base64.b64encode(colors.tobytes()).decode(),
                      views=self.views,unseen=self.unseen, obstacles=field,
                      objects=[o.model_dump(mode="json") for o in objects])
        path = path_for(self.robot, self.simulated)
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(record,allow_nan=False))
        tmp.replace(path)
