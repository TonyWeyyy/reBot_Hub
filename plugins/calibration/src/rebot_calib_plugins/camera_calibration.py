"""Physical checkerboard calibration and shared hand-eye capture checks."""
import time
import cv2
import numpy as np
from rebot_contracts.camera_binding import camera_intrinsics, save_intrinsics


class Checkerboard:
    pattern = (9, 6)

    def __init__(self, camera, square_mm):
        if not 5 <= square_mm <= 80:
            raise ValueError("请填写实测方格边长（5–80 mm）")
        self.key = (camera.serial, camera.width, camera.height, square_mm)
        self.points = []
        self.cells = set()
        self.size = (camera.width, camera.height)

    def capture(self, rgb):
        if rgb.shape[:2][::-1] != self.size:
            raise ValueError("图像分辨率变化，请重新采集")
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        ok, corners = cv2.findChessboardCornersSB(gray, self.pattern)
        if not ok:
            raise ValueError("请完整展示 10×7 格棋盘，避免反光或裁切")
        if len(self.points) >= 40:
            raise ValueError("已采满 40 组，请求解或重新采集")
        if any(np.linalg.norm(corners - p, axis=2).mean() < 12 for p in self.points):
            raise ValueError("视角重复，请改变棋盘位置、距离或倾角")
        self.points.append(corners)
        u, v = corners.reshape(-1, 2).mean(axis=0) / self.size
        self.cells.add((int(3*u), int(3*v)))

    def solve(self, cam):
        if self.key[:3] != (cam.serial,cam.width,cam.height):
            raise ValueError("相机或分辨率改变，请重新采集")
        if len(self.points) < 12 or len(self.cells) < 5:
            raise ValueError("至少采集 12 个不同角度，棋盘中心覆盖九宫格中至少 5 格")
        obj = np.zeros((54, 3), np.float32)
        obj[:, :2] = np.mgrid[:9, :6].T.reshape(-1, 2) * (self.key[-1] / 1000.)
        rms, K, d, poses, _ = cv2.calibrateCamera([obj]*len(self.points), self.points, self.size, None, None)
        normals = np.asarray([cv2.Rodrigues(r)[0][:2, 2] for r in poses])
        if np.linalg.svd(normals - normals.mean(0), compute_uv=False)[1] < .25:
            raise ValueError("棋盘倾角变化不足，请分别绕水平轴和竖直轴倾斜采集")
        return save_intrinsics(cam, dict(serial=cam.serial, width=cam.width, height=cam.height,
                               camera_matrix=K, dist_coeffs=d, rms_px=rms))


def physical_camera(profile, cam_id, mode):
    cam = next((c for c in profile.cameras if c.cam_id == cam_id and c.role == mode), None)
    if not cam or not cam.serial:
        raise ValueError("请绑定与标定模式对应的相机")
    intr = camera_intrinsics(cam)
    if cam.driver == "uvc" and intr is None:
        raise ValueError("外部 USB 相机缺少实测内参，请先完成棋盘格标定或导入匹配的 JSON")
    return cam, intr


def check_capture(det, st, meta, marker_id=None, previous=()):
    if not det or not det.get("detected") or (marker_id is not None and det["marker_id"] != marker_id):
        raise ValueError("请将同一个标记完整放在画面中，确认 ID 和绿框")
    if (not np.isfinite([det["area_ratio"],det["sharpness"],det["reproj_err_px"]]).all()
            or det["area_ratio"] < .001 or det["sharpness"] < 15 or det["reproj_err_px"] > 2):
        raise ValueError("标记过小、模糊或重投影误差过大，请靠近并调整角度")
    if (not st or not 0 <= time.monotonic_ns() - meta.monotonic_ns < 250_000_000
            or abs(st.monotonic_ns - meta.monotonic_ns) > 100_000_000
            or not np.isfinite(st.q_act_rad).all() or not np.all(np.abs(st.dq_act_rad_s) < .08)):
        raise ValueError("等待机械臂停稳及图像与关节反馈同步")
    if any(np.linalg.norm(np.subtract(st.q_act_rad, s["q_act_rad"])) < .045 for s in previous):
        raise ValueError("姿态重复，请改变高度和手腕倾角")
