"""Hardware-specific hand-eye records, independent of the legacy latest-file view."""
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
import yaml

from .env_guard import get_assets_root


def _identity(profile, camera):
    return dict(cam_id=camera.cam_id, role=camera.role, driver=camera.driver,
                serial=camera.serial, mount=profile.assembly.wrist_mount,
                assembly_hash=profile.primary_robot().assets.compiled_hash)


def _path(identity):
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return get_assets_root() / "calibrations" / "handeye" / "bindings" / f"{key}.json"


def bind_handeye(profile, result):
    """Publish only accepted physical solves with an unambiguous camera identity."""
    cam = next((c for c in profile.cameras if c.cam_id == result.cam_id), None)
    if not cam or not cam.serial or not result.calibrated or not result.saved_to_shared or not result.snapshot_path:
        return False
    raw = yaml.safe_load(Path(result.snapshot_path).read_text())
    if (raw.get("is_simulated") or raw.get("data_source") == "sim_synthetic"
            or raw.get("camera_serial") != cam.serial or raw.get("mode") != cam.role
            or raw.get("cam_id") != cam.cam_id or raw.get("grade") == "FAIL"):
        return False
    if cam.driver == "uvc" and (not raw.get("intrinsics") or raw["intrinsics"] != camera_intrinsics(cam)):
        return False
    identity = _identity(profile, cam)
    if not identity["assembly_hash"]:
        return False
    dst = _path(identity)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(f".{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps({"identity": identity, "result": raw}, allow_nan=False))
    tmp.replace(dst)
    return True


def bound_handeye(profile, cam):
    identity = _identity(profile, cam)
    if not cam.serial or not identity["assembly_hash"]:
        return None
    try:
        record = json.loads(_path(identity).read_text())
        if record["identity"] != identity:
            return None
        raw = record["result"]
        if cam.driver == "uvc" and (not raw.get("intrinsics") or raw["intrinsics"] != camera_intrinsics(cam)):
            return None
        key = "t_cam2tcp_4x4" if cam.role == "eye_in_hand" else "t_cam2base_4x4"
        t = np.asarray(raw[key], dtype=float)
        if (raw.get("is_simulated") or raw.get("camera_serial") != cam.serial or
                t.shape != (4, 4) or not np.isfinite(t).all() or
                not np.allclose(t[3], [0, 0, 0, 1]) or
                not np.allclose(t[:3,:3].T @ t[:3,:3], np.eye(3), atol=1e-4) or
                np.linalg.det(t[:3,:3]) < 0):
            return None
        return raw
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _intrinsic_path(cam):
    key = hashlib.sha256(json.dumps([cam.serial, cam.width, cam.height]).encode()).hexdigest()
    return get_assets_root() / "calibrations" / "intrinsics" / (key + ".json")


def camera_intrinsics(cam):
    if not cam or not cam.serial or cam.driver != "uvc":
        return None
    try:
        raw = json.loads(_intrinsic_path(cam).read_text())
        return validate_intrinsics(cam, raw)
    except (OSError, ValueError, TypeError, KeyError):
        return None


def validate_intrinsics(cam, raw):
    if not cam.serial or (raw.get("serial"), raw.get("width"), raw.get("height")) != (cam.serial, cam.width, cam.height):
        raise ValueError("内参序列号或分辨率与相机不一致")
    K = np.asarray(raw["camera_matrix"], dtype=float)
    d = np.asarray(raw["dist_coeffs"], dtype=float).reshape(-1)
    if (K.shape != (3, 3) or not np.isfinite(K).all() or len(d) not in (4, 5, 8, 12, 14)
            or not np.isfinite(d).all() or not np.allclose(K[2], [0, 0, 1])
            or not np.allclose([K[0, 1], K[1, 0]], 0)
            or min(K[0, 0], K[1, 1]) <= 0 or not 0 < K[0, 2] < cam.width or not 0 < K[1, 2] < cam.height):
        raise ValueError("内参矩阵或畸变参数无效")
    rms = raw.get("rms_px")
    if rms is not None and not 0 <= float(rms) <= 1.0:
        raise ValueError("重投影误差超过 1 px，请重新采集清晰图像")
    return dict(serial=cam.serial, width=cam.width, height=cam.height, camera_matrix=K.tolist(),
                dist_coeffs=d.tolist(), rms_px=None if rms is None else float(rms))


def save_intrinsics(cam, data):
    record = validate_intrinsics(cam, data)
    dest = _intrinsic_path(cam)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(f".{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(record, allow_nan=False))
    tmp.replace(dest)
    return record
