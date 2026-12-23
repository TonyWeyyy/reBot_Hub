"""Offline hardware catalog, personal profiles and dry-run interference checks."""
from pathlib import Path
import re
import secrets
import tempfile

import mujoco
import yaml
from fastapi import HTTPException
from rebot_contracts import get_assets_root, get_hub_root, load_profile
from rebot_contracts.grippers import GRIPPERS
from rebot_urdf_studio import wrist, build_and_sync_profile
from rebot_urdf_studio.urdf_assembler import atomic_write


def combinations():
    pairs = [(m, d) for m, spec in wrist.MOUNTS.items() for d in spec.drivers] + [("none", None)]
    for key, jaw in GRIPPERS.items():
        prefix = "" if key == "tactile_gripper_v13" else key + "-"
        for mount, camera in pairs:
            yield dict(end_effector=key, gripper=jaw.name, tactile_pads=jaw.pads,
                       wrist_mount=mount, camera_model=camera,
                       camera=wrist.CAMERAS[camera][0] if camera else "无相机",
                       mount=wrist.MOUNTS[mount].name if camera else "无支架",
                       image=f"/wrist/{prefix}{mount}-{camera or 'none'}.png")


def personal():
    return get_assets_root() / "hardware_profiles"


def paths():
    return sorted((get_hub_root() / "configs/profiles").glob("*.yaml")) + sorted(personal().glob("user_*.yaml"))


def by_id(key):
    if not re.fullmatch("[a-zA-Z0-9_-]+", key):
        raise HTTPException(400, "无效档案 ID")
    for path in paths():
        if path.stem == key and not path.is_symlink():
            return path
    raise HTTPException(404, "档案不存在")


def manage(current, action, name, key):
    src = by_id(key) if key else None
    if action in ("rename", "delete", "save") and (not src or src.parent != personal()):
        raise HTTPException(409, "内置档案只读，请另存为")
    if action == "delete":
        if key == current.profile_id:
            raise HTTPException(409, "当前档案不能删除")
        src.unlink()
        return {"ok": True}
    if action not in ("rename", "copy", "save", "create"):
        raise HTTPException(400, "无效的档案操作")
    if not name.strip() or len(name) > 80:
        raise HTTPException(400, "请填写 1～80 字的档案名称")
    clone = load_profile(src) if src and action in ("copy", "rename") else current.model_copy(deep=True)
    if action in ("create", "copy"):
        key = "user_" + secrets.token_hex(8)
    clone.profile_id, clone.description = key, name.strip()
    for cam in clone.cameras:
        cam.device = ""
        if cam.mount_slot in ("front","side") and cam.driver == "uvc":
            cam.usb_port, cam.manual_bind_on_startup = "", True
    personal().mkdir(parents=True, exist_ok=True)
    atomic_write(personal() / (key + ".yaml"), yaml.safe_dump(
        clone.model_dump(mode="json"), allow_unicode=True, sort_keys=False).encode())
    if current.profile_id == key:
        current.description = clone.description
    return {"ok": True, "profile_id": key}


FIELD_LABELS = {
    "end_effector": "末端夹爪",
    "wrist_mount": "相机支架",
    "camera_model": "腕部相机",
    "tactile_pads": "触觉阵列",
    "wrist_xyz_m": "支架位置 (mm)",
    "wrist_rpy_rad": "支架姿态 (°)",
    "camera_mass_kg": "相机质量 (g)",
    "mount_mass_kg": "支架质量 (g)",
    "wrist_mass_kg": "相机与支架总重 (g)",
    "v13_finger_mass_kg": "单指质量 (g)",
    "custom_attachments": "自定义附件",
}

CALIB_LABELS = {
    "gravity": "重力补偿",
    "handeye": "手眼标定",
    "tactile": "触觉归零与双指核验",
    "mit_gains": "MIT kp/kd 增益",
    "gripper": "夹爪行程",
}

_REPRESENTATIVE_POSES: tuple[tuple[str, list[float] | None], ...] = (
    ("零位", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("HOME", None),
    ("屈肘", [0.0, 0.75, -1.25, 0.0, 0.65, 0.0]),
    ("俯腕", [0.0, 0.45, -0.85, 0.0, 1.35, 0.0]),
    ("侧伸", [0.85, 0.35, -0.65, 0.75, 0.60, 0.75]),
)


def _format_field_value(field: str, value) -> str:
    if value is None or value == "":
        return "预设/无"
    if field == "end_effector":
        jaw = GRIPPERS.get(value)
        return jaw.name if jaw else str(value)
    if field == "wrist_mount":
        if value == "none":
            return "无支架"
        spec = wrist.MOUNTS.get(value)
        return spec.name if spec else str(value)
    if field == "camera_model":
        spec = wrist.CAMERAS.get(value)
        return spec[0] if spec else str(value)
    if field == "tactile_pads":
        return "无触觉" if value == "none" else "双侧 SEN0705"
    if field == "wrist_xyz_m" and isinstance(value, (list, tuple)):
        return "[" + ", ".join(f"{float(v) * 1000:.2f}" for v in value) + "] mm"
    if field == "wrist_rpy_rad" and isinstance(value, (list, tuple)):
        import math
        return "[" + ", ".join(f"{math.degrees(float(v)):.2f}" for v in value) + "]°"
    if field.endswith("_kg"):
        return f"{float(value) * 1000:.2f} g"
    if field == "custom_attachments" and isinstance(value, list):
        if not value:
            return "无"
        return "、".join(str(a.get("name") or a.get("id")) for a in value)
    return str(value)


def _clamp_joints(model, q6: list[float]) -> list[float]:
    out = []
    for idx, val in enumerate(q6):
        v = float(val)
        if idx < model.njnt and model.jnt_limited[idx]:
            lo, hi = float(model.jnt_range[idx, 0]), float(model.jnt_range[idx, 1])
            v = max(lo, min(hi, v))
        out.append(v)
    return out


def collision_details(built, profile) -> list[dict]:
    """Check 5 representative poses x 3 gripper openings for custom CAD interference."""
    attachments = profile.assembly.custom_attachments
    if not attachments:
        return []
    model = mujoco.MjModel.from_xml_path(str(built.mjcf_path))
    data = mujoco.MjData(model)
    names = {f"attach_{a['id']}": a["id"] for a in attachments}
    solids = {i: model.body(model.geom_bodyid[i]).name for i in range(model.ngeom)
              if model.geom_contype[i] or model.geom_conaffinity[i]}
    home = list(profile.primary_robot().home_joints_rad[:6])
    hits: dict[tuple[str, str], dict] = {}
    for pose_name, raw_joints in _REPRESENTATIVE_POSES:
        joints = _clamp_joints(model, home if raw_joints is None else raw_joints)
        for mm in (0, 25, 50):
            data.qpos[:6] = joints
            if model.nq > 6:
                data.qpos[6:] = mm * 0.001
            mujoco.mj_forward(model, data)
            for i, a in solids.items():
                if a not in names:
                    continue
                for j, b in solids.items():
                    if a == b or (b in names and j < i):
                        continue
                    distance = float(mujoco.mj_geomDistance(model, data, i, j, 0.01, None))
                    if distance < -0.0001:
                        pen_mm = round(-distance * 1000.0, 2)
                        key = (a, b)
                        prev = hits.get(key)
                        if prev is None or pen_mm > prev["penetration_mm"]:
                            hits[key] = {
                                "attachment_id": names[a],
                                "body_a": a,
                                "body_b": b,
                                "pose": pose_name,
                                "opening_mm": mm,
                                "penetration_mm": pen_mm,
                                "label": f"{a} ↔ {b} · {pose_name} · 单侧 {mm} mm（穿入 {pen_mm:.2f} mm）",
                            }
    return list(hits.values())


def collisions(built, profile):
    """Backward-compatible list of conflict strings for custom CAD attachments."""
    return [d["label"] for d in collision_details(built, profile)]


def preview(current, candidate):
    before, after = current.assembly.model_dump(), candidate.assembly.model_dump()
    with tempfile.TemporaryDirectory(prefix="rebot_preview_") as tmp:
        check = candidate.model_copy(deep=True)
        built = build_and_sync_profile(check, output_base_dir=Path(tmp), save_snapshot=False)
        details = collision_details(built, check)
        hits = [d["label"] for d in details]
        status = check.primary_robot().calibration_status
        stale = {k.removesuffix("_stale") for k, v in status.model_dump().items() if k.endswith("_stale") and v}
        if check.assembly != current.assembly:
            stale.update(("gravity", "handeye", "mit_gains"))
            if check.assembly.end_effector != current.assembly.end_effector:
                stale.add("gripper")
                if check.primary_robot().end_effector.tactile_sensor:
                    stale.add("tactile")
                else:
                    stale.discard("tactile")
        if not check.primary_robot().end_effector.tactile_sensor:
            stale.discard("tactile")
        changes = {k: [before[k], v] for k, v in after.items() if before[k] != v}
        changes_readable = [
            {
                "field": k,
                "label": FIELD_LABELS.get(k, k),
                "before": _format_field_value(k, a),
                "after": _format_field_value(k, b),
            }
            for k, (a, b) in changes.items()
        ]
        stale_sorted = sorted(stale)
        return dict(
            ok=not hits,
            conflicts=hits,
            conflict_details=details,
            assembly_hash=built.assembled.assembly_hash,
            changes=changes,
            changes_readable=changes_readable,
            mass_kg=built.assembled.total_payload_mass_kg,
            com_m=built.assembled.payload_com_link6_m,
            recommended_calibrations=stale_sorted,
            recommended_calibrations_labels=[CALIB_LABELS.get(k, k) for k in stale_sorted],
            parity=built.parity.passed,
        )
