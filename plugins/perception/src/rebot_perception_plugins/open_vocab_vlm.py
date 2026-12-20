"""Open-Vocabulary VLM 3D Object Detector (Qwen3-VL / Gemini / DashScope) with metric depth back-projection & HSV fallback."""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from rebot_contracts import (
    DetectedObject,
    PluginArchetype,
    PluginManifest,
    PluginRuntimeSpec,
    RiskTier,
)
from rebot_core import CallablePlugin, PluginExecutionContext, PluginRegistry, PluginResult

from .detector_3d import detect_scene_objects


def _load_saved_vlm_keys() -> dict[str, dict[str, Any]]:
    cfg_path = Path.home() / ".config" / "rebot_hub" / "llm_keys.json"
    if not cfg_path.is_file():
        return {}
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _resolve_key(saved: dict[str, dict[str, Any]], provider_id: str, *env_vars: str) -> str:
    for ev in env_vars:
        val = os.environ.get(ev, "").strip()
        if val:
            return val
    entry = saved.get(provider_id)
    if isinstance(entry, dict):
        return str(entry.get("api_key", "")).strip()
    return ""


def _parse_vlm_boxes(raw_text: str) -> list[dict[str, Any]]:
    """Extract JSON array of {box_2d:[ymin,xmin,ymax,xmax], label, fragility_hint} from VLM output."""
    m = re.search(r"\[[\s\S]*\]", raw_text)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
        return [x for x in arr if isinstance(x, dict) and isinstance(x.get("box_2d"), list) and len(x["box_2d"]) == 4]
    except Exception:
        return []


def _query_vlm_2d_boxes(rgb: np.ndarray, query: str) -> tuple[list[dict[str, Any]], str]:
    """Query local vLLM (Qwen3-VL-32B) or Gemini/DashScope for open-vocabulary 2D bounding boxes."""
    ok_enc, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok_enc:
        return [], "encode_failed"
    b64_img = base64.b64encode(buf.tobytes()).decode("ascii")
    prompt = (
        f"Locate '{query or 'all graspable tabletop objects'}' in this robot wrist camera image. "
        'Return ONLY a JSON array of objects: [{"label":"name","box_2d":[ymin,xmin,ymax,xmax],"fragility_hint":"L2_fragile|L3_soft|L4_standard"}] '
        "where coordinates are normalized 0..1000."
    )

    saved_keys = _load_saved_vlm_keys()

    # 1. Prefer Google Gemini 4 Hydrogen (Interactions API) if GEMINI_API_KEY is configured
    gemini_key = _resolve_key(saved_keys, "gemini", "GEMINI_API_KEY", "GOOGLE_API_KEY")
    if gemini_key:
        try:
            from google import genai

            client = genai.Client(api_key=gemini_key)
            interaction = client.interactions.create(
                model="gemini-4-hydrogen",
                input=[
                    {"type": "text", "text": prompt},
                    {"type": "image", "data": b64_img, "mime_type": "image/jpeg"},
                ],
                store=False,
            )
            boxes = _parse_vlm_boxes(str(getattr(interaction, "output_text", "") or ""))
            if boxes:
                return boxes, "vlm:gemini-4-hydrogen"
        except Exception:
            pass

    # 2. Prefer local Qwen3-VL-32B vLLM or OpenAI-compatible 2026 VLM (DeepSeek / Kimi / DashScope / Zhipu / Doubao / OpenAI)
    vllm_url = os.environ.get("REBOT_VLLM_URL", "http://127.0.0.1:8000/v1")
    local_vlm_enabled = os.environ.get("REBOT_ENABLE_VLM_PERCEPTION", "0").strip() == "1"
    provider_fallbacks = (
        (_resolve_key(saved_keys, "dashscope", "DASHSCOPE_API_KEY"), "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", "qwen3-vl-235b-a22b-instruct"),
        (_resolve_key(saved_keys, "kimi", "MOONSHOT_API_KEY", "KIMI_API_KEY"), "https://api.moonshot.cn/v1/chat/completions", "k3.1-pro"),
        (_resolve_key(saved_keys, "zhipu", "ZHIPU_API_KEY"), "https://open.bigmodel.cn/api/paas/v4/chat/completions", "glm-5.4"),
        (_resolve_key(saved_keys, "doubao", "ARK_API_KEY", "DOUBAO_API_KEY"), "https://ark.cn-beijing.volces.com/api/v3/chat/completions", "doubao-seed-2-1-pro-260915"),
        (_resolve_key(saved_keys, "openai", "OPENAI_API_KEY"), "https://api.openai.com/v1/chat/completions", "gpt-6.1-terra"),
        (_resolve_key(saved_keys, "deepseek", "DEEPSEEK_API_KEY"), "https://api.deepseek.com/v1/chat/completions", "deepseek-flash"),
    )
    selected_cloud = next(((k, ep, mdl) for k, ep, mdl in provider_fallbacks if k), None)
    if local_vlm_enabled or selected_cloud is not None:
        try:
            import urllib.request

            endpoint = f"{vllm_url.rstrip('/')}/chat/completions"
            headers = {"Content-Type": "application/json"}
            model = os.environ.get("REBOT_VLLM_MODEL", "Qwen/Qwen3-VL-32B-Instruct-AWQ")
            if selected_cloud is not None and not local_vlm_enabled:
                api_key, endpoint, model = selected_cloud
                headers["Authorization"] = f"Bearer {api_key.strip()}"
            body = json.dumps(
                {
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                            ],
                        }
                    ],
                    "max_tokens": 512,
                }
            ).encode("utf-8")
            req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                content = data["choices"][0]["message"]["content"]
                boxes = _parse_vlm_boxes(str(content))
                if boxes:
                    return boxes, f"vlm:{model}"
        except Exception:
            pass
    return [], "hsv_fallback"


def detect_open_vocab_3d(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Open-vocabulary VLM 2D grounding -> metric Gemini 305/2 depth back-projection -> base_link 3D objects."""
    cam_id = str(params.get("cam_id", "wrist_rgbd"))
    query = str(params.get("query", "")).strip()
    frame = ctx.bridge.read_camera(cam_id)
    if frame is None:
        return detect_scene_objects(ctx, params)

    rgb, depth_m, meta = frame
    h, w = rgb.shape[:2]
    # Support explicit injected test boxes or live VLM boxes
    injected = params.get("vlm_boxes")
    if isinstance(injected, list) and injected:
        raw_boxes, backend_used = injected, "vlm:injected"
    else:
        raw_boxes, backend_used = _query_vlm_2d_boxes(rgb, query)

    if not raw_boxes:
        res = detect_scene_objects(ctx, params)
        res.data["detector_backend"] = backend_used
        return res

    T_cam2base = np.asarray(meta.t_cam2base_flat16, dtype=np.float64).reshape(4, 4)
    is_mock_sensors = bool(getattr(ctx.bridge, "mock_sensors", True))
    objects: list[DetectedObject] = []
    for idx, item in enumerate(raw_boxes[:8], start=1):
        ymin, xmin, ymax, xmax = [float(v) for v in item["box_2d"][:4]]
        x1 = int(np.clip(xmin / 1000.0 * w, 0, w - 1))
        y1 = int(np.clip(ymin / 1000.0 * h, 0, h - 1))
        x2 = int(np.clip(xmax / 1000.0 * w, x1 + 4, w))
        y2 = int(np.clip(ymax / 1000.0 * h, y1 + 4, h))

        z_cam: float | None = None
        if depth_m is not None:
            # Sample inner 60% of VLM box to avoid background table spillover at box edges
            ix1 = x1 + max(0, (x2 - x1) // 5)
            ix2 = max(ix1 + 2, x2 - (x2 - x1) // 5)
            iy1 = y1 + max(0, (y2 - y1) // 5)
            iy2 = max(iy1 + 2, y2 - (y2 - y1) // 5)
            patch = depth_m[iy1:iy2, ix1:ix2]
            valid = patch[np.isfinite(patch) & (patch >= meta.depth_valid_min_m) & (patch <= meta.depth_valid_max_m)]
            if valid.size < 8:
                patch = depth_m[y1:y2, x1:x2]
                valid = patch[np.isfinite(patch) & (patch >= meta.depth_valid_min_m) & (patch <= meta.depth_valid_max_m)]
            if valid.size >= 8:
                z_cam = float(np.median(valid))
        if z_cam is None:
            if not is_mock_sensors:
                continue
            z_cam = 0.36

        cx_px = 0.5 * (x1 + x2)
        cy_px = 0.5 * (y1 + y2)
        x_cam = (cx_px - meta.cx) * z_cam / max(meta.fx, 1.0)
        y_cam = (cy_px - meta.cy) * z_cam / max(meta.fy, 1.0)
        p_base = (T_cam2base @ np.array([x_cam, y_cam, z_cam, 1.0], dtype=np.float64))[:3]
        sx = float(np.clip((x2 - x1) * z_cam / max(meta.fx, 1.0), 0.025, 0.25))
        sy = float(np.clip((y2 - y1) * z_cam / max(meta.fy, 1.0), 0.025, 0.25))
        sz = float(np.clip(0.5 * (sx + sy), 0.025, 0.22))

        objects.append(
            DetectedObject(
                obj_id=idx,
                label=str(item.get("label") or query or f"object_{idx}"),
                color_tag="vlm",
                confidence=round(float(item.get("confidence", 0.92)), 3),
                bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                position_base_m=(round(float(p_base[0]), 4), round(float(p_base[1]), 4), round(float(p_base[2]), 4)),
                size_3d_m=(round(sx, 4), round(sy, 4), round(sz, 4)),
                fragility_hint=str(item.get("fragility_hint", "L4_standard")),
                freshness_s=0.0,
            )
        )

    ctx.belief.update_detections(objects)
    return PluginResult(
        ok=True,
        summary=f"Open-Vocab VLM ({backend_used}) localized {len(objects)} 3D object(s) for '{query or 'scene'}'",
        data={
            "detector_backend": backend_used,
            "query": query,
            "count": len(objects),
            "objects": [o.model_dump(mode="json") for o in objects],
        },
    )


def register_open_vocab_plugin(registry: PluginRegistry) -> list[str]:
    manifest = PluginManifest(
        id="perception.detect_open_vocab",
        version="0.1.0",
        domain="perception",
        archetype=PluginArchetype.SYNC_TOOL,
        description="Open-vocabulary VLM 2D grounding + Gemini 305/2 metric depth back-projection into base_link 3D (auto HSV fallback).",
        runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
        inputs=["cam_id", "query", "vlm_boxes"],
        outputs=["objects", "detector_backend"],
        risk_tier=RiskTier.L0_READONLY,
    )
    registry.register(CallablePlugin(manifest, detect_open_vocab_3d))
    return [manifest.id]
