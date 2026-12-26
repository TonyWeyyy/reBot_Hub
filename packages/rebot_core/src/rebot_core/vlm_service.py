"""Unified VLM Set-of-Mark (SoM) semantic & fragility classifier for tabletop sorting.

Auto-connects to:
1. Running local vLLM Qwen3-VL server (OpenAI-compatible `http://127.0.0.1:8000/v1`)
2. Configured cloud VLM (Gemini / DashScope / OpenAI-compatible) if API key present
3. Upgraded deterministic rule + geometry/material fragility fallback (never fails offline)

Also exposes a managed one-click launcher for local Qwen3-VL using
`/home/tony/miniforge3/envs/vllm-vlm`.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_VLLM_URL = os.environ.get("REBOT_LOCAL_VLM_URL", "http://127.0.0.1:8000/v1")
DEFAULT_VLLM_PYTHON = os.environ.get("REBOT_VLLM_PYTHON", "/home/tony/miniforge3/envs/vllm-vlm/bin/python")
DEFAULT_VLLM_LAUNCHER = os.environ.get(
    "REBOT_VLLM_LAUNCHER",
    "/home/tony/wey/rebot_developer/rebot_vlm_tactile_grasp/scripts/start_local_qwen3_vl_32b.sh",
)

_FRAGILE_KEYWORDS = (
    "glass", "cup", "mug", "egg", "fruit", "apple", "banana", "orange", "strawberry",
    "ceramic", "bowl", "plate", "flower", "cake", "bread", "soft", "sponge", "paper",
    "杯", "玻璃", "蛋", "水果", "碗", "软", "易碎", "纸", "花", "面包",
)
_HEAVY_RIGID_KEYWORDS = (
    "can", "bottle", "tool", "wrench", "hammer", "metal", "wood", "block", "cube", "box",
    "罐", "瓶", "工具", "金属", "方块", "盒",
)


def classify_objects_rule_fallback(
    objects: list[dict[str, Any]],
    zones: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic semantic + fragility + zone assignment fallback."""
    assignments: list[dict[str, Any]] = []
    zone_list = list(zones or [])
    for idx, obj in enumerate(objects):
        lbl = str(obj.get("label") or "").lower()
        name_l = f"{lbl} {obj.get('color_tag', '')}".lower()
        is_fragile = any(k in name_l for k in _FRAGILE_KEYWORDS)
        is_rigid = any(k in name_l for k in _HEAVY_RIGID_KEYWORDS) and not is_fragile
        category = "fragile" if is_fragile else ("rigid" if is_rigid else "general")
        chosen_zone = zone_list[0] if zone_list else None
        if len(zone_list) > 1:
            for z in zone_list:
                z_txt = f"{z.get('name', '')} {z.get('label', '')} {z.get('category_hint', '')}".lower()
                if category == "fragile" and any(k in z_txt for k in ("fragile", "soft", "易碎", "软", "杯")):
                    chosen_zone = z
                    break
                if category == "rigid" and any(k in z_txt for k in ("rigid", "tool", "hard", "硬", "工具", "盒")):
                    chosen_zone = z
                    break
            else:
                chosen_zone = zone_list[idx % len(zone_list)]
        assignments.append(
            {
                "obj_id": obj.get("obj_id", idx),
                "label": obj.get("label", "object"),
                "category": category,
                "fragile": bool(is_fragile),
                "use_compliant_place": bool(is_fragile),
                "recommended_force_tier": "auto",
                "target_zone_id": chosen_zone.get("zone_id") if chosen_zone else "",
                "target_zone_name": (chosen_zone.get("name") or chosen_zone.get("label") or "默认区") if chosen_zone else "默认区",
                "reason": f"规则推理：{category}" + ("（柔顺轻放）" if is_fragile else "（自动刚度探测）"),
            }
        )
    return {"ok": True, "source": "rule_fallback", "assignments": assignments}


class VLMService:
    """Thread-safe SoM VLM reasoning client + optional local vLLM Qwen3-VL launcher."""

    def __init__(self, vllm_url: str = DEFAULT_VLLM_URL) -> None:
        self.vllm_url = vllm_url.rstrip("/")
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[str] | None = None
        self._last_error = ""
        self._health_cache = (0.,{})
        self._inference = threading.BoundedSemaphore(1)

    def assess_physical_grasp(self, label, size_3d_m=None, rgb_u8=None, *, timeout_s=1.85):
        """One deadline across providers. A late worker has no reference to a live grasp."""
        from rebot_contracts import GraspPrior

        name = label.lower()
        fragile = any(k in name for k in _FRAGILE_KEYWORDS)
        tiny = bool(size_3d_m is not None and min(size_3d_m) < 0.025)
        rigid = any(k in name for k in _HEAVY_RIGID_KEYWORDS)
        fallback = GraspPrior(
            firmness=0.15 if fragile or tiny else 0.6 if rigid else 0.35,
            fragility=4 if fragile or tiny else 3,
        )
        if timeout_s <= 0 or not self._inference.acquire(False):
            return fallback
        done = threading.Event()
        result = []
        deadline = time.monotonic() + min(1.85, timeout_s)

        def request():
            try:
                if self._health_cache[0] < time.monotonic():
                    self._health_cache = (time.monotonic() + 5, self.health_local(0.25))
                models = self._health_cache[1].get("models") or []
                providers = [("local", self.vllm_url, "", models[0])] if models else []
                # Cloud is opt-in even when credentials are present.
                if os.getenv("REBOT_GRASP_CLOUD") == "1":
                    for name, url, key, model in (
                        (
                            "dashscope",
                            "https://dashscope.aliyuncs.com/compatible-mode/v1",
                            "DASHSCOPE_API_KEY",
                            "qwen-vl-plus",
                        ),
                        (
                            "gemini",
                            "https://generativelanguage.googleapis.com/v1beta/openai",
                            "GEMINI_API_KEY",
                            "gemini-2.5-flash",
                        ),
                        (
                            "openai",
                            os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                            "OPENAI_API_KEY",
                            os.getenv("REBOT_GRASP_MODEL", "gpt-4o-mini"),
                        ),
                    ):
                        if os.getenv(key) and url.startswith("https://"):
                            providers.append((name, url, os.environ[key], model))
                content = [
                    dict(
                        type="text",
                        text="Estimate physical properties. Return only JSON with firmness (0..1), fragility (integer 1..5, 5 most fragile), friction_mu (0.1..1). Object: "
                        + json.dumps([label, size_3d_m]),
                    )
                ]
                if rgb_u8 is not None and providers:
                    import cv2

                    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))
                    if ok:
                        content.append(
                            dict(
                                type="image_url",
                                image_url=dict(
                                    url="data:image/jpeg;base64," + base64.b64encode(buf).decode()
                                ),
                            )
                        )
                for source, url, key, model in providers:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        headers = {"Content-Type": "application/json"}
                        if key:
                            headers["Authorization"] = "Bearer " + key
                        req = urllib.request.Request(
                            url.rstrip("/") + "/chat/completions",
                            json.dumps(
                                dict(
                                    model=model,
                                    messages=[dict(role="user", content=content)],
                                    temperature=0,
                                    max_tokens=120,
                                )
                            ).encode(),
                            headers,
                        )
                        with urllib.request.urlopen(req, timeout=min(remaining, 1.1)) as resp:
                            raw = json.loads(resp.read(65536))["choices"][0]["message"]["content"]
                        obj = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
                        result.append(
                            GraspPrior(
                                source=source,
                                firmness=obj["firmness"],
                                fragility=max(fallback.fragility, obj["fragility"]),
                                friction_mu=obj["friction_mu"],
                            )
                        )
                        return
                    except (ValueError, TypeError, KeyError, IndexError, OSError):
                        continue
            finally:
                self._inference.release()
                done.set()

        threading.Thread(target=request, daemon=True, name="grasp-prior").start()
        return result[0] if done.wait(max(0, deadline - time.monotonic())) and result else fallback

    def health_local(self, timeout_s: float = 0.4) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.vllm_url}/models", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("id", "") for m in (data.get("data") or [])]
                return {"online": True, "models": models, "url": self.vllm_url}
        except Exception as exc:
            return {"online": False, "models": [], "url": self.vllm_url, "error": str(exc)}

    def status_dict(self) -> dict[str, Any]:
        h = self.health_local(timeout_s=0.35)
        with self._lock:
            managed = self._proc is not None and self._proc.poll() is None
            return {
                "local_online": bool(h.get("online")),
                "local_models": h.get("models") or [],
                "local_url": self.vllm_url,
                "managed_running": managed,
                "launcher_exists": Path(DEFAULT_VLLM_LAUNCHER).is_file(),
                "python_exists": Path(DEFAULT_VLLM_PYTHON).is_file(),
                "last_error": self._last_error,
            }

    def start_local_qwen3_vl(self) -> dict[str, Any]:
        h = self.health_local(timeout_s=0.4)
        if h.get("online"):
            return {"ok": True, "already_running": True, **self.status_dict()}
        if not Path(DEFAULT_VLLM_LAUNCHER).is_file():
            err = f"未找到本地 Qwen3-VL 启动脚本: {DEFAULT_VLLM_LAUNCHER}"
            with self._lock:
                self._last_error = err
            return {"ok": False, "error": err, **self.status_dict()}
        with self._lock:
            try:
                self._proc = subprocess.Popen(
                    ["bash", DEFAULT_VLLM_LAUNCHER],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                self._last_error = ""
            except Exception as exc:
                self._last_error = str(exc)
                return {"ok": False, "error": str(exc), **self.status_dict()}
        return {"ok": True, "starting": True, **self.status_dict()}

    def stop_local_qwen3_vl(self) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=3.0)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                self._proc = None
        return {"ok": True, **self.status_dict()}

    def classify_sorting_som(
        self,
        *,
        objects: list[dict[str, Any]],
        zones: list[dict[str, Any]],
        rgb_u8: Any = None,
        instruction: str = "",
    ) -> dict[str, Any]:
        """Try local Qwen3-VL SoM inference; gracefully fall back to upgraded rule engine."""
        h = self.health_local(timeout_s=0.45)
        if h.get("online") and h.get("models"):
            model_id = str(h["models"][0])
            prompt = (
                "你是机械臂桌面分拣专家。请根据物体列表与目标分区，为每个物体输出严格 JSON 数组，"
                "每项包含 obj_id, category, fragile(bool), use_compliant_place(bool), target_zone_id, reason。\n"
                f"用户指令：{instruction or '智能分类收纳'}\n"
                f"物体：{json.dumps(objects, ensure_ascii=False)}\n"
                f"分区：{json.dumps(zones, ensure_ascii=False)}\n"
                "只返回 JSON 数组。"
            )
            content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            if rgb_u8 is not None:
                try:
                    import cv2

                    _, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                    content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                except Exception:
                    pass
            body = json.dumps(
                {"model": model_id, "messages": [{"role": "user", "content": content}], "temperature": 0.1, "max_tokens": 600}
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{self.vllm_url}/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=8.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    txt = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                    m = re.search(r"\[[\s\S]*\]", txt)
                    if m:
                        parsed = json.loads(m.group(0))
                        if isinstance(parsed, list) and parsed:
                            return {"ok": True, "source": "vlm_local", "model": model_id, "assignments": parsed}
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)

        return classify_objects_rule_fallback(objects, zones)
