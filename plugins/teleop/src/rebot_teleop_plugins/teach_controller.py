"""Task-graph plugin entrypoints for interactive drag-teaching & named-path replay."""

from __future__ import annotations

from typing import Any

from rebot_contracts import (
    ExecutionMode,
    PluginArchetype,
    PluginManifest,
    PluginRuntimeSpec,
    RiskTier,
)
from rebot_core import CallablePlugin, PluginExecutionContext, PluginRegistry, PluginResult

_ACTIVE_TEACH_MANAGER: Any = None


def set_active_teach_manager(mgr: Any) -> None:
    """Bind the gateway's active KinestheticTeachManager so teach.* graph nodes share live state."""
    global _ACTIVE_TEACH_MANAGER
    _ACTIVE_TEACH_MANAGER = mgr


def get_active_teach_manager() -> Any:
    return _ACTIVE_TEACH_MANAGER


def teach_drag_session(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Plugin entrypoint for ``teach.drag_session`` (open/toggle/gripper/finish/discard)."""
    mgr = _ACTIVE_TEACH_MANAGER
    if mgr is None:
        return PluginResult(
            ok=False,
            summary="示教管理器尚未就绪，请在网关启动后重试。",
            error="teach_manager_unavailable",
        )
    action = str(params.get("action", "open")).strip().lower()
    source = str(params.get("source", "skill_graph")).strip() or "skill_graph"
    try:
        if action == "open":
            fps = params.get("fps")
            enable_evdev = params.get("enable_evdev")
            st = mgr.open_session(
                fps=float(fps) if fps is not None else None,
                enable_evdev=bool(enable_evdev) if enable_evdev is not None else None,
            )
            return PluginResult(
                ok=True,
                summary="已开启拖动示教（待命保位），按 Space 开始/暂停拖动，G 切换夹爪，Enter 结束并命名。",
                data={"free_teach": st, "state": st.get("state")},
            )
        if action == "toggle":
            res = mgr.toggle_drag_pause(source=source)
            return PluginResult(
                ok=bool(res.get("ok")),
                summary=f"拖动示教状态切换：{res.get('transition', 'debounced')}",
                data=res,
            )
        if action == "gripper":
            res = mgr.toggle_gripper(source=source)
            return PluginResult(
                ok=bool(res.get("ok")),
                summary=str(res.get("detail") or f"夹爪切换：{res.get('action', '')}"),
                data=res,
                error=str(res.get("error") or ""),
            )
        if action == "finish":
            res = mgr.finish_session(source=source)
            return PluginResult(
                ok=bool(res.get("ok")),
                summary="已结束拖动示教并锁臂，请为路径命名保存。",
                data=res,
            )
        if action == "discard":
            res = mgr.discard_session()
            return PluginResult(ok=bool(res.get("ok")), summary="已放弃当前示教草稿。", data=res)
        return PluginResult(
            ok=False,
            summary=f"不支持的示教动作: {action}",
            error="invalid_action",
        )
    except Exception as exc:
        return PluginResult(ok=False, summary=f"拖动示教操作失败：{exc}", error=str(exc))


def teach_replay_path(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Plugin entrypoint for ``teach.replay_path`` (runs a named taught path inside a Task Graph)."""
    mgr = _ACTIVE_TEACH_MANAGER
    if mgr is None:
        return PluginResult(
            ok=False,
            summary="示教管理器尚未就绪，请在网关启动后重试。",
            error="teach_manager_unavailable",
        )
    path_name = str(params.get("path_name") or params.get("name") or "").strip()
    if not path_name:
        return PluginResult(
            ok=False,
            summary="请先在节点参数 `path_name` 中填写或从技能库选择要回放的示教路径名称。",
            error="missing_path_name",
        )
    try:
        speed_scale = max(0.25, min(1.5, float(params.get("speed_scale", 1.0))))
    except (TypeError, ValueError):
        speed_scale = 1.0
    expected_revision = params.get("expected_revision") or params.get("revision") or None
    mode = ctx.execution_mode
    if not isinstance(mode, ExecutionMode):
        try:
            mode = ExecutionMode(str(mode))
        except Exception:
            mode = ExecutionMode.REAL_DRY_RUN

    try:
        res = mgr.replay_named_path(
            path_name,
            expected_revision=str(expected_revision) if expected_revision else None,
            execution_mode=mode,
            speed_scale=speed_scale,
            background=False,
        )
    except Exception as exc:
        return PluginResult(ok=False, summary=f"回放示教路径「{path_name}」失败：{exc}", error=str(exc))

    ok = bool(res.get("ok"))
    if ok:
        if res.get("dry_run"):
            summary = f"已完成示教路径「{path_name}」影子预演（{res.get('waypoints_replayed', 0)} 路点）。"
        else:
            summary = f"已完成示教路径「{path_name}」回放（{mode.value}，{speed_scale:.2f}x）。"
        return PluginResult(ok=True, summary=summary, data=res)

    detail = str(res.get("detail") or res.get("error") or "回放失败")
    return PluginResult(
        ok=False,
        summary=f"示教路径「{path_name}」回放未执行：{detail}",
        data=res,
        error=str(res.get("error") or "replay_failed"),
    )


def register_teach_plugins(registry: PluginRegistry) -> list[str]:
    drag_manifest = PluginManifest(
        id="teach.drag_session",
        version="0.1.0",
        domain="teleop",
        archetype=PluginArchetype.CONTROL_MODE,
        description="Open or control an interactive kinesthetic drag-teaching session (Space/G/Enter hotkeys, HOLD_GRAVITY armed start).",
        runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
        inputs=["action", "fps", "enable_evdev", "source"],
        outputs=["state", "free_teach"],
        risk_tier=RiskTier.L2_REAL_MOTION,
        requires_lease=False,
    )
    replay_manifest = PluginManifest(
        id="teach.replay_path",
        version="0.1.0",
        domain="teleop",
        archetype=PluginArchetype.CONTROL_MODE,
        description="Replay a saved named drag-teaching path with RightWall 340 mm precheck, event-preserving resampling, and speed scaling.",
        runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
        inputs=["path_name", "speed_scale", "expected_revision"],
        outputs=["ok", "dry_run", "waypoints_replayed", "execution_mode"],
        risk_tier=RiskTier.L2_REAL_MOTION,
        requires_lease=False,
    )
    registry.register(CallablePlugin(drag_manifest, teach_drag_session))
    registry.register(CallablePlugin(replay_manifest, teach_replay_path))
    return [drag_manifest.id, replay_manifest.id]
