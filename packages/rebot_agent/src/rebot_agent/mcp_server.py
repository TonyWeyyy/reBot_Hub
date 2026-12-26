"""Official MCP 2.x Server exposing all discovered ReBot Hub plugins and live robot resources."""

from __future__ import annotations

import json
from typing import Any

from mcp.server.mcpserver import MCPServer
from rebot_contracts import ExecutionMode, HardwareProfile
from rebot_core import (
    BeliefStore,
    HubRuntimeBridge,
    PluginExecutionContext,
    PluginRegistry,
    VramSlotManager,
)

from .skill_loader import SkillLoader


def create_rebot_mcp_server(
    *,
    registry: PluginRegistry,
    bridge: HubRuntimeBridge,
    belief: BeliefStore,
    profile: HardwareProfile,
    vram: VramSlotManager,
    skill_loader: SkillLoader | None = None,
    default_execution_mode: ExecutionMode = ExecutionMode.REAL_DRY_RUN,
    tool_registry: Any | None = None,
) -> MCPServer:
    """Build an official MCPServer mapping every PluginManifest to an MCP tool + live resources."""
    skills = skill_loader or SkillLoader()
    server = MCPServer(
        name="rebot-hub",
        instructions=(
            "ReBot Hub B601-RS embodied AI control & calibration MCP server. "
            "All real motions respect L0 SafetyShield, CBF-QP, and evdev E-Stop."
        ),
    )

    def _make_tool_fn(plugin_id: str):
        def _invoke(params_json: str = "{}", execution_mode: str = default_execution_mode.value) -> str:
            """Execute a ReBot Hub plugin with JSON parameters and safety execution mode."""
            try:
                parsed = json.loads(params_json) if params_json.strip() else {}
            except Exception as exc:
                return json.dumps({"ok": False, "error": f"Invalid params_json: {exc}"}, ensure_ascii=False)
            mode = ExecutionMode(execution_mode) if execution_mode in ExecutionMode._value2member_map_ else default_execution_mode
            if bridge.backend_name == "real" and mode != ExecutionMode.REAL_DRY_RUN:
                return json.dumps({"ok": False, "error": "local_confirmation_required"})
            ctx = PluginExecutionContext(
                bridge=bridge,
                belief=belief,
                profile=profile,
                vram=vram,
                execution_mode=mode,
            )
            res = registry.execute_plugin(plugin_id, ctx, parsed)
            return json.dumps(
                {
                    "ok": res.ok,
                    "summary": res.summary,
                    "data": res.data,
                    "error": res.error,
                },
                ensure_ascii=False,
            )

        _invoke.__name__ = plugin_id.replace(".", "_")
        return _invoke

    for manifest in registry.list_manifests():
        tool_name = manifest.id.replace(".", "_")
        desc = (
            f"[{manifest.domain}/{manifest.risk_tier.value}] {manifest.description} "
            f"(inputs={manifest.inputs}, outputs={manifest.outputs})"
        )
        server.add_tool(_make_tool_fn(manifest.id), name=tool_name, description=desc)

    if tool_registry is not None and hasattr(tool_registry, "list_specs"):
        for sp in tool_registry.list_specs():
            if sp.risk_tier != "L0_READ_ONLY":
                continue

            def _make_ro_fn(tname: str):
                def _ro_invoke(params_json: str = "{}") -> str:
                    try:
                        parsed = json.loads(params_json) if params_json.strip() else {}
                    except Exception:
                        parsed = {}
                    res = tool_registry.execute(tname, parsed, execution_mode=default_execution_mode)
                    return json.dumps(
                        {"ok": res.ok, "summary": res.summary, "data": res.data},
                        ensure_ascii=False,
                    )

                _ro_invoke.__name__ = tname
                return _ro_invoke

            server.add_tool(_make_ro_fn(sp.name), name=sp.name, description=f"[{sp.risk_tier}] {sp.description}")

    @server.resource("rebot://belief/scene")
    def read_belief_scene() -> str:
        """Current hot BeliefStore JSON snapshot (joints, tactile, detections, obstacles, safety)."""
        return json.dumps(belief.snapshot_dict(), ensure_ascii=False)

    @server.resource("rebot://profile/active")
    def read_active_profile() -> str:
        """Active HardwareProfile JSON specification."""
        return profile.model_dump_json()

    @server.resource("rebot://skills/index")
    def read_skills_index() -> str:
        """Progressive-disclosure index of available ReBot Hub skills."""
        return json.dumps(
            [
                {
                    "name": s.name,
                    "title": s.title,
                    "description": s.description,
                    "triggers": s.triggers,
                    "risk_tier": s.risk_tier,
                }
                for s in skills.list_skills()
            ],
            ensure_ascii=False,
        )

    return server
