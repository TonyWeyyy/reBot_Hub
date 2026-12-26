"""Unified plugin base contract and manifest-driven PluginRegistry."""

from __future__ import annotations

import importlib
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml
from rebot_contracts.camera_binding import bound_handeye
from rebot_contracts import (
    ExecutionMode,
    HardwareProfile,
    PluginManifest,
    RiskTier,
    UICardSchema,
    get_hub_root,
    log_hub_event,
)

from .belief_store import BeliefStore
from .vram_manager import VramSlotManager


@dataclass
class PluginExecutionContext:
    """Shared execution context injected into every plugin call."""

    bridge: Any  # HubRuntimeBridge
    belief: BeliefStore
    profile: HardwareProfile
    vram: VramSlotManager
    execution_mode: ExecutionMode = ExecutionMode.REAL_DRY_RUN
    cancel_event: threading.Event = field(default_factory=threading.Event)
    lease_id: str = ""
    log_fn: Callable[[str, str], None] = field(default=lambda lvl, msg: None)
    persist_profile_fn: Callable[[], bool] | None = None
    vision_config_store: Any = None
    skill_config_store: Any = None
    sorting_config_store: Any = None
    eskf_session: Any = None
    handover_release_event: threading.Event | None = None
    calibration_ready: bool = False
    prepared_gravity_plan: Any = None
    gravity_fit_artifact: Any = None
    gravity_visit_index: int | str = 0
    gravity_runtime_snapshot: Any = None

    def log(self, level: str, message: str) -> None:
        self.log_fn(level, message)

    def persist_profile(self) -> bool:
        if self.persist_profile_fn is not None:
            try:
                return bool(self.persist_profile_fn())
            except Exception:
                return False
        return False


@dataclass
class PluginResult:
    """Standardized return object from any ReBot Hub plugin."""

    ok: bool
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    shadow_trajectory: list[list[float]] = field(default_factory=list)
    shadow_tcp_path: list[list[float]] = field(default_factory=list)
    ui_card: UICardSchema | None = None
    error: str = ""


class BasePlugin(ABC):
    """Base interface implemented by every composable plugin in ReBot Hub."""

    manifest: PluginManifest

    @abstractmethod
    def execute(self, ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
        """Execute plugin action honoring ``ctx.execution_mode``."""

    def dry_run(self, ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
        """Preview / plan without energizing physical hardware."""
        dry_ctx = PluginExecutionContext(
            bridge=ctx.bridge,
            belief=ctx.belief,
            profile=ctx.profile,
            vram=ctx.vram,
            execution_mode=ExecutionMode.REAL_DRY_RUN,
            cancel_event=ctx.cancel_event,
            lease_id=ctx.lease_id,
            log_fn=ctx.log_fn,
            persist_profile_fn=ctx.persist_profile_fn,
            vision_config_store=ctx.vision_config_store,
            skill_config_store=ctx.skill_config_store,
            sorting_config_store=ctx.sorting_config_store,
            eskf_session=ctx.eskf_session,
            handover_release_event=ctx.handover_release_event,
        )
        return self.execute(dry_ctx, params)

    def stop(self) -> None:
        """Optional hook to cancel streaming or background plugin work."""


class CallablePlugin(BasePlugin):
    """Lightweight adapter turning a typed Python function + PluginManifest into a BasePlugin."""

    def __init__(
        self,
        manifest: PluginManifest,
        fn: Callable[[PluginExecutionContext, dict[str, Any]], PluginResult],
    ) -> None:
        self.manifest = manifest
        self._fn = fn
        self.prepare = None

    def execute(self, ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
        return self._fn(ctx, params)


class PluginRegistry:
    """Manifest-driven plugin registry with calibration staleness gating and domain filtering."""

    def __init__(self) -> None:
        self._plugins: dict[str, BasePlugin] = {}
        self._manifests_on_disk: dict[str, Path] = {}
        self._lock = threading.RLock()

    def register(self, plugin: BasePlugin) -> None:
        with self._lock:
            self._plugins[plugin.manifest.id] = plugin

    def get(self, plugin_id: str) -> BasePlugin | None:
        with self._lock:
            return self._plugins.get(plugin_id)

    def list_manifests(
        self,
        *,
        domain: str | None = None,
        robot_family: str | None = None,
    ) -> list[PluginManifest]:
        with self._lock:
            out: list[PluginManifest] = []
            for p in self._plugins.values():
                m = p.manifest
                if domain and m.domain != domain:
                    continue
                if robot_family and robot_family not in m.robot_families:
                    continue
                out.append(m)
            return sorted(out, key=lambda x: x.id)

    def discover_builtin_plugins(self, plugins_dir: Path | None = None) -> list[str]:
        """Discover plugin.yaml files under ``plugins/`` and load registered Python entrypoints."""
        root = plugins_dir or (get_hub_root() / "plugins")
        loaded: list[str] = []
        if not root.exists():
            return loaded

        for yaml_path in sorted(root.glob("*/plugin.yaml")):
            raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            # Support either a single manifest or multi-tool plugin bundle YAML
            entrypoint = raw.get("entrypoint")
            if entrypoint:
                mod_name, _, fn_name = str(entrypoint).partition(":")
                try:
                    mod = importlib.import_module(mod_name)
                    registrar = getattr(mod, fn_name or "register_plugins")
                    registered = registrar(self)
                    if isinstance(registered, list):
                        loaded.extend(registered)
                except Exception as exc:
                    # Keep discovery resilient if an optional plugin package isn't installed yet, but ALWAYS log why!
                    log_hub_event(
                        "plugin_registry",
                        "plugin_load_failed",
                        level="WARNING",
                        summary=f"Failed to load plugin entrypoint '{entrypoint}' from {yaml_path}: {exc}",
                        data={"yaml": str(yaml_path), "entrypoint": str(entrypoint)},
                        exc=exc,
                    )
            elif "id" in raw:
                self._manifests_on_disk[str(raw["id"])] = yaml_path
        res = sorted(set(loaded))
        log_hub_event(
            "plugin_registry",
            "plugins_discovered",
            level="INFO",
            summary=f"Discovered {len(res)} builtin plugins",
            data={"count": len(res), "plugins": res},
        )
        return res

    def get_stale_calibrations(
        self,
        ctx: PluginExecutionContext,
        plugin_id: str,
    ) -> list[str]:
        """Return stale calibration names blocking real execution for ``plugin_id``."""
        plugin = self.get(plugin_id)
        if plugin is None:
            return []
        backend_name = str(getattr(ctx.bridge, "backend_name", "mujoco"))
        return self.check_calibration_prerequisites(
            plugin,
            ctx.profile,
            ctx.execution_mode,
            backend_name=backend_name,
        )

    def check_calibration_prerequisites(
        self,
        plugin: BasePlugin,
        profile: HardwareProfile,
        execution_mode: ExecutionMode,
        *,
        backend_name: str = "mujoco",
    ) -> list[str]:
        """Return list of stale calibration names blocking real execution."""
        if execution_mode == ExecutionMode.REAL_DRY_RUN:
            return []
        if execution_mode == ExecutionMode.SIM_RUN and backend_name != "real":
            return []
        if plugin.manifest.risk_tier in (RiskTier.L0_READONLY, RiskTier.L1_SIM_OR_FILTER):
            return []
        cstatus = profile.primary_robot().calibration_status
        mapping = {
            "gravity": cstatus.gravity_stale,
            "gripper": cstatus.gripper_stale,
            "handeye": cstatus.handeye_stale,
            "tactile": cstatus.tactile_stale,
            "mit_gains": cstatus.mit_gains_stale,
        }
        if backend_name == "real" and "handeye" in plugin.manifest.requires_calibration:
            wrist = next((c for c in profile.cameras if c.mount_slot == "wrist"), None)
            if wrist is None or bound_handeye(profile, wrist) is None:
                mapping["handeye"] = True
        required = list(plugin.manifest.requires_calibration)
        if (backend_name == "real" and plugin.manifest.id == "grasp.execute_pick"
                and profile.assembly.end_effector == "tactile_gripper_v13"):
            required.extend(("gravity", "gripper"))
            if profile.assembly.tactile_pads == "sen0705_tactile_pads":
                required.append("tactile")
        stale: list[str] = []
        for req in dict.fromkeys(required):
            if mapping.get(req, False):
                stale.append(req)
        return stale

    def execute_plugin(
        self,
        plugin_id: str,
        ctx: PluginExecutionContext,
        params: dict[str, Any] | None = None,
        *,
        allow_stale_calibration: bool = False,
    ) -> PluginResult:
        t0 = time.perf_counter()
        plugin = self.get(plugin_id)
        if (plugin and (plugin_id == "calibration.tactile_zero" or "tactile" in plugin.manifest.requires_calibration)
                and not ctx.profile.primary_robot().end_effector.tactile_sensor):
            return PluginResult(ok=False, summary="当前夹爪无触觉功能", error="tactile_not_supported")
        if plugin is None:
            log_hub_event(
                "plugin",
                "plugin_not_found",
                level="ERROR",
                summary=f"Unknown plugin: {plugin_id}",
                data={"plugin_id": plugin_id},
            )
            return PluginResult(ok=False, summary=f"Unknown plugin: {plugin_id}", error="plugin_not_found")

        if ctx.execution_mode in (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP) and hasattr(ctx.bridge, "plugin_camera_issue"):
            issue = ctx.bridge.plugin_camera_issue(plugin_id, params)
            if issue:
                return PluginResult(ok=False, summary=issue, error="camera_unavailable")

        # Hard Sim/Real Isolation: NEVER allow SIM_RUN to energize or command real 48V motors!
        backend_name = str(getattr(ctx.bridge, "backend_name", "mujoco"))
        if (
            backend_name == "real"
            and ctx.execution_mode == ExecutionMode.SIM_RUN
            and plugin.manifest.risk_tier not in (RiskTier.L0_READONLY, RiskTier.L1_SIM_OR_FILTER)
        ):
            log_hub_event(
                "plugin",
                "sim_mode_downgraded",
                level="WARNING",
                summary=f"Downgraded {plugin_id} from SIM_RUN to REAL_DRY_RUN on real backend",
                data={"plugin_id": plugin_id},
            )
            ctx = PluginExecutionContext(
                bridge=ctx.bridge,
                belief=ctx.belief,
                profile=ctx.profile,
                vram=ctx.vram,
                execution_mode=ExecutionMode.REAL_DRY_RUN,
                cancel_event=ctx.cancel_event,
                log_fn=ctx.log_fn,
                persist_profile_fn=ctx.persist_profile_fn,
                vision_config_store=ctx.vision_config_store,
                skill_config_store=ctx.skill_config_store,
                sorting_config_store=ctx.sorting_config_store,
                eskf_session=ctx.eskf_session,
                handover_release_event=ctx.handover_release_event,
            )

        # Systemic real-hardware motor-enable & safety-latch guard for L2/L3 motion plugins
        call_params = dict(params or {})
        exempt_real_guard = (
            plugin_id in {"teleop.safe_home", "calibration.doctor", "calibration.tactile_zero"}
            or (plugin_id == "teleop.device_arm" and not bool(call_params.get("arm", True)))
            or (
                plugin_id == "teleop.digital_twin_v15"
                and str(call_params.get("action", "open")).strip().lower() in ("open", "disarm", "stop", "close", "sync")
            )
            or (
                plugin_id == "teach.drag_session"
                and str(call_params.get("action", "open")).strip().lower() in ("finish", "discard")
            )
            or (
                plugin_id == "visual_servo.palm_follow_v14"
                and (
                    str(call_params.get("action", "start")).strip().lower() in ("stop", "pause")
                    or bool(call_params.get("virtual_preview", False))
                )
            )
        )
        if (
            backend_name == "real"
            and ctx.execution_mode in (ExecutionMode.REAL_STEP, ExecutionMode.REAL_AUTO)
            and plugin.manifest.risk_tier in (RiskTier.L2_REAL_MOTION, RiskTier.L3_CONTACT_OR_CALIB)
            and not exempt_real_guard
        ):
            sf = ctx.bridge.get_safety_status()
            if sf.estop_latched or sf.m6_fault_latched:
                summary = f"已拦截实机运动插件 {plugin_id}：48V 急停或 M6 过流保护已锁存，请先点击「解除急停」复位。"
                log_hub_event(
                    "plugin",
                    "blocked_estop_latched",
                    level="WARNING",
                    summary=summary,
                    data={"plugin_id": plugin_id, "mode": ctx.execution_mode.value},
                )
                return PluginResult(ok=False, summary=summary, error="estop_or_m6_latched")
            if not sf.motors_enabled:
                summary = f"已拦截实机运动插件 {plugin_id}：当前 48V 电机未使能，请先在左侧安全栏开启「使能」（HOLD_GRAVITY）后再执行。"
                log_hub_event(
                    "plugin",
                    "blocked_motors_disabled",
                    level="WARNING",
                    summary=summary,
                    data={"plugin_id": plugin_id, "mode": ctx.execution_mode.value},
                )
                return PluginResult(ok=False, summary=summary, error="real_motors_disabled")
            from rebot_contracts.authorization import motion_approval
            if getattr(ctx.bridge, "operator_required", False) and not motion_approval.get():
                return PluginResult(ok=False, summary="请先在本机工作站确认", error="local_confirmation_required")

        physical_grasp = (backend_name == "real" and plugin_id in ("grasp.execute_pick", "grasp.execute_place")
                          and ctx.execution_mode in (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP))
        if physical_grasp and ctx.bridge.mock_sensors:
            return PluginResult(ok=False, summary="实机抓放需要真实传感器", error="mock_sensors_on_real")
        if not allow_stale_calibration or physical_grasp:
            stale = self.check_calibration_prerequisites(
                plugin, ctx.profile, ctx.execution_mode, backend_name=backend_name
            )
            if stale:
                log_hub_event(
                    "plugin",
                    "blocked_stale_calibration",
                    level="WARNING",
                    summary=f"Blocked {plugin_id}: stale calibrations {stale} on real hardware",
                    data={"plugin_id": plugin_id, "stale": stale, "mode": ctx.execution_mode.value},
                )
                return PluginResult(
                    ok=False,
                    summary=f"Blocked {plugin_id}: stale calibrations {stale} on real hardware",
                    error=f"stale_calibration:{','.join(stale)}",
                    ui_card=UICardSchema(
                        card_id=f"calib_req_{plugin_id}",
                        card_type="CalibrationWizardCard",
                        title=f"需要重新标定: {', '.join(stale)}",
                        summary=f"插件 {plugin_id} 依赖 {', '.join(stale)} 标定，当前档案标记为过期。",
                        risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                        fields=[{"name": "stale_items", "value": stale}],
                        actions=["open_calibration", "cancel"],
                    ),
                )

        vram_need = plugin.manifest.runtime.vram_mb
        acquired_vram = False
        if vram_need > 0:
            ok_vram, _ = ctx.vram.request_slot(plugin_id, vram_need, priority=60)
            if not ok_vram:
                log_hub_event(
                    "plugin",
                    "blocked_insufficient_vram",
                    level="ERROR",
                    summary=f"Insufficient VRAM for {plugin_id} (requires {vram_need} MB)",
                    data={"plugin_id": plugin_id, "vram_mb": vram_need},
                )
                return PluginResult(
                    ok=False,
                    summary=f"Insufficient VRAM for {plugin_id} (requires {vram_need} MB)",
                    error="insufficient_vram",
                )
            acquired_vram = True

        from rebot_contracts.hub_logging import log_context as _log_ctx
        with _log_ctx(plugin_id=plugin_id):
            try:
                res = plugin.execute(ctx, call_params)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if res.shadow_trajectory:
                    ctx.belief.set_shadow_trajectory(res.shadow_trajectory, res.shadow_tcp_path)
                if not res.ok:
                    if threading.current_thread().name != "rebot-world-watcher":
                        log_hub_event(
                            "plugin",
                            "plugin_failed",
                            level="ERROR",
                            summary=f"Plugin {plugin_id} returned ok=False ({elapsed_ms}ms): {res.summary or res.error}",
                            reason_code=str(res.error or "plugin_failed")[:80],
                            duration_ms=elapsed_ms,
                            plugin_id=plugin_id,
                            data={
                                "plugin_id": plugin_id,
                                "mode": ctx.execution_mode.value,
                                "elapsed_ms": elapsed_ms,
                                "error": res.error,
                                "params": call_params,
                            },
                        )
                elif (
                    plugin.manifest.risk_tier != RiskTier.L0_READONLY
                    and threading.current_thread().name != "rebot-world-watcher"
                ):
                    log_hub_event(
                        "plugin",
                        "plugin_ok",
                        level="INFO",
                        summary=f"Plugin {plugin_id} succeeded ({elapsed_ms}ms): {res.summary}",
                        duration_ms=elapsed_ms,
                        plugin_id=plugin_id,
                        data={"plugin_id": plugin_id, "mode": ctx.execution_mode.value, "elapsed_ms": elapsed_ms},
                    )
                return res
            except Exception as exc:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                log_hub_event(
                    "plugin",
                    "plugin_exception",
                    level="ERROR",
                    summary=f"Plugin {plugin_id} raised {type(exc).__name__} ({elapsed_ms}ms): {exc}",
                    reason_code=f"plugin_exc_{type(exc).__name__}",
                    duration_ms=elapsed_ms,
                    plugin_id=plugin_id,
                    data={"plugin_id": plugin_id, "mode": ctx.execution_mode.value, "params": dict(params or {})},
                    exc=exc,
                )
                return PluginResult(ok=False, summary=f"Plugin {plugin_id} failed: {exc}", error=str(exc))
            finally:
                if acquired_vram:
                    ctx.vram.release_slot(plugin_id)
