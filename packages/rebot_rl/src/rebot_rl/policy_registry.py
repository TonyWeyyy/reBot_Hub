"""1-Click registration of Gauntlet-certified RL checkpoints as live ReBot Hub PolicyPlugins."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml
from rebot_contracts import (
    ControlMode,
    ExecutionMode,
    PluginArchetype,
    PluginManifest,
    PluginRuntimeSpec,
    RiskTier,
    UICardSchema,
    get_hub_root,
)
from rebot_core import BasePlugin, PluginExecutionContext, PluginRegistry, PluginResult

from .env import ObsBuilder, SafeActionWrapper, approximate_b601_fk
from .gauntlet import LinearMLPPolicy
from .trainers import RLCheckpointMeta, RLTrainingManager


class RLPolicyPlugin(BasePlugin):
    """Live PolicyPlugin executing a certified RL .npz policy through L0 POLICY_STREAM safety."""

    def __init__(self, meta: RLCheckpointMeta) -> None:
        short_id = meta.checkpoint_id.replace("ckpt_", "")
        self.meta = meta
        self.manifest = PluginManifest(
            id=f"policy.{short_id}",
            version="0.1.0",
            domain="policy",
            archetype=PluginArchetype.POLICY,
            description=(
                f"Gauntlet-certified RL policy ({meta.engine.value}, {meta.action_mode.value}) "
                f"for task '{meta.task_name}'."
            ),
            runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
            inputs=["target_xyz", "steps"],
            outputs=["waypoints", "final_dist_m", "checkpoint_id"],
            risk_tier=RiskTier.L2_REAL_MOTION,
            requires_lease=True,
        )
        self._policy = LinearMLPPolicy(Path(meta.weights_path))
        self._safety = SafeActionWrapper(mode=meta.action_mode)

    def execute(self, ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
        st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
        q_cur = np.asarray(st.q_act_rad, dtype=np.float64).copy()
        dq_cur = np.asarray(st.dq_act_rad_s, dtype=np.float64).copy()
        tau_ext = np.asarray(getattr(st, "tau_ext_gmo_nm", [0.0] * 6), dtype=np.float64).copy()
        grip = float(st.gripper_deg)

        target_xyz = np.asarray(params.get("target_xyz", [0.27, 0.05, 0.14]), dtype=np.float64)
        steps = max(6, min(30, int(params.get("steps", 14))))

        waypoints: list[list[float]] = []
        tcp_path: list[list[float]] = []
        q_sim = q_cur.copy()
        tactile_summary = np.zeros(6, dtype=np.float64)

        robot = ctx.profile.primary_robot()
        ee = robot.end_effector
        grip_lo = min(float(ee.closed_deg), float(ee.open_deg))
        grip_hi = max(float(ee.closed_deg), float(ee.open_deg))
        q_lo = np.full(6, -2.8, dtype=np.float64)
        q_hi = np.full(6, 2.8, dtype=np.float64)
        ik_checker = None
        try:
            from rebot_grasp_plugins.ik_solver import ChainedPinocchioIK

            ik_checker = ChainedPinocchioIK(ctx.profile)
            q_lo = np.asarray(ik_checker.dyn.q_min, dtype=np.float64).reshape(6)
            q_hi = np.asarray(ik_checker.dyn.q_max, dtype=np.float64).reshape(6)
        except Exception:
            pass

        for _ in range(steps):
            tcp = approximate_b601_fk(q_sim)
            obs = ObsBuilder.build(
                q_rad=q_sim,
                dq_rad_s=dq_cur,
                tau_ext_nm=tau_ext,
                tcp_xyz=tcp,
                gripper_deg=grip,
                tactile_summary=tactile_summary,
                target_xyz=target_xyz,
            )
            raw_act = self._policy.predict(obs)
            safe_cmd, _, _ = self._safety.sanitize_action(raw_act, q_sim, tcp, 0.0)
            q_sim = np.clip(q_sim + safe_cmd[:6], q_lo, q_hi)
            grip = float(np.clip(grip + safe_cmd[6], grip_lo, grip_hi))
            waypoints.append([round(float(v), 5) for v in q_sim])
            tcp_next = approximate_b601_fk(q_sim)
            tcp_path.append([round(float(v), 4) for v in tcp_next])

        if ik_checker is None and ctx.bridge.backend_name == "real":
            return PluginResult(ok=False, summary="缺少轨迹碰撞检查器", error="collision_checker_unavailable")
        if ik_checker is not None and any(
                not ik_checker.path_collision_free(a, b)
                for a, b in zip([q_cur, *waypoints[:-1]], waypoints)):

            return PluginResult(
                ok=False,
                summary=f"RL 策略轨迹未通过自碰撞检查: {ik_checker.last_collision}",
                error="self_collision_blocked",
            )

        final_dist = float(np.linalg.norm(approximate_b601_fk(q_sim) - target_xyz))
        dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
        res = ctx.bridge.stream_joint_trajectory(
            waypoints,
            gripper_deg=grip,
            holder=self.manifest.id,
            mode=ControlMode.POLICY_STREAM,
            max_speed_rad_s=0.45,
            dt_s=0.015,
            dry_run=dry_run,
            cancel_event=ctx.cancel_event,
        )
        return PluginResult(
            ok=bool(res.get("ok", False)),
            summary=(
                f"RL Policy {self.manifest.id} {'previewed (shadow)' if dry_run else 'executed'} "
                f"({len(waypoints)} steps, final_dist={final_dist:.3f} m)"
            ),
            data={
                "checkpoint_id": self.meta.checkpoint_id,
                "final_dist_m": round(final_dist, 4),
                "gripper_deg": round(grip, 1),
                **res,
            },
            shadow_trajectory=waypoints,
            shadow_tcp_path=tcp_path,
            ui_card=UICardSchema(
                card_id=f"rl_policy_{self.meta.checkpoint_id}",
                card_type="JobProgressCard",
                title=f"RL 策略执行 · {self.manifest.id}",
                summary=f"引擎 {self.meta.engine.value} · 动作空间 {self.meta.action_mode.value} · 终端误差 {final_dist*100:.1f} cm",
                risk_tier=RiskTier.L2_REAL_MOTION,
                fields=[
                    {"name": "checkpoint_id", "value": self.meta.checkpoint_id},
                    {"name": "steps", "value": len(waypoints)},
                    {"name": "final_dist_m", "value": round(final_dist, 4)},
                ],
                actions=["inspect_3d"],
            ),
            error=str(res.get("error", "")),
        )


def register_checkpoint_as_policy_plugin(
    manager: RLTrainingManager,
    checkpoint_id: str,
    registry: PluginRegistry,
    *,
    plugins_dir: Path | None = None,
    allow_uncertified: bool = False,
) -> dict[str, Any]:
    """Certify-check and register an RL checkpoint as a live Agent & TaskGraph PolicyPlugin."""
    meta = manager.get_checkpoint(checkpoint_id)
    if meta is None:
        raise KeyError(f"Unknown checkpoint_id: {checkpoint_id}")
    if not allow_uncertified:
        if meta.gauntlet_report is None or not meta.gauntlet_report.certified:
            raise ValueError(
                f"Checkpoint {checkpoint_id} has not passed T0-T3 Sim2Real Gauntlet certification yet."
            )

    plugin = RLPolicyPlugin(meta)
    registry.register(plugin)

    # Persist plugin.yaml manifest under plugins/policy_<id>/ for discoverability & audit trail
    p_root = Path(plugins_dir) if plugins_dir is not None else (get_hub_root() / "plugins")
    bundle_dir = p_root / plugin.manifest.id.replace(".", "_")
    bundle_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = bundle_dir / "plugin.yaml"
    yaml_payload = {
        "id": plugin.manifest.id,
        "version": plugin.manifest.version,
        "domain": plugin.manifest.domain,
        "archetype": plugin.manifest.archetype.value,
        "checkpoint_id": meta.checkpoint_id,
        "weights_path": meta.weights_path,
        "engine": meta.engine.value,
        "action_mode": meta.action_mode.value,
        "gauntlet_certified": bool(meta.gauntlet_report and meta.gauntlet_report.certified),
    }
    yaml_path.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")

    updated = manager.mark_registered_plugin(checkpoint_id, plugin.manifest.id)
    return {
        "ok": True,
        "plugin_id": plugin.manifest.id,
        "manifest_yaml": str(yaml_path),
        "checkpoint": updated.model_dump(mode="json"),
    }
