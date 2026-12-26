"""Standalone Multi-Object Tabletop Sorting Engine (decoupled from single-object visual grasp)."""

from __future__ import annotations

from rebot_contracts import v13

import math
from typing import Any

from rebot_contracts import (
    DetectedObject,
    ExecutionMode,
    PluginArchetype,
    PluginManifest,
    PluginRuntimeSpec,
    RiskTier,
)
from rebot_core import CallablePlugin, PluginExecutionContext, PluginRegistry, PluginResult, SortingConfigStore


def _resolve_zones_with_vision(zones: list[dict[str, Any]], objects: list[DetectedObject]) -> tuple[dict[str, dict[str, Any]], set[int]]:
    """Map zone_id -> resolved zone dict with live 3D pos, and collect obj_ids belonging to vision containers."""
    resolved: dict[str, dict[str, Any]] = {}
    container_obj_ids: set[int] = set()
    for z in zones:
        zc = dict(z)
        if zc.get("kind") == "vision_container":
            lm = str(zc.get("label_match") or zc.get("zone_id") or "tray").lower()
            matched = next(
                (o for o in objects if lm in o.label.lower() or o.label.lower() in lm),
                None,
            )
            if matched is not None:
                px, py, pz = matched.position_base_m
                zc["pos_m"] = [
                    round(float(px), 4),
                    round(float(py), 4),
                    round(max(0.04, float(pz) + 0.5 * float(matched.size_3d_m[2]) + 0.015), 4),
                ]
                zc["matched_obj_id"] = int(matched.obj_id)
                container_obj_ids.add(int(matched.obj_id))
        resolved[zc["zone_id"]] = zc
    return resolved, container_obj_ids


def _pick_rule_for_object(
    obj: DetectedObject,
    rules: list[dict[str, Any]],
    rule_mode: str,
    zones_map: dict[str, dict[str, Any]],
    *,
    compliant_fragile: bool = True,
) -> tuple[dict[str, Any] | None, str, bool, str]:
    if not zones_map:
        return None, "L4_standard", False, "未配置任何收纳区"
    ordered_rules = sorted(rules, key=lambda r: int(r.get("priority", 0)), reverse=True)
    lbl = obj.label.lower()
    col = obj.color_tag.lower()
    frag = obj.fragility_hint
    matched_rule: dict[str, Any] | None = None
    reason = ""

    if rule_mode == "by_fragility":
        if frag in ("L1_ultra_fragile", "L2_fragile"):
            target_z = next((z for z in zones_map.values() if z.get("compliant_place") or "fragile" in z["zone_id"]), None)
            if target_z:
                return target_z, "L2_fragile", compliant_fragile, f"易碎度规则 ({frag})"
    elif rule_mode == "by_color":
        for r in ordered_rules:
            if r.get("match_type") == "color" and r.get("match_value") in col:
                matched_rule = r
                reason = f"颜色规则 ({col})"
                break
        if matched_rule is None:
            # Deterministic color bucket fallback across available zones
            z_list = list(zones_map.values())
            idx = sum(ord(c) for c in col) % len(z_list)
            z = z_list[idx]
            return z, (frag or "L4_standard"), bool(z.get("compliant_place")), f"颜色自动分配 ({col})"
    elif rule_mode == "by_category":
        for r in ordered_rules:
            if r.get("match_type") == "label" and r.get("match_value") in lbl:
                matched_rule = r
                reason = f"类别规则 ({r['match_value']})"
                break

    if matched_rule is None:
        for r in ordered_rules:
            mt = str(r.get("match_type") or "any")
            mv = str(r.get("match_value") or "*").lower()
            if r.get("target_zone_id") not in zones_map:
                continue
            if mt == "label" and mv in lbl:
                matched_rule, reason = r, f"类别匹配 ({mv})"
                break
            if mt == "color" and mv in col:
                matched_rule, reason = r, f"颜色匹配 ({mv})"
                break
            if mt == "fragility" and mv.lower() in frag.lower():
                matched_rule, reason = r, f"易碎度匹配 ({mv})"
                break
            if mt == "any":
                matched_rule, reason = r, "默认收纳区"
                break

    zone = zones_map.get(matched_rule["target_zone_id"]) if matched_rule else next(iter(zones_map.values()))
    force_tier = (matched_rule or {}).get("force_tier") or (frag if frag in ("L1_ultra_fragile", "L2_fragile", "L3_soft", "L4_standard", "L5_heavy", "L6_firm") else "L4_standard")
    use_comp = bool(zone.get("compliant_place")) or (compliant_fragile and force_tier in ("L1_ultra_fragile", "L2_fragile"))
    return zone, str(force_tier), use_comp, reason or "默认归位"


def sorting_plan_batch(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Build a collision-aware multi-object sorting queue mapped to vision containers or taught zones."""
    store = getattr(ctx, "sorting_config_store", None) or SortingConfigStore()
    cfg = store.snapshot()
    objects = list(ctx.belief.detected_objects)
    if not objects or bool(params.get("rescan", False)):
        from rebot_perception_plugins.detector_3d import detect_scene_objects

        detect_scene_objects(ctx, {"cam_id": str(params.get("cam_id", "wrist_rgbd"))})
        objects = list(ctx.belief.detected_objects)

    zones_map, container_ids = _resolve_zones_with_vision(list(cfg.get("zones") or []), objects)
    rule_mode = str(params.get("rule_mode") or cfg.get("rule_mode") or "auto_smart")
    rules = list(cfg.get("rules") or [])
    nl_inst = str(params.get("instruction") or "").strip()
    if nl_inst:
        nl_rules = store.parse_nl_rules(nl_inst)
        if nl_rules:
            rules = nl_rules + rules

    candidates = [o for o in objects if int(o.obj_id) not in container_ids]
    # Zone-exclusion ROI: skip objects already resting inside any target zone (< 5.5 cm XY)
    filtered_candidates: list[DetectedObject] = []
    for o in candidates:
        in_zone = False
        for z in zones_map.values():
            zp = z.get("pos_m")
            if isinstance(zp, (list, tuple)) and len(zp) >= 2:
                if math.hypot(float(o.position_base_m[0]) - float(zp[0]), float(o.position_base_m[1]) - float(zp[1])) < 0.055:
                    in_zone = True
                    break
        if not in_zone:
            filtered_candidates.append(o)
    candidates = filtered_candidates
    # Collision-aware pick order: taller and outer/farther-right-clear items first
    candidates.sort(
        key=lambda o: (
            -float(o.size_3d_m[2]),
            -math.hypot(float(o.position_base_m[0]), float(o.position_base_m[1])),
        )
    )

    # Optional VLM Set-of-Mark semantic & fragility classification (graceful rule fallback)
    vlm_map: dict[int, dict[str, Any]] = {}
    vlm_source = "rules"
    if bool(params.get("use_vlm", True)) and candidates:
        try:
            from rebot_core.vlm_service import VLMService

            vlm_res = VLMService().classify_sorting_som(
                objects=[
                    {"obj_id": int(o.obj_id), "label": o.label, "color_tag": o.color_tag, "fragility_hint": o.fragility_hint}
                    for o in candidates
                ],
                zones=list(zones_map.values()),
                instruction=nl_inst,
            )
            vlm_source = str(vlm_res.get("source") or "rule_fallback")
            for a in vlm_res.get("assignments") or []:
                if isinstance(a, dict) and a.get("obj_id") is not None:
                    vlm_map[int(a["obj_id"])] = a
        except Exception:
            vlm_source = "rules"

    zone_slot_counts: dict[str, int] = {}
    plan_items: list[dict[str, Any]] = []
    for idx, obj in enumerate(candidates, start=1):
        zone, _rule_tier, use_comp, rule_reason = _pick_rule_for_object(
            obj,
            rules,
            rule_mode,
            zones_map,
            compliant_fragile=bool(cfg.get("compliant_fragile_place", True)),
        )
        vlm_a = vlm_map.get(int(obj.obj_id))
        if vlm_a is not None:
            vz_id = str(vlm_a.get("target_zone_id") or "")
            if vz_id in zones_map:
                zone = zones_map[vz_id]
            if vlm_a.get("use_compliant_place") or vlm_a.get("fragile"):
                use_comp = True
            if vlm_a.get("reason"):
                rule_reason = str(vlm_a["reason"])
        if zone is None:
            continue
        zid = str(zone["zone_id"])
        slot_idx = zone_slot_counts.get(zid, 0)
        zone_slot_counts[zid] = slot_idx + 1
        # Deterministic 2xN slot-grid packing so items never stack onto the exact same [px, py, pz]
        col_i = slot_idx % 2
        row_i = slot_idx // 2
        base_pos = zone.get("pos_m") or [0.24, 0.14, 0.055]
        raw_sx = float(base_pos[0]) + (row_i - 0.5) * 0.055 if slot_idx > 0 else float(base_pos[0])
        raw_sy = float(base_pos[1]) + (col_i - 0.5) * 0.055 if slot_idx > 0 else float(base_pos[1])
        raw_sz = float(base_pos[2])
        slot_pos = [
            round(max(0.10, min(0.48, raw_sx)), 4),
            round(max(-0.38, min(0.42, raw_sy)), 4),
            round(max(0.03, min(0.28, raw_sz)), 4),
        ]
        _cfg_snap = ctx.vision_config_store.snapshot() if getattr(ctx, "vision_config_store", None) else {}
        _resolved_tier = (
            v13.resolve_force(params, _cfg_snap)
            if params.get("force_tier")
            else (_rule_tier or v13.resolve_force(params, _cfg_snap))
        )
        plan_items.append(
            {
                "item_idx": idx,
                "obj_id": int(obj.obj_id),
                "label": obj.label,
                "color_tag": obj.color_tag,
                "fragility_hint": obj.fragility_hint,
                "position_base_m": [round(float(v), 4) for v in obj.position_base_m],
                "target_zone_id": zid,
                "target_zone_name": str(zone.get("name") or zone.get("label") or zid),
                "target_zone_kind": str(zone.get("kind") or zone.get("source") or "taught"),
                "target_pos_m": slot_pos,
                "slot_idx": slot_idx,
                "rim_clearance_m": float(zone.get("rim_clearance_m", 0.095)),
                "force_tier": _resolved_tier,
                "fragility_score":5 if _rule_tier=="L1_ultra_fragile" else 4 if _rule_tier=="L2_fragile" or (vlm_a or {}).get("fragile") else 3,
                "grasp_prior":(vlm_a or {}).get("grasp_prior"),
                "use_compliant_place": bool(use_comp),
                "rule_reason": rule_reason,
                "vlm_source": vlm_source,
                "status": "pending",
            }
        )

    return PluginResult(
        ok=True,
        summary=(
            f"分拣规划完成：识别 {len(objects)} 项（排除 {len(container_ids)} 个容器），"
            f"已排布 {len(plan_items)} 件待分拣队列（规则={rule_mode} · 语义引擎={vlm_source}）。"
        ),
        data={
            "rule_mode": rule_mode,
            "vlm_source": vlm_source,
            "zones": list(zones_map.values()),
            "container_obj_ids": sorted(container_ids),
            "plan_items": plan_items,
            "total_items": len(plan_items),
        },
    )


def sorting_execute_batch(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Execute multi-round closed-loop sorting with per-item rescan, dynamic obstacle mask & retry/skip recovery."""
    from rebot_force_plugins.skills import force_compliant_place
    from rebot_perception_plugins.detector_3d import detect_scene_objects, update_obstacle_field
    from rebot_teleop_plugins.jog_controller import teleop_move_ready

    from .grasp_planner import plan_grasp_candidates
    from .tactile_pick_place import execute_container_place, execute_tactile_pick

    store = getattr(ctx, "sorting_config_store", None) or SortingConfigStore()
    cfg = store.snapshot()
    max_retries = max(0, min(3, int(params.get("max_retries_per_item", cfg.get("max_retries_per_item", 1)))))
    rescan_each = bool(params.get("rescan_each_cycle", cfg.get("rescan_each_cycle", True)))
    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN

    plan_items = params.get("plan_items")
    if not isinstance(plan_items, list) or not plan_items:
        pres = sorting_plan_batch(ctx, params)
        if not pres.ok:
            return pres
        plan_items = list(pres.data.get("plan_items") or [])

    if not plan_items:
        return PluginResult(
            ok=True,
            summary="当前桌面暂无可分拣的非容器物体。",
            data={"total": 0, "succeeded": 0, "skipped": 0, "items": [], "remaining_objects": 0},
        )

    if not dry_run and ctx.bridge.backend_name=="real" and any(i.get("use_compliant_place") for i in plan_items):
        from rebot_core.field_release import field_ready
        ws = ctx.skill_config_store.snapshot() if ctx.skill_config_store else {}
        if not (field_ready(ctx.profile,"place") and ws.get("contact_tasks",{}).get("place",{}).get("confirmed")):
            return PluginResult(ok=False,summary="分拣含轻放动作，请先完成测力验收和落点确认",error="place_not_ready")
    on_progress = params.get("_on_progress")
    results: list[dict[str, Any]] = []
    succeeded = 0
    skipped = 0

    for idx, raw_item in enumerate(plan_items, start=1):
        if ctx.cancel_event.is_set():
            return PluginResult(
                ok=False,
                summary=f"分拣任务已人工中止（已完成 {succeeded}/{len(plan_items)}）。",
                error="cancelled",
                data={"total": len(plan_items), "succeeded": succeeded, "skipped": skipped, "items": results},
            )
        item = dict(raw_item)
        item["status"] = "running"
        if callable(on_progress):
            try:
                on_progress(idx, len(plan_items), item)
            except Exception:
                pass
        ctx.log_fn("info", f"[多物分拣 {idx}/{len(plan_items)}] {item['label']} → {item['target_zone_name']} ({item['force_tier']})")

        if dry_run:
            # Preview pick candidate planning without energizing motors
            ctx.belief.update_grasps([])
            pr = plan_grasp_candidates(ctx, {"target": item["label"], "algorithm": "obb"})
            item["status"] = "previewed" if pr.ok else "skipped"
            item["note"] = pr.summary
            results.append(item)
            if pr.ok:
                succeeded += 1
            else:
                skipped += 1
            continue

        item_ok = False
        last_err = ""
        attempts = 0
        for attempt in range(max_retries + 1):
            attempts = attempt + 1
            if ctx.cancel_event.is_set():
                last_err = "cancelled"
                break
            if rescan_each:
                mv = teleop_move_ready(ctx, {"use_vision_obs_pose": True, "settle_s": 0.25})
                if not mv.ok and mv.error in ("estop_or_m6_latched", "safety_latched", "motors_not_enabled"):
                    return PluginResult(ok=False, summary=mv.summary, error=mv.error, data={"items": results})
                detect_scene_objects(ctx, {"cam_id": str(params.get("cam_id", "wrist_rgbd"))})

            update_obstacle_field(ctx, {"exclude_label": item["label"]})
            ctx.belief.update_grasps([])
            target_ref = f"#{item['obj_id']}" if item.get("obj_id") is not None else item["label"]
            if rescan_each:
                _fresh_objs = list(getattr(ctx.belief, "detected_objects", None) or [])
                _non_containers = [
                    o for o in _fresh_objs
                    if not any(k in str(o.label).lower() for k in ("tray", "bin", "basket", "托盘", "料盒", "容器"))
                ]
                _planned_pos = item.get("position_base_m")
                _item_lbl = str(item.get("label") or "").lower()
                _same_lbl = [o for o in _non_containers if str(o.label).lower() == _item_lbl]
                _matched_obj = None
                if _same_lbl and isinstance(_planned_pos, (list, tuple)) and len(_planned_pos) == 3:
                    def _dist3(o: Any) -> float:
                        p = o.position_base_m
                        return ((float(p[0]) - float(_planned_pos[0])) ** 2 + (float(p[1]) - float(_planned_pos[1])) ** 2 + (float(p[2]) - float(_planned_pos[2])) ** 2) ** 0.5
                    _best = min(_same_lbl, key=_dist3)
                    if _dist3(_best) < 0.12:
                        _matched_obj = _best
                    else:
                        _matched_obj = _best
                elif _same_lbl:
                    _matched_obj = _same_lbl[0]
                if _matched_obj is not None:
                    target_ref = f"#{int(_matched_obj.obj_id)}"
                else:
                    target_ref = item["label"]
            pick_res = execute_tactile_pick(
                ctx,
                {
                    "target": target_ref,
                    "force_tier": item.get("force_tier"),
                    "fragility_score":item.get("fragility_score",3),
                    "grasp_prior":item.get("grasp_prior"),
                    "return_to_observe": False,
                },
            )
            if not pick_res.ok:
                last_err = pick_res.summary or pick_res.error
                if pick_res.error in ("estop_or_m6_latched", "safety_latched", "cancelled", "unstable_grasp", "tactile_aborted", "tare_failed", "tare_unconfirmed"):
                    return PluginResult(
                        ok=False,
                        summary=f"分拣安全中止（{item['label']}）：{last_err}",
                        error=pick_res.error,
                        data={"total": len(plan_items), "succeeded": succeeded, "skipped": skipped, "items": results},
                    )
                ctx.log_fn("warn", f"[多物分拣] {item['label']} 第 {attempts} 次抓取未成功：{last_err}")
                continue
            # Dynamic soft->fragile reroute based on V13.1 real-time AUTO stiffness probe
            item["tactile_guard"]=(pick_res.data or {}).get("tactile_guard",{})
            probed_tier = str((pick_res.data or {}).get("force_tier") or "")
            use_compliant_now = bool(item.get("use_compliant_place")) or probed_tier in ("L1_ultra_fragile","L2_fragile","L1_ultra_soft", "L2_soft", "L3_gentle")
            if use_compliant_now and ctx.bridge.backend_name == "real":
                from rebot_core.field_release import field_ready
                _ws_cfg = ctx.skill_config_store.snapshot() if ctx.skill_config_store else {}
                if not (field_ready(ctx.profile, "place") and _ws_cfg.get("contact_tasks", {}).get("place", {}).get("confirmed")):
                    ctx.log_fn("warn", f"[多物分拣] {item['label']} 动态判定需轻放，但测力验收/落点未确认，降级为平稳容器放置")
                    use_compliant_now = False

            if use_compliant_now:
                place_res = force_compliant_place(
                    ctx,
                    {
                        "use_current_xy": False,
                        "place_pos_m": item["target_pos_m"],
                    },
                )
            else:
                place_res = execute_container_place(
                    ctx,
                    {
                        "destination": item["target_zone_id"],
                        "place_pos_m": item["target_pos_m"],
                        "rim_clearance_m": float(item.get("rim_clearance_m", 0.095)),
                        "return_to_observe": False,
                    },
                )
            if not place_res.ok:
                # A failed place may leave an object in the jaws. Never enter another open/pick cycle.
                return PluginResult(ok=False,summary=f"分拣放置中断，请检查持物状态。{place_res.summary}",
                                    error=place_res.error or "place_failed",
                                    data={"succeeded":succeeded,"items":results,"failed":item})
            item_ok = True
            break

        if item_ok:
            item["status"] = "retried_succeeded" if attempts > 1 else "succeeded"
            item["attempts"] = attempts
            item["note"] = f"已归位至 {item['target_zone_name']}"
            succeeded += 1
        else:
            item["status"] = "skipped"
            item["attempts"] = attempts
            item["note"] = f"已跳过：{last_err}"
            skipped += 1
        results.append(item)

    if not dry_run:
        teleop_move_ready(ctx, {"use_vision_obs_pose": True, "settle_s": 0.2})

    mode_lbl = "影子预演" if dry_run else "批量执行"
    return PluginResult(
        ok=True,
        summary=f"多物分类收纳{mode_lbl}完成：成功 {succeeded} / 跳过 {skipped} / 总计 {len(plan_items)} 件。",
        data={
            "dry_run": dry_run,
            "total": len(plan_items),
            "succeeded": succeeded,
            "skipped": skipped,
            "items": results,
            "remaining_objects": skipped,
        },
    )


def register_sorting_plugins(registry: PluginRegistry) -> list[str]:
    specs = [
        (
            PluginManifest(
                id="sorting.plan_batch",
                version="0.1.0",
                domain="planning",
                archetype=PluginArchetype.SYNC_TOOL,
                description="Plan a collision-aware multi-object tabletop sorting queue across vision containers and taught zones.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["cam_id", "rule_mode", "instruction", "rescan"],
                outputs=["plan_items", "total_items", "zones"],
                risk_tier=RiskTier.L1_SIM_OR_FILTER,
            ),
            sorting_plan_batch,
        ),
        (
            PluginManifest(
                id="sorting.execute_batch",
                version="0.1.0",
                domain="control",
                archetype=PluginArchetype.SYNC_TOOL,
                description="Execute multi-round closed-loop tabletop sorting with dynamic obstacle masking, adaptive force tiers, and retry/skip recovery.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                requires_calibration=["handeye"],
                inputs=["plan_items", "rule_mode", "instruction", "max_retries_per_item", "rescan_each_cycle", "cam_id"],
                outputs=["total", "succeeded", "skipped", "items"],
                risk_tier=RiskTier.L2_REAL_MOTION,
                requires_lease=True,
            ),
            sorting_execute_batch,
        ),
    ]
    ids: list[str] = []
    for manifest, fn in specs:
        registry.register(CallablePlugin(manifest, fn))
        ids.append(manifest.id)
    return ids
