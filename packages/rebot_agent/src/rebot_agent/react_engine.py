"""Embodied ReAct Engine with native Function Calling, Thinking traces, and real-time SSE events."""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import TYPE_CHECKING, Any, Callable

from rebot_contracts import ExecutionMode, HybridTaskGraphSpec, UICardSchema

if TYPE_CHECKING:
    from .orchestrator import AgentTurnResponse, ReBotAgentOrchestrator
    from .tool_registry import EmbodiedToolRegistry


def _dedupe_paragraphs(text: str) -> str:
    """Remove duplicate repeated blocks/paragraphs sometimes emitted across tool-calling turns."""
    raw = text.strip()
    if not raw:
        return ""
    # Split on blank lines first; if entire multi-paragraph block was repeated verbatim, collapse halves
    paras = [p.strip() for p in re.split(r"\n\s*\n+", raw) if p.strip()]
    if len(paras) >= 2 and len(paras) % 2 == 0:
        mid = len(paras) // 2
        if paras[:mid] == paras[mid:]:
            paras = paras[:mid]
    seen: list[str] = []
    seen_norm: set[str] = set()
    for p in paras:
        norm = re.sub(r"\s+", " ", p).strip()
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        seen.append(p)
    return "\n\n".join(seen)


def _claims_ghost_card(text: str) -> bool:
    t = text.strip()
    if "卡片" not in t:
        return False
    return any(tok in t for tok in ("已生成", "审批卡片", "向导卡片", "确认下方", "点击下方", "确认执行"))


class EmbodiedReActEngine:
    """Antigravity-style multi-step ReAct loop over ReBot Hub embodied diagnostic & safety-gated tools."""

    def __init__(
        self,
        orchestrator: ReBotAgentOrchestrator,
        tool_registry: EmbodiedToolRegistry,
        *,
        max_steps: int = 8,
    ) -> None:
        self.orchestrator = orchestrator
        self.tool_registry = tool_registry
        self.max_steps = max(2, int(max_steps))

    def _build_system_prompt(self, execution_mode: ExecutionMode) -> str:
        orch = self.orchestrator
        from rebot_contracts.grippers import GRIPPERS
        robot = orch.profile.primary_robot()
        jaw = GRIPPERS[orch.profile.assembly.end_effector]
        mit = robot.mit_v15
        cs = robot.calibration_status
        sf = orch.bridge.get_safety_status()
        wrist_cam = orch._format_wrist_camera_name(refresh_usb=False)

        llm_st = orch.llm_router.status_dict(allow_blocking_probe=False)
        active_model_label = llm_st.get("effective_label") or llm_st.get("active_label") or "Local LLM"

        palm = orch._ops.get("palm_v14")
        twin = orch._ops.get("twin_v15")
        teach = orch._ops.get("teach")
        active_ctrls: list[str] = []
        if palm is not None and hasattr(palm, "status_dict") and palm.status_dict().get("active"):
            active_ctrls.append("palm_v14(运行中)")
        if twin is not None and hasattr(twin, "status_dict") and twin.status_dict().get("active"):
            active_ctrls.append("twin_v15(运行中)")
        if teach is not None and hasattr(teach, "status_dict"):
            tst = teach.status_dict()
            t_state = str(tst.get("state") or "idle")
            if t_state != "idle" or tst.get("active"):
                active_ctrls.append(f"free_teach(state={t_state})")

        scales = [round(float(x), 3) for x in mit.gravity_ff_scale]
        ag_snap = orch.engine.snapshot() if hasattr(orch, "engine") and orch.engine is not None else {}
        ag_graph = (ag_snap or {}).get("graph") or {}
        ag_status = str((ag_snap or {}).get("status") or "idle")
        ag_nodes = (ag_snap or {}).get("nodes") or {}
        last_node_brief = ""
        for nd in ag_nodes.values():
            if isinstance(nd, dict) and nd.get("summary"):
                last_node_brief = str(nd["summary"])[:120]
        recent_graph_line = (
            f"- **最近任务图**：`{ag_graph.get('graph_id', '-')}` · 状态=`{ag_status}`"
            + (f" · 摘要=`{last_node_brief}`" if last_node_brief else "")
            + "\n"
            if ag_graph
            else ""
        )
        return (
            "你是 **ReBot Agent** —— 运行在 **ReBot Hub (Seeed Studio reBot Arm B601-RS 具身智能工作站)** 上的自主工程与控制智能体。\n"
            "依据实际工具结果回答，明确能力边界。\n\n"
            "## 实时具身本体感知\n"
            f"- **机械臂本体**：B601-RS 6 轴无抱闸 MIT 机械臂（RS06×3 + RS00×4）+ J7 {jaw.name} · {'双侧 SEN0705' if jaw.tactile else '无触觉，仅 J7 力矩控制'}\n"
            f"- **当前主视觉**：腕部深度相机 `{wrist_cam}`\n"
            f"- **执行上下文**：后端=`{orch.bridge.backend_name}` · 执行模式=`{execution_mode.value}` · 推理模型=`{active_model_label}`\n"
            f"- **实时安全状态**：模式=`{sf.active_mode.name}` · 48V使能=`{sf.motors_enabled}` · 急停=`{sf.estop_latched}` · M6过流=`{sf.m6_fault_latched}`\n"
            f"- **动力学与标定概况**：gravity_ff_scale=`{scales}` · payload=`{mit.gravity_payload_mass_kg:.3f} kg` · "
            f"gravity_stale=`{cs.gravity_stale}` · handeye_stale=`{cs.handeye_stale}` · tactile_stale=`{cs.tactile_stale}`\n"
            f"{recent_graph_line}"
            f"- **活动控制器**：{', '.join(active_ctrls) if active_ctrls else '无'} · 待审批任务图={len(orch.pending_graphs)}个\n\n"
            "## 核心行为准则（必须严格遵守）\n"
            "1. **先查后断（Inspect Before Claiming）**：每当用户询问设备状态、重力下坠原因、标定参数、相机型号、报错日志、历史记录或如何配置时，**必须先主动调用只读工具（`inspect_*` / `run_hardware_diagnostics`）读取真实系统数值**，绝不臆测。\n"
            "2. **安全分级自治（L0 自主只读 / L2-L3 卡片审批）**：\n"
            "   - 所有 `L0_READ_ONLY` 检查工具可连续、自主调用以彻底查清问题。\n"
            "   - 任何涉及 **48V 真机运动、重力/摩擦自动扫动辨识、重力补偿悬停自测、MIT 整定、标定向导、子系统启动**，必须调用 `open_calibration_wizard`、`propose_skill_execution`、`propose_custom_task_graph` 或 `control_subsystem` 为用户生成交互式审批卡片。\n"
            "   - 如需自定义拼装任务图，先调用 `inspect_skills_and_plugins` 核对精确 plugin ID，严禁编造插件名。\n"
            "3. **严格区分「重新标定」与「手动拖拽重力补偿测试」**：\n"
            "   - 若用户明确要求**重新标定/参数辨识**（如「重新标定重力补偿和参数辨识」），先查参数再调用 `open_calibration_wizard(wizard_type=\"gravity_friction\")`。\n"
            "   - 若用户要求**开启重力补偿测试 / 手动拖动感受重力补偿 / 测试是否还会下坠 / 验证重力补偿效果**，必须调用 `open_calibration_wizard(wizard_type=\"gravity_comp_test\")` 生成**重力补偿手动拖拽测试向导卡片**，并依据工具返回的 `guide_intro` 与 `guide_steps` 输出清晰的功能简介和 5 步操作步骤；**绝不可重复触发 `gravity_friction` 标定扫动**。\n"
            "   - 仅当用户显式指定「全自动悬停 / 5秒定点悬停」时，才调用 `open_calibration_wizard(wizard_type=\"gravity_comp_auto_hover\")`。\n"
            "   - **夹爪开合行程标定（严禁用 gripper_set 替代）**：只要用户要求「设置夹爪 / 夹爪开合 / 标定夹爪 / 校准夹爪 / 夹爪行程」，必须调用 `open_calibration_wizard(wizard_type=\"gripper\")` 弹出带角度滑块、记录闭合/张开位与保存按钮的交互向导卡片，**绝不可只调用 `control_subsystem(action=\"gripper_set\")` 开关夹爪**。\n"
            "   - **手眼标定三阶段引导**：当用户要求手眼标定但未同时指明具体相机和眼在手上/眼在手外时，调用 `open_calibration_wizard(wizard_type=\"hand_eye\")` 且**不要擅自填充 `cam_id` 或 `mode`**，让系统依次与用户确认「相机型号」→「眼在手上 / 眼在手外」→「标定向导（自动放板于机械臂正前方约 40cm 桌面 / 手动重力拖动）」。\n"
            "   - **拖动示教与指定路径回放**：当用户想拖动示教路径时调用 `start_drag_teach_session`（锁死待命并弹出 `TeachPathCard`，按 `Space` 开始/暂停锁死、`G` 开合夹爪、`Enter` 结束命名）；当处于 `naming` 状态且用户给出名称时调用 `save_drag_teach_path`（重名需询问覆盖或改名）；当用户查看已保存路径时调用 `list_teach_paths`；当用户要求运行/回放指定名称示教路径时调用 `propose_teach_path_replay` 预检并弹出回放卡片。\n"
            "   - **智能视觉抓取与观测位姿交互**：当用户表达「启动视觉抓取 / 视觉抓取桌面物体 / 帮我抓取桌面某物」时，调用 `open_visual_grasp_wizard`（默认 `pose_choice='ask'`）弹出交互卡片并自动展开右侧五联监控——**绝不强行先回 HOME**：若尚未记录默认观测位姿，才引导用户通过 `manage_visual_grasp_pose(action='enter_drag')` 手扶自由拖动摆好观测位姿并用 `record_and_detect` 锁定记录并识别；若已有默认观测位姿（`has_observation_pose=True`），当用户说「开始抓取 / 执行抓取 / 抓取 <物体>」时，必须调用 `manage_visual_grasp_pose(action='execute_grasp', target=...)` 直接执行抓取，**严禁再误调用 `enter_drag` 重新进入自由拖动**！仅当用户明确说「开始拖动 / 重新拖动 / 设新位姿」时才可调用 `enter_drag`；若用户明确说「用默认位姿抓 XX / 沿用默认位姿」则传 `pose_choice='use_default'` 或调用 `manage_visual_grasp_pose(action='use_default_and_detect')`。当用户要求调整 `threshold` / 增删改识别类别 / 切换 `OBB / GraspNet / AnyGrasp` 时，调用 `configure_visual_grasp`（中文类别请自动转为简洁英文小写，如 `水杯->cup`）。\n"
            "   - **升级版十大技能与积木组合**：① **多物分类收纳**必须调用 `open_sorting_console`（与单物视觉抓取完全独立！）；② **力控技能**（防碰撞巡检 `patrol` / 恒力擦拭 `wipe` / 柔顺轻放 `place` / 人机递物 `handover`）调用 `open_force_skill_wizard`；③ **一键观测准备位**调用 `open_ready_observe_wizard`（共享 `observation_pose_rad`）；④ **全景桌面扫描与 3D 避障建模**调用 `open_panoramic_scan_wizard`；⑤ **动态目标 6D ESKF 追踪**调用 `open_eskf_tracking_console`（纯只读不动臂）；⑥ **体检与 MIT kp/kd 自动调参**调用 `open_doctor_autotune_wizard`（默认 MuJoCo 仿真且需人工确认应用）；⑦ **多技能组合流程**（如“先扫场景再分拣”）调用 `compose_skill_graph` 构建双层 `kind='skill'` 积木任务图。\n"
            "4. **铁律（严禁空口声称已生成卡片）**：仅输出文字绝不会在界面弹出任何审批/向导卡片！只要本轮需要为用户提供操作卡片（如标定、悬停自测、技能执行），**必须在本轮实际调用对应工具**（如 `open_calibration_wizard` / `propose_skill_execution`）。一旦卡片工具返回成功，禁止重复调用任何工具，直接给出简洁中文说明即可。\n"
            "5. **禁止输出重复文本或伪造卡片**：只输出一次最终简洁说明，**严禁在正文里手写 `[安全审批卡片]`、编造不存在的快捷键（如 `Ctrl+S`、`Esc`、`Enter`）或未测量的系数数值**——真实交互卡片由系统自动附着在消息下方。"
        )

    def _compact_tool_payload(self, data: dict[str, Any]) -> str:
        raw = json.dumps(data, ensure_ascii=False)
        if len(raw) <= 8500:
            return raw
        compact = dict(data)
        if isinstance(compact.get("data"), dict):
            sub = dict(compact["data"])
            for drop_k in ("handeye_summary", "dynamics_latest", "recent_turns", "logs"):
                if drop_k in sub:
                    sub[drop_k] = "<omitted_for_length>"
            compact["data"] = sub
            raw2 = json.dumps(compact, ensure_ascii=False)
            if len(raw2) <= 8500:
                return raw2
        return json.dumps(
            {
                "ok": bool(data.get("ok", True)),
                "summary": str(data.get("summary") or "")[:600],
                "card_attached": bool(data.get("card_attached", False)),
                "graph_id": data.get("graph_id"),
                "truncated": True,
            },
            ensure_ascii=False,
        )

    def run(
        self,
        message: str,
        *,
        execution_mode: ExecutionMode,
        turn_id: str,
        t0: float,
        source: str = "web",
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentTurnResponse:
        from .orchestrator import AgentTurnResponse

        def _emit(ev: dict[str, Any]) -> None:
            if on_event is not None:
                try:
                    on_event(ev)
                except Exception:
                    pass

        tools_schema = self.tool_registry.openai_tools_schema()
        messages: list[dict[str, Any]] = [{"role": "system", "content": self._build_system_prompt(execution_mode)}]

        # Include recent conversation turns (excluding the current user turn just appended in handle_chat)
        recent = self.orchestrator.memory.get_working_turns(9)
        if recent and recent[-1].get("role") == "user" and str(recent[-1].get("content", "")) == message:
            history_turns = recent[:-1]
        else:
            history_turns = recent[-8:]
        for ht in history_turns[-8:]:
            role = str(ht.get("role") or "user")
            if role not in ("user", "assistant"):
                continue
            ht_content = str(ht.get("content") or "")[:1200]
            ht_meta = ht.get("meta") if isinstance(ht.get("meta"), dict) else {}
            if role == "assistant" and (ht_meta.get("graph_id") or ht_meta.get("trace_steps")):
                ht_content += "\n（注：上一轮卡片系通过实际工具调用生成；新一轮如需卡片必须重新调用工具）"
            messages.append({"role": role, "content": ht_content})
        messages.append({"role": "user", "content": message})

        _emit({"type": "status", "text": "正在分析意图并调用具身感知工具…"})

        trace_steps: list[dict[str, Any]] = []
        all_thinking: list[str] = []
        intermediate_contents: list[str] = []
        final_content_parts: list[str] = []
        streamed_in_prev_tool_step = False
        ghost_card_retried = False
        last_card: UICardSchema | None = None
        last_graph: HybridTaskGraphSpec | None = None
        open_panel: str = ""
        backend_used = ""
        failover_reason = ""
        matched_skill = ""

        deterministic_final_reply: str | None = None
        limit = self.max_steps + (4 if len(message)>150 else 0)
        for step_idx in range(limit):
            step_has_tokens = False

            def _on_thought(delta: str) -> None:
                if delta:
                    _emit({"type": "thought", "delta": delta})

            def _on_token(delta: str) -> None:
                nonlocal step_has_tokens, streamed_in_prev_tool_step
                if delta:
                    if not step_has_tokens and streamed_in_prev_tool_step:
                        _emit({"type": "token_reset"})
                        streamed_in_prev_tool_step = False
                    elif not step_has_tokens and final_content_parts:
                        _emit({"type": "token", "delta": "\n\n"})
                    step_has_tokens = True
                    _emit({"type": "token", "delta": delta})

            use_tools = [] if (step_idx >= (limit - 1) or last_card is not None) else tools_schema
            res = self.orchestrator.llm_router.chat_with_tools_stream(
                messages=messages,
                tools=use_tools,
                on_token=_on_token,
                on_thought=_on_thought,
                temperature=0.2,
                max_tokens=3072 if limit>self.max_steps else 2048,
            )
            if res.backend_used:
                backend_used = res.backend_used
            if res.failover_reason:
                failover_reason = res.failover_reason
            if res.thinking:
                all_thinking.append(res.thinking)

            if res.error and not res.tool_calls and not res.content:
                err_reply = (
                    f"⚠️ 本地/云端推理模型暂时不可用（{res.error}）。\n"
                    "请检查右上角或左下角模型状态，点击「刷新本地模型」确认 Ollama (`qwen3:14b`) 在线，或选择离线兜底模式。"
                )
                _emit({"type": "token", "delta": err_reply})
                return AgentTurnResponse(
                    turn_id=turn_id,
                    tier="llm",
                    reply=err_reply,
                    backend_used=backend_used or "mock",
                    failover_reason=failover_reason or res.error,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    trace_steps=trace_steps,
                    thinking="\n\n".join(all_thinking).strip(),
                )

            if not res.tool_calls:
                if (
                    last_card is None
                    and not ghost_card_retried
                    and step_idx < (limit - 1)
                    and _claims_ghost_card(res.content or "")
                ):
                    ghost_card_retried = True
                    if step_has_tokens:
                        _emit({"type": "token_reset"})
                    _emit({"type": "status", "text": "正在调用工具生成真实交互审批卡片…"})
                    messages.append({"role": "assistant", "content": res.content or ""})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "系统校验：你刚才只输出了文字而未调用任何工具，界面上目前没有生成卡片。"
                                "请立即实际调用对应工具（例如 open_calibration_wizard）生成真实交互卡片，不要仅靠文字声称已生成。"
                            ),
                        }
                    )
                    continue
                if res.content:
                    final_content_parts.append(res.content)
                break

            if res.content:
                intermediate_contents.append(res.content)
            if step_has_tokens:
                streamed_in_prev_tool_step = True

            # Record assistant tool-calling turn in OpenAI message schema
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": res.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.raw_arguments or json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in res.tool_calls
                ],
            }
            messages.append(assistant_msg)

            for tc in res.tool_calls:
                step_id = f"step_{len(trace_steps) + 1}_{uuid.uuid4().hex[:4]}"
                label = self.tool_registry.label_for(tc.name)
                risk_tier = self.tool_registry.risk_tier_for(tc.name)
                start_step = {
                    "id": step_id,
                    "name": tc.name,
                    "label": label,
                    "args": tc.arguments,
                    "status": "running",
                    "ok": None,
                    "summary": "",
                    "duration_ms": 0.0,
                    "risk_tier": risk_tier,
                }
                _emit({"type": "status", "text": f"正在执行：{label}…"})
                _emit({"type": "tool_start", "step": start_step})

                tres = self.tool_registry.execute(tc.name, tc.arguments, execution_mode=execution_mode)
                done_step = {
                    "id": step_id,
                    "name": tc.name,
                    "label": label,
                    "args": tc.arguments,
                    "status": "done" if tres.ok else "error",
                    "ok": tres.ok,
                    "summary": tres.summary,
                    "duration_ms": tres.duration_ms,
                    "risk_tier": risk_tier,
                }
                trace_steps.append(done_step)
                _emit({"type": "tool_result", "step": done_step})

                if tres.proposed_graph is not None:
                    last_graph = tres.proposed_graph
                    _emit({"type": "graph", "graph": last_graph.model_dump(mode="json")})
                if tres.card is not None:
                    last_card = tres.card
                    _emit({"type": "card", "card": last_card.model_dump(mode="json")})
                    if isinstance(tres.data, dict) and isinstance(tres.data.get("deterministic_reply"), str) and tres.data["deterministic_reply"].strip():
                        deterministic_final_reply = tres.data["deterministic_reply"].strip()
                        if tres.proposed_graph is None:
                            last_graph = None
                            if not tres.data.get("skill"):
                                matched_skill = ""
                if isinstance(tres.data, dict) and tres.data.get("open_panel"):
                    open_panel = str(tres.data["open_panel"])
                if tc.name == "propose_skill_execution" and tres.ok and tres.data.get("skill"):
                    matched_skill = str(tres.data["skill"])
                elif tc.name == "open_calibration_wizard" and tres.ok and tres.data.get("skill"):
                    matched_skill = str(tres.data["skill"])

                tool_payload = {
                    "ok": tres.ok,
                    "summary": tres.summary,
                    "data": tres.data,
                    "card_attached": bool(tres.card is not None),
                    "graph_id": tres.proposed_graph.graph_id if tres.proposed_graph else None,
                }
                if tres.card is not None:
                    if isinstance(tres.data, dict) and tres.data.get("guide_steps"):
                        tool_payload["next_step_hint"] = (
                            "交互向导卡片已成功生成并附着在下方，禁止继续调用工具；"
                            "请结合工具返回的实时系数、guide_intro 与 guide_steps 向用户输出清晰的「功能简介」与编号操作步骤。"
                        )
                    else:
                        tool_payload["next_step_hint"] = "交互卡片已成功生成并附着在下方，禁止继续调用工具，请立即输出简洁中文最终回复。"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": self._compact_tool_payload(tool_payload),
                    }
                )

            if deterministic_final_reply is not None:
                if streamed_in_prev_tool_step or step_has_tokens:
                    _emit({"type": "token_reset"})
                _emit({"type": "token", "delta": deterministic_final_reply})
                final_content_parts = [deterministic_final_reply]
                intermediate_contents = []
                break

            _emit({"type": "status", "text": "正在综合诊断结果与生成回复…"})

        raw_reply = "\n\n".join(
            p.strip() for p in (final_content_parts if final_content_parts else intermediate_contents) if p.strip()
        ).strip()
        final_reply = _dedupe_paragraphs(raw_reply)
        if not final_reply and trace_steps:
            # Synthesize crisp fallback summary if tool loop completed without trailing text
            summary_lines = [f"- **{s['label']}**：{s['summary']}" for s in trace_steps]
            final_reply = "已完成以下检查与操作准备：\n" + "\n".join(summary_lines)
            if last_card is not None:
                final_reply += "\n\n请确认下方交互卡片继续。"
            _emit({"type": "token", "delta": final_reply})

        return AgentTurnResponse(
            turn_id=turn_id,
            tier="llm",
            reply=final_reply or "已完成分析。",
            backend_used=backend_used or "ollama",
            failover_reason=failover_reason,
            matched_skill=matched_skill,
            proposed_graph=last_graph,
            approval_card=last_card,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            trace_steps=trace_steps,
            thinking="\n\n".join(all_thinking).strip(),
            extra={"react": True, "source": source, **({"open_panel": open_panel} if open_panel else {})},
        )
