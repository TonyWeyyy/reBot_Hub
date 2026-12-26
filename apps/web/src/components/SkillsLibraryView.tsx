import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Bot,
  Check,
  Edit3,
  FolderOpen,
  GitBranch,
  Hand,
  Pause,
  Play,
  Radar,
  RefreshCw,
  RotateCcw,
  Save,
  Search,
  ShieldCheck,
  Sparkles,
  Square,
  Trash2,
  Wrench,
  X,
  Zap,
} from "lucide-react";
import type { ConfirmDialogOptions } from "@rebot/ui-kit";
import type {
  ExecutionMode,
  FreeTeachStatus,
  HybridTaskGraphSpec,
  ReBotClient,
  SkillItem,
  TaughtPathMeta,
} from "@rebot/protocol-sdk";

interface SkillsLibraryViewProps {
  skills: SkillItem[];
  executionMode: ExecutionMode;
  client?: ReBotClient;
  freeTeach?: FreeTeachStatus | null;
  isRealBackend?: boolean;
  onFreeTeachUpdate?: (ft: FreeTeachStatus) => void;
  onOpenTwin?: () => void;
  onOpenInGraph: (graph: HybridTaskGraphSpec) => void;
  onRunSkill: (skill: SkillItem) => Promise<void>;
  onSendToAgent: (prompt: string) => void;
  onInvokeSkillInAgent?: (skill: SkillItem) => void;
  onAddBlockToGraph?: (skill: SkillItem) => void;
  onConfirm?: (options: ConfirmDialogOptions) => Promise<boolean>;
}

function useSkillList(key: string) {
  const [items, setItems] = useState<string[]>(() => {
    try {
      const parsed = JSON.parse(localStorage.getItem(key) || "[]");
      return Array.isArray(parsed) ? parsed.filter(v => typeof v === "string") : [];
    } catch { return []; }
  });
  useEffect(() => {
    try { localStorage.setItem(key, JSON.stringify(items)); } catch { /* Session-only storage */ }
  }, [items, key]);
  return [items, setItems] as const;
}

const CATEGORIES = [
  "全部",
  "拖动示教",
  "抓取搬运",
  "力控作业",
  "感知巡检",
  "视觉遥操",
  "安全动作",
  "标定运维",
  "自定义组合",
] as const;

const SPEED_OPTIONS = [0.5, 0.75, 1.0, 1.2] as const;

const CAT_ICON: Record<string, React.ReactNode> = {
  拖动示教: <Hand size={14} />,
  抓取搬运: <Hand size={14} />,
  力控作业: <Activity size={14} />,
  感知巡检: <Radar size={14} />,
  视觉遥操: <Sparkles size={14} />,
  安全动作: <ShieldCheck size={14} />,
  标定运维: <Wrench size={14} />,
};

const RISK_META: Record<string, { label: string; cls: string }> = {
  L0_READONLY: { label: "L0 只读安全", cls: "rb-pill-ok" },
  L1_SIM_OR_FILTER: { label: "L1 感知/护栏", cls: "rb-pill-accent" },
  L2_REAL_MOTION: { label: "L2 动臂作业", cls: "rb-pill-warn" },
  L3_CONTACT_OR_CALIB: { label: "L3 力控接触", cls: "rb-pill-danger" },
};

const STATE_META: Record<string, { label: string; cls: string; hint: string }> = {
  idle: {
    label: "空闲待命",
    cls: "",
    hint: "点击「开启示教」将在 HOLD_GRAVITY 保位锁定状态下待命，按下 Space 才进入零刚度拖动。",
  },
  armed: {
    label: "已就绪 · 锁臂待命",
    cls: "rb-pill-accent",
    hint: "按 Space 开始拖动录制 · G 切换夹爪 · Enter 结束（当前 HOLD_GRAVITY 保位）。",
  },
  recording: {
    label: "正在拖动录制",
    cls: "rb-pill-ok",
    hint: "手拉机械臂示教中 · 按 Space 暂停并锁死保位 · G 切换夹爪 · Enter 结束并命名。",
  },
  paused: {
    label: "已暂停 · 锁臂保位",
    cls: "rb-pill-warn",
    hint: "空闲暂停时间会自动跳过 · 按 G 补录约 0.6s 原地夹爪动作 · Space 继续拖动 · Enter 结束命名。",
  },
  naming: {
    label: "待命名保存",
    cls: "rb-pill-accent",
    hint: "机械臂已锁死保位且全局热键监听已停止，可安全输入路径名称并保存。",
  },
  replaying: {
    label: "正在回放",
    cls: "rb-pill-ok",
    hint: "按 Space 暂停/继续 · 按 Esc 中止回放 · F12 硬件急停。",
  },
  replay_paused: {
    label: "回放已暂停",
    cls: "rb-pill-warn",
    hint: "当前保持看门狗心跳保位 · 按 Space 继续回放 · 按 Esc 中止。",
  },
};

function extractErr(err: unknown): string {
  if (err instanceof Error) return err.message;
  return String(err);
}

export const SkillsLibraryView: React.FC<SkillsLibraryViewProps> = React.memo(
  ({
    skills,
    executionMode,
    client,
    freeTeach,
    isRealBackend = false,
    onFreeTeachUpdate,
    onOpenTwin,
    onOpenInGraph,
    onRunSkill,
    onSendToAgent,
    onInvokeSkillInAgent,
    onAddBlockToGraph,
    onConfirm,
  }) => {
    const [activeCat, setActiveCat] = useState<string>("全部");
    const [query, setQuery] = useState<string>("");
    const [favorites, setFavorites] = useSkillList("rebot.skills.favorites");
    const [recent, setRecent] = useSkillList("rebot.skills.recent");
    const [list, setList] = useState<"全部技能" | "我的收藏" | "最近使用">("全部技能");
    const [runningSkill, setRunningSkill] = useState<string>("");
    const [toast, setToast] = useState<{ tone: "info" | "ok" | "warn" | "danger"; text: string } | null>(null);

    // Inline teach panel & named paths state
    const [namedPaths, setNamedPaths] = useState<TaughtPathMeta[]>([]);
    const [pathsDir, setPathsDir] = useState<string>("");
    const [loadingPaths, setLoadingPaths] = useState<boolean>(false);
    const [teachBusy, setTeachBusy] = useState<string>("");
    const [panelExpanded, setPanelExpanded] = useState<boolean>(false);
    const [draftName, setDraftName] = useState<string>("");
    const [dupOverwriteName, setDupOverwriteName] = useState<string>("");
    const [speedByPath, setSpeedByPath] = useState<Record<string, number>>({});
    const [editingPath, setEditingPath] = useState<string>("");
    const [renameValue, setRenameValue] = useState<string>("");
    const [renameDupName, setRenameDupName] = useState<string>("");

    const nameInputRef = useRef<HTMLInputElement | null>(null);
    const pathsSectionRef = useRef<HTMLDivElement | null>(null);
    const teachConsoleRef = useRef<HTMLElement | null>(null);
    const prevTeachStateRef = useRef<string>("idle");

    const tState = freeTeach?.state || "idle";
    useEffect(() => {
      if (tState !== "idle" && prevTeachStateRef.current === "idle") {
        window.setTimeout(() => {
          teachConsoleRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }, 60);
      }
      prevTeachStateRef.current = tState;
    }, [tState]);
    const isTeachActive = tState !== "idle";
    const isRecordingOrPaused = tState === "armed" || tState === "recording" || tState === "paused";
    const isReplaying = tState === "replaying" || tState === "replay_paused";
    const showTeachConsole =
      Boolean(client) && (panelExpanded || activeCat === "拖动示教" || isTeachActive);
    const showPathsSection =
      Boolean(client) && (activeCat === "全部" || activeCat === "拖动示教");

    const loadPaths = useCallback(async () => {
      if (!client) return;
      setLoadingPaths(true);
      try {
        const res = await client.listTeachPaths();
        if (res.ok) {
          setNamedPaths(res.paths || []);
          setPathsDir(res.paths_dir || "");
        }
      } catch {
        // Keep last visible list on transient polling errors
      } finally {
        setLoadingPaths(false);
      }
    }, [client]);

    useEffect(() => {
      void loadPaths();
    }, [loadPaths]);

    // Refresh path list whenever backend path count changes (e.g. saved from Agent chat card)
    const savedCount = freeTeach?.saved_paths_count;
    useEffect(() => {
      if (savedCount !== undefined) {
        void loadPaths();
      }
    }, [savedCount, loadPaths]);

    // Auto-focus path naming input upon entering naming state
    useEffect(() => {
      if (tState === "naming") {
        setPanelExpanded(true);
        const timer = window.setTimeout(() => nameInputRef.current?.focus(), 60);
        return () => window.clearTimeout(timer);
      }
      setDupOverwriteName("");
    }, [tState]);

    const applyFreeTeach = useCallback(
      (ft?: FreeTeachStatus | null) => {
        if (ft && onFreeTeachUpdate) onFreeTeachUpdate(ft);
      },
      [onFreeTeachUpdate]
    );

    const runTeachOp = useCallback(
      async (key: string, fn: () => Promise<void>) => {
        setTeachBusy(key);
        try {
          await fn();
        } catch (err) {
          setToast({ tone: "danger", text: `操作失败: ${extractErr(err)}` });
        } finally {
          setTeachBusy("");
        }
      },
      []
    );

    const handleSaveDraft = useCallback(
      async (overwrite: boolean) => {
        if (!client) return;
        const clean = draftName.trim();
        if (!clean) {
          setToast({ tone: "warn", text: "请输入示教路径名称（支持中文、字母、数字、下划线）。" });
          nameInputRef.current?.focus();
          return;
        }
        await runTeachOp("save", async () => {
          const res = await client.saveTeachPath({ name: clean, overwrite });
          applyFreeTeach(res.free_teach);
          if (!res.ok) {
            if (res.error === "name_exists") {
              setDupOverwriteName(clean);
              setToast({
                tone: "warn",
                text: `路径「${clean}」已存在，请修改名称或点击「覆盖保存」。`,
              });
              return;
            }
            setToast({ tone: "danger", text: res.error || "保存示教路径失败" });
            return;
          }
          setDraftName("");
          setDupOverwriteName("");
          await loadPaths();
          setToast({
            tone: res.canonical_warning ? "warn" : "ok",
            text:
              `已保存示教路径「${res.path?.name || clean}」` +
              (res.file_path ? `（${res.file_path}）` : "") +
              (res.canonical_warning ? `。数据集同步警告：${res.canonical_warning}` : ""),
          });
        });
      },
      [client, draftName, runTeachOp, applyFreeTeach, loadPaths]
    );

    const handleRenameSubmit = useCallback(
      async (oldName: string, overwrite = false) => {
        if (!client) return;
        const nextName = renameValue.trim();
        if (!nextName) {
          setToast({ tone: "warn", text: "新路径名称不能为空。" });
          return;
        }
        await runTeachOp(`ren_${oldName}`, async () => {
          const res = await client.renameTeachPath(oldName, { new_name: nextName, overwrite });
          if (!res.ok) {
            if (res.error === "name_exists") {
              setRenameDupName(nextName);
              setToast({
                tone: "warn",
                text: `目标名称「${nextName}」已存在，可更换名称或再次点击「覆盖」。`,
              });
              return;
            }
            setToast({ tone: "danger", text: res.detail || res.error || "重命名失败" });
            return;
          }
          setEditingPath("");
          setRenameValue("");
          setRenameDupName("");
          await loadPaths();
          setToast({ tone: "ok", text: `已重命名：「${oldName}」 → 「${res.name || nextName}」。` });
        });
      },
      [client, renameValue, runTeachOp, loadPaths]
    );

    const handleReplayPath = useCallback(
      async (meta: TaughtPathMeta, mode: "dry" | "run") => {
        if (!client) return;
        const speedScale = speedByPath[meta.name] ?? 1.0;
        const targetMode: ExecutionMode = mode === "dry" ? "REAL_DRY_RUN" : executionMode;
        if (mode === "run" && isRealBackend && !["REAL_STEP", "REAL_AUTO"].includes(targetMode)) {
          setToast({
            tone: "warn",
            text: "真机当前处于预演/仿真模式，请先切换为 REAL_STEP 或 REAL_AUTO 后再实机回放。",
          });
          return;
        }
        await runTeachOp(`${mode}_${meta.name}`, async () => {
          if (mode === "run") {
            const plan = await client.previewTeachPath(meta.name, speedScale);
            if (!plan.ok || !plan.right_wall_ok || !plan.revision) {
              setToast({
                tone: "danger",
                text: plan.detail || plan.right_wall_error || "路径安全预检未通过，已拦截回放。",
              });
              return;
            }
            if (isRealBackend && onConfirm) {
              const ok = await onConfirm({
                title: `真机回放示教路径：${meta.name}`,
                badge: `48V REAL · ${targetMode} · ${speedScale}x`,
                tone: "danger",
                description: `起点偏差 ${plan.start_delta_deg ?? 0}°，请确认实体墙面及全臂路径净空。将以 ${speedScale}x 倍速回放。`,
                checklist: [
                  "确认机械臂工作区 0.6 m 内无人员或障碍物",
                  "运行中可按 Space 暂停/继续，Esc 中止，F12 硬件急停",
                ],
                confirmLabel: "确认回放路径",
              });
              if (!ok) return;
            }
            const res = await client.replayTeachPath({
              name: meta.name,
              revision: plan.revision,
              speed_scale: speedScale,
              execution_mode: targetMode,
              background: true,
            });
            applyFreeTeach(res.free_teach);
            if (!res.ok) {
              setToast({ tone: "danger", text: res.detail || res.error || "启动回放失败" });
              return;
            }
            setToast({
              tone: "ok",
              text: `已启动回放「${meta.name}」（${targetMode}，${speedScale}x）。运行中按 Space 暂停 / Esc 中止。`,
            });
            return;
          }

          const res = await client.replayTeachPath({
            name: meta.name,
            speed_scale: speedScale,
            execution_mode: "REAL_DRY_RUN",
            background: false,
          });
          applyFreeTeach(res.free_teach);
          if (!res.ok) {
            setToast({ tone: "danger", text: res.detail || res.error || "影子预演失败" });
            return;
          }
          setToast({
            tone: "ok",
            text: `已在 3D 数字孪生生成「${meta.name}」影子预演（${res.waypoints_replayed ?? 0} 路点，${speedScale}x）。`,
          });
        });
      },
      [client, speedByPath, executionMode, isRealBackend, onConfirm, runTeachOp, applyFreeTeach]
    );

    const openPathInGraph = useCallback(
      (meta: TaughtPathMeta) => {
        const speedScale = speedByPath[meta.name] ?? 1.0;
        const graph: HybridTaskGraphSpec = {
          graph_id: `teach_replay_${Date.now()}`,
          version: "1.0",
          robot_id: "b601_rs_primary",
          execution_mode: executionMode,
          global_safety: {
            cbf_enabled: false,
            tactile_guard: false,
            max_speed_rad_s: 0.5,
          },
          nodes: [
            {
              id: "replay_taught_path",
              kind: "action",
              plugin: "teach.replay_path",
              params: {
                path_name: meta.name,
                speed_scale: speedScale,
              },
              next: null,
              breakpoint: false,
              streaming_nodes: [],
            },
          ],
        };
        onOpenInGraph(graph);
      },
      [speedByPath, executionMode, onOpenInGraph]
    );

    const counts = useMemo(() => {
      const m: Record<string, number> = { 全部: skills.length };
      for (const s of skills) {
        const c = s.category || "通用";
        m[c] = (m[c] || 0) + 1;
      }
      return m;
    }, [skills]);

    const filtered = useMemo(() => {
      const q = query.trim().toLowerCase();
      const values = skills.filter((s) => {
        if (list === "我的收藏" && !favorites.includes(s.name)) return false;
        if (list === "最近使用" && !recent.includes(s.name)) return false;
        if (activeCat !== "全部" && (s.category || "通用") !== activeCat) return false;
        if (!q) return true;
        return (
          s.title.toLowerCase().includes(q) ||
          s.name.toLowerCase().includes(q) ||
          s.description.toLowerCase().includes(q) ||
          s.triggers.some((t) => t.toLowerCase().includes(q))
        );
      });
      return list === "最近使用" ? values.sort((a, b) => recent.indexOf(a.name) - recent.indexOf(b.name)) : values;
    }, [skills, activeCat, query, list, favorites, recent]);

    const filteredPaths = useMemo(() => {
      const q = query.trim().toLowerCase();
      if (!q) return namedPaths;
      return namedPaths.filter(
        (p) =>
          p.name.toLowerCase().includes(q) ||
          (p.description || "").toLowerCase().includes(q)
      );
    }, [namedPaths, query]);

    const stateMeta = STATE_META[tState] ?? STATE_META.idle;
    const toastBorder =
      toast?.tone === "danger"
        ? "var(--danger-border, #f87171)"
        : toast?.tone === "warn"
        ? "var(--warn-border, #f59e0b)"
        : toast?.tone === "ok"
        ? "var(--ok-border, #34d399)"
        : "var(--accent-border)";
    const toastColor =
      toast?.tone === "danger"
        ? "var(--danger, #dc2626)"
        : toast?.tone === "warn"
        ? "var(--warn, #d97706)"
        : toast?.tone === "ok"
        ? "var(--ok, #059669)"
        : "var(--accent)";

    return (
      <div className="rb-stack">
        <div className="rb-page-head">
          <div>
            <h2 className="rb-page-title">具身技能库（Skills Gallery）</h2>
            <p className="rb-page-sub">
              {skills.length} 套开箱即用技能 · {namedPaths.length} 条已录制示教路径 · 当前模式 ({executionMode})
            </p>
          </div>
          <div className="rb-row" style={{ gap: 8, flexWrap: "wrap" }}>
            {client && (
              <button
                type="button"
                className={`rb-btn ${isTeachActive ? "rb-btn-primary" : ""}`}
                onClick={() => setPanelExpanded((v) => !v)}
              >
                <Hand size={13} />
                {isTeachActive ? "示教进行中" : showTeachConsole ? "收起示教台" : "拖动示教台"}
              </button>
            )}
            <div className="rb-station-actions" role="group" aria-label="筛选技能">
              {(["全部技能", "我的收藏", "最近使用"] as const).map(item =>
                <button key={item} aria-pressed={item === list} onClick={() => setList(item)}>{item}</button>)}
            </div>
            <div className="rb-skill-search-wrap">
              <Search size={13} className="rb-muted" />
              <input
                type="text"
                className="rb-skill-search-input"
                placeholder="搜索技能、示教路径或语音触发词..."
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </div>
          </div>
        </div>

        {/* Category Segmented Bar */}
        <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
          {CATEGORIES.map((cat) => {
            const active = activeCat === cat;
            return (
              <button
                key={cat}
                type="button"
                className={`rb-chip ${active ? "active" : ""}`}
                style={{ padding: "5px 11px", fontSize: 12 }}
                onClick={() => setActiveCat(cat)}
              >
                {CAT_ICON[cat]}
                <span>{cat}</span>
                <span className="rb-mono" style={{ fontSize: 10.5, opacity: 0.72 }}>
                  {counts[cat] ?? 0}
                  {cat === "拖动示教" && namedPaths.length > 0 ? `+${namedPaths.length}` : ""}
                </span>
              </button>
            );
          })}
        </div>

        {toast && (
          <div
            className="rb-card"
            style={{
              padding: "8px 12px",
              borderColor: toastBorder,
              flexDirection: "row",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 8,
            }}
          >
            <span className="rb-mono" style={{ fontSize: 11.5, color: toastColor }}>
              {toast.text}
            </span>
            <button
              type="button"
              className="rb-mini-btn"
              onClick={() => setToast(null)}
              aria-label="关闭提示"
            >
              <X size={11} />
            </button>
          </div>
        )}

        {/* Inline Live Kinesthetic Drag-Teaching Console */}
        {showTeachConsole && client && (
          <section ref={teachConsoleRef} className="rb-card rb-teach-console">
            <div className="rb-card-head">
              <span className="rb-card-title">
                <Hand size={14} className="rb-text-accent" />
                拖动示教实时控制台（与 Agent 对话卡片双向同步）
              </span>
              <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
                <span className={`rb-pill rb-mono ${stateMeta.cls}`} style={{ fontSize: 10.5 }}>
                  {stateMeta.label}
                </span>
                {freeTeach?.evdev_active && (
                  <span className="rb-pill rb-mono rb-pill-ok" style={{ fontSize: 10 }}>
                    全局键盘 evdev 已激活
                  </span>
                )}
              </div>
            </div>

            <div className="rb-muted" style={{ fontSize: 11.5, lineHeight: 1.5 }}>
              {stateMeta.hint}
            </div>

            {(freeTeach?.input_error || freeTeach?.guard_reason || freeTeach?.evdev_error || freeTeach?.replay_error) && (
              <div className="rb-teach-alert rb-mono">
                {freeTeach.input_error && <div>输入/保位提示：{freeTeach.input_error}</div>}
                {freeTeach.guard_reason && <div>安全保护：{freeTeach.guard_reason}</div>}
                {freeTeach.replay_error && <div>回放状态：{freeTeach.replay_error}</div>}
                {freeTeach.evdev_error && <div>全局按键监听：{freeTeach.evdev_error}</div>}
              </div>
            )}

            <div className="rb-teach-metrics rb-mono">
              <span>帧数：{freeTeach?.frames_recorded ?? 0}</span>
              <span>时长：{(freeTeach?.duration_s ?? 0).toFixed(1)}s</span>
              <span>分段：{freeTeach?.segment_count ?? 0}</span>
              <span>
                夹爪：{freeTeach?.gripper_open ? "张开" : "闭合"}
                {typeof freeTeach?.gripper_deg === "number" ? ` (${freeTeach.gripper_deg.toFixed(0)}°)` : ""}
              </span>
              <span>夹爪事件：{freeTeach?.gripper_events ?? 0}</span>
            </div>

            {tState === "idle" && (
              <div className="rb-row" style={{ gap: 8, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="rb-btn rb-btn-primary"
                  disabled={Boolean(teachBusy)}
                  onClick={() =>
                    void runTeachOp("open", async () => {
                      const res = await client.openTeachSession();
                      applyFreeTeach(res.free_teach);
                      setToast({
                        tone: "ok",
                        text: "已进入锁臂待命（HOLD_GRAVITY）。按 Space 开始自由拖动，G 切换夹爪，Enter 结束并命名。",
                      });
                    })
                  }
                >
                  <Hand size={13} />
                  {teachBusy === "open" ? "启动中..." : "开启拖动示教（锁臂待命）"}
                </button>
                <span className="rb-muted" style={{ fontSize: 11 }}>
                  支持快捷键：<kbd>Space</kbd> 开始/暂停 · <kbd>G</kbd> 夹爪 · <kbd>Enter</kbd> 结束命名
                </span>
              </div>
            )}

            {isRecordingOrPaused && (
              <div className="rb-row" style={{ gap: 8, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className={`rb-btn ${tState === "recording" ? "" : "rb-btn-primary"}`}
                  disabled={Boolean(teachBusy)}
                  onClick={() =>
                    void runTeachOp("toggle", async () => {
                      const res = await client.toggleTeachSession("web_ui");
                      applyFreeTeach(res.free_teach);
                    })
                  }
                >
                  {tState === "recording" ? <Pause size={13} /> : <Play size={13} />}
                  {tState === "recording" ? "暂停锁臂 (Space)" : tState === "armed" ? "开始拖动 (Space)" : "继续拖动 (Space)"}
                </button>
                <button
                  type="button"
                  className="rb-btn"
                  disabled={Boolean(teachBusy)}
                  onClick={() =>
                    void runTeachOp("gripper", async () => {
                      const res = await client.toggleTeachGripper("web_ui");
                      applyFreeTeach(res.free_teach);
                      if (!res.ok) {
                        setToast({ tone: "warn", text: res.error || "夹爪操作被拒绝" });
                      }
                    })
                  }
                >
                  夹爪{freeTeach?.gripper_open ? "闭合" : "张开"} (G)
                </button>
                <button
                  type="button"
                  className="rb-btn rb-btn-danger"
                  disabled={Boolean(teachBusy)}
                  onClick={() =>
                    void runTeachOp("finish", async () => {
                      const res = await client.finishTeachSession("web_ui");
                      applyFreeTeach(res.free_teach);
                      if (!res.ok) {
                        setToast({ tone: "warn", text: res.detail || res.error || "尚未录制到有效帧" });
                      }
                    })
                  }
                >
                  <Square size={12} />
                  结束并命名 (Enter)
                </button>
              </div>
            )}

            {tState === "naming" && (
              <div className="rb-row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                <input
                  ref={nameInputRef}
                  type="text"
                  className="rb-input"
                  style={{ flex: "1 1 220px", maxWidth: 340 }}
                  placeholder="输入示教路径名称（如：倒水路径）"
                  value={draftName}
                  onChange={(e) => {
                    setDraftName(e.target.value);
                    if (dupOverwriteName) setDupOverwriteName("");
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      void handleSaveDraft(Boolean(dupOverwriteName && dupOverwriteName === draftName.trim()));
                    }
                  }}
                />
                {dupOverwriteName && dupOverwriteName === draftName.trim() ? (
                  <button
                    type="button"
                    className="rb-btn rb-btn-danger"
                    disabled={Boolean(teachBusy)}
                    onClick={() => void handleSaveDraft(true)}
                  >
                    <Save size={12} />
                    确认覆盖保存
                  </button>
                ) : (
                  <button
                    type="button"
                    className="rb-btn rb-btn-primary"
                    disabled={Boolean(teachBusy)}
                    onClick={() => void handleSaveDraft(false)}
                  >
                    <Save size={12} />
                    保存至路径库
                  </button>
                )}
                <button
                  type="button"
                  className="rb-btn"
                  disabled={Boolean(teachBusy)}
                  onClick={() =>
                    void runTeachOp("discard", async () => {
                      const res = await client.discardTeachSession();
                      applyFreeTeach(res.free_teach);
                      setDraftName("");
                      setDupOverwriteName("");
                      setToast({ tone: "info", text: "已放弃本次示教草稿。" });
                    })
                  }
                >
                  放弃草稿
                </button>
              </div>
            )}

            {isReplaying && (
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                <div className="rb-teach-progress-track">
                  <div
                    className="rb-teach-progress-fill"
                    style={{ width: `${Math.round((freeTeach?.replay_progress ?? 0) * 100)}%` }}
                  />
                </div>
                <div className="rb-row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
                  <span className="rb-mono" style={{ fontSize: 11.5 }}>
                    正在回放「{freeTeach?.replay_path_name || "-"}」 · {freeTeach?.replay_step ?? 0}/
                    {freeTeach?.replay_total ?? 0} 步（{Math.round((freeTeach?.replay_progress ?? 0) * 100)}%）
                  </span>
                  <div className="rb-row" style={{ gap: 6 }}>
                    <button
                      type="button"
                      className="rb-btn"
                      disabled={Boolean(teachBusy)}
                      onClick={() =>
                        void runTeachOp("rp_pause", async () => {
                          const res = await client.toggleTeachReplayPause("web_ui");
                          applyFreeTeach(res.free_teach);
                          window.setTimeout(() => {
                            teachConsoleRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
                          }, 60);
                        })
                      }
                    >
                      {tState === "replay_paused" ? <Play size={12} /> : <Pause size={12} />}
                      {tState === "replay_paused" ? "继续 (Space)" : "暂停 (Space)"}
                    </button>
                    <button
                      type="button"
                      className="rb-btn rb-btn-danger"
                      disabled={Boolean(teachBusy)}
                      onClick={() =>
                        void runTeachOp("rp_stop", async () => {
                          const res = await client.stopTeachReplay("web_ui");
                          applyFreeTeach(res.free_teach);
                          window.setTimeout(() => {
                            teachConsoleRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
                          }, 60);
                          setToast({
                            tone: res.stopped ? "info" : "warn",
                            text: res.stopped ? "已中止示教路径回放。" : "未确认回放已停止，请检查实时状态。",
                          });
                        })
                      }
                    >
                      <Square size={12} />
                      中止 (Esc)
                    </button>
                  </div>
                </div>
              </div>
            )}
          </section>
        )}

        {/* Built-in Skills Gallery Grid */}
        <div className="rb-skill-gallery">
          {filtered.map((sk) => {
            const risk = RISK_META[sk.risk_tier] ?? { label: sk.risk_tier, cls: "" };
            const nodes = sk.workflow?.nodes ?? [];
            const isBusy = runningSkill === sk.name;
            const isDragTeachSkill = nodes.some((n) => n.plugin === "teach.drag_session");
            const isReplayTemplateSkill =
              nodes.length === 1 &&
              nodes[0].plugin === "teach.replay_path" &&
              !String(nodes[0].params?.path_name || "").trim();

            return (
              <article key={sk.name} className="rb-skill-card">
                <div className="rb-skill-card-top">
                  <span className="rb-skill-cat-pill">
                    {CAT_ICON[sk.category || ""] ?? <Zap size={12} />}
                    <span>{sk.category || "通用"}</span>
                  </span>
                  <button className="rb-favorite" aria-pressed={favorites.includes(sk.name)}
                    aria-label={(favorites.includes(sk.name) ? "取消收藏 " : "收藏 ") + sk.title}
                    onClick={() => setFavorites(prev => prev.includes(sk.name) ? prev.filter(id => id !== sk.name) : [sk.name, ...prev])}>
                    {favorites.includes(sk.name) ? "★" : "☆"}
                  </button>
                  <span className={"rb-pill rb-mono " + risk.cls} style={{ fontSize: 12 }}>
                    {risk.label}
                  </span>
                </div>

                <div>
                  <h3 className="rb-skill-title">{sk.title}</h3>
                  <p className="rb-skill-desc">{sk.description}</p>
                </div>

                {nodes.length > 0 && (
                  <div className="rb-skill-pipeline rb-mono" title={nodes.map((n) => n.plugin).join(" → ")}>
                    <span style={{ whiteSpace: "nowrap", flexShrink: 0 }}>{nodes.length} 节点</span>
                    <span className="rb-muted" style={{ flexShrink: 0 }}>·</span>
                    <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {nodes
                        .slice(0, 4)
                        .map((n) => n.id)
                        .join(" → ")}
                      {nodes.length > 4 ? " → …" : ""}
                    </span>
                  </div>
                )}

                <div className="rb-skill-triggers">
                  {sk.triggers.slice(0, 4).map((t) => (
                    <button
                      key={t}
                      type="button"
                      className="rb-skill-trigger-chip"
                      onClick={() => onSendToAgent(t)}
                      title={`点击直接将「${t}」填入右侧 Agent 对话`}
                    >
                      “{t}”
                    </button>
                  ))}
                </div>

                <div className="rb-skill-card-foot" style={{ flexWrap: "wrap", gap: 6 }}>
                  <button
                    type="button"
                    className="rb-btn rb-btn-primary"
                    style={{ flex: 1, minWidth: 96 }}
                    onClick={() => {
                      if (onInvokeSkillInAgent) {
                        onInvokeSkillInAgent(sk);
                      } else {
                        onSendToAgent(`[skill:${sk.name}]`);
                      }
                    }}
                    title={`交由 Agent 引导交互并生成「${sk.title}」专属卡片`}
                  >
                    <Bot size={12} />
                    Agent 引导
                  </button>
                  {onAddBlockToGraph && sk.composable !== false && (
                    <button
                      type="button"
                      className="rb-btn"
                      onClick={() => onAddBlockToGraph(sk)}
                      title="作为技能积木添加到混合任务图编辑器"
                    >
                      + 积木
                    </button>
                  )}
                  <button
                    type="button"
                    className="rb-btn"
                    onClick={() => {
                      if (sk.workflow) {
                        onOpenInGraph({ ...sk.workflow, execution_mode: executionMode });
                      }
                    }}
                    title="在混合任务图编辑器中查看或修改底层节点"
                  >
                    <GitBranch size={12} />
                    编辑图
                  </button>
                  <button
                    type="button"
                    className="rb-btn"
                    style={{ flex: 1, minWidth: 80 }}
                    disabled={Boolean(runningSkill) || !sk.workflow}
                    onClick={async () => {
                      if (isDragTeachSkill) {
                        setPanelExpanded(true);
                        if (!client) return;
                        setRunningSkill(sk.name);
                        try {
                          const res = await client.openTeachSession();
                          applyFreeTeach(res.free_teach);
                          window.setTimeout(() => {
                            teachConsoleRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
                          }, 60);
                          setToast({
                            tone: "ok",
                            text: "已打开拖动示教台并锁臂待命（HOLD_GRAVITY）。按 Space 开始拖动，G 切换夹爪，Enter 结束命名。",
                          });
                        } catch (err) {
                          setToast({ tone: "danger", text: `启动示教失败: ${extractErr(err)}` });
                        } finally {
                          setRunningSkill("");
                        }
                        return;
                      }
                      if (isReplayTemplateSkill) {
                        setActiveCat("拖动示教");
                        void loadPaths();
                        pathsSectionRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
                        setToast({
                          tone: "info",
                          text: namedPaths.length > 0
                            ? "请在下方「已录制示教路径」专区选择一条路径进行预演、回放或编辑任务图。"
                            : "当前暂无已录制路径，请先点击上方「开启拖动示教」录制并命名一条路径。",
                        });
                        return;
                      }
                      if (sk.name === "auto_handeye_calibration") {
                        if (onInvokeSkillInAgent) {
                          onInvokeSkillInAgent(sk);
                        } else {
                          onSendToAgent("[skill:auto_handeye_calibration]");
                        }
                        return;
                      }

                      const isLiveMotion =
                        (executionMode === "REAL_AUTO" || executionMode === "REAL_STEP") &&
                        (sk.risk_tier === "L2_REAL_MOTION" || sk.risk_tier === "L3_CONTACT_OR_CALIB");
                      if (isLiveMotion && onConfirm) {
                        const ok = await onConfirm({
                          title: `执行真机技能「${sk.title}」`,
                          badge: `${executionMode} · ${sk.risk_tier.replace(/_/g, " ")}`,
                          tone: sk.risk_tier === "L3_CONTACT_OR_CALIB" ? "danger" : "warning",
                          description: `即将在真机 ${executionMode} 模式下启动技能「${sk.title}」并驱动机械臂运动。`,
                          checklist: [
                            "机械臂工作区周围 0.6 m 内无人员或障碍物",
                            "手边已备好急停（F12 / 左侧红色 E-STOP）",
                          ],
                          confirmLabel: "确认执行技能",
                        });
                        if (!ok) return;
                      }
                      setRunningSkill(sk.name);
                      setToast(null);
                      try {
                        await onRunSkill(sk);
                        setRecent(prev => [sk.name, ...prev.filter(id => id !== sk.name)].slice(0, 12));
                        setToast({
                          tone: "ok",
                          text:
                            executionMode === "REAL_DRY_RUN"
                              ? `已启动「${sk.title}」影子预演 (Dry-Run)，可在「3D 数字孪生」查看蓝晶轨迹。`
                              : `已下发执行技能「${sk.title}」(${executionMode})。`,
                        });
                      } catch (err) {
                        setToast({ tone: "danger", text: `执行失败: ${extractErr(err)}` });
                      } finally {
                        setRunningSkill("");
                      }
                    }}
                  >
                    {isBusy ? <Sparkles size={12} /> : isDragTeachSkill ? <Hand size={12} /> : <Play size={12} />}
                    {isBusy
                      ? "启动中..."
                      : isDragTeachSkill
                      ? "示教"
                      : isReplayTemplateSkill
                      ? "选路径"
                      : executionMode === "REAL_DRY_RUN"
                      ? "预演"
                      : "执行"}
                  </button>
                </div>
              </article>
            );
          })}
          {filtered.length === 0 && !showPathsSection && (
            <div className="rb-card" style={{ gridColumn: "1 / -1", alignItems: "center", padding: 28 }}>
              <span className="rb-muted">未找到匹配的技能，可清空搜索关键词查看全部 {skills.length} 套技能。</span>
            </div>
          )}
        </div>

        {/* Recorded Named Teach Paths Section */}
        {showPathsSection && client && (
          <section ref={pathsSectionRef} className="rb-card" style={{ gap: 12 }}>
            <div className="rb-card-head">
              <div className="rb-row" style={{ gap: 8, flexWrap: "wrap" }}>
                <FolderOpen size={14} className="rb-text-accent" />
                <span className="rb-card-title">已录制示教路径（{filteredPaths.length} 条）</span>
                {pathsDir && (
                  <span className="rb-muted rb-mono" style={{ fontSize: 10.5 }}>
                    {pathsDir}
                  </span>
                )}
              </div>
              <div className="rb-row" style={{ gap: 6 }}>
                {onOpenTwin && (
                  <button type="button" className="rb-mini-btn" onClick={onOpenTwin}>
                    查看 3D 孪生
                  </button>
                )}
                <button
                  type="button"
                  className="rb-mini-btn"
                  disabled={loadingPaths}
                  onClick={() => void loadPaths()}
                >
                  <RefreshCw size={11} />
                  {loadingPaths ? "刷新中..." : "刷新"}
                </button>
              </div>
            </div>

            {filteredPaths.length === 0 ? (
              <div className="rb-muted" style={{ fontSize: 12, padding: "12px 4px" }}>
                {namedPaths.length === 0
                  ? "暂无已保存的命名示教路径。点击上方「开始示教」或对 Agent 说「开始拖动示教」，用 Space / G / Enter 录制并命名即可自动出现在这里。"
                  : "未找到匹配的示教路径。"}
              </div>
            ) : (
              <div className="rb-skill-gallery">
                {filteredPaths.map((p) => {
                  const spd = speedByPath[p.name] ?? 1.0;
                  const isEditing = editingPath === p.name;
                  const pathBusy = Boolean(teachBusy);
                  return (
                    <article key={p.name} className="rb-skill-card">
                      <div className="rb-skill-card-top">
                        <span className="rb-skill-cat-pill">
                          <Hand size={12} />
                          <span>已录制路径</span>
                        </span>
                        <span className="rb-pill rb-mono" style={{ fontSize: 10 }}>
                          {p.duration_s.toFixed(1)}s · {p.frame_count} 帧
                        </span>
                      </div>

                      {isEditing ? (
                        <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
                          <input
                            type="text"
                            className="rb-input"
                            style={{ flex: 1, minWidth: 140 }}
                            value={renameValue}
                            autoFocus
                            onChange={(e) => {
                              setRenameValue(e.target.value);
                              if (renameDupName) setRenameDupName("");
                            }}
                            onKeyDown={(e) => {
                              if (e.key === "Enter") {
                                e.preventDefault();
                                void handleRenameSubmit(
                                  p.name,
                                  Boolean(renameDupName && renameDupName === renameValue.trim())
                                );
                              } else if (e.key === "Escape") {
                                setEditingPath("");
                                setRenameDupName("");
                              }
                            }}
                          />
                          <button
                            type="button"
                            className={`rb-mini-btn ${renameDupName && renameDupName === renameValue.trim() ? "rb-btn-danger" : ""}`}
                            disabled={pathBusy}
                            onClick={() =>
                              void handleRenameSubmit(
                                p.name,
                                Boolean(renameDupName && renameDupName === renameValue.trim())
                              )
                            }
                          >
                            <Check size={11} />
                            {renameDupName && renameDupName === renameValue.trim() ? "覆盖" : "确定"}
                          </button>
                          <button
                            type="button"
                            className="rb-mini-btn"
                            onClick={() => {
                              setEditingPath("");
                              setRenameDupName("");
                            }}
                          >
                            <X size={11} />
                          </button>
                        </div>
                      ) : (
                        <div>
                          <h3 className="rb-skill-title">{p.name}</h3>
                          <p className="rb-skill-desc">
                            {p.description || `分段 ${p.segment_count} 段 · 夹爪动作 ${p.gripper_toggle_count} 次 · ${p.fps.toFixed(0)} Hz`}
                          </p>
                        </div>
                      )}

                      <div className="rb-row" style={{ gap: 4, flexWrap: "wrap", alignItems: "center" }}>
                        <span className="rb-muted" style={{ fontSize: 10.5 }}>倍速：</span>
                        {SPEED_OPTIONS.map((opt) => (
                          <button
                            key={opt}
                            type="button"
                            className={`rb-skill-trigger-chip rb-mono ${spd === opt ? "active" : ""}`}
                            style={
                              spd === opt
                                ? {
                                    background: "var(--accent-soft)",
                                    borderColor: "var(--accent-border)",
                                    color: "var(--accent)",
                                    fontWeight: 600,
                                  }
                                : undefined
                            }
                            onClick={() => setSpeedByPath((prev) => ({ ...prev, [p.name]: opt }))}
                          >
                            {opt}x
                          </button>
                        ))}
                      </div>

                      <div className="rb-skill-card-foot" style={{ flexWrap: "wrap" }}>
                        <button
                          type="button"
                          className="rb-btn"
                          style={{ flex: 1 }}
                          disabled={pathBusy}
                          onClick={() => void handleReplayPath(p, "dry")}
                        >
                          <RotateCcw size={12} />
                          预演
                        </button>
                        <button
                          type="button"
                          className="rb-btn rb-btn-primary"
                          style={{ flex: 1 }}
                          disabled={pathBusy || isTeachActive}
                          onClick={() => void handleReplayPath(p, "run")}
                        >
                          <Play size={12} />
                          回放
                        </button>
                      </div>

                      <div className="rb-row" style={{ justifyContent: "space-between", gap: 6, flexWrap: "wrap" }}>
                        <button
                          type="button"
                          className="rb-mini-btn"
                          onClick={() => openPathInGraph(p)}
                          title="将此路径作为 teach.replay_path 节点打开到任务图编排器"
                        >
                          <GitBranch size={11} />
                          编辑任务图
                        </button>
                        <div className="rb-row" style={{ gap: 4 }}>
                          <button
                            type="button"
                            className="rb-mini-btn"
                            disabled={pathBusy || isReplaying}
                            onClick={() => {
                              setEditingPath(p.name);
                              setRenameValue(p.name);
                              setRenameDupName("");
                            }}
                            title="重命名示教路径"
                          >
                            <Edit3 size={11} />
                            重命名
                          </button>
                          <button
                            type="button"
                            className="rb-mini-btn"
                            disabled={pathBusy || isReplaying}
                            onClick={() =>
                              void runTeachOp(`del_${p.name}`, async () => {
                                if (onConfirm) {
                                  const ok = await onConfirm({
                                    title: "删除示教路径",
                                    badge: "删除路径",
                                    tone: "danger",
                                    description: `确认删除示教路径「${p.name}」？（已同步的 Canonical 训练数据将保留）`,
                                    confirmLabel: "确认删除",
                                  });
                                  if (!ok) return;
                                }
                                const del = await client.deleteTeachPath(p.name);
                                if (!del.ok) {
                                  setToast({ tone: "danger", text: del.error || "删除失败" });
                                  return;
                                }
                                await loadPaths();
                                setToast({ tone: "info", text: `已删除示教路径「${p.name}」。` });
                              })
                            }
                            title="删除示教路径（保留 Canonical 训练数据）"
                          >
                            <Trash2 size={11} />
                            删除
                          </button>
                        </div>
                      </div>
                    </article>
                  );
                })}
              </div>
            )}
          </section>
        )}
      </div>
    );
  }
);
