import React, { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BookmarkPlus,
  CheckCircle2,
  GitBranch,
  Layers,
  LayoutGrid,
  Loader2,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Search,
  Shield,
  Sliders,
  Square,
  StepForward,
  Trash2,
  UnfoldVertical,
} from "lucide-react";
import {
  Background,
  Controls,
  MiniMap,
  ReactFlow,
  type Connection,
  type Edge,
  type Node,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import type {
  ExecutionMode,
  GraphParamFieldSchema,
  GraphRunState,
  GraphValidationResult,
  HybridTaskGraphSpec,
  PluginManifest,
  SkillItem,
  TaskNodeSpec,
  TaughtPathMeta,
} from "@rebot/protocol-sdk";

interface HybridTaskGraphEditorProps {
  connected?: boolean;
  graph: HybridTaskGraphSpec;
  runState?: GraphRunState | null;
  plugins: PluginManifest[];
  skills?: SkillItem[];
  taughtPaths?: TaughtPathMeta[];
  executionMode: ExecutionMode;
  themePreset?: "crystal" | "alabaster" | "obsidian";
  onChangeGraph: (next: HybridTaskGraphSpec) => void;
  onRun: (graph: HybridTaskGraphSpec) => void;
  onControl: (op: "pause" | "resume" | "step" | "cancel") => void;
  onValidateGraph?: (graph: HybridTaskGraphSpec) => Promise<GraphValidationResult | null>;
  onExpandGraph?: (graph: HybridTaskGraphSpec) => Promise<HybridTaskGraphSpec | null>;
  onSaveSkill: (
    name: string,
    title: string,
    graph: HybridTaskGraphSpec,
    meta?: { category?: string; description?: string; triggers?: string[]; risk_tier?: string }
  ) => void;
}

const STATUS_BORDER: Record<string, string> = {
  pending: "rgba(15,23,42,0.14)",
  running: "#2563eb",
  paused: "#d97706",
  succeeded: "#0d7a6b",
  failed: "#dc2626",
};

const CONTROL_BLOCKS: Array<{ kind: TaskNodeSpec["kind"]; label: string; desc: string }> = [
  { kind: "condition", label: "条件分支", desc: "按 $node.field 与阈值分流 (是/否)" },
  { kind: "loop", label: "循环节点", desc: "重复循环体分支直至到达次数上限" },
  { kind: "human_gate", label: "人工确认", desc: "执行到此处暂停等待人工放行" },
  { kind: "agent_replan", label: "暂停检查点", desc: "暂停等待人工/Agent 介入检查或调参" },
];

const CATEGORY_ORDER = ["感知检测", "抓取规划", "抓放与分拣", "运动与夹爪", "安全与自检", "延时与工具"];

function defaultsFromSchema(schema?: Record<string, GraphParamFieldSchema>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  if (!schema) return out;
  Object.entries(schema).forEach(([k, spec]) => {
    if (spec && "default" in spec && spec.default !== undefined) {
      out[k] = spec.default;
    }
  });
  return out;
}

function parseTypedLiteral(raw: string): unknown {
  const trimmed = raw.trim();
  if (trimmed === "true") return true;
  if (trimmed === "false") return false;
  if (trimmed !== "" && !Number.isNaN(Number(trimmed))) return Number(trimmed);
  return raw;
}

const SAVE_CATEGORIES = ["自定义组合", "抓取搬运", "力控作业", "感知巡检", "安全动作", "标定运维"];
const SAVE_RISKS = ["L0_READONLY", "L1_SIM_OR_FILTER", "L2_REAL_MOTION", "L3_CONTACT_OR_CALIB"];

export const HybridTaskGraphEditor: React.FC<HybridTaskGraphEditorProps> = ({
  graph,
  connected = true,
  runState,
  plugins,
  skills = [],
  taughtPaths = [],
  executionMode,
  themePreset = "crystal",
  onChangeGraph,
  onRun,
  onControl,
  onValidateGraph,
  onExpandGraph,
  onSaveSkill,
}) => {
  const running = runState?.status === "running";
  const paused = runState?.status === "paused";
  const busy = running || paused;
  const isDark = themePreset === "obsidian";
  const editor = React.useRef<HTMLDivElement>(null);
  const [paletteOpen, setPaletteOpen] = useState(true);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  useEffect(() => {
    const node = editor.current;
    if (!node || typeof ResizeObserver === "undefined") return;
    let narrow: boolean | undefined;
    const observer = new ResizeObserver(([entry]) => {
      const next = entry.contentRect.width <= 970;
      if (narrow === next) return;
      narrow = next;
      setPaletteOpen(!next);
      setInspectorOpen(!next);
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  const [selectedId, setSelectedId] = useState<string>(graph.nodes[0]?.id ?? "");
  const [paletteTab, setPaletteTab] = useState<"skills" | "plugins" | "control">("skills");
  const [paletteQuery, setPaletteQuery] = useState<string>("");
  const [inspectorMode, setInspectorMode] = useState<"form" | "json">("form");
  const [paramText, setParamText] = useState<string>("");
  const [validation, setValidation] = useState<GraphValidationResult | null>(null);
  const [validating, setValidating] = useState(false);
  const [activeRefField, setActiveRefField] = useState<string>("");

  const [skillName, setSkillName] = useState<string>("");
  const [skillTitle, setSkillTitle] = useState<string>("");
  const [skillCategory, setSkillCategory] = useState<string>("自定义组合");
  const [skillRisk, setSkillRisk] = useState<string>("L2_REAL_MOTION");
  const [skillTriggers, setSkillTriggers] = useState<string>("");

  const selectedNode = useMemo(
    () => graph.nodes.find((n) => n.id === selectedId) ?? graph.nodes[0] ?? null,
    [graph.nodes, selectedId]
  );

  useEffect(() => {
    if (selectedNode) {
      setParamText(JSON.stringify(selectedNode.params ?? {}, null, 2));
    } else {
      setParamText("");
    }
  }, [graph.graph_id, selectedNode?.id, selectedNode?.params]);

  const nodeStatusKey = useMemo(
    () =>
      graph.nodes
        .map((n) => {
          const ms = runState?.macro_states?.[n.id];
          const st = ms ? ms.status : runState?.nodes?.[n.id]?.status ?? "pending";
          return `${n.id}:${st}`;
        })
        .join("|"),
    [graph.nodes, runState?.nodes, runState?.macro_states]
  );
  const currentNodeId = runState?.current_node_id ?? null;
  const isRunning = runState?.status === "running";

  const filteredSkills = useMemo(() => {
    const q = paletteQuery.trim().toLowerCase();
    return skills.filter(
      (s) =>
        s.composable !== false &&
        (!q || `${s.name} ${s.title} ${s.category || ""}`.toLowerCase().includes(q))
    );
  }, [skills, paletteQuery]);

  const composablePlugins = useMemo(
    () => plugins.filter((p) => p.composable !== false),
    [plugins]
  );

  const groupedPlugins = useMemo(() => {
    const q = paletteQuery.trim().toLowerCase();
    const matched = composablePlugins.filter(
      (p) =>
        !q ||
        `${p.id} ${p.label_cn || ""} ${p.category_cn || ""} ${p.domain} ${p.description}`
          .toLowerCase()
          .includes(q)
    );
    const groups = new Map<string, PluginManifest[]>();
    matched.forEach((p) => {
      const cat = p.category_cn || p.domain || "其他";
      if (!groups.has(cat)) groups.set(cat, []);
      groups.get(cat)!.push(p);
    });
    return Array.from(groups.entries()).sort(([a], [b]) => {
      const ia = CATEGORY_ORDER.indexOf(a);
      const ib = CATEGORY_ORDER.indexOf(b);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });
  }, [composablePlugins, paletteQuery]);

  const flowNodes: Node[] = useMemo(() => {
    const statusMap: Record<string, string> = {};
    nodeStatusKey.split("|").forEach((pair) => {
      const [id, st] = pair.split(":");
      if (id) statusMap[id] = st || "pending";
    });
    const accentHex = themePreset === "alabaster" ? "#b44a32" : isDark ? "#60a5fa" : "#2563eb";
    return graph.nodes.map((n, idx) => {
      const st = statusMap[n.id] ?? "pending";
      const ms = runState?.macro_states?.[n.id];
      const isMacro = n.kind === "skill";
      const hasCbf =
        Boolean(graph.global_safety?.cbf_enabled) ||
        n.streaming_nodes.some((s) => s.enabled !== false && s.plugin.includes("cbf"));
      const hasTac = n.streaming_nodes.some((s) => s.enabled !== false && s.plugin.includes("tactile"));
      const isSelected = selectedId === n.id;
      const pos =
        n.position && typeof n.position.x === "number" && typeof n.position.y === "number"
          ? n.position
          : { x: 36 + idx * 240, y: 100 + (idx % 2) * 38 };

      return {
        id: n.id,
        position: pos,
        data: {
          label: (
            <div className={`rb-flow-node ${isMacro ? "rb-macro-node" : ""}`}>
              <div className="rb-flow-head">
                <strong style={{ fontSize: 12.5 }}>{n.label || n.id}</strong>
                {n.breakpoint && <span className="rb-bp-dot" title="断点" />}
              </div>
              <div className="rb-flow-plugin rb-mono">
                {isMacro ? `技能积木 · ${n.skill_name || n.plugin}` : n.plugin || n.kind}
              </div>
              <div className="rb-flow-tags">
                <span className="rb-tag">{st}</span>
                {ms && (
                  <span className="rb-tag rb-tag-cyan">
                    {ms.completed_count}/{ms.total_count}
                  </span>
                )}
                {isMacro && <span className="rb-tag rb-tag-cyan">积木</span>}
                {hasCbf && <span className="rb-tag rb-tag-cyan">CBF</span>}
                {hasTac && <span className="rb-tag rb-tag-ok">Tactile</span>}
              </div>
            </div>
          ),
        },
        style: {
          background: isSelected ? "var(--flow-node-sel)" : "var(--flow-node-bg)",
          color: "var(--text)",
          border: `${isMacro ? 2 : 1}px solid ${isSelected ? accentHex : STATUS_BORDER[st] || "var(--border)"}`,
          borderRadius: isMacro ? 12 : 8,
          width: isMacro ? 212 : 196,
          padding: 10,
          boxShadow: isDark
            ? "inset 0 1px 0 rgba(255,255,255,0.06), 0 8px 20px -10px rgba(0,0,0,0.65)"
            : "inset 0 1px 0 rgba(255,255,255,0.96), 0 2px 10px -4px rgba(15,23,42,0.10)",
        },
      };
    });
  }, [graph, nodeStatusKey, selectedId, themePreset, isDark, runState?.macro_states]);

  const flowEdges: Edge[] = useMemo(() => {
    const edgeColor = themePreset === "alabaster" ? "#b44a32" : isDark ? "#60a5fa" : "#2563eb";
    const edges: Edge[] = [];
    graph.nodes.forEach((n, idx) => {
      const nextTarget = n.next || undefined;
      const succTarget = n.on_success || undefined;
      const failTarget = n.on_failure || undefined;
      if (n.kind === "condition") {
        if (succTarget) {
          edges.push({
            id: `es_${n.id}_${succTarget}`,
            source: n.id,
            target: succTarget,
            label: "是",
            animated: currentNodeId === n.id || isRunning,
            style: { stroke: "#0d7a6b", strokeWidth: 2 },
          });
        }
        if (failTarget) {
          edges.push({
            id: `ef_${n.id}_${failTarget}`,
            source: n.id,
            target: failTarget,
            label: "否",
            style: { stroke: "#dc2626", strokeDasharray: "4 4", strokeWidth: 1.8 },
          });
        }
        return;
      }
      if (n.kind === "loop") {
        if (succTarget) {
          edges.push({
            id: `es_${n.id}_${succTarget}`,
            source: n.id,
            target: succTarget,
            label: "循环体",
            animated: currentNodeId === n.id || isRunning,
            style: { stroke: "#0891b2", strokeWidth: 2 },
          });
        }
        const exitTarget = nextTarget || (!succTarget ? graph.nodes[idx + 1]?.id : undefined);
        if (exitTarget) {
          edges.push({
            id: `e_${n.id}_${exitTarget}`,
            source: n.id,
            target: exitTarget,
            label: "结束后",
            style: { stroke: "#64748b", strokeWidth: 1.8 },
          });
        }
        return;
      }
      const target = nextTarget || succTarget || graph.nodes[idx + 1]?.id;
      if (target) {
        edges.push({
          id: `e_${n.id}_${target}`,
          source: n.id,
          target,
          animated: currentNodeId === n.id || isRunning,
          style: { stroke: edgeColor, strokeWidth: 2 },
        });
      }
      if (failTarget) {
        edges.push({
          id: `ef_${n.id}_${failTarget}`,
          source: n.id,
          target: failTarget,
          label: "失败",
          style: { stroke: "#dc2626", strokeDasharray: "4 4" },
        });
      }
    });
    return edges;
  }, [graph, currentNodeId, isRunning, themePreset, isDark]);

  const patchNode = (nodeId: string, updater: (node: TaskNodeSpec) => TaskNodeSpec) => {
    onChangeGraph({
      ...graph,
      nodes: graph.nodes.map((n) => (n.id === nodeId ? updater(n) : n)),
    });
  };

  const appendBlock = (node: TaskNodeSpec) => {
    const nodes = [...graph.nodes];
    const last = nodes[nodes.length - 1];
    const basePos = last?.position ?? { x: 36 + (nodes.length - 1) * 240, y: 100 };
    const nextNode: TaskNodeSpec = {
      ...node,
      position: node.position ?? { x: nodes.length === 0 ? 40 : basePos.x + 240, y: 100 + (nodes.length % 2) * 32 },
    };
    if (last && !last.next && last.kind !== "condition") {
      nodes[nodes.length - 1] = { ...last, next: nextNode.id };
    }
    nodes.push(nextNode);
    onChangeGraph({ ...graph, nodes });
    setSelectedId(nextNode.id);
  };

  const addSkillBlock = (sk: SkillItem) => {
    const newId = `blk_${sk.name.slice(0, 14)}_${graph.nodes.length + 1}`;
    appendBlock({
      id: newId,
      kind: "skill",
      skill_name: sk.name,
      label: sk.title,
      plugin: sk.name,
      params: defaultsFromSchema(sk.block_params_schema),
      breakpoint: false,
      streaming_nodes: [],
    });
  };

  const addPluginBlock = (pluginId: string) => {
    const pMeta = plugins.find((p) => p.id === pluginId);
    const safe = pluginId.replace(/[^a-zA-Z0-9_]/g, "_").slice(0, 18);
    appendBlock({
      id: `${safe}_${graph.nodes.length + 1}`,
      kind: "action",
      label: pMeta?.label_cn || pluginId,
      plugin: pluginId,
      params: defaultsFromSchema(pMeta?.ui_schema?.params),
      breakpoint: false,
      streaming_nodes: [],
    });
  };

  const addControlBlock = (kind: TaskNodeSpec["kind"], label: string) => {
    appendBlock({
      id: `${kind}_${graph.nodes.length + 1}`,
      kind,
      label,
      plugin: "",
      params: kind === "condition" ? { key: "", op: "equals", value: true } : {},
      max_iter: kind === "loop" ? 3 : undefined,
      breakpoint: kind === "human_gate" || kind === "agent_replan",
      streaming_nodes: [],
    });
  };

  const addTaughtPathBlock = (tp: TaughtPathMeta) => {
    appendBlock({
      id: `replay_${graph.nodes.length + 1}`,
      kind: "action",
      label: `回放: ${tp.name}`,
      plugin: "teach.replay_path",
      params: { path_name: tp.name, speed_scale: 1.0 },
      breakpoint: false,
      streaming_nodes: [],
    });
  };

  const handleConnect = (conn: Connection) => {
    if (!conn.source || !conn.target || conn.source === conn.target) return;
    patchNode(conn.source, (n) => {
      if (n.kind === "condition") {
        if (!n.on_success) return { ...n, on_success: conn.target, next: null };
        return { ...n, on_failure: conn.target, next: null };
      }
      if (n.kind === "loop") {
        if (!n.on_success) return { ...n, on_success: conn.target };
        return { ...n, next: conn.target };
      }
      return { ...n, next: conn.target };
    });
  };

  const handleEdgesDelete = (deleted: Edge[]) => {
    if (!deleted.length) return;
    let nodes = [...graph.nodes];
    deleted.forEach((ed) => {
      nodes = nodes.map((n) => {
        if (n.id !== ed.source) return n;
        if (ed.id.startsWith("ef_") && n.on_failure === ed.target) return { ...n, on_failure: null };
        if (ed.id.startsWith("es_") && n.on_success === ed.target) return { ...n, on_success: null };
        if (n.next === ed.target) return { ...n, next: null };
        if (n.on_success === ed.target) return { ...n, on_success: null };
        return n;
      });
    });
    onChangeGraph({ ...graph, nodes });
  };

  const handleNodeDragStop = (_: unknown, node: Node) => {
    patchNode(node.id, (n) => ({
      ...n,
      position: { x: Math.round(node.position.x), y: Math.round(node.position.y) },
    }));
  };

  const autoLayout = () => {
    const laid = graph.nodes.map((n, idx) => ({
      ...n,
      position: { x: 40 + (idx % 4) * 245, y: 80 + Math.floor(idx / 4) * 150 },
    }));
    onChangeGraph({ ...graph, nodes: laid });
  };

  const runValidate = async () => {
    if (!onValidateGraph) return;
    setValidating(true);
    try {
      const res = await onValidateGraph({ ...graph, execution_mode: executionMode });
      setValidation(res);
    } finally {
      setValidating(false);
    }
  };

  const expandMacroBlocks = async () => {
    if (onExpandGraph) {
      const expanded = await onExpandGraph(graph);
      if (expanded) {
        onChangeGraph(expanded);
        setSelectedId(expanded.nodes[0]?.id ?? "");
      }
      return;
    }
    // Inline fallback expand using skills list
    if (!graph.nodes.some((n) => n.kind === "skill")) return;
    const out: TaskNodeSpec[] = [];
    graph.nodes.forEach((n) => {
      if (n.kind !== "skill") {
        out.push(n);
        return;
      }
      const sk = skills.find((s) => s.name === (n.skill_name || n.plugin));
      if (!sk?.workflow?.nodes?.length) {
        out.push(n);
        return;
      }
      sk.workflow.nodes.forEach((c) => {
        out.push({ ...c, id: `${n.id}__${c.id}`, next: c.next ? `${n.id}__${c.next}` : null });
      });
    });
    onChangeGraph({ ...graph, nodes: out });
    setSelectedId(out[0]?.id ?? "");
  };

  const deleteSelected = () => {
    if (!selectedNode || graph.nodes.length <= 1) return;
    const removedId = selectedNode.id;
    const fallbackNext = selectedNode.next ?? null;
    const filtered = graph.nodes
      .filter((n) => n.id !== removedId)
      .map((n) => ({
        ...n,
        next: n.next === removedId ? fallbackNext : n.next,
        on_success: n.on_success === removedId ? fallbackNext : n.on_success,
        on_failure: n.on_failure === removedId ? null : n.on_failure,
      }));
    onChangeGraph({ ...graph, nodes: filtered });
    setSelectedId(filtered[0]?.id ?? "");
  };

  const toggleGlobalSafety = (key: "cbf_enabled" | "tactile_guard") => {
    onChangeGraph({
      ...graph,
      global_safety: {
        ...graph.global_safety,
        [key]: !Boolean(graph.global_safety?.[key]),
      },
    });
  };

  const activeSchema = useMemo<Record<string, GraphParamFieldSchema>>(() => {
    if (!selectedNode) return {};
    if (selectedNode.kind === "skill") {
      const sk = skills.find((s) => s.name === (selectedNode.skill_name || selectedNode.plugin));
      return sk?.block_params_schema || {};
    }
    if (selectedNode.kind === "action" || selectedNode.kind === "pipeline_stage") {
      const pl = plugins.find((p) => p.id === selectedNode.plugin);
      return pl?.ui_schema?.params || {};
    }
    return {};
  }, [selectedNode, skills, plugins]);

  const upstreamChips = useMemo(() => {
    if (!selectedNode) return [] as Array<{ ref: string; label: string }>;
    const idx = graph.nodes.findIndex((n) => n.id === selectedNode.id);
    if (idx <= 0) return [];
    const chips: Array<{ ref: string; label: string }> = [];
    graph.nodes.slice(0, idx).forEach((n) => {
      chips.push({ ref: `${n.id}.ok`, label: `$${n.id}.ok` });
      chips.push({ ref: `${n.id}.summary`, label: `$${n.id}.summary` });
      const pl = plugins.find((p) => p.id === n.plugin);
      (pl?.outputs || []).slice(0, 4).forEach((outKey) => {
        chips.push({ ref: `${n.id}.${outKey}`, label: `$${n.id}.${outKey}` });
      });
    });
    return chips;
  }, [graph.nodes, selectedNode, plugins]);

  return (
    <div ref={editor} className="rb-graph-studio" data-palette={paletteOpen} data-inspector={inspectorOpen}>
      {/* Left Categorized Building-Block Palette */}
      <aside className="rb-block-palette">
        <div className="rb-palette-tabs">
          <button
            type="button"
            className={`rb-mini-btn ${paletteTab === "skills" ? "rb-btn-primary" : ""}`}
            onClick={() => setPaletteTab("skills")}
          >
            技能积木
          </button>
          <button
            type="button"
            className={`rb-mini-btn ${paletteTab === "plugins" ? "rb-btn-primary" : ""}`}
            onClick={() => setPaletteTab("plugins")}
          >
            插件
          </button>
          <button
            type="button"
            className={`rb-mini-btn ${paletteTab === "control" ? "rb-btn-primary" : ""}`}
            onClick={() => setPaletteTab("control")}
          >
            控制流
          </button>
        </div>
        <div className="rb-field" style={{ padding: "0 2px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <Search size={12} className="rb-muted" />
            <input
              className="rb-input"
              placeholder="搜索积木或插件..."
              value={paletteQuery}
              onChange={(e) => setPaletteQuery(e.target.value)}
            />
          </div>
        </div>
        <div className="rb-palette-list">
          {paletteTab === "skills" && (
            <>
              {filteredSkills.map((sk) => (
                <button
                  key={sk.name}
                  type="button"
                  className="rb-palette-item"
                  onClick={() => addSkillBlock(sk)}
                  title={`点击添加到画布：${sk.description}`}
                >
                  <div className="rb-palette-item-top">
                    <Layers size={12} className="rb-text-cyan" />
                    <strong>{sk.title}</strong>
                  </div>
                  <span className="rb-muted rb-mono" style={{ fontSize: 10 }}>
                    {sk.category || "通用"} · {sk.name}
                  </span>
                </button>
              ))}
              {taughtPaths.length > 0 && (
                <>
                  <div className="rb-palette-sec">已录制示教路径</div>
                  {taughtPaths.map((tp) => (
                    <button
                      key={tp.name}
                      type="button"
                      className="rb-palette-item"
                      onClick={() => addTaughtPathBlock(tp)}
                    >
                      <div className="rb-palette-item-top">
                        <GitBranch size={12} />
                        <strong>{tp.name}</strong>
                      </div>
                      <span className="rb-muted rb-mono" style={{ fontSize: 10 }}>
                        {tp.duration_s.toFixed(1)}s · teach.replay_path
                      </span>
                    </button>
                  ))}
                </>
              )}
            </>
          )}
          {paletteTab === "plugins" &&
            groupedPlugins.map(([cat, items]) => (
              <React.Fragment key={cat}>
                <div className="rb-palette-sec">{cat} ({items.length})</div>
                {items.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    className="rb-palette-item"
                    onClick={() => addPluginBlock(p.id)}
                    title={p.description}
                  >
                    <div className="rb-palette-item-top">
                      <Plus size={12} />
                      <strong style={{ fontSize: 11.5 }}>{p.label_cn || p.id}</strong>
                    </div>
                    <span className="rb-muted rb-mono" style={{ fontSize: 10 }}>
                      {p.id} · {p.risk_tier.slice(0, 2)}
                    </span>
                  </button>
                ))}
              </React.Fragment>
            ))}
          {paletteTab === "control" &&
            CONTROL_BLOCKS.map((cb) => (
              <button
                key={cb.kind}
                type="button"
                className="rb-palette-item"
                onClick={() => addControlBlock(cb.kind, cb.label)}
              >
                <div className="rb-palette-item-top">
                  <GitBranch size={12} />
                  <strong>{cb.label}</strong>
                </div>
                <span className="rb-muted" style={{ fontSize: 10.5 }}>{cb.desc}</span>
              </button>
            ))}
        </div>
      </aside>

      {/* Center Canvas */}
      <div className="rb-graph-main">
        <div className="rb-graph-toolbar">
          <button className="rb-btn" aria-pressed={paletteOpen} onClick={() => setPaletteOpen(v => !v)}>积木库</button>
          <button className="rb-btn" aria-pressed={inspectorOpen} onClick={() => setInspectorOpen(v => !v)}>检查器</button>
          <button
            className="rb-btn rb-btn-primary"
            disabled={!connected || busy || !graph.nodes.length} onClick={() => onRun({ ...graph, execution_mode: executionMode })}
          >
            <Play size={13} />
            运行 ({executionMode})
          </button>
          <button className="rb-btn rb-btn-warn" disabled={!connected || !paused} onClick={() => onControl("step")}>
            <StepForward size={13} />
            单步
          </button>
          <button className="rb-btn rb-btn-ghost" disabled={!connected || !running || runState?.pause_requested || runState?.cancel_requested} onClick={() => onControl("pause")}>
            <Pause size={13} />
            暂停
          </button>
          <button className="rb-btn rb-btn-ghost" disabled={!connected || !paused} onClick={() => onControl("resume")}>
            继续
          </button>
          <button className="rb-btn rb-btn-danger" disabled={!connected || !busy || runState?.cancel_requested} onClick={() => onControl("cancel")}>
            <Square size={12} />
            中止
          </button>
          <span className="rb-divider" />
          <label className="rb-check">
            <input
              type="checkbox"
              checked={Boolean(graph.global_safety?.cbf_enabled)}
              onChange={() => toggleGlobalSafety("cbf_enabled")}
            />
            <Shield size={12} className="rb-text-cyan" />
            CBF-QP
          </label>
          <label className="rb-check">
            <input
              type="checkbox"
              checked={Boolean(graph.global_safety?.tactile_guard ?? true)}
              onChange={() => toggleGlobalSafety("tactile_guard")}
            />
            触觉防滑
          </label>
          <button className="rb-mini-btn" style={{ marginLeft: "auto" }} onClick={autoLayout} title="自动排布节点">
            <LayoutGrid size={12} />
            排布
          </button>
          {graph.nodes.some((n) => n.kind === "skill") && (
            <button className="rb-mini-btn" onClick={() => void expandMacroBlocks()} title="展开全部技能积木为底层插件节点">
              <UnfoldVertical size={12} />
              展开积木
            </button>
          )}
          {onValidateGraph && (
            <button className="rb-mini-btn" disabled={validating} onClick={() => void runValidate()}>
              <CheckCircle2 size={12} />
              {validating ? "校验中..." : "预检校验"}
            </button>
          )}
          <button
            className="rb-mini-btn"
            onClick={() => addPluginBlock(composablePlugins[0]?.id || "perception.detect_scene")}
          >
            <Plus size={12} />
            添加节点
          </button>
        </div>

        {validation && (
          <div className={`rb-graph-gate-banner ${validation.ok ? "is-running" : "is-failed"}`} role="status">
            <div className="rb-graph-gate-text">
              {validation.ok ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
              <div>
                <strong>
                  {validation.ok ? "任务图校验通过" : "任务图校验未通过"} · 展开 {validation.expanded_node_count} 节点 · 风险 {validation.risk_tier} · 安全域 {validation.safety_scope}
                </strong>
                {(validation.errors.length > 0 || validation.warnings.length > 0) && (
                  <div className="rb-graph-gate-sub">
                    {[...validation.errors, ...validation.warnings].join("；")}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {runState?.status === "paused" && (
          <div className="rb-graph-gate-banner is-paused" role="status">
            <div className="rb-graph-gate-text">
              <AlertTriangle size={15} />
              <div>
                <strong>
                  单步安全门禁已暂停 · 等待放行节点「{runState.current_node_id || "当前节点"}」
                </strong>
                <div className="rb-graph-gate-sub">
                  {runState.current_node_id && runState.nodes?.[runState.current_node_id]?.summary
                    ? runState.nodes[runState.current_node_id].summary
                    : "确认机械臂周围净空且 48V 电机已使能 (HOLD_GRAVITY) 后，点击右侧按钮开始运动"}
                </div>
              </div>
            </div>
            <div className="rb-graph-gate-actions">
              <button className="rb-btn rb-btn-warn" disabled={!connected || !paused} onClick={() => onControl("step")}>
                <StepForward size={13} />
                放行当前步
              </button>
              <button className="rb-btn rb-btn-ok" disabled={!connected || !paused} onClick={() => onControl("resume")}>
                <Play size={13} />
                全部继续
              </button>
              <button className="rb-btn rb-btn-danger" disabled={!connected || !busy || runState?.cancel_requested} onClick={() => onControl("cancel")}>
                <Square size={12} />
                中止
              </button>
            </div>
          </div>
        )}

        {runState?.status === "running" && (
          <div className="rb-graph-gate-banner is-running" role="status">
            <div className="rb-graph-gate-text">
              <Loader2 size={15} className="rb-spin" />
              <div>
                <strong>{runState.cancel_requested ? "正在中止" : runState.pause_requested ? "正在请求暂停" : "正在执行节点"}「{runState.current_node_id || "初始化"}」</strong>
                <div className="rb-graph-gate-sub rb-mono">
                  {runState.logs?.length ? runState.logs[runState.logs.length - 1].message : "正在下发安全轨迹并采集实时遥测..."}
                </div>
              </div>
            </div>
            <div className="rb-graph-gate-actions">
              <button className="rb-btn rb-btn-ghost" disabled={!connected || !running || runState?.pause_requested || runState?.cancel_requested} onClick={() => onControl("pause")}>
                <Pause size={13} />
                暂停
              </button>
              <button className="rb-btn rb-btn-danger" disabled={!connected || !busy || runState?.cancel_requested} onClick={() => onControl("cancel")}>
                <Square size={12} />
                中止
              </button>
            </div>
          </div>
        )}

        {runState?.status === "failed" && (() => {
          const failedNode = Object.values(runState.nodes || {}).find((n) => n.status === "failed");
          return (
            <div className="rb-graph-gate-banner is-failed" role="alert">
              <div className="rb-graph-gate-text">
                <AlertTriangle size={15} />
                <div>
                  <strong>执行失败{failedNode ? `（节点 ${failedNode.node_id}）` : ""}</strong>
                  <div className="rb-graph-gate-sub">
                    {failedNode?.summary || failedNode?.error || "请查看右侧执行日志并确认电机使能与安全状态"}
                  </div>
                </div>
              </div>
              <div className="rb-graph-gate-actions">
                <button
                  className="rb-btn rb-btn-primary"
                  disabled={!connected || busy || !graph.nodes.length} onClick={() => onRun({ ...graph, execution_mode: executionMode })}
                >
                  <RotateCcw size={13} />
                  重新执行
                </button>
              </div>
            </div>
          );
        })()}

        <div className="rb-flow-canvas">
          <ReactFlow
            nodes={flowNodes}
            edges={flowEdges}
            colorMode={isDark ? "dark" : "light"}
            fitView
            minZoom={0.14}
            fitViewOptions={{ padding: 0.12, maxZoom: 1.15 }}
            onConnect={handleConnect}
            onEdgesDelete={handleEdgesDelete}
            onNodeDragStop={handleNodeDragStop}
            onNodeClick={(_, node) => {
              setSelectedId(node.id);
              const found = graph.nodes.find((n) => n.id === node.id);
              setParamText(JSON.stringify(found?.params ?? {}, null, 2));
            }}
          >
            <Background color={isDark ? "#232530" : "#cbd5e1"} gap={22} />
            <Controls />
            <MiniMap
              style={{
                background: isDark ? "#0e0f14" : "#ffffff",
                width: 128,
                height: 76,
                borderRadius: 10,
                border: "1px solid var(--border)",
              }}
              nodeColor={themePreset === "alabaster" ? "#b44a32" : "#2563eb"}
              maskColor={isDark ? "rgba(9,9,11,0.72)" : "rgba(232,238,246,0.68)"}
            />
          </ReactFlow>
        </div>
      </div>

      {/* Right Smart Inspector */}
      <aside className="rb-graph-inspector">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h4 style={{ margin: 0 }}>
            <Sliders size={14} className="rb-text-accent" />
            节点检查器
          </h4>
          <div style={{ display: "flex", gap: 4 }}>
            <button
              type="button"
              className={`rb-mini-btn ${inspectorMode === "form" ? "rb-btn-primary" : ""}`}
              onClick={() => setInspectorMode("form")}
            >
              表单
            </button>
            <button
              type="button"
              className={`rb-mini-btn ${inspectorMode === "json" ? "rb-btn-primary" : ""}`}
              onClick={() => setInspectorMode("json")}
            >
              JSON
            </button>
          </div>
        </div>
        {selectedNode ? (
          <>
            <div className="rb-field">
              <label>节点 ID / 标题</label>
              <input
                value={selectedNode.label || selectedNode.id}
                onChange={(e) => patchNode(selectedNode.id, (n) => ({ ...n, label: e.target.value }))}
                className="rb-input"
              />
            </div>

            {selectedNode.kind === "skill" ? (
              <div className="rb-field">
                <label>绑定技能积木</label>
                <select
                  className="rb-select full"
                  value={selectedNode.skill_name || selectedNode.plugin}
                  onChange={(e) => {
                    const nextSkill = skills.find((s) => s.name === e.target.value);
                    patchNode(selectedNode.id, (n) => ({
                      ...n,
                      skill_name: e.target.value,
                      plugin: e.target.value,
                      label: nextSkill?.title || e.target.value,
                      params: defaultsFromSchema(nextSkill?.block_params_schema),
                    }));
                  }}
                >
                  {skills
                    .filter((s) => s.composable !== false || s.name === (selectedNode.skill_name || selectedNode.plugin))
                    .map((s) => (
                      <option key={s.name} value={s.name}>
                        {s.title} ({s.name})
                      </option>
                    ))}
                </select>
              </div>
            ) : selectedNode.kind === "condition" ? (
              <>
                <div className="rb-field">
                  <label>判断变量 (如 scan.ok 或 detect.detector_backend)</label>
                  <input
                    className="rb-input rb-mono"
                    value={String(selectedNode.params?.key ?? "")}
                    onChange={(e) =>
                      patchNode(selectedNode.id, (n) => ({ ...n, params: { ...n.params, key: e.target.value } }))
                    }
                  />
                </div>
                <div className="rb-field">
                  <label>比较运算 / 期望值</label>
                  <div style={{ display: "flex", gap: 6 }}>
                    <select
                      className="rb-select"
                      value={String(selectedNode.params?.op ?? "equals")}
                      onChange={(e) =>
                        patchNode(selectedNode.id, (n) => ({ ...n, params: { ...n.params, op: e.target.value } }))
                      }
                    >
                      <option value="equals">==</option>
                      <option value="not_equals">!=</option>
                      <option value="gt">&gt;</option>
                      <option value="lt">&lt;</option>
                      <option value="gte">&gt;=</option>
                      <option value="lte">&lt;=</option>
                      <option value="truthy">为真</option>
                      <option value="contains">包含</option>
                    </select>
                    <input
                      className="rb-input rb-mono"
                      value={String(selectedNode.params?.value ?? "")}
                      onChange={(e) =>
                        patchNode(selectedNode.id, (n) => ({
                          ...n,
                          params: { ...n.params, value: parseTypedLiteral(e.target.value) },
                        }))
                      }
                    />
                  </div>
                </div>
              </>
            ) : selectedNode.kind === "loop" ? (
              <div className="rb-field">
                <label>最大循环次数 (max_iter)</label>
                <input
                  type="number"
                  min={1}
                  max={200}
                  className="rb-input rb-mono"
                  value={selectedNode.max_iter ?? 3}
                  onChange={(e) =>
                    patchNode(selectedNode.id, (n) => ({
                      ...n,
                      max_iter: Math.max(1, Math.min(200, Number(e.target.value) || 1)),
                    }))
                  }
                />
              </div>
            ) : selectedNode.kind === "human_gate" || selectedNode.kind === "agent_replan" ? (
              <div className="rb-muted" style={{ fontSize: 11.5, lineHeight: 1.5 }}>
                {selectedNode.kind === "human_gate"
                  ? "执行到此处会暂停，等待操作员确认后放行。"
                  : "执行到此处会暂停并弹出检查点卡片，便于人工或 Agent 核验/调整参数后继续。"}
              </div>
            ) : (
              <div className="rb-field">
                <label>绑定原子插件</label>
                <select
                  className="rb-select full"
                  value={selectedNode.plugin}
                  onChange={(e) => {
                    const nextPlug = plugins.find((p) => p.id === e.target.value);
                    patchNode(selectedNode.id, (n) => ({
                      ...n,
                      plugin: e.target.value,
                      label: nextPlug?.label_cn || e.target.value,
                      params: defaultsFromSchema(nextPlug?.ui_schema?.params),
                    }));
                  }}
                >
                  {plugins
                    .filter((p) => p.composable !== false || p.id === selectedNode.plugin)
                    .map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label_cn || p.id} ({p.id}) [{p.risk_tier.slice(0, 2)}]
                      </option>
                    ))}
                </select>
              </div>
            )}

            {/* Explicit Branch / Edge Wiring Controls */}
            <div className="rb-field">
              <label>流向连接</label>
              <div style={{ display: "grid", gap: 4 }}>
                {selectedNode.kind !== "condition" && (
                  <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                    <span className="rb-muted" style={{ fontSize: 10.5, minWidth: 68 }}>
                      {selectedNode.kind === "loop" ? "结束后" : "下一节点"}
                    </span>
                    <select
                      className="rb-select"
                      style={{ flex: 1 }}
                      value={selectedNode.next || ""}
                      onChange={(e) =>
                        patchNode(selectedNode.id, (n) => ({ ...n, next: e.target.value || null }))
                      }
                    >
                      <option value="">（按顺序 / 结束）</option>
                      {graph.nodes
                        .filter((n) => n.id !== selectedNode.id)
                        .map((n) => (
                          <option key={n.id} value={n.id}>
                            {n.label || n.id}
                          </option>
                        ))}
                    </select>
                  </div>
                )}
                {(selectedNode.kind === "condition" || selectedNode.kind === "loop") && (
                  <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                    <span className="rb-muted" style={{ fontSize: 10.5, minWidth: 68 }}>
                      {selectedNode.kind === "loop" ? "循环体" : "成立分支"}
                    </span>
                    <select
                      className="rb-select"
                      style={{ flex: 1 }}
                      value={selectedNode.on_success || ""}
                      onChange={(e) =>
                        patchNode(selectedNode.id, (n) => ({ ...n, on_success: e.target.value || null }))
                      }
                    >
                      <option value="">（未连接）</option>
                      {graph.nodes
                        .filter((n) => n.id !== selectedNode.id)
                        .map((n) => (
                          <option key={n.id} value={n.id}>
                            {n.label || n.id}
                          </option>
                        ))}
                    </select>
                  </div>
                )}
                {selectedNode.kind !== "loop" && (
                  <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                    <span className="rb-muted" style={{ fontSize: 10.5, minWidth: 68 }}>
                      {selectedNode.kind === "condition" ? "否分支" : "失败跳转"}
                    </span>
                    <select
                      className="rb-select"
                      style={{ flex: 1 }}
                      value={selectedNode.on_failure || ""}
                      onChange={(e) =>
                        patchNode(selectedNode.id, (n) => ({ ...n, on_failure: e.target.value || null }))
                      }
                    >
                      <option value="">（终止任务图）</option>
                      {graph.nodes
                        .filter((n) => n.id !== selectedNode.id)
                        .map((n) => (
                          <option key={n.id} value={n.id}>
                            {n.label || n.id}
                          </option>
                        ))}
                    </select>
                  </div>
                )}
              </div>
            </div>

            <label className="rb-check">
              <input
                type="checkbox"
                checked={selectedNode.breakpoint}
                onChange={(e) => patchNode(selectedNode.id, (n) => ({ ...n, breakpoint: e.target.checked }))}
              />
              在此节点前设置断点 (Breakpoint)
            </label>

            {inspectorMode === "form" &&
              selectedNode.kind !== "condition" &&
              selectedNode.kind !== "loop" &&
              selectedNode.kind !== "human_gate" &&
              selectedNode.kind !== "agent_replan" &&
              (Object.keys(activeSchema).length > 0 || Object.keys(selectedNode.params || {}).length > 0) && (
                <div className="rb-field">
                  <label>参数配置表单</label>
                  {Object.entries(activeSchema).map(([k, spec]) => {
                    const curVal =
                      selectedNode.params && k in selectedNode.params
                        ? selectedNode.params[k]
                        : spec.default;
                    return (
                      <div key={k} style={{ display: "flex", gap: 6, alignItems: "center", marginBottom: 5 }}>
                        <span
                          className="rb-muted"
                          style={{ fontSize: 10.5, minWidth: 88 }}
                          title={k}
                        >
                          {spec.label}
                          {(spec.required || spec.required_on_real) ? " *" : ""}
                        </span>
                        {spec.type === "boolean" ? (
                          <input
                            type="checkbox"
                            checked={Boolean(curVal)}
                            onChange={(e) =>
                              patchNode(selectedNode.id, (n) => ({
                                ...n,
                                params: { ...n.params, [k]: e.target.checked },
                              }))
                            }
                          />
                        ) : spec.type === "select" ? (
                          <select
                            className="rb-select"
                            style={{ flex: 1 }}
                            value={String(curVal ?? "")}
                            onChange={(e) =>
                              patchNode(selectedNode.id, (n) => ({
                                ...n,
                                params: { ...n.params, [k]: e.target.value },
                              }))
                            }
                          >
                            {(spec.options || []).map((opt) => (
                              <option key={opt.value} value={opt.value}>
                                {opt.label}
                              </option>
                            ))}
                          </select>
                        ) : spec.type === "taught_path" ? (
                          <select
                            className="rb-select"
                            style={{ flex: 1 }}
                            value={String(curVal ?? "")}
                            onChange={(e) =>
                              patchNode(selectedNode.id, (n) => ({
                                ...n,
                                params: { ...n.params, [k]: e.target.value },
                              }))
                            }
                          >
                            <option value="">（请选择已录制示教路径）</option>
                            {taughtPaths.map((tp) => (
                              <option key={tp.name} value={tp.name}>
                                {tp.name} ({tp.duration_s.toFixed(1)}s)
                              </option>
                            ))}
                          </select>
                        ) : spec.type === "number" ? (
                          <input
                            type="number"
                            min={spec.min}
                            max={spec.max}
                            step={spec.step ?? 0.1}
                            className="rb-input rb-mono"
                            style={{ flex: 1 }}
                            value={typeof curVal === "number" ? curVal : Number(curVal ?? 0)}
                            onChange={(e) =>
                              patchNode(selectedNode.id, (n) => ({
                                ...n,
                                params: { ...n.params, [k]: Number(e.target.value) },
                              }))
                            }
                          />
                        ) : (
                          <input
                            className="rb-input rb-mono"
                            style={{ flex: 1 }}
                            placeholder={spec.placeholder}
                            value={typeof curVal === "object" ? JSON.stringify(curVal) : String(curVal ?? "")}
                            onFocus={() => setActiveRefField(k)}
                            onChange={(e) => {
                              const raw = e.target.value;
                              let val: unknown = raw;
                              if (spec.type === "json") {
                                try {
                                  val = JSON.parse(raw);
                                } catch {
                                  val = raw;
                                }
                              }
                              patchNode(selectedNode.id, (n) => ({
                                ...n,
                                params: { ...n.params, [k]: val },
                              }));
                            }}
                          />
                        )}
                      </div>
                    );
                  })}
                  {Object.entries(selectedNode.params || {})
                    .filter(([k]) => !(k in activeSchema))
                    .map(([k, v]) => (
                      <div key={k} style={{ display: "flex", gap: 6, alignItems: "center", marginBottom: 4 }}>
                        <span className="rb-mono rb-muted" style={{ fontSize: 10.5, minWidth: 88 }}>{k}</span>
                        <input
                          className="rb-input rb-mono"
                          style={{ flex: 1 }}
                          value={typeof v === "object" ? JSON.stringify(v) : String(v)}
                          onFocus={() => setActiveRefField(k)}
                          onChange={(e) =>
                            patchNode(selectedNode.id, (n) => ({
                              ...n,
                              params: { ...n.params, [k]: parseTypedLiteral(e.target.value) },
                            }))
                          }
                        />
                      </div>
                    ))}
                </div>
              )}

            {upstreamChips.length > 0 && (
              <div className="rb-field">
                <label>
                  引用上游输出
                  {selectedNode.kind === "condition"
                    ? "（点击填入判断变量）"
                    : activeRefField
                    ? `（填入 ${activeRefField}）`
                    : "（先点选上方输入框或条件节点）"}
                </label>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                  {upstreamChips.slice(0, 12).map((chip) => (
                    <button
                      key={chip.ref}
                      type="button"
                      className="rb-skill-trigger-chip rb-mono"
                      onClick={() => {
                        if (selectedNode.kind === "condition") {
                          patchNode(selectedNode.id, (n) => ({
                            ...n,
                            params: { ...n.params, key: chip.ref },
                          }));
                        } else {
                          const tgt = activeRefField || Object.keys(activeSchema)[0] || "";
                          if (!tgt) return;
                          const nextParams = { ...(selectedNode.params || {}), [tgt]: `$${chip.ref}` };
                          setParamText(JSON.stringify(nextParams, null, 2));
                          patchNode(selectedNode.id, (n) => ({ ...n, params: nextParams }));
                        }
                      }}
                    >
                      {chip.label}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {(inspectorMode === "json" || Object.keys(selectedNode.params || {}).length === 0) && (
              <div className="rb-field">
                <label>节点参数 (JSON)</label>
                <textarea
                  className="rb-textarea rb-mono"
                  rows={5}
                  value={paramText}
                  onChange={(e) => setParamText(e.target.value)}
                  onBlur={() => {
                    try {
                      const parsed = JSON.parse(paramText);
                      patchNode(selectedNode.id, (n) => ({ ...n, params: parsed }));
                    } catch {
                      /* keep editing */
                    }
                  }}
                />
              </div>
            )}
            <button className="rb-btn rb-btn-danger full" onClick={deleteSelected}>
              <Trash2 size={13} />
              删除当前节点
            </button>
          </>
        ) : (
          <p className="rb-muted">点击画布节点查看或编辑参数</p>
        )}

        <hr className="rb-hr" />
        <h4>
          <BookmarkPlus size={14} className="rb-text-cyan" />
          固化为长期 Skill
        </h4>
        <div className="rb-field">
          <input
            className="rb-input"
            placeholder="英文 ID (如 scan_and_sort)"
            value={skillName}
            onChange={(e) => setSkillName(e.target.value)}
          />
          <input
            className="rb-input"
            style={{ marginTop: 4 }}
            placeholder="中文标题 (如 全景扫描并分拣)"
            value={skillTitle}
            onChange={(e) => setSkillTitle(e.target.value)}
          />
          <div style={{ display: "flex", gap: 4, marginTop: 4 }}>
            <select className="rb-select" style={{ flex: 1 }} value={skillCategory} onChange={(e) => setSkillCategory(e.target.value)}>
              {SAVE_CATEGORIES.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
            <select className="rb-select" style={{ flex: 1 }} value={skillRisk} onChange={(e) => setSkillRisk(e.target.value)}>
              {SAVE_RISKS.map((r) => (
                <option key={r} value={r}>{r}</option>
              ))}
            </select>
          </div>
          <input
            className="rb-input"
            style={{ marginTop: 4 }}
            placeholder="触发词（逗号分隔，可选）"
            value={skillTriggers}
            onChange={(e) => setSkillTriggers(e.target.value)}
          />
        </div>
        <button
          className="rb-btn rb-btn-primary full"
          onClick={() => {
            if (skillName.trim()) {
              const triggers = skillTriggers
                .split(/[,，]/)
                .map((s) => s.trim())
                .filter(Boolean);
              onSaveSkill(skillName.trim(), skillTitle.trim() || skillName.trim(), graph, {
                category: skillCategory,
                risk_tier: skillRisk,
                triggers: triggers.length ? triggers : [skillName.trim()],
              });
              setSkillName("");
              setSkillTitle("");
              setSkillTriggers("");
            }
          }}
        >
          固化为 Skill
        </button>

        {runState?.status && (
          <div className="rb-run-log">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <strong>执行状态</strong>
              <span
                className={`rb-pill ${
                  runState.status === "succeeded"
                    ? "rb-pill-ok"
                    : runState.status === "failed"
                    ? "rb-pill-danger"
                    : runState.status === "paused"
                    ? "rb-pill-warn"
                    : "rb-pill-accent"
                }`}
              >
                {runState.status}
              </span>
            </div>
            {Object.values(runState.nodes || {}).map((ns) => (
              <div key={ns.node_id} className="rb-log-line rb-mono">
                [{ns.status}] {ns.node_id}: {ns.summary || ns.error || "-"}
              </div>
            ))}
            {runState.logs && runState.logs.length > 0 && (
              <div className="rb-log-stream">
                <div className="rb-log-stream-title">实时运行日志 ({runState.logs.length})</div>
                {runState.logs.slice(-18).map((entry, idx) => {
                  const t = new Date(entry.ts * 1000).toTimeString().slice(0, 8);
                  return (
                    <div
                      key={`${entry.ts}_${idx}`}
                      className={`rb-log-line rb-mono ${
                        entry.level === "error"
                          ? "rb-text-danger"
                          : entry.level === "warn"
                          ? "rb-text-warn"
                          : ""
                      }`}
                    >
                      [{t}] {entry.message}
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </aside>
    </div>
  );
};
