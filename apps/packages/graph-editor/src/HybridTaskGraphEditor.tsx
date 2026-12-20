import React, { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BookmarkPlus,
  Loader2,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Shield,
  Sliders,
  Square,
  StepForward,
  Trash2,
} from "lucide-react";
import { Background, Controls, MiniMap, ReactFlow, type Edge, type Node } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import type {
  ExecutionMode,
  GraphRunState,
  HybridTaskGraphSpec,
  PluginManifest,
  TaskNodeSpec,
} from "@rebot/protocol-sdk";

interface HybridTaskGraphEditorProps {
  graph: HybridTaskGraphSpec;
  runState?: GraphRunState | null;
  plugins: PluginManifest[];
  executionMode: ExecutionMode;
  themePreset?: "crystal" | "alabaster" | "obsidian";
  onChangeGraph: (next: HybridTaskGraphSpec) => void;
  onRun: (graph: HybridTaskGraphSpec) => void;
  onControl: (op: "pause" | "resume" | "step" | "cancel") => void;
  onSaveSkill: (name: string, title: string, graph: HybridTaskGraphSpec) => void;
}

const STATUS_BORDER: Record<string, string> = {
  pending: "rgba(15,23,42,0.14)",
  running: "#2563eb",
  paused: "#d97706",
  succeeded: "#0d7a6b",
  failed: "#dc2626",
};

export const HybridTaskGraphEditor: React.FC<HybridTaskGraphEditorProps> = ({
  graph,
  runState,
  plugins,
  executionMode,
  themePreset = "crystal",
  onChangeGraph,
  onRun,
  onControl,
  onSaveSkill,
}) => {
  const isDark = themePreset === "obsidian";
  const [selectedId, setSelectedId] = useState<string>(graph.nodes[0]?.id ?? "");
  const [skillName, setSkillName] = useState<string>("");
  const [paramText, setParamText] = useState<string>("");

  const selectedNode = useMemo(
    () => graph.nodes.find((n) => n.id === selectedId) ?? graph.nodes[0] ?? null,
    [graph.nodes, selectedId]
  );

  // Sync JSON parameter editor whenever the active graph or selected node changes
  useEffect(() => {
    if (selectedNode) {
      setParamText(JSON.stringify(selectedNode.params ?? {}, null, 2));
    } else {
      setParamText("");
    }
  }, [graph.graph_id, selectedNode?.id, selectedNode?.params]);

  const nodeStatusKey = useMemo(
    () => graph.nodes.map((n) => `${n.id}:${runState?.nodes?.[n.id]?.status ?? "pending"}`).join("|"),
    [graph.nodes, runState?.nodes]
  );
  const currentNodeId = runState?.current_node_id ?? null;
  const isRunning = runState?.status === "running";

  const flowNodes: Node[] = useMemo(() => {
    const statusMap: Record<string, string> = {};
    nodeStatusKey.split("|").forEach((pair) => {
      const [id, st] = pair.split(":");
      if (id) statusMap[id] = st || "pending";
    });
    const accentHex = themePreset === "alabaster" ? "#b44a32" : isDark ? "#60a5fa" : "#2563eb";
    return graph.nodes.map((n, idx) => {
      const st = statusMap[n.id] ?? "pending";
      const hasCbf =
        Boolean(graph.global_safety?.cbf_enabled) ||
        n.streaming_nodes.some((s) => s.enabled !== false && s.plugin.includes("cbf"));
      const hasTac = n.streaming_nodes.some((s) => s.enabled !== false && s.plugin.includes("tactile"));
      const isSelected = selectedId === n.id;

      return {
        id: n.id,
        position: { x: 36 + idx * 230, y: 100 + (idx % 2) * 32 },
        data: {
          label: (
            <div className="rb-flow-node">
              <div className="rb-flow-head">
                <strong style={{ fontSize: 12.5 }}>{n.id}</strong>
                {n.breakpoint && <span className="rb-bp-dot" title="断点" />}
              </div>
              <div className="rb-flow-plugin rb-mono">{n.plugin || n.kind}</div>
              <div className="rb-flow-tags">
                <span className="rb-tag">{st}</span>
                {hasCbf && <span className="rb-tag rb-tag-cyan">CBF</span>}
                {hasTac && <span className="rb-tag rb-tag-ok">Tactile</span>}
              </div>
            </div>
          ),
        },
        style: {
          background: isSelected ? "var(--flow-node-sel)" : "var(--flow-node-bg)",
          color: "var(--text)",
          border: `1px solid ${isSelected ? accentHex : STATUS_BORDER[st] || "var(--border)"}`,
          borderRadius: 8,
          width: 196,
          padding: 10,
          boxShadow: isDark
            ? "inset 0 1px 0 rgba(255,255,255,0.06), 0 8px 20px -10px rgba(0,0,0,0.65)"
            : "inset 0 1px 0 rgba(255,255,255,0.96), 0 2px 10px -4px rgba(15,23,42,0.10)",
        },
      };
    });
  }, [graph, nodeStatusKey, selectedId, themePreset, isDark]);

  const flowEdges: Edge[] = useMemo(() => {
    const edgeColor = themePreset === "alabaster" ? "#b44a32" : isDark ? "#60a5fa" : "#2563eb";
    const edges: Edge[] = [];
    graph.nodes.forEach((n, idx) => {
      const target = n.next || n.on_success || graph.nodes[idx + 1]?.id;
      if (target) {
        edges.push({
          id: `e_${n.id}_${target}`,
          source: n.id,
          target,
          animated: currentNodeId === n.id || isRunning,
          style: { stroke: edgeColor, strokeWidth: 2 },
        });
      }
      if (n.on_failure) {
        edges.push({
          id: `ef_${n.id}_${n.on_failure}`,
          source: n.id,
          target: n.on_failure,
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

  const addNode = () => {
    const newId = `step_${graph.nodes.length + 1}`;
    const defaultPlugin = plugins[0]?.id || "perception.detect_scene";
    const nodes = [...graph.nodes];
    if (nodes.length > 0 && !nodes[nodes.length - 1].next) {
      nodes[nodes.length - 1] = { ...nodes[nodes.length - 1], next: newId };
    }
    nodes.push({
      id: newId,
      kind: "action",
      plugin: defaultPlugin,
      params: {},
      breakpoint: false,
      streaming_nodes: [],
    });
    onChangeGraph({ ...graph, nodes });
    setSelectedId(newId);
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

  return (
    <div className="rb-graph-layout">
      <div className="rb-graph-main">
        <div className="rb-graph-toolbar">
          <button
            className="rb-btn rb-btn-primary"
            onClick={() => onRun({ ...graph, execution_mode: executionMode })}
          >
            <Play size={13} />
            运行 ({executionMode})
          </button>
          <button className="rb-btn rb-btn-warn" onClick={() => onControl("step")}>
            <StepForward size={13} />
            单步
          </button>
          <button className="rb-btn rb-btn-ghost" onClick={() => onControl("pause")}>
            <Pause size={13} />
            暂停
          </button>
          <button className="rb-btn rb-btn-ghost" onClick={() => onControl("resume")}>
            继续
          </button>
          <button className="rb-btn rb-btn-danger" onClick={() => onControl("cancel")}>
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
          <button className="rb-mini-btn" style={{ marginLeft: "auto" }} onClick={addNode}>
            <Plus size={12} />
            添加节点
          </button>
        </div>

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
              <button className="rb-btn rb-btn-warn" onClick={() => onControl("step")}>
                <StepForward size={13} />
                放行当前步 (Step)
              </button>
              <button className="rb-btn rb-btn-ok" onClick={() => onControl("resume")}>
                <Play size={13} />
                全部继续执行 (Resume)
              </button>
              <button className="rb-btn rb-btn-danger" onClick={() => onControl("cancel")}>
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
                <strong>正在执行节点「{runState.current_node_id || "初始化"}」</strong>
                <div className="rb-graph-gate-sub rb-mono">
                  {runState.logs?.length
                    ? runState.logs[runState.logs.length - 1].message
                    : "正在下发安全轨迹并采集实时遥测..."}
                </div>
              </div>
            </div>
            <div className="rb-graph-gate-actions">
              <button className="rb-btn rb-btn-ghost" onClick={() => onControl("pause")}>
                <Pause size={13} />
                暂停
              </button>
              <button className="rb-btn rb-btn-danger" onClick={() => onControl("cancel")}>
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
                  <strong>
                    执行失败{failedNode ? `（节点 ${failedNode.node_id}）` : ""}
                  </strong>
                  <div className="rb-graph-gate-sub">
                    {failedNode?.summary || failedNode?.error || "请查看右侧执行日志并确认电机使能与安全状态"}
                  </div>
                </div>
              </div>
              <div className="rb-graph-gate-actions">
                <button
                  className="rb-btn rb-btn-primary"
                  onClick={() => onRun({ ...graph, execution_mode: executionMode })}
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

      <aside className="rb-graph-inspector">
        <h4>
          <Sliders size={14} className="rb-text-accent" />
          节点检查器
        </h4>
        {selectedNode ? (
          <>
            <div className="rb-field">
              <label>节点 ID</label>
              <input value={selectedNode.id} readOnly className="rb-input rb-mono" />
            </div>
            <div className="rb-field">
              <label>绑定插件</label>
              <select
                className="rb-select full"
                value={selectedNode.plugin}
                onChange={(e) => patchNode(selectedNode.id, (n) => ({ ...n, plugin: e.target.value }))}
              >
                {plugins.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.id} [{p.risk_tier}]
                  </option>
                ))}
              </select>
            </div>
            <label className="rb-check">
              <input
                type="checkbox"
                checked={selectedNode.breakpoint}
                onChange={(e) => patchNode(selectedNode.id, (n) => ({ ...n, breakpoint: e.target.checked }))}
              />
              在此节点前设置断点 (Breakpoint)
            </label>
            <div className="rb-field">
              <label>节点参数 (JSON)</label>
              <textarea
                className="rb-textarea rb-mono"
                rows={6}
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
          保存为长期 Skill
        </h4>
        <div className="rb-field">
          <input
            className="rb-input"
            placeholder="skill 名称 (如 cup_sort_v2)"
            value={skillName}
            onChange={(e) => setSkillName(e.target.value)}
          />
        </div>
        <button
          className="rb-btn rb-btn-primary full"
          onClick={() => {
            if (skillName.trim()) {
              onSaveSkill(skillName.trim(), skillName.trim(), graph);
              setSkillName("");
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
