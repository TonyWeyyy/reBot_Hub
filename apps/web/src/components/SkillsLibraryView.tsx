import React, { useMemo, useState } from "react";
import {
  Activity,
  GitBranch,
  Hand,
  Play,
  Radar,
  Search,
  ShieldCheck,
  Sparkles,
  Wrench,
  Zap,
} from "lucide-react";
import type { ConfirmDialogOptions } from "@rebot/ui-kit";
import type { ExecutionMode, HybridTaskGraphSpec, SkillItem } from "@rebot/protocol-sdk";

interface SkillsLibraryViewProps {
  skills: SkillItem[];
  executionMode: ExecutionMode;
  onOpenInGraph: (graph: HybridTaskGraphSpec) => void;
  onRunSkill: (skill: SkillItem) => Promise<void>;
  onSendToAgent: (prompt: string) => void;
  onConfirm?: (options: ConfirmDialogOptions) => Promise<boolean>;
}

const CATEGORIES = ["全部", "抓取搬运", "力控作业", "感知巡检", "安全动作", "标定运维"] as const;

const CAT_ICON: Record<string, React.ReactNode> = {
  抓取搬运: <Hand size={14} />,
  力控作业: <Activity size={14} />,
  感知巡检: <Radar size={14} />,
  安全动作: <ShieldCheck size={14} />,
  标定运维: <Wrench size={14} />,
};

const RISK_META: Record<string, { label: string; cls: string }> = {
  L0_READONLY: { label: "L0 只读安全", cls: "rb-pill-ok" },
  L1_SIM_OR_FILTER: { label: "L1 感知/护栏", cls: "rb-pill-accent" },
  L2_REAL_MOTION: { label: "L2 动臂作业", cls: "rb-pill-warn" },
  L3_CONTACT_OR_CALIB: { label: "L3 力控接触", cls: "rb-pill-danger" },
};

export const SkillsLibraryView: React.FC<SkillsLibraryViewProps> = React.memo(
  ({ skills, executionMode, onOpenInGraph, onRunSkill, onSendToAgent, onConfirm }) => {
    const [activeCat, setActiveCat] = useState<string>("全部");
    const [query, setQuery] = useState<string>("");
    const [runningSkill, setRunningSkill] = useState<string>("");
    const [toast, setToast] = useState<string>("");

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
      return skills.filter((s) => {
        if (activeCat !== "全部" && (s.category || "通用") !== activeCat) return false;
        if (!q) return true;
        return (
          s.title.toLowerCase().includes(q) ||
          s.name.toLowerCase().includes(q) ||
          s.description.toLowerCase().includes(q) ||
          s.triggers.some((t) => t.toLowerCase().includes(q))
        );
      });
    }, [skills, activeCat, query]);

    return (
      <div className="rb-stack">
        <div className="rb-page-head">
          <div>
            <h2 className="rb-page-title">具身技能库（Skills Gallery）</h2>
            <p className="rb-page-sub">
              {skills.length} 套开箱即用的 B601-RS 视触觉与力控技能 · 点击「一键执行」按当前模式 ({executionMode}) 运行，或「编辑任务图」可视化微调节点参数
            </p>
          </div>
          <div className="rb-skill-search-wrap">
            <Search size={13} className="rb-muted" />
            <input
              type="text"
              className="rb-skill-search-input"
              placeholder="搜索技能名称、场景或语音触发词..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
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
                </span>
              </button>
            );
          })}
        </div>

        {toast && (
          <div className="rb-card" style={{ padding: "8px 12px", borderColor: "var(--accent-border)" }}>
            <span className="rb-mono" style={{ fontSize: 11.5, color: "var(--accent)" }}>
              {toast}
            </span>
          </div>
        )}

        {/* Airy Gallery Grid */}
        <div className="rb-skill-gallery">
          {filtered.map((sk) => {
            const risk = RISK_META[sk.risk_tier] ?? { label: sk.risk_tier, cls: "" };
            const nodes = sk.workflow?.nodes ?? [];
            const isBusy = runningSkill === sk.name;
            return (
              <article key={sk.name} className="rb-skill-card">
                <div className="rb-skill-card-top">
                  <span className="rb-skill-cat-pill">
                    {CAT_ICON[sk.category || ""] ?? <Zap size={12} />}
                    <span>{sk.category || "通用"}</span>
                  </span>
                  <span className={`rb-pill rb-mono ${risk.cls}`} style={{ fontSize: 10 }}>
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

                <div className="rb-skill-card-foot">
                  <button
                    type="button"
                    className="rb-btn"
                    style={{ flex: 1 }}
                    onClick={() => {
                      if (sk.workflow) {
                        onOpenInGraph({ ...sk.workflow, execution_mode: executionMode });
                      }
                    }}
                  >
                    <GitBranch size={12} />
                    编辑任务图
                  </button>
                  <button
                    type="button"
                    className="rb-btn rb-btn-primary"
                    style={{ flex: 1 }}
                    disabled={Boolean(runningSkill) || !sk.workflow}
                    onClick={async () => {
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
                      setToast("");
                      try {
                        await onRunSkill(sk);
                        setToast(
                          executionMode === "REAL_DRY_RUN"
                            ? `已启动「${sk.title}」影子预演 (Dry-Run)，可在「3D 数字孪生」查看蓝晶轨迹。`
                            : `已下发执行技能「${sk.title}」(${executionMode})。`
                        );
                      } catch (err) {
                        setToast(`执行失败: ${String(err)}`);
                      } finally {
                        setRunningSkill("");
                      }
                    }}
                  >
                    {isBusy ? <Sparkles size={12} /> : <Play size={12} />}
                    {isBusy ? "启动中..." : executionMode === "REAL_DRY_RUN" ? "影子预演" : "一键执行"}
                  </button>
                </div>
              </article>
            );
          })}
          {filtered.length === 0 && (
            <div className="rb-card" style={{ gridColumn: "1 / -1", alignItems: "center", padding: 28 }}>
              <span className="rb-muted">未找到匹配的技能，可清空搜索关键词查看全部 {skills.length} 套技能。</span>
            </div>
          )}
        </div>
      </div>
    );
  }
);
