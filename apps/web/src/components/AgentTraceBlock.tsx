import React, { useState } from "react";
import { AlertTriangle, Brain, CheckCircle2, ChevronDown, ChevronRight, Loader2, Wrench } from "lucide-react";
import type { AgentTraceStep } from "@rebot/protocol-sdk";

interface AgentTraceBlockProps {
  streaming?: boolean;
  statusText?: string;
  thinking?: string;
  steps?: AgentTraceStep[];
  latencyMs?: number;
}

function formatTotalSec(steps: AgentTraceStep[], latencyMs?: number): string {
  if (typeof latencyMs === "number" && latencyMs > 0) {
    return `${(latencyMs / 1000).toFixed(1)}s`;
  }
  const sum = steps.reduce((acc, s) => acc + (Number(s.duration_ms) || 0), 0);
  return sum > 0 ? `${(sum / 1000).toFixed(1)}s` : "";
}

function compactArgs(args: Record<string, unknown> | undefined): string {
  if (!args) return "";
  const entries = Object.entries(args).filter(([, v]) => v !== undefined && v !== null && v !== "");
  if (entries.length === 0) return "";
  return entries
    .slice(0, 3)
    .map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`)
    .join(" · ");
}

export const AgentTraceBlock: React.FC<AgentTraceBlockProps> = React.memo(
  ({ streaming = false, statusText = "", thinking = "", steps = [], latencyMs }) => {
    const [manualOpen, setManualOpen] = useState<boolean | null>(null);
    const [thoughtOpen, setThoughtOpen] = useState<boolean>(false);

    const hasSteps = steps.length > 0;
    const hasThinking = Boolean(thinking && thinking.trim());
    if (!streaming && !hasSteps && !hasThinking) {
      return null;
    }

    const isOpen = manualOpen !== null ? manualOpen : streaming;
    const secLabel = formatTotalSec(steps, latencyMs);
    const doneCount = steps.filter((s) => s.status !== "running").length;

    const pillTitle = streaming
      ? statusText || "正在自主推理与调用工具…"
      : hasSteps
      ? `已完成 ${doneCount} 项检查${hasThinking ? " · 含推理轨迹" : ""}`
      : "已查看推理过程";

    return (
      <div className={`rb-trace ${streaming ? "is-streaming" : ""}`}>
        <button
          type="button"
          className="rb-trace-pill"
          onClick={() => setManualOpen((prev) => !(prev !== null ? prev : streaming))}
          aria-expanded={isOpen}
        >
          <span className="rb-trace-pill-left">
            {streaming ? (
              <span className="rb-trace-pulse" />
            ) : (
              <Wrench size={11} className="rb-trace-icon-muted" />
            )}
            <span className="rb-trace-pill-label">{pillTitle}</span>
          </span>
          <span className="rb-trace-pill-right rb-mono">
            {secLabel && <span>{secLabel}</span>}
            {isOpen ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
          </span>
        </button>

        {isOpen && (
          <div className="rb-trace-body">
            {hasThinking && (
              <div className="rb-trace-thought-wrap">
                <button
                  type="button"
                  className="rb-trace-thought-toggle"
                  onClick={() => setThoughtOpen((v) => !v)}
                >
                  <Brain size={11} />
                  <span>{thoughtOpen || streaming ? "收起内部思考" : "展开内部思考"}</span>
                  {thoughtOpen || streaming ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
                </button>
                {(thoughtOpen || streaming) && (
                  <pre className="rb-trace-thought-pre">{thinking.trim()}</pre>
                )}
              </div>
            )}

            {hasSteps && (
              <div className="rb-trace-timeline">
                {steps.map((st) => {
                  const argLine = compactArgs(st.args);
                  return (
                    <div key={st.id} className={`rb-trace-step is-${st.status}`}>
                      <span className="rb-trace-step-ico">
                        {st.status === "running" ? (
                          <Loader2 size={12} className="rb-spin rb-text-accent" />
                        ) : st.ok === false || st.status === "error" ? (
                          <AlertTriangle size={12} className="rb-text-warn" />
                        ) : (
                          <CheckCircle2 size={12} className="rb-text-ok" />
                        )}
                      </span>
                      <div className="rb-trace-step-main">
                        <div className="rb-trace-step-top">
                          <span className="rb-trace-step-name">{st.label || st.name}</span>
                          {argLine && <span className="rb-trace-step-args rb-mono">{argLine}</span>}
                          {st.duration_ms > 0 && (
                            <span className="rb-trace-step-dur rb-mono">{st.duration_ms.toFixed(0)} ms</span>
                          )}
                        </div>
                        {st.summary && <div className="rb-trace-step-summary">{st.summary}</div>}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>
    );
  }
);
