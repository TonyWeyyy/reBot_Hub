import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Download,
  FileText,
  GitBranch,
  HardDrive,
  Pin,
  PinOff,
  RefreshCw,
  Search,
  Settings2,
  ShieldAlert,
  Trash2,
} from "lucide-react";
import type { ConfirmDialogOptions } from "@rebot/ui-kit";
import type {
  LogCleanupPlanResult,
  LogDiagnosisAnalysis,
  LogEventRecord,
  LogIncidentDetailResponse,
  LogIncidentSummary,
  LogOperationRecord,
  LogRetentionPolicy,
  LogSessionItem,
  LogStorageStats,
  ReBotClient,
} from "@rebot/protocol-sdk";

type LogSubTab = "diagnosis" | "operations" | "incidents" | "events" | "storage";
type ChartChannel = "joints" | "torque" | "tactile" | "latency";

interface RuntimeLogCenterProps {
  client: ReBotClient;
  onConfirm?: (options: ConfirmDialogOptions) => Promise<boolean>;
  onOpenMcap?: (fileId: string) => void;
}

const DEFAULT_POLICY: LogRetentionPolicy = {
  enabled: true,
  max_age_days: 14,
  keep_sessions: 30,
  max_total_mb: 2048,
  check_interval_minutes: 30,
  include_legacy_timestamped: true,
  clean_safety_events: false,
  active_session_cap_ratio: 0.6,
};

function fmtBytes(n: number): string {
  if (!n || n <= 0) return "0 B";
  if (n >= 1024 * 1024 * 1024) return `${(n / 1024 / 1024 / 1024).toFixed(2)} GB`;
  if (n >= 1024 * 1024) return `${(n / 1024 / 1024).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(n / 1024))} KB`;
}

function fmtPolicySummary(p: LogRetentionPolicy): string {
  if (!p.enabled) return "自动清理已关闭";
  const parts: string[] = [];
  if (p.max_age_days > 0) parts.push(`${p.max_age_days}天`);
  if (p.keep_sessions > 0) parts.push(`${p.keep_sessions}会话`);
  if (p.max_total_mb > 0) parts.push(p.max_total_mb >= 1024 ? `${(p.max_total_mb / 1024).toFixed(p.max_total_mb % 1024 === 0 ? 0 : 1)}GB` : `${p.max_total_mb}MB`);
  const cap = parts.length > 0 ? parts.join(" / ") : "不限";
  return `自动：${cap} · 每${p.check_interval_minutes}分`;
}

function levelBadgeClass(level: string): string {
  const u = (level || "").toUpperCase();
  if (u === "CRITICAL" || u === "ERROR") return "rb-pill rb-pill-danger";
  if (u === "WARNING" || u === "WARN") return "rb-pill rb-pill-warn";
  return "rb-pill";
}

function statusBadgeClass(status: string): string {
  const l = (status || "").toLowerCase();
  if (l === "succeeded") return "rb-pill rb-pill-ok";
  if (l === "failed" || l === "rejected" || l === "error") return "rb-pill rb-pill-danger";
  if (l === "pending_approval" || l === "accepted") return "rb-pill rb-pill-warn";
  return "rb-pill";
}

const CHART_COLORS = ["#2563eb", "#059669", "#d97706", "#dc2626", "#7c3aed", "#0891b2"];

const IncidentTrendChart: React.FC<{ detail: LogIncidentDetailResponse }> = ({ detail }) => {
  const [channel, setChannel] = useState<ChartChannel>("tactile");
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const seriesData = useMemo(() => {
    const rt = detail.rt_series || [];
    const tac = detail.tactile_series || [];
    if (channel === "tactile") {
      const pts = tac.filter((r) => r.t_rel_s !== null);
      return {
        points: pts,
        unit: "ADC",
        lines: [
          { key: "left_adc", label: "左指 ADC", color: CHART_COLORS[0], get: (r: typeof pts[number]) => r.left_adc ?? null },
          { key: "right_adc", label: "右指 ADC", color: CHART_COLORS[1], get: (r: typeof pts[number]) => r.right_adc ?? null },
          { key: "peak_adc", label: "单点峰值", color: CHART_COLORS[3], get: (r: typeof pts[number]) => r.peak_adc ?? null },
        ],
      };
    }
    if (channel === "latency") {
      const pts = (tac.length >= rt.length ? tac : rt).filter((r) => r.t_rel_s !== null);
      if (tac.length >= rt.length) {
        return {
          points: pts,
          unit: "ms",
          lines: [
            { key: "age_ms", label: "触觉帧龄 ms", color: CHART_COLORS[2], get: (r: any) => r.age_ms ?? null },
            { key: "pair_skew_ms", label: "双指时间差 ms", color: CHART_COLORS[4], get: (r: any) => r.pair_skew_ms ?? null },
          ],
        };
      }
      return {
        points: pts,
        unit: "ms",
        lines: [{ key: "latency_ms", label: "控制周期耗时 ms", color: CHART_COLORS[2], get: (r: any) => r.latency_ms ?? null }],
      };
    }
    if (channel === "torque") {
      const pts = rt.filter((r) => r.t_rel_s !== null);
      return {
        points: pts,
        unit: "Nm",
        lines: [0, 1, 2, 3, 4, 5].map((j) => ({
          key: `tau_${j}`,
          label: `J${j + 1}`,
          color: CHART_COLORS[j],
          get: (r: typeof pts[number]) => (r.tau_act_nm && r.tau_act_nm[j] !== undefined ? r.tau_act_nm[j] : null),
        })),
      };
    }
    const pts = rt.filter((r) => r.t_rel_s !== null);
    return {
      points: pts,
      unit: "deg",
      lines: [
        { key: "err", label: "跟踪误差 deg", color: CHART_COLORS[3], get: (r: typeof pts[number]) => r.track_err_deg ?? null },
        { key: "grip", label: "夹爪开度 deg", color: CHART_COLORS[0], get: (r: typeof pts[number]) => r.gripper_deg ?? null },
      ],
    };
  }, [detail, channel]);

  const W = 720;
  const H = 190;
  const PAD_L = 44;
  const PAD_R = 14;
  const PAD_T = 14;
  const PAD_B = 26;

  const { minT, maxT, minY, maxY } = useMemo(() => {
    const pts = seriesData.points;
    if (pts.length === 0) return { minT: -5, maxT: 3, minY: 0, maxY: 1 };
    const ts = pts.map((p) => Number(p.t_rel_s ?? 0));
    let mnT = Math.min(...ts, -0.5);
    let mxT = Math.max(...ts, 0.5);
    if (mxT <= mnT) mxT = mnT + 1;
    const ys: number[] = [];
    seriesData.lines.forEach((ln) => {
      pts.forEach((p) => {
        const v = ln.get(p as any);
        if (typeof v === "number" && Number.isFinite(v)) ys.push(v);
      });
    });
    if (ys.length === 0) return { minT: mnT, maxT: mxT, minY: 0, maxY: 1 };
    let mnY = Math.min(...ys);
    let mxY = Math.max(...ys);
    if (mxY <= mnY) {
      mnY -= 1;
      mxY += 1;
    } else {
      const pad = (mxY - mnY) * 0.08;
      mnY -= pad;
      mxY += pad;
    }
    return { minT: mnT, maxT: mxT, minY: mnY, maxY: mxY };
  }, [seriesData]);

  const xOf = (t: number) => PAD_L + ((t - minT) / (maxT - minT)) * (W - PAD_L - PAD_R);
  const yOf = (y: number) => PAD_T + (1 - (y - minY) / (maxY - minY)) * (H - PAD_T - PAD_B);
  const triggerX = xOf(0);
  const activePt = hoverIdx !== null ? seriesData.points[hoverIdx] : null;

  return (
    <div className="rb-card" style={{ padding: 12, gap: 8 }}>
      <div className="rb-row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 6 }}>
        <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
          {(
            [
              ["tactile", "触觉 ADC"],
              ["joints", "关节误差/夹爪"],
              ["torque", "七轴力矩 Nm"],
              ["latency", "帧龄与延迟 ms"],
            ] as Array<[ChartChannel, string]>
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={`rb-mini-btn ${channel === id ? "rb-btn-primary" : ""}`}
              onClick={() => {
                setChannel(id);
                setHoverIdx(null);
              }}
            >
              {label}
            </button>
          ))}
        </div>
        <span className="rb-muted rb-mono" style={{ fontSize: 11 }}>
          单位: {seriesData.unit} · 红虚线 t=0s 为故障触发时刻
        </span>
      </div>

      {seriesData.points.length === 0 ? (
        <div className="rb-panel-empty" style={{ padding: 18 }}>
          该故障窗口暂无对应通道数值采样（不虚构补全）。
        </div>
      ) : (
        <div style={{ position: "relative", width: "100%", overflow: "hidden" }}>
          <svg
            viewBox={`0 0 ${W} ${H}`}
            style={{ width: "100%", height: 190, display: "block", background: "var(--bg-subtle)", borderRadius: 8 }}
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const relX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * W;
              const tVal = minT + ((relX - PAD_L) / (W - PAD_L - PAD_R)) * (maxT - minT);
              let best = 0;
              let bestDist = Infinity;
              seriesData.points.forEach((p, idx) => {
                const d = Math.abs(Number(p.t_rel_s ?? 0) - tVal);
                if (d < bestDist) {
                  bestDist = d;
                  best = idx;
                }
              });
              setHoverIdx(best);
            }}
            onMouseLeave={() => setHoverIdx(null)}
          >
            {/* Horizontal grid */}
            {[0, 0.5, 1].map((frac) => {
              const y = PAD_T + frac * (H - PAD_T - PAD_B);
              const val = maxY - frac * (maxY - minY);
              return (
                <g key={frac}>
                  <line x1={PAD_L} y1={y} x2={W - PAD_R} y2={y} stroke="var(--border)" strokeDasharray="3 3" strokeWidth={0.8} />
                  <text x={PAD_L - 6} y={y + 3} textAnchor="end" fontSize={9.5} fill="var(--text-muted)">
                    {val.toFixed(1)}
                  </text>
                </g>
              );
            })}
            {/* X labels */}
            <text x={PAD_L} y={H - 8} fontSize={9.5} fill="var(--text-muted)">
              {minT.toFixed(1)}s
            </text>
            <text x={W - PAD_R} y={H - 8} textAnchor="end" fontSize={9.5} fill="var(--text-muted)">
              {maxT.toFixed(1)}s
            </text>
            {/* Trigger marker at t=0 */}
            {triggerX >= PAD_L && triggerX <= W - PAD_R && (
              <g>
                <line x1={triggerX} y1={PAD_T} x2={triggerX} y2={H - PAD_B} stroke="#dc2626" strokeDasharray="4 3" strokeWidth={1.3} />
                <text x={triggerX + 3} y={PAD_T + 10} fontSize={9} fill="#dc2626">
                  触发
                </text>
              </g>
            )}
            {/* Data series */}
            {seriesData.lines.map((ln) => {
              const segs: string[] = [];
              seriesData.points.forEach((p) => {
                const v = ln.get(p as any);
                if (typeof v === "number" && Number.isFinite(v)) {
                  const cmd = segs.length === 0 ? "M" : "L";
                  segs.push(`${cmd}${xOf(Number(p.t_rel_s ?? 0)).toFixed(1)},${yOf(v).toFixed(1)}`);
                }
              });
              if (segs.length < 2) return null;
              return <path key={ln.key} d={segs.join(" ")} fill="none" stroke={ln.color} strokeWidth={1.6} strokeLinejoin="round" />;
            })}
            {activePt && (
              <line
                x1={xOf(Number(activePt.t_rel_s ?? 0))}
                y1={PAD_T}
                x2={xOf(Number(activePt.t_rel_s ?? 0))}
                y2={H - PAD_B}
                stroke="var(--text-muted)"
                strokeWidth={0.9}
              />
            )}
          </svg>
          <div className="rb-row" style={{ gap: 10, flexWrap: "wrap", marginTop: 6, fontSize: 11 }}>
            {seriesData.lines.map((ln) => (
              <span key={ln.key} className="rb-row" style={{ gap: 4 }}>
                <span style={{ width: 8, height: 8, borderRadius: 2, background: ln.color, display: "inline-block" }} />
                <span>{ln.label}</span>
                {activePt && (
                  <strong className="rb-mono">
                    {typeof ln.get(activePt as any) === "number" ? (ln.get(activePt as any) as number).toFixed(2) : "—"}
                  </strong>
                )}
              </span>
            ))}
            {activePt && <span className="rb-muted rb-mono">t={Number(activePt.t_rel_s ?? 0).toFixed(3)}s</span>}
          </div>
        </div>
      )}
    </div>
  );
};

export const RuntimeLogCenter: React.FC<RuntimeLogCenterProps> = ({ client, onConfirm, onOpenMcap }) => {
  const [sessions, setSessions] = useState<LogSessionItem[]>([]);
  const [sessionId, setSessionId] = useState<string>("latest");
  const [subTab, setSubTab] = useState<LogSubTab>("diagnosis");
  const [autoRefresh, setAutoRefresh] = useState<boolean>(false);
  const [includeMcap, setIncludeMcap] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string>("");

  const [policy, setPolicy] = useState<LogRetentionPolicy>(DEFAULT_POLICY);
  const [policyDraft, setPolicyDraft] = useState<LogRetentionPolicy>(DEFAULT_POLICY);
  const [storage, setStorage] = useState<LogStorageStats | null>(null);
  const [previewCounts, setPreviewCounts] = useState<{ sessions_count: number; shards_count: number; safety_files_count: number; total_freed_bytes: number } | null>(null);
  const [cleanupPreview, setCleanupPreview] = useState<LogCleanupPlanResult | null>(null);
  const [selectedSessions, setSelectedSessions] = useState<Record<string, boolean>>({});
  const [busyStorage, setBusyStorage] = useState<boolean>(false);
  const [actionMsg, setActionMsg] = useState<string>("");

  const [analysis, setAnalysis] = useState<LogDiagnosisAnalysis | null>(null);
  const [diagMd, setDiagMd] = useState<string>("");
  const [showRawMd, setShowRawMd] = useState<boolean>(false);

  const [ops, setOps] = useState<LogOperationRecord[]>([]);
  const [opQuery, setOpQuery] = useState<string>("");
  const [opFailedOnly, setOpFailedOnly] = useState<boolean>(false);
  const [traceResult, setTraceResult] = useState<{ query_id: string; events: LogEventRecord[]; incidents: LogIncidentSummary[] } | null>(null);

  const [incidents, setIncidents] = useState<LogIncidentSummary[]>([]);
  const [selectedInc, setSelectedInc] = useState<string>("");
  const [incDetail, setIncDetail] = useState<LogIncidentDetailResponse | null>(null);

  const [events, setEvents] = useState<LogEventRecord[]>([]);
  const [evTotal, setEvTotal] = useState<number>(0);
  const [evLevel, setEvLevel] = useState<string>("");
  const [evSub, setEvSub] = useState<string>("");
  const [evQuery, setEvQuery] = useState<string>("");
  const [expandedEv, setExpandedEv] = useState<number | null>(null);

  const confirmAction = useCallback(
    async (options: ConfirmDialogOptions): Promise<boolean> => {
      if (onConfirm) return onConfirm(options);
      return window.confirm(`${options.title}\n${options.description}`);
    },
    [onConfirm],
  );

  const refreshRetention = useCallback(async () => {
    try {
      const r = await client.getLogRetention();
      setPolicy(r.policy);
      setPolicyDraft(r.policy);
      setStorage(r.storage);
      setPreviewCounts(r.preview);
    } catch {
      // keep existing UI state gracefully when offline
    }
  }, [client]);

  const loadAll = useCallback(
    async (refresh = false) => {
      setLoading(true);
      setErrorMsg("");
      try {
        const sRes = await client.listLogSessions(50);
        setSessions(sRes.sessions || []);
      } catch {
        setErrorMsg("当前离线或未连接到本机 Gateway");
        setLoading(false);
        return;
      }
      await refreshRetention();
      try {
        const dRes = await client.getLogDiagnosis(sessionId, refresh);
        setAnalysis(dRes.analysis);
        setDiagMd(dRes.markdown || "");
        setIncidents(dRes.analysis?.incidents || []);
      } catch {
        setAnalysis(null);
      }
      try {
        const oRes = await client.queryLogOperations({
          session: sessionId,
          q: opQuery,
          failed_only: opFailedOnly,
          limit: 80,
        });
        setOps(oRes.operations || []);
      } catch {
        setOps([]);
      }
      try {
        const eRes = await client.queryLogEvents({
          session: sessionId,
          level: evLevel,
          subsystem: evSub,
          q: evQuery,
          include_normal_428: false,
          limit: 80,
        });
        setEvents(eRes.events || []);
        setEvTotal(eRes.total || 0);
      } catch {
        setEvents([]);
      }
      setLoading(false);
    },
    [client, sessionId, opQuery, opFailedOnly, evLevel, evSub, evQuery, refreshRetention],
  );

  useEffect(() => {
    void loadAll(false);
  }, [loadAll]);

  useEffect(() => {
    if (!autoRefresh) return;
    const t = window.setInterval(() => void loadAll(false), 3000);
    return () => window.clearInterval(t);
  }, [autoRefresh, loadAll]);

  const handleTrace = async (id: string) => {
    if (!id) return;
    try {
      const res = await client.traceLogOperation(id, sessionId);
      setTraceResult({ query_id: res.query_id, events: res.events || [], incidents: res.incidents || [] });
    } catch {
      setTraceResult(null);
    }
  };

  const handleSelectIncident = async (incId: string) => {
    setSelectedInc(incId);
    try {
      const det = await client.getLogIncidentDetail(incId, sessionId, 420);
      setIncDetail(det);
    } catch {
      setIncDetail(null);
    }
  };

  const handleSavePolicy = async (reset = false) => {
    setBusyStorage(true);
    setActionMsg("");
    try {
      const res = await client.updateLogRetention(reset ? { reset: true } : policyDraft);
      setPolicy(res.policy);
      setPolicyDraft(res.policy);
      setStorage(res.storage);
      setPreviewCounts(res.preview);
      setCleanupPreview(null);
      setActionMsg(reset ? "已恢复默认保留策略" : "已保存并应用保留策略");
    } catch (err) {
      setActionMsg(`保存失败：${err instanceof Error ? err.message : "请检查本机连接"}`);
    } finally {
      setBusyStorage(false);
    }
  };

  const handlePreviewCleanup = async () => {
    setBusyStorage(true);
    setActionMsg("");
    try {
      const res = await client.runLogCleanup({
        dry_run: true,
        max_age_days: policyDraft.max_age_days,
        keep_sessions: policyDraft.keep_sessions,
        max_total_mb: policyDraft.max_total_mb,
        include_legacy_timestamped: policyDraft.include_legacy_timestamped,
        clean_safety_events: policyDraft.clean_safety_events,
        active_session_cap_ratio: policyDraft.active_session_cap_ratio,
      });
      setCleanupPreview(res.result);
      setStorage(res.storage);
      setSessions(res.sessions || sessions);
      const nTotal = res.result.sessions_to_delete.length + res.result.active_shards_to_delete.length + res.result.safety_files_to_delete.length;
      if (nTotal === 0) {
        setActionMsg("当前日志已符合保留策略，暂无需要清理的内容");
      }
    } catch (err) {
      setActionMsg(`预览失败：${err instanceof Error ? err.message : "请检查本机连接"}`);
    } finally {
      setBusyStorage(false);
    }
  };

  const handleRunPolicyCleanup = async (useDraft = false) => {
    setBusyStorage(true);
    setActionMsg("");
    try {
      const params = useDraft
        ? {
            max_age_days: policyDraft.max_age_days,
            keep_sessions: policyDraft.keep_sessions,
            max_total_mb: policyDraft.max_total_mb,
            include_legacy_timestamped: policyDraft.include_legacy_timestamped,
            clean_safety_events: policyDraft.clean_safety_events,
            active_session_cap_ratio: policyDraft.active_session_cap_ratio,
          }
        : {};
      const dryRes = await client.runLogCleanup({ ...params, dry_run: true });
      const plan = dryRes.result;
      setCleanupPreview(plan);
      const nSess = plan.sessions_to_delete.length;
      const nSh = plan.active_shards_to_delete.length;
      const nSe = plan.safety_files_to_delete.length;
      if (nSess === 0 && nSh === 0 && nSe === 0) {
        setActionMsg("当前日志已符合保留策略，无需清理");
        return;
      }
      const ok = await confirmAction({
        title: "按策略清理运行日志",
        description: `预计清理 ${nSess} 个历史会话、${nSh} 个活跃旧分片、${nSe} 个安全事件文件，可释放约 ${fmtBytes(plan.total_freed_bytes)}。活跃会话、星标固定会话、手工归档目录、errors.log 及 incidents/ 均受保护。`,
        badge: "LOG CLEANUP",
        tone: "warning",
        confirmLabel: "确认清理",
        cancelLabel: "取消",
      });
      if (!ok) return;
      const runRes = await client.runLogCleanup({ ...params, dry_run: false });
      setStorage(runRes.storage);
      setSessions(runRes.sessions || []);
      setCleanupPreview(null);
      setSelectedSessions({});
      const removedSet = new Set(runRes.result.removed_sessions || []);
      if (sessionId !== "latest" && removedSet.has(sessionId)) {
        setSessionId("latest");
      }
      setActionMsg(
        `清理完成：会话 ${runRes.result.removed_sessions?.length ?? 0} 个，分片 ${runRes.result.removed_shards?.length ?? 0} 个，安全事件 ${runRes.result.removed_safety_files?.length ?? 0} 个，共释放 ${fmtBytes(runRes.result.freed_bytes ?? 0)}`,
      );
      await refreshRetention();
    } catch (err) {
      setActionMsg(`清理失败：${err instanceof Error ? err.message : "请检查本机连接"}`);
    } finally {
      setBusyStorage(false);
    }
  };

  const handleDeleteSessions = async (ids: string[], allClosed = false) => {
    const label = allClosed ? "全部已结束且未固定的会话" : `${ids.length} 个选中会话`;
    const ok = await confirmAction({
      title: allClosed ? "清空全部已结束会话" : "删除选中日志会话",
      description: `即将永久删除 ${label}。当前运行中会话、星标固定会话与手工归档目录将被自动跳过。`,
      badge: "DELETE LOGS",
      tone: "danger",
      confirmLabel: "确认删除",
      cancelLabel: "取消",
    });
    if (!ok) return;
    setBusyStorage(true);
    setActionMsg("");
    try {
      const res = await client.deleteLogSessionsBatch({ session_ids: ids, delete_all_closed: allClosed });
      setStorage(res.storage);
      setSessions(res.sessions || []);
      setSelectedSessions({});
      setCleanupPreview(null);
      if (sessionId !== "latest" && res.deleted.includes(sessionId)) {
        setSessionId("latest");
      }
      const skipNote = res.skipped.length > 0 ? `，跳过 ${res.skipped.length} 个受保护会话` : "";
      setActionMsg(`已删除 ${res.deleted.length} 个会话，释放 ${fmtBytes(res.freed_bytes)}${skipNote}`);
      await refreshRetention();
    } catch (err) {
      setActionMsg(`删除失败：${err instanceof Error ? err.message : "请检查本机连接"}`);
    } finally {
      setBusyStorage(false);
    }
  };

  const handleTogglePin = async (item: LogSessionItem) => {
    setBusyStorage(true);
    setActionMsg("");
    try {
      const next = !item.pinned;
      const res = await client.pinLogSession(item.session_id, next);
      setStorage(res.storage);
      setSessions(res.sessions || []);
      setActionMsg(next ? `已星标固定 ${item.session_id}` : `已取消固定 ${item.session_id}`);
      await refreshRetention();
    } catch (err) {
      setActionMsg(`操作失败：${err instanceof Error ? err.message : "请检查本机连接"}`);
    } finally {
      setBusyStorage(false);
    }
  };

  const deletableSessionIds = useMemo(
    () => sessions.filter((s) => s.deletable).map((s) => s.session_id),
    [sessions],
  );
  const checkedIds = useMemo(
    () => deletableSessionIds.filter((id) => selectedSessions[id]),
    [deletableSessionIds, selectedSessions],
  );
  const allDeletableChecked = deletableSessionIds.length > 0 && checkedIds.length === deletableSessionIds.length;
  const usagePct = storage ? Math.min(100, Math.max(0, storage.usage_pct || 0)) : 0;

  const st = analysis?.stats;
  const pf = analysis?.performance;
  const ov = analysis?.overview;

  return (
    <div className="rb-stack" style={{ gap: 12 }}>
      {/* Top toolbar */}
      <div className="rb-card" style={{ padding: 12 }}>
        <div className="rb-row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
          <div className="rb-row" style={{ gap: 8, flexWrap: "wrap", minWidth: 0 }}>
            <select
              className="rb-select"
              value={sessionId}
              onChange={(e) => {
                setSessionId(e.target.value);
                setSelectedInc("");
                setIncDetail(null);
                setTraceResult(null);
              }}
              style={{ maxWidth: 320 }}
            >
              <option value="latest">最新会话 (latest)</option>
              {sessions.map((s) => (
                <option key={s.session_id} value={s.session_id}>
                  {s.session_id} · {s.backend || "-"} · {s.unclean_shutdown ? "异常退出" : s.clean_shutdown ? "正常" : "进行中"} · 告警/错 {s.error_lines}
                </option>
              ))}
            </select>
            <button type="button" className="rb-mini-btn" onClick={() => void loadAll(true)} disabled={loading}>
              <RefreshCw size={12} />
              {loading ? "分析中…" : "刷新诊断"}
            </button>
            <label className="rb-row" style={{ gap: 4, fontSize: 11.5, cursor: "pointer" }}>
              <input type="checkbox" checked={autoRefresh} onChange={(e) => setAutoRefresh(e.target.checked)} />
              <span className="rb-muted">每 3s 自动刷新</span>
            </label>
          </div>
          <div className="rb-row" style={{ gap: 8, flexWrap: "wrap" }}>
            <label className="rb-row" style={{ gap: 4, fontSize: 11.5, cursor: "pointer" }}>
              <input type="checkbox" checked={includeMcap} onChange={(e) => setIncludeMcap(e.target.checked)} />
              <span className="rb-muted">附带 MCAP</span>
            </label>
            <a
              href={client.logExportUrl(sessionId, includeMcap)}
              download
              className="rb-mini-btn rb-btn-primary"
              style={{ textDecoration: "none" }}
            >
              <Download size={12} />
              导出脱敏诊断包
            </a>
          </div>
        </div>
        {errorMsg && (
          <div className="rb-muted" style={{ fontSize: 12, marginTop: 8 }}>
            {errorMsg}
          </div>
        )}
        {/* Compact storage & scheduled cleanup strip */}
        <div
          className="rb-row"
          style={{
            marginTop: 8,
            paddingTop: 8,
            borderTop: "1px solid var(--border)",
            justifyContent: "space-between",
            flexWrap: "wrap",
            gap: 8,
            fontSize: 11.5,
          }}
        >
          <div className="rb-row" style={{ gap: 8, flexWrap: "wrap", minWidth: 0 }}>
            <span className="rb-row" style={{ gap: 4 }}>
              <HardDrive size={13} className="rb-text-accent" />
              <strong className="rb-mono">{fmtBytes(storage?.total_bytes ?? 0)}</strong>
              <span className="rb-muted rb-mono">
                / {(storage?.quota_bytes ?? 0) > 0 ? fmtBytes(storage?.quota_bytes ?? 0) : "不限"}
              </span>
            </span>
            <div style={{ width: 72, height: 6, borderRadius: 99, background: "var(--bg-subtle)", overflow: "hidden", border: "1px solid var(--border)" }}>
              <div
                style={{
                  width: `${usagePct}%`,
                  height: "100%",
                  background: usagePct >= 85 ? "var(--danger)" : usagePct >= 60 ? "#d97706" : "var(--accent, #2563eb)",
                }}
              />
            </div>
            <span className="rb-pill">{fmtPolicySummary(policy)}</span>
            {storage?.last_sweep?.iso && (
              <span className="rb-muted rb-mono" style={{ fontSize: 11 }}>
                上次巡检 {storage.last_sweep.iso.slice(5, 16)} · 释放 {fmtBytes(storage.last_sweep.freed_bytes ?? 0)}
              </span>
            )}
            {(previewCounts?.sessions_count ?? 0) + (previewCounts?.shards_count ?? 0) + (previewCounts?.safety_files_count ?? 0) > 0 && (
              <span className="rb-pill rb-pill-warn">
                待清理 {(previewCounts?.sessions_count ?? 0) + (previewCounts?.shards_count ?? 0) + (previewCounts?.safety_files_count ?? 0)} 项
              </span>
            )}
          </div>
          <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
            <button type="button" className="rb-mini-btn" onClick={() => setSubTab("storage")}>
              <Settings2 size={12} />
              策略管理
            </button>
            <button type="button" className="rb-mini-btn" onClick={() => void handleRunPolicyCleanup(false)} disabled={busyStorage}>
              <Trash2 size={12} />
              按策略清理
            </button>
          </div>
        </div>
        {actionMsg && (
          <div className="rb-muted" style={{ fontSize: 11.5, marginTop: 6 }}>
            {actionMsg}
          </div>
        )}
      </div>

      {/* KPI cards */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(135px, 1fr))", gap: 8 }}>
        <div className="rb-card" style={{ padding: "10px 12px", gap: 2 }}>
          <span className="rb-muted" style={{ fontSize: 11 }}>错误数</span>
          <strong className="rb-mono" style={{ fontSize: 18, color: (st?.error_count ?? 0) > 0 ? "var(--danger)" : "var(--text)" }}>
            {st?.error_count ?? 0}
          </strong>
        </div>
        <div className="rb-card" style={{ padding: "10px 12px", gap: 2 }}>
          <span className="rb-muted" style={{ fontSize: 11 }}>有效告警 (已过滤 428)</span>
          <strong className="rb-mono" style={{ fontSize: 18 }}>{st?.warning_count ?? 0}</strong>
          <span className="rb-muted rb-mono" style={{ fontSize: 10 }}>正常 428: {ov?.normal_428_filtered ?? 0}</span>
        </div>
        <div className="rb-card" style={{ padding: "10px 12px", gap: 2 }}>
          <span className="rb-muted" style={{ fontSize: 11 }}>故障现场</span>
          <strong className="rb-mono" style={{ fontSize: 18 }}>{st?.incident_count ?? 0}</strong>
        </div>
        <div className="rb-card" style={{ padding: "10px 12px", gap: 2 }}>
          <span className="rb-muted" style={{ fontSize: 11 }}>RT P99 / 慢接口</span>
          <strong className="rb-mono" style={{ fontSize: 18 }}>
            {pf?.rt_p99_max_ms != null ? `${pf.rt_p99_max_ms}ms` : "—"}
          </strong>
          <span className="rb-muted rb-mono" style={{ fontSize: 10 }}>慢请求 &gt;500ms: {st?.slow_request_count ?? 0}</span>
        </div>
        <div className="rb-card" style={{ padding: "10px 12px", gap: 2 }}>
          <span className="rb-muted" style={{ fontSize: 11 }}>操作成功率</span>
          <strong className="rb-mono" style={{ fontSize: 18 }}>
            {st?.operation_success_rate_pct != null ? `${st.operation_success_rate_pct}%` : "—"}
          </strong>
          <span className="rb-muted rb-mono" style={{ fontSize: 10 }}>总计 {st?.total_operations ?? 0}</span>
        </div>
      </div>

      {/* Section tabs */}
      <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
        {(
          [
            ["diagnosis", "智能诊断", <FileText size={13} key="i" />],
            ["operations", "操作追踪", <GitBranch size={13} key="i" />],
            ["incidents", `故障现场与趋势 (${incidents.length})`, <ShieldAlert size={13} key="i" />],
            ["events", `原始事件 (${evTotal})`, <Activity size={13} key="i" />],
            ["storage", `存储与清理 (${storage?.session_count ?? sessions.length})`, <HardDrive size={13} key="i" />],
          ] as Array<[LogSubTab, string, React.ReactNode]>
        ).map(([id, label, icon]) => (
          <button
            key={id}
            type="button"
            className={`rb-chip ${subTab === id ? "active" : ""}`}
            onClick={() => setSubTab(id)}
          >
            {icon}
            {label}
          </button>
        ))}
      </div>

      {/* Sub-view 1: Diagnosis */}
      {subTab === "diagnosis" && (
        <div className="rb-stack" style={{ gap: 10 }}>
          {!analysis ? (
            <div className="rb-panel-empty">暂无诊断报告数据。</div>
          ) : (
            <>
              <div className="rb-card" style={{ padding: 12, gap: 8 }}>
                <div className="rb-row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 6 }}>
                  <span className="rb-card-title">
                    {analysis.fault_summary.length > 0 ? <AlertTriangle size={14} /> : <CheckCircle2 size={14} />}
                    故障摘要 ({analysis.fault_summary.length})
                  </span>
                  <button type="button" className="rb-mini-btn" onClick={() => setShowRawMd((v) => !v)}>
                    {showRawMd ? "隐藏 diagnosis.md" : "查看 diagnosis.md"}
                  </button>
                </div>
                {analysis.fault_summary.length === 0 ? (
                  <span className="rb-muted" style={{ fontSize: 12 }}>当前会话未捕获有效告警或故障。</span>
                ) : (
                  <div className="rb-table-wrap">
                    <table className="rb-table">
                      <thead>
                        <tr>
                          <th>级别</th>
                          <th>原因码</th>
                          <th>次数</th>
                          <th>摘要 / 排查建议</th>
                        </tr>
                      </thead>
                      <tbody>
                        {analysis.fault_summary.slice(0, 12).map((f) => (
                          <tr key={`${f.level}-${f.reason_code}`}>
                            <td><span className={levelBadgeClass(f.level)}>{f.level}</span></td>
                            <td className="rb-mono" style={{ fontSize: 11 }}>{f.reason_code}</td>
                            <td className="rb-mono">{f.count}</td>
                            <td style={{ fontSize: 11.5 }}>
                              <div>{f.sample_summary}</div>
                              {f.advice && <div className="rb-muted" style={{ marginTop: 2 }}>建议：{f.advice}</div>}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="rb-card" style={{ padding: 12, gap: 6 }}>
                <span className="rb-card-title">已确认事实与建议检查项</span>
                {analysis.advice.confirmed_facts.map((t, i) => (
                  <div key={`f-${i}`} style={{ fontSize: 12 }}>• {t}</div>
                ))}
                {analysis.advice.missing_evidence.length > 0 && (
                  <div className="rb-muted" style={{ fontSize: 11.5, marginTop: 4 }}>
                    缺失证据：{analysis.advice.missing_evidence.join("；")}
                  </div>
                )}
                {analysis.advice.next_checks.length > 0 && (
                  <div style={{ marginTop: 4, fontSize: 12 }}>
                    <strong>建议检查：</strong>
                    {analysis.advice.next_checks.map((x, i) => (
                      <div key={`c-${i}`} style={{ fontSize: 11.5 }}>- {x}</div>
                    ))}
                  </div>
                )}
              </div>

              {showRawMd && (
                <pre className="rb-run-log rb-mono" style={{ maxHeight: 360, whiteSpace: "pre-wrap", fontSize: 11 }}>
                  {diagMd}
                </pre>
              )}
            </>
          )}
        </div>
      )}

      {/* Sub-view 2: Operations & Trace */}
      {subTab === "operations" && (
        <div className="rb-stack" style={{ gap: 10 }}>
          <div className="rb-row" style={{ gap: 8, flexWrap: "wrap" }}>
            <input
              className="rb-input"
              placeholder="搜索 OP-xxxx / 路径 / 原因码"
              value={opQuery}
              onChange={(e) => setOpQuery(e.target.value)}
              style={{ maxWidth: 260 }}
            />
            <label className="rb-row" style={{ gap: 4, fontSize: 12, cursor: "pointer" }}>
              <input type="checkbox" checked={opFailedOnly} onChange={(e) => setOpFailedOnly(e.target.checked)} />
              <span>仅看失败/拒绝</span>
            </label>
          </div>
          <div className="rb-card" style={{ padding: 0, overflow: "hidden" }}>
            <div className="rb-table-wrap">
              <table className="rb-table">
                <thead>
                  <tr>
                    <th>操作编号</th>
                    <th>时间</th>
                    <th>状态</th>
                    <th>动作</th>
                    <th>原因码</th>
                    <th>耗时</th>
                    <th style={{ textAlign: "right" }}>链路</th>
                  </tr>
                </thead>
                <tbody>
                  {ops.length === 0 ? (
                    <tr><td colSpan={7} className="rb-muted" style={{ textAlign: "center", padding: 16 }}>暂无操作记录</td></tr>
                  ) : (
                    ops.slice(0, 80).map((op, i) => (
                      <tr key={`${op.op_id}-${i}`}>
                        <td className="rb-mono" style={{ fontSize: 11 }}>{op.op_id}</td>
                        <td className="rb-mono rb-muted" style={{ fontSize: 11 }}>{(op.iso || "").slice(-12)}</td>
                        <td><span className={statusBadgeClass(op.status)}>{op.status}</span></td>
                        <td className="rb-mono" style={{ fontSize: 11 }}>{op.action}</td>
                        <td className="rb-mono" style={{ fontSize: 11 }}>{op.reason_code || "—"}</td>
                        <td className="rb-mono" style={{ fontSize: 11 }}>{op.duration_ms != null ? `${op.duration_ms}ms` : "—"}</td>
                        <td style={{ textAlign: "right" }}>
                          <button
                            type="button"
                            className="rb-mini-btn"
                            onClick={() => void handleTrace(op.trace_id || op.op_id)}
                          >
                            追踪
                          </button>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {traceResult && (
            <div className="rb-card" style={{ padding: 12, gap: 6 }}>
              <div className="rb-row" style={{ justifyContent: "space-between" }}>
                <span className="rb-card-title rb-mono" style={{ fontSize: 12 }}>
                  全链路时间轴 · {traceResult.query_id} ({traceResult.events.length} 事件)
                </span>
                <button type="button" className="rb-mini-btn" onClick={() => setTraceResult(null)}>关闭</button>
              </div>
              <div className="rb-run-log rb-mono" style={{ maxHeight: 240, fontSize: 11 }}>
                {traceResult.events.map((e, i) => (
                  <div key={i} style={{ padding: "2px 0", borderBottom: "1px solid var(--border)" }}>
                    {e.iso} | {e.level} | {e.subsystem} | [{e.event}] {e.summary}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Sub-view 3: Incidents & Trends */}
      {subTab === "incidents" && (
        <div className="rb-stack" style={{ gap: 10 }}>
          {incidents.length === 0 ? (
            <div className="rb-panel-empty">当前会话未捕获故障现场（incidents/）。发生急停、看门狗、标定失败、接触丢失或滑落时将自动保存前 5s / 后 3s 数值窗口。</div>
          ) : (
            <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
              {incidents.map((inc) => (
                <button
                  key={inc.incident_id}
                  type="button"
                  className={`rb-mini-btn ${selectedInc === inc.incident_id ? "rb-btn-primary" : ""}`}
                  onClick={() => void handleSelectIncident(inc.incident_id)}
                >
                  {inc.incident_id} · {inc.primary_reason}
                  {inc.coalesced_count > 1 ? ` (×${inc.coalesced_count})` : ""}
                  {inc.incomplete ? " [不完整]" : ""}
                </button>
              ))}
            </div>
          )}
          {incDetail && (
            <>
              <div className="rb-card" style={{ padding: 12, gap: 6 }}>
                <div className="rb-row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 6 }}>
                  <span className="rb-card-title rb-mono" style={{ fontSize: 12 }}>
                    {incDetail.summary.incident_id} · {incDetail.summary.primary_reason}
                  </span>
                  <span className={levelBadgeClass(incDetail.summary.severity)}>{incDetail.summary.severity}</span>
                </div>
                <div className="rb-muted" style={{ fontSize: 11.5 }}>
                  触发时间：{incDetail.summary.first_trigger_iso} · 合并触发：{incDetail.summary.coalesced_count} 次 · 采样：{incDetail.summary.total_samples} 条
                  {incDetail.summary.incomplete && ` · ⚠ ${incDetail.summary.missing_range_note || "窗口不完整"}`}
                </div>
              </div>
              <IncidentTrendChart detail={incDetail} />
            </>
          )}
          {/* Linked artifacts */}
          {(analysis?.artifacts?.length ?? 0) > 0 && (
            <div className="rb-card" style={{ padding: 12, gap: 6 }}>
              <span className="rb-card-title">关联记录索引 ({analysis?.artifacts.length})</span>
              <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
                {analysis?.artifacts.slice(0, 20).map((a) => (
                  a.kind === "mcap" && onOpenMcap ? (
                    <button key={a.artifact_id} type="button" className="rb-mini-btn" onClick={() => onOpenMcap(a.name)}>
                      回放 MCAP: {a.name}
                    </button>
                  ) : a.kind === "tcp_pivot_csv" || a.kind === "safety_event" ? (
                    <a
                      key={a.artifact_id}
                      href={client.logArtifactUrl(sessionId, a.artifact_id)}
                      download={a.name}
                      className="rb-mini-btn"
                      style={{ textDecoration: "none" }}
                    >
                      {a.kind === "tcp_pivot_csv" ? "TCP CSV" : "安全事件"}: {a.name} ({fmtBytes(a.size_bytes || 0)})
                    </a>
                  ) : null
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Sub-view 4: Raw events */}
      {subTab === "events" && (
        <div className="rb-stack" style={{ gap: 8 }}>
          <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
            <select className="rb-select" value={evLevel} onChange={(e) => setEvLevel(e.target.value)} style={{ maxWidth: 130 }}>
              <option value="">全部级别</option>
              <option value="CRITICAL">CRITICAL</option>
              <option value="ERROR">ERROR</option>
              <option value="WARNING">WARNING</option>
              <option value="INFO">INFO</option>
            </select>
            <input
              className="rb-input"
              placeholder="子系统 (如 rt_daemon)"
              value={evSub}
              onChange={(e) => setEvSub(e.target.value)}
              style={{ maxWidth: 170 }}
            />
            <input
              className="rb-input"
              placeholder="关键词 / OP-xxxx / reason_code"
              value={evQuery}
              onChange={(e) => setEvQuery(e.target.value)}
              style={{ maxWidth: 220 }}
            />
            <button type="button" className="rb-mini-btn" onClick={() => void loadAll(false)}>
              <Search size={12} />
              查询
            </button>
          </div>
          <div className="rb-card" style={{ padding: 0, overflow: "hidden" }}>
            <div className="rb-table-wrap">
              <table className="rb-table">
                <thead>
                  <tr>
                    <th>时间</th>
                    <th>级别</th>
                    <th>子系统</th>
                    <th>事件</th>
                    <th>摘要</th>
                  </tr>
                </thead>
                <tbody>
                  {events.length === 0 ? (
                    <tr><td colSpan={5} className="rb-muted" style={{ textAlign: "center", padding: 16 }}>无匹配事件</td></tr>
                  ) : (
                    events.map((ev, i) => (
                      <React.Fragment key={i}>
                        <tr
                          style={{ cursor: "pointer" }}
                          onClick={() => setExpandedEv(expandedEv === i ? null : i)}
                        >
                          <td className="rb-mono rb-muted" style={{ fontSize: 11, whiteSpace: "nowrap" }}>{(ev.iso || "").slice(-12)}</td>
                          <td><span className={levelBadgeClass(ev.level)}>{ev.level}</span></td>
                          <td className="rb-mono" style={{ fontSize: 11 }}>{ev.subsystem}</td>
                          <td className="rb-mono" style={{ fontSize: 11 }}>{ev.event}</td>
                          <td style={{ fontSize: 11.5 }}>{ev.summary}</td>
                        </tr>
                        {expandedEv === i && (
                          <tr>
                            <td colSpan={5} style={{ background: "var(--bg-subtle)" }}>
                              <pre className="rb-mono" style={{ margin: 0, fontSize: 10.5, whiteSpace: "pre-wrap", wordBreak: "break-all" }}>
                                {JSON.stringify(ev, null, 2)}
                              </pre>
                            </td>
                          </tr>
                        )}
                      </React.Fragment>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Sub-view 5: Storage, Retention Policy & Manual Cleanup */}
      {subTab === "storage" && (
        <div className="rb-stack" style={{ gap: 10 }}>
          <div className="rb-card" style={{ padding: 12, gap: 10 }}>
            <div className="rb-row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
              <span className="rb-card-title">
                <Settings2 size={14} />
                自动定时清理与覆盖策略
              </span>
              <label className="rb-row" style={{ gap: 6, fontSize: 12, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={policyDraft.enabled}
                  onChange={(e) => setPolicyDraft((p) => ({ ...p, enabled: e.target.checked }))}
                />
                <span>启用后台定时清理</span>
              </label>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: 8 }}>
              <label className="rb-stack" style={{ gap: 3, fontSize: 11.5 }}>
                <span className="rb-muted">保留天数 (0=不限)</span>
                <input
                  className="rb-input"
                  type="number"
                  min={0}
                  max={3650}
                  value={policyDraft.max_age_days}
                  onChange={(e) => setPolicyDraft((p) => ({ ...p, max_age_days: Math.max(0, Number(e.target.value) || 0) }))}
                />
              </label>
              <label className="rb-stack" style={{ gap: 3, fontSize: 11.5 }}>
                <span className="rb-muted">最多会话数 (0=不限)</span>
                <input
                  className="rb-input"
                  type="number"
                  min={0}
                  max={500}
                  value={policyDraft.keep_sessions}
                  onChange={(e) => setPolicyDraft((p) => ({ ...p, keep_sessions: Math.max(0, Number(e.target.value) || 0) }))}
                />
              </label>
              <label className="rb-stack" style={{ gap: 3, fontSize: 11.5 }}>
                <span className="rb-muted">总容量上限 MB (0=不限)</span>
                <input
                  className="rb-input"
                  type="number"
                  min={0}
                  max={1048576}
                  value={policyDraft.max_total_mb}
                  onChange={(e) => setPolicyDraft((p) => ({ ...p, max_total_mb: Math.max(0, Number(e.target.value) || 0) }))}
                />
              </label>
              <label className="rb-stack" style={{ gap: 3, fontSize: 11.5 }}>
                <span className="rb-muted">后台巡检周期 (分钟)</span>
                <input
                  className="rb-input"
                  type="number"
                  min={5}
                  max={1440}
                  value={policyDraft.check_interval_minutes}
                  onChange={(e) => setPolicyDraft((p) => ({ ...p, check_interval_minutes: Math.max(5, Number(e.target.value) || 30) }))}
                />
              </label>
              <label className="rb-stack" style={{ gap: 3, fontSize: 11.5 }}>
                <span className="rb-muted">单会话回收阈值 (%)</span>
                <input
                  className="rb-input"
                  type="number"
                  min={20}
                  max={95}
                  value={Math.round((policyDraft.active_session_cap_ratio || 0.6) * 100)}
                  onChange={(e) => {
                    const pct = Math.max(20, Math.min(95, Number(e.target.value) || 60));
                    setPolicyDraft((p) => ({ ...p, active_session_cap_ratio: Number((pct / 100).toFixed(2)) }));
                  }}
                />
              </label>
            </div>

            <div className="rb-row" style={{ gap: 14, flexWrap: "wrap", fontSize: 12 }}>
              <label className="rb-row" style={{ gap: 5, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={policyDraft.include_legacy_timestamped}
                  onChange={(e) => setPolicyDraft((p) => ({ ...p, include_legacy_timestamped: e.target.checked }))}
                />
                <span>纳入历史时间戳会话</span>
              </label>
              <label className="rb-row" style={{ gap: 5, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={policyDraft.clean_safety_events}
                  onChange={(e) => setPolicyDraft((p) => ({ ...p, clean_safety_events: e.target.checked }))}
                />
                <span>联动清理过期 safety_events ({fmtBytes(storage?.safety_events_bytes ?? 0)})</span>
              </label>
            </div>

            <div className="rb-muted" style={{ fontSize: 11.5 }}>
              始终保护：当前活跃会话、星标固定会话、手工归档目录、独立 .mcap 录像、errors.log 与故障现场 incidents/。
              {storage ? ` 当前分布：托管 ${fmtBytes(storage.managed_bytes)} · 历史 ${fmtBytes(storage.legacy_bytes)} · 手工归档 ${fmtBytes(storage.manual_archive_bytes)} · 磁盘可用 ${fmtBytes(storage.disk_free_bytes)}` : ""}
            </div>

            <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
              <button type="button" className="rb-mini-btn rb-btn-primary" onClick={() => void handleSavePolicy(false)} disabled={busyStorage}>
                保存策略
              </button>
              <button type="button" className="rb-mini-btn" onClick={() => void handleSavePolicy(true)} disabled={busyStorage}>
                恢复默认
              </button>
              <button type="button" className="rb-mini-btn" onClick={() => void handlePreviewCleanup()} disabled={busyStorage}>
                预览清理
              </button>
              <button type="button" className="rb-mini-btn" onClick={() => void handleRunPolicyCleanup(true)} disabled={busyStorage}>
                立即清理
              </button>
              <button
                type="button"
                className="rb-mini-btn"
                style={{ color: "var(--danger)" }}
                onClick={() => void handleDeleteSessions([], true)}
                disabled={busyStorage || deletableSessionIds.length === 0}
              >
                清空已结束
              </button>
            </div>

            {cleanupPreview && (
              <div style={{ padding: 10, borderRadius: 8, background: "var(--bg-subtle)", border: "1px solid var(--border)", fontSize: 11.5 }}>
                <div className="rb-row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 6 }}>
                  <strong>
                    清理预览：会话 {cleanupPreview.sessions_to_delete.length} 个 · 活跃旧分片 {cleanupPreview.active_shards_to_delete.length} 个 · 安全事件 {cleanupPreview.safety_files_to_delete.length} 个 · 可释放 {fmtBytes(cleanupPreview.total_freed_bytes)}
                  </strong>
                  <div className="rb-row" style={{ gap: 6 }}>
                    {cleanupPreview.sessions_to_delete.length + cleanupPreview.active_shards_to_delete.length + cleanupPreview.safety_files_to_delete.length > 0 && (
                      <button type="button" className="rb-mini-btn rb-btn-primary" onClick={() => void handleRunPolicyCleanup(true)} disabled={busyStorage}>
                        执行清理
                      </button>
                    )}
                    <button type="button" className="rb-mini-btn" onClick={() => setCleanupPreview(null)}>关闭</button>
                  </div>
                </div>
                {cleanupPreview.sessions_to_delete.length > 0 && (
                  <div className="rb-mono" style={{ marginTop: 6, maxHeight: 140, overflow: "auto" }}>
                    {cleanupPreview.sessions_to_delete.slice(0, 30).map((it) => (
                      <div key={it.session_id}>
                        - {it.session_id} · {fmtBytes(it.size_bytes)} · {it.reason}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="rb-card" style={{ padding: 0, overflow: "hidden" }}>
            <div className="rb-row" style={{ padding: "10px 12px", justifyContent: "space-between", flexWrap: "wrap", gap: 6, borderBottom: "1px solid var(--border)" }}>
              <span className="rb-card-title">会话列表 ({sessions.length})</span>
              <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="rb-mini-btn"
                  disabled={deletableSessionIds.length === 0}
                  onClick={() => {
                    if (allDeletableChecked) {
                      setSelectedSessions({});
                    } else {
                      const next: Record<string, boolean> = {};
                      deletableSessionIds.forEach((id) => { next[id] = true; });
                      setSelectedSessions(next);
                    }
                  }}
                >
                  {allDeletableChecked ? "取消全选" : "全选可删"}
                </button>
                <button
                  type="button"
                  className="rb-mini-btn"
                  style={{ color: checkedIds.length > 0 ? "var(--danger)" : undefined }}
                  disabled={busyStorage || checkedIds.length === 0}
                  onClick={() => void handleDeleteSessions(checkedIds, false)}
                >
                  <Trash2 size={12} />
                  删除 ({checkedIds.length})
                </button>
              </div>
            </div>
            <div className="rb-table-wrap">
              <table className="rb-table">
                <thead>
                  <tr>
                    <th style={{ width: 32 }} />
                    <th>会话 ID / 状态</th>
                    <th>时间 / 年龄</th>
                    <th>大小</th>
                    <th>错误/故障</th>
                    <th style={{ textAlign: "right" }}>操作</th>
                  </tr>
                </thead>
                <tbody>
                  {sessions.length === 0 ? (
                    <tr><td colSpan={6} className="rb-muted" style={{ textAlign: "center", padding: 16 }}>暂无日志会话</td></tr>
                  ) : (
                    sessions.map((s) => {
                      const isManual = s.kind === "manual_archive";
                      return (
                        <tr key={s.session_id}>
                          <td>
                            <input
                              type="checkbox"
                              disabled={!s.deletable}
                              checked={Boolean(s.deletable && selectedSessions[s.session_id])}
                              onChange={(e) => setSelectedSessions((prev) => ({ ...prev, [s.session_id]: e.target.checked }))}
                            />
                          </td>
                          <td>
                            <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
                              <span className="rb-mono" style={{ fontSize: 11.5 }}>{s.session_id}</span>
                              {s.is_active && <span className="rb-pill rb-pill-ok">活跃</span>}
                              {isManual && <span className="rb-pill rb-pill-warn">手工归档</span>}
                              {s.pinned && <span className="rb-pill">星标固定</span>}
                              {!isManual && !s.managed && <span className="rb-pill">历史</span>}
                            </div>
                          </td>
                          <td className="rb-mono rb-muted" style={{ fontSize: 11 }}>
                            {(s.created_at || "").slice(0, 16) || "-"} {s.age_days != null ? `(${s.age_days.toFixed(1)}d)` : ""}
                          </td>
                          <td className="rb-mono" style={{ fontSize: 11.5 }}>{fmtBytes(s.size_bytes ?? 0)}</td>
                          <td className="rb-mono" style={{ fontSize: 11 }}>
                            {s.error_lines} / {s.incident_count ?? 0}
                          </td>
                          <td style={{ textAlign: "right" }}>
                            <div className="rb-row" style={{ justifyContent: "flex-end", gap: 4, flexWrap: "wrap" }}>
                              {!isManual && (
                                <button
                                  type="button"
                                  className="rb-mini-btn"
                                  disabled={busyStorage}
                                  onClick={() => void handleTogglePin(s)}
                                  title={s.pinned ? "取消星标保护" : "星标保护防清理"}
                                >
                                  {s.pinned ? <PinOff size={11} /> : <Pin size={11} />}
                                  {s.pinned ? "解绑" : "固定"}
                                </button>
                              )}
                              <button
                                type="button"
                                className="rb-mini-btn"
                                onClick={() => {
                                  setSessionId(s.session_id);
                                  setSubTab("diagnosis");
                                }}
                              >
                                诊断
                              </button>
                              <button
                                type="button"
                                className="rb-mini-btn"
                                style={{ color: s.deletable ? "var(--danger)" : undefined }}
                                disabled={busyStorage || !s.deletable}
                                onClick={() => void handleDeleteSessions([s.session_id], false)}
                              >
                                删除
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
