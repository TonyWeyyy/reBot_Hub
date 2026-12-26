import React, { useEffect, useRef, useState } from "react";
import { Crosshair, FileSpreadsheet, Pause, Play, Sliders, Square, Target } from "lucide-react";
import type {
  HubStateSnapshot,
  ReBotClient,
  TcpPivotConfig,
  TcpPivotOffsetPresetMeta,
  TcpPivotPattern,
  TcpPivotPresetMeta,
} from "@rebot/protocol-sdk";

interface TcpPivotPanelProps {
  client: ReBotClient;
  snapshot: HubStateSnapshot | null;
  runSafe: (label: string, fn: () => Promise<unknown>) => Promise<unknown>;
}

interface TcpPivotLiveBarProps extends TcpPivotPanelProps {
  activePanel: string | null;
  onOpenTuning: () => void;
}

const DEFAULT_PIVOT_CFG: TcpPivotConfig = {
  preset: "standard",
  pattern: "multi_pose_medley",
  offset_preset: "soft_fingertip",
  tcp_offset_xyz_m: [0.0286, 0.0, 0.0],
  pitch_amp_deg: 20,
  yaw_amp_deg: 20,
  roll_amp_deg: 42,
  manual_rpy_deg: [0, 0, 0],
  period_s: 11,
  max_speed_deg_s: 42,
  kp_scale: 1.2,
  kd_scale: 1.0,
  pos_fb_gain: 0.45,
  vel_ff_scale: 0.98,
  dyn_ff_enable: true,
  dyn_ff_scale: 0.85,
  close_gripper: true,
  gripper_deg: 0.22,
  record_csv_trace: true,
};

const FALLBACK_PRESETS: TcpPivotPresetMeta[] = [
  { id: "ultra_steady", label: "精细超稳", description: "低速高刚精控，螺旋锥面极小漂移", pattern: "spiral_cone" },
  { id: "standard", label: "标准展示", description: "平衡姿态幅度与定点锁定精度", pattern: "multi_pose_medley" },
  { id: "dynamic", label: "大姿态动感", description: "更大摆角与更高关节协同速度", pattern: "multi_pose_medley" },
  { id: "manual_tune", label: "手动调姿", description: "保持定点手动调节目标 RPY 姿态", pattern: "manual" },
];

const FALLBACK_OFFSET_PRESETS: TcpPivotOffsetPresetMeta[] = [
  { id: "soft_fingertip", label: "软指最前端 (+28.6mm)", description: "锁定软指垫最前端", tcp_offset_xyz_m: [0.0286, 0, 0] },
  { id: "grasp_center", label: "抓取中心 (0mm)", description: "锁定 URDF gripper_end 中心", tcp_offset_xyz_m: [0, 0, 0] },
  { id: "extended_tool", label: "外延工具尖端 (+80mm)", description: "锁定外延工具尖端", tcp_offset_xyz_m: [0.08, 0, 0] },
];

const FALLBACK_PATTERNS: Array<{ id: TcpPivotPattern; label: string }> = [
  { id: "multi_pose_medley", label: "全姿态综合巡游" },
  { id: "spiral_cone", label: "螺旋变径锥面" },
  { id: "sway_twist", label: "左右开弓大扭转" },
  { id: "clover_star", label: "四叶星形多瓣" },
  { id: "figure8", label: "8字立体摆动" },
  { id: "hemisphere_wander", label: "多姿态平滑漫游" },
  { id: "cone_roll", label: "锥面+自转" },
  { id: "cone_sweep", label: "圆锥环绕" },
  { id: "axis_demo", label: "三轴演示" },
  { id: "manual", label: "手动调姿" },
];

const HARD_PIVOT_SPEED_LIMITS = [85.9, 68.8, 68.8, 103.1, 103.1, 91.7];

function fmtVec(arr: number[] | undefined, digits: number, scale = 1): string {
  if (!arr || arr.length < 3) return "—";
  return `${(arr[0] * scale).toFixed(digits)}, ${(arr[1] * scale).toFixed(digits)}, ${(arr[2] * scale).toFixed(digits)}`;
}

function basename(path: string | undefined): string {
  if (!path) return "";
  const parts = path.split(/[\\/]/);
  return parts[parts.length - 1] || path;
}

export const TcpPivotLiveBar: React.FC<TcpPivotLiveBarProps> = ({
  client,
  snapshot,
  runSafe,
  activePanel,
  onOpenTuning,
}) => {
  const piv = snapshot?.tcp_pivot;
  if (!piv?.active) {
    return null;
  }

  const cfg = piv.config ?? DEFAULT_PIVOT_CFG;
  const tel = piv.telemetry;
  const presets = piv.presets?.length ? piv.presets : FALLBACK_PRESETS;
  const presetLabel = presets.find((p) => p.id === cfg.preset)?.label ?? cfg.preset;
  const pivState = tel?.state ?? "IDLE";
  const actErr = tel?.actual_pos_err_norm_mm ?? 0;
  const cmdErr = tel?.cmd_pos_err_norm_mm ?? 0;
  const errClass = actErr <= 2.0 ? "rb-pill-ok" : actErr <= 5.0 ? "rb-pill-warn" : "rb-pill-danger";

  return (
    <div className="rb-live-bar is-cyan">
      <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", minWidth: 0 }}>
        <span
          className={`rb-pill ${pivState === "RUNNING" ? "rb-pill-ok" : pivState === "PAUSED" ? "rb-pill-warn" : ""}`}
          style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
        >
          <Target size={11} />
          TCP 定点 · {presetLabel} · {tel?.stage_label || cfg.pattern}
        </span>

        {tel && (
          <>
            <span className={`rb-pill rb-mono ${errClass}`} title="实测 TCP 相对锚点的 3D 空间漂移">
              漂移 {actErr.toFixed(2)}mm (p95 {tel.actual_err_p95_mm.toFixed(2)})
            </span>
            <span className="rb-pill rb-mono" title="指令规划层 TCP 误差与耦合限速缩放比">
              指令 {cmdErr.toFixed(2)}mm · 协同 {(tel.vel_scale * 100).toFixed(0)}%
            </span>
            <span className="rb-pill rb-mono" title="实测关节追踪角差与闭合夹爪位置">
              角差 {tel.track_err_max_deg.toFixed(2)}° · 夹爪 {tel.gripper_deg.toFixed(1)}°
            </span>
          </>
        )}
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
        {cfg.pattern !== "manual" && pivState !== "STOPPING" && (
          <button
            type="button"
            className="rb-btn rb-btn-primary"
            onClick={() => void runSafe("暂停/继续 TCP 定点巡游", () => client.toggleTcpPivotControl())}
            title="原地平滑暂停或继续巡游（快捷键 Space）"
          >
            {pivState === "RUNNING" ? <Pause size={12} /> : <Play size={12} />}
            {pivState === "RUNNING" ? "暂停 (Space)" : "继续 (Space)"}
          </button>
        )}
        <button
          type="button"
          className="rb-btn"
          onClick={() => void runSafe("重锁当前点为 TCP 锚点", () => client.recenterTcpPivot())}
        >
          <Crosshair size={12} />
          重锁锚点
        </button>
        {activePanel !== "twin" && (
          <button
            type="button"
            className="rb-btn rb-btn-primary"
            onClick={onOpenTuning}
          >
            <Sliders size={12} />
            调参面板
          </button>
        )}
        <button
          type="button"
          className="rb-btn rb-btn-danger"
          onClick={() => void runSafe("沿定点平滑回正停止", () => client.stopTcpPivotControl(true))}
        >
          <Square size={12} />
          回正停止 (Esc)
        </button>
      </div>
    </div>
  );
};

export const TcpPivotPanel: React.FC<TcpPivotPanelProps> = ({
  client,
  snapshot,
  runSafe,
}) => {
  const piv = snapshot?.tcp_pivot;
  const cfg = piv?.config ?? DEFAULT_PIVOT_CFG;
  const tel = piv?.telemetry;
  const presets = piv?.presets?.length ? piv.presets : FALLBACK_PRESETS;
  const offsetPresets = piv?.offset_presets?.length ? piv.offset_presets : FALLBACK_OFFSET_PRESETS;
  const patterns = piv?.patterns?.length ? piv.patterns : FALLBACK_PATTERNS;

  const [localCfg, setLocalCfg] = useState<TcpPivotConfig>(cfg);
  const lastTxRef = useRef<number>(0);
  const pendingTimerRef = useRef<number | null>(null);
  const pendingPatchRef = useRef<(Partial<TcpPivotConfig> & { recenter?: boolean }) | null>(null);

  useEffect(() => {
    return () => {
      if (pendingTimerRef.current !== null) {
        window.clearTimeout(pendingTimerRef.current);
        pendingTimerRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (!piv?.config) return;
    setLocalCfg(piv.config);
  }, [
    piv?.active,
    piv?.config?.preset,
    piv?.config?.pattern,
    piv?.config?.offset_preset,
    piv?.config?.tcp_offset_xyz_m?.[0],
    piv?.config?.tcp_offset_xyz_m?.[1],
    piv?.config?.tcp_offset_xyz_m?.[2],
    piv?.config?.pitch_amp_deg,
    piv?.config?.yaw_amp_deg,
    piv?.config?.roll_amp_deg,
    piv?.config?.manual_rpy_deg?.[0],
    piv?.config?.manual_rpy_deg?.[1],
    piv?.config?.manual_rpy_deg?.[2],
    piv?.config?.period_s,
    piv?.config?.max_speed_deg_s,
    piv?.config?.kp_scale,
    piv?.config?.kd_scale,
    piv?.config?.pos_fb_gain,
    piv?.config?.vel_ff_scale,
    piv?.config?.dyn_ff_enable,
    piv?.config?.dyn_ff_scale,
  ]);

  const sendUpdateThrottled = (patch: Partial<TcpPivotConfig> & { recenter?: boolean }) => {
    const now = performance.now();
    const elapsed = now - lastTxRef.current;
    if (elapsed >= 50) {
      if (pendingTimerRef.current !== null) {
        window.clearTimeout(pendingTimerRef.current);
        pendingTimerRef.current = null;
      }
      pendingPatchRef.current = null;
      lastTxRef.current = now;
      void client.updateTcpPivot(patch).catch(() => undefined);
      return;
    }
    pendingPatchRef.current = { ...(pendingPatchRef.current ?? {}), ...patch };
    if (pendingTimerRef.current === null) {
      pendingTimerRef.current = window.setTimeout(() => {
        pendingTimerRef.current = null;
        const p = pendingPatchRef.current;
        pendingPatchRef.current = null;
        if (p) {
          lastTxRef.current = performance.now();
          void client.updateTcpPivot(p).catch(() => undefined);
        }
      }, 50 - elapsed);
    }
  };

  if (!piv?.active && !piv?.guard_reason) {
    return (
      <section className="rb-ctrl-panel is-cyan">
        <header className="rb-ctrl-head">
          <div className="rb-ctrl-head-left">
            <span className="rb-ctrl-title">TCP 定点多姿态环绕（引导拖动锚点）</span>
            <span className="rb-pill">待命</span>
          </div>
          <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
            <button
              type="button"
              className="rb-btn rb-btn-primary"
              onClick={() => void runSafe("开启拖动引导锚点", () => client.apiPost("/api/control/tcp_pivot/enter_drag", {}))}
            >
              1. 开启拖动引导锚点
            </button>
            <button
              type="button"
              className="rb-btn"
              onClick={() =>
                void runSafe("锁定当前 TCP 并预检", () =>
                  client.apiPost("/api/control/tcp_pivot/lock_anchor", { tcp_offset_preset: "soft_fingertip" })
                )
              }
            >
              2. 锁定当前 TCP 并预检
            </button>
            <button
              type="button"
              className="rb-btn rb-btn-primary"
              onClick={() =>
                void runSafe("原地开始环绕", () => client.startTcpPivot({ preset: "standard", move_to_home: false }))
              }
            >
              3. 原地开始环绕
            </button>
          </div>
        </header>
      </section>
    );
  }

  const pivState = tel?.state ?? "IDLE";
  const actErr = tel?.actual_pos_err_norm_mm ?? 0;
  const cmdErr = tel?.cmd_pos_err_norm_mm ?? 0;
  const presetLabel = presets.find((p) => p.id === localCfg.preset)?.label ?? localCfg.preset;
  const dqAct = tel?.dq_act_rad_s ?? [];
  const trackErr = tel?.track_err_deg ?? [];
  const kpEff = tel?.kp_eff ?? [];
  const offMm = [
    (localCfg.tcp_offset_xyz_m?.[0] ?? 0.0286) * 1000,
    (localCfg.tcp_offset_xyz_m?.[1] ?? 0) * 1000,
    (localCfg.tcp_offset_xyz_m?.[2] ?? 0) * 1000,
  ];
  const traceName = basename(tel?.trace_file);

  return (
    <section className={`rb-ctrl-panel ${piv?.active ? "is-cyan" : "is-warn"}`}>
      <header className="rb-ctrl-head">
        <div className="rb-ctrl-head-left">
          <span className="rb-ctrl-title">L0 200Hz 闭环 TCP 定点多姿态</span>
          <span
            className={`rb-pill ${
              piv?.active
                ? pivState === "RUNNING"
                  ? "rb-pill-ok"
                  : pivState === "PAUSED"
                  ? "rb-pill-warn"
                  : ""
                : ""
            }`}
          >
            {piv?.active ? `${pivState} · ${tel?.stage_label || localCfg.pattern}` : "已停止"}
          </span>
          {traceName && (
            <span
              className="rb-pill rb-mono"
              style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
              title={tel?.trace_file}
            >
              <FileSpreadsheet size={11} />
              CSV 50Hz
            </span>
          )}
        </div>

        <div className="rb-ctrl-head-actions">
          {piv?.active && (
            <>
              {localCfg.pattern !== "manual" && pivState !== "STOPPING" && (
                <button
                  type="button"
                  className="rb-btn rb-btn-primary"
                  onClick={() => void runSafe("暂停/继续 TCP 定点", () => client.toggleTcpPivotControl())}
                >
                  {pivState === "RUNNING" ? <Pause size={12} /> : <Play size={12} />}
                  {pivState === "RUNNING" ? "暂停 (Space)" : "继续 (Space)"}
                </button>
              )}
              <button
                type="button"
                className="rb-btn"
                onClick={() => void runSafe("重锁当前点为 TCP 锚点", () => client.recenterTcpPivot())}
              >
                <Crosshair size={12} />
                重锁锚点
              </button>
              <button
                type="button"
                className="rb-btn rb-btn-danger"
                onClick={() => void runSafe("沿定点平滑回正停止", () => client.stopTcpPivotControl(true))}
              >
                <Square size={12} />
                回正停止 (Esc)
              </button>
            </>
          )}
        </div>
      </header>

      {piv?.guard_reason && (
        <div
          style={{
            margin: "10px 14px 0",
            padding: "7px 12px",
            borderRadius: 9,
            background: "var(--warn-soft)",
            border: "1px solid var(--warn-border)",
            fontSize: 12,
            color: "var(--text)",
          }}
        >
          平滑保护调节: <span className="rb-mono">{piv.guard_reason}</span>
        </div>
      )}

      {piv?.active && (
        <div className="rb-ctrl-body">
          {/* Hero KPI Strip */}
          {tel && (
            <div className="rb-kpi-strip">
              <div className="rb-kpi-cell">
                <span className="rb-kpi-label">实测漂移 |Δp|</span>
                <span
                  className={`rb-kpi-val rb-mono ${
                    actErr <= 2.0 ? "is-ok" : actErr <= 5.0 ? "is-warn" : "is-danger"
                  }`}
                >
                  {actErr.toFixed(2)}
                  <span className="rb-kpi-unit">mm</span>
                </span>
              </div>
              <div className="rb-kpi-cell">
                <span className="rb-kpi-label">P95 精度</span>
                <span className="rb-kpi-val rb-mono">
                  {tel.actual_err_p95_mm.toFixed(2)}
                  <span className="rb-kpi-unit">mm</span>
                </span>
              </div>
              <div className="rb-kpi-cell">
                <span className="rb-kpi-label">协同倍率</span>
                <span className="rb-kpi-val rb-mono">
                  {(tel.vel_scale * 100).toFixed(0)}
                  <span className="rb-kpi-unit">%</span>
                </span>
              </div>
              <div className="rb-kpi-cell">
                <span className="rb-kpi-label">最大角差 |Δq|</span>
                <span className={`rb-kpi-val rb-mono ${tel.track_err_max_deg >= 2.5 ? "is-danger" : ""}`}>
                  {tel.track_err_max_deg.toFixed(2)}
                  <span className="rb-kpi-unit">°</span>
                </span>
              </div>
            </div>
          )}

          {/* Clean Theme-Aware 3-Card Telemetry Bento */}
          {tel && (
            <div className="rb-telem-bento">
              <div className="rb-telem-card">
                <div className="rb-telem-card-head">
                  <span>L0 生效控制参数</span>
                  <span className="rb-telem-card-sub">{presetLabel}</span>
                </div>
                <div className="rb-telem-kv rb-mono">
                  <span className="rb-telem-k">参考偏置 (mm)</span>
                  <span className="rb-telem-v">[{offMm.map((v) => v.toFixed(1)).join(", ")}]</span>
                </div>
                <div className="rb-telem-kv rb-mono">
                  <span className="rb-telem-k">Kp / Kd 倍率</span>
                  <span className="rb-telem-v">×{localCfg.kp_scale.toFixed(2)} / ×{localCfg.kd_scale.toFixed(2)}</span>
                </div>
                <div className="rb-telem-kv rb-mono">
                  <span className="rb-telem-k">K_fb / V_ff</span>
                  <span className="rb-telem-v">
                    {localCfg.pos_fb_gain.toFixed(2)} / {(localCfg.vel_ff_scale * 100).toFixed(0)}%
                  </span>
                </div>
                <div className="rb-telem-kv rb-mono">
                  <span className="rb-telem-k">闭环补偿 (mm)</span>
                  <span className="rb-telem-v">[{fmtVec(tel.pos_fb_offset_mm, 2)}]</span>
                </div>
                <div className="rb-telem-kv rb-mono">
                  <span className="rb-telem-k">kp_eff (J1–6)</span>
                  <span className="rb-telem-v">{kpEff.length ? kpEff.map((v) => v.toFixed(0)).join(" ") : "—"}</span>
                </div>
              </div>

              <div className="rb-telem-card">
                <div className="rb-telem-card-head">
                  <span>TCP 锚点与实测精度</span>
                  <span className="rb-telem-card-sub">max {tel.actual_err_max_mm.toFixed(2)}mm</span>
                </div>
                <div className="rb-telem-kv rb-mono">
                  <span className="rb-telem-k">锚点 anchor (mm)</span>
                  <span className="rb-telem-v">[{fmtVec(tel.anchor_pos_m, 1, 1000)}]</span>
                </div>
                <div className="rb-telem-kv rb-mono">
                  <span className="rb-telem-k">实测 actual (mm)</span>
                  <span className="rb-telem-v">[{fmtVec(tel.actual_pos_m, 1, 1000)}]</span>
                </div>
                <div className="rb-telem-kv rb-mono">
                  <span className="rb-telem-k">三维偏差 Δp (mm)</span>
                  <span className="rb-telem-v">[{fmtVec(tel.actual_pos_err_mm, 2)}]</span>
                </div>
                <div className="rb-telem-kv rb-mono">
                  <span className="rb-telem-k">指令偏差 / 夹爪</span>
                  <span className="rb-telem-v">
                    {cmdErr.toFixed(2)}mm · {tel.gripper_deg.toFixed(1)}°
                  </span>
                </div>
                <div className="rb-telem-kv rb-mono">
                  <span className="rb-telem-k">当前 RPY (°)</span>
                  <span className="rb-telem-v">[{fmtVec(tel.rpy_deg, 1)}]</span>
                </div>
                <div className="rb-telem-kv rb-mono">
                  <span className="rb-telem-k">姿态误差 / σ_min</span>
                  <span className="rb-telem-v">
                    {tel.rot_err_deg.toFixed(2)}° · {tel.min_sv.toFixed(3)}
                  </span>
                </div>
              </div>

              <div className="rb-telem-card">
                <div className="rb-telem-card-head">
                  <span>6 关节追踪滞后 &amp; 速度</span>
                  <span className="rb-telem-card-sub">
                    {tel.saturated ? "限速调节中" : "丝滑跟踪"}
                  </span>
                </div>
                <div className="rb-torque-grid">
                  {Array.from({ length: 6 }, (_, idx) => {
                    const degErr = Number(trackErr[idx] ?? 0);
                    const dqDegS = Math.abs((Number(dqAct[idx] ?? 0) * 180) / Math.PI);
                    const capDegS = Math.min(localCfg.max_speed_deg_s, HARD_PIVOT_SPEED_LIMITS[idx] ?? 68.8);
                    const ratio = Math.min(1, dqDegS / Math.max(5, capDegS));
                    const barColor =
                      degErr >= 2.5 ? "var(--danger)" : ratio >= 0.9 ? "var(--warn)" : "var(--cyan)";
                    return (
                      <div key={idx} className="rb-torque-item">
                        <div className="rb-torque-row rb-mono">
                          <span className="rb-telem-k">J{idx + 1}</span>
                          <span style={{ color: "var(--text)" }}>
                            {dqDegS.toFixed(0)}°/s
                            <span style={{ color: "var(--muted)", fontSize: 9.5 }}> · {degErr.toFixed(1)}°</span>
                          </span>
                        </div>
                        <div className="rb-torque-track">
                          <div
                            className="rb-torque-fill"
                            style={{ width: `${(ratio * 100).toFixed(1)}%`, background: barColor }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}

          {/* Presets & Pattern Bar */}
          <div className="rb-ctrl-mode-bar">
            <div className="rb-ctrl-preset-group">
              <span className="rb-ctrl-preset-label">控制预设</span>
              {presets.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className={`rb-preset-pill ${localCfg.preset === p.id ? "active" : ""}`}
                  title={p.description}
                  onClick={() =>
                    void runSafe(`应用 TCP 定点预设 ${p.label}`, () => client.updateTcpPivot({ preset: p.id }))
                  }
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <div style={{ display: "flex", gap: 5, flexWrap: "wrap", alignItems: "center" }}>
            <span className="rb-ctrl-preset-label">姿态轨迹</span>
            {patterns.map((pat) => (
              <button
                key={pat.id}
                type="button"
                className={`rb-chip ${localCfg.pattern === pat.id ? "active" : ""}`}
                onClick={() => {
                  setLocalCfg((prev) => ({ ...prev, pattern: pat.id }));
                  void client.updateTcpPivot({ pattern: pat.id }).catch(() => undefined);
                }}
              >
                {pat.label}
              </button>
            ))}
          </div>

          {/* Physical Reference Point Card */}
          <div className="rb-telem-card">
            <div className="rb-telem-card-head" style={{ flexWrap: "wrap", gap: 6 }}>
              <span>物理锁定参考点 (TCP Offset)</span>
              <div className="rb-ctrl-preset-group">
                {offsetPresets.map((op) => (
                  <button
                    key={op.id}
                    type="button"
                    className={`rb-preset-pill ${localCfg.offset_preset === op.id ? "active" : ""}`}
                    title={op.description}
                    onClick={() => {
                      const nextVec: [number, number, number] = [
                        op.tcp_offset_xyz_m[0] ?? 0,
                        op.tcp_offset_xyz_m[1] ?? 0,
                        op.tcp_offset_xyz_m[2] ?? 0,
                      ];
                      setLocalCfg((prev) => ({ ...prev, offset_preset: op.id, tcp_offset_xyz_m: nextVec }));
                      void runSafe(`切换 TCP 参考点为 ${op.label}`, () =>
                        client.updateTcpPivot({ offset_preset: op.id, tcp_offset_xyz_m: nextVec })
                      );
                    }}
                  >
                    {op.label}
                  </button>
                ))}
              </div>
            </div>
            <div className="rb-slider-card-grid">
              {(
                [
                  { idx: 0, label: "轴向偏移 +X (软指前端)", min: -20, max: 120, step: 0.5 },
                  { idx: 1, label: "侧向微调 Y", min: -30, max: 30, step: 0.5 },
                  { idx: 2, label: "法向微调 Z", min: -30, max: 30, step: 0.5 },
                ] as const
              ).map((ax) => (
                <label key={ax.idx} className="rb-slider-tile" style={{ background: "var(--bg-card-solid)" }}>
                  <div className="rb-slider-tile-head">
                    <span>{ax.label}</span>
                    <span className="rb-slider-tile-val rb-mono">{offMm[ax.idx].toFixed(1)} mm</span>
                  </div>
                  <input
                    type="range"
                    min={ax.min}
                    max={ax.max}
                    step={ax.step}
                    value={offMm[ax.idx]}
                    onChange={(e) => {
                      const nextVec = [...localCfg.tcp_offset_xyz_m] as [number, number, number];
                      nextVec[ax.idx] = Number(e.target.value) / 1000;
                      setLocalCfg({ ...localCfg, offset_preset: "custom", tcp_offset_xyz_m: nextVec });
                      sendUpdateThrottled({ offset_preset: "custom", tcp_offset_xyz_m: nextVec });
                    }}
                  />
                </label>
              ))}
            </div>
          </div>

          {/* Control & Trajectory Sliders */}
          <div className="rb-slider-card-grid">
            {localCfg.pattern === "manual" ? (
              <>
                {(
                  [
                    { idx: 0, label: "手动 Roll (自转)", min: -90, max: 90 },
                    { idx: 1, label: "手动 Pitch (俯仰)", min: -40, max: 40 },
                    { idx: 2, label: "手动 Yaw (偏航)", min: -40, max: 40 },
                  ] as const
                ).map((ax) => (
                  <label key={ax.idx} className="rb-slider-tile">
                    <div className="rb-slider-tile-head">
                      <span>{ax.label}</span>
                      <span className="rb-slider-tile-val rb-mono">
                        {(localCfg.manual_rpy_deg?.[ax.idx] ?? 0).toFixed(0)}°
                      </span>
                    </div>
                    <input
                      type="range"
                      min={ax.min}
                      max={ax.max}
                      step={1}
                      value={localCfg.manual_rpy_deg?.[ax.idx] ?? 0}
                      onChange={(e) => {
                        const rpy = [...(localCfg.manual_rpy_deg ?? [0, 0, 0])] as [number, number, number];
                        rpy[ax.idx] = Number(e.target.value);
                        setLocalCfg({ ...localCfg, manual_rpy_deg: rpy });
                        sendUpdateThrottled({ manual_rpy_deg: rpy });
                      }}
                    />
                  </label>
                ))}
              </>
            ) : (
              <>
                <label className="rb-slider-tile">
                  <div className="rb-slider-tile-head">
                    <span>俯仰幅度 Pitch</span>
                    <span className="rb-slider-tile-val rb-mono">±{localCfg.pitch_amp_deg.toFixed(0)}°</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={40}
                    step={1}
                    value={localCfg.pitch_amp_deg}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setLocalCfg({ ...localCfg, preset: "custom", pitch_amp_deg: v });
                      sendUpdateThrottled({ pitch_amp_deg: v });
                    }}
                  />
                </label>

                <label className="rb-slider-tile">
                  <div className="rb-slider-tile-head">
                    <span>偏航幅度 Yaw</span>
                    <span className="rb-slider-tile-val rb-mono">±{localCfg.yaw_amp_deg.toFixed(0)}°</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={40}
                    step={1}
                    value={localCfg.yaw_amp_deg}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setLocalCfg({ ...localCfg, preset: "custom", yaw_amp_deg: v });
                      sendUpdateThrottled({ yaw_amp_deg: v });
                    }}
                  />
                </label>

                <label className="rb-slider-tile">
                  <div className="rb-slider-tile-head">
                    <span>自转幅度 Roll</span>
                    <span className="rb-slider-tile-val rb-mono">±{localCfg.roll_amp_deg.toFixed(0)}°</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={90}
                    step={2}
                    value={localCfg.roll_amp_deg}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setLocalCfg({ ...localCfg, preset: "custom", roll_amp_deg: v });
                      sendUpdateThrottled({ roll_amp_deg: v });
                    }}
                  />
                </label>

                <label className="rb-slider-tile">
                  <div className="rb-slider-tile-head">
                    <span>单周期时长</span>
                    <span className="rb-slider-tile-val rb-mono">{localCfg.period_s.toFixed(1)} s</span>
                  </div>
                  <input
                    type="range"
                    min={4}
                    max={20}
                    step={0.5}
                    value={localCfg.period_s}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setLocalCfg({ ...localCfg, preset: "custom", period_s: v });
                      sendUpdateThrottled({ period_s: v });
                    }}
                  />
                </label>
              </>
            )}

            <label className="rb-slider-tile">
              <div className="rb-slider-tile-head">
                <span>关节最大协同限速</span>
                <span className="rb-slider-tile-val rb-mono">{localCfg.max_speed_deg_s.toFixed(0)}°/s</span>
              </div>
              <input
                type="range"
                min={10}
                max={70}
                step={2}
                value={localCfg.max_speed_deg_s}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setLocalCfg({ ...localCfg, preset: "custom", max_speed_deg_s: v });
                  sendUpdateThrottled({ max_speed_deg_s: v });
                }}
              />
            </label>

            <label className="rb-slider-tile">
              <div className="rb-slider-tile-head">
                <span>实测 TCP 纠偏 K_fb</span>
                <span className="rb-slider-tile-val rb-mono">{localCfg.pos_fb_gain.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={0.9}
                step={0.05}
                value={localCfg.pos_fb_gain}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setLocalCfg({ ...localCfg, preset: "custom", pos_fb_gain: v });
                  sendUpdateThrottled({ pos_fb_gain: v });
                }}
              />
            </label>

            <label className="rb-slider-tile">
              <div className="rb-slider-tile-head">
                <span>追踪刚度倍率 Kp</span>
                <span className="rb-slider-tile-val rb-mono">×{localCfg.kp_scale.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.6}
                max={1.45}
                step={0.05}
                value={localCfg.kp_scale}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setLocalCfg({ ...localCfg, preset: "custom", kp_scale: v });
                  sendUpdateThrottled({ kp_scale: v });
                }}
              />
            </label>

            <label className="rb-slider-tile">
              <div className="rb-slider-tile-head">
                <span>速度前馈倍率 V_ff</span>
                <span className="rb-slider-tile-val rb-mono">{(localCfg.vel_ff_scale * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={1.15}
                step={0.05}
                value={localCfg.vel_ff_scale}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setLocalCfg({ ...localCfg, preset: "custom", vel_ff_scale: v });
                  sendUpdateThrottled({ vel_ff_scale: v });
                }}
              />
            </label>
          </div>

          <label style={{ display: "flex", alignItems: "center", gap: 7, cursor: "pointer", fontSize: 12, color: "var(--text-2)" }}>
            <input
              type="checkbox"
              checked={localCfg.dyn_ff_enable}
              onChange={(e) => {
                const checked = e.target.checked;
                setLocalCfg({ ...localCfg, dyn_ff_enable: checked });
                void client.updateTcpPivot({ dyn_ff_enable: checked }).catch(() => undefined);
              }}
            />
            <span>启用动力学 RNEA 惯量/科氏力矩前馈（减小高速追踪滞后）</span>
          </label>
        </div>
      )}
    </section>
  );
};
