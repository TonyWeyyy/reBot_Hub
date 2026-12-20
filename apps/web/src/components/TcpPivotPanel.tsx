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
  pitch_amp_deg: 22,
  yaw_amp_deg: 22,
  roll_amp_deg: 45,
  manual_rpy_deg: [0, 0, 0],
  period_s: 9,
  max_speed_deg_s: 35,
  kp_scale: 1.15,
  kd_scale: 1.0,
  pos_fb_gain: 0.35,
  vel_ff_scale: 0.95,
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
    <div
      style={{
        flexShrink: 0,
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        flexWrap: "wrap",
        gap: 8,
        padding: "5px 12px",
        background: "rgba(6, 182, 212, 0.10)",
        borderBottom: "1px solid rgba(6, 182, 212, 0.35)",
        fontSize: 12,
        zIndex: 18,
      }}
    >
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
              实测漂移 {actErr.toFixed(2)}mm (max {tel.actual_err_max_mm.toFixed(2)})
            </span>
            <span className="rb-pill rb-mono" title="指令规划层 TCP 误差与耦合限速缩放比">
              指令 {cmdErr.toFixed(2)}mm · 协同 {(tel.vel_scale * 100).toFixed(0)}%
            </span>
            <span className="rb-pill rb-mono" title="实测关节追踪角差与闭合夹爪位置">
              角差 {tel.track_err_max_deg.toFixed(2)}° · 夹爪 {tel.gripper_deg.toFixed(1)}°
            </span>
            {tel.saturated && (
              <span className="rb-pill rb-pill-warn" title="正在等比例平滑降速以锁定 TCP 点">
                比例限速中
              </span>
            )}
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
          title="将当前虚拟 TCP 位置设为新的空间定点锚点"
        >
          <Crosshair size={12} />
          重锁锚点
        </button>
        {activePanel !== "twin" && (
          <button
            type="button"
            className="rb-btn rb-btn-primary"
            onClick={onOpenTuning}
            title="打开 3D 数字孪生中的 TCP 定点调参面板"
          >
            <Sliders size={12} />
            调参面板
          </button>
        )}
        <button
          type="button"
          className="rb-btn rb-btn-danger"
          onClick={() => void runSafe("沿定点平滑回正停止", () => client.stopTcpPivotControl(true))}
          title="保持 TCP 定点，平滑回到初始锚点姿态后停止（快捷键 Esc）"
        >
          <Square size={12} />
          平滑回正停止 (Esc)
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
    if (now - lastTxRef.current < 50) return;
    lastTxRef.current = now;
    void client.updateTcpPivot(patch).catch(() => undefined);
  };

  if (!piv?.active && !piv?.guard_reason) {
    return null;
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
    <div
      className="rb-card"
      style={{
        borderColor: piv?.active ? "rgba(6, 182, 212, 0.55)" : "rgba(245, 158, 11, 0.55)",
      }}
    >
      <div className="rb-card-head" style={{ flexWrap: "wrap", gap: 8 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <strong>L0 200Hz 闭环 TCP 定点多姿态控制</strong>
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
          {piv?.active && tel && (
            <>
              <span
                className={`rb-pill rb-mono ${
                  actErr <= 2.0 ? "rb-pill-ok" : actErr <= 5.0 ? "rb-pill-warn" : "rb-pill-danger"
                }`}
              >
                实测 Δp {actErr.toFixed(2)} mm · P95 {tel.actual_err_p95_mm.toFixed(2)} mm
              </span>
              <span className="rb-pill rb-mono">
                指令 Δp {cmdErr.toFixed(2)} mm · 协同 {(tel.vel_scale * 100).toFixed(0)}%
              </span>
              <span className="rb-pill rb-mono">夹爪 {tel.gripper_deg.toFixed(1)}°</span>
            </>
          )}
          {traceName && (
            <span
              className="rb-pill rb-mono"
              style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
              title={tel?.trace_file}
            >
              <FileSpreadsheet size={11} />
              50Hz CSV: {traceName}
            </span>
          )}
        </div>

        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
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
                title="将当前虚拟 TCP 设为新的空间锚点"
              >
                <Crosshair size={12} />
                以当前点为锚点
              </button>
              <button
                type="button"
                className="rb-btn rb-btn-danger"
                onClick={() => void runSafe("沿定点平滑回正停止", () => client.stopTcpPivotControl(true))}
              >
                <Square size={12} />
                平滑回正停止 (Esc)
              </button>
            </>
          )}
        </div>
      </div>

      {piv?.guard_reason && (
        <div
          style={{
            margin: "8px 12px 0",
            padding: "6px 10px",
            borderRadius: 8,
            background: "rgba(245, 158, 11, 0.12)",
            border: "1px solid rgba(245, 158, 11, 0.35)",
            fontSize: 12,
          }}
        >
          安全边界提示: <span className="rb-mono">{piv.guard_reason}</span>
        </div>
      )}

      {piv?.active && (
        <div style={{ padding: "10px 12px", display: "flex", flexDirection: "column", gap: 10 }}>
          {/* Live Runtime Telemetry (3 blocks, matching CartesianImpedancePanel) */}
          {tel && (
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fit, minmax(235px, 1fr))",
                gap: 8,
                padding: "8px 10px",
                borderRadius: 8,
                background: "rgba(15, 23, 42, 0.45)",
                border: "1px solid rgba(148, 163, 184, 0.22)",
                fontSize: 11,
              }}
            >
              {/* Block 1: Effective Control Params */}
              <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 600 }}>
                  <span>L0 生效控制参数</span>
                  <span className="rb-mono rb-muted">
                    {presetLabel} · {(tel.vel_scale * 100).toFixed(0)}% 协同
                  </span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">物理参考偏置 (mm):</span>
                  <span>[{offMm.map((v) => v.toFixed(1)).join(", ")}]</span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">刚度/阻尼倍率:</span>
                  <span>
                    Kp ×{localCfg.kp_scale.toFixed(2)} · Kd ×{localCfg.kd_scale.toFixed(2)}
                  </span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">位置闭环 / 速度FF:</span>
                  <span>
                    K_fb {localCfg.pos_fb_gain.toFixed(2)} · V_ff {(localCfg.vel_ff_scale * 100).toFixed(0)}%
                  </span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">位置闭环补偿量 (mm):</span>
                  <span>[{fmtVec(tel.pos_fb_offset_mm, 2)}]</span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">kp_eff (J1–6):</span>
                  <span>{kpEff.length ? kpEff.map((v) => v.toFixed(0)).join("/") : "—"}</span>
                </div>
              </div>

              {/* Block 2: Anchor vs Actual TCP */}
              <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 600 }}>
                  <span>TCP 锚点与实测精度</span>
                  <span className="rb-mono rb-muted">
                    max {tel.actual_err_max_mm.toFixed(2)} · p95 {tel.actual_err_p95_mm.toFixed(2)}mm
                  </span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">锚点 anchor (mm):</span>
                  <span>[{fmtVec(tel.anchor_pos_m, 1, 1000)}]</span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">实测 actual (mm):</span>
                  <span>[{fmtVec(tel.actual_pos_m, 1, 1000)}]</span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">实测三维偏差 (mm):</span>
                  <span>[{fmtVec(tel.actual_pos_err_mm, 2)}]</span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">当前 RPY 姿态 (°):</span>
                  <span>[{fmtVec(tel.rpy_deg, 1)}]</span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">IK 姿态误差 / minSV:</span>
                  <span>
                    {tel.rot_err_deg.toFixed(2)}° · σ_min {tel.min_sv.toFixed(3)}
                  </span>
                </div>
              </div>

              {/* Block 3: 6-Joint Tracking Lag & Speed */}
              <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontWeight: 600 }}>
                  <span>6 关节追踪滞后 & 实测速度</span>
                  <span className="rb-mono rb-muted">
                    max |Δq| {tel.track_err_max_deg.toFixed(2)}°
                  </span>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "4px 10px" }}>
                  {Array.from({ length: 6 }, (_, idx) => {
                    const degErr = Number(trackErr[idx] ?? 0);
                    const dqDegS = Math.abs((Number(dqAct[idx] ?? 0) * 180) / Math.PI);
                    const capDegS = Math.min(localCfg.max_speed_deg_s, HARD_PIVOT_SPEED_LIMITS[idx] ?? 68.8);
                    const ratio = Math.min(1, dqDegS / Math.max(5, capDegS));
                    const barColor =
                      degErr >= 2.5 ? "#ef4444" : ratio >= 0.9 ? "#f59e0b" : "#06b6d4";
                    return (
                      <div key={idx} style={{ display: "flex", flexDirection: "column", gap: 1 }}>
                        <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                          <span className="rb-muted">J{idx + 1}</span>
                          <span>
                            {dqDegS.toFixed(0)}°/s · {degErr.toFixed(2)}°
                          </span>
                        </div>
                        <div
                          style={{
                            height: 4,
                            borderRadius: 2,
                            background: "rgba(148, 163, 184, 0.20)",
                            overflow: "hidden",
                          }}
                        >
                          <div
                            style={{
                              width: `${(ratio * 100).toFixed(1)}%`,
                              height: "100%",
                              background: barColor,
                              transition: "width 80ms linear",
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}

          {/* Presets & Pattern Chips */}
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <span className="rb-muted" style={{ fontSize: 12 }}>
              控制预设:
            </span>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {presets.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className={`rb-btn ${localCfg.preset === p.id ? "rb-btn-primary" : ""}`}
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

          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <span className="rb-muted" style={{ fontSize: 12 }}>
              姿态轨迹:
            </span>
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

          {/* Physical Reference Point Presets & X/Y/Z Fine-tuning */}
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 8,
              padding: "8px 10px",
              borderRadius: 8,
              background: "rgba(6, 182, 212, 0.06)",
              border: "1px solid rgba(6, 182, 212, 0.22)",
            }}
          >
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
              <span className="rb-muted" style={{ fontSize: 12 }}>
                物理锁定参考点:
              </span>
              {offsetPresets.map((op) => (
                <button
                  key={op.id}
                  type="button"
                  className={`rb-btn ${localCfg.offset_preset === op.id ? "rb-btn-primary" : ""}`}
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

            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: 8 }}>
              {(
                [
                  { idx: 0, label: "轴向偏移 +X (软指前端)", min: -20, max: 120, step: 0.5 },
                  { idx: 1, label: "侧向微调 Y", min: -30, max: 30, step: 0.5 },
                  { idx: 2, label: "法向微调 Z", min: -30, max: 30, step: 0.5 },
                ] as const
              ).map((ax) => (
                <label key={ax.idx} style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <span>{ax.label}</span>
                    <span className="rb-mono">{offMm[ax.idx].toFixed(1)} mm</span>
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
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))", gap: 8 }}>
            {localCfg.pattern === "manual" ? (
              <>
                {(
                  [
                    { idx: 0, label: "手动目标 Roll (自转)", min: -90, max: 90 },
                    { idx: 1, label: "手动目标 Pitch (俯仰)", min: -40, max: 40 },
                    { idx: 2, label: "手动目标 Yaw (偏航)", min: -40, max: 40 },
                  ] as const
                ).map((ax) => (
                  <label key={ax.idx} style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                    <div style={{ display: "flex", justifyContent: "space-between" }}>
                      <span>{ax.label}</span>
                      <span className="rb-mono">{(localCfg.manual_rpy_deg?.[ax.idx] ?? 0).toFixed(0)}°</span>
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
                <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <span>俯仰幅度 Pitch</span>
                    <span className="rb-mono">±{localCfg.pitch_amp_deg.toFixed(0)}°</span>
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

                <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <span>偏航幅度 Yaw</span>
                    <span className="rb-mono">±{localCfg.yaw_amp_deg.toFixed(0)}°</span>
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

                <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <span>自转幅度 Roll</span>
                    <span className="rb-mono">±{localCfg.roll_amp_deg.toFixed(0)}°</span>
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

                <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <span>单周期时长</span>
                    <span className="rb-mono">{localCfg.period_s.toFixed(1)} s</span>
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

            <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <span>关节最大协同限速</span>
                <span className="rb-mono">{localCfg.max_speed_deg_s.toFixed(0)}°/s</span>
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

            <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <span>实测 TCP 闭环纠偏 K_fb</span>
                <span className="rb-mono">{localCfg.pos_fb_gain.toFixed(2)}</span>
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

            <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <span>位置追踪刚度倍率 Kp</span>
                <span className="rb-mono">×{localCfg.kp_scale.toFixed(2)}</span>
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

            <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <span>关节速度前馈倍率 V_ff</span>
                <span className="rb-mono">{(localCfg.vel_ff_scale * 100).toFixed(0)}%</span>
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

          <div style={{ display: "flex", gap: 16, flexWrap: "wrap", fontSize: 12 }}>
            <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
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
        </div>
      )}
    </div>
  );
};
