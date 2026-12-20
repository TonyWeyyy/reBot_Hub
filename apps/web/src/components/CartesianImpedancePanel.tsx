import React, { useEffect, useRef, useState } from "react";
import { Activity, Crosshair, RefreshCw, ShieldAlert, Sliders, Square } from "lucide-react";
import type {
  CartesianImpedanceConfig,
  CartesianImpedanceSubmode,
  HubStateSnapshot,
  ReBotClient,
} from "@rebot/protocol-sdk";

interface CartesianImpedancePanelProps {
  client: ReBotClient;
  snapshot: HubStateSnapshot | null;
  runSafe: (label: string, fn: () => Promise<unknown>) => Promise<unknown>;
}

interface CartesianImpedanceLiveBarProps extends CartesianImpedancePanelProps {
  activePanel: string | null;
  onOpenTuning: () => void;
}

const DEFAULT_CFG: CartesianImpedanceConfig = {
  submode: "impedance",
  preset: "bouncy_qq",
  k_pos_xyz: [84, 84, 84],
  k_rot_rpy: [5.4, 5.4, 5.4],
  d_pos_xyz: [6, 6, 6],
  d_rot_rpy: [0.25, 0.25, 0.25],
  use_damping_ratio: true,
  damping_ratio: 0.22,
  null_kp: 0.5,
  null_kd: 0.1,
  joint_kd_scale: 0.38,
  coriolis_scale: 0.5,
  return_assist_scale: 1.0,
  fric_assist_scale: 0.4,
};

const FALLBACK_PRESETS = [
  { id: "bouncy_qq", label: "QQ弹弹", description: "轻推柔顺欠阻尼弹性阻抗，松手 Q 弹回位", submode: "impedance" as const },
  { id: "soft_jelly", label: "超软果冻", description: "极低刚度柔顺阻抗，大范围轻量摆动与Q弹回中", submode: "impedance" as const },
  { id: "compliant_std", label: "标准柔顺", description: "近临界阻尼平稳让位、无过冲回位", submode: "impedance" as const },
  { id: "firm_precise", label: "高刚精控", description: "高刚度高精度保持，保留小幅顺应避免硬碰撞", submode: "impedance" as const },
  { id: "damped_float", label: "阻尼悬停", description: "零刚度笛卡尔阻尼重力补偿", submode: "damped_gravity" as const },
];

const DEFAULT_TAU_SOFT_LIMITS = [18, 28, 28, 10, 10, 10];

function fmtVec(arr: number[] | undefined, digits: number, scale = 1): string {
  if (!arr || arr.length < 3) return "—";
  return `${(arr[0] * scale).toFixed(digits)}, ${(arr[1] * scale).toFixed(digits)}, ${(arr[2] * scale).toFixed(digits)}`;
}

export const CartesianImpedanceLiveBar: React.FC<CartesianImpedanceLiveBarProps> = ({
  client,
  snapshot,
  runSafe,
  activePanel,
  onOpenTuning,
}) => {
  const imp = snapshot?.cartesian_impedance;
  if (!imp?.active && !imp?.guard_message) {
    return null;
  }

  const cfg = imp.config ?? DEFAULT_CFG;
  const tel = imp.telemetry;
  const isImpedance = cfg.submode === "impedance";
  const presets = imp.presets?.length ? imp.presets : FALLBACK_PRESETS;
  const presetLabel = presets.find((p) => p.id === cfg.preset)?.label ?? cfg.preset;
  const tauArr = tel?.tau_imp_nm ?? [];
  const maxTau = tauArr.length ? Math.max(...tauArr.map((v) => Math.abs(v))) : 0;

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
        background: imp.active ? "rgba(168, 85, 247, 0.10)" : "rgba(245, 158, 11, 0.12)",
        borderBottom: `1px solid ${imp.active ? "rgba(168, 85, 247, 0.35)" : "rgba(245, 158, 11, 0.40)"}`,
        fontSize: 12,
        zIndex: 18,
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", minWidth: 0 }}>
        <span
          className={`rb-pill ${imp.active ? (isImpedance ? "rb-pill-ok" : "rb-pill-warn") : "rb-pill-warn"}`}
          style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
        >
          <Activity size={11} />
          {imp.active ? `${isImpedance ? "笛卡尔阻抗" : "阻尼悬停"} · ${presetLabel}` : "阻抗保护锁紧"}
        </span>

        {imp.active ? (
          <>
            {isImpedance && (
              <span className="rb-pill rb-mono" title="当前生效刚度与阻尼比">
                Kp {cfg.k_pos_xyz[0].toFixed(0)} · Kr {cfg.k_rot_rpy[0].toFixed(1)} · ζ {cfg.damping_ratio.toFixed(2)}
              </span>
            )}
            {tel && (
              <>
                <span className="rb-pill rb-mono" title="实时操作空间等效平动阻尼 Dp_eff (N·s/m)">
                  Dp_eff [{tel.d_pos_eff.map((v) => v.toFixed(1)).join(", ")}]
                </span>
                <span className="rb-pill rb-mono" title="末端相对于平衡点的位移与姿态偏差">
                  Δp {tel.pos_err_norm_mm.toFixed(1)}mm · Δθ {tel.rot_err_norm_deg.toFixed(1)}° · Δq{" "}
                  {(tel.q_err_max_deg ?? 0).toFixed(1)}°
                </span>
                <span className="rb-pill rb-mono" title="虚拟弹簧输出力与力矩">
                  |F| {tel.f_cart_norm_n.toFixed(1)}N · |M| {tel.m_cart_norm_nm.toFixed(2)}Nm
                </span>
                {isImpedance && (tel.f_int_norm_n ?? 0) > 0.1 && (
                  <span className="rb-pill rb-mono" title="防抖回位积分补偿力">
                    F_int {(tel.f_int_norm_n ?? 0).toFixed(1)}N
                  </span>
                )}
                <span className="rb-pill rb-mono" title="6 关节最大绝对输出力矩">
                  max|τ| {maxTau.toFixed(2)}Nm
                </span>
                {tel.saturated && (
                  <span className="rb-pill rb-pill-danger" title="存在关节到达软力矩限幅">
                    力矩饱和
                  </span>
                )}
              </>
            )}
          </>
        ) : (
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 12 }}>
            <ShieldAlert size={13} />
            {imp.guard_message}
          </span>
        )}
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
        {imp.active ? (
          <>
            <button
              type="button"
              className="rb-btn"
              onClick={() => void runSafe("设为当前位姿平衡点", () => client.recenterCartesianImpedance())}
              title="将当前 TCP 位姿设为新的弹簧平衡点"
            >
              <Crosshair size={12} />
              重设平衡点
            </button>
            {activePanel !== "twin" && (
              <button
                type="button"
                className="rb-btn rb-btn-primary"
                onClick={onOpenTuning}
                title="打开 3D 数字孪生中的笛卡尔阻抗完整参数与调参面板"
              >
                <Sliders size={12} />
                调参面板
              </button>
            )}
            <button
              type="button"
              className="rb-btn rb-btn-danger"
              onClick={() => void runSafe("退出笛卡尔阻抗", () => client.stopCartesianImpedance())}
            >
              <Square size={12} />
              退出保位
            </button>
          </>
        ) : (
          <button
            type="button"
            className="rb-btn rb-btn-primary"
            onClick={() =>
              void runSafe("回 HOME 并重新开启笛卡尔阻抗", () =>
                client.startCartesianImpedance({ preset: cfg.preset || "bouncy_qq", move_to_home: true })
              )
            }
          >
            <RefreshCw size={12} />
            回 HOME 重新开启
          </button>
        )}
      </div>
    </div>
  );
};

export const CartesianImpedancePanel: React.FC<CartesianImpedancePanelProps> = ({
  client,
  snapshot,
  runSafe,
}) => {
  const imp = snapshot?.cartesian_impedance;
  const cfg = imp?.config ?? DEFAULT_CFG;
  const tel = imp?.telemetry;
  const presets = imp?.presets?.length ? imp.presets : FALLBACK_PRESETS;

  const [localCfg, setLocalCfg] = useState<CartesianImpedanceConfig>(cfg);
  const [coupledAxes, setCoupledAxes] = useState<boolean>(true);
  const lastTxRef = useRef<number>(0);

  useEffect(() => {
    if (!imp?.config) return;
    setLocalCfg(imp.config);
  }, [
    imp?.active,
    imp?.config?.submode,
    imp?.config?.preset,
    imp?.config?.use_damping_ratio,
    imp?.config?.damping_ratio,
    imp?.config?.null_kp,
    imp?.config?.null_kd,
    imp?.config?.joint_kd_scale,
    imp?.config?.coriolis_scale,
    imp?.config?.return_assist_scale,
    imp?.config?.fric_assist_scale,
    imp?.config?.k_pos_xyz?.[0],
    imp?.config?.k_pos_xyz?.[1],
    imp?.config?.k_pos_xyz?.[2],
    imp?.config?.k_rot_rpy?.[0],
    imp?.config?.k_rot_rpy?.[1],
    imp?.config?.k_rot_rpy?.[2],
    imp?.config?.d_pos_xyz?.[0],
    imp?.config?.d_pos_xyz?.[1],
    imp?.config?.d_pos_xyz?.[2],
    imp?.config?.d_rot_rpy?.[0],
    imp?.config?.d_rot_rpy?.[1],
    imp?.config?.d_rot_rpy?.[2],
  ]);

  const sendUpdateThrottled = (patch: Parameters<ReBotClient["updateCartesianImpedance"]>[0]) => {
    const now = performance.now();
    if (now - lastTxRef.current < 50) return;
    lastTxRef.current = now;
    void client.updateCartesianImpedance(patch).catch(() => undefined);
  };

  if (!imp?.active && !imp?.guard_message) {
    return null;
  }

  const isImpedance = localCfg.submode === "impedance";
  const coulombCalibrated = imp?.coulomb_calibrated !== false;
  const fricSliderEnabled = isImpedance || coulombCalibrated;
  const fricPct = fricSliderEnabled
    ? Math.round((localCfg.fric_assist_scale ?? (isImpedance ? 0.4 : 0)) * 100)
    : 0;
  const returnAssistPct = Math.round((localCfg.return_assist_scale ?? 1.0) * 100);
  const gravTrimArr = tel?.tau_grav_trim_nm ?? [];
  const gravityLabel =
    imp?.gravity_model_mode === "static_base_v2"
      ? imp?.dynamics_identified_enable
        ? "Stage-1+2 辨识动力学"
        : "Stage-1 静态基参数"
      : "Legacy 重力缩放";

  const presetLabel = presets.find((p) => p.id === localCfg.preset)?.label ?? localCfg.preset;
  const tauImp = tel?.tau_imp_nm ?? [];
  const tauLimits = tel?.tau_soft_limits_nm?.length === 6 ? tel.tau_soft_limits_nm : DEFAULT_TAU_SOFT_LIMITS;
  const dqAct = tel?.dq_act_rad_s ?? [];
  const maxDq = dqAct.length ? Math.max(...dqAct.map((v) => Math.abs(v))) : 0;
  const kdMotor = tel?.kd_motor ?? [];

  return (
    <div
      className="rb-card"
      style={{
        borderColor: imp?.active ? "rgba(168, 85, 247, 0.55)" : "rgba(245, 158, 11, 0.55)",
      }}
    >
      <div className="rb-card-head" style={{ flexWrap: "wrap", gap: 8 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <strong>笛卡尔阻抗 & 阻尼重力补偿</strong>
          <span className={`rb-pill ${imp?.active ? (isImpedance ? "rb-pill-ok" : "rb-pill-warn") : ""}`}>
            {imp?.active ? (isImpedance ? "6-DoF 笛卡尔阻抗 (QQ弹弹)" : "笛卡尔阻尼重力补偿") : "已锁紧保位"}
          </span>
          {imp?.active && tel && (
            <>
              <span className="rb-pill rb-mono">
                Δp {tel.pos_err_norm_mm.toFixed(1)} mm · Δθ {tel.rot_err_norm_deg.toFixed(1)}°
              </span>
              <span className="rb-pill rb-mono">
                |F| {tel.f_cart_norm_n.toFixed(1)} N · |M| {tel.m_cart_norm_nm.toFixed(2)} Nm
              </span>
              {tel.saturated && <span className="rb-pill rb-pill-danger">SAT 力矩饱和</span>}
            </>
          )}
          <span className={`rb-pill ${imp?.gravity_stale ? "rb-pill-warn" : ""}`} title="当前重力前馈与动力学辨识状态">
            {gravityLabel}
            {imp?.gravity_stale ? " · 待校准" : ""}
          </span>
        </div>

        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          {imp?.active && (
            <>
              <button
                type="button"
                className="rb-btn"
                onClick={() =>
                  void runSafe("设为当前位姿平衡点", () => client.recenterCartesianImpedance())
                }
                title="将机械臂当前 TCP 位姿设为新的弹簧平衡点，不会产生回弹突变"
              >
                <Crosshair size={12} />
                以当前位姿为平衡点
              </button>
              <button
                type="button"
                className="rb-btn rb-btn-danger"
                onClick={() => void runSafe("退出笛卡尔阻抗", () => client.stopCartesianImpedance())}
              >
                <Square size={12} />
                退出并锁紧保位
              </button>
            </>
          )}
        </div>
      </div>

      {imp?.guard_message && (
        <div
          style={{
            margin: "8px 12px 0",
            padding: "8px 10px",
            borderRadius: 8,
            background: "rgba(245, 158, 11, 0.12)",
            border: "1px solid rgba(245, 158, 11, 0.35)",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 8,
            fontSize: 12,
          }}
        >
          <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <ShieldAlert size={14} />
            {imp.guard_message}
          </span>
          {!imp.active && (
            <button
              type="button"
              className="rb-btn rb-btn-primary"
              onClick={() =>
                void runSafe("回 HOME 并重新开启笛卡尔阻抗", () =>
                  client.startCartesianImpedance({ preset: localCfg.preset || "bouncy_qq", move_to_home: true })
                )
              }
              title="先平滑回到 HOME 位姿，再以 HOME 为平衡点重新开启阻抗"
            >
              <RefreshCw size={12} />
              回 HOME 并重新开启
            </button>
          )}
        </div>
      )}

      {imp?.active && (
        <div style={{ padding: "10px 12px", display: "flex", flexDirection: "column", gap: 10 }}>
          {imp.gravity_stale && (
            <div className="rb-muted" style={{ fontSize: 12 }}>
              提示：当前重力补偿标记为待校准，建议先在「标定与调参」完成动力学/重力标定以获得最佳悬停与 Q 弹手感。
            </div>
          )}

          {/* Live Runtime Telemetry (3 blocks) */}
          {tel && (
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fit, minmax(230px, 1fr))",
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
                  <span>生效控制参数</span>
                  <span className="rb-mono rb-muted">
                    {presetLabel} · ramp {(tel.ramp_alpha * 100).toFixed(0)}%
                  </span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">Kp_eff (N/m):</span>
                  <span>[{fmtVec(tel.k_pos_eff ?? cfg.k_pos_xyz, 0)}]</span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">Kr_eff (Nm/rad):</span>
                  <span>[{fmtVec(tel.k_rot_eff ?? cfg.k_rot_rpy, 1)}]</span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">Dp_eff (N·s/m):</span>
                  <span>[{fmtVec(tel.d_pos_eff, 1)}]</span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">Dr_eff (Nm·s/rad):</span>
                  <span>[{fmtVec(tel.d_rot_eff, 2)}]</span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">kd_motor (J1–6):</span>
                  <span>{kdMotor.length ? kdMotor.map((v) => v.toFixed(2)).join(" / ") : "—"}</span>
                </div>
              </div>

              {/* Block 2: TCP Pose & Virtual Wrench */}
              <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 600 }}>
                  <span>末端位姿与虚拟弹力</span>
                  <span className="rb-mono rb-muted">
                    |Δp| {tel.pos_err_norm_mm.toFixed(1)}mm · |Δθ| {tel.rot_err_norm_deg.toFixed(1)}°
                  </span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">平衡点 eq (mm):</span>
                  <span>[{fmtVec(tel.eq_pos_m, 1, 1000)}]</span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">当前 cur (mm):</span>
                  <span>[{fmtVec(tel.cur_pos_m, 1, 1000)}]</span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">Δp (mm) / Δθ (°):</span>
                  <span>
                    [{fmtVec(tel.pos_err_mm, 1)}] / [{fmtVec(tel.rot_err_deg, 1)}]
                  </span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">虚拟力 F (N):</span>
                  <span>
                    [{fmtVec(tel.f_cart_n, 1)}] (|{tel.f_cart_norm_n.toFixed(1)}|)
                  </span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">虚拟力矩 M (Nm):</span>
                  <span>
                    [{fmtVec(tel.m_cart_nm, 2)}] (|{tel.m_cart_norm_nm.toFixed(2)}|)
                  </span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">回位积分 F_int / M_int / Δq:</span>
                  <span>
                    {(tel.f_int_norm_n ?? 0).toFixed(1)}N / {(tel.m_int_norm_nm ?? 0).toFixed(2)}Nm /{" "}
                    {(tel.q_err_max_deg ?? 0).toFixed(1)}°
                  </span>
                </div>
                <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="rb-muted">平衡点重力微调 (J2–5):</span>
                  <span>
                    {gravTrimArr.length >= 5
                      ? gravTrimArr
                          .slice(1, 5)
                          .map((v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}`)
                          .join(" / ")
                      : "—"}
                  </span>
                </div>
              </div>

              {/* Block 3: 6-Joint Torque Load & Speed */}
              <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontWeight: 600 }}>
                  <span>6 关节输出力矩 τ_imp & 速度</span>
                  <span className="rb-mono rb-muted">
                    max|dq| {maxDq.toFixed(2)} rad/s ({((maxDq * 180) / Math.PI).toFixed(0)}°/s)
                  </span>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "4px 10px" }}>
                  {Array.from({ length: 6 }, (_, idx) => {
                    const tauVal = Number(tauImp[idx] ?? 0);
                    const lim = Math.max(0.5, Number(tauLimits[idx] ?? DEFAULT_TAU_SOFT_LIMITS[idx]));
                    const ratio = Math.min(1, Math.abs(tauVal) / lim);
                    const pct = ratio * 100;
                    const barColor = tel.saturated && ratio >= 0.98
                      ? "#ef4444"
                      : pct >= 80
                      ? "#f59e0b"
                      : "#a855f7";
                    return (
                      <div key={idx} style={{ display: "flex", flexDirection: "column", gap: 1 }}>
                        <div className="rb-mono" style={{ display: "flex", justifyContent: "space-between" }}>
                          <span className="rb-muted">J{idx + 1}</span>
                          <span>
                            {tauVal >= 0 ? "+" : ""}
                            {tauVal.toFixed(2)}/{lim.toFixed(0)}Nm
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
                              width: `${pct.toFixed(1)}%`,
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

          {/* Mode switch + Presets */}
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <div style={{ display: "flex", gap: 6 }}>
              {(
                [
                  { id: "damped_gravity", label: "阻尼重力补偿 (手拖悬停)" },
                  { id: "impedance", label: "笛卡尔阻抗 (QQ弹弹)" },
                ] as Array<{ id: CartesianImpedanceSubmode; label: string }>
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  className={`rb-btn ${localCfg.submode === m.id ? "rb-btn-primary" : ""}`}
                  onClick={() => {
                    const preset =
                      m.id === "damped_gravity"
                        ? "damped_float"
                        : localCfg.preset === "damped_float"
                        ? "bouncy_qq"
                        : localCfg.preset;
                    void runSafe(`切换至 ${m.label}`, () =>
                      client.updateCartesianImpedance({ submode: m.id, preset, recenter: m.id === "impedance" })
                    );
                  }}
                >
                  {m.label}
                </button>
              ))}
            </div>

            <span className="rb-muted" style={{ fontSize: 12 }}>
              预设:
            </span>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {presets.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className={`rb-btn ${localCfg.preset === p.id ? "rb-btn-primary" : ""}`}
                  title={p.description}
                  onClick={() =>
                    void runSafe(`应用预设 ${p.label}`, () =>
                      client.updateCartesianImpedance({ preset: p.id })
                    )
                  }
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          {isImpedance ? (
            <>
              <div style={{ display: "flex", alignItems: "center", gap: 14, flexWrap: "wrap", fontSize: 12 }}>
                <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={coupledAxes}
                    onChange={(e) => setCoupledAxes(e.target.checked)}
                  />
                  <span>XYZ / RPY 同步联动</span>
                </label>

                <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={localCfg.use_damping_ratio}
                    onChange={(e) => {
                      const next = { ...localCfg, use_damping_ratio: e.target.checked };
                      setLocalCfg(next);
                      void client.updateCartesianImpedance({ use_damping_ratio: e.target.checked }).catch(() => undefined);
                    }}
                  />
                  <span>自动操作惯量阻尼比 ζ（开启后按刚度与有效惯量实时计算阻尼）</span>
                </label>
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 8 }}>
                {coupledAxes ? (
                  <>
                    <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                      <div style={{ display: "flex", justifyContent: "space-between" }}>
                        <span>平动刚度 Kp (X/Y/Z)</span>
                        <span className="rb-mono">{localCfg.k_pos_xyz[0].toFixed(0)} N/m</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={350}
                        step={5}
                        value={localCfg.k_pos_xyz[0]}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          const vec: [number, number, number] = [v, v, v];
                          setLocalCfg({ ...localCfg, preset: "custom", k_pos_xyz: vec });
                          sendUpdateThrottled({ k_pos_xyz: vec });
                        }}
                      />
                    </label>

                    <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                      <div style={{ display: "flex", justifyContent: "space-between" }}>
                        <span>旋转刚度 Kr (Rx/Ry/Rz)</span>
                        <span className="rb-mono">{localCfg.k_rot_rpy[0].toFixed(1)} Nm/rad</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={25}
                        step={0.5}
                        value={localCfg.k_rot_rpy[0]}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          const vec: [number, number, number] = [v, v, v];
                          setLocalCfg({ ...localCfg, preset: "custom", k_rot_rpy: vec });
                          sendUpdateThrottled({ k_rot_rpy: vec });
                        }}
                      />
                    </label>
                  </>
                ) : (
                  <>
                    {(["X", "Y", "Z"] as const).map((axis, idx) => (
                      <label key={axis} style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                        <div style={{ display: "flex", justifyContent: "space-between" }}>
                          <span>Kp {axis}</span>
                          <span className="rb-mono">{localCfg.k_pos_xyz[idx].toFixed(0)} N/m</span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={350}
                          step={5}
                          value={localCfg.k_pos_xyz[idx]}
                          onChange={(e) => {
                            const vec = [...localCfg.k_pos_xyz] as [number, number, number];
                            vec[idx] = Number(e.target.value);
                            setLocalCfg({ ...localCfg, preset: "custom", k_pos_xyz: vec });
                            sendUpdateThrottled({ k_pos_xyz: vec });
                          }}
                        />
                      </label>
                    ))}
                    {(["Rx", "Ry", "Rz"] as const).map((axis, idx) => (
                      <label key={axis} style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                        <div style={{ display: "flex", justifyContent: "space-between" }}>
                          <span>Kr {axis}</span>
                          <span className="rb-mono">{localCfg.k_rot_rpy[idx].toFixed(1)} Nm/rad</span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={25}
                          step={0.5}
                          value={localCfg.k_rot_rpy[idx]}
                          onChange={(e) => {
                            const vec = [...localCfg.k_rot_rpy] as [number, number, number];
                            vec[idx] = Number(e.target.value);
                            setLocalCfg({ ...localCfg, preset: "custom", k_rot_rpy: vec });
                            sendUpdateThrottled({ k_rot_rpy: vec });
                          }}
                        />
                      </label>
                    ))}
                  </>
                )}

                {localCfg.use_damping_ratio ? (
                  <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                    <div style={{ display: "flex", justifyContent: "space-between" }}>
                      <span>阻尼比 ζ（0.15–0.35 更 Q 弹，≥0.75 稳态）</span>
                      <span className="rb-mono">{localCfg.damping_ratio.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={1.5}
                      step={0.02}
                      value={localCfg.damping_ratio}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        setLocalCfg({ ...localCfg, preset: "custom", damping_ratio: v });
                        sendUpdateThrottled({ damping_ratio: v });
                      }}
                    />
                  </label>
                ) : (
                  <>
                    <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                      <div style={{ display: "flex", justifyContent: "space-between" }}>
                        <span>平动阻尼 Dp</span>
                        <span className="rb-mono">{localCfg.d_pos_xyz[0].toFixed(1)} N·s/m</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={60}
                        step={1}
                        value={localCfg.d_pos_xyz[0]}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          const vec: [number, number, number] = [v, v, v];
                          setLocalCfg({ ...localCfg, preset: "custom", d_pos_xyz: vec });
                          sendUpdateThrottled({ d_pos_xyz: vec });
                        }}
                      />
                    </label>
                    <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                      <div style={{ display: "flex", justifyContent: "space-between" }}>
                        <span>旋转阻尼 Dr</span>
                        <span className="rb-mono">{localCfg.d_rot_rpy[0].toFixed(2)} Nm·s/rad</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={4}
                        step={0.05}
                        value={localCfg.d_rot_rpy[0]}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          const vec: [number, number, number] = [v, v, v];
                          setLocalCfg({ ...localCfg, preset: "custom", d_rot_rpy: vec });
                          sendUpdateThrottled({ d_rot_rpy: vec });
                        }}
                      />
                    </label>
                  </>
                )}

                <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <span>零空间姿态刚度 K_null</span>
                    <span className="rb-mono">{localCfg.null_kp.toFixed(1)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={10}
                    step={0.2}
                    value={localCfg.null_kp}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setLocalCfg({ ...localCfg, null_kp: v });
                      sendUpdateThrottled({ null_kp: v });
                    }}
                  />
                </label>

                <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <span>电机残余阻尼倍率</span>
                    <span className="rb-mono">{localCfg.joint_kd_scale.toFixed(2)}x</span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={1.5}
                    step={0.05}
                    value={localCfg.joint_kd_scale}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setLocalCfg({ ...localCfg, joint_kd_scale: v });
                      sendUpdateThrottled({ joint_kd_scale: v });
                    }}
                  />
                </label>

                <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <span>回位精准度（防抖积分+弱模态）</span>
                    <span className="rb-mono">{returnAssistPct}%</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={150}
                    step={5}
                    value={returnAssistPct}
                    onChange={(e) => {
                      const v = Number(e.target.value) / 100;
                      setLocalCfg({ ...localCfg, return_assist_scale: v });
                      sendUpdateThrottled({ return_assist_scale: v });
                    }}
                  />
                </label>

                <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <span>库仑摩擦助力</span>
                    <span className="rb-mono">
                      {coulombCalibrated ? `${fricPct}% (已辨识)` : `${fricPct}% (保守底值)`}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={50}
                    step={2}
                    disabled={!fricSliderEnabled}
                    value={fricPct}
                    onChange={(e) => {
                      const v = Number(e.target.value) / 100;
                      setLocalCfg({ ...localCfg, fric_assist_scale: v });
                      sendUpdateThrottled({ fric_assist_scale: v });
                    }}
                  />
                  {!coulombCalibrated && (
                    <span className="rb-muted" style={{ fontSize: 11 }}>
                      当前使用 B601-RS 保守静摩擦底值，运行「重力/摩擦辨识」后可自动切换为实测参数
                    </span>
                  )}
                </label>
              </div>
            </>
          ) : (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 8 }}>
              <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between" }}>
                  <span>笛卡尔平动阻尼 Dp</span>
                  <span className="rb-mono">{localCfg.d_pos_xyz[0].toFixed(1)} N·s/m</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={60}
                  step={1}
                  value={localCfg.d_pos_xyz[0]}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    const vec: [number, number, number] = [v, v, v];
                    setLocalCfg({ ...localCfg, d_pos_xyz: vec });
                    sendUpdateThrottled({ d_pos_xyz: vec });
                  }}
                />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between" }}>
                  <span>笛卡尔旋转阻尼 Dr</span>
                  <span className="rb-mono">{localCfg.d_rot_rpy[0].toFixed(2)} Nm·s/rad</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={4}
                  step={0.05}
                  value={localCfg.d_rot_rpy[0]}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    const vec: [number, number, number] = [v, v, v];
                    setLocalCfg({ ...localCfg, d_rot_rpy: vec });
                    sendUpdateThrottled({ d_rot_rpy: vec });
                  }}
                />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between" }}>
                  <span>电机残余阻尼倍率</span>
                  <span className="rb-mono">{localCfg.joint_kd_scale.toFixed(2)}x</span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={1.5}
                  step={0.05}
                  value={localCfg.joint_kd_scale}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setLocalCfg({ ...localCfg, joint_kd_scale: v });
                    sendUpdateThrottled({ joint_kd_scale: v });
                  }}
                />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 2, fontSize: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between" }}>
                  <span>库仑摩擦助力</span>
                  <span className="rb-mono">{coulombCalibrated ? `${fricPct}%` : "未辨识 (0 Nm)"}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={50}
                  step={2}
                  disabled={!coulombCalibrated}
                  value={fricPct}
                  onChange={(e) => {
                    const v = Number(e.target.value) / 100;
                    setLocalCfg({ ...localCfg, fric_assist_scale: v });
                    sendUpdateThrottled({ fric_assist_scale: v });
                  }}
                />
                {!coulombCalibrated && (
                  <span className="rb-muted" style={{ fontSize: 11 }}>
                    未辨识摩擦参数（当前 0 Nm），可在「标定与调参」运行重力/摩擦辨识后启用
                  </span>
                )}
              </label>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
