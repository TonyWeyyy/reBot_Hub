import React, { useEffect, useRef, useState } from "react";
import type { ReBotClient, SafetyStatus, WallBrakeProbeStatus } from "@rebot/protocol-sdk";

const checks = [
  "已核对底座中心到右墙实际距离，并确认机械臂右侧为 −Y 方向",
  "已核对实际装配、相机支架、线缆折弯、全开夹爪与当前离墙安全空隙",
  "确认采用下方保守制动参数（或已完成可选制动自测 / 独立实测）",
];

type WallPreview = {
  signature: string;
  clearance_mm: number;
  limiting_link: string;
  margin_mm: number;
  measured_margin: boolean;
  wall_clear: boolean;
  collision: string;
  q_act_deg?: number[];
  folded_start_hint?: boolean;
  wall_limit_mm?: number;
  brake_probe_clearance_ok?: boolean;
  brake_probe_direction?: number;
  brake_probe_hint?: string;
};

function parseApiError(err: unknown): string {
  const raw = err instanceof Error ? err.message : String(err);
  try {
    const idx = raw.indexOf("{");
    if (idx >= 0) {
      const parsed = JSON.parse(raw.slice(idx));
      if (typeof parsed?.detail === "string") return parsed.detail;
      if (typeof parsed?.error === "string") return parsed.error;
    }
  } catch {
    // fall through
  }
  return raw;
}

export function RightWallAcceptance({
  client,
  safety,
  onOpenCalibration,
}: {
  client: ReBotClient;
  safety: SafetyStatus;
  onOpenCalibration?: () => void;
}) {
  const signature = safety.right_wall_signature;
  const measured = safety.right_wall_measurements;

  // Step 1: Plain-language desk geometry (default: 35 cm wall, 5 cm gap -> 40 mm inward margin from 340 mm plane)
  const [wallCmText, setWallCmText] = useState("35");
  const [gapCmText, setGapCmText] = useState("5");
  const [livePreview, setLivePreview] = useState(false);
  const [previewData, setPreviewData] = useState<WallPreview | null>(null);
  const [previewErr, setPreviewErr] = useState("");
  const previewBusyRef = useRef(false);

  // Step 2: Away-from-wall automated J1 brake self-test
  const [probeRunning, setProbeRunning] = useState(false);
  const [probeResult, setProbeResult] = useState<WallBrakeProbeStatus | null>(null);
  const [probeErr, setProbeErr] = useState("");

  // Step 3 / Advanced submission values (units: mm, ms, rad/s²)
  // Default to verified conservative bounds for a 35 cm right wall with 5 cm clearance.
  const [values, setValues] = useState(["40", "50", "2.8"]);
  const [advancedEdited, setAdvancedEdited] = useState(false);
  const [confirmed, setConfirmed] = useState([false, false, false]);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [saveErr, setSaveErr] = useState("");
  const [expanded, setExpanded] = useState(!safety.right_wall_verified);
  const prevVerifiedRef = useRef(safety.right_wall_verified);
  const isRemoteClient =
    typeof window !== "undefined" &&
    !["localhost", "127.0.0.1", "::1", "[::1]"].includes(window.location.hostname);

  useEffect(() => {
    if (!prevVerifiedRef.current && safety.right_wall_verified) {
      setExpanded(false);
    }
    prevVerifiedRef.current = safety.right_wall_verified;
  }, [safety.right_wall_verified]);

  useEffect(() => {
    if (safety.right_wall_verified && measured && !advancedEdited) {
      const mMm = String(Math.round(measured.margin_m * 1000));
      const lMs = String(Math.round(measured.latency_s * 1000));
      const dStr = String(measured.min_decel_rad_s2);
      setValues((prev) =>
        prev[0] === mMm && prev[1] === lMs && prev[2] === dStr ? prev : [mMm, lMs, dStr]
      );
    }
  }, [safety.right_wall_verified, measured, advancedEdited]);

  const wallCm = Number(wallCmText);
  const gapCm = Number(gapCmText);
  const wallLimitMm = 340;
  const maxRightCm = Number.isFinite(wallCm) && Number.isFinite(gapCm) ? wallCm - gapCm : NaN;
  const computedMarginMm = Number.isFinite(maxRightCm) ? Math.round(wallLimitMm - maxRightCm * 10) : NaN;
  const geometryValid =
    Number.isFinite(wallCm) &&
    Number.isFinite(gapCm) &&
    wallCm > 10 &&
    gapCm >= 0 &&
    computedMarginMm >= 20 &&
    computedMarginMm < 340;

  // Sync Step 1 margin into submission values unless user manually edited Advanced fields
  useEffect(() => {
    if (advancedEdited) return;
    if (Number.isFinite(computedMarginMm) && computedMarginMm >= 20 && computedMarginMm < 340) {
      setValues((prev) => (prev[0] === String(computedMarginMm) ? prev : [String(computedMarginMm), prev[1], prev[2]]));
    } else {
      setValues((prev) => (prev[0] === "" ? prev : ["", prev[1], prev[2]]));
    }
  }, [computedMarginMm, advancedEdited]);

  const [margin, latency, decel] = values.map(Number);

  const previewBlocked =
    !signature || !safety.rt_connected
      ? "等待实时服务和装配签名"
      : safety.motors_enabled || safety.active_lease?.lease_id
      ? "仅在电机失能时可读取失能核对"
      : safety.bus_released || safety.can_error || !safety.can_feedback_fresh || safety.can_feedback_count !== 7
      ? "等待 CAN 和七轴反馈正常"
      : "";

  const saveBlocked =
    !signature || !safety.rt_connected
      ? "等待实时服务和装配签名"
      : safety.motors_enabled || safety.active_lease?.lease_id
      ? "请先失能电机并结束控制任务后再保存验收记录"
      : safety.estop_latched || safety.m6_fault_latched
      ? "安全故障或急停锁存中，禁止提交"
      : safety.bus_released || safety.can_error || !safety.can_feedback_fresh || safety.can_feedback_count !== 7
      ? "等待 CAN 和七轴反馈正常"
      : "";

  const probeBlocked =
    !signature || !safety.rt_connected
      ? "等待实时服务和装配签名"
      : safety.estop_latched || safety.m6_fault_latched
      ? "急停或安全故障锁存中，禁止自测"
      : safety.bus_released || safety.can_error || !safety.can_feedback_fresh || safety.can_feedback_count !== 7
      ? "等待 CAN 和七轴反馈正常"
      : safety.active_lease?.lease_id
      ? "请先结束当前控制任务"
      : !safety.motors_enabled
      ? "请先点击左侧安全栏「使能」后再启动一键制动自测"
      : "";

  const ready =
    confirmed.every(Boolean) &&
    Number.isFinite(margin) &&
    margin >= 20 &&
    margin < 340 &&
    Number.isFinite(latency) &&
    latency >= 25 &&
    latency <= 500 &&
    Number.isFinite(decel) &&
    decel > 0 &&
    decel <= 4;

  async function runPreview(silent = false) {
    if (previewBusyRef.current) return;
    previewBusyRef.current = true;
    if (!silent) {
      setBusy(true);
      setPreviewErr("");
    }
    try {
      const check = await client.previewWallStart();
      if (check.signature !== signature) {
        throw new Error("装配已变化，请重新检查");
      }
      setPreviewData(check);
      setPreviewErr("");
    } catch (err) {
      setPreviewErr(parseApiError(err));
      if (silent) setLivePreview(false);
    } finally {
      previewBusyRef.current = false;
      if (!silent) setBusy(false);
    }
  }

  // Auto-stop live ruler preview when toggled off, motors enabled, or unmounted
  useEffect(() => {
    if (!livePreview || previewBlocked) {
      if (livePreview && previewBlocked) setLivePreview(false);
      return;
    }
    void runPreview(true);
    const id = window.setInterval(() => {
      void runPreview(true);
    }, 500);
    return () => window.clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [livePreview, previewBlocked, signature]);

  // Poll Step 2 brake probe while running
  useEffect(() => {
    if (!probeRunning) return;
    let cancelled = false;
    const id = window.setInterval(async () => {
      try {
        const st = await client.getWallBrakeProbeStatus();
        if (cancelled) return;
        if (st.signature && signature && st.signature !== signature) {
          setProbeRunning(false);
          setProbeErr("装配已变化，自测结果已忽略");
          return;
        }
        setProbeResult(st);
        if (st.done || !st.active) {
          setProbeRunning(false);
          if (
            st.ok &&
            typeof st.recommended_latency_s === "number" &&
            typeof st.recommended_min_decel_rad_s2 === "number"
          ) {
            const latMs = Math.round(st.recommended_latency_s * 1000);
            const dec = Number(st.recommended_min_decel_rad_s2.toFixed(2));
            setAdvancedEdited(false);
            setValues([
              geometryValid ? String(computedMarginMm) : "",
              String(latMs),
              String(dec),
            ]);
            setProbeErr("");
            setMessage(
              `制动自测完成！已自动填入保守参数（延迟上界 ${latMs} ms、减速度下界 ${dec} rad/s²）。请托住机械臂点击左侧安全栏「失能」，然后完成第 3 步保存。`
            );
          } else {
            setProbeErr(st.reason || st.error || "制动自测已中止");
          }
        }
      } catch (err) {
        if (!cancelled) {
          setProbeRunning(false);
          setProbeErr(parseApiError(err));
        }
      }
    }, 150);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [probeRunning, signature, geometryValid, computedMarginMm]);

  async function startProbe() {
    if (probeBlocked || probeRunning || busy) return;
    setBusy(true);
    setProbeErr("");
    setMessage("");
    setConfirmed([false, false, false]);
    try {
      const res = await client.startWallBrakeProbe();
      setProbeResult(res);
      if (res.ok && res.active) {
        setProbeRunning(true);
      } else {
        setProbeErr(res.error || res.reason || "无法启动制动自测");
      }
    } catch (err) {
      setProbeErr(parseApiError(err));
    } finally {
      setBusy(false);
    }
  }

  async function stopProbe() {
    try {
      const res = await client.stopWallBrakeProbe();
      setProbeResult(res);
      setProbeRunning(false);
      setProbeErr("已手动停止制动自测");
    } catch (err) {
      setProbeErr(parseApiError(err));
    }
  }

  async function save() {
    if (saveBlocked || !signature || !ready || busy) return;
    setBusy(true);
    setMessage("");
    setSaveErr("");
    try {
      await client.submitWallAcceptance({
        signature,
        minus_y_confirmed: confirmed[0],
        envelope_confirmed: confirmed[1],
        loaded_stop_verified: confirmed[2],
        margin_m: margin / 1000,
        latency_s: latency / 1000,
        min_decel_rad_s2: decel,
      });
      setConfirmed([false, false, false]);
      setMessage("右侧墙面验收记录已保存！现在可以点击上方按钮前往标定中心继续。");
    } catch (err) {
      setSaveErr(parseApiError(err));
    } finally {
      setBusy(false);
    }
  }

  const probeResultValid =
    Boolean(probeResult?.ok && probeResult.done && !probeResult.aborted && probeResult.signature === signature);
  const measuredGapFromWallMm =
    measured && Number.isFinite(wallCm) ? Math.round(wallCm * 10 - (wallLimitMm - measured.margin_m * 1000)) : null;

  return (
    <section className="rb-sparkline-box" style={{ marginTop: 10, fontSize: 12, lineHeight: 1.65 }}>
      <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center", justifyContent: "space-between" }}>
        <strong>右侧墙面安全验收 · {safety.right_wall_verified ? "当前装配已验收" : "待完成（3 步引导）"}</strong>
        {safety.right_wall_verified && onOpenCalibration && (
          <button type="button" className="rb-btn rb-btn-primary" onClick={onOpenCalibration}>
            前往标定中心继续重力补偿与参数辨识
          </button>
        )}
      </div>

      {measured && (
        <div className="rb-muted" style={{ marginTop: 2 }}>
          已验收：软件向内余量 {Math.round(measured.margin_m * 1000)} mm
          {measuredGapFromWallMm != null && measuredGapFromWallMm >= 0
            ? `（按 ${wallCm} cm 右墙计离墙空隙约 ${measuredGapFromWallMm} mm）`
            : ""}
          ，延迟上界 {Math.round(measured.latency_s * 1000)} ms，减速度下界 {measured.min_decel_rad_s2} rad/s²
        </div>
      )}

      {!safety.right_wall_verified && (
        <div className="rb-text-danger" style={{ marginTop: 2 }}>
          {safety.right_wall_reason || "请完成下方 3 步验收"}。验收前可用 Dry-Run 预演，真机视觉抓取与动力学标定暂不可用。
        </div>
      )}

      {isRemoteClient && (
        <div role="alert" className="rb-text-danger" style={{ marginTop: 4 }}>
          当前通过非本机地址访问：右侧边界预览、制动自测与验收保存仅允许在本机（127.0.0.1 / localhost）桌面端操作。
        </div>
      )}

      {saveErr && (
        <div role="alert" className="rb-text-danger" style={{ marginTop: 6, padding: "6px 8px", borderRadius: 6, background: "rgba(239,68,68,0.12)" }}>
          {saveErr}
        </div>
      )}

      {message && (
        <div role="status" style={{ marginTop: 6, padding: "6px 8px", borderRadius: 6, background: "rgba(34,197,94,0.12)" }}>
          {message}
        </div>
      )}

      <details
        open={expanded}
        onToggle={(e) => setExpanded((e.currentTarget as HTMLDetailsElement).open)}
        style={{ marginTop: 6 }}
      >
        <summary style={{ cursor: "pointer", fontWeight: 600 }}>
          {safety.right_wall_verified ? "重新设置或修改右侧墙面验收" : "快速设置右侧墙面验收（已预填保守默认参数）"}
        </summary>

        {/* Step 1: Wall distance & passive ruler check */}
        <div style={{ marginTop: 8, padding: 10, borderRadius: 8, border: "1px solid rgba(148,163,184,0.35)" }}>
          <strong>第 1 步 · 确认右墙距离与安全空隙</strong>
          <div className="rb-row" style={{ gap: 10, flexWrap: "wrap", marginTop: 6, alignItems: "flex-end" }}>
            <label className="rb-field" style={{ flex: "0 1 180px" }}>
              底座中心到右墙实际距离（cm）
              <input
                type="number"
                className="rb-input"
                step="0.5"
                min="15"
                max="100"
                value={wallCmText}
                onChange={(e) => {
                  setWallCmText(e.target.value);
                  setAdvancedEdited(false);
                }}
              />
            </label>
            <label className="rb-field" style={{ flex: "0 1 160px" }}>
              离墙保留安全空隙（cm）
              <input
                type="number"
                className="rb-input"
                step="0.5"
                min="0"
                max="30"
                value={gapCmText}
                onChange={(e) => {
                  setGapCmText(e.target.value);
                  setAdvancedEdited(false);
                }}
              />
            </label>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", paddingBottom: 2 }}>
              {[
                { val: "5", label: "5 cm（推荐）" },
                { val: "6", label: "6 cm（更保守）" },
                { val: "4", label: "4 cm（紧凑）" },
              ].map((preset) => (
                <button
                  key={preset.val}
                  type="button"
                  className={gapCmText === preset.val ? "rb-btn rb-btn-primary" : "rb-btn"}
                  onClick={() => {
                    setGapCmText(preset.val);
                    setAdvancedEdited(false);
                  }}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          {geometryValid ? (
            <div style={{ marginTop: 6 }}>
              整机最右限制在 <strong>{maxRightCm.toFixed(1)} cm</strong> 以内（对应软件向内余量{" "}
              <strong>{computedMarginMm} mm</strong>，距你 {wallCm.toFixed(1)} cm 右墙至少留{" "}
              <strong>{gapCm.toFixed(1)} cm</strong>）。
            </div>
          ) : (
            <div className="rb-text-danger" style={{ marginTop: 6 }}>
              当前设置超出软件 340 mm 警戒面支持范围（整机最右须 ≤ 32.0 cm，即软件向内余量须在 20～339 mm 之间）。
              请增大「离墙保留安全空隙」或确认墙距填写正确。
            </div>
          )}

          <div style={{ marginTop: 8, display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
            <button
              type="button"
              className="rb-btn"
              disabled={!!previewBlocked || busy}
              onClick={() => void runPreview(false)}
            >
              读取当前位置并核对右墙距离
            </button>
            <label style={{ display: "inline-flex", gap: 4, alignItems: "center", cursor: previewBlocked ? "not-allowed" : "pointer" }}>
              <input
                type="checkbox"
                checked={livePreview}
                disabled={!!previewBlocked}
                onChange={(e) => setLivePreview(e.target.checked)}
              />
              实时刷新（手推对照卷尺用，每 0.5 秒更新）
            </label>
            {previewBlocked && <span className="rb-muted">{previewBlocked}</span>}
          </div>

          {previewErr && <div className="rb-text-danger" style={{ marginTop: 4 }}>{previewErr}</div>}

          {previewData && (
            <div style={{ marginTop: 6, padding: "6px 8px", borderRadius: 6, background: "rgba(148,163,184,0.10)" }}>
              <div>
                最近部件 <strong>{previewData.limiting_link}</strong> · 距你 {Number.isFinite(wallCm) ? wallCm.toFixed(1) : "35.0"} cm 右墙约{" "}
                <strong>{((previewData.clearance_mm + ((Number.isFinite(wallCm) ? wallCm * 10 : 350) - 340)) / 10).toFixed(1)} cm</strong>
                （距软件 340 mm 警戒面 {Math.floor(previewData.clearance_mm)} mm）
                {previewData.q_act_deg?.length === 6 ? ` · 当前角度 [${previewData.q_act_deg.join("°, ")}°]` : ""}
              </div>
              <div className={previewData.collision ? "rb-text-danger" : ""}>
                自碰撞检查：
                {previewData.collision
                  ? (previewData.folded_start_hint
                      ? "折叠停放位附近（link2/link5 仅模型凸包微接触，启动标定就绪时会自动抬离，无需手动掰起）"
                      : `${previewData.collision}，请调整姿态后再使能。`)
                  : "未检测到模型自碰撞"}
                {" · "}
                就绪路径：{previewData.wall_clear ? "在边界内" : "余量不足"}
              </div>
              <div className={previewData.brake_probe_clearance_ok ? "" : "rb-text-danger"}>
                第 2 步自测净空：
                {previewData.brake_probe_clearance_ok
                  ? `净空充足（将沿远离右墙方向微转 J1 ${previewData.brake_probe_direction === -1 ? "负方向" : "正方向"}）`
                  : previewData.brake_probe_hint || "净空不足，请调整姿态"}
              </div>
            </div>
          )}
        </div>

        {/* Step 2: Optional automated away-from-wall J1 brake self-test */}
        <details style={{ marginTop: 8, padding: 10, borderRadius: 8, border: "1px solid rgba(148,163,184,0.35)" }}>
          <summary style={{ cursor: "pointer", fontWeight: 600 }}>
            第 2 步（可选）：远离右墙的一键制动自测（不测也可直接使用下方保守参数保存）
          </summary>
          <div className="rb-muted" style={{ marginTop: 4 }}>
            仅让底座 J1 沿远离右墙方向低速轻转约 9°～15° 并主动刹停，J2～J6 原地不动，约 2 秒完成。
            开始前请确认机械臂转动方向净空、且现场急停触手可及。
          </div>
          <div style={{ marginTop: 6, display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <button
              type="button"
              className="rb-btn rb-btn-primary"
              disabled={!!probeBlocked || probeRunning || busy}
              onClick={() => void startProbe()}
            >
              {probeRunning ? "制动自测执行中…" : "开始远离右墙的一键制动自测"}
            </button>
            {probeRunning && (
              <button type="button" className="rb-btn" style={{ color: "#dc2626" }} onClick={() => void stopProbe()}>
                立即停止自测
              </button>
            )}
            {probeBlocked && <span className="rb-muted">{probeBlocked}</span>}
          </div>
          {probeRunning && probeResult && (
            <div style={{ marginTop: 4 }}>
              正在{probeResult.phase === "brake" ? "执行受控刹停并采样" : "向远离右墙方向低速轻转"} · 已转 {probeResult.stroke_deg ?? 0}° · 距警戒面最近{" "}
              {probeResult.min_clearance_mm ?? "—"} mm
            </div>
          )}
          {probeErr && <div className="rb-text-danger" style={{ marginTop: 4 }}>{probeErr}</div>}
          {probeResultValid && probeResult && (
            <div style={{ marginTop: 6, padding: "6px 8px", borderRadius: 6, background: "rgba(34,197,94,0.12)" }}>
              实测完成：J1 轻转 {probeResult.stroke_deg}°（峰值速度 {probeResult.v_peak_rad_s} rad/s），刹停用时 {probeResult.stop_time_ms} ms，
              全程距 340 mm 警戒面最近 {probeResult.min_clearance_mm} mm。已自动填入保守参数：延迟上界{" "}
              <strong>{Math.round((probeResult.recommended_latency_s ?? 0) * 1000)} ms</strong>，减速度下界{" "}
              <strong>{probeResult.recommended_min_decel_rad_s2} rad/s²</strong>。
            </div>
          )}
        </details>

        {/* Step 3: Disable & save */}
        <div style={{ marginTop: 8, padding: 10, borderRadius: 8, border: "1px solid rgba(148,163,184,0.35)" }}>
          <strong>第 3 步 · 确认并保存验收记录</strong>
          {safety.motors_enabled && (
            <div
              style={{
                marginTop: 4,
                padding: "6px 8px",
                borderRadius: 6,
                background: "rgba(245,158,11,0.15)",
              }}
            >
              系统规定仅在失能状态下可写入验收记录：请先用手轻托住机械臂，再点击左侧安全栏的「失能」，然后勾选下方确认并保存。
            </div>
          )}
          <div style={{ marginTop: 6 }}>
            当前待保存参数：向内余量 <strong>{values[0] || "—"} mm</strong> · 延迟上界{" "}
            <strong>{values[1] || "—"} ms</strong> · 减速度下界 <strong>{values[2] || "—"} rad/s²</strong>
          </div>
          <fieldset disabled={Boolean(saveBlocked) || busy} style={{ border: 0, padding: 0, margin: "6px 0 0" }}>
            {checks.map((label, i) => (
              <label key={label} style={{ display: "block", margin: "5px 0" }}>
                <input
                  type="checkbox"
                  checked={confirmed[i]}
                  onChange={(e) => setConfirmed(confirmed.map((v, k) => (k === i ? e.target.checked : v)))}
                />{" "}
                {label}
              </label>
            ))}
            <button
              type="button"
              className="rb-btn rb-btn-primary"
              disabled={!ready || !!saveBlocked || busy}
              onClick={() => void save()}
            >
              {busy ? "正在核对装配…" : "确认并保存右侧墙面验收"}
            </button>
          </fieldset>
          {saveBlocked && <div className="rb-muted" style={{ marginTop: 4 }}>{saveBlocked}</div>}
        </div>

        {/* Collapsed Advanced manual override */}
        <details style={{ marginTop: 8 }}>
          <summary style={{ cursor: "pointer" }}>高级：手动输入实测参数（供专业复核）</summary>
          <div className="rb-muted" style={{ marginTop: 4 }}>
            仅由专业人员手动覆写以下三项。严禁直接填写输入范围端点值代替现场实测。
          </div>
          <div style={{ overflowWrap: "anywhere", marginTop: 4 }}>
            装配签名 <code>{signature || "—"}</code>
          </div>
          <fieldset disabled={Boolean(saveBlocked) || busy} style={{ border: 0, padding: 0, margin: "8px 0" }}>
            <div className="rb-row" style={{ gap: 10, flexWrap: "wrap" }}>
              {["向内余量 mm（≥20 且 <340）", "延迟上界 ms（25～500）", "带载减速度下界 rad/s²（>0 且 ≤4）"].map(
                (label, i) => (
                  <label key={label} className="rb-field" style={{ flex: "1 1 170px" }}>
                    {label}
                    <input
                      type="number"
                      className="rb-input"
                      step="any"
                      placeholder="填写实测值"
                      value={values[i]}
                      onChange={(e) => {
                        setMessage("");
                        setAdvancedEdited(true);
                        setConfirmed([false, false, false]);
                        setValues(values.map((v, k) => (k === i ? e.target.value : v)));
                      }}
                    />
                  </label>
                )
              )}
            </div>
          </fieldset>
          <details style={{ margin: "4px 0" }}>
            <summary>手动实测参考公式</summary>
            <ol style={{ margin: "4px 0 6px 18px", padding: 0 }}>
              <li>向内余量 margin_m（mm）：包含模型偏差、相机支架、线缆折弯、全开夹爪与安全余量（≥20 mm 且 &lt;340 mm）。</li>
              <li>延迟上界 latency_s（ms）：本机控制周期、CAN 通信与停机链路最坏端到端延迟上界（25～500 ms）。</li>
              <li>带载减速度下界 min_decel_rad_s2（rad/s²）：按 <code>a = v / Δt</code> 或 <code>a = v² / (2·Δθ)</code> 取最保守下界（&gt;0 且 ≤4 rad/s²）。</li>
            </ol>
          </details>
        </details>
      </details>
    </section>
  );
}
