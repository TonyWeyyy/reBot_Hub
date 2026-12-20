import React, { useCallback, useEffect, useState } from "react";
import { Activity, Camera, CheckCircle2, Crosshair, Download, Hand, Play, RotateCcw, Scale, Sliders, Upload } from "lucide-react";
import type { ConfirmDialogOptions } from "@rebot/ui-kit";
import type {
  CalibrationFreshness,
  ExecutionMode,
  GravityCompTestStatus,
  HandEyeCalibSummary,
  HandEyeMode,
  HandEyeSessionState,
  HybridTaskGraphSpec,
  ReBotClient,
} from "@rebot/protocol-sdk";
import { HandEyeLiveMonitor } from "./HandEyeLiveMonitor";

interface GuidedCalibrationCenterProps {
  client: ReBotClient;
  executionMode: ExecutionMode;
  backend?: string;
  robotId?: string;
  liveCompanionSamples: number;
  liveSamplesByMode?: { eye_in_hand: number; eye_to_hand: number };
  liveSamplesByCam?: Record<string, number>;
  liveArucoByCam?: Record<string, number>;
  handeyeSession?: HandEyeSessionState;
  refreshKey?: number;
  onRunAutoGraph?: (graph: HybridTaskGraphSpec) => Promise<void>;
  onConfirm?: (options: ConfirmDialogOptions) => Promise<boolean>;
  onHandEyeSessionUpdate?: (next: HandEyeSessionState) => void;
}

const DEFAULT_CAMERA_OPTIONS: Record<HandEyeMode, Array<{ cam_id: string; label: string }>> = {
  eye_in_hand: [{ cam_id: "wrist_rgbd", label: "腕部相机 (wrist_rgbd)" }],
  eye_to_hand: [
    { cam_id: "front_rgb", label: "前置相机 (front_rgb)" },
    { cam_id: "side_rgb", label: "侧视相机 (side_rgb)" },
  ],
};

function formatApiErr(err: unknown): string {
  const raw = err instanceof Error ? err.message : String(err);
  try {
    const idx = raw.indexOf("{");
    if (idx >= 0) {
      const parsed = JSON.parse(raw.slice(idx)) as { detail?: string };
      if (parsed.detail) return parsed.detail;
    }
  } catch {
    /* keep raw */
  }
  return raw;
}

export const GuidedCalibrationCenter: React.FC<GuidedCalibrationCenterProps> = ({
  client,
  executionMode,
  backend = "mujoco",
  robotId = "b601_rs_primary",
  liveCompanionSamples,
  liveSamplesByMode,
  liveSamplesByCam,
  liveArucoByCam,
  handeyeSession,
  refreshKey = 0,
  onRunAutoGraph,
  onConfirm,
  onHandEyeSessionUpdate,
}) => {
  const [freshness, setFreshness] = useState<CalibrationFreshness | null>(null);
  const [isMockSensors, setIsMockSensors] = useState<boolean>(true);
  const [busy, setBusy] = useState("");
  const [levels, setLevels] = useState<Awaited<ReturnType<ReBotClient["getCalibrationStatus"]>>["v13_levels"]>();
  const [touchStep, setTouchStep] = useState("tare");
  const [tactileMsg, setTactileMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [gravityMsg, setGravityMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [stage1Preset, setStage1Preset] = useState<"quick" | "standard" | "thorough">("standard");
  const [dynMsg, setDynMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [dynStep, setDynStep] = useState<0 | 1 | 2>(0);
  const [dynStatus, setDynStatus] = useState<GravityCompTestStatus | null>(null);
  const [fricScalePct, setFricScalePct] = useState<number>(0);
  const [npzImportPath, setNpzImportPath] = useState<string>("");
  const [npzMsg, setNpzMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [handeyeMsg, setHandeyeMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [handeyeMode, setHandeyeMode] = useState<HandEyeMode>("eye_in_hand");
  const [handeyeCamId, setHandeyeCamId] = useState<string>("wrist_rgbd");
  const [cameraOptions, setCameraOptions] =
    useState<Record<HandEyeMode, Array<{ cam_id: string; label: string }>>>(DEFAULT_CAMERA_OPTIONS);
  const [samplesByMode, setSamplesByMode] = useState<{ eye_in_hand: number; eye_to_hand: number }>({
    eye_in_hand: liveCompanionSamples,
    eye_to_hand: 0,
  });
  const [samplesByCam, setSamplesByCam] = useState<Record<string, number>>({});
  const [arucoByCam, setArucoByCam] = useState<Record<string, number>>({});
  const [savedHandeye, setSavedHandeye] = useState<Record<string, HandEyeCalibSummary>>({});

  const load = useCallback(async () => {
    try {
      const res = await client.getCalibrationStatus();
      setFreshness(res.calibration_status);
      setLevels(res.v13_levels);
      setTouchStep(res.tactile_step || "tare");
      if (typeof res.mock_sensors === "boolean") {
        setIsMockSensors(res.mock_sensors);
      }
      if (res.handeye_samples_by_mode) {
        setSamplesByMode(res.handeye_samples_by_mode);
      } else {
        setSamplesByMode((prev) => ({ ...prev, eye_in_hand: res.handeye_samples }));
      }
      if (res.handeye_samples_by_cam) setSamplesByCam(res.handeye_samples_by_cam);
      if (res.aruco_detected_by_cam) setArucoByCam(res.aruco_detected_by_cam);
      if (res.handeye_calibrations) {
        setSavedHandeye(res.handeye_calibrations);
      }
      if (res.camera_options) {
        setCameraOptions(res.camera_options);
      }
      try {
        const gstat = await client.getGravityCompTestStatus();
        setDynStatus(gstat);
        setFricScalePct(Math.round(((gstat.free_teach_fric_assist_scale ?? 0) as number) * 100));
      } catch {
        /* RT dynamics telemetry optional during warmup */
      }
    } catch {
      /* gateway warming up */
    }
  }, [client]);

  useEffect(() => {
    void load();
  }, [load, refreshKey]);

  useEffect(() => {
    if (liveSamplesByMode) {
      setSamplesByMode(liveSamplesByMode);
    } else {
      setSamplesByMode((prev) => ({ ...prev, eye_in_hand: liveCompanionSamples }));
    }
    if (liveSamplesByCam) setSamplesByCam(liveSamplesByCam);
    if (liveArucoByCam) setArucoByCam(liveArucoByCam);
  }, [liveCompanionSamples, liveSamplesByMode, liveSamplesByCam, liveArucoByCam]);

  const currentCamOptions = cameraOptions[handeyeMode] || DEFAULT_CAMERA_OPTIONS[handeyeMode];
  useEffect(() => {
    if (!currentCamOptions.some((c) => c.cam_id === handeyeCamId) && currentCamOptions[0]) {
      setHandeyeCamId(currentCamOptions[0].cam_id);
    }
  }, [handeyeMode, currentCamOptions, handeyeCamId]);

  const activeSampleCount = samplesByCam[handeyeCamId] ?? samplesByMode[handeyeMode] ?? 0;
  const activeArucoCount = arucoByCam[handeyeCamId] ?? 0;
  const isEth = handeyeMode === "eye_to_hand";
  const targetTransformLabel = isEth ? "T_cam2base" : "T_cam2tcp";

  const effectiveSession: HandEyeSessionState = handeyeSession ?? {
    active: false,
    stage: "idle",
    mode: handeyeMode,
    cam_id: handeyeCamId,
    workflow_mode: "manual",
    marker_size_m: 0.05,
    aruco_dict: "DICT_4X4_50",
    drag_active: false,
    auto_running: false,
    samples: [],
    sample_count: activeSampleCount,
    valid_count: activeArucoCount,
  };

  useEffect(() => {
    if (handeyeSession?.active) {
      setHandeyeMode(handeyeSession.mode);
      if (handeyeSession.cam_id) setHandeyeCamId(handeyeSession.cam_id);
    }
  }, [handeyeSession?.active, handeyeSession?.mode, handeyeSession?.cam_id]);

  return (
    <div className="rb-stack">
      {effectiveSession.active && (
        <HandEyeLiveMonitor
          client={client}
          session={effectiveSession}
          executionMode={executionMode}
          backend={backend}
          onSessionUpdate={onHandEyeSessionUpdate}
          onSolved={(res) => {
            if (res.calibration_status) setFreshness(res.calibration_status);
            if (res.handeye_calibrations) setSavedHandeye(res.handeye_calibrations);
            void load();
          }}
          onConfirmStartAuto={
            onConfirm
              ? () =>
                  onConfirm({
                    title: `启动自动 8 视角${isEth ? "眼在手外 (ETH)" : "眼在手上 (EIH)"}手眼标定`,
                    badge: `48V REAL · ${handeyeCamId}`,
                    tone: "danger",
                    description: isEth
                      ? "请确认 ArUco 标定板已固定在机械臂末端并朝向外部相机，周围 0.6 m 净空。"
                      : "请先将 ArUco 标定板放到机械臂正前方约 40 cm 左右的桌面（平放无反光），周围 0.6 m 净空。",
                    checklist: [
                      "已点击左侧「使能」且机械臂周围净空",
                      "已在上方实时画面中确认 ArUco 标定板检出绿框",
                      "手边备好急停（F12 / 左侧红色 E-STOP）",
                    ],
                    confirmLabel: "确认开始自动标定",
                  })
              : undefined
          }
        />
      )}

      <div className="rb-card">
        <div className="rb-card-head">
          <span className="rb-card-title">
            <Crosshair size={14} className="rb-text-accent" />
            三合一硬件引导标定中心（SEN0705 触觉 · 重力摩擦 SysID · EIH/ETH 手眼 AX=XB）
          </span>
          {freshness && (
            <div className="rb-row" style={{ gap: 5 }}>
              {!effectiveSession.active && (
                <button
                  type="button"
                  className="rb-mini-btn"
                  onClick={async () => {
                    try {
                      const r = await client.updateHandEyeSession({
                        active: true,
                        stage: "calibrate",
                        mode: handeyeMode,
                        cam_id: handeyeCamId,
                      });
                      onHandEyeSessionUpdate?.(r.handeye_session);
                    } catch (err) {
                      setTactileMsg({ ok: false, text: `打开手眼实时画面失败: ${formatApiErr(err)}` });
                    }
                  }}
                >
                  <Camera size={11} />
                  打开手眼实时画面
                </button>
              )}
              <span className={`rb-pill rb-mono ${freshness.tactile_stale ? "rb-pill-warn" : "rb-pill-ok"}`}>
                触觉 {freshness.tactile_stale ? "待标" : "OK"}
              </span>
              <span className={`rb-pill rb-mono ${freshness.gravity_stale ? "rb-pill-warn" : "rb-pill-ok"}`}>
                重力 {freshness.gravity_stale ? "待标" : "OK"}
              </span>
              <span className={`rb-pill rb-mono ${freshness.handeye_stale ? "rb-pill-warn" : "rb-pill-ok"}`}>
                手眼 {freshness.handeye_stale ? "待标" : "OK"}
              </span>
            </div>
          )}
        </div>

      <div className="rb-mlrl-grid-2" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))" }}>
        {/* 1. Tactile Zero Calibration */}
        <div className="rb-sparkline-box" style={{ flex: "1 1 auto", gap: 8 }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <span style={{ fontWeight: 600, fontSize: 12.5, display: "inline-flex", alignItems: "center", gap: 5 }}>
              <Hand size={13} className="rb-text-accent" />
              SEN0705 触觉归零
            </span>
            <span className="rb-pill rb-mono">L1–L6</span>
          </div>
          <span className="rb-muted" style={{ fontSize: 11.5 }}>
            {levels ? "V13.1 · 2026-12-18 · 左增益 0.8561 / 右增益 1.1681 · 50 Hz" : "双指 4×8 空载归零"}
          </span>
          {levels && <table style={{fontSize:11, textAlign:"left"}}><caption>目标 / 单点峰值 / 保持上限 · ADC</caption>
            <thead><tr><th>档位</th><th>接触</th><th>标定值</th><th>执行值</th></tr></thead>
            <tbody>{Object.entries(levels).map(([id,l]) => <tr key={id}>
              <td>{id.slice(0,2)}</td><td>{l.touch}</td><td>{l.raw.join(" / ")}</td>
              <td className={l.limited ? "rb-text-warn" : ""}>{l.effective.join(" / ")} {l.limited && "受限"}</td>
            </tr>)}</tbody></table>}
          <span className="rb-muted" style={{fontSize: 11.5}}>
            {isMockSensors ? "模拟采样，不验证真机触觉。" : "请确保电机失能、机械臂有支撑，按提示核验。"}
          </span>
          <button
            className="rb-btn"
            disabled={Boolean(busy)}
            onClick={async () => {
              setBusy("tactile");
              setTactileMsg(null);
              try {
                const res = await client.calibrateTactile(touchStep === "done" ? "tare" : touchStep);
                setTouchStep(res.next_step);
                setFreshness(res.calibration_status);
                setTactileMsg({
                  ok: true,
                  text: res.next_step === "done" ? "完成 · 基底噪声 " + res.noise_floor_adc.toFixed(2) + " ADC" :
                    "请持续轻按" + (res.next_step === "left" ? "左" : "右") + "指尖，保持另一侧无接触。",
                });
              } catch (err) {
                setTactileMsg({ ok: false, text: formatApiErr(err) });
                try {
                  const st = await client.getCalibrationStatus();
                  if (st.tactile_step) setTouchStep(st.tactile_step);
                  if (st.calibration_status) setFreshness(st.calibration_status);
                } catch {
                  setTouchStep("tare");
                }
              } finally {
                setBusy("");
              }
            }}
          >
            <CheckCircle2 size={12} />
            {busy === "tactile" ? "采集中..." : touchStep === "left" ? "核验左指尖" : touchStep === "right" ? "核验右指尖" : "执行触觉空载归零"}
          </button>
          {(touchStep === "left" || touchStep === "right") && (
            <button
              className="rb-mini-btn"
              disabled={Boolean(busy)}
              onClick={() => { setTouchStep("tare"); setTactileMsg(null); }}
            >
              重新从空载归零开始
            </button>
          )}
          {tactileMsg && (
            <div className={`rb-mono ${tactileMsg.ok ? "rb-text-ok" : "rb-text-danger"}`} style={{ fontSize: 11 }}>
              {tactileMsg.text}
            </div>
          )}
        </div>

        {/* 2. Stage-1 Static Gravity & Base Regressor SysID */}
        <div className="rb-sparkline-box" style={{ flex: "1 1 auto", gap: 8 }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
            <span style={{ fontWeight: 600, fontSize: 12.5, display: "inline-flex", alignItems: "center", gap: 5 }}>
              <Scale size={13} className="rb-text-accent" />
              阶段一：静态重力基底与静摩擦辨识
            </span>
            <select
              aria-label="Stage-1 扫动预设"
              value={stage1Preset}
              disabled={Boolean(busy)}
              onChange={(e) => setStage1Preset(e.target.value as "quick" | "standard" | "thorough")}
              style={{
                fontSize: 11,
                padding: "2px 6px",
                borderRadius: 6,
                border: "1px solid var(--rb-border)",
                background: "var(--rb-bg-card)",
                color: "var(--rb-fg)",
              }}
            >
              <option value="standard">Standard (40姿态 · 推荐)</option>
              <option value="thorough">Thorough (80姿态 · 高精)</option>
              <option value="quick">Quick (20姿态 · 快测)</option>
            </select>
          </div>
          <span className="rb-muted" style={{ fontSize: 11.5 }}>
            MuJoCo 自碰撞与工作空间预检 → 低刚度 MIT 双向采集 → 精确 10 维 CPQR 基底与 Tukey 抗差 WLS → L0 纯前馈闭环精校 (`static_base_v2`)。
          </span>
          <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
            {onRunAutoGraph && (
              <button
                type="button"
                className="rb-btn rb-btn-primary"
                style={{ flex: 1, justifyContent: "center" }}
                disabled={Boolean(busy)}
                onClick={async () => {
                  const poseCount = stage1Preset === "thorough" ? 80 : stage1Preset === "quick" ? 20 : 40;
                  if (backend === "real" && executionMode !== "REAL_DRY_RUN" && onConfirm) {
                    const ok = await onConfirm({
                      title: `启动真机阶段一静态重力辨识 (${stage1Preset})`,
                      badge: `48V REAL · ${executionMode}`,
                      tone: "danger",
                      description: `即将使用低刚度 MIT (kp≤50) 沿 MuJoCo 预检无碰撞路径以 ≤0.28 rad/s 遍历 ${poseCount} 组双向姿态，并执行 6 姿 L0 纯 tau_ff 闭环精校。`,
                      checklist: [
                        "已点击左侧「使能」，6 轴电机供电正常",
                        "机械臂工作区周围 0.6 m 净空无障碍物",
                        "手边已备好物理/键盘急停（F12 / 红色 E-STOP）",
                      ],
                      confirmLabel: "确认启动阶段一辨识",
                    });
                    if (!ok) return;
                  }
                  setBusy("auto_gravity");
                  setGravityMsg(null);
                  try {
                    await onRunAutoGraph({
                      graph_id: `auto_gravity_sysid_${Date.now().toString(36)}`,
                      version: "1.0",
                      robot_id: robotId,
                      execution_mode: executionMode,
                      global_safety: { cbf_enabled: false, tactile_guard: false, max_speed_rad_s: 0.3 },
                      nodes: [
                        {
                          id: "move_ready",
                          kind: "action",
                          plugin: "teleop.move_ready",
                          params: { max_speed_rad_s: 0.3 },
                          breakpoint: false,
                          streaming_nodes: [],
                          next: "auto_gravity_sysid",
                        },
                        {
                          id: "auto_gravity_sysid",
                          kind: "action",
                          plugin: "calibration.auto_gravity_friction",
                          params: {
                            max_speed_rad_s: 0.28,
                            preset: stage1Preset,
                            num_poses: poseCount,
                            bidirectional: true,
                            use_low_kp_collect: true,
                          },
                          breakpoint: false,
                          streaming_nodes: [],
                        },
                      ],
                    });
                    setGravityMsg({
                      ok: true,
                      text:
                        executionMode === "REAL_DRY_RUN"
                          ? `已生成 ${poseCount} 姿态影子预演（请至「3D 数字孪生」检查轨迹后切换 Step/Auto 实机运行）`
                          : `已下发阶段一（${stage1Preset} · ${poseCount} 姿态）低刚度高精度辨识任务`,
                    });
                  } catch (err) {
                    setGravityMsg({ ok: false, text: formatApiErr(err) });
                  } finally {
                    setBusy("");
                  }
                }}
              >
                <Play size={12} />
                {busy === "auto_gravity"
                  ? "启动中..."
                  : executionMode === "REAL_DRY_RUN"
                  ? `预演 ${stage1Preset} 双向扫动`
                  : `阶段一 ${stage1Preset === "thorough" ? 80 : stage1Preset === "quick" ? 20 : 40} 姿态辨识`}
              </button>
            )}
            <button
              className="rb-btn"
              disabled={Boolean(busy)}
              title="手动拖动机械臂时的即时采集拟合"
              onClick={async () => {
                setBusy("gravity");
                setGravityMsg(null);
                try {
                  const res = await client.calibrateGravity();
                  if (res.calibration_status) setFreshness(res.calibration_status);
                  setGravityMsg({
                    ok: true,
                    text: `完成 · RMSE ${res.residual_rmse_nm.toFixed(4)} Nm · J2 scale=${res.gravity_scale[1]?.toFixed(3)}`,
                  });
                } catch (err) {
                  setGravityMsg({ ok: false, text: formatApiErr(err) });
                } finally {
                  setBusy("");
                }
              }}
            >
              <CheckCircle2 size={12} />
              {busy === "gravity" ? "辨识中..." : "手动瞬时采集"}
            </button>
          </div>
          {gravityMsg && (
            <div className={`rb-mono ${gravityMsg.ok ? "rb-text-ok" : "rb-text-danger"}`} style={{ fontSize: 11 }}>
              {gravityMsg.text}
            </div>
          )}
        </div>

        {/* 2b. Stage-2 Dynamic Excitation + Physically Feasible SDP & Runtime Switches */}
        <div className="rb-sparkline-box" style={{ flex: "1 1 auto", gap: 8 }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
            <span style={{ fontWeight: 600, fontSize: 12.5, display: "inline-flex", alignItems: "center", gap: 5 }}>
              <Activity size={13} className="rb-text-accent" />
              阶段二：动态 C² 傅里叶激励与 SDP 全动力学辨识
            </span>
            <span className={`rb-pill rb-mono ${dynStatus?.pi_phys_active ? "rb-pill-ok" : ""}`}>
              {dynStatus?.pi_phys_active ? "PI_PHYS ACTIVE" : "SDP M(q)≻0"}
            </span>
          </div>
          <span className="rb-muted" style={{ fontSize: 11.5 }}>
            锁定阶段一重力，三步安全流程运行多段傅里叶激励并求解物理可行伪惯性 SDP（保障全工作区 M(q) ≻ 0，驱动 GMO / OSC / 轨道前馈）。
          </span>
          {onRunAutoGraph && (
            <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
              <button
                type="button"
                className="rb-btn rb-btn-primary"
                style={{ flex: "1 1 130px", justifyContent: "center" }}
                disabled={Boolean(busy)}
                onClick={async () => {
                  setBusy("dyn_preflight");
                  setDynMsg(null);
                  try {
                    await onRunAutoGraph({
                      graph_id: `dyn_sdp_preflight_${Date.now().toString(36)}`,
                      version: "1.0",
                      robot_id: robotId,
                      execution_mode: executionMode,
                      global_safety: { cbf_enabled: false, tactile_guard: false, max_speed_rad_s: 0.35 },
                      nodes: [
                        {
                          id: "dynamic_sdp_sysid",
                          kind: "action",
                          plugin: "calibration.dynamic_sdp_sysid",
                          params: { phase: "preflight" },
                          breakpoint: false,
                          streaming_nodes: [],
                        },
                      ],
                    });
                    setDynStep((prev) => (prev < 1 ? 1 : prev));
                    setDynMsg({ ok: true, text: "① 离线安全预检已启动，请确认无自碰撞后进入 ② 0.5x 半速试跑" });
                  } catch (err) {
                    setDynMsg({ ok: false, text: formatApiErr(err) });
                  } finally {
                    setBusy("");
                  }
                }}
              >
                <Play size={12} />
                {busy === "dyn_preflight" ? "预检中..." : "① 离线安全预检"}
              </button>
              <button
                type="button"
                className="rb-btn"
                style={{ flex: "1 1 130px", justifyContent: "center" }}
                disabled={Boolean(busy) || dynStep < 1 || executionMode === "REAL_DRY_RUN"}
                title={executionMode === "REAL_DRY_RUN" ? "请先退出 REAL_DRY_RUN 后再执行真机半速试跑" : "需先完成 ① 离线安全预检"}
                onClick={async () => {
                  if (backend === "real" && onConfirm) {
                    const ok = await onConfirm({
                      title: "启动阶段二 0.5x 半速试跑",
                      badge: `48V REAL · ${executionMode}`,
                      tone: "danger",
                      description: "以 0.5x 速度实机预演动态傅里叶轨迹，验证跟随与碰撞边界（本次不写入辨识参数）。",
                      checklist: [
                        "已完成 ① 离线安全预检且自碰撞违例数为 0",
                        "机械臂周围 0.8 m 完全净空且急停就绪",
                      ],
                      confirmLabel: "确认 0.5x 半速试跑",
                    });
                    if (!ok) return;
                  }
                  setBusy("dyn_half");
                  setDynMsg(null);
                  try {
                    await onRunAutoGraph({
                      graph_id: `dyn_sdp_half_${Date.now().toString(36)}`,
                      version: "1.0",
                      robot_id: robotId,
                      execution_mode: executionMode,
                      global_safety: { cbf_enabled: false, tactile_guard: false, max_speed_rad_s: 0.75 },
                      nodes: [
                        {
                          id: "dynamic_sdp_sysid",
                          kind: "action",
                          plugin: "calibration.dynamic_sdp_sysid",
                          params: { phase: "half_speed_test", speed_scale: 0.5 },
                          breakpoint: false,
                          streaming_nodes: [],
                        },
                      ],
                    });
                    setDynStep(2);
                    setDynMsg({ ok: true, text: "② 0.5x 半速试跑已下发，确认平稳通过后可执行 ③ 1.0x 正式采集+SDP" });
                  } catch (err) {
                    setDynMsg({ ok: false, text: formatApiErr(err) });
                  } finally {
                    setBusy("");
                  }
                }}
              >
                ② 0.5x 半速试跑
              </button>
              <button
                type="button"
                className="rb-btn"
                style={{ flex: "1 1 150px", justifyContent: "center" }}
                disabled={Boolean(busy) || dynStep < 2 || executionMode === "REAL_DRY_RUN"}
                title={executionMode === "REAL_DRY_RUN" ? "请先切换非 Dry-Run 模式" : "需先完成 ① 预检与 ② 半速试跑"}
                onClick={async () => {
                  if (backend === "real" && onConfirm) {
                    const ok = await onConfirm({
                      title: "启动阶段二 1.0x 正式激励与 SDP 辨识",
                      badge: `48V REAL · ${executionMode}`,
                      tone: "danger",
                      description: "即将连续采集 train + val 多段激励轨迹并求解 6-DoF 伪惯性 SDP（锁定阶段一重力），校验通过后热加载至 L0 RT。",
                      checklist: [
                        "已完成 ① 预检与 ② 0.5x 半速试跑且无异常震荡",
                        "工作空间 0.8 m 净空，物理急停触手可及",
                      ],
                      confirmLabel: "确认 1.0x 正式辨识",
                    });
                    if (!ok) return;
                  }
                  setBusy("dyn_full");
                  setDynMsg(null);
                  try {
                    await onRunAutoGraph({
                      graph_id: `dyn_sdp_full_${Date.now().toString(36)}`,
                      version: "1.0",
                      robot_id: robotId,
                      execution_mode: executionMode,
                      global_safety: { cbf_enabled: false, tactile_guard: false, max_speed_rad_s: 1.35 },
                      nodes: [
                        {
                          id: "dynamic_sdp_sysid",
                          kind: "action",
                          plugin: "calibration.dynamic_sdp_sysid",
                          params: { phase: "full_collect_and_id", speed_scale: 1.0, apply_to_rt: true },
                          breakpoint: false,
                          streaming_nodes: [],
                        },
                      ],
                    });
                    setDynMsg({ ok: true, text: "③ 1.0x 正式采集与 SDP 求解任务已下发，请在「混合任务图」查看进度" });
                  } catch (err) {
                    setDynMsg({ ok: false, text: formatApiErr(err) });
                  } finally {
                    setBusy("");
                  }
                }}
              >
                ③ 1.0x 正式采集+SDP
              </button>
            </div>
          )}
          {dynMsg && (
            <div className={`rb-mono ${dynMsg.ok ? "rb-text-ok" : "rb-text-danger"}`} style={{ fontSize: 11 }}>
              {dynMsg.text}
            </div>
          )}

          {/* Runtime switches + FreeTeach friction assist (strictly skips J1) + .npz interop */}
          <div style={{ borderTop: "1px dashed var(--rb-border)", paddingTop: 8, display: "flex", flexDirection: "column", gap: 6 }}>
            <div className="rb-row" style={{ gap: 10, flexWrap: "wrap", alignItems: "center", fontSize: 11.5 }}>
              <span style={{ display: "inline-flex", alignItems: "center", gap: 4, fontWeight: 600 }}>
                <Sliders size={12} className="rb-text-accent" /> RT 动力学开关:
              </span>
              <label style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={Boolean(dynStatus?.dynamics_identified_enable)}
                  disabled={Boolean(busy)}
                  onChange={async (e) => {
                    const checked = e.target.checked;
                    setBusy("dyn_rt");
                    try {
                      const next = await client.updateDynamicsRuntime({ dynamics_identified_enable: checked, persist: true });
                      setDynStatus(next);
                      setDynMsg({ ok: true, text: `GMO/OSC 辨识惯量 M(q)/C(q,qd) 已${checked ? "启用" : "关闭"}` });
                    } catch (err) {
                      setDynMsg({ ok: false, text: formatApiErr(err) });
                    } finally {
                      setBusy("");
                    }
                  }}
                />
                GMO/OSC 启用 SDP 惯量
              </label>
              <label style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={Boolean(dynStatus?.traj_dyn_ff_enable)}
                  disabled={Boolean(busy)}
                  onChange={async (e) => {
                    const checked = e.target.checked;
                    setBusy("dyn_rt");
                    try {
                      const next = await client.updateDynamicsRuntime({ traj_dyn_ff_enable: checked, persist: true });
                      setDynStatus(next);
                      setDynMsg({ ok: true, text: `TRAJ_TRACK 动态前馈已${checked ? "启用" : "关闭"}` });
                    } catch (err) {
                      setDynMsg({ ok: false, text: formatApiErr(err) });
                    } finally {
                      setBusy("");
                    }
                  }}
                />
                TRAJ_TRACK 惯性+摩擦前馈
              </label>
            </div>

            <div className="rb-row" style={{ gap: 8, alignItems: "center", fontSize: 11.5 }}>
              <span className="rb-muted" style={{ minWidth: 160 }}>
                自由拖动库仑摩擦助力 (0–40%, 跳过 J1): <strong className="rb-mono">{fricScalePct}%</strong>
              </span>
              <input
                type="range"
                min={0}
                max={40}
                step={5}
                value={fricScalePct}
                disabled={Boolean(busy)}
                onChange={(e) => setFricScalePct(Number(e.target.value))}
                style={{ flex: 1 }}
              />
              <button
                type="button"
                className="rb-btn"
                disabled={Boolean(busy)}
                onClick={async () => {
                  setBusy("dyn_fric");
                  try {
                    const next = await client.updateDynamicsRuntime({
                      free_teach_fric_assist_scale: fricScalePct / 100,
                      persist: true,
                    });
                    setDynStatus(next);
                    setDynMsg({ ok: true, text: `自由拖动 J2–J6 摩擦助力已设为 ${fricScalePct}%（J1 严格置零）` });
                  } catch (err) {
                    setDynMsg({ ok: false, text: formatApiErr(err) });
                  } finally {
                    setBusy("");
                  }
                }}
              >
                应用助力
              </button>
            </div>

            <div className="rb-row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              <input
                type="text"
                value={npzImportPath}
                onChange={(e) => setNpzImportPath(e.target.value)}
                placeholder="外部 .npz 路径（rebot_parameter_identify 静态或动力学 .npz）"
                style={{
                  flex: "1 1 200px",
                  fontSize: 11,
                  padding: "4px 8px",
                  borderRadius: 6,
                  border: "1px solid var(--rb-border)",
                  background: "var(--rb-bg-card)",
                  color: "var(--rb-fg)",
                }}
              />
              <button
                type="button"
                className="rb-btn"
                disabled={Boolean(busy) || !npzImportPath.trim()}
                onClick={async () => {
                  setBusy("npz_import");
                  setNpzMsg(null);
                  try {
                    let res = await client.importDynamicsNpz({ npz_path: npzImportPath.trim(), persist: true });
                    if (!res.ok && res.requires_force_override) {
                      const diffStr = typeof res.max_gravity_diff_nm === "number" ? `${res.max_gravity_diff_nm.toFixed(3)} Nm` : ">0.35 Nm";
                      const confirmed = onConfirm
                        ? await onConfirm({
                            title: "检测到裸臂与带夹爪/相机 URDF 重力差异",
                            badge: `最大差异 ${diffStr}`,
                            tone: "danger",
                            description:
                              res.warning_message ||
                              `待导入 .npz 与当前带末端装配模型的重力力矩最大差异达 ${diffStr}（可能为裸臂辨识结果）。是否仍强制覆盖导入？`,
                            confirmLabel: "确认强制导入并热更新",
                          })
                        : false;
                      if (!confirmed) {
                        setNpzMsg({ ok: false, text: `已取消导入（差异 ${diffStr}，建议重新辨识当前装配模型）` });
                        return;
                      }
                      res = await client.importDynamicsNpz({ npz_path: npzImportPath.trim(), force_override: true, persist: true });
                    }
                    if (res.gravity_comp_test) setDynStatus(res.gravity_comp_test);
                    setNpzMsg({
                      ok: Boolean(res.ok),
                      text: res.ok
                        ? `已导入 ${res.kind || "npz"} · RT=${res.applied_to_rt ? "已热生效" : "仅存储"}`
                        : res.warning_message || "导入失败",
                    });
                  } catch (err) {
                    setNpzMsg({ ok: false, text: formatApiErr(err) });
                  } finally {
                    setBusy("");
                  }
                }}
              >
                <Upload size={12} /> 导入 .npz
              </button>
              <button
                type="button"
                className="rb-btn"
                disabled={Boolean(busy)}
                onClick={async () => {
                  setBusy("npz_export");
                  setNpzMsg(null);
                  try {
                    const res = await client.exportDynamicsNpz();
                    const paths = [res.static_npz_path, res.dynamic_npz_path].filter(Boolean).join(" | ");
                    setNpzMsg({ ok: Boolean(res.ok), text: paths ? `已导出: ${paths}` : "未找到可导出的当前基底/SDP 数据" });
                  } catch (err) {
                    setNpzMsg({ ok: false, text: formatApiErr(err) });
                  } finally {
                    setBusy("");
                  }
                }}
              >
                <Download size={12} /> 导出 .npz
              </button>
            </div>
            {npzMsg && (
              <div className={`rb-mono ${npzMsg.ok ? "rb-text-ok" : "rb-text-danger"}`} style={{ fontSize: 10.5, wordBreak: "break-all" }}>
                {npzMsg.text}
              </div>
            )}
          </div>
        </div>

        {/* 3. Dual-Mode Hand-Eye Calibration (Eye-in-Hand & Eye-to-Hand) */}
        <div className="rb-sparkline-box" style={{ gridColumn: "1 / -1", gap: 8 }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, flexWrap: "wrap" }}>
            <span style={{ fontWeight: 600, fontSize: 12.5, display: "inline-flex", alignItems: "center", gap: 5 }}>
              <Camera size={13} className="rb-text-accent" />
              手眼标定 ({isEth ? "眼在手外 ETH" : "眼在手上 EIH"})
            </span>
            <div className="rb-row" style={{ gap: 5 }}>
              <span className="rb-pill rb-mono">
                {handeyeCamId} 样本 {activeSampleCount}
              </span>
              <span className={`rb-pill rb-mono ${activeArucoCount >= 4 ? "rb-pill-ok" : ""}`}>
                ArUco 检出 {activeArucoCount}/4
              </span>
            </div>
          </div>

          <div className="rb-segmented" style={{ width: "100%" }}>
            <button
              type="button"
              className={`rb-seg-btn ${handeyeMode === "eye_in_hand" ? "active" : ""}`}
              style={{ flex: 1, textAlign: "center" }}
              onClick={() => {
                setHandeyeMode("eye_in_hand");
                setHandeyeMsg(null);
                void client.updateHandEyeSession({ mode: "eye_in_hand" }).then((r) => onHandEyeSessionUpdate?.(r.handeye_session)).catch(() => {});
              }}
            >
              眼在手上 (EIH)
            </button>
            <button
              type="button"
              className={`rb-seg-btn ${handeyeMode === "eye_to_hand" ? "active" : ""}`}
              style={{ flex: 1, textAlign: "center" }}
              onClick={() => {
                setHandeyeMode("eye_to_hand");
                setHandeyeMsg(null);
                void client.updateHandEyeSession({ mode: "eye_to_hand" }).then((r) => onHandEyeSessionUpdate?.(r.handeye_session)).catch(() => {});
              }}
            >
              眼在手外 (ETH)
            </button>
          </div>

          <div className="rb-row" style={{ gap: 6, alignItems: "center" }}>
            <span className="rb-muted" style={{ fontSize: 11, whiteSpace: "nowrap" }}>
              目标相机
            </span>
            <select
              className="rb-select"
              style={{ flex: 1, padding: "4px 24px 4px 8px", fontSize: 11.5 }}
              value={handeyeCamId}
              onChange={(e) => {
                const nextCam = e.target.value;
                setHandeyeCamId(nextCam);
                void client.updateHandEyeSession({ cam_id: nextCam }).then((r) => onHandEyeSessionUpdate?.(r.handeye_session)).catch(() => {});
              }}
            >
              {currentCamOptions.map((c) => (
                <option key={c.cam_id} value={c.cam_id}>
                  {c.label}
                </option>
              ))}
            </select>
          </div>

          <span className="rb-muted" style={{ fontSize: 11.2, lineHeight: 1.4 }}>
            {isEth
              ? "外部相机固定在 Front / Side 三脚架，将 ArUco (DICT_4X4_50) 标定板固定在机械臂末端 → 采集 ≥4 组不同位姿，AX=XB 求解静态 T_cam2base。"
              : "相机固定在腕部法兰，将 ArUco (DICT_4X4_50) 标定板放到机械臂正前方约 40cm 桌面 → 采集 ≥4 组多视角位姿，AX=XB 求解 T_cam2tcp。"}
          </span>

          <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
            <button
              type="button"
              className="rb-btn rb-btn-primary"
              disabled={Boolean(busy) || effectiveSession.auto_running}
              onClick={async () => {
                if (backend === "real" && onConfirm) {
                  const ok = await onConfirm({
                    title: `启动自动 8 视角${isEth ? "眼在手外 (ETH)" : "眼在手上 (EIH)"}手眼标定`,
                    badge: `48V REAL · ${handeyeCamId}`,
                    tone: "danger",
                    description: isEth
                      ? "确认后将以实机连续模式 (REAL_AUTO) 自动运行 8 个非共面视角。请确保 ArUco 标定板已固定在末端夹爪并面向外部相机。"
                      : "确认后将以实机连续模式 (REAL_AUTO) 自动运行 8 个非共面视角。请先将 ArUco 标定板放到机械臂正前方约 40 cm 桌面（平放无反光）。",
                    checklist: [
                      "已放置 4×4 50/60 mm ArUco (DICT_4X4_50) 标定板在相机视野内",
                      "已点击左侧「使能」且桌面与臂展空间净空",
                      "手边备好急停（F12 / 左侧红色 E-STOP）",
                    ],
                    confirmLabel: "确认开始自动标定",
                  });
                  if (!ok) return;
                }
                setBusy("auto_handeye");
                setHandeyeMsg(null);
                try {
                  const targetExecMode: ExecutionMode = backend === "real" ? "REAL_AUTO" : "SIM_RUN";
                  const r = await client.startAutoHandEye({
                    mode: handeyeMode,
                    cam_id: handeyeCamId,
                    marker_size_m: effectiveSession.marker_size_m || 0.05,
                    aruco_dict: effectiveSession.aruco_dict || "DICT_4X4_50",
                    num_poses: 8,
                    max_speed_rad_s: 0.35,
                    execution_mode: targetExecMode,
                    clear_existing: true,
                  });
                  onHandEyeSessionUpdate?.(r.handeye_session);
                  setHandeyeMsg({
                    ok: true,
                    text: `已启动 ${handeyeCamId} 自动 8 视角手眼标定，可在上方实时监控查看采帧与进度`,
                  });
                } catch (err) {
                  setHandeyeMsg({ ok: false, text: formatApiErr(err) });
                } finally {
                  setBusy("");
                }
              }}
            >
              <Play size={12} />
              {effectiveSession.auto_running ? "自动扫拍中..." : "一键自动多视角标定"}
            </button>
            <button
              type="button"
              className="rb-mini-btn"
              disabled={Boolean(busy) || effectiveSession.auto_running}
              title="仅在 3D 数字孪生中预演自动 8 视角扫描轨迹，不动真机"
              onClick={async () => {
                setBusy("auto_handeye_preview");
                setHandeyeMsg(null);
                try {
                  const r = await client.startAutoHandEye({
                    mode: handeyeMode,
                    cam_id: handeyeCamId,
                    marker_size_m: effectiveSession.marker_size_m || 0.05,
                    aruco_dict: effectiveSession.aruco_dict || "DICT_4X4_50",
                    num_poses: 8,
                    max_speed_rad_s: 0.35,
                    execution_mode: "REAL_DRY_RUN",
                    clear_existing: false,
                  });
                  onHandEyeSessionUpdate?.(r.handeye_session);
                  setHandeyeMsg({
                    ok: true,
                    text: `已生成 ${handeyeCamId} 8 视角自动标定 3D 预演轨迹，可在「3D 数字孪生」查看`,
                  });
                } catch (err) {
                  setHandeyeMsg({ ok: false, text: formatApiErr(err) });
                } finally {
                  setBusy("");
                }
              }}
            >
              3D 预演
            </button>
            <button
              type="button"
              className="rb-mini-btn"
              disabled={Boolean(busy)}
              onClick={async () => {
                setBusy("cap");
                setHandeyeMsg(null);
                try {
                  const prefix = isEth ? "eth_pose" : "eih_pose";
                  const r = await client.mobileCaptureCalib(
                    `${prefix}_${activeSampleCount + 1}`,
                    handeyeCamId,
                    handeyeMode
                  );
                  if (r.companion.calib_sample_counts_by_mode) {
                    setSamplesByMode(r.companion.calib_sample_counts_by_mode);
                  }
                  if (r.companion.calib_sample_counts_by_cam) {
                    setSamplesByCam(r.companion.calib_sample_counts_by_cam);
                  }
                  if (r.companion.aruco_detected_counts_by_cam) {
                    setArucoByCam(r.companion.aruco_detected_counts_by_cam);
                  }
                  const det = Boolean(r.marker_detected ?? r.sample?.marker_detected);
                  const mid = r.sample?.marker_id;
                  setHandeyeMsg({
                    ok: det || isMockSensors,
                    text: det
                      ? `已采集位姿 #${r.sample?.sample_idx ?? activeSampleCount + 1} · ArUco ID=${mid ?? 0} 检出${
                          r.sample?.depth_refined ? " (深度增强)" : ""
                        }`
                      : `已采集位姿 #${r.sample?.sample_idx ?? activeSampleCount + 1} · 当前画面未检测到 ArUco 标定板（请调整光照/角度使标定板完全入镜）`,
                  });
                } catch (err) {
                  setHandeyeMsg({ ok: false, text: formatApiErr(err) });
                } finally {
                  setBusy("");
                }
              }}
            >
              + 采集位姿
            </button>
            <button
              type="button"
              className="rb-mini-btn"
              disabled={Boolean(busy) || activeSampleCount === 0}
              title={`清空 ${handeyeCamId} 当前已采集位姿`}
              onClick={async () => {
                setBusy("clear");
                try {
                  const r = await client.clearHandEyeSamples(handeyeMode, handeyeCamId);
                  if (r.handeye_samples_by_mode) {
                    setSamplesByMode(r.handeye_samples_by_mode);
                  }
                  if (r.handeye_samples_by_cam) {
                    setSamplesByCam(r.handeye_samples_by_cam);
                  } else {
                    setSamplesByCam((prev) => ({ ...prev, [handeyeCamId]: 0 }));
                  }
                  setArucoByCam((prev) => ({ ...prev, [handeyeCamId]: 0 }));
                  setHandeyeMsg(null);
                } catch (err) {
                  setHandeyeMsg({ ok: false, text: formatApiErr(err) });
                } finally {
                  setBusy("");
                }
              }}
            >
              <RotateCcw size={11} />
              清空
            </button>
            <button
              type="button"
              className="rb-btn rb-btn-primary"
              style={{ flex: 1, justifyContent: "center" }}
              disabled={Boolean(busy)}
              onClick={async () => {
                setBusy("handeye");
                setHandeyeMsg(null);
                try {
                  const res = await client.solveHandEye({
                    mode: handeyeMode,
                    cam_id: handeyeCamId,
                    auto_sample_if_insufficient: isMockSensors,
                  });
                  if (res.calibration_status) setFreshness(res.calibration_status);
                  if (res.handeye_samples_by_mode) {
                    setSamplesByMode(res.handeye_samples_by_mode);
                  }
                  if (res.handeye_samples_by_cam) {
                    setSamplesByCam(res.handeye_samples_by_cam);
                  }
                  if (res.aruco_detected_by_cam) {
                    setArucoByCam(res.aruco_detected_by_cam);
                  }
                  if (res.handeye_calibrations) {
                    setSavedHandeye(res.handeye_calibrations);
                  }
                  const t = res.transform_4x4;
                  const xyz =
                    Array.isArray(t) && t.length >= 3
                      ? `[${Number(t[0]?.[3] ?? 0).toFixed(3)}, ${Number(t[1]?.[3] ?? 0).toFixed(3)}, ${Number(
                          t[2]?.[3] ?? 0
                        ).toFixed(3)}] m`
                      : "";
                  const srcTag = res.data_source === "real_aruco_3d" ? "REAL ARUCO" : "SIM";
                  setHandeyeMsg({
                    ok: Boolean(res.calibrated),
                    text: `${res.calibrated ? "PASS" : "CHECK"} [${srcTag}] · ${res.mode === "eye_to_hand" ? "ETH" : "EIH"} (${
                      res.cam_id
                    }) · ${res.samples_used} 点 · RMSE ${(res.residual_pos_rmse_m * 1000).toFixed(2)} mm · ${
                      res.transform_name
                    } t=${xyz}`,
                  });
                } catch (err) {
                  setHandeyeMsg({ ok: false, text: formatApiErr(err) });
                } finally {
                  setBusy("");
                }
              }}
            >
              {busy === "handeye" ? "解算中..." : `解算 ${targetTransformLabel}`}
            </button>
          </div>

          {handeyeMsg && (
            <div
              className={`rb-mono ${handeyeMsg.ok ? "rb-text-ok" : "rb-text-danger"}`}
              style={{ fontSize: 11, wordBreak: "break-word" }}
            >
              {handeyeMsg.text}
            </div>
          )}

          {Object.keys(savedHandeye).length > 0 && (
            <div className="rb-row" style={{ gap: 5, flexWrap: "wrap", paddingTop: 2 }}>
              {Object.values(savedHandeye).map((item) => (
                <span
                  key={`${item.mode}_${item.cam_id}`}
                  className={`rb-pill rb-mono ${item.is_simulated ? "" : item.calibrated ? "rb-pill-ok" : "rb-pill-warn"}`}
                  title={`${item.transform_name} · 等级: ${item.grade || "-"} · 路径: ${item.shared_path || "-"} · 更新于 ${item.timestamp_utc}`}
                >
                  {item.mode === "eye_to_hand" ? "ETH" : "EIH"} {item.cam_id}{" "}
                  {(item.residual_pos_rmse_m * 1000).toFixed(1)}mm
                  {item.grade ? ` · ${item.grade}` : ""}
                  {item.is_simulated ? " · SIM" : item.data_source === "real_aruco_3d" ? " · ARUCO" : ""}
                </span>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
    </div>
  );
};
