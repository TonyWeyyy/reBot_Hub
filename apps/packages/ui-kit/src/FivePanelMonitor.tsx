import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  Box,
  Camera,
  Eye,
  Hand,
  Layers,
  LayoutGrid,
  Maximize2,
  RefreshCw,
  RotateCcw,
  RotateCw,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  X,
} from "lucide-react";
import type { ExecutionMode, GraspAlgorithm, HubStateSnapshot, VisionGraspSessionState, VisionGraspSpeed } from "@rebot/protocol-sdk";

interface FivePanelMonitorProps {
  baseUrl?: string;
  snapshot: HubStateSnapshot | null;
  executionMode: ExecutionMode;
  onSelectObjectPrompt: (prompt: string) => void;
  onPointcloudView: (body: Record<string, unknown>) => void;
  onJog: (deltaQ: number[]) => void;
  onScanNow?: () => void;
  onQuickGripper?: (action: "open" | "close") => void;
  visionGraspSession?: VisionGraspSessionState | null;
  onVisionGraspConfigChange?: (patch: {
    conf_threshold?: number;
    grasp_algorithm?: GraspAlgorithm;
    motion_speed?: VisionGraspSpeed;
    use_sidecup?: boolean;
    selected_target?: string;
    destination?: string;
    add_classes?: string[];
    remove_classes?: string[];
    reset_classes?: boolean;
    trigger_redetect?: boolean;
  }) => void;
  onVisionGraspHomeDetect?: () => void;
  onVisionGraspEnterPoseDrag?: () => void;
  onVisionGraspRecordPoseDetect?: () => void;
  onVisionGraspRehearse?: () => void;
}

type MonitorLayoutMode = "balanced" | "focus_rgb" | "focus_pc";

const FORCE_TIERS = [
  { id: "L1_ultra_fragile", short: "L1", label: "极脆", hint: "草莓/豆腐/薄纸杯" },
  { id: "L2_fragile", short: "L2", label: "易碎", hint: "鸡蛋/玻璃杯" },
  { id: "L3_soft", short: "L3", label: "软体", hint: "海绵/香蕉/软袋" },
  { id: "L4_standard", short: "L4", label: "标准", hint: "常规积木/塑料瓶" },
  { id: "L5_heavy", short: "L5", label: "偏重", hint: "陶瓷杯/满水瓶" },
  { id: "L6_firm", short: "L6", label: "强力", hint: "金属件/工具夹持" },
];

const JOINT_ROLES = ["底座偏航", "肩部俯仰", "肘部俯仰", "腕部滚转", "腕部俯仰", "法兰旋转"];
// Exact B601-RS URDF joint limits in degrees: J1 ±160°, J2/J3 [-12°, +180°], J4/J5 ±90°, J6 ±180°
const JOINT_LIMITS_DEG: ReadonlyArray<readonly [number, number]> = [
  [-160, 160],
  [-12, 180],
  [-12, 180],
  [-90, 90],
  [-90, 90],
  [-180, 180],
];
const JOG_STEPS_DEG = [1, 3, 8] as const;

function taxelColor(val: number): string {
  const t = Math.max(0, Math.min(1, val / 600));
  if (t < 0.04) return "var(--tac-empty)";
  if (t < 0.25) return "rgba(59, 130, 246, 0.34)";
  if (t < 0.5) return "rgba(37, 99, 235, 0.62)";
  if (t < 0.72) return "rgba(124, 58, 237, 0.78)";
  if (t < 0.88) return "rgba(168, 85, 247, 0.92)";
  return "rgba(220, 38, 38, 0.92)";
}

export const FivePanelMonitor: React.FC<FivePanelMonitorProps> = React.memo(
  ({
    baseUrl = "",
    snapshot,
    executionMode,
    onSelectObjectPrompt,
    onPointcloudView,
    onJog,
    onScanNow,
    onQuickGripper,
    visionGraspSession,
    onVisionGraspConfigChange,
    onVisionGraspHomeDetect,
    onVisionGraspEnterPoseDrag,
    onVisionGraspRecordPoseDetect,
    onVisionGraspRehearse,
  }) => {
    const js = snapshot?.joint_state;
    const tac = snapshot?.tactile;
    const safety = snapshot?.safety;
    const objs = snapshot?.detected_objects ?? [];
    const vgSess = visionGraspSession ?? snapshot?.vision_grasp_session ?? null;
    const vgCfg = vgSess?.config;
    const [vgToolbarThresh, setVgToolbarThresh] = useState<number | null>(null);
    const [vgClassesOpen, setVgClassesOpen] = useState(false);
    const [vgQuickClass, setVgQuickClass] = useState("");
    const [layoutMode, setLayoutMode] = useState<MonitorLayoutMode>("balanced");
    const [jogStepDeg, setJogStepDeg] = useState<number>(3);
    const [forceHistory, setForceHistory] = useState<number[]>(() => Array(48).fill(0));
    const [imgDims, setImgDims] = useState<{ w: number; h: number }>({ w: 848, h: 480 });
    const [stageDims, setStageDims] = useState<{ w: number; h: number }>({ w: 848, h: 480 });
    const [selectedCamId, setSelectedCamId] = useState<string>("wrist_rgbd");
    const rgbStageRef = useRef<HTMLDivElement | null>(null);
    const lastSeqRef = useRef<number>(-1);

    const cameraTabs = React.useMemo(() => {
      const fromSnap = snapshot?.cameras ?? [];
      if (fromSnap.length > 0) {
        return fromSnap.map((c) => ({
          cam_id: c.cam_id,
          shortLabel:
            c.mount_slot === "wrist" || c.cam_id === "wrist_rgbd"
              ? "Wrist"
              : c.mount_slot === "front" || c.cam_id === "front_rgb"
              ? "Front"
              : c.mount_slot === "side" || c.cam_id === "side_rgb"
              ? "Side"
              : c.cam_id === "overhead_rgb"
              ? "Overhead"
              : c.cam_id,
          role: c.role,
          active: c.active,
        }));
      }
      return [{ cam_id: "wrist_rgbd", shortLabel: "Wrist", role: "eye_in_hand", active: true }];
    }, [snapshot?.cameras]);

    useEffect(() => {
      if (!cameraTabs.some((c) => c.cam_id === selectedCamId) && cameraTabs[0]) {
        setSelectedCamId(cameraTabs[0].cam_id);
      }
    }, [cameraTabs, selectedCamId]);

    useEffect(() => {
      const el = rgbStageRef.current;
      if (!el) return;
      const update = () => {
        const r = el.getBoundingClientRect();
        if (r.width > 0 && r.height > 0) setStageDims({ w: r.width, h: r.height });
      };
      update();
      const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(update) : null;
      ro?.observe(el);
      return () => ro?.disconnect();
    }, [layoutMode]);

    useEffect(() => {
      if (!tac || tac.seq === lastSeqRef.current) return;
      lastSeqRef.current = tac.seq;
      setForceHistory((prev) => [...prev.slice(1), tac.total_force_adc]);
    }, [tac]);

    const estopLatched = Boolean(safety?.estop_latched);
    const m6Latched = Boolean(safety?.m6_fault_latched);
    const isRealBackend = snapshot?.backend === "real";
    const motorsEnabled = Boolean(safety?.motors_enabled);
    const motionBlocked =
      estopLatched || m6Latched || (isRealBackend && !motorsEnabled && executionMode !== "REAL_DRY_RUN");
    const motionBlockedTip = estopLatched
      ? "急停已锁存，请先复位急停后再运动"
      : m6Latched
      ? `M6 伺服保护故障 (${safety?.m6_reason || "fault"})，请先清除故障`
      : isRealBackend && !motorsEnabled && executionMode !== "REAL_DRY_RUN"
      ? "真机 48V 电机当前未使能，请先在左侧安全栏点击「使能」或切换 Dry-Run"
      : "";

    const jogJoint = (idx: number, sign: 1 | -1) => {
      if (motionBlocked) return;
      const dq = [0, 0, 0, 0, 0, 0];
      dq[idx] = Number(((sign * jogStepDeg * Math.PI) / 180).toFixed(4));
      onJog(dq);
    };

    // Exact object-fit:contain image rectangle inside stage so SoM boxes stay pixel-aligned on any aspect ratio
    const imgAspect = imgDims.w / Math.max(1, imgDims.h);
    const stageAspect = stageDims.w / Math.max(1, stageDims.h);
    let drawW = stageDims.w;
    let drawH = stageDims.h;
    let padX = 0;
    let padY = 0;
    if (stageAspect > imgAspect) {
      drawH = stageDims.h;
      drawW = drawH * imgAspect;
      padX = (stageDims.w - drawW) / 2;
    } else {
      drawW = stageDims.w;
      drawH = drawW / imgAspect;
      padY = (stageDims.h - drawH) / 2;
    }
    const isWristView = selectedCamId === "wrist_rgbd";
    const rgbStreamUrl = isWristView
      ? `${baseUrl}/stream/rgb`
      : `${baseUrl}/stream/camera/${encodeURIComponent(selectedCamId)}`;
    const activeCamTab = cameraTabs.find((c) => c.cam_id === selectedCamId);
    const tactileOffline = tac?.sensor_ok === false;
    const gripTempC = js?.t_mos_c?.[6];
    const gripTorqueNm = js?.gripper_torque_nm ?? 0;

    const renderTactilePad = (
      mat: number[][] | undefined,
      label: string,
      forceAdc: number,
      cop: [number, number]
    ) => {
      const rows = mat && mat.length === 4 ? mat : Array.from({ length: 4 }, () => Array(8).fill(0));
      const copLeftPct = Math.max(6, Math.min(94, ((cop[1] + 0.5) / 8) * 100));
      const copTopPct = Math.max(12, Math.min(88, ((cop[0] + 0.5) / 4) * 100));
      return (
        <div className="rb-tac-pad">
          <div className="rb-tac-pad-head rb-mono">
            <span>{label}</span>
            <span>{forceAdc.toFixed(0)} ADC</span>
          </div>
          <div className="rb-tac-grid">
            {rows.flatMap((row, r) =>
              row.map((val, c) => (
                <div
                  key={`${r}_${c}`}
                  className="rb-tac-cell"
                  style={{ background: taxelColor(val) }}
                  title={`(${r},${c}): ${val.toFixed(0)} ADC`}
                />
              ))
            )}
            <div className="rb-tac-cop" style={{ left: `${copLeftPct}%`, top: `${copTopPct}%` }} />
          </div>
        </div>
      );
    };

    const maxForce = Math.max(400, ...forceHistory) * 1.15;
    const sparkCoords = forceHistory.map((v, i) => {
      const x = (i / Math.max(1, forceHistory.length - 1)) * 280;
      const y = 38 - (v / maxForce) * 28;
      return [x, y] as const;
    });
    const sparkLine = sparkCoords.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
    const sparkArea = `0,40 ${sparkLine} 280,40`;

    const gripDeg = js?.gripper_deg ?? 285.2;
    const gripOpenPct = Math.max(0, Math.min(100, Math.round(((gripDeg - 5) / 280) * 100)));

    return (
      <div className="rb-monitor-shell">
        {/* Sleek Optical Command Ribbon */}
        <div className="rb-optical-ribbon">
          <div className="rb-optical-ribbon-left">
            <span className="rb-optical-live-pill rb-mono">
              <span className="rb-live-pulse" />
              OPTICAL TELEMETRY
            </span>
            <span className="rb-pill rb-mono">目标 {objs.length}</span>
            <span className="rb-pill rb-mono">抓姿 {snapshot?.grasp_candidates?.length ?? 0}</span>
            <span className="rb-pill rb-mono">
              <ShieldCheck size={11} className="rb-text-ok" />
              CBF 障碍 {snapshot?.obstacles?.spheres?.length ?? 0}
            </span>
          </div>

          <div className="rb-optical-ribbon-right">
            <div className="rb-seg" role="group" aria-label="五视图排版模式">
              <button
                type="button"
                className={layoutMode === "balanced" ? "active" : ""}
                onClick={() => setLayoutMode("balanced")}
                title="标准非对称五联视图（RGB 主视加宽）"
              >
                <LayoutGrid size={11} />
                标准五联
              </button>
              <button
                type="button"
                className={layoutMode === "focus_rgb" ? "active" : ""}
                onClick={() => setLayoutMode("focus_rgb")}
                title="放大 RGB Set-of-Mark 主视觉"
              >
                <Maximize2 size={11} />
                聚焦 RGB
              </button>
              <button
                type="button"
                className={layoutMode === "focus_pc" ? "active" : ""}
                onClick={() => setLayoutMode("focus_pc")}
                title="放大 3D 点云与候选抓取叉"
              >
                <Box size={11} />
                聚焦点云
              </button>
            </div>
            {onScanNow && (
              <button
                type="button"
                className="rb-btn"
                style={{ padding: "3.5px 9px", fontSize: 11.5 }}
                onClick={onScanNow}
                title="立即触发一次桌面 3D 场景感知与抓姿重算"
              >
                <RefreshCw size={11} />
                刷新识别
              </button>
            )}
          </div>
        </div>

        {/* Live Vision-Grasp Quick Control Bar (Two-Way Synced with Agent & VisualGraspCard) */}
        {vgCfg && (
          <div className="rb-vg-monitor-bar">
            <div className="rb-vg-monitor-row">
              <span className="rb-pill rb-mono">
                <Sparkles size={10} className="rb-text-accent" />
                {vgSess?.detector_backend === "yoloe" ? "YOLOE-26l" : vgSess?.detector_backend || "Detector"}
              </span>

              <div className="rb-segmented" role="group" aria-label="快速切换抓取算法">
                {(["obb", "graspnet", "anygrasp"] as const).map((alg) => {
                  const cap = vgSess?.capabilities?.[alg];
                  const avail = cap ? cap.available : true;
                  return (
                    <button
                      key={alg}
                      type="button"
                      className={`rb-seg-btn ${vgCfg.grasp_algorithm === alg ? "active" : ""}`}
                      style={{ padding: "2px 7px", fontSize: 10.5, display: "inline-flex", alignItems: "center", gap: 4 }}
                      title={cap?.reason || alg.toUpperCase()}
                      onClick={() => onVisionGraspConfigChange?.({ grasp_algorithm: alg })}
                    >
                      <span className={`rb-vg-cap-dot ${avail ? "is-ok" : "is-warn"}`} />
                      {alg === "obb" ? "OBB" : alg === "graspnet" ? "GraspNet" : "AnyGrasp"}
                    </button>
                  );
                })}
              </div>

              <label className="rb-vg-mon-thresh rb-mono" title="实时调节视觉识别置信度阈值">
                <span>Thresh</span>
                <input
                  type="range"
                  min={0.05}
                  max={0.95}
                  step={0.01}
                  value={vgToolbarThresh ?? vgCfg.conf_threshold}
                  onChange={(e) => setVgToolbarThresh(Number(e.target.value))}
                  onPointerUp={() => {
                    if (vgToolbarThresh !== null) {
                      const val = vgToolbarThresh;
                      setVgToolbarThresh(null);
                      onVisionGraspConfigChange?.({ conf_threshold: val });
                    }
                  }}
                  onMouseUp={() => {
                    if (vgToolbarThresh !== null) {
                      const val = vgToolbarThresh;
                      setVgToolbarThresh(null);
                      onVisionGraspConfigChange?.({ conf_threshold: val });
                    }
                  }}
                />
                <span>{(vgToolbarThresh ?? vgCfg.conf_threshold).toFixed(2)}</span>
              </label>

              <button
                type="button"
                className={`rb-chip rb-mono ${vgClassesOpen ? "is-active" : ""}`}
                onClick={() => setVgClassesOpen((v) => !v)}
              >
                类别 ({vgCfg.classes.length})
              </button>

              <select
                className="rb-select rb-mono"
                style={{ fontSize: 10.5, padding: "2px 6px" }}
                title="快速切换视觉抓取运动速度档位"
                value={vgCfg.motion_speed || "standard"}
                onChange={(e) =>
                  onVisionGraspConfigChange?.({
                    motion_speed: e.target.value as VisionGraspSpeed,
                    trigger_redetect: false,
                  })
                }
              >
                <option value="slow">速度: 轻柔 0.25</option>
                <option value="standard">速度: 标准 0.45</option>
                <option value="fast">速度: 高效 0.68</option>
                <option value="turbo">速度: 敏捷 0.90</option>
              </select>

              <div className="rb-row" style={{ gap: 6, marginLeft: "auto" }}>
                {onVisionGraspRehearse && (
                  <button
                    type="button"
                    className="rb-mini-btn"
                    style={{ padding: "3px 9px", fontSize: 11 }}
                    onClick={onVisionGraspRehearse}
                    title="不驱动真机，在 3D 数字孪生中完整预演抓放轨迹并体检"
                  >
                    <Sparkles size={11} />
                    3D 孪生预演
                  </button>
                )}
                {vgSess?.pose_drag_active ? (
                  onVisionGraspRecordPoseDetect && (
                    <button
                      type="button"
                      className="rb-mini-btn rb-btn-primary"
                      style={{ padding: "3px 9px", fontSize: 11 }}
                      onClick={onVisionGraspRecordPoseDetect}
                      title="锁定当前机械臂位姿并记为默认观测位姿，随后自动识别与规划"
                    >
                      锁定记录并识别
                    </button>
                  )
                ) : vgSess?.has_observation_pose ? (
                  <>
                    {onVisionGraspHomeDetect && (
                      <button
                        type="button"
                        className="rb-mini-btn rb-btn-primary"
                        style={{ padding: "3px 9px", fontSize: 11 }}
                        onClick={onVisionGraspHomeDetect}
                        title="移至已记忆的默认观测位姿并执行 YOLOE 识别与抓姿规划"
                      >
                        默认位姿并识别
                      </button>
                    )}
                    {onVisionGraspEnterPoseDrag && (
                      <button
                        type="button"
                        className="rb-mini-btn"
                        style={{ padding: "3px 8px", fontSize: 11 }}
                        onClick={onVisionGraspEnterPoseDrag}
                        title="开启自由拖动重新设定默认观测位姿"
                      >
                        重设位姿
                      </button>
                    )}
                  </>
                ) : (
                  onVisionGraspEnterPoseDrag && (
                    <button
                      type="button"
                      className="rb-mini-btn rb-btn-primary"
                      style={{ padding: "3px 9px", fontSize: 11 }}
                      onClick={onVisionGraspEnterPoseDrag}
                      title="开启重力补偿自由拖动并设定首次视觉观测位姿"
                    >
                      拖动设定位姿
                    </button>
                  )
                )}
              </div>
            </div>

            {vgClassesOpen && (
              <div className="rb-vg-monitor-classes">
                <div className="rb-vg-class-chips">
                  {vgCfg.classes.map((cls) => (
                    <span key={cls} className="rb-vg-class-chip rb-mono">
                      <span>{cls}</span>
                      <button
                        type="button"
                        onClick={() => onVisionGraspConfigChange?.({ remove_classes: [cls] })}
                        title={`移除 ${cls}`}
                      >
                        <X size={10} />
                      </button>
                    </span>
                  ))}
                </div>
                <div className="rb-row" style={{ gap: 5 }}>
                  <input
                    type="text"
                    className="rb-vg-class-input"
                    placeholder="快速添加类别 (英文/中文)"
                    value={vgQuickClass}
                    onChange={(e) => setVgQuickClass(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && vgQuickClass.trim()) {
                        e.preventDefault();
                        const vals = vgQuickClass
                          .split(/[,，、]+/)
                          .map((s) => s.trim())
                          .filter(Boolean);
                        if (vals.length > 0) {
                          onVisionGraspConfigChange?.({ add_classes: vals });
                          setVgQuickClass("");
                        }
                      }
                    }}
                  />
                  <button
                    type="button"
                    className="rb-mini-btn"
                    onClick={() => {
                      const vals = vgQuickClass
                        .split(/[,，、]+/)
                        .map((s) => s.trim())
                        .filter(Boolean);
                      if (vals.length > 0) {
                        onVisionGraspConfigChange?.({ add_classes: vals });
                        setVgQuickClass("");
                      }
                    }}
                  >
                    添加
                  </button>
                  <button
                    type="button"
                    className="rb-mini-btn"
                    onClick={() => onVisionGraspConfigChange?.({ reset_classes: true })}
                  >
                    重置默认
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        {/* 12-Column Asymmetric Flagship Optical Grid */}
        <div className={`rb-five-grid-pro layout-${layoutMode}`}>
          {/* 1. RGB Set-of-Mark Optical Hero Stage */}
          <section className="rb-stream-card rb-panel-rgb">
            <div className="rb-stream-head">
              <span className="rb-card-title">
                <Camera size={13} className="rb-text-accent" />
                RGB 视觉 · Set-of-Mark
              </span>
              <div className="rb-row" style={{ gap: 5, flexWrap: "wrap" }}>
                {cameraTabs.length > 1 && (
                  <div className="rb-seg" role="group" aria-label="切换相机机位">
                    {cameraTabs.map((c) => (
                      <button
                        key={c.cam_id}
                        type="button"
                        className={selectedCamId === c.cam_id ? "active" : ""}
                        onClick={() => setSelectedCamId(c.cam_id)}
                        title={`切换至 ${c.cam_id} (${c.role === "eye_to_hand" ? "眼在手外" : "眼在手上"})`}
                      >
                        {c.shortLabel}
                      </button>
                    ))}
                  </div>
                )}
                <span className="rb-mono rb-muted" style={{ fontSize: 10.5 }}>
                  {imgDims.w}×{imgDims.h}
                </span>
                <span className="rb-pill rb-pill-accent rb-mono">{objs.length} Objects</span>
                <button
                  type="button"
                  className="rb-mini-btn"
                  title="一键打开夹爪"
                  onClick={() => {
                    if (typeof window !== "undefined") {
                      window.dispatchEvent(new CustomEvent("rebot:open-gripper"));
                    }
                  }}
                >
                  打开夹爪
                </button>
                {(snapshot?.eskf_tracking?.running || (snapshot?.eskf_tracking?.tracks?.length ?? 0) > 0) && (
                  <span className="rb-pill rb-pill-ok rb-mono">
                    ESKF {snapshot?.eskf_tracking?.tracks?.length ?? 0} 追踪
                  </span>
                )}
              </div>
            </div>
            {(snapshot?.eskf_tracking?.running || (snapshot?.eskf_tracking?.tracks?.length ?? 0) > 0) && (
              <div className="rb-eskf-hud rb-mono">
                {(snapshot?.eskf_tracking?.tracks ?? []).slice(0, 4).map((t) => (
                  <span key={t.track_id} className="rb-eskf-chip">
                    #{t.track_id} {t.label} → {((t.speed_m_s ?? 0) * 100).toFixed(1)}cm/s
                  </span>
                ))}
                {(snapshot?.eskf_tracking?.tracks?.length ?? 0) === 0 && (
                  <span className="rb-muted">ESKF 追踪中 · 等待目标进入视野</span>
                )}
              </div>
            )}
            <div ref={rgbStageRef} className="rb-stream-stage rb-cinema-stage">
              {snapshot?.palm_follow?.active &&
              snapshot?.palm_follow?.dedicated_window &&
              selectedCamId === (snapshot.palm_follow.cam_id || "wrist_rgbd") ? (
                <div
                  style={{
                    width: "100%",
                    height: "100%",
                    display: "flex",
                    flexDirection: "column",
                    alignItems: "center",
                    justifyContent: "center",
                    gap: 10,
                    padding: 20,
                    background: "radial-gradient(circle at 50% 42%, rgba(16,185,129,0.14), rgba(15,23,42,0.92) 72%)",
                    color: "#e2e8f0",
                    textAlign: "center",
                  }}
                >
                  <div className="rb-pill rb-pill-ok rb-mono" style={{ fontSize: 12 }}>
                    手掌追踪专用 60fps 独立视觉窗口运行中
                  </div>
                  <div className="rb-mono" style={{ fontSize: 12.5, opacity: 0.9 }}>
                    {snapshot.palm_follow.camera_resolution || "Native RGB-D"} · FSM: {snapshot.palm_follow.fsm_mode} ·{" "}
                    {snapshot.palm_follow.following ? "跟随中" : "HOME 待命"}
                  </div>
                  <div className="rb-mono" style={{ fontSize: 11.5, opacity: 0.8 }}>
                    视觉 {snapshot.palm_follow.vision_fps ?? "—"} FPS · 伺服 {snapshot.palm_follow.servo_hz ?? "—"} Hz · 推理{" "}
                    {snapshot.palm_follow.det_avg_ms ?? "—"} ms · 观测延迟 {snapshot.palm_follow.obs_age_ms_avg ?? "—"} ms
                  </div>
                  <div style={{ fontSize: 11, opacity: 0.68 }}>
                    Hub 已暂停腕部 MJPEG 以消除性能争抢 · 在独立窗口按 Space/G 启停跟随，Q/Esc 悬停退出并归还相机
                  </div>
                </div>
              ) : (
                <>
                  <img
                    key={rgbStreamUrl}
                    src={rgbStreamUrl}
                    alt={`${selectedCamId} RGB stream`}
                    className="rb-stream-img-contain"
                    onLoad={(e) => {
                      const nw = e.currentTarget.naturalWidth;
                      const nh = e.currentTarget.naturalHeight;
                      if (nw > 0 && nh > 0) setImgDims({ w: nw, h: nh });
                    }}
                  />
                  {/* Subtle optical corner reticle HUD */}
                  <div className="rb-hud-corner-badge rb-mono">
                    {isWristView
                      ? "CAM-0 · WRIST RGB-D"
                      : `${(activeCamTab?.shortLabel || selectedCamId).toUpperCase()} · ${selectedCamId}`}
                  </div>
                </>
              )}
              {isWristView && !(snapshot?.palm_follow?.active && snapshot?.palm_follow?.dedicated_window) && (
                <div
                  className="rb-som-layer"
                  style={{
                    left: `${padX}px`,
                    top: `${padY}px`,
                    width: `${drawW}px`,
                    height: `${drawH}px`,
                    right: "auto",
                    bottom: "auto",
                  }}
                >
                  {objs.map((o) => {
                    const [x1, y1, x2, y2] = o.bbox_xyxy;
                    const leftPct = Math.max(0.5, Math.min(95, (x1 / imgDims.w) * 100));
                    const topPct = Math.max(1, Math.min(92, (y1 / imgDims.h) * 100));
                    const widthPct = Math.max(3, Math.min(99 - leftPct, ((x2 - x1) / imgDims.w) * 100));
                    const heightPct = Math.max(4, Math.min(98 - topPct, ((y2 - y1) / imgDims.h) * 100));
                    const alignRight = leftPct + widthPct > 76;
                    const tagBelow = topPct < 13;
                    const selectedSom =
                      Boolean(vgCfg?.selected_target) &&
                      (vgCfg?.selected_target === `#${o.obj_id}` || vgCfg?.selected_target === o.label);
                    return (
                      <div
                        key={o.obj_id}
                        className={`rb-som-box ${selectedSom ? "is-selected" : ""}`}
                        style={{
                          left: `${leftPct}%`,
                          top: `${topPct}%`,
                          width: `${widthPct}%`,
                          height: `${heightPct}%`,
                        }}
                        onClick={() => {
                          if (vgSess?.active && onVisionGraspConfigChange) {
                            onVisionGraspConfigChange({ selected_target: `#${o.obj_id}` });
                          } else {
                            onSelectObjectPrompt(`抓取 [#${o.obj_id}] ${o.label} 放到托盘`);
                          }
                        }}
                        title={`点击${vgSess?.active ? "选为抓取目标并刷新抓姿" : "填入抓取指令"}：${o.label} (${o.confidence.toFixed(2)}, ${o.fragility_hint})`}
                      >
                        <span className="rb-som-corner tl" />
                        <span className="rb-som-corner tr" />
                        <span className="rb-som-corner bl" />
                        <span className="rb-som-corner br" />
                        <span
                          className={`rb-som-tag rb-mono ${alignRight ? "align-right" : ""} ${tagBelow ? "tag-below" : ""}`}
                        >
                          <span className="rb-som-tag-id">#{o.obj_id}</span>
                          <span>{o.label}</span>
                          <span style={{ opacity: 0.72 }}>· {o.confidence.toFixed(2)}</span>
                        </span>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
            <div className="rb-stream-bar">
              {objs.length > 0 ? (
                objs.map((o) => {
                  const selectedChip =
                    Boolean(vgCfg?.selected_target) &&
                    (vgCfg?.selected_target === `#${o.obj_id}` || vgCfg?.selected_target === o.label);
                  return (
                    <button
                      key={o.obj_id}
                      className={`rb-chip ${selectedChip ? "is-active" : ""}`}
                      onClick={() => {
                        if (vgSess?.active && onVisionGraspConfigChange) {
                          onVisionGraspConfigChange({ selected_target: `#${o.obj_id}` });
                        } else {
                          onSelectObjectPrompt(`抓取 [#${o.obj_id}] ${o.label} 放到托盘`);
                        }
                      }}
                      title={`点击${vgSess?.active ? "选为视觉抓取目标" : "快捷填入抓取指令"} · 坐标 (${o.position_base_m.map((v) => v.toFixed(2)).join(", ")}) m`}
                    >
                      <span className="rb-mono rb-text-accent">#{o.obj_id}</span>
                      <span>{o.label}</span>
                      <span className="rb-mono rb-muted" style={{ fontSize: 10 }}>
                        {o.confidence.toFixed(2)} · {o.position_base_m[0].toFixed(2)}m
                      </span>
                    </button>
                  );
                })
              ) : (
                <span className="rb-muted" style={{ fontSize: 11 }}>
                  点击上方「刷新识别」或右侧「观察场景」获取实时目标标注
                </span>
              )}
            </div>
          </section>

          {/* 2. Metric Depth Stage with Live Calibrated Depth Scale Bar */}
          <section className="rb-stream-card rb-panel-depth">
            <div className="rb-stream-head">
              <span className="rb-card-title">
                <Layers size={13} className="rb-text-cyan" />
                米制深度流 (Metric Depth)
              </span>
              <span className="rb-pill rb-mono">0.07–1.20 m</span>
            </div>
            <div className="rb-stream-stage rb-cinema-stage">
              <img src={`${baseUrl}/stream/depth`} alt="Metric Depth stream" className="rb-stream-img" />
              <div className="rb-depth-scale-hud rb-mono" aria-hidden="true">
                <span>0.1m</span>
                <div className="rb-depth-scale-bar" />
                <span>1.2m</span>
              </div>
            </div>
            <div className="rb-stream-bar">
              <span className="rb-muted" style={{ fontSize: 11 }}>
                {(() => {
                  const cams = snapshot?.cameras ?? [];
                  const wristCam =
                    cams.find((c) => c.cam_id === "wrist_rgbd" || c.mount_slot === "wrist") ?? cams[0];
                  const camLabel = wristCam?.product_name || "Orbbec RGB-D";
                  return `${camLabel} · float32 米制深度 + 实时 T_tcp2base·T_cam2tcp 反投影`;
                })()}
              </span>
            </div>
          </section>

          {/* 3. SEN0705 Dual 4x8 Tactile Force Instrument */}
          {snapshot?.has_tactile === false ? <section className="rb-stream-card rb-panel-tactile">当前夹爪无触觉 · J7 力矩模式</section> :           <section className="rb-stream-card rb-panel-tactile">
            <div className="rb-stream-head">
              <span className="rb-card-title">
                <Hand size={13} className="rb-text-ok" />
                SEN0705 双指 4×8 触觉力场
              </span>
              <span
                className={`rb-pill rb-mono ${
                  tactileOffline ? "rb-pill-warn" : tac?.slip_detected ? "rb-pill-danger" : "rb-pill-ok"
                }`}
              >
                {tactileOffline
                  ? "OFFLINE · 未接入"
                  : tac?.slip_detected
                  ? "SLIP ALERT · 滑移防脱"
                  : `${(tac?.total_force_adc ?? 0).toFixed(0)} ADC · Peak ${(tac?.peak_cell_adc ?? 0).toFixed(0)}`}
              </span>
            </div>
            <div className="rb-tac-stage">
              <div className="rb-tac-pads">
                {renderTactilePad(tac?.left_4x8, "LEFT PAD · 4×8", tac?.left_force_adc ?? 0, tac?.cop_left_rc ?? [1.5, 3.5])}
                {renderTactilePad(tac?.right_4x8, "RIGHT PAD · 4×8", tac?.right_force_adc ?? 0, tac?.cop_right_rc ?? [1.5, 3.5])}
              </div>
              <div className="rb-tac-spark">
                <span className="rb-tac-spark-label rb-mono">TOTAL FORCE · 50 HZ</span>
                <span className="rb-tac-spark-val rb-mono">{(tac?.total_force_adc ?? 0).toFixed(0)} / 600 ADC</span>
                <svg viewBox="0 0 280 40" preserveAspectRatio="none" style={{ width: "100%", height: "100%" }}>
                  <defs>
                    <linearGradient id="sparkLineGrad" x1="0" y1="0" x2="1" y2="0">
                      <stop offset="0%" stopColor="#2563eb" />
                      <stop offset="100%" stopColor="#7c3aed" />
                    </linearGradient>
                    <linearGradient id="sparkFillGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#2563eb" stopOpacity="0.22" />
                      <stop offset="100%" stopColor="#7c3aed" stopOpacity="0.02" />
                    </linearGradient>
                  </defs>
                  <line x1="0" y1="14" x2="280" y2="14" stroke="currentColor" strokeOpacity="0.08" strokeDasharray="3 3" />
                  <line x1="0" y1="27" x2="280" y2="27" stroke="currentColor" strokeOpacity="0.08" strokeDasharray="3 3" />
                  <polygon points={sparkArea} fill="url(#sparkFillGrad)" />
                  <polyline fill="none" stroke="url(#sparkLineGrad)" strokeWidth="1.8" points={sparkLine} />
                </svg>
              </div>
            </div>
            <div className="rb-stream-bar">
              <div className="rb-tier-rail" role="group" aria-label="Force Tier">
                {FORCE_TIERS.map((t) => (
                  <button
                    key={t.id}
                    className={`rb-tier-btn ${tac?.force_tier === t.id ? "active" : ""}`}
                    onClick={() => onSelectObjectPrompt(`用 ${t.id} 档位抓取目标`)}
                    title={`${t.short} ${t.label}：适用 ${t.hint}`}
                  >
                    <span className="rb-mono">{t.short}</span> {t.label}
                  </button>
                ))}
              </div>
            </div>
          </section>}

          {/* 4. 3D Pointcloud & Parallel-Jaw Grasp Forks */}
          <section className="rb-stream-card rb-panel-pc">
            <div className="rb-stream-head">
              <span className="rb-card-title">
                <Box size={13} className="rb-text-cyan" />
                3D 点云与 6-DoF 候选抓姿
              </span>
              <span className="rb-pill rb-mono">
                Grasps {snapshot?.grasp_candidates?.length ?? 0} · Obs {snapshot?.obstacles?.spheres?.length ?? 0}
              </span>
            </div>
            <div className="rb-stream-stage rb-cinema-stage">
              <img
                src={`${baseUrl}/stream/pointcloud`}
                alt="3D Pointcloud & Grasp stream"
                className="rb-stream-img-contain"
              />
              <div className="rb-stage-float-tools">
                <button className="rb-stage-tool-btn" onClick={() => onPointcloudView({ yaw_delta_deg: -25 })} title="左转 25°">
                  <RotateCcw size={11} />
                </button>
                <button className="rb-stage-tool-btn" onClick={() => onPointcloudView({ yaw_delta_deg: 25 })} title="右转 25°">
                  <RotateCw size={11} />
                </button>
                <button className="rb-stage-tool-btn" onClick={() => onPointcloudView({ pitch_deg: 82 })} title="俯视视角">
                  <Eye size={11} />
                </button>
                <button className="rb-stage-tool-btn" onClick={() => onPointcloudView({ yaw_deg: -35, pitch_deg: 28 })}>
                  重置
                </button>
              </div>
            </div>
            <div className="rb-stream-bar">
              <span className="rb-muted rb-mono" style={{ fontSize: 11 }}>
                {(() => {
                  const alg = (vgCfg?.grasp_algorithm || snapshot?.selected_grasp?.planner_layer || "obb").toUpperCase();
                  const isDeep = alg === "ANYGRASP" || alg === "GRASPNET";
                  return `${isDeep ? `${alg} 3D 点云 + 夹爪网格` : `LIVE RGB-D 3D + ${alg}`} · 候选 ${snapshot?.grasp_candidates?.length ?? 0}${
                    snapshot?.grasp_candidates?.[0] ? ` · 最优 ${snapshot.grasp_candidates[0].score.toFixed(2)}` : ""
                  }`;
                })()}
              </span>
            </div>
          </section>

          {/* 5. 6-DoF Joint Telemetry, Bipolar Angle Gauges & Precision Jog Deck */}
          <section className="rb-card rb-panel-joints">
            <div className="rb-card-head" style={{ flexWrap: "wrap" }}>
              <span className="rb-card-title">
                <Activity size={13} className="rb-text-accent" />
                B601-RS 6-DoF 关节遥测与精密点动台
              </span>
              <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
                <span className="rb-pill rb-mono">
                  TCP ({(js?.tcp_pos_m[0] ?? 0).toFixed(3)}, {(js?.tcp_pos_m[1] ?? 0).toFixed(3)},{" "}
                  {(js?.tcp_pos_m[2] ?? 0).toFixed(3)}) m
                </span>
                <span
                  className="rb-pill rb-mono"
                  title={`J7 夹爪电机 · 开合 ${gripDeg.toFixed(1)}° · 实时力矩 ${gripTorqueNm.toFixed(2)} Nm${
                    typeof gripTempC === "number" ? ` · MOS ${gripTempC.toFixed(0)}°C` : ""
                  }`}
                >
                  J7 夹爪 {gripDeg.toFixed(1)}° ({gripOpenPct}%) · {gripTorqueNm.toFixed(1)}Nm
                  {typeof gripTempC === "number" ? ` · ${gripTempC.toFixed(0)}°C` : ""}
                </span>
                {onQuickGripper && (
                  <div className="rb-row" style={{ gap: 4 }}>
                    <button
                      type="button"
                      className="rb-mini-btn"
                      disabled={motionBlocked}
                      title={motionBlockedTip || "打开夹爪至安全张开位"}
                      onClick={() => onQuickGripper("open")}
                    >
                      开爪
                    </button>
                    <button
                      type="button"
                      className="rb-mini-btn"
                      disabled={motionBlocked}
                      title={motionBlockedTip || "闭合夹爪（受触觉防捏碎保护）"}
                      onClick={() => onQuickGripper("close")}
                    >
                      闭爪
                    </button>
                  </div>
                )}
                <div className="rb-seg" role="group" aria-label="点动步进角度">
                  {JOG_STEPS_DEG.map((step) => (
                    <button
                      key={step}
                      type="button"
                      className={jogStepDeg === step ? "active" : ""}
                      onClick={() => setJogStepDeg(step)}
                      title={`单次点击点动 ${step}°`}
                    >
                      {step}°
                    </button>
                  ))}
                </div>
                <span className="rb-pill rb-mono">
                  <SlidersHorizontal size={10} />
                  {executionMode}
                </span>
              </div>
            </div>

            <div className="rb-joint-grid">
              {(js?.q_act_rad ?? [0, 0, 0, 0, 0, 0]).map((q, idx) => {
                const deg = (q * 180) / Math.PI;
                const tau = js?.tau_act_nm[idx] ?? 0;
                const ext = js?.tau_ext_gmo_nm[idx] ?? 0;
                const temp = js?.t_mos_c[idx] ?? 25;
                const maxTau = idx < 3 ? 28 : 10;
                const loadPct = Math.min(100, (Math.abs(tau) / maxTau) * 100);
                // Actual B601-RS per-joint URDF limits
                const [limMin, limMax] = JOINT_LIMITS_DEG[idx] ?? [-165, 165];
                const span = Math.max(1, limMax - limMin);
                const zeroPct = Math.max(0, Math.min(100, ((0 - limMin) / span) * 100));
                const curPct = Math.max(0, Math.min(100, ((deg - limMin) / span) * 100));
                const angleBarLeft = Math.min(zeroPct, curPct);
                const angleBarWidth = Math.max(2, Math.abs(curPct - zeroPct));
                const nearLimit = deg < limMin + 10 || deg > limMax - 10;
                const tempCls = temp > 75 ? "rb-text-danger" : temp > 55 ? "rb-text-warn" : "rb-text-ok";
                return (
                  <div key={idx} className="rb-joint-cell rb-joint-cell-pro">
                    <div className="rb-joint-top">
                      <div>
                        <span className="rb-joint-id rb-mono">J{idx + 1}</span>
                        <span className="rb-joint-role">{JOINT_ROLES[idx]}</span>
                      </div>
                      <span className={`rb-joint-temp rb-mono ${tempCls}`}>{temp.toFixed(0)}°C</span>
                    </div>

                    <div className="rb-joint-angle-row">
                      <span className={`rb-joint-deg rb-mono ${nearLimit ? "rb-text-warn" : ""}`}>
                        {deg >= 0 ? `+${deg.toFixed(1)}` : deg.toFixed(1)}°
                      </span>
                      <span className="rb-mono rb-muted" style={{ fontSize: 10 }}>
                        τ {tau.toFixed(1)} Nm
                      </span>
                    </div>

                    {/* Exact-Limit Bipolar Joint Angle Track */}
                    <div
                      className="rb-bipolar-track"
                      title={`J${idx + 1} 转角 ${deg.toFixed(1)}° · 物理限位 [${limMin}°, +${limMax}°]`}
                    >
                      <span className="rb-bipolar-zero" style={{ left: `${zeroPct}%` }} />
                      <div
                        className="rb-bipolar-fill"
                        style={{
                          left: `${angleBarLeft}%`,
                          width: `${angleBarWidth}%`,
                          background: nearLimit ? "var(--warn)" : undefined,
                        }}
                      />
                    </div>

                    {/* Motor Torque Load + GMO */}
                    <div className="rb-bar-track" title={`电机力矩负载 ${loadPct.toFixed(0)}%`}>
                      <div className="rb-bar-fill" style={{ width: `${Math.max(3, loadPct)}%` }} />
                    </div>

                    <div className="rb-joint-meta rb-mono">
                      <span>负载 {loadPct.toFixed(0)}%</span>
                      <span>GMO {ext.toFixed(1)}</span>
                    </div>

                    <div className="rb-joint-btns">
                      <button
                        className="rb-mini-btn"
                        disabled={motionBlocked}
                        title={motionBlockedTip || `J${idx + 1} 反向点动 -${jogStepDeg}°`}
                        onClick={() => jogJoint(idx, -1)}
                      >
                        -{jogStepDeg}°
                      </button>
                      <button
                        className="rb-mini-btn"
                        disabled={motionBlocked}
                        title={motionBlockedTip || `J${idx + 1} 正向点动 +${jogStepDeg}°`}
                        onClick={() => jogJoint(idx, 1)}
                      >
                        +{jogStepDeg}°
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        </div>
      </div>
    );
  }
);
