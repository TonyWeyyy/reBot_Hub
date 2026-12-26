import React from "react";
import { AlertTriangle, CheckCircle2, Pause, Play, RefreshCw, Sparkles, Trash2 } from "lucide-react";
import type {
  ExecutionMode,
  GraspAlgorithm,
  HubStateSnapshot,
  TwinRehearsalStage,
  VisionGraspSessionState,
  VisionGraspSpeed,
} from "@rebot/protocol-sdk";

const STAGE_LABELS: Record<TwinRehearsalStage, string> = {
  observe: "移至观测位",
  pregrasp: "移动至预抓位",
  grasp: "沿进近轴下降",
  close: "闭合柔顺抓持",
  lift: "垂直抬升脱离",
  transit: "安全空间搬运",
  place: "下降至放置点",
  open: "松开夹爪释放",
  retreat: "安全退离容器",
  return_observe: "返回观测位姿",
};

function resolveStageAtProgress(snapshot: HubStateSnapshot | null, progress: number): { label: string; tSec: number } {
  const reh = snapshot?.twin_rehearsal;
  if (!reh || !reh.frames?.length) return { label: "待预演", tSec: 0 };
  const dur = Math.max(0.1, reh.total_duration_s || reh.frames[reh.frames.length - 1].t_s || 1);
  const t = Math.max(0, Math.min(dur, progress * dur));
  let cur = reh.frames[0];
  for (const fr of reh.frames) {
    if (fr.t_s <= t + 1e-4) cur = fr;
    else break;
  }
  return { label: STAGE_LABELS[cur.stage] ?? cur.stage, tSec: t };
}

interface TwinVisualGraspBarProps {
  snapshot: HubStateSnapshot | null;
  executionMode: ExecutionMode;
  visionGraspSession?: VisionGraspSessionState | null;
  rehearsalPlaying: boolean;
  rehearsalProgress: number;
  rehearsalSpeed: number;
  busy?: boolean;
  onTogglePlay: () => void;
  onChangeProgress: (p: number) => void;
  onCycleSpeed: () => void;
  onConfigChange: (patch: {
    grasp_algorithm?: GraspAlgorithm;
    motion_speed?: VisionGraspSpeed;
    action_mode?: "pick_only" | "pick_and_place";
    selected_target?: string;
    destination?: string;
    trigger_redetect?: boolean;
  }) => void;
  onRehearse: () => void;
  onExecuteRehearsed: () => void;
  onClearRehearsal: () => void;
  onScanNow: () => void;
  onOpenGripperCalib?: () => void;
  onOpenCalibCenter?: () => void;
}

export const TwinVisualGraspBar: React.FC<TwinVisualGraspBarProps> = ({
  snapshot,
  executionMode,
  visionGraspSession,
  rehearsalPlaying,
  rehearsalProgress,
  rehearsalSpeed,
  busy = false,
  onTogglePlay,
  onChangeProgress,
  onCycleSpeed,
  onConfigChange,
  onRehearse,
  onExecuteRehearsed,
  onClearRehearsal,
  onScanNow,
  onOpenGripperCalib,
  onOpenCalibCenter,
}) => {
  const vgSess = visionGraspSession ?? snapshot?.vision_grasp_session ?? null;
  const vgCfg = vgSess?.config;
  const reh = snapshot?.twin_rehearsal ?? null;
  const objs = snapshot?.detected_objects ?? [];
  const hasVisibleScene = Boolean(vgSess?.active || reh || objs.length > 0 || (snapshot?.grasp_candidates?.length ?? 0) > 0);
  if (!hasVisibleScene) return null;

  const alg: GraspAlgorithm = (vgCfg?.grasp_algorithm as GraspAlgorithm) || "obb";
  const speedKey: VisionGraspSpeed = (vgCfg?.motion_speed as VisionGraspSpeed) || "standard";
  const actionMode = vgCfg?.action_mode || (reh?.mode ?? "pick_only");
  const targetText = vgCfg?.selected_target || reh?.target_label || "未设置（请手动选择）";
  const destText = vgCfg?.destination || reh?.destination || "";
  const stageInfo = resolveStageAtProgress(snapshot, rehearsalProgress);
  const sc = reh?.safety_check;
  const staleCalibs =
    snapshot?.backend === "real" ? (vgSess?.stale_calibrations ?? []) : [];
  const staleLabels: Record<string, string> = {
    gripper: "夹爪行程",
    tactile: "双指触觉",
    handeye: "手眼标定",
    gravity: "重力补偿",
    mit_gains: "MIT增益",
  };

  return (
    <div className="rb-twin-vg-dock">
      {snapshot?.tactile_guard?.session_id && <div className="rb-twin-safety-strip">
        AUTO · {snapshot.tactile_guard.phase} · {snapshot.tactile_guard.target_force_adc?.toFixed(0)} ADC
        {snapshot.tactile_guard.probe?.buckling_detected && " · 屈曲保护"}
        {snapshot.tactile_guard.last_block_reason}
      </div>}
      {staleCalibs.length > 0 && (
        <div className="rb-twin-safety-strip is-warn" role="alert">
          <span className="rb-twin-safety-badge">
            <AlertTriangle size={12} />
            <strong>实机校准待确认</strong>
          </span>
          <span>
            {staleCalibs.map((s) => staleLabels[s] ?? s).join("、")}需确认后方可真机抓取
          </span>
          {staleCalibs.includes("gripper") && onOpenGripperCalib ? (
            <button type="button" className="rb-mini-btn active" onClick={onOpenGripperCalib}>
              去校准夹爪
            </button>
          ) : onOpenCalibCenter ? (
            <button type="button" className="rb-mini-btn active" onClick={onOpenCalibCenter}>
              去标定中心
            </button>
          ) : null}
        </div>
      )}
      <div className="rb-twin-vg-top">
        <div className="rb-twin-vg-pills">
          <span className="rb-twin-vg-chip is-pick" title="在上方 3D 画布直接左键点击物体可修改抓取目标">
            抓: <strong>{targetText}</strong>
          </span>
          <button
            type="button"
            className={`rb-mini-btn ${actionMode === "pick_and_place" ? "active" : ""}`}
            onClick={() =>
              onConfigChange({
                action_mode: actionMode === "pick_and_place" ? "pick_only" : "pick_and_place",
                trigger_redetect: false,
              })
            }
            title="切换仅抓取或抓取并放置"
          >
            {actionMode === "pick_and_place" ? `放: ${destText}` : "仅抓取抬起"}
          </button>

          <div className="rb-seg" role="group" aria-label="抓取算法">
            {(["obb", "graspnet", "anygrasp"] as const).map((a) => (
              <button
                key={a}
                type="button"
                className={alg === a ? "active" : ""}
                onClick={() => onConfigChange({ grasp_algorithm: a, trigger_redetect: true })}
              >
                {a === "obb" ? "OBB" : a === "graspnet" ? "GraspNet" : "AnyGrasp"}
              </button>
            ))}
          </div>

          <div className="rb-seg" role="group" aria-label="运动速度">
            {(
              [
                { id: "slow", label: "轻柔" },
                { id: "standard", label: "标准" },
                { id: "fast", label: "高效" },
                { id: "turbo", label: "敏捷" },
              ] as const
            ).map((sp) => (
              <button
                key={sp.id}
                type="button"
                className={speedKey === sp.id ? "active" : ""}
                onClick={() => onConfigChange({ motion_speed: sp.id, trigger_redetect: false })}
              >
                {sp.label}
              </button>
            ))}
          </div>
        </div>

        <div className="rb-twin-vg-actions">
          <button type="button" className="rb-btn" disabled={busy} onClick={onScanNow} title="刷新识别与抓姿候选">
            <RefreshCw size={12} />
            重识别
          </button>
          <button type="button" className="rb-btn" disabled={busy} onClick={onRehearse} title="仅在 3D 孪生中生成全流程影子轨迹，不驱动真机">
            <Sparkles size={12} />
            {reh ? "刷新预演" : "孪生预演"}
          </button>
          <button
            type="button"
            className="rb-btn rb-btn-primary"
            disabled={busy}
            onClick={onExecuteRehearsed}
            title={reh ? `按当前选定抓姿 ${reh.grasp_id} 直接真机执行（跳过重规划）` : "执行当前选中目标抓取"}
          >
            <Play size={12} />
            {snapshot?.backend === "real" && executionMode === "REAL_DRY_RUN"
              ? "切 Auto 并真机执行"
              : reh
              ? "确认真机执行"
              : "立即执行抓取"}
          </button>
        </div>
      </div>

      {reh && (
        <div className="rb-twin-timeline">
          <div className="rb-twin-timeline-controls">
            <button type="button" className="rb-mini-btn active" onClick={onTogglePlay}>
              {rehearsalPlaying ? <Pause size={11} /> : <Play size={11} />}
              {rehearsalPlaying ? "暂停" : "播放"}
            </button>
            <button type="button" className="rb-mini-btn rb-mono" onClick={onCycleSpeed} title="切换预演回放倍速">
              {rehearsalSpeed}×
            </button>
            <input
              type="range"
              min={0}
              max={1000}
              step={5}
              value={Math.round(rehearsalProgress * 1000)}
              onChange={(e) => onChangeProgress(Number(e.target.value) / 1000)}
              className="rb-twin-scrubber"
              aria-label="孪生预演时间轴"
            />
            <span className="rb-pill rb-pill-ok">{stageInfo.label}</span>
            <span className="rb-mono rb-muted" style={{ fontSize: 11 }}>
              {stageInfo.tSec.toFixed(1)}s / {reh.total_duration_s.toFixed(1)}s
            </span>
            <button type="button" className="rb-mini-btn" onClick={onClearRehearsal} title="退出预演并隐藏影子轨">
              <Trash2 size={11} />
            </button>
            <button
              type="button"
              className="rb-mini-btn"
              title="打开夹爪"
              onClick={() => {
                if (typeof window !== "undefined") {
                  window.dispatchEvent(new CustomEvent("rebot:open-gripper"));
                }
              }}
            >
              打开夹爪
            </button>
          </div>

          {sc && (
            <div className={`rb-twin-safety-strip ${sc.passed ? "is-pass" : "is-warn"}`}>
              <span className="rb-twin-safety-badge">
                {sc.passed ? <CheckCircle2 size={12} /> : <AlertTriangle size={12} />}
                <strong>{sc.passed ? "体检通过" : "发现安全提示"}</strong>
              </span>
              <span className="rb-mono">
                IK {sc.ik_max_pos_err_mm.toFixed(1)} mm · J{sc.worst_joint_idx} 余量 {sc.min_joint_margin_deg.toFixed(1)}° · 桌面净空{" "}
                {sc.min_table_clearance_mm.toFixed(0)} mm
                {sc.min_obstacle_clearance_mm !== null ? ` · 障碍余量 ${sc.min_obstacle_clearance_mm.toFixed(0)} mm` : ""}
              </span>
              {sc.warnings.length > 0 && <span className="rb-text-danger">{sc.warnings.join("；")}</span>}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
