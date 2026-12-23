import React, { useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Check,
  Crosshair,
  GitBranch,
  Hand,
  Loader2,
  Play,
  Plus,
  RotateCcw,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
  Wrench,
  X,
} from "lucide-react";
import type {
  DetectedObject,
  ExecutionMode,
  FreeTeachStatus,
  GraspActionMode,
  GraspAlgorithm,
  GravityCompTestStatus,
  HandEyeMode,
  HandEyeSessionState,
  UICardSchema,
  VisionGraspSessionState,
  VisionGraspSpeed,
} from "@rebot/protocol-sdk";

export interface CardLiveTelemetry {
  gripperDeg?: number;
  jointsDeg?: number[];
  totalForceAdc?: number;
  freeTeachActive?: boolean;
  freeTeach?: FreeTeachStatus;
  motorsEnabled?: boolean;
  executionMode?: ExecutionMode;
  isRealBackend?: boolean;
  gravityComp?: GravityCompTestStatus;
  handeyeSession?: HandEyeSessionState;
  visionGraspSession?: VisionGraspSessionState;
  detectedObjects?: DetectedObject[];
  tactileOnline?: boolean;
  skillWorkspace?: Record<string, unknown>;
  sortingSession?: Record<string, unknown>;
  eskfTracking?: Record<string, unknown>;
  mitAutotune?: Record<string, unknown>;
  tactileCalibSession?: Record<string, unknown>;
  gripperCheckSession?: Record<string, unknown>;
  tauExtNormNm?: number;
  rightWallVerified?: boolean;
  rightWallReason?: string;
}

export interface CardInlineStatus {
  tone: "ok" | "warn" | "danger" | "info";
  text: string;
  busy?: boolean;
}

export interface VisionGraspConfigPatch {
  conf_threshold?: number;
  grasp_algorithm?: GraspAlgorithm;
  use_sidecup?: boolean;
  action_mode?: GraspActionMode;
  motion_speed?: VisionGraspSpeed;
  selected_target?: string;
  destination?: string;
  classes?: string[];
  add_classes?: string[];
  remove_classes?: string[];
  rename_class?: { old: string; new: string };
  reset_classes?: boolean;
  trigger_redetect?: boolean;
  workspace_max_radius_m?: number;
  grasp_xyz_offset_m?: [number, number, number];
  place_xyz_offset_m?: [number, number, number];
  grasp_depth_bias_m?: number;
  table_clearance_m?: number;
  force_tier?: string;
  cbf_enabled?: boolean;
  confirm_rehearsal?: boolean;
}

interface ServerDrivenCardProps {
  card: UICardSchema;
  onAction: (action: string, card: UICardSchema) => void;
  liveTelemetry?: CardLiveTelemetry;
  inlineStatus?: CardInlineStatus;
  onGripperJogTarget?: (targetDeg: number, card: UICardSchema) => void;
  onGripperJogDelta?: (deltaDeg: number, card: UICardSchema) => void;
  onGravityTune?: (jointIndex: number, delta: number, card: UICardSchema) => void;
  onHandEyeConfigChange?: (
    patch: {
      mode?: HandEyeMode;
      cam_id?: string;
      workflow_mode?: "manual" | "auto";
      marker_size_m?: number;
      aruco_dict?: string;
    },
    card: UICardSchema
  ) => void;
  onHandEyeDeleteOutlier?: (sampleIdx: number, card: UICardSchema) => void;
  onHandEyeForceSave?: (card: UICardSchema) => void;
  onVisionGraspConfigChange?: (patch: VisionGraspConfigPatch, card: UICardSchema) => void;
  onTeachSavePath?: (
    name: string,
    overwrite: boolean,
    card: UICardSchema
  ) => Promise<{ ok: boolean; error?: string; message?: string } | void>;
  onTeachReplayPath?: (pathName: string, mode: "dry" | "run", speedScale: number, card: UICardSchema) => void;
}

const RISK_STYLE: Record<string, string> = {
  L0_READONLY: "rb-pill",
  L1_SIM_OR_FILTER: "rb-pill rb-pill-ok",
  L2_REAL_MOTION: "rb-pill rb-pill-warn",
  L3_CONTACT_OR_CALIB: "rb-pill rb-pill-danger",
};

const ACTION_LABELS: Record<string, { label: string; kind: "primary" | "ghost" | "danger" }> = {
  approve_run: { label: "批准执行", kind: "primary" },
  approve_run_real: { label: "启动真机跟随", kind: "primary" },
  approve_run_sim: { label: "3D 孪生预演", kind: "ghost" },
  switch_palm_real: { label: "切至真机跟随", kind: "primary" },
  approve_step: { label: "放行当前步", kind: "primary" },
  resume_all: { label: "全部继续", kind: "primary" },
  edit_in_graph: { label: "在任务图编辑", kind: "ghost" },
  open_calibration: { label: "前往标定中心", kind: "primary" },
  open_wall_acceptance: { label: "前往右侧边界现场验收", kind: "primary" },
  home_enter_free_teach: { label: "进入自由拖动", kind: "ghost" },
  home_save_current: { label: "保存当前为 HOME", kind: "primary" },
  home_exit_free_teach: { label: "退出自由拖动", kind: "ghost" },
  home_move_test: { label: "测试移动到 HOME", kind: "ghost" },
  gripper_jog_close: { label: "微调闭合 -10°", kind: "ghost" },
  gripper_jog_open: { label: "微调张开 +10°", kind: "ghost" },
  gripper_mark_closed: { label: "记录闭合位", kind: "ghost" },
  gripper_mark_open: { label: "记录张开位", kind: "ghost" },
  gripper_save_range: { label: "保存夹爪开合", kind: "primary" },
  gripper_confirm_current: { label: "沿用当前行程并确认", kind: "ghost" },
  gripper_test_close: { label: "测试闭合", kind: "ghost" },
  gripper_test_open: { label: "测试张开", kind: "ghost" },
  handeye_start_auto: { label: "一键自动多视角标定", kind: "primary" },
  handeye_enter_free_teach: { label: "开启重力补偿自由拖动", kind: "primary" },
  handeye_capture_sample: { label: "采集当前样本 (Space)", kind: "primary" },
  handeye_solve: { label: "求解并评判标定", kind: "primary" },
  handeye_clear_samples: { label: "清空样本", kind: "danger" },
  handeye_exit_free_teach: { label: "锁定当前位置", kind: "danger" },
  stop_palm_follow: { label: "停止手掌追踪", kind: "danger" },
  stop_twin_teleop: { label: "退出数字孪生控制", kind: "danger" },
  pause_tcp_pivot: { label: "暂停/继续 (Space)", kind: "primary" },
  stop_tcp_pivot: { label: "停止并回正 (Esc)", kind: "danger" },
  stop_teleop: { label: "停止追踪 / 遥操", kind: "danger" },
  abort_graph: { label: "中止执行", kind: "danger" },
  grav_enter_comp: { label: "开启重力补偿", kind: "primary" },
  grav_exit_lock: { label: "锁定当前位置 (Space)", kind: "danger" },
  grav_save_scale: { label: "保存当前系数", kind: "primary" },
  grav_reset_scale: { label: "还原已保存系数", kind: "ghost" },
  open_gravity_comp_wizard: { label: "打开手动拖拽重力测试", kind: "primary" },
  run_gravity_comp_test: { label: "5s 自动悬停自测", kind: "ghost" },
  rerun_gravity_calib: { label: "重新重力/摩擦辨识", kind: "primary" },
  rerun_graph_real: { label: "切至真机立即执行", kind: "primary" },
  grasp_pose_enter_drag: { label: "开启自由拖动设定位姿", kind: "primary" },
  grasp_pose_record_detect: { label: "锁定并记录位姿（自动识别）", kind: "primary" },
  grasp_pose_cancel_drag: { label: "取消拖动并锁紧", kind: "danger" },
  grasp_use_default_pose_detect: { label: "沿用默认位姿并识别", kind: "primary" },
  grasp_move_observe_only: { label: "回到观测位姿", kind: "ghost" },
  grasp_home_detect: { label: "回默认位姿并识别", kind: "primary" },
  grasp_rehearse_twin: { label: "3D 孪生预演", kind: "ghost" },
  grasp_execute_full: { label: "一键闭环（默认位姿→识别→抓取）", kind: "primary" },
  grasp_execute_now: { label: "立即抓取选中目标", kind: "ghost" },
  grasp_switch_real_auto: { label: "切至真机 Auto", kind: "primary" },
  teach_session_toggle: { label: "开始拖动 / 暂停锁死 (Space)", kind: "primary" },
  teach_session_gripper: { label: "开合夹爪 (G)", kind: "ghost" },
  teach_session_finish: { label: "结束并命名 (Enter)", kind: "primary" },
  teach_session_discard: { label: "放弃本次示教", kind: "danger" },
  teach_replay_dry: { label: "3D 影子预演", kind: "ghost" },
  teach_replay_run: { label: "批准并运行", kind: "primary" },
  teach_replay_pause: { label: "暂停 / 继续 (Space)", kind: "ghost" },
  teach_replay_stop: { label: "中止回放 (Esc)", kind: "danger" },
  safe_home_now: { label: "L0 安全归零 HOME", kind: "ghost" },
  handover_confirm_release: { label: "已接住 · 松爪", kind: "primary" },
  ws_teach_cancel: { label: "取消拖动并锁紧", kind: "danger" },
  pano_reset_presets: { label: "恢复左/中/右预设", kind: "ghost" },
  mit_autotune_run_sim: { label: "运行体检与仿真调参", kind: "primary" },
  mit_autotune_apply: { label: "确认应用至配置/实机", kind: "primary" },
  mit_autotune_rollback: { label: "一键回滚旧增益", kind: "ghost" },
  sorting_plan: { label: "生成分拣计划", kind: "primary" },
  sorting_execute: { label: "执行批量分拣", kind: "primary" },
  sorting_cancel: { label: "中止分拣", kind: "danger" },
  sorting_enter_drag_zone: { label: "拖动示教分区", kind: "ghost" },
  sorting_record_zone: { label: "锁定并保存分区", kind: "primary" },
  eskf_start: { label: "启动 6D 追踪", kind: "primary" },
  eskf_stop: { label: "停止追踪", kind: "danger" },
  retry: { label: "重试失败节点", kind: "primary" },
  replan: { label: "重新规划", kind: "ghost" },
  cancel: { label: "取消", kind: "danger" },
  reject: { label: "拒绝", kind: "danger" },
};

const GRIPPER_JOG_STEPS = [-30, -10, -2, 2, 10, 30] as const;

const GRAVITY_TUNE_AXES: ReadonlyArray<{ index: number; label: string }> = [
  { index: 1, label: "J2 肩俯仰" },
  { index: 2, label: "J3 肘俯仰" },
  { index: 3, label: "J4 腕俯仰" },
];

function formatReleaseMonitor(g: GravityCompTestStatus): string {
  if (!g.active) return "待开启（锁定保位）";
  if (g.release_state === "moving") return `手移中 (${g.max_dq_deg_s.toFixed(1)}°/s)`;
  if (g.release_state === "holding_stable") return `✅ 稳定悬停 (漂移 ${g.release_drift_deg.toFixed(2)}°)`;
  if (g.release_state === "drifting") {
    return `⚠️ 检测到漂移 (${g.release_worst_joint || "J3"} ${g.release_drift_deg.toFixed(2)}°)`;
  }
  return `稳定中 (${g.release_drift_deg.toFixed(2)}°)`;
}

function parseNumericDeg(raw: unknown): number | null {
  if (typeof raw === "number" && Number.isFinite(raw)) return raw;
  if (typeof raw === "string") {
    const m = raw.match(/-?\d+(?:\.\d+)?/);
    if (m) {
      const n = Number(m[0]);
      if (Number.isFinite(n)) return n;
    }
  }
  return null;
}

export const ServerDrivenCard: React.FC<ServerDrivenCardProps> = ({
  card,
  onAction,
  liveTelemetry,
  inlineStatus,
  onGripperJogTarget,
  onGripperJogDelta,
  onGravityTune,
  onHandEyeConfigChange,
  onHandEyeDeleteOutlier,
  onHandEyeForceSave,
  onVisionGraspConfigChange,
  onTeachSavePath,
  onTeachReplayPath,
}) => {
  const nodesField = card.fields.find((f) => f.name === "nodes")?.value;
  const stepList = Array.isArray(nodesField) ? nodesField.map(String) : [];
  const otherFields = card.fields.filter((f) => f.name !== "nodes" && f.name !== "revision" && !(card.card_id.startsWith("teach_session_") && ["当前状态", "全局键盘"].includes(f.name)));

  const isGripperWizard =
    card.card_type === "CalibrationWizardCard" &&
    (card.card_id.startsWith("wizard_grip_") || card.actions.some((a) => a.startsWith("gripper_")));
  const isHomeWizard =
    card.card_type === "CalibrationWizardCard" &&
    (card.card_id.startsWith("wizard_home_") || card.actions.some((a) => a.startsWith("home_")));
  const isHandeyeConfirmWizard =
    card.card_type === "CalibrationWizardCard" &&
    (card.card_id.startsWith("wizard_he_cam_") || card.card_id.startsWith("wizard_he_mode_"));
  const isHandeyeWizard =
    card.card_type === "CalibrationWizardCard" &&
    !isHandeyeConfirmWizard &&
    (card.card_id.startsWith("wizard_he_") || card.actions.some((a) => a.startsWith("handeye_")));
  const isGravityWizard =
    card.card_type === "CalibrationWizardCard" &&
    (card.card_id.startsWith("wizard_grav_") || card.actions.some((a) => a.startsWith("grav_")));
  const isVisualGraspWizard =
    card.card_type === "VisualGraspCard" || card.card_id.startsWith("wizard_grasp_");
  const isTeachSessionCard =
    card.card_type === "TeachPathCard" && card.card_id.startsWith("teach_session_");
  const isTeachReplayCard =
    card.card_type === "TeachPathCard" && card.card_id.startsWith("teach_replay_");
  const ftLive = liveTelemetry?.freeTeach;
  const currentTeachSession = !ftLive?.legacy_mode && card.card_id === `teach_session_${ftLive?.session_id}`;
  const ftState = isTeachSessionCard && !currentTeachSession ? "idle" : ftLive?.state || "idle";
  const canRunReplay = card.actions.includes("teach_replay_run") &&
    (!liveTelemetry?.isRealBackend || ["REAL_STEP", "REAL_AUTO"].includes(liveTelemetry.executionMode || "")) &&
    card.fields.find((field) => field.name === "执行模式")?.value === liveTelemetry?.executionMode;
  const teachPathNameField = String(
    card.fields.find((f) => f.name === "path_name")?.value ??
      card.title.replace(/^回放示教路径\s*·\s*/, "") ??
      ""
  ).trim();
  const [teachNameDraft, setTeachNameDraft] = useState("");
  const [teachDuplicateName, setTeachDuplicateName] = useState<string | null>(null);
  const [teachSaveBusy, setTeachSaveBusy] = useState(false);
  const [teachSaveMsg, setTeachSaveMsg] = useState<string>("");
  const [teachSpeedScale, setTeachSpeedScale] = useState<number>(() => {
    const raw = Number(card.fields.find((f) => f.name === "速度倍率")?.value ?? 1.0);
    return Number.isFinite(raw) && raw > 0 ? raw : 1.0;
  });
  const teachNameInputRef = useRef<HTMLInputElement | null>(null);
  React.useEffect(() => {
    if (isTeachSessionCard && ftState === "naming") {
      const timer = setTimeout(() => teachNameInputRef.current?.focus(), 60);
      return () => clearTimeout(timer);
    }
  }, [isTeachSessionCard, ftState]);
  const isPalmCard = card.fields.some(
    (f) => (f.name === "skill" || f.name === "controller") && String(f.value).includes("palm")
  );

  const showGripperControls = Boolean(isGripperWizard && (onGripperJogTarget || onGripperJogDelta));
  const showGravityControls = Boolean(isGravityWizard && onGravityTune);
  const gravLive = liveTelemetry?.gravityComp;
  const heLive = liveTelemetry?.handeyeSession;
  const vgLive = liveTelemetry?.visionGraspSession;
  const vgCfg = vgLive?.config;
  const vgObjs = liveTelemetry?.detectedObjects ?? [];
  const [vgThreshDraft, setVgThreshDraft] = useState<number | null>(null);
  const [vgNewClass, setVgNewClass] = useState("");
  const [vgRenamingClass, setVgRenamingClass] = useState<{ old: string; draft: string } | null>(null);
  const [vgTargetDraft, setVgTargetDraft] = useState<string | null>(null);
  const [vgDestDraft, setVgDestDraft] = useState<string | null>(null);
  const vgStage = vgLive?.stage || "idle";
  const vgActiveBusy =
    vgStage === "moving_home" ||
    vgStage === "moving_observe" ||
    vgStage === "detecting" ||
    vgStage === "planning" ||
    vgStage === "executing";
  const vgHasObsPose = Boolean(vgLive?.has_observation_pose || vgCfg?.has_observation_pose);
  const vgDragActive = Boolean(vgLive?.pose_drag_active || vgStage === "teaching_pose");
  const vgAtObserve = Boolean(vgLive?.at_observe_pose || vgLive?.at_home);
  const vgLiveAnglesDeg =
    Array.isArray(liveTelemetry?.jointsDeg) && liveTelemetry.jointsDeg.length === 6
      ? liveTelemetry.jointsDeg
      : Array.isArray(vgLive?.current_q_deg)
      ? vgLive.current_q_deg
      : [];
  const vgSavedObsDeg =
    Array.isArray(vgLive?.observation_pose_deg) && vgLive.observation_pose_deg.length === 6
      ? vgLive.observation_pose_deg
      : Array.isArray(vgCfg?.observation_pose_deg)
      ? vgCfg.observation_pose_deg
      : [];
  const vgThreshVal = vgThreshDraft ?? vgCfg?.conf_threshold ?? 0.25;
  const vgAlgVal: GraspAlgorithm = vgCfg?.grasp_algorithm || "obb";
  const vgSidecup = Boolean(vgCfg?.use_sidecup);
  const vgActionMode: GraspActionMode = vgCfg?.action_mode || "pick_only";
  const vgSpeedVal: VisionGraspSpeed = vgCfg?.motion_speed || "standard";
  const vgClasses = vgCfg?.classes ?? [];
  const vgTarget = vgCfg?.selected_target ?? "";
  const vgTargetInputVal = vgTargetDraft ?? vgTarget;
  const vgDestVal = vgDestDraft ?? vgCfg?.destination ?? "";
  const heMode: HandEyeMode =
    heLive?.mode ||
    (String(otherFields.find((f) => f.name.includes("模式"))?.value ?? "").includes("eye_to_hand")
      ? "eye_to_hand"
      : "eye_in_hand");
  const heCamId =
    heLive?.cam_id ||
    (String(otherFields.find((f) => f.name.includes("相机"))?.value ?? "").includes("side_rgb")
      ? "side_rgb"
      : String(otherFields.find((f) => f.name.includes("相机"))?.value ?? "").includes("front_rgb")
      ? "front_rgb"
      : heMode === "eye_to_hand"
      ? "front_rgb"
      : "wrist_rgbd");
  const heWorkflowMode: "manual" | "auto" =
    heLive?.workflow_mode ||
    (String(otherFields.find((f) => f.name.includes("标定方式"))?.value ?? "").includes("auto") ? "auto" : "manual");
  const heDragActive = Boolean(heLive?.drag_active);
  const heAutoRunning = Boolean(heLive?.auto_running);
  const heMarkerMm = Math.round((heLive?.marker_size_m ?? 0.05) * 1000);
  const heDict = heLive?.aruco_dict || "DICT_4X4_50";
  const fieldGripDeg = parseNumericDeg(otherFields.find((f) => f.name.includes("当前 J7"))?.value);
  const liveGripDeg =
    typeof liveTelemetry?.gripperDeg === "number" && Number.isFinite(liveTelemetry.gripperDeg)
      ? liveTelemetry.gripperDeg
      : (fieldGripDeg ?? 0);

  const [dragDeg, setDragDeg] = useState<number | null>(null);
  const draggingRef = useRef(false);
  const sliderValue = dragDeg ?? Math.round(Math.min(320, Math.max(0, liveGripDeg)));
  const isBusy = Boolean(inlineStatus?.busy);

  const commitSliderTarget = (valOverride?: number) => {
    draggingRef.current = false;
    const tgt = valOverride ?? dragDeg;
    setDragDeg(null);
    if (tgt !== null && onGripperJogTarget) {
      onGripperJogTarget(Math.min(320, Math.max(0, tgt)), card);
    }
  };

  const visibleActions = React.useMemo(() => {
    if (isTeachSessionCard || isTeachReplayCard) {
      return [];
    }
    let list = showGripperControls && onGripperJogDelta
      ? card.actions.filter((act) => act !== "gripper_jog_close" && act !== "gripper_jog_open")
      : card.actions;
    if (isHandeyeWizard) {
      if (heWorkflowMode === "auto") {
        list = list.filter(
          (act) =>
            act !== "handeye_enter_free_teach" &&
            act !== "handeye_exit_free_teach" &&
            act !== "handeye_capture_sample"
        );
      } else {
        list = list.filter((act) => {
          if (act === "handeye_start_auto") return false;
          if (act === "handeye_enter_free_teach" && heDragActive) return false;
          if (act === "handeye_exit_free_teach" && !heDragActive) return false;
          return true;
        });
      }
    }
    return list;
  }, [card.actions, showGripperControls, onGripperJogDelta, isHandeyeWizard, heWorkflowMode, heDragActive, isTeachSessionCard, isTeachReplayCard]);

  return (
    <div className={`rb-sdui-card ${isVisualGraspWizard ? "rb-vg-card" : ""} ${isBusy || vgActiveBusy ? "is-busy" : ""}`}>
      {(isBusy || vgActiveBusy) && <div className="rb-card-beam" aria-hidden="true" />}
      <div className="rb-sdui-header">
        <span className="rb-sdui-title">
          {card.card_type === "VisualGraspCard" ? (
            <Crosshair size={14} className="rb-text-accent" style={{ flexShrink: 0 }} />
          ) : card.card_type === "CalibrationWizardCard" ? (
            <Wrench size={13} className="rb-text-warn" style={{ flexShrink: 0 }} />
          ) : card.card_type === "ErrorReplanCard" ? (
            <ShieldAlert size={13} className="rb-text-danger" style={{ flexShrink: 0 }} />
          ) : card.card_type === "ResultSummaryCard" ? (
            card.title.includes("未") || card.title.includes("超限") || card.title.includes("失败") || card.title.includes("预演") ? (
              <AlertTriangle size={13} className="rb-text-warn" style={{ flexShrink: 0 }} />
            ) : (
              <Check size={13} className="rb-text-ok" style={{ flexShrink: 0 }} />
            )
          ) : (
            <Sparkles size={13} className="rb-text-accent" style={{ flexShrink: 0 }} />
          )}
          <span>{card.title}</span>
        </span>
        <span className={RISK_STYLE[card.risk_tier] || "rb-pill"}>{card.risk_tier.replace(/_/g, " ")}</span>
      </div>

      {card.summary && (
        <p className="rb-sdui-summary">
          {isVisualGraspWizard && vgHasObsPose && vgSavedObsDeg.length === 6
            ? card.summary.replace(
                /已记忆默认观测位姿\s*\[[^\]]+\]/,
                `已记忆默认观测位姿 [${vgSavedObsDeg.map((v) => Number(v).toFixed(1) + "°").join(", ")}]`
              )
            : card.summary}
        </p>
      )}

      {stepList.length > 0 && (
        <div className="rb-step-chain">
          {stepList.map((raw, idx) => {
            const [stepId, pluginName] = raw.split(":");
            return (
              <React.Fragment key={`${raw}_${idx}`}>
                <span className="rb-step-pill" title={pluginName || stepId}>
                  <span className="rb-mono">{stepId}</span>
                </span>
                {idx < stepList.length - 1 && <ArrowRight size={10} className="rb-muted" />}
              </React.Fragment>
            );
          })}
        </div>
      )}

      {otherFields.length > 0 && (
        <div className="rb-sdui-kv-grid rb-mono">
          {otherFields.map((f) => {
            let valStr = typeof f.value === "string" ? f.value : JSON.stringify(f.value);
            if (isGripperWizard && liveTelemetry) {
              if (
                f.name.includes("当前 J7") &&
                typeof liveTelemetry.gripperDeg === "number" &&
                Number.isFinite(liveTelemetry.gripperDeg)
              ) {
                valStr = `${liveTelemetry.gripperDeg.toFixed(1)}°`;
              } else if (
                f.name.includes("触觉合力") &&
                typeof liveTelemetry.totalForceAdc === "number" &&
                Number.isFinite(liveTelemetry.totalForceAdc)
              ) {
                valStr = `${liveTelemetry.totalForceAdc.toFixed(1)} ADC`;
              }
            } else if (isHomeWizard && liveTelemetry) {
              if (f.name.includes("当前实机角度") && Array.isArray(liveTelemetry.jointsDeg) && liveTelemetry.jointsDeg.length === 6) {
                valStr = `[${liveTelemetry.jointsDeg.map((v) => v.toFixed(1)).join(", ")}]`;
              } else if (f.name === "自由拖动" && typeof liveTelemetry.freeTeachActive === "boolean") {
                valStr = liveTelemetry.freeTeachActive ? "ON · 95% 重力补偿" : "OFF";
              }
            } else if (isHandeyeWizard && liveTelemetry) {
              if (f.name === "自由拖动") {
                valStr = heDragActive ? "ON · 纯重力补偿 (按 Space 采帧)" : "OFF";
              } else if (f.name.includes("模式") && heLive?.mode) {
                valStr = heLive.mode === "eye_to_hand" ? "eye_to_hand (眼在手外)" : "eye_in_hand (眼在手上)";
              } else if (f.name.includes("标定方式") && heLive?.workflow_mode) {
                valStr = heLive.workflow_mode === "auto" ? "auto (自动多视角)" : "manual (手动重力拖动)";
              } else if (f.name.includes("标定板参数") && heLive) {
                valStr = `${heDict} · ${heMarkerMm} mm`;
              } else if (f.name.includes("已采 / 有效样本") && heLive) {
                valStr = `${heLive.sample_count} / 有效 ${heLive.valid_count} (至少需 4 组，推荐 6~8 组)`;
              }
            } else if (isGravityWizard) {
              if (f.name === "测试状态" && gravLive) {
                valStr = gravLive.active ? "开启中 · 零刚度重力补偿 (按 Space 锁定)" : "待机 · 高刚度保位 (按 Space 开启)";
              } else if (f.name.includes("当前补偿系数") && gravLive && Array.isArray(gravLive.gravity_ff_scale)) {
                const s234 = gravLive.gravity_ff_scale.slice(1, 4).map((v) => v.toFixed(3)).join(", ");
                valStr = `[${s234}]${gravLive.has_unsaved_changes ? " · 未保存" : ""}`;
              } else if (f.name.includes("当前实机角度") && Array.isArray(liveTelemetry?.jointsDeg) && liveTelemetry.jointsDeg.length === 6) {
                valStr = `[${liveTelemetry.jointsDeg.map((v) => v.toFixed(1)).join(", ")}]`;
              } else if (f.name === "松手漂移监测" && gravLive) {
                valStr = formatReleaseMonitor(gravLive);
              }
            } else if (isVisualGraspWizard && vgLive && vgCfg) {
              if (f.name === "观测位姿状态") {
                valStr = vgDragActive
                  ? "自由拖动中 · 请摆好位姿后记录"
                  : vgHasObsPose
                  ? vgAtObserve
                    ? "默认观测位姿已就位"
                    : "已记忆默认观测位姿"
                  : "待设定（尚未记录）";
              } else if (f.name === "默认观测位姿") {
                valStr =
                  vgHasObsPose && vgSavedObsDeg.length === 6
                    ? `[${vgSavedObsDeg.map((v) => Number(v).toFixed(1) + "°").join(", ")}]`
                    : "未设定（需先自由拖动记录）";
              } else if (f.name === "抓取算法") {
                valStr = vgAlgVal.toUpperCase() + (vgSidecup ? " + SideCup" : "");
              } else if (f.name === "识别阈值") {
                valStr = `${vgThreshVal.toFixed(2)} (${vgLive.detector_backend || "yoloe"})`;
              } else if (f.name === "运动速度") {
                const spMap: Record<VisionGraspSpeed, string> = {
                  slow: "轻柔 (0.25 rad/s)",
                  standard: "标准 (0.45 rad/s)",
                  fast: "高效 (0.68 rad/s)",
                  turbo: "敏捷 (0.90 rad/s)",
                };
                valStr = spMap[vgSpeedVal] || "标准 (0.45 rad/s)";
              } else if (f.name === "抓取 / 放置") {
                valStr =
                  vgActionMode === "pick_and_place"
                    ? `${vgTarget || "自动"} → ${vgDestVal || "tray"}`
                    : `${vgTarget || "自动"}（仅抓取）`;
              } else if (f.name === "识别类别数") {
                valStr = `${vgClasses.length} 类`;
              } else if (f.name === "任务模式") {
                valStr = vgActionMode === "pick_and_place" ? `抓取并放置 (${vgDestVal || "tray"})` : "仅抓取抬起";
              } else if (f.name === "触觉保护") {
                valStr =
                  vgLive.tactile_mode === "sen0705_closed_loop"
                    ? "SEN0705 50Hz 闭环"
                    : vgLive.tactile_mode === "motor_torque_fallback"
                    ? "J7 限矩轻柔降级"
                    : "仿真保护";
              }
            }
            return (
              <div key={f.name} className="rb-sdui-kv">
                <span className="rb-sdui-k">{f.name}</span>
                <span className="rb-sdui-v" title={valStr}>
                  {valStr}
                </span>
              </div>
            );
          })}
        </div>
      )}

      {showGripperControls && (
        <div className="rb-grip-panel">
          {onGripperJogTarget && (
            <div className="rb-grip-slider-row">
              <div className="rb-grip-slider-meta">
                <span className="rb-grip-slider-label">
                  <SlidersHorizontal size={11} />
                  <span>目标行程定位</span>
                </span>
                <span className="rb-mono rb-grip-slider-val">
                  {dragDeg !== null ? `松手定位至 ${sliderValue}°` : `实时 ${liveGripDeg.toFixed(1)}°`}
                </span>
              </div>
              <input
                type="range"
                className="rb-grip-slider"
                min={0}
                max={320}
                step={1}
                disabled={isBusy}
                value={sliderValue}
                aria-label="夹爪目标角度"
                onPointerDown={() => {
                  draggingRef.current = true;
                }}
                onChange={(e) => {
                  setDragDeg(Number(e.target.value));
                }}
                onPointerUp={() => commitSliderTarget()}
                onMouseUp={() => commitSliderTarget()}
                onTouchEnd={() => commitSliderTarget()}
                onKeyUp={(e) => {
                  if (
                    e.key === "ArrowLeft" ||
                    e.key === "ArrowRight" ||
                    e.key === "ArrowUp" ||
                    e.key === "ArrowDown" ||
                    e.key === "Home" ||
                    e.key === "End" ||
                    e.key === "PageUp" ||
                    e.key === "PageDown" ||
                    e.key === "Enter"
                  ) {
                    commitSliderTarget(Number((e.currentTarget as HTMLInputElement).value));
                  }
                }}
                onBlur={() => {
                  if (dragDeg !== null) commitSliderTarget();
                }}
              />
              <div className="rb-grip-scale rb-mono">
                <span>0° (全闭)</span>
                <span>160°</span>
                <span>320° (全开)</span>
              </div>
            </div>
          )}

          {onGripperJogDelta && (
            <div className="rb-grip-steps">
              {GRIPPER_JOG_STEPS.map((delta) => (
                <button
                  key={delta}
                  type="button"
                  className="rb-mini-btn rb-grip-step-btn rb-mono"
                  disabled={isBusy}
                  onClick={() => onGripperJogDelta(delta, card)}
                >
                  {delta > 0 ? `+${delta}°` : `${delta}°`}
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {showGravityControls && (
        <div className="rb-grav-tune-panel">
          <div className="rb-grip-slider-meta">
            <span className="rb-grip-slider-label">
              <SlidersHorizontal size={11} />
              <span>J2 / J3 / J4 重力补偿系数实时微调</span>
            </span>
            <span className="rb-mono rb-grip-slider-val">
              {gravLive?.has_unsaved_changes ? "已微调 · 待保存" : "已同步 Profile"}
            </span>
          </div>
          {GRAVITY_TUNE_AXES.map((ax) => {
            const val = gravLive?.gravity_ff_scale?.[ax.index];
            return (
              <div key={ax.index} className="rb-grav-tune-row">
                <span className="rb-grav-axis-name">{ax.label}</span>
                <span className="rb-mono rb-grav-axis-val">
                  {typeof val === "number" ? val.toFixed(3) : "-"}
                </span>
                <div className="rb-grav-axis-btns">
                  <button
                    type="button"
                    className="rb-mini-btn rb-mono"
                    disabled={isBusy}
                    onClick={() => onGravityTune?.(ax.index, -0.02, card)}
                  >
                    -0.02
                  </button>
                  <button
                    type="button"
                    className="rb-mini-btn rb-mono"
                    disabled={isBusy}
                    onClick={() => onGravityTune?.(ax.index, 0.02, card)}
                  >
                    +0.02
                  </button>
                </div>
              </div>
            );
          })}
          <div className="rb-grav-tune-hint">偏沉（下坠）点 +0.02 · 偏轻（上飘）点 -0.02 · 满意后点「保存当前系数」</div>
        </div>
      )}

      {isHandeyeWizard && (
        <div className="rb-he-card-config">
          <div className="rb-he-card-row">
            <div className="rb-segmented" style={{ flex: 1 }}>
              <button
                type="button"
                className={`rb-seg-btn ${heMode === "eye_in_hand" ? "active" : ""}`}
                style={{ flex: 1 }}
                disabled={isBusy || heAutoRunning}
                onClick={() => onHandEyeConfigChange?.({ mode: "eye_in_hand" }, card)}
              >
                眼在手上 (EIH)
              </button>
              <button
                type="button"
                className={`rb-seg-btn ${heMode === "eye_to_hand" ? "active" : ""}`}
                style={{ flex: 1 }}
                disabled={isBusy || heAutoRunning}
                onClick={() => onHandEyeConfigChange?.({ mode: "eye_to_hand" }, card)}
              >
                眼在手外 (ETH)
              </button>
            </div>
            <div className="rb-segmented" style={{ flex: 1 }}>
              <button
                type="button"
                className={`rb-seg-btn ${heWorkflowMode === "manual" ? "active" : ""}`}
                style={{ flex: 1 }}
                disabled={isBusy || heAutoRunning}
                onClick={() => onHandEyeConfigChange?.({ workflow_mode: "manual" }, card)}
              >
                手动重力拖动
              </button>
              <button
                type="button"
                className={`rb-seg-btn ${heWorkflowMode === "auto" ? "active" : ""}`}
                style={{ flex: 1 }}
                disabled={isBusy || heAutoRunning}
                onClick={() => onHandEyeConfigChange?.({ workflow_mode: "auto" }, card)}
              >
                自动多视角
              </button>
            </div>
          </div>

          <div className="rb-he-card-row">
            <select
              className="rb-select"
              style={{ flex: 1, fontSize: 11, padding: "3px 8px" }}
              value={heCamId}
              disabled={isBusy || heAutoRunning}
              onChange={(e) => onHandEyeConfigChange?.({ cam_id: e.target.value }, card)}
            >
              {(heMode === "eye_in_hand"
                ? [{ id: "wrist_rgbd", label: "腕部相机 (wrist_rgbd)" }]
                : [
                    { id: "front_rgb", label: "前置相机 (front_rgb)" },
                    { id: "side_rgb", label: "侧视相机 (side_rgb)" },
                  ]
              ).map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>

            <label className="rb-he-inline-input rb-mono">
              <span>边长</span>
              <input
                type="number"
                min={15}
                max={200}
                step={5}
                value={heMarkerMm}
                disabled={isBusy || heAutoRunning}
                onChange={(e) => {
                  const mm = Number(e.target.value);
                  if (Number.isFinite(mm) && mm >= 15 && mm <= 200) {
                    onHandEyeConfigChange?.({ marker_size_m: mm / 1000.0 }, card);
                  }
                }}
              />
              <span>mm</span>
            </label>

            <select
              className="rb-select rb-mono"
              style={{ fontSize: 11, padding: "3px 8px" }}
              value={heDict}
              disabled={isBusy || heAutoRunning}
              onChange={(e) => onHandEyeConfigChange?.({ aruco_dict: e.target.value }, card)}
            >
              <option value="DICT_4X4_50">4x4_50</option>
              <option value="DICT_5X5_50">5x5_50</option>
              <option value="DICT_6X6_50">6x6_50</option>
            </select>
          </div>

          <div className="rb-he-live-strip rb-mono">
            <span className={`rb-he-dot ${heLive?.live_detection?.detected ? "is-live" : ""}`} />
            <span style={{ flex: 1 }}>
              {heLive?.live_detection?.detected
                ? `ArUco ID=${heLive.live_detection.marker_id ?? 0} · Z=${(heLive.live_detection.distance_m ?? 0).toFixed(3)}m`
                : "等待右侧实时画面检出 ArUco 标定板"}
            </span>
            <span>
              样本 {heLive?.valid_count ?? 0}/{heLive?.sample_count ?? 0}
            </span>
          </div>

          {heLive?.last_result?.evaluation && heLive.last_result.cam_id === heCamId && (
            <div className="rb-he-card-verdict rb-mono">
              <span>
                评判: <b>{heLive.last_result.grade}</b> · 位置 {heLive.last_result.evaluation.pos_rmse_mm.toFixed(2)}mm · 旋转{" "}
                {heLive.last_result.evaluation.rot_rmse_deg.toFixed(2)}° ·{" "}
                {heLive.last_result.saved_to_shared ? "已存共享库" : "未覆盖共享库"}
              </span>
              {heLive.last_result.evaluation.worst_sample_idx !== null && (heLive.sample_count ?? 0) > 4 && (
                <button
                  type="button"
                  className="rb-mini-btn"
                  onClick={() => onHandEyeDeleteOutlier?.(heLive.last_result!.evaluation!.worst_sample_idx!, card)}
                >
                  剔除 #{heLive.last_result.evaluation.worst_sample_idx} 重算
                </button>
              )}
              {heLive.last_result.grade === "FAIL" && !heLive.last_result.saved_to_shared && (
                <button
                  type="button"
                  className="rb-mini-btn"
                  onClick={() => onHandEyeForceSave?.(card)}
                >
                  强制保存
                </button>
              )}
            </div>
          )}
        </div>
      )}

      {isVisualGraspWizard && (
        <div className="rb-vg-panel">
          {liveTelemetry?.isRealBackend &&
            (vgLive?.right_wall_verified === false || liveTelemetry?.rightWallVerified === false) && (
              <div
                className="rb-vg-dryrun-banner"
                style={{
                  borderColor: "rgba(220, 38, 38, 0.35)",
                  background: "rgba(220, 38, 38, 0.08)",
                  color: "var(--danger, #b91c1c)",
                }}
              >
                <span>
                  <ShieldAlert size={12} style={{ verticalAlign: "-2px", marginRight: 5 }} />
                  <b>右侧 340 mm 安全边界待验收</b>：
                  {vgLive?.right_wall_reason || liveTelemetry?.rightWallReason || "验收记录与当前装配签名不符，请到电机与总线核对现场验收"}
                </span>
                <button
                  type="button"
                  className="rb-mini-btn rb-btn-primary"
                  onClick={() => onAction("open_wall_acceptance", card)}
                >
                  前往右侧边界现场验收
                </button>
              </div>
            )}
          {liveTelemetry?.isRealBackend && liveTelemetry?.executionMode === "REAL_DRY_RUN" && (
            <div className="rb-vg-dryrun-banner">
              <span>
                <AlertTriangle size={12} style={{ verticalAlign: "-2px", marginRight: 5 }} />
                当前处于 <b>Dry-Run 影子预演</b>，机械臂不会实际运动（开启使能后将自动切真机 Auto）
              </span>
              <button
                type="button"
                className="rb-mini-btn rb-btn-primary"
                onClick={() => onAction("grasp_switch_real_auto", card)}
              >
                切至真机 Auto
              </button>
            </div>
          )}

          {/* Dynamic 4-step pipeline stepper */}
          <div className="rb-vg-stepper">
            {[
              {
                key: "observe_pose",
                label: "观测位姿",
                active: vgStage === "teaching_pose" || vgStage === "moving_observe" || vgStage === "moving_home",
                done: Boolean(
                  vgHasObsPose &&
                    !vgDragActive &&
                    (vgAtObserve || vgStage === "detecting" || vgStage === "planning" || vgStage === "executing" || vgStage === "done")
                ),
              },
              {
                key: "detecting",
                label: "YOLOE 识别",
                active: vgStage === "detecting",
                done: Boolean(
                  (vgLive?.detections_count ?? vgObjs.length) > 0 &&
                    (vgStage === "idle" || vgStage === "planning" || vgStage === "executing" || vgStage === "done")
                ),
              },
              {
                key: "planning",
                label: "抓姿规划",
                active: vgStage === "planning",
                done: Boolean(
                  (vgLive?.candidates_count ?? 0) > 0 && (vgStage === "idle" || vgStage === "executing" || vgStage === "done")
                ),
              },
              {
                key: "executing",
                label: "安全抓取",
                active: vgStage === "executing",
                done: vgStage === "done",
              },
            ].map((st, idx) => (
              <div key={st.key} className={`rb-vg-step ${st.active ? "is-active" : st.done ? "is-done" : ""}`}>
                <span className="rb-vg-step-dot">{st.done && !st.active ? <Check size={9} /> : idx + 1}</span>
                <span>{st.label}</span>
              </div>
            ))}
          </div>

          {/* Interactive Observation Pose Drag / Reuse Console */}
          <div className={`rb-vg-pose-box ${vgDragActive ? "is-dragging" : vgHasObsPose ? "is-saved" : "is-unset"}`}>
            <div className="rb-vg-pose-head">
              <span className="rb-row" style={{ gap: 6, minWidth: 0 }}>
                <span className={`rb-he-dot ${vgDragActive || vgHasObsPose ? "is-live" : ""}`} />
                <Hand size={12} className={vgDragActive ? "rb-text-accent" : "rb-muted"} />
                <span className="rb-vg-pose-title">
                  {vgDragActive
                    ? "自由拖动示教中 · 重力补偿已开启"
                    : vgHasObsPose
                    ? vgAtObserve
                      ? "默认观测位姿已就位"
                      : "已记忆默认观测位姿（可沿用或重设）"
                    : "尚未设定观测位姿 · 请先自由拖动摆位"}
                </span>
              </span>
              <div className="rb-vg-pose-actions">
                {vgDragActive ? (
                  <>
                    <button
                      type="button"
                      className="rb-mini-btn rb-btn-primary"
                      disabled={isBusy || vgActiveBusy}
                      onClick={() => onAction("grasp_pose_record_detect", card)}
                    >
                      锁定记录并识别
                    </button>
                    <button
                      type="button"
                      className="rb-mini-btn"
                      disabled={isBusy}
                      onClick={() => onAction("grasp_pose_cancel_drag", card)}
                    >
                      取消拖动
                    </button>
                  </>
                ) : vgHasObsPose ? (
                  <>
                    <button
                      type="button"
                      className="rb-mini-btn rb-btn-primary"
                      disabled={isBusy || vgActiveBusy}
                      onClick={() => onAction("grasp_use_default_pose_detect", card)}
                    >
                      沿用并识别
                    </button>
                    <button
                      type="button"
                      className="rb-mini-btn"
                      disabled={isBusy || vgActiveBusy}
                      onClick={() => onAction("grasp_move_observe_only", card)}
                    >
                      回观测位姿
                    </button>
                    <button
                      type="button"
                      className="rb-mini-btn"
                      disabled={isBusy || vgActiveBusy}
                      onClick={() => onAction("grasp_pose_enter_drag", card)}
                    >
                      重新拖动
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    className="rb-mini-btn rb-btn-primary"
                    disabled={isBusy || vgActiveBusy}
                    onClick={() => onAction("grasp_pose_enter_drag", card)}
                  >
                    开启自由拖动设定位姿
                  </button>
                )}
              </div>
            </div>
            <div className="rb-vg-pose-angles rb-mono">
              {vgDragActive ? (
                <span>
                  实时关节角:{" "}
                  {vgLiveAnglesDeg.length === 6
                    ? `[${vgLiveAnglesDeg.map((v) => Number(v).toFixed(1) + "°").join(", ")}]`
                    : "读取中…"}
                  {" · "}拖至清晰俯视桌面后点击「锁定记录并识别」
                </span>
              ) : vgHasObsPose && vgSavedObsDeg.length === 6 ? (
                <span>
                  默认位姿 J1–J6: [{vgSavedObsDeg.map((v) => Number(v).toFixed(1) + "°").join(", ")}]
                </span>
              ) : (
                <span>提示：系统不会自动回 HOME；请先轻扶机械臂拖至桌面最佳观测位姿并记录</span>
              )}
            </div>
          </div>

          {/* Algorithm Segmented Control + SideCup Toggle */}
          <div className="rb-vg-row">
            <span className="rb-vg-label">抓取算法</span>
            <div className="rb-segmented" style={{ flex: 1 }}>
              {(
                [
                  { id: "obb", label: "OBB 几何" },
                  { id: "graspnet", label: "GraspNet" },
                  { id: "anygrasp", label: "AnyGrasp" },
                ] as const
              ).map((algOpt) => {
                const cap = vgLive?.capabilities?.[algOpt.id];
                const avail = cap ? cap.available : true;
                const active = vgAlgVal === algOpt.id;
                return (
                  <button
                    key={algOpt.id}
                    type="button"
                    className={`rb-seg-btn ${active ? "active" : ""}`}
                    style={{ flex: 1, display: "inline-flex", alignItems: "center", justifyContent: "center", gap: 5 }}
                    disabled={isBusy || vgActiveBusy}
                    title={cap?.reason || algOpt.label}
                    onClick={() => onVisionGraspConfigChange?.({ grasp_algorithm: algOpt.id }, card)}
                  >
                    <span
                      className={`rb-vg-cap-dot ${avail ? "is-ok" : "is-warn"}`}
                      aria-hidden="true"
                    />
                    <span>{algOpt.label}</span>
                  </button>
                );
              })}
            </div>
            <button
              type="button"
              className={`rb-chip rb-vg-sidecup ${vgSidecup ? "is-active" : ""}`}
              disabled={isBusy || vgActiveBusy}
              title="对直立杯/瓶启用 SideCup 斜侧抱抓（关闭时严格纯用上方所选算法对比效果）"
              onClick={() => onVisionGraspConfigChange?.({ use_sidecup: !vgSidecup }, card)}
            >
              SideCup {vgSidecup ? "ON" : "OFF"}
            </button>
          </div>

          {/* Threshold Slider + Numeric Input */}
          <div className="rb-vg-row">
            <span className="rb-vg-label">识别阈值</span>
            <div className="rb-vg-slider-wrap">
              <input
                type="range"
                className="rb-grip-slider rb-vg-slider"
                min={0.05}
                max={0.95}
                step={0.01}
                disabled={isBusy}
                value={vgThreshVal}
                style={{
                  background: `linear-gradient(90deg, var(--accent) ${((vgThreshVal - 0.05) / 0.9) * 100}%, var(--border-strong) ${((vgThreshVal - 0.05) / 0.9) * 100}%)`,
                }}
                onChange={(e) => setVgThreshDraft(Number(e.target.value))}
                onPointerUp={() => {
                  if (vgThreshDraft !== null) {
                    const val = vgThreshDraft;
                    setVgThreshDraft(null);
                    onVisionGraspConfigChange?.({ conf_threshold: val }, card);
                  }
                }}
                onMouseUp={() => {
                  if (vgThreshDraft !== null) {
                    const val = vgThreshDraft;
                    setVgThreshDraft(null);
                    onVisionGraspConfigChange?.({ conf_threshold: val }, card);
                  }
                }}
                onTouchEnd={() => {
                  if (vgThreshDraft !== null) {
                    const val = vgThreshDraft;
                    setVgThreshDraft(null);
                    onVisionGraspConfigChange?.({ conf_threshold: val }, card);
                  }
                }}
              />
            </div>
            <label className="rb-he-inline-input rb-mono">
              <input
                type="number"
                min={0.05}
                max={0.95}
                step={0.05}
                value={Number(vgThreshVal.toFixed(2))}
                disabled={isBusy}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v) && v >= 0.05 && v <= 0.95) {
                    setVgThreshDraft(null);
                    onVisionGraspConfigChange?.({ conf_threshold: v }, card);
                  }
                }}
              />
            </label>
          </div>

          {/* 4-Tier Motion Speed Selector */}
          <div className="rb-vg-row">
            <span className="rb-vg-label">运动速度</span>
            <div className="rb-segmented rb-vg-speed-seg" style={{ flex: 1 }}>
              {(
                [
                  { id: "slow", label: "轻柔 0.25", hint: "0.25 rad/s · 精细轻拿，适合易碎品与观察" },
                  { id: "standard", label: "标准 0.45", hint: "0.45 rad/s · 均衡稳定，日常默认" },
                  { id: "fast", label: "高效 0.68", hint: "0.68 rad/s · 流畅节拍，末段自动降速" },
                  { id: "turbo", label: "敏捷 0.90", hint: "0.90 rad/s · 高速响应，末段自动降速" },
                ] as const
              ).map((sp) => (
                <button
                  key={sp.id}
                  type="button"
                  className={`rb-seg-btn ${vgSpeedVal === sp.id ? "active" : ""}`}
                  style={{ flex: 1 }}
                  disabled={isBusy || vgActiveBusy}
                  title={sp.hint}
                  onClick={() => onVisionGraspConfigChange?.({ motion_speed: sp.id, trigger_redetect: false }, card)}
                >
                  {sp.label}
                </button>
              ))}
            </div>
          </div>

          {/* Explicit Target & Place Label Inputs */}
          <div className="rb-vg-io-grid">
            <label className="rb-vg-io-field">
              <span className="rb-vg-io-label">抓取目标标签</span>
              <div className="rb-vg-io-input-wrap">
                <input
                  type="text"
                  className="rb-vg-class-input"
                  style={{ width: "100%" }}
                  placeholder="如 toy / cup / #1 (留空自动选)"
                  value={vgTargetInputVal}
                  disabled={isBusy}
                  onChange={(e) => setVgTargetDraft(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      const t = (vgTargetDraft ?? vgTarget).trim();
                      setVgTargetDraft(null);
                      onVisionGraspConfigChange?.({ selected_target: t, trigger_redetect: Boolean(vgHasObsPose) }, card);
                    }
                  }}
                  onBlur={() => {
                    if (vgTargetDraft !== null) {
                      const t = vgTargetDraft.trim();
                      setVgTargetDraft(null);
                      if (t !== vgTarget) {
                        onVisionGraspConfigChange?.({ selected_target: t, trigger_redetect: Boolean(vgHasObsPose) }, card);
                      }
                    }
                  }}
                />
                {vgTargetInputVal && (
                  <button
                    type="button"
                    className="rb-vg-io-clear"
                    title="清空指定抓取目标"
                    onClick={() => {
                      setVgTargetDraft(null);
                      onVisionGraspConfigChange?.({ selected_target: "", trigger_redetect: false }, card);
                    }}
                  >
                    <X size={11} />
                  </button>
                )}
              </div>
            </label>

            <label className="rb-vg-io-field">
              <span className="rb-vg-io-label">放置目标标签</span>
              <div className="rb-vg-io-input-wrap">
                <input
                  type="text"
                  className="rb-vg-class-input"
                  style={{ width: "100%" }}
                  placeholder="如 box / tray"
                  value={vgDestVal}
                  disabled={isBusy}
                  onChange={(e) => setVgDestDraft(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      const d = (vgDestDraft ?? vgCfg?.destination ?? "").trim();
                      setVgDestDraft(null);
                      onVisionGraspConfigChange?.(
                        {
                          destination: d,
                          action_mode: d ? "pick_and_place" : vgActionMode,
                          trigger_redetect: false,
                        },
                        card
                      );
                    }
                  }}
                  onBlur={() => {
                    if (vgDestDraft !== null) {
                      const d = vgDestDraft.trim();
                      setVgDestDraft(null);
                      if (d !== (vgCfg?.destination ?? "")) {
                        onVisionGraspConfigChange?.(
                          {
                            destination: d,
                            action_mode: d ? "pick_and_place" : vgActionMode,
                            trigger_redetect: false,
                          },
                          card
                        );
                      }
                    }
                  }}
                />
                {vgDestVal && (
                  <button
                    type="button"
                    className="rb-vg-io-clear"
                    title="清空放置目标"
                    onClick={() => {
                      setVgDestDraft(null);
                      onVisionGraspConfigChange?.({ destination: "", trigger_redetect: false }, card);
                    }}
                  >
                    <X size={11} />
                  </button>
                )}
              </div>
            </label>
          </div>

          {/* Editable YOLOE Object Classes */}
          <div className="rb-vg-classes-box">
            <div className="rb-vg-classes-head">
              <span className="rb-vg-label">检测类别 ({vgClasses.length})</span>
              <div className="rb-row" style={{ gap: 5 }}>
                <input
                  type="text"
                  className="rb-vg-class-input"
                  placeholder="添加类别 (如 cup, 充电宝)"
                  value={vgNewClass}
                  onChange={(e) => setVgNewClass(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && vgNewClass.trim()) {
                      e.preventDefault();
                      const vals = vgNewClass
                        .split(/[,，、]+/)
                        .map((s) => s.trim())
                        .filter(Boolean);
                      if (vals.length > 0) {
                        onVisionGraspConfigChange?.({ add_classes: vals }, card);
                        setVgNewClass("");
                      }
                    }
                  }}
                />
                <button
                  type="button"
                  className="rb-mini-btn"
                  disabled={!vgNewClass.trim() || isBusy}
                  onClick={() => {
                    const vals = vgNewClass
                      .split(/[,，、]+/)
                      .map((s) => s.trim())
                      .filter(Boolean);
                    if (vals.length > 0) {
                      onVisionGraspConfigChange?.({ add_classes: vals }, card);
                      setVgNewClass("");
                    }
                  }}
                >
                  <Plus size={11} />
                  添加
                </button>
                <button
                  type="button"
                  className="rb-mini-btn"
                  disabled={isBusy}
                  title="恢复默认 18 个桌面物体类别"
                  onClick={() => onVisionGraspConfigChange?.({ reset_classes: true }, card)}
                >
                  <RotateCcw size={10} />
                  重置
                </button>
              </div>
            </div>
            <div className="rb-vg-class-chips">
              {vgClasses.map((cls) =>
                vgRenamingClass?.old === cls ? (
                  <span key={cls} className="rb-vg-class-chip is-editing">
                    <input
                      type="text"
                      autoFocus
                      value={vgRenamingClass.draft}
                      onChange={(e) => setVgRenamingClass({ old: cls, draft: e.target.value })}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && vgRenamingClass.draft.trim()) {
                          onVisionGraspConfigChange?.(
                            { rename_class: { old: cls, new: vgRenamingClass.draft.trim() } },
                            card
                          );
                          setVgRenamingClass(null);
                        } else if (e.key === "Escape") {
                          setVgRenamingClass(null);
                        }
                      }}
                      onBlur={() => {
                        if (vgRenamingClass.draft.trim() && vgRenamingClass.draft.trim() !== cls) {
                          onVisionGraspConfigChange?.(
                            { rename_class: { old: cls, new: vgRenamingClass.draft.trim() } },
                            card
                          );
                        }
                        setVgRenamingClass(null);
                      }}
                    />
                  </span>
                ) : (
                  <span key={cls} className="rb-vg-class-chip rb-mono">
                    <span
                      title="点击修改此类别名称"
                      style={{ cursor: "pointer" }}
                      onClick={() => setVgRenamingClass({ old: cls, draft: cls })}
                    >
                      {cls}
                    </span>
                    <button
                      type="button"
                      aria-label={`移除 ${cls}`}
                      onClick={() => onVisionGraspConfigChange?.({ remove_classes: [cls] }, card)}
                    >
                      <X size={10} />
                    </button>
                  </span>
                )
              )}
            </div>
          </div>

          {/* Action Mode & Detected Targets Strip */}
          <div className="rb-vg-row" style={{ flexWrap: "wrap" }}>
            <span className="rb-vg-label">任务模式</span>
            <div className="rb-segmented">
              <button
                type="button"
                className={`rb-seg-btn ${vgActionMode === "pick_only" ? "active" : ""}`}
                disabled={isBusy}
                onClick={() => onVisionGraspConfigChange?.({ action_mode: "pick_only", trigger_redetect: false }, card)}
              >
                仅抓取抬起
              </button>
              <button
                type="button"
                className={`rb-seg-btn ${vgActionMode === "pick_and_place" ? "active" : ""}`}
                disabled={isBusy}
                onClick={() => onVisionGraspConfigChange?.({ action_mode: "pick_and_place", trigger_redetect: false }, card)}
              >
                抓取并放置
              </button>
            </div>
            {vgActionMode === "pick_and_place" && vgDestVal && (
              <span className="rb-pill rb-mono" style={{ fontSize: 10.5 }}>
                放置 → {vgDestVal}
              </span>
            )}
          </div>

          <div className="rb-vg-targets-strip">
            <span className="rb-vg-label">目标选择</span>
            {vgObjs.length > 0 ? (
              <div className="rb-row" style={{ gap: 5, flexWrap: "wrap", flex: 1 }}>
                {vgObjs.map((o) => {
                  const key = `#${o.obj_id}`;
                  const selected = vgTarget === key || vgTarget === o.label;
                  return (
                    <button
                      key={o.obj_id}
                      type="button"
                      className={`rb-chip rb-mono ${selected ? "is-active" : ""}`}
                      onClick={() => onVisionGraspConfigChange?.({ selected_target: key }, card)}
                    >
                      <span>#{o.obj_id}</span>
                      <span>{o.label}</span>
                      <span className="rb-muted">{o.confidence.toFixed(2)}</span>
                    </button>
                  );
                })}
              </div>
            ) : (
              <span className="rb-muted" style={{ fontSize: 11 }}>
                {vgDragActive
                  ? "当前正处于自由拖动设定观测位姿中，确认角度后点击上方「锁定记录并识别」"
                  : vgHasObsPose
                  ? `暂未检出符合阈值 (${vgThreshVal.toFixed(2)}) 的物体，点击「沿用并识别」刷新`
                  : "尚未设定观测位姿：请先点击「开启自由拖动设定位姿」拖动摆位并记录"}
              </span>
            )}
            <button type="button" className="rb-mini-btn" onClick={() => onAction("open_gripper", card)} title="一键打开夹爪">
              打开夹爪
            </button>
          </div>

          <details style={{ fontSize: 11.5, marginTop: 4 }}>
            <summary style={{ cursor: "pointer", fontWeight: 600 }}>高级参数微调（工作空间 / XYZ 补偿 / 指尖下探 / 力度 / CBF）</summary>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, marginTop: 6 }}>
              <label className="rb-mono" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4 }}>
                <span>半径 m</span>
                <input
                  type="number"
                  step={0.02}
                  min={0.2}
                  max={0.5}
                  style={{ width: 68 }}
                  defaultValue={Number((vgCfg as Record<string, unknown> | undefined)?.workspace_max_radius_m ?? 0.42)}
                  onBlur={(e) => onVisionGraspConfigChange?.({ workspace_max_radius_m: Number(e.target.value), trigger_redetect: false }, card)}
                />
              </label>
              <label className="rb-mono" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4 }}>
                <span>下探偏置 mm</span>
                <input
                  type="number"
                  step={1}
                  min={-30}
                  max={30}
                  style={{ width: 68 }}
                  defaultValue={Math.round(Number((vgCfg as Record<string, unknown> | undefined)?.grasp_depth_bias_m ?? 0) * 1000)}
                  onBlur={(e) => onVisionGraspConfigChange?.({ grasp_depth_bias_m: Number(e.target.value) / 1000, trigger_redetect: false }, card)}
                />
              </label>
              <label className="rb-mono" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4 }}>
                <span>桌面间隙 mm</span>
                <input
                  type="number"
                  step={1}
                  min={2}
                  max={60}
                  style={{ width: 68 }}
                  defaultValue={Math.round(Number((vgCfg as Record<string, unknown> | undefined)?.table_clearance_m ?? 0.01) * 1000)}
                  onBlur={(e) => onVisionGraspConfigChange?.({ table_clearance_m: Number(e.target.value) / 1000, trigger_redetect: false }, card)}
                />
              </label>
              <label className="rb-mono" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4 }}>
                <span>力度档位</span>
                <select
                  defaultValue={String((vgCfg as Record<string, unknown> | undefined)?.force_tier ?? "auto")}
                  onChange={(e) => onVisionGraspConfigChange?.({ force_tier: e.target.value, trigger_redetect: false }, card)}
                >
                  <option value="auto">auto (刚度探测)</option>
                  <option value="L1_ultra_soft">L1 超轻</option>
                  <option value="L2_soft">L2 柔和</option>
                  <option value="L3_gentle">L3 轻握</option>
                  <option value="L4_standard">L4 标准</option>
                  <option value="L5_firm">L5 稳固</option>
                  <option value="L6_max">L6 强力</option>
                </select>
              </label>
              <label style={{ display: "inline-flex", alignItems: "center", gap: 4, gridColumn: "1 / -1", cursor: "pointer" }}>
                <input
                  type="checkbox"
                  defaultChecked={(vgCfg as Record<string, unknown> | undefined)?.cbf_enabled !== false}
                  onChange={(e) => onVisionGraspConfigChange?.({ cbf_enabled: e.target.checked, trigger_redetect: false }, card)}
                />
                启用 CBF 实时障碍物避让（默认开启）
              </label>
            </div>
          </details>

          <div className="rb-he-live-strip rb-mono">
            <span className={`rb-he-dot ${vgDragActive || vgAtObserve ? "is-live" : ""}`} />
            <span style={{ flex: 1 }}>
              {vgDragActive
                ? "拖动示教中 (FREE_TEACH)"
                : vgAtObserve
                ? "观测位姿就绪"
                : vgHasObsPose
                ? "已记忆默认位姿 · 待就位"
                : "待拖动设定观测位姿"} ·{" "}
              {vgLive?.tactile_mode === "motor_torque_fallback"
                ? "SEN0705 离线 (J7 限矩轻柔保护)"
                : vgLive?.tactile_mode === "sen0705_closed_loop"
                ? "SEN0705 50Hz 闭环"
                : "仿真安全保护"}
              {typeof vgLive?.top_score === "number" ? ` · 最高抓姿 ${vgLive.top_score.toFixed(2)}` : ""}
            </span>
            {vgLive?.last_error && <span className="rb-text-danger">{vgLive.last_error}</span>}
          </div>
        </div>
      )}

      {isTeachSessionCard && currentTeachSession && (
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            gap: 8,
            padding: "8px 10px",
            borderRadius: 8,
            border: "1px solid var(--border)",
            background: "var(--surface-2, rgba(255,255,255,0.03))",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
            <span className={`rb-pill rb-mono ${ftState === "recording" ? "rb-pill-ok" : ftState === "paused" || ftState === "naming" ? "rb-pill-warn" : ""}`}>
              {ftState === "armed"
                ? "🔒 已锁死待命 · 按 Space 开始拖动"
                : ftState === "recording"
                ? "🟢 拖动录制中 · Space 暂停锁死 · G 夹爪 · Enter 结束"
                : ftState === "paused"
                ? "🟡 已暂停锁死 · Space 继续 · G 原地开合夹爪 · Enter 结束"
                : ftState === "naming"
                ? "✏️ 示教已结束（已锁死）· 请输入路径名称"
                : ftLive?.last_saved_path_name
                ? `✅ 已保存：${ftLive.last_saved_path_name}`
                : "待机"}
            </span>
            <span className="rb-pill rb-mono" title={ftLive?.evdev_error || ""}>
              {ftLive?.evdev_active ? "全局键盘 ON" : "界面热键"}
            </span>
          </div>

          <div className="rb-mono" style={{ display: "flex", gap: 12, flexWrap: "wrap", fontSize: 11, opacity: 0.9 }}>
            <span>帧数: {ftLive?.frames_recorded ?? 0}</span>
            <span>有效时长: {(ftLive?.duration_s ?? 0).toFixed(1)}s</span>
            <span>分段: {ftLive?.segment_count ?? 0}</span>
            <span>
              夹爪: {ftLive?.gripper_open ? "张开" : "闭合"} ({(ftLive?.gripper_deg ?? 0).toFixed(0)}°) · 动作 {ftLive?.gripper_events ?? 0} 次
            </span>
          </div>

          {ftLive?.input_error && <div role="alert">{ftLive.input_error}</div>}
          {ftLive?.guard_reason && (
            <div className="rb-sdui-inline-status is-warn">
              <AlertTriangle size={12} style={{ flexShrink: 0 }} />
              <span>实时控制提示：{ftLive.guard_reason}</span>
            </div>
          )}

          {ftState === "naming" ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                <input
                  ref={teachNameInputRef}
                  type="text"
                  className="rb-input rb-mono"
                  style={{ flex: 1, minWidth: 180 }}
                  placeholder="输入路径名称（支持中文/英文，如 倒水路径）"
                  value={teachNameDraft}
                  onChange={(e) => {
                    setTeachNameDraft(e.target.value);
                    setTeachDuplicateName(null);
                    setTeachSaveMsg("");
                  }}
                  onKeyDown={(e) => {
                    if (!e.nativeEvent.isComposing && !e.repeat && e.key === "Enter" && teachNameDraft.trim() && !teachSaveBusy && onTeachSavePath) {
                      e.preventDefault();
                      setTeachSaveBusy(true);
                      void onTeachSavePath(teachNameDraft.trim(), false, card)
                        .then((res) => {
                          if (res && !res.ok && res.error === "name_exists") {
                            setTeachDuplicateName(teachNameDraft.trim());
                            setTeachSaveMsg(`路径「${teachNameDraft.trim()}」已存在，请覆盖或更换名称。`);
                          } else if (res && res.ok) {
                            setTeachDuplicateName(null);
                            setTeachSaveMsg(res.message || "已保存示教路径。");
                            setTeachNameDraft("");
                          }
                        })
                        .finally(() => setTeachSaveBusy(false));
                    }
                  }}
                />
                <button
                  type="button"
                  className="rb-btn rb-btn-primary"
                  disabled={!teachNameDraft.trim() || teachSaveBusy}
                  onClick={() => {
                    if (!onTeachSavePath) return;
                    setTeachSaveBusy(true);
                    void onTeachSavePath(teachNameDraft.trim(), false, card)
                      .then((res) => {
                        if (res && !res.ok && res.error === "name_exists") {
                          setTeachDuplicateName(teachNameDraft.trim());
                          setTeachSaveMsg(`路径「${teachNameDraft.trim()}」已存在，请覆盖或更换名称。`);
                        } else if (res && res.ok) {
                          setTeachDuplicateName(null);
                          setTeachSaveMsg(res.message || "已保存示教路径。");
                          setTeachNameDraft("");
                        }
                      })
                      .finally(() => setTeachSaveBusy(false));
                  }}
                >
                  <Check size={11} />
                  保存路径
                </button>
                {teachDuplicateName && (
                  <button
                    type="button"
                    className="rb-btn rb-btn-danger"
                    disabled={teachSaveBusy}
                    onClick={() => {
                      if (!onTeachSavePath) return;
                      setTeachSaveBusy(true);
                      void onTeachSavePath(teachDuplicateName, true, card)
                        .then((res) => {
                          if (res && res.ok) {
                            setTeachDuplicateName(null);
                            setTeachSaveMsg(res.message || "已覆盖保存。");
                            setTeachNameDraft("");
                          }
                        })
                        .finally(() => setTeachSaveBusy(false));
                    }}
                  >
                    覆盖保存
                  </button>
                )}
                <button type="button" className="rb-btn" onClick={() => onAction("teach_session_discard", card)}>
                  <X size={11} />
                  放弃
                </button>
              </div>
              {teachSaveMsg && <span style={{ fontSize: 11, opacity: 0.85 }}>{teachSaveMsg}</span>}
              {ftLive?.paths_dir && (
                <span className="rb-mono rb-muted" style={{ fontSize: 10 }}>
                  保存目录: {ftLive.paths_dir}
                </span>
              )}
            </div>
          ) : (ftState === "armed" || ftState === "recording" || ftState === "paused") ? (
            <div className="rb-sdui-actions" style={{ marginTop: 2 }}>
              <button type="button" className="rb-btn rb-btn-primary" onClick={() => onAction("teach_session_toggle", card)}>
                <Hand size={11} />
                {ftState === "armed" ? "开始拖动 (Space)" : ftState === "recording" ? "暂停锁死 (Space)" : "继续拖动 (Space)"}
              </button>
              <button type="button" className="rb-btn" onClick={() => onAction("teach_session_gripper", card)}>
                {ftLive?.gripper_open ? "闭合夹爪 (G)" : "张开夹爪 (G)"}
              </button>
              <button type="button" className="rb-btn rb-btn-primary" onClick={() => onAction("teach_session_finish", card)}>
                <Check size={11} />
                结束并命名 (Enter)
              </button>
              <button type="button" className="rb-btn rb-btn-danger" onClick={() => onAction("teach_session_discard", card)}>
                <X size={11} />
                放弃
              </button>
            </div>
          ) : null}
        </div>
      )}

      {isTeachReplayCard && (
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            gap: 8,
            padding: "8px 10px",
            borderRadius: 8,
            border: "1px solid var(--border)",
            background: "var(--surface-2, rgba(255,255,255,0.03))",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <span className="rb-muted" style={{ fontSize: 11 }}>速度倍率:</span>
            {([0.5, 0.75, 1.0, 1.2] as const).map((sp) => (
              <button
                key={sp}
                type="button"
                className={`rb-mini-btn rb-mono ${Math.abs(teachSpeedScale - sp) < 0.01 ? "is-active" : ""}`}
                onClick={() => setTeachSpeedScale(sp)}
              >
                {sp}x
              </button>
            ))}
          </div>

          {ftLive?.replay_path_name === teachPathNameField && ftLive.replay_error && (
            <div role="alert">{ftLive.replay_error === "cancelled" ? "回放已中止" : `回放失败：${ftLive.replay_error}`}</div>
          )}
          {ftLive && (ftLive.replaying || ftLive.replay_paused) && ftLive.replay_path_name === teachPathNameField ? (
            <>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <div style={{ flex: 1, height: 6, borderRadius: 4, background: "rgba(128,128,128,0.25)", overflow: "hidden" }}>
                  <div
                    style={{
                      width: `${Math.min(100, Math.round((ftLive.replay_progress ?? 0) * 100))}%`,
                      height: "100%",
                      background: ftLive.replay_paused ? "var(--warn, #f59e0b)" : "var(--accent, #3b82f6)",
                      transition: "width 120ms linear",
                    }}
                  />
                </div>
                <span className="rb-mono" style={{ fontSize: 11 }}>
                  {Math.round((ftLive.replay_progress ?? 0) * 100)}% ({ftLive.replay_step ?? 0}/{ftLive.replay_total ?? 0})
                </span>
              </div>
              <div className="rb-sdui-actions" style={{ marginTop: 2 }}>
                <button type="button" className="rb-btn" onClick={() => onAction("teach_replay_pause", card)}>
                  {ftLive.replay_paused ? "继续回放 (Space)" : "暂停回放 (Space)"}
                </button>
                <button type="button" className="rb-btn rb-btn-danger" onClick={() => onAction("teach_replay_stop", card)}>
                  <X size={11} />
                  中止 (Esc)
                </button>
              </div>
            </>
          ) : !card.actions.length ? (
            <span className="rb-muted">本次审批已结束</span>
          ) : (
            <div className="rb-sdui-actions" style={{ marginTop: 2 }}>
              <button
                type="button"
                className="rb-btn"
                onClick={() =>
                  onTeachReplayPath
                    ? onTeachReplayPath(teachPathNameField, "dry", teachSpeedScale, card)
                    : onAction("teach_replay_dry", card)
                }
              >
                <Play size={11} />
                3D 影子预演
              </button>
              <button
                type="button"
                className="rb-btn rb-btn-primary"
                disabled={!canRunReplay}
                title={canRunReplay ? "" : "请在可执行模式下重新申请回放"}
                onClick={() =>
                  onTeachReplayPath
                    ? onTeachReplayPath(teachPathNameField, "run", teachSpeedScale, card)
                    : onAction("teach_replay_run", card)
                }
              >
                <Play size={11} />
                批准并运行
              </button>
              <button type="button" className="rb-btn rb-btn-danger" onClick={() => onAction("cancel", card)}>
                <X size={11} />
                取消
              </button>
            </div>
          )}
        </div>
      )}

      {card.card_type === "ForceControlCard" && (() => {
        const wsLive = (liveTelemetry?.skillWorkspace ?? {}) as { config?: Record<string, unknown>; teach_state?: { active?: boolean; target?: string; last_message?: string }; handover_waiting?: boolean };
        const wsCfg = wsLive.config ?? {};
        const tauNorm = Number(liveTelemetry?.tauExtNormNm ?? 0);
        const pct = Math.min(100, Math.round((tauNorm / 6.0) * 100));
        const stype = String(card.fields.find((f) => f.name === "skill_type")?.value || "patrol");
        const wps = Array.isArray(wsCfg.patrol_waypoints) ? (wsCfg.patrol_waypoints as Array<{ id?: string; wp_id?: string; name?: string; pos_m?: number[] }>) : [];
        return (
          <div className="rb-sdui-wizard-box">
            <div className="rb-gmo-meter">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }}>
                <span>实时 GMO 外力矩 ||τ_ext||</span>
                <strong className="rb-mono">{tauNorm.toFixed(2)} Nm</strong>
              </div>
              <div className="rb-gmo-bar">
                <div className="rb-gmo-fill" style={{ width: `${pct}%`, background: tauNorm >= 2.6 ? "#dc2626" : tauNorm >= 1.5 ? "#d97706" : "#0d7a6b" }} />
              </div>
            </div>
            {wsLive.teach_state?.active && (
              <div className="rb-sdui-inline-status is-info">
                <span>{wsLive.teach_state.last_message || "自由拖动示教中：摆好位置后点击「锁定并记录」"}</span>
              </div>
            )}
            {wsLive.handover_waiting && (
              <div className="rb-sdui-inline-status is-warn">
                <span>正在 WAIT_HUMAN_PULL 柔顺保持：轻拉物体或点击「已接住 · 松爪」（超时绝不松爪）</span>
              </div>
            )}
            {stype === "patrol" && wps.length > 0 && (
              <div className="rb-muted rb-mono" style={{ fontSize: 11 }}>
                已保存巡检视点：{wps.map((w) => w.name || w.id || w.wp_id).join(" → ")}
              </div>
            )}
          </div>
        );
      })()}

      {card.card_type === "AutotuneReportCard" && (() => {
        const at = (liveTelemetry?.mitAutotune ?? {}) as {
          doctor?: { ok?: boolean; summary_zh?: string; items_zh?: Array<{ name: string; status: string; detail: string }> };
          last_report?: {
            style?: string;
            backend?: string;
            comparison_rows?: Array<{
              joint: string;
              kp_before: number;
              kp_after: number;
              kd_near_before: number;
              kd_near_after: number;
              kd_far_before: number;
              kd_far_after: number;
              overshoot_pct: number;
              zeta: number;
              steady_err_deg: number;
              r2: number;
            }>;
            summary_metrics?: { max_overshoot_pct: number; min_zeta: number; max_steady_err_deg: number; mean_r2: number };
          };
          applied?: boolean;
        };
        const items = at.doctor?.items_zh ?? [];
        const rows = at.last_report?.comparison_rows ?? [];
        return (
          <div className="rb-sdui-wizard-box">
            {at.doctor?.summary_zh && <div style={{ fontSize: 12 }}>{at.doctor.summary_zh}</div>}
            {items.length > 0 && (
              <div style={{ display: "grid", gap: 4 }}>
                {items.slice(0, 8).map((it, idx) => (
                  <div key={`${it.name}_${idx}`} style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }}>
                    <span>{String(it.status).toLowerCase() === "ok" ? "✅" : String(it.status).toLowerCase() === "warn" ? "⚠️" : "❌"} {it.name}</span>
                    <span className="rb-muted">{it.detail}</span>
                  </div>
                ))}
              </div>
            )}
            {rows.length > 0 && (
              <div style={{ overflowX: "auto" }}>
                <table className="rb-autotune-table rb-mono">
                  <thead>
                    <tr>
                      <th>轴</th>
                      <th>kp 前→后</th>
                      <th>kd 近→远</th>
                      <th>超调%</th>
                      <th>ζ</th>
                      <th>稳态°</th>
                      <th>R²</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr key={r.joint}>
                        <td>{r.joint}</td>
                        <td>{r.kp_before}→{r.kp_after}</td>
                        <td>{r.kd_near_after}/{r.kd_far_after}</td>
                        <td>{r.overshoot_pct}</td>
                        <td>{r.zeta}</td>
                        <td>{r.steady_err_deg}</td>
                        <td>{r.r2}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {at.last_report?.summary_metrics && (
                  <div className="rb-muted" style={{ fontSize: 11, marginTop: 4 }}>
                    状态：{at.applied ? "已确认应用" : "仿真结果待确认（未改写实机）"} · 最大超调 {at.last_report.summary_metrics.max_overshoot_pct}% · 最小 ζ={at.last_report.summary_metrics.min_zeta} · 平均 R²={at.last_report.summary_metrics.mean_r2}
                  </div>
                )}
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 6 }}>
                  <button type="button" className="rb-mini-btn" disabled={Boolean((at as { running?: boolean }).running)} onClick={() => onAction("mit_autotune_verify_real", card)}>
                    可选：±2° 安全复核
                  </button>
                </div>
              </div>
            )}
          </div>
        );
      })()}

      {card.card_type === "PanoramicScanCard" && (() => {
        const wsLive = (liveTelemetry?.skillWorkspace ?? {}) as { config?: { panoramic_viewpoints?: Array<{ id?: string; vp_id?: string; name: string; q_rad?: number[]; enabled?: boolean; source?: string }> }; teach_state?: { active?: boolean; last_message?: string } };
        const vps = wsLive.config?.panoramic_viewpoints ?? [];
        return (
          <div className="rb-sdui-wizard-box">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
              <span style={{ fontSize: 12, fontWeight: 600 }}>独立全景观测视角（{vps.length} / 8 个）</span>
              {vps.length > 0 && (
                <button type="button" className="rb-mini-btn" onClick={() => onAction("pano_clear_all", card)}>
                  清空全部
                </button>
              )}
            </div>
            {vps.length === 0 ? (
              <div className="rb-muted" style={{ fontSize: 11.5 }}>暂无视角，可点击「恢复左/中/右预设」或拖动新增。</div>
            ) : (
              <div style={{ display: "grid", gap: 4 }}>
                {vps.map((vp, idx) => {
                  const vid = vp.id ?? vp.vp_id ?? `vp_${idx}`;
                  return (
                    <div key={vid} className="rb-mono" style={{ fontSize: 11, display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                      <span>{vp.enabled !== false ? "●" : "○"} {vp.name} {vp.source === "taught" ? "📍" : ""}</span>
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                        <span className="rb-muted">
                          [{(vp.q_rad ?? []).slice(0, 3).map((v) => `${(v * 57.3).toFixed(0)}°`).join(", ")}]
                        </span>
                        <button
                          type="button"
                          className="rb-mini-btn"
                          title="删除此视角"
                          onClick={() => onAction(`pano_delete_vp:${vid}`, card)}
                        >
                          ×
                        </button>
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
            {wsLive.teach_state?.active && (
              <div className="rb-sdui-inline-status is-info">
                <span>{wsLive.teach_state.last_message}</span>
              </div>
            )}
          </div>
        );
      })()}

      {card.card_type === "SortingCard" && (() => {
        const ss = (liveTelemetry?.sortingSession ?? {}) as {
          status?: string;
          config?: { rule_mode?: string; zones?: Array<{ zone_id: string; name?: string; label?: string; kind?: string; source?: string; pos_m?: number[] }>; rules?: Array<Record<string, unknown>> };
          plan?: {
            vlm_source?: string;
            plan_items?: Array<{ label?: string; target_zone_name?: string; zone_label?: string; force_tier?: string; use_compliant_place?: boolean; compliant_fragile?: boolean }>;
            items?: Array<{ label?: string; target_zone_name?: string; zone_label?: string; force_tier?: string; use_compliant_place?: boolean; compliant_fragile?: boolean }>;
          };
          last_result?: { succeeded?: number; skipped?: number; failed?: number };
        };
        const zones = ss.config?.zones ?? [];
        const planItems = ss.plan?.plan_items ?? ss.plan?.items ?? [];
        return (
          <div className="rb-sdui-wizard-box">
            <div className="rb-sorting-zones">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                <span style={{ fontSize: 11.5, fontWeight: 600 }}>
                  目标分区（{zones.length} 个 · {ss.config?.rule_mode || "auto_smart"} · {ss.status || "idle"}）
                </span>
                <span style={{ display: "inline-flex", gap: 4 }}>
                  <button type="button" className="rb-mini-btn" onClick={() => onAction("vlm_start_local", card)}>启动 Qwen3-VL</button>
                  <button type="button" className="rb-mini-btn" onClick={() => onAction("open_gripper", card)}>打开夹爪</button>
                </span>
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginTop: 4 }}>
                {zones.length > 0 ? zones.map((z) => {
                  const isTaught = (z.kind ?? z.source) === "taught";
                  return (
                    <span key={z.zone_id} className="rb-pill rb-mono" style={{ fontSize: 10.5 }}>
                      {isTaught ? "📍" : "👁"} {z.name || z.label || z.zone_id}
                    </span>
                  );
                }) : <span className="rb-muted" style={{ fontSize: 11 }}>未配置自定义分区，将自动使用视觉容器或默认区</span>}
              </div>
            </div>
            {planItems.length > 0 && (
              <div style={{ display: "grid", gap: 3, marginTop: 4 }}>
                <div style={{ fontSize: 11.5, fontWeight: 600 }}>
                  分拣队列（{planItems.length} 项{ss.plan?.vlm_source ? ` · 语义=${ss.plan.vlm_source}` : ""}）
                </div>
                {planItems.slice(0, 8).map((it, idx) => (
                  <div key={`${it.label}_${idx}`} className="rb-mono" style={{ fontSize: 11, display: "flex", justifyContent: "space-between" }}>
                    <span>{idx + 1}. {it.label} → {it.target_zone_name || it.zone_label || "-"}</span>
                    <span className="rb-muted">{it.force_tier || "auto"}{(it.use_compliant_place || it.compliant_fragile) ? " · 柔顺轻放" : ""}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        );
      })()}

      {card.card_type === "EskfTrackCard" && (() => {
        const es = (liveTelemetry?.eskfTracking ?? {}) as {
          running?: boolean;
          hz?: number;
          fps?: number;
          backend?: string;
          active_pose_source?: string;
          aim_drag_active?: boolean;
          aim_locked?: boolean;
          tracks?: Array<{ track_id: number; label: string; speed_m_s?: number; position_m?: number[]; position_base_m?: number[]; rpy_deg?: number[]; pose_source?: string }>;
        };
        const tracks = es.tracks ?? [];
        return (
          <div className="rb-sdui-wizard-box">
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }}>
              <span>状态：{es.running ? "🟢 6D SE(3) 实时追踪中" : es.aim_drag_active ? "🖐 自由拖动对准中" : "⚪ 已停止"}</span>
              <span className="rb-mono rb-muted">{(es.fps || es.hz || 6).toFixed(1)} Hz · {es.active_pose_source || es.backend || "auto"} · {tracks.length} 目标</span>
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
              <button type="button" className="rb-mini-btn" onClick={() => onAction("eskf_enter_drag", card)}>1. 拖动对准目标</button>
              <button type="button" className="rb-mini-btn" onClick={() => onAction("eskf_lock_aim", card)}>2. 锁定观测位</button>
              <button type="button" className="rb-mini-btn" onClick={() => onAction("fp_start", card)}>启动 FoundationPose</button>
              <button type="button" className="rb-mini-btn" onClick={() => onAction("eskf_start", card)}>3. 开始 6D 追踪</button>
              <button type="button" className="rb-mini-btn" onClick={() => onAction("eskf_stop", card)}>停止</button>
            </div>
            {tracks.length > 0 && (
              <div style={{ display: "grid", gap: 3 }}>
                {tracks.slice(0, 6).map((t) => {
                  const pos = t.position_m ?? t.position_base_m;
                  const rpy = t.rpy_deg;
                  return (
                    <div key={t.track_id} className="rb-mono" style={{ fontSize: 11, display: "flex", justifyContent: "space-between", gap: 6 }}>
                      <span>#{t.track_id} {t.label}</span>
                      <span className="rb-muted">
                        {pos ? `(${pos[0].toFixed(2)},${pos[1].toFixed(2)},${pos[2].toFixed(2)})` : ""}
                        {rpy ? ` RPY[${rpy[0].toFixed(0)},${rpy[1].toFixed(0)},${rpy[2].toFixed(0)}°]` : ""}
                        {` v=${((t.speed_m_s ?? 0) * 100).toFixed(1)}cm/s`}
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        );
      })()}

      {card.card_type === "TcpPivotWizardCard" && (
        <div className="rb-sdui-wizard-box">
          <div style={{ fontSize: 11.5 }}>请按 3 步交互完成定点多姿态环绕（默认以软指尖为旋转中心，绝不强制回 HOME）：</div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
            <button type="button" className="rb-btn" onClick={() => onAction("tcp_pivot_enter_drag", card)}>1. 开启自由拖动</button>
            <button type="button" className="rb-btn" onClick={() => onAction("tcp_pivot_lock_anchor", card)}>2. 锁定 TCP 锚点并预检</button>
            <button type="button" className="rb-btn rb-btn-primary" onClick={() => onAction("tcp_pivot_start_here", card)}>3. 原地开始环绕</button>
            <button type="button" className="rb-btn rb-btn-danger" onClick={() => onAction("stop_tcp_pivot", card)}>停止</button>
          </div>
        </div>
      )}

      {card.card_type === "ParameterTunerCard" && (
        <div className="rb-sdui-wizard-box">
          <div style={{ display: "grid", gap: 6 }}>
            {card.fields.map((f) => (
              <div key={f.name} style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, gap: 8 }}>
                <span>{f.name}</span>
                <span className="rb-mono rb-muted">{typeof f.value === "object" ? JSON.stringify(f.value) : String(f.value ?? "")}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {card.card_type === "GripperCheckCard" && (() => {
        const gc = (liveTelemetry?.gripperCheckSession ?? {}) as {
          ok?: boolean | null;
          summary_zh?: string;
          diagnosis_zh?: string;
          stages?: Array<{ name?: string; target_deg?: number; actual_deg?: number; err_deg?: number; latency_ms?: number; peak_torque_nm?: number; ok?: boolean }>;
          tactile_check?: { sensor_ok?: boolean; left_noise_adc?: number; right_noise_adc?: number; false_preload?: boolean } | null;
        };
        return (
          <div className="rb-sdui-wizard-box">
            <div style={{ fontSize: 12, fontWeight: 600 }}>
              {gc.ok === true ? "✅ 夹爪与触觉自检通过" : gc.ok === false ? "⚠️ 检测到异常" : "夹爪开合与 SEN0705 触觉闭环自检"}
            </div>
            {gc.summary_zh && <div style={{ fontSize: 11.5 }}>{gc.summary_zh}</div>}
            {(gc.stages ?? []).length > 0 && (
              <div style={{ display: "grid", gap: 3 }}>
                {(gc.stages ?? []).map((st, idx) => (
                  <div key={`${st.name}_${idx}`} className="rb-mono" style={{ fontSize: 11, display: "flex", justifyContent: "space-between" }}>
                    <span>{st.ok ? "✅" : "❌"} {st.name}</span>
                    <span className="rb-muted">目标 {st.target_deg?.toFixed(0)}° / 实测 {st.actual_deg?.toFixed(1)}° · {st.latency_ms?.toFixed(0)}ms · {st.peak_torque_nm?.toFixed(2)}Nm</span>
                  </div>
                ))}
              </div>
            )}
            {gc.tactile_check && (
              <div className="rb-mono rb-muted" style={{ fontSize: 11 }}>
                触觉：{gc.tactile_check.sensor_ok ? "在线" : "离线"} · 左噪 {gc.tactile_check.left_noise_adc?.toFixed(1)} / 右噪 {gc.tactile_check.right_noise_adc?.toFixed(1)} ADC
                {gc.tactile_check.false_preload ? " · ⚠️ 空程误触发" : " · 无空程误触发"}
              </div>
            )}
            {gc.diagnosis_zh && <div className="rb-sdui-inline-status is-info"><span>{gc.diagnosis_zh}</span></div>}
          </div>
        );
      })()}

      {card.card_type === "TactileCalibCard" && (() => {
        const tc = (liveTelemetry?.tactileCalibSession ?? {}) as {
          step?: number;
          steps_status?: Record<string, string>;
          required_done?: boolean;
          calib_path?: string;
          last_message?: string;
        };
        const step = Number(tc.step || 1);
        const LABELS = [
          "1. 空载归零与噪声底检（必做）",
          "2. 左右指尖触碰与方向确认（必做）",
          "3. 左右等力对压平衡 √(L·R)（必做）",
          "4. 3 锚点软/中/硬 L1–L6（可选）",
          "5. 推拉力计 g→N 曲线（可选）",
          "6. 2D 滑移阈值验证（可选）",
        ];
        return (
          <div className="rb-sdui-wizard-box">
            <div style={{ fontSize: 12, fontWeight: 600 }}>渐进式 6 步触觉标定向导 {tc.required_done ? "✅ 核心已解锁" : "· 步骤 1-3 必做"}</div>
            <div style={{ display: "grid", gap: 3 }}>
              {LABELS.map((lbl, i) => {
                const s = i + 1;
                const st = tc.steps_status?.[String(s)] || "";
                return (
                  <div key={s} style={{ fontSize: 11, fontWeight: s === step ? 600 : 400, display: "flex", justifyContent: "space-between" }}>
                    <span>{st === "ok" ? "✅" : st === "skipped" ? "⏭" : s === step ? "👉" : "○"} {lbl}</span>
                    {s === step && (
                      <span style={{ display: "inline-flex", gap: 4 }}>
                        <button type="button" className="rb-mini-btn" onClick={() => onAction(`tactile_wiz_step:${s}`, card)}>执行本步</button>
                        {s >= 4 && <button type="button" className="rb-mini-btn" onClick={() => onAction(`tactile_wiz_skip:${s}`, card)}>跳过</button>}
                      </span>
                    )}
                  </div>
                );
              })}
            </div>
            {tc.last_message && <div className="rb-sdui-inline-status is-info"><span>{tc.last_message}</span></div>}
          </div>
        );
      })()}

      {visibleActions.length > 0 && (
        <div className="rb-sdui-actions">
          {visibleActions.map((act) => {
            let baseMeta = ACTION_LABELS[act] || { label: act, kind: "ghost" as const };
            if (act.startsWith("ws_teach_enter_drag:")) {
              baseMeta = { label: "拖动示教点位", kind: "ghost" };
            } else if (act.startsWith("ws_teach_record:")) {
              baseMeta = { label: "锁定并记录点位", kind: "primary" };
            } else if (act.startsWith("handeye_confirm_cam:")) {
              const cid = act.slice("handeye_confirm_cam:".length);
              baseMeta = { label: `确认相机: ${cid}`, kind: cid === "wrist_rgbd" ? "primary" : "ghost" };
            } else if (act === "handeye_confirm_mode:eye_in_hand") {
              baseMeta = { label: "眼在手上 (Eye-in-Hand)", kind: "primary" };
            } else if (act === "handeye_confirm_mode:eye_to_hand") {
              baseMeta = { label: "眼在手外 (Eye-to-Hand)", kind: "ghost" };
            }
            const label =
              act === "approve_run_real"
                ? isPalmCard
                  ? "启动真机跟随"
                  : "真机立即执行"
                : act === "approve_run_sim"
                ? isPalmCard
                  ? "3D 孪生预演"
                  : "仅 3D 预演"
                : act === "grasp_pose_enter_drag" && vgHasObsPose
                ? "重新拖动新位姿"
                : baseMeta.label;
            const kindResolved =
              act === "grasp_pose_enter_drag" && vgHasObsPose ? "ghost" : baseMeta.kind;
            const meta = { kind: kindResolved, label };
            const cls =
              meta.kind === "primary"
                ? "rb-btn rb-btn-primary"
                : meta.kind === "danger"
                ? "rb-btn rb-btn-danger"
                : "rb-btn";
            const actionDisabled =
              isBusy ||
              (act === "grav_enter_comp" && Boolean(gravLive?.active)) ||
              (act === "grav_exit_lock" && !Boolean(gravLive?.active)) ||
              ((act === "grav_save_scale" || act === "grav_reset_scale") &&
                gravLive !== undefined &&
                !Boolean(gravLive.has_unsaved_changes)) ||
              (act === "handeye_start_auto" && (heAutoRunning || Boolean(liveTelemetry?.isRealBackend && heLive?.gravity_stale))) ||
              (act === "handeye_enter_free_teach" && Boolean(liveTelemetry?.isRealBackend && heLive?.gravity_stale)) ||
              (act === "handeye_solve" && Boolean(heLive) && (heLive?.sample_count ?? 0) < 4) ||
              (act === "handeye_clear_samples" && Boolean(heLive) && (heLive?.sample_count ?? 0) === 0) ||
              (vgDragActive &&
                (act === "grasp_pose_enter_drag" ||
                  act === "grasp_use_default_pose_detect" ||
                  act === "grasp_home_detect" ||
                  act === "grasp_execute_full" ||
                  act === "grasp_execute_now" ||
                  act === "grasp_move_observe_only")) ||
              (!vgHasObsPose &&
                (act === "grasp_use_default_pose_detect" ||
                  act === "grasp_home_detect" ||
                  act === "grasp_execute_full" ||
                  act === "grasp_move_observe_only"));
            return (
              <button key={act} type="button" className={cls} disabled={actionDisabled} onClick={() => onAction(act, card)}>
                {act.includes("approve") ? (
                  <Play size={11} />
                ) : act.includes("resume") ? (
                  <Check size={11} />
                ) : act === "cancel" ||
                  act === "reject" ||
                  act === "stop_teleop" ||
                  act === "stop_palm_follow" ||
                  act === "stop_twin_teleop" ||
                  act === "stop_tcp_pivot" ? (
                  <X size={11} />
                ) : null}
                {meta.label}
              </button>
            );
          })}
        </div>
      )}

      {inlineStatus?.text && (
        <div className={`rb-sdui-inline-status is-${inlineStatus.tone}`}>
          {inlineStatus.busy ? (
            <Loader2 size={12} className="rb-spin" style={{ flexShrink: 0 }} />
          ) : inlineStatus.tone === "ok" ? (
            <Check size={12} style={{ flexShrink: 0 }} />
          ) : (
            <AlertTriangle size={12} style={{ flexShrink: 0 }} />
          )}
          <span>{inlineStatus.text}</span>
        </div>
      )}
    </div>
  );
};
