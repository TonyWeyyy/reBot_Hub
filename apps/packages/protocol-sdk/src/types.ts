export type ExecutionMode = "SIM_RUN" | "REAL_DRY_RUN" | "REAL_STEP" | "REAL_AUTO";
export type RiskTier = "L0_READONLY" | "L1_SIM_OR_FILTER" | "L2_REAL_MOTION" | "L3_CONTACT_OR_CALIB";

export interface JointState {
  robot_id: string;
  arm_group: string;
  q_act_rad: number[];
  q_cmd_rad: number[];
  dq_act_rad_s: number[];
  tau_act_nm: number[];
  tau_cmd_nm?: number[];
  tau_ff_nm?: number[];
  tau_ext_gmo_nm: number[];
  t_mos_c: number[];
  tcp_pos_m: [number, number, number];
  tcp_quat_wxyz: [number, number, number, number];
  gripper_deg: number;
  gripper_torque_nm: number;
  active_mode: number;
  motors_enabled: boolean;
  m6_fault_latched: boolean;
  estop_latched: boolean;
  thermal_speed_scale: number;
  seq: number;
  monotonic_ns: number;
}

export interface TactileConfig {
  session_id?: string | null;
  force_tier?: string;
  force_control_mode?: "tiered" | "stepless";
  stepless_target_force_adc?: number | null;
  gravity_feedforward_enabled?: boolean;
  vlm_prior_enabled?: boolean;
}

export interface TactileProbeTelemetry {
  stiffness_adc_per_mm: number; firmness: number; buckling_detected: boolean; samples: number;
}
export interface TactileSlipTelemetry {
  slip_intensity: number; xcorr_shift: number; vibration_energy: number; edge_shift: number;
  force_drop: number; confirmed: boolean;
}
export interface TactilePayloadTelemetry {
  valid: boolean; estimated_weight_n: number; confidence: number; reason: string;
}
export interface TactileIncidentFrame {
  seq?:number|null; reason_code?:string; holder?:string; age_ms?:number;
  left_adc?:number; right_adc?:number; peak_adc?:number; repeat_polls?:number;
}
export interface TactileGuardStatus {
  calibration?: {stage?: string; detail?: string; samples?: number; stable_ms?: number; total_adc?: number; failed?: boolean};
  incident?: { first:TactileIncidentFrame; before:TactileIncidentFrame[]; after:TactileIncidentFrame[] } | null;
  close_inhibited?:boolean;
  ok: boolean; phase?: string; session_id?: string | null; calibration_version?: string;
  gravity_ff_available?: boolean;
  auto_mode?: boolean; active_tier?: string; settled?: boolean; last_block_reason?: string;
  target_force_adc?: number | null; manual_target_force_adc?: number | null; max_target_adc?: number;
  max_hold_force_adc?: number; recoveries?: number; eccentric_warning?: boolean;
  probe?: TactileProbeTelemetry | null; slip?: TactileSlipTelemetry | null; payload?: TactilePayloadTelemetry | null;
  sampling?: { poll_hz?: number; pair_hz?: number; changed_hz?: number };
  config?: TactileConfig;
}

export interface TactileFrame {
  sample_fresh?: boolean;
  raw_changed?: boolean;
  pair_valid?: boolean;
  pair_skew_ms?: number;
  v13_verified?: boolean;
  robot_id: string;
  left_4x8: number[][];
  right_4x8: number[][];
  total_force_adc: number;
  left_force_adc: number;
  right_force_adc: number;
  peak_cell_adc: number;
  cop_left_rc: [number, number];
  cop_right_rc: [number, number];
  balance_ratio: number;
  slip_detected: boolean;
  force_tier: string;
  sensor_ok: boolean;
  seq: number;
}

export interface LeaseInfo {
  lease_id: string;
  holder: string;
  robot_id: string;
  mode: number;
  acquired_ns: number;
  last_heartbeat_ns: number;
}

export interface SafetyStatus {
  safety_fault_epoch?: number;
  reset_ready?: boolean;
  reset_blockers?: string[];
  reset_checks?: Record<string, boolean>;
  feedback_trusted?: boolean;
  feedback_jump_ids?: number[];
  secondary_faults?: string[];
  home_gripper_deg?: number | null;
  home_gripper_reason?: string;
  arm_motionless?: boolean | null;
  gripper_target_deg?: number | null;
  gripper_speed_deg_s?: number | null;
  gripper_limit_reason?: string;
  gripper_phase?: string;
  home_status?: "idle" | "planning" | "running" | "arrived" | "arm_arrived" | "failed";
  home_error?: string;
  right_clearance_m?: number | null;
  predicted_clearance_m?: number | null;
  right_guard_reason?: string;
  right_guard_details?: Record<string, unknown>;
  right_wall_signature?: string;
  motion_safety_scope?: "normal" | "visual_grasp" | "dynamics_calibration";
  right_wall_verified?: boolean;
  right_wall_reason?: string;
  right_wall_measurements?: { margin_m: number; latency_s: number; min_decel_rad_s2: number } | null;
  gravity_stale?: boolean;
  limiting_link?: string;
  robot_id: string;
  active_mode: number;
  motors_enabled: boolean;
  estop_latched: boolean;
  estop_source: string;
  m6_fault_latched: boolean;
  m6_reason: string;
  watchdog_tripped: boolean;
  deadman_required: boolean;
  deadman_pressed: boolean;
  max_mos_temp_c: number;
  thermal_speed_scale: number;
  can_consecutive_failures: number;
  can_total_failures: number;
  evdev_active_devices?: number;
  bus_released?: boolean;
  can_ifindex?: number | null;
  can_feedback_fresh?: boolean;
  rt_connected?: boolean;
  can_feedback_count?: number;
  can_missing_ids?: number[];
  can_last_reply_ts?: number | null;
  can_operation_id?: string;
  can_last_operation_id?: string;
  can_recovery?: string;
  can_error?: string;
  monotonic_ns?: number;
  tactile_guard_enabled?: boolean;
  tactile_force_tier?: string;
  free_teach_guard_reason?: string;
  active_lease: LeaseInfo;
}

export interface DetectedObject {
  obj_id: number;
  label: string;
  color_tag: string;
  confidence: number;
  bbox_xyxy: [number, number, number, number];
  position_base_m: [number, number, number];
  size_3d_m: [number, number, number];
  fragility_hint: string;
}

export interface ObstacleSphere {
  center_m: [number, number, number];
  radius_m: number;
  is_dynamic: boolean;
  label: string;
}

export interface ObstacleField {
  frame_id: string;
  spheres: ObstacleSphere[];
  boxes: Array<{ center_m: [number, number, number]; half_extents_m: [number, number, number]; label: string }>;
  table_z_m: number;
}

export interface GraspCandidate {
  grasp_id: string;
  pregrasp_pos_m: [number, number, number];
  grasp_pos_m: [number, number, number];
  retreat_pos_m: [number, number, number];
  quat_wxyz: [number, number, number, number];
  width_m: number;
  score: number;
  recommended_force_tier: string;
  planner_layer: "anygrasp" | "graspnet" | "sidecup" | "obb";
}

export interface UICardSchema {
  card_id: string;
  card_type:
    | "ApprovalCard"
    | "CalibrationWizardCard"
    | "VisualGraspCard"
    | "TeachPathCard"
    | "ParameterTunerCard"
    | "JobProgressCard"
    | "TrainingMonitorCard"
    | "ErrorReplanCard"
    | "ResultSummaryCard"
    | "SortingCard"
    | "ForceControlCard"
    | "EskfTrackCard"
    | "PanoramicScanCard"
    | "AutotuneReportCard"
    | "TcpPivotWizardCard"
    | "GripperCheckCard"
    | "TactileCalibCard";
  title: string;
  summary: string;
  risk_tier: RiskTier;
  fields: Array<{ name: string; value: unknown }>;
  actions: string[];
}

export interface TaskNodeSpec {
  id: string;
  kind: "action" | "pipeline_stage" | "condition" | "loop" | "human_gate" | "agent_replan" | "skill";
  plugin: string;
  skill_name?: string | null;
  label?: string | null;
  collapsed?: boolean;
  position?: { x: number; y: number } | null;
  params: Record<string, unknown>;
  breakpoint: boolean;
  streaming_nodes: Array<{ plugin: string; enabled?: boolean; [k: string]: unknown }>;
  exit_conditions?: Record<string, unknown>;
  max_iter?: number;
  next?: string | null;
  on_success?: string | null;
  on_failure?: string | null;
}

export interface HybridTaskGraphSpec {
  graph_id: string;
  version: string;
  robot_id: string;
  execution_mode: ExecutionMode;
  global_safety: Record<string, unknown>;
  nodes: TaskNodeSpec[];
}

export interface GraphRunState {
  pause_requested?: boolean;
  cancel_requested?: boolean;
  run_id: string;
  status: string;
  current_node_id: string | null;
  graph: HybridTaskGraphSpec | null;
  nodes: Record<
    string,
    {
      node_id: string;
      status: string;
      summary: string;
      error: string;
      output: Record<string, unknown>;
    }
  >;
  pending_card: UICardSchema | null;
  logs: Array<{ ts: number; level: string; message: string }>;
  macro_states?: Record<
    string,
    {
      skill_name: string;
      label: string;
      status: string;
      completed_count: number;
      total_count: number;
      child_ids: string[];
    }
  >;
  authoring_graph?: HybridTaskGraphSpec | null;
}

export interface GraphValidationResult {
  ok: boolean;
  errors: string[];
  warnings: string[];
  expanded_node_count: number;
  risk_tier: string;
  safety_scope: string;
}

export interface ObjectTrack6D {
  track_id?: number;
  obj_id?: number;
  label: string;
  color_tag?: string;
  position_m?: [number, number, number];
  position_base_m?: [number, number, number];
  linear_vel_m_s?: [number, number, number];
  velocity_base_m_s?: [number, number, number];
  predicted_pos_m?: [number, number, number];
  lead_position_m?: [number, number, number];
  rpy_deg?: [number, number, number];
  speed_m_s?: number;
  confidence?: number;
  hits?: number;
  coasting?: boolean;
  bbox_xyxy?: [number, number, number, number];
}

export interface EskfTrackSessionState {
  frame_seq?: number | null;
  cam_id?: string;
  measurement_seq?: number;
  candidate_count?: number;
  display_mode?: "simple" | "full" | "debug";
  layers?: string[];
  camera_fps?: number;
  tracking_fps?: number;
  output_fps?: number;
  encode_ms?: number | null;
  jpeg_fps?: number;
  jpeg_latency_ms?: number | null;
  inference_ms?: number;
  tracker_ms?: number | null;
  pose_backend_ms?: number | null;
  exposure_to_inference_ms?: number;
  render_ms?: number;
  latency_ms?: number;
  frame_drops?: number;
  consecutive_misses?: number;
  measurement_pct?: number;
  locked_pct?: number;
  loss_ms?: number;
  box_visibility_pct?: number;
  pose_jump_mm?: number;
  relock_count?: number;
  tracking_state?: "idle" | "searching" | "locked" | "predicting" | "reacquiring" | "lost";
  loss_reason?: string;
  last_measured_ts?: number | null;
  display_target?: ObjectTrack6D | null;
  target_query?: string;
  backend?: string;
  active_pose_source?: string;
  phase?:string;
  fps?:number;
  dynamic?:boolean;
  running: boolean;
  hz: number;
  frame_count?: number;
  tracks: ObjectTrack6D[];
  config?: {
    cam_id?: string;
    target_label?: string;
    alpha?: number;
    beta?: number;
    lead_s?: number;
    hz?: number;
    preplan_grasp?: boolean;
  };
  last_error?: string;
}

export interface SortingZone {
  zone_id: string;
  label: string;
  source: "vision" | "taught";
  pos_m: [number, number, number];
  rim_clearance_m?: number;
  color_hint?: string;
  category_hint?: string;
}

export interface SortingRule {
  rule_id?: string;
  match_type?: string;
  match_value?: string;
  zone_id?: string;
  force_tier?: string;
  force_control_mode?: "tiered" | "stepless";
  compliant_fragile?: boolean;
}

export interface SortingSessionState {
  status: string;
  plan?: {
    items?: Array<Record<string, unknown>>;
    rule_mode?: string;
    zones_resolved?: SortingZone[];
    summary?: string;
  } | null;
  last_result?: Record<string, unknown> | null;
  error?: string;
  config?: {
    rule_mode?: string;
    zones?: SortingZone[];
    rules?: SortingRule[];
    max_retries_per_item?: number;
    rescan_each_cycle?: boolean;
  };
}

export interface SkillWorkspaceState {
  progress?: Record<string,unknown>;
  config?: {
    updated_at?:string|number;
    contact_tasks?:Record<string,unknown>;
    dynamic_grasp?:Record<string,unknown>;
    patrol_waypoints?: Array<{ id?: string; wp_id?: string; name: string; pos_m: [number, number, number]; q_rad?: number[] }>;
    patrol_collision_torque_nm?: number;
    wipe_patch?: { center_m?: [number, number, number]; half_extent_x_m?: number; half_extent_y_m?: number; normal_force_n?: number; cycles?: number };
    place_spot?: { pos_m?: [number, number, number]; use_current_xy?: boolean; stiffness_z?: number; contact_torque_nm?: number; down_force_n?: number };
    handover_pose?: { pos_m?: [number, number, number]; pull_torque_nm?: number; collision_torque_nm?: number; wait_timeout_s?: number };
    handover_points?: Array<{ id: string; name: string; pos_m: [number, number, number]; q_rad?: number[]; is_default?: boolean }>;
    default_handover_point_id?: string;
    panoramic_viewpoints?: Array<{ id?: string; vp_id?: string; name: string; q_rad: number[]; enabled?: boolean; source?: string }>;
  };
  teach_state?: { active: boolean; target: string; label: string; last_message?: string };
  handover_waiting?: boolean;
}

export interface MitAutotuneState {
  running?: boolean;
  doctor?: {
    ok?: boolean;
    summary_zh?: string;
    items_zh?: Array<{ name: string; status: string; detail: string }>;
  } | null;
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
    summary_metrics?: {
      max_overshoot_pct: number;
      min_zeta: number;
      max_steady_err_deg: number;
      mean_r2: number;
    };
  } | null;
  previous_gains?: Record<string, unknown> | null;
  applied?: boolean;
  error?: string;
}

export interface GraphParamFieldSchema {
  label: string;
  type: "string" | "number" | "boolean" | "select" | "json" | "taught_path";
  default?: unknown;
  min?: number;
  max?: number;
  step?: number;
  required?: boolean;
  required_on_real?: boolean;
  placeholder?: string;
  options?: Array<{ value: string; label: string }>;
}

export interface PluginManifest {
  id: string;
  version: string;
  domain: string;
  archetype: string;
  description: string;
  inputs: string[];
  outputs: string[];
  risk_tier: RiskTier;
  requires_lease: boolean;
  composable?: boolean;
  composability_reason?: string;
  category_cn?: string;
  label_cn?: string;
  ui_schema?: { params?: Record<string, GraphParamFieldSchema> };
}

export interface SkillItem {
  name: string;
  title: string;
  category?: string;
  description: string;
  triggers: string[];
  risk_tier: string;
  composable?: boolean;
  composability_reason?: string;
  block_params_schema?: Record<string, GraphParamFieldSchema>;
  workflow: HybridTaskGraphSpec | null;
}

export interface LLMModelItem {
  id: string;
  provider: string;
  provider_id: string;
  label: string;
  model_id: string;
  protocol: string;
  base_url: string;
  env_vars: string[];
  supports_vision: boolean;
  context_window: string;
  tier_tag: string;
  pricing_tier?: string;
  console_url?: string;
  how_to_use?: string;
  description: string;
  configured: boolean;
  active: boolean;
}

export interface LLMProviderItem {
  provider_id: string;
  provider: string;
  protocol: string;
  env_vars: string[];
  base_url: string;
  custom_model_id: string;
  pricing_tier?: string;
  console_url?: string;
  how_to_use?: string;
  configured: boolean;
  key_preview: string;
  models: Array<{ id: string; label: string; model_id: string }>;
}

export interface AgentTraceStep {
  id: string;
  name: string;
  label: string;
  args: Record<string, unknown>;
  status: "running" | "done" | "error";
  ok: boolean | null;
  summary: string;
  duration_ms: number;
  risk_tier?: string;
}

export type AgentStreamEvent =
  | { type: "status"; text: string }
  | { type: "thought"; delta: string }
  | { type: "tool_start"; step: AgentTraceStep }
  | { type: "tool_result"; step: AgentTraceStep }
  | { type: "token"; delta: string }
  | { type: "token_reset" }
  | { type: "card"; card: UICardSchema }
  | { type: "graph"; graph: HybridTaskGraphSpec }
  | { type: "done"; [k: string]: unknown }
  | { type: "error"; error: string };

export interface AgentOptions {
  request_id:string; session_id:string; mode:string; panel:string; control:string; draft?:HardwareCombination;
  image?:string; attachment?:string; web:boolean; cloud:boolean; share:boolean;
}
export interface AgentExtras {
  instruction?: string;
  candidates?: {id: number; label: string; color: string; thumb?: string; position: number[]}[];
  run_id?: string;
  evidence?: {event: string; ts?: number; next?: string; metrics: Record<string, unknown>}[];
  mode?:string; plan?:string[]; sources?:string[]; job?:string; open_panel?:string; calib_focus?:string; topic?:string; title?:string;
  research_error?:string; suggested_note?:{category:string;body:string}; tool_calls?:{tool:string;summary:string;ok:boolean}[];
}
export interface AgentJob {
  id:string; goal:string; state:string; events:string[]; plan?:string[]; summary?:string;
  created?:number; updated?:number;
  checks:{check:string;ok:boolean;output:string}[];
  diff:string; risk:string[]; dependencies?:string[]; revision?:string;
}
export interface AgentTurnResponse {
  extra?:AgentExtras;
  turn_id: string;
  tier: "reflex" | "habit" | "llm";
  reply: string;
  backend_used: string;
  failover_reason: string;
  reflex_action: string;
  matched_skill: string;
  proposed_graph: HybridTaskGraphSpec | null;
  approval_card: UICardSchema | null;
  latency_ms: number;
  trace_steps?: AgentTraceStep[];
  thinking?: string;
}

export interface VramStatus {
  total_mb: number;
  reserve_mb: number;
  hw_used_mb: number;
  hw_free_mb: number;
  allocated_slots_mb: number;
  available_budget_mb: number;
  cloud_failover_active: boolean;
  cloud_failover_provider: string;
  failover_reason: string;
}

export interface VoiceAdapterInfo {
  name: string;
  source: "usb_uac_mic" | "usb_serial_module" | "mobile_mic" | "desktop_web_mic";
  available: boolean;
  active: boolean;
  detail: string;
}

export interface VoiceProcessResult {
  ok: boolean;
  source: string;
  transcript: string;
  intercepted_safety: boolean;
  safety_action: "none" | "estop" | "safe_home" | "pause" | "resume" | "disable";
  bypassed_llm: boolean;
  latency_ms: number;
  reply: string;
  tts_spoken: string;
  agent_turn?: AgentTurnResponse | null;
  ts: number;
}

export interface VoiceStatusSnapshot {
  enabled: boolean;
  tts_enabled: boolean;
  tts_backend: string;
  asr_backend: string;
  safety_budget_ms: number;
  last_safety_latency_ms: number | null;
  total_utterances: number;
  total_safety_intercepts: number;
  yahboom_awake?: boolean;
  yahboom_awake_remaining_s?: number;
  yahboom_last_label?: string;
  yahboom_last_hex?: string;
  adapters: VoiceAdapterInfo[];
  recent_events: VoiceProcessResult[];
}

export interface MobileSessionInfo {
  client_id: string;
  device_name: string;
  armed: boolean;
  screen_locked: boolean;
  age_ms: number;
  online: boolean;
  rtt_ms: number;
  battery_pct: number | null;
}

export interface MobileWatchdogStatus {
  timeout_ms: number;
  armed_count: number;
  online_count: number;
  trip_count: number;
  last_trip_reason: string;
  last_trip_ts: number | null;
  sessions: MobileSessionInfo[];
  tripped?: boolean;
  trip_reason?: string;
}

export interface CompanionAnnotation {
  id: string;
  ts: number;
  outcome: string;
  note: string;
  tags: string[];
  source: string;
  file_id: string;
  tcp_pos_m: [number, number, number];
  tactile_total_adc: number;
}

export interface CompanionSnapshot {
  calib_sample_count: number;
  calib_sample_counts_by_mode?: {
    eye_in_hand: number;
    eye_to_hand: number;
  };
  calib_sample_counts_by_cam?: Record<string, number>;
  aruco_detected_counts_by_cam?: Record<string, number>;
  recent_calib_samples: Array<{
    sample_idx: number;
    ts: number;
    label: string;
    cam_id: string;
    mode?: HandEyeMode;
    q_act_rad: number[];
    tcp_pos_m: number[];
    marker_detected?: boolean;
    marker_id?: number | null;
    depth_refined?: boolean;
  }>;
  annotation_count: number;
  recent_annotations: CompanionAnnotation[];
  mirrored_card: UICardSchema | null;
  teleop_6d_enabled: boolean;
}

export interface PairingQRInfo {
  lan_ip: string;
  lan_candidates?: Array<{ iface: string; ip: string; state: string }>;
  port: number;
  url: string;
  mobile_url?: string;
  apk_url?: string;
  apk_available?: boolean;
  apk_size_mb?: number;
  qr_target?: "mobile" | "apk";
  token: string;
  pairing_uri: string;
  qr_svg?: string;
}

export interface CanonicalEpisodeMeta {
  schema_version: string;
  episode_id: string;
  task: string;
  profile_id: string;
  source_mcap: string;
  created_ts: number;
  frame_count: number;
  duration_s: number;
  fps: number;
  has_tactile: boolean;
  augmented: boolean;
  outcome: string;
}

export interface LeRobotExportReport {
  ok: boolean;
  target_version: string;
  worker_env: string;
  dataset_dir: string;
  episode_count: number;
  total_frames: number;
  tactile_mode: "full_matrix" | "summary_vector" | "omit";
  feature_keys: string[];
  created_ts: number;
}

export interface BCTrainingJob {
  job_id: string;
  policy_arch: string;
  lerobot_version: string;
  dataset_dir: string;
  status: string;
  epoch: number;
  total_epochs: number;
  loss_history: number[];
  vram_mb_requested: number;
  cloud_failover_triggered: boolean;
  checkpoint_path: string;
  error: string;
}

export interface MLOpsSummary {
  canonical_episodes: CanonicalEpisodeMeta[];
  canonical_count: number;
  supported_lerobot_versions: Array<{ version: string; worker_env: string }>;
  recent_exports: LeRobotExportReport[];
  jobs: BCTrainingJob[];
  vram?: VramStatus;
}

export interface GauntletTierResult {
  tier: string;
  episodes: number;
  success_rate: number;
  mean_reward: number;
  peak_force_adc: number;
  violation_rate: number;
  passed: boolean;
}

export interface GauntletReport {
  checkpoint_id: string;
  evaluated_ts: number;
  tiers: GauntletTierResult[];
  overall_success_rate: number;
  sim2sim_gap: number;
  max_peak_force_adc: number;
  overall_violation_rate: number;
  certified: boolean;
  summary: string;
}

export interface RLCheckpointMeta {
  checkpoint_id: string;
  task_name: string;
  engine: "sim2real_ppo_sac" | "hil_serl_online" | "bc_to_rl_finetune";
  action_mode: "residual_osc" | "delta_tcp" | "residual_over_bc" | "delta_q";
  weights_path: string;
  created_ts: number;
  final_reward: number;
  final_success_rate: number;
  warmstart_bc_id: string;
  hil_markers_used: number;
  gauntlet_report: GauntletReport | null;
  registered_plugin_id: string;
}

export interface RLTrainingJob {
  job_id: string;
  checkpoint_id: string;
  task_name: string;
  engine: string;
  action_mode: string;
  status: string;
  iteration: number;
  total_iterations: number;
  reward_history: number[];
  success_history: number[];
  vram_mb_requested: number;
  cloud_failover_triggered: boolean;
  error: string;
}

export interface RLSummary {
  engines: string[];
  action_modes: string[];
  checkpoints: RLCheckpointMeta[];
  certified_count: number;
  registered_plugin_count: number;
  jobs: RLTrainingJob[];
  vram?: VramStatus;
}

export interface WorkerSpecItem {
  name: string;
  label: string;
  role: string;
  python_version: string;
  env_dir: string;
  manifest: string;
  vram_mb: number;
  installed: boolean;
  manifest_exists: boolean;
  install_command: string;
  notes: string;
}

export interface TeleopDeviceItem {
  device_id: string;
  label: string;
  transport: string;
  armed: boolean;
  connected: boolean;
  alignment_err_deg: number;
  max_j2_j3_speed_rad_s: number;
  watchdog_timeout_ms: number;
  notes: string;
}

export interface WorldWatcherStatus {
  enabled: boolean;
  running: boolean;
  paused: boolean;
  paused_reason: string;
  hz: number;
  cam_id: string;
  tick_count: number;
  last_tick_ts: number;
  last_objects_count: number;
  last_grasps_count: number;
}

export interface UrdfComponentSpec {
  component_id: string;
  category: "arm_base" | "end_effector" | "wrist_mount" | "tactile_pads" | "custom";
  display_name: string;
  parent_link: string;
  mass_kg: number;
  finger_mass_kg: number | null;
  affects_calibrations: string[];
}

export type HandEyeMode = "eye_in_hand" | "eye_to_hand";
export type HandEyeGrade = "EXCELLENT" | "GOOD" | "ACCEPTABLE" | "FAIL";

export interface HandEyePerSampleError {
  sample_idx: number;
  pos_err_mm: number;
  rot_err_deg: number;
  is_outlier: boolean;
}

export interface HandEyeEvaluation {
  grade: HandEyeGrade;
  verdict_label: string;
  passed: boolean;
  pos_rmse_mm: number;
  max_pos_err_mm: number;
  rot_rmse_deg: number;
  max_rot_err_deg: number;
  rot_span_deg: number;
  trans_span_mm: number;
  sample_count: number;
  physical_sanity_ok: boolean;
  physical_sanity_note: string;
  worst_sample_idx: number | null;
  outlier_indices: number[];
  per_sample_errors: HandEyePerSampleError[];
  recommendations: string[];
  summary: string;
}

export interface HandEyeSampleItem {
  sample_idx: number;
  ts: number;
  label: string;
  cam_id: string;
  mode: HandEyeMode;
  source?: "manual" | "auto";
  marker_detected: boolean;
  marker_id?: number;
  marker_cam_xyz?: number[];
  depth_refined?: boolean;
  sharpness?: number;
}

export interface HandEyeLiveDetection {
  detected: boolean;
  marker_id: number | null;
  marker_cam_xyz: number[] | null;
  distance_m: number | null;
  depth_refined: boolean;
  sharpness: number;
  area_ratio: number;
  reproj_err_px: number;
  hint: string;
  updated_ts: number;
}

export interface HandEyeSolveResponse {
  ok: boolean;
  calibrated: boolean;
  mode: HandEyeMode;
  cam_id: string;
  transform_name: string;
  transform_4x4: number[][];
  samples_used: number;
  marker_source?: string;
  data_source?: string;
  handeye_samples_by_mode?: { eye_in_hand: number; eye_to_hand: number };
  handeye_samples_by_cam?: Record<string, number>;
  aruco_detected_by_cam?: Record<string, number>;
  handeye_calibrations?: Record<string, HandEyeCalibSummary>;
  residual_pos_rmse_m: number;
  residual_rot_rmse_deg?: number;
  grade?: HandEyeGrade;
  verdict_label?: string;
  evaluation?: HandEyeEvaluation;
  saved_to_shared?: boolean;
  protected_existing?: boolean;
  shared_dir?: string;
  shared_file_path?: string;
  registry_path?: string;
  t_cam2tcp_4x4: number[][];
  t_cam2link6_4x4?: number[][] | null;
  t_cam2base_4x4?: number[][] | null;
  snapshot_path: string;
  calibration_status?: CalibrationFreshness;
}

export interface HandEyeCalibSummary {
  cam_id: string;
  mode: HandEyeMode;
  transform_name: string;
  calibrated: boolean;
  residual_pos_rmse_m: number;
  residual_rot_rmse_deg?: number;
  grade?: HandEyeGrade;
  verdict_label?: string;
  timestamp_utc: string;
  data_source?: string;
  is_simulated?: boolean;
  camera_model?: string;
  camera_serial?: string;
  shared_path?: string;
}

export interface HandEyeSessionState {
  anchor_recorded?: boolean;
  anchor_previewed?: boolean;
  intrinsics_ready?: boolean;
  active: boolean;
  stage: "idle" | "confirm_camera" | "confirm_mode" | "calibrate";
  mode: HandEyeMode;
  cam_id: string;
  camera_model?: string;
  camera_serial?: string;
  workflow_mode: "manual" | "auto";
  marker_size_m: number;
  aruco_dict: string;
  drag_active: boolean;
  auto_running: boolean;
  gravity_stale?: boolean;
  assembly_bound?: boolean;
  auto_progress?: {
    active?: boolean;
    status?: "running" | "preview" | "succeeded" | "failed" | "cancelled";
    mode?: HandEyeMode;
    cam_id?: string;
    current: number;
    total: number;
    message: string;
    error?: string;
  } | null;
  live_detection?: HandEyeLiveDetection | null;
  last_result?: HandEyeSolveResponse | null;
  shared_dir?: string;
  samples: HandEyeSampleItem[];
  sample_count: number;
  valid_count: number;
  saved_shared?: Record<string, unknown> | null;
  handeye_calibrations?: Record<string, HandEyeCalibSummary>;
}

export interface DetectedUsbCameraItem {
  hardware_id: string;
  device: string;
  video_nodes: string[];
  product_name: string;
  manufacturer: string;
  vendor_id: string;
  product_id: string;
  serial: string;
  usb_port: string;
  kind: "rgbd" | "uvc";
  has_depth: boolean;
  recommended_driver: string;
  display_label: string;
}

export interface CameraSlotAssignment {
  slot: "wrist" | "front" | "side";
  cam_id: string;
  role: HandEyeMode;
  label: string;
  hardware_id: string;
  device: string;
  serial: string;
  usb_port: string;
  driver: string;
  product_name: string;
  enabled: boolean;
  connected: boolean;
  awaiting_selection?: boolean;
  warming?: boolean;
  required?: boolean;
  camera_error?: string;
  last_serial?: string;
  last_product_name?: string;
}

export interface OfflineConfiguredCamera {
  cam_id: string;
  mount_slot: string;
  product_name: string;
  expected_serial: string;
  last_usb_port?: string;
  status: string;
  advice: string;
}

export interface CameraHardwareScanResult {
  ok: boolean;
  detected: DetectedUsbCameraItem[];
  assignments: Record<"wrist" | "front" | "side", CameraSlotAssignment>;
  recommended: Record<"wrist" | "front" | "side", string>;
  active_camera_ids: string[];
  awaiting_manual_slots?: Array<"front" | "side">;
  offline_configured_cameras?: OfflineConfiguredCamera[];
}

export interface HardwareCombination {
  end_effector: string; gripper: string; tactile_pads: string; wrist_mount: string;
  camera_model: string | null; camera: string; mount: string; image: string;
}
export interface HardwareConflictDetail {
  attachment_id: string;
  body_a: string;
  body_b: string;
  pose: string;
  opening_mm: number;
  penetration_mm: number;
  label: string;
}
export interface HardwareChangeItem {
  field: string;
  label: string;
  before: string;
  after: string;
}
export interface HardwarePreview {
  ok: boolean; conflicts: string[]; conflict_details?: HardwareConflictDetail[];
  assembly_hash: string; changes: Record<string,[unknown,unknown]>;
  changes_readable?: HardwareChangeItem[];
  mass_kg: number; com_m: number[]; recommended_calibrations: string[];
  recommended_calibrations_labels?: string[]; parity: boolean;
}
export interface GripperCapabilities {
  end_effector: string; name: string; tactile: boolean; pads: string;
  sensor: string | null; supports_finger_mass_override: boolean; disabled_skills: string[];
}
export interface CustomCadAttachment {
  com_m?: number[];
  id: string;
  name: string;
  parent_link: string;
  mount_xyz_m: [number, number, number];
  mount_rpy_rad: [number, number, number];
  mass_kg: number;
  mesh_path: string;
}

export interface CustomCadPartItem {
  inertia_source?: string;
  component_id: string;
  name: string;
  source_filename: string;
  source_format: string;
  converter_engine: string;
  mass_kg: number;
  scale_applied: number;
  extents_m: number[];
  com_m: number[];
  estimated_inertia_diag: number[];
  visual_mesh: string;
  collision_mesh: string;
  hull_vertices: number;
  imported_at_utc?: string;
}

export interface CustomCadListResult {
  ok: boolean;
  items: CustomCadPartItem[];
  attached: CustomCadAttachment[];
  parent_links: string[];
}

export interface MeshImportResult extends CustomCadPartItem {
  ok: boolean;
}

export interface CanInterfaceInfo {
  name: string;
  state: string;
  can_state: string;
  up: boolean;
  bitrate: number | null;
  driver: string;
  tx_err: number | null;
  rx_err: number | null;
  tx_packets?: number | null;
  rx_packets?: number | null;
  bringup_cmd: string;
}

export interface MotorCardInfo {
  key: string;
  vendor: string;
  model: string;
  motor_id: number;
  can_id_hex: string;
  master_id: number;
  master_id_hex: string;
  joint_name: string;
  online: boolean;
  enabled: boolean;
  source: "real_can" | "simulated_preview" | "manual" | "rt_telemetry" | "unconfirmed";
  mcu_id: string;
  status_code: number;
  status_name: string;
  pos_rad: number | null;
  pos_deg: number | null;
  vel_rad_s: number | null;
  torq_nm: number | null;
  t_mos_c: number | null;
  t_rotor_c: number | null;
  vbus_v: number | null;
  fault_bits: number | null;
  fault_hex: string;
  warning_bits: number | null;
  fault_messages: string[];
  run_mode: string;
  limits_rad: [number, number];
  params: Record<string, number>;
  updated_ts: number | null;
}

export interface MotorParamSpec {
  id: string;
  addr: number;
  name: string;
  data_type: string;
  access: string;
  range: string;
  description: string;
  high_impact?: boolean;
}

export interface MotorStudioStatus {
  ok: boolean;
  sdk_available: boolean;
  sdk_version: string;
  capabilities: Record<string, unknown>;
  default_channel: string;
  default_host_id: number;
  default_host_id_hex: string;
  can_interfaces: CanInterfaceInfo[];
  simulation?: boolean;
  can_setup?: {
    code: string;
    message: string;
    error: string;
    auto: boolean;
    connected: boolean;
    feedback: boolean;
    rt_connected: boolean;
    feedback_count: number;
    missing_ids: number[];
    last_reply_ts: number | null;
    operation_id: string;
    recovery: string;
    usb_warning: string;
    enabled: boolean | null;
    busy: boolean;
    locked: boolean;
  } | null;
  serial_ports: string[];
  bus_locked_by_rt: boolean;
  bus_lock_reason: string;
  motors: MotorCardInfo[];
  logs: Array<{ ts: number; level: string; message: string }>;
}

export interface MotorStudioCatalog {
  ok: boolean;
  robstride_params: MotorParamSpec[];
  damiao_registers: MotorParamSpec[];
  b601_joint_limits: Record<string, [number, number]>;
  vendors: string[];
}

export interface CalibrationFreshness {
  gripper_stale?: boolean;
  gravity_stale: boolean;
  handeye_stale: boolean;
  tactile_stale: boolean;
  mit_gains_stale: boolean;
}

export interface LogSessionItem {
  session_id: string;
  path: string;
  created_at: string;
  ended_at?: string;
  backend: string;
  profile: string;
  managed?: boolean;
  kind?: "managed" | "legacy" | "manual_archive";
  pinned?: boolean;
  is_active?: boolean;
  is_latest?: boolean;
  deletable?: boolean;
  size_bytes?: number;
  age_days?: number;
  clean_shutdown?: boolean | null;
  unclean_shutdown?: boolean;
  error_lines: number;
  incident_count?: number;
  files: Record<string, number>;
}

export interface LogRetentionPolicy {
  enabled: boolean;
  max_age_days: number;
  keep_sessions: number;
  max_total_mb: number;
  check_interval_minutes: number;
  include_legacy_timestamped: boolean;
  clean_safety_events: boolean;
  active_session_cap_ratio: number;
  updated_at?: string;
}

export interface LogLastSweepInfo {
  ts?: number;
  iso?: string;
  trigger?: string;
  removed_sessions?: string[];
  removed_shards?: string[];
  removed_safety_files?: string[];
  freed_bytes?: number;
}

export interface LogStorageStats {
  hub_log_root: string;
  total_bytes: number;
  managed_bytes: number;
  legacy_bytes: number;
  manual_archive_bytes: number;
  active_session_bytes: number;
  safety_events_bytes: number;
  session_count: number;
  managed_count: number;
  legacy_count: number;
  manual_archive_count: number;
  pinned_count: number;
  deletable_count: number;
  active_session_id: string;
  quota_bytes: number;
  usage_pct: number;
  disk_free_bytes: number;
  disk_total_bytes: number;
  last_sweep?: LogLastSweepInfo | null;
}

export interface LogRetentionResponse {
  ok: boolean;
  policy: LogRetentionPolicy;
  storage: LogStorageStats;
  preview: {
    sessions_count: number;
    shards_count: number;
    safety_files_count: number;
    total_freed_bytes: number;
  };
}

export interface LogCleanupPlanItem {
  session_id: string;
  kind?: string;
  size_bytes: number;
  age_days?: number;
  reason: string;
}

export interface LogCleanupPlanResult {
  ok: boolean;
  dry_run: boolean;
  policy: LogRetentionPolicy;
  sessions_to_delete: LogCleanupPlanItem[];
  active_shards_to_delete: Array<{ path: string; name: string; session_id: string; size_bytes: number; reason: string }>;
  safety_files_to_delete: Array<{ path: string; name: string; size_bytes: number; age_days?: number; reason: string }>;
  total_freed_bytes: number;
  removed_sessions?: string[];
  removed_shards?: string[];
  removed_safety_files?: string[];
  freed_bytes?: number;
  last_sweep?: LogLastSweepInfo;
}

export interface LogCleanupResponse {
  ok: boolean;
  result: LogCleanupPlanResult;
  storage: LogStorageStats;
  sessions: LogSessionItem[];
}

export interface LogDeleteBatchResponse {
  ok: boolean;
  deleted: string[];
  skipped: Array<{ session_id: string; reason: string }>;
  freed_bytes: number;
  storage: LogStorageStats;
  sessions: LogSessionItem[];
}

export interface LogArtifactItem {
  artifact_id: string;
  kind: string;
  name: string;
  path: string;
  size_bytes?: number;
  incident_id?: string;
  reason_code?: string;
  severity?: string;
  status?: string;
  auto_discovered?: boolean;
}

export interface LogEventRecord {
  ts?: number;
  iso?: string;
  monotonic_ns?: number;
  pid?: number;
  thread?: string;
  level: string;
  subsystem: string;
  event: string;
  summary: string;
  op_id?: string;
  trace_id?: string;
  request_id?: string;
  run_id?: string;
  node_id?: string;
  plugin_id?: string;
  incident_id?: string;
  reason_code?: string;
  duration_ms?: number;
  source?: string;
  data?: Record<string, unknown>;
  traceback?: string;
}

export interface LogOperationRecord {
  ts?: number;
  iso?: string;
  op_id: string;
  trace_id?: string;
  request_id?: string;
  run_id?: string;
  incident_id?: string;
  source?: string;
  subsystem?: string;
  action: string;
  status: string;
  http_status?: number | null;
  reason_code?: string;
  duration_ms?: number | null;
  summary?: string;
  phase_timings_ms?: Record<string, number>;
  params?: Record<string, unknown>;
  result?: Record<string, unknown>;
  legacy_synthesized?: boolean;
}

export interface LogIncidentSummary {
  incident_id: string;
  session_id?: string;
  primary_reason: string;
  primary_subsystem: string;
  severity: string;
  coalesced_count: number;
  first_trigger_iso: string;
  first_trigger_ts?: number;
  pre_s?: number;
  post_s?: number;
  actual_pre_s?: number;
  actual_post_s?: number;
  incomplete?: boolean;
  missing_range_note?: string;
  total_samples?: number;
  sample_counts?: Record<string, number>;
  triggers?: Array<{
    iso: string;
    reason_code: string;
    subsystem: string;
    severity: string;
    summary: string;
    trace_id?: string;
    op_id?: string;
    details?: Record<string, unknown>;
  }>;
  linked_artifacts?: Array<{ kind: string; path: string; name: string }>;
}

export interface LogIncidentDetailResponse {
  ok: boolean;
  summary: LogIncidentSummary;
  corrupted_lines: number;
  sample_count: number;
  rt_series: Array<{
    t_rel_s: number | null;
    seq?: number;
    mode?: string;
    q_act_rad?: number[];
    q_cmd_rad?: number[];
    tau_act_nm?: number[];
    track_err_deg?: number | null;
    gripper_deg?: number | null;
    latency_ms?: number | null;
  }>;
  tactile_series: Array<{
    t_rel_s: number | null;
    left_adc?: number | null;
    right_adc?: number | null;
    total_adc?: number | null;
    peak_adc?: number | null;
    age_ms?: number | null;
    pair_skew_ms?: number | null;
    slip?: boolean;
  }>;
}

export interface LogDiagnosisAnalysis {
  session_id: string;
  is_legacy: boolean;
  overview: {
    created_at: string;
    ended_at: string;
    duration_s: number | null;
    backend: string;
    profile: string;
    clean_shutdown?: boolean | null;
    unclean_shutdown?: boolean;
    git?: { commit?: string; branch?: string; dirty?: boolean; dirty_files_count?: number };
    assembly_hash?: string;
    total_events: number;
    normal_428_filtered: number;
    pulse_ok_count: number;
    pulse_fail_count: number;
    corrupted_lines?: Record<string, number>;
  };
  stats: {
    error_count: number;
    warning_count: number;
    incident_count: number;
    slow_request_count: number;
    total_operations: number;
    operation_status_counts: Record<string, number>;
    operation_success_rate_pct: number | null;
  };
  fault_summary: Array<{
    level: string;
    reason_code: string;
    event: string;
    subsystem: string;
    count: number;
    first_iso: string;
    last_iso: string;
    sample_summary: string;
    advice: string;
  }>;
  causal_timeline: Array<{
    iso: string;
    level: string;
    subsystem: string;
    event: string;
    reason_code: string;
    op_id: string;
    incident_id: string;
    summary: string;
    correlation: string;
    linked_to: string;
  }>;
  performance: {
    rt_hz_avg: number | null;
    rt_p99_max_ms: number | null;
    rt_overruns: number;
    cpu_peak_pct: number | null;
    mem_peak_pct: number | null;
    disk_free_min_gb: number | null;
    slow_requests: Array<{
      iso: string;
      path: string;
      elapsed_ms: number;
      phase_timings_ms?: Record<string, number> | null;
      summary: string;
    }>;
  };
  grasp_funnel: Record<string, number>;
  config_changes: Array<{ iso: string; event: string; subsystem: string; summary: string }>;
  incidents: LogIncidentSummary[];
  artifacts: LogArtifactItem[];
  advice: {
    confirmed_facts: string[];
    possible_causes: string[];
    missing_evidence: string[];
    next_checks: string[];
  };
}

export type TeachSessionState =
  | "idle"
  | "armed"
  | "recording"
  | "paused"
  | "naming"
  | "replaying"
  | "replay_paused";

export interface TaughtPathMeta {
  schema_version?: string;
  name: string;
  filename: string;
  description?: string;
  profile_id?: string;
  fps: number;
  frame_count: number;
  duration_s: number;
  segment_count: number;
  gripper_toggle_count: number;
  start_q_rad?: number[];
  end_q_rad?: number[];
  created_ts: number;
  updated_ts: number;
  canonical_episode_id?: string;
}

export interface TeachReplayPreview {
  revision?: string;
  detail?: string;
  ok: boolean;
  error?: string;
  query?: string;
  path?: TaughtPathMeta;
  file_path?: string;
  waypoints_count?: number;
  start_delta_deg?: number;
  speed_scale?: number;
  est_duration_s?: number;
  right_wall_ok?: boolean;
  right_wall_error?: string;
  min_clearance_mm?: number | null;
  candidates?: Array<string | TaughtPathMeta>;
}

export interface FreeTeachStatus {
  session_id?: string;
  legacy_mode?: boolean;
  input_error?: string;
  active: boolean;
  free_teach_active?: boolean;
  guard_reason?: string;
  task: string;
  fps: number;
  frames_recorded: number;
  video_frames_recorded: number;
  waypoint_count: number;
  last_episode_id: string;
  duration_s: number;
  state?: TeachSessionState;
  armed?: boolean;
  paused?: boolean;
  naming?: boolean;
  replaying?: boolean;
  replay_paused?: boolean;
  segment_count?: number;
  gripper_deg?: number;
  gripper_open?: boolean;
  gripper_events?: number;
  evdev_active?: boolean;
  evdev_devices?: string[];
  evdev_error?: string;
  paths_dir?: string;
  saved_paths_count?: number;
  last_saved_path_name?: string;
  replay_path_name?: string;
  replay_progress?: number;
  replay_step?: number;
  replay_total?: number;
  replay_error?: string;
  keys?: { toggle: string; finish: string; gripper: string };
}

export interface TeleopHardwareProbe {
  gamepads_detected: string[];
  serial_ports_detected: string[];
  palm_camera_ready: boolean;
  active_stream_device: string | null;
  frames_dispatched: number;
  last_error: string;
}

export interface UrdfMeshVisual {
  box_size_m?: [number, number, number];
  mesh_id: string;
  filename: string;
  url: string;
  xyz: [number, number, number];
  rpy: [number, number, number];
  scale: [number, number, number];
  material_name: string;
  rgba: [number, number, number, number];
}

export interface UrdfJointSpec {
  name: string;
  type: string;
  parent: string;
  child: string;
  xyz: [number, number, number];
  rpy: [number, number, number];
  axis: [number, number, number];
  lower: number;
  upper: number;
}

export interface UrdfMeshManifest {
  wrist_com_m?: [number, number, number] | null;
  gripper_open_deg?: number;
  gripper_closed_deg?: number;
  assembly_hash?: string;
  ok: boolean;
  urdf_path: string;
  profile_id?: string;
  root_link: string;
  joints: UrdfJointSpec[];
  links: Record<string, UrdfMeshVisual[]>;
  mesh_count: number;
  total_size_kb: number;
}

export interface NetworkDiscoverInfo {
  ok: boolean;
  service: string;
  lan_ip: string;
  lan_candidates: Array<{ iface: string; ip: string; state: string }>;
  port: number;
  url: string;
  udp_discovery_port: number;
  profile_id: string;
  backend: string;
  auth_enforced: boolean;
}

export interface HubCameraInfo {
  cam_id: string;
  role: string;
  mount_slot: string;
  driver: string;
  product_name?: string;
  has_depth: boolean;
  active: boolean;
  is_mock?: boolean;
  device?: string;
  serial?: string;
  usb_port?: string;
  awaiting_selection?: boolean;
  warming?: boolean;
  required?: boolean;
  camera_error?: string;
}

export interface PalmFollowV14Status {
  speed_level?: "low" | "medium" | "high" | "full";
  speed_cap_rad_s?: number;
  gripper_speed_level?: "slow" | "medium" | "fast";
  gripper_max_rate_deg_s?: number;
  color_fps?: number;
  color_60s_fps?: number;
  depth_60s_fps?: number;
  capture_60s_passed?: boolean;
  depth_fps?: number;
  preview_fps?: number;
  vision_fps?: number;
  servo_hz?: number;
  det_avg_ms?: number;
  obs_age_ms_avg?: number;
  dedicated_window?: boolean;
  camera_resolution?: string;
  exposure_mode?: string;
  camera_fallback?: string;
  palm_fast?: boolean;
  active: boolean;
  following: boolean;
  virtual_preview: boolean;
  mode_tag: string;
  fsm_mode: string;
  visible: boolean;
  frozen: boolean;
  cam_id: string;
  enable_gripper?: boolean;
  detector_backend: string;
  distance_m: number;
  target_depth_m: number;
  error_norm_m: number;
  palm_world_xyz: [number, number, number] | null;
  tcp_xyz: [number, number, number] | null;
  camera_ray_end_xyz: [number, number, number] | null;
  gripper_deg: number;
  pinch_frozen: boolean;
  joint_speed_max: number;
  q_virtual_rad: number[] | null;
  virtual_gripper_deg: number | null;
  frames_processed: number;
  servo_ticks: number;
  last_error: string;
}

export type TwinTeleopMode = "MONITOR" | "JOINT" | "IK_3D" | "TCP_PIVOT";
export type TcpPivotPattern =
  | "manual"
  | "multi_pose_medley"
  | "spiral_cone"
  | "sway_twist"
  | "clover_star"
  | "hemisphere_wander"
  | "cone_roll"
  | "cone_sweep"
  | "figure8"
  | "axis_demo";
export type TcpPivotState = "IDLE" | "RUNNING" | "PAUSED" | "STOPPING";

export interface DigitalTwinTeleopV15Status {
  operator_synced?: boolean;
  operator_live?: boolean;
  pivot_anchor_rotation?: number[];
  preview_valid?: boolean;
  preview_path?: [number, number, number][];
  joint_limits?: [number, number][];
  active: boolean;
  mode: TwinTeleopMode;
  armed: boolean;
  arm_reason: string;
  align_err_deg: number;
  max_speed_deg_s: number;
  q_des_rad: number[];
  measured_gripper_deg?: number | null;
  pulse_age_ms?: number | null;
  gripper_des_deg: number;
  gripper_closed_deg?: number;
  gripper_open_deg?: number;
  ik_target_xyz: [number, number, number];
  ik_lock_orientation: boolean;
  ik_residual_mm: number;
  udp_bridge_enabled: boolean;
  cmd_seq: number;
  last_error: string;
  pivot_anchor_xyz?: [number, number, number];
  pivot_tcp_offset_m?: number;
  pivot_rpy_deg?: [number, number, number];
  pivot_pattern?: TcpPivotPattern;
  pivot_auto_running?: boolean;
  pivot_state?: TcpPivotState;
  pivot_stage_label?: string;
  pivot_pitch_amp_deg?: number;
  pivot_yaw_amp_deg?: number;
  pivot_roll_amp_deg?: number;
  pivot_period_s?: number;
  pivot_pos_err_mm?: number;
  pivot_rot_err_deg?: number;
  pivot_dyn_ff_active?: boolean;
}

export interface GravityCompTestStatus {
  ok: boolean;
  active: boolean;
  free_teach_active: boolean;
  motors_enabled: boolean;
  estop_latched: boolean;
  active_mode: number;
  gravity_ff_scale: number[];
  saved_gravity_ff_scale: number[];
  gravity_ff_bias_nm?: number[];
  saved_gravity_ff_bias_nm?: number[];
  gravity_payload_delta_inertial?: number[];
  saved_gravity_payload_delta_inertial?: number[];
  gravity_static_delta_active?: boolean;
  gravity_static_delta_hash?: string;
  gravity_model_mode?: "legacy" | "static_base_v2";
  gravity_static_base_active?: boolean;
  gravity_static_base_hash?: string;
  dynamics_identified_enable?: boolean;
  pi_phys_active?: boolean;
  dynamics_coulomb_nm?: number[];
  dynamics_viscous_nms_rad?: number[];
  free_teach_fric_assist_scale?: number;
  free_teach_fric_v0_rad_s?: number;
  traj_dyn_ff_enable?: boolean;
  traj_dyn_ff_scale?: number;
  traj_fric_ff_scale?: number;
  has_unsaved_changes: boolean;
  gravity_stale: boolean;
  current_q_deg: number[];
  dq_deg_s: number[];
  max_dq_deg_s: number;
  release_drift_deg: number;
  release_worst_joint: string;
  release_state: "locked" | "moving" | "settling" | "holding_stable" | "drifting";
  last_updated_utc?: string;
}

export interface TwinPoseFrame {
  t: number;
  q: number[];
  dq?: number[];
  g: number;
  pf?: {
    active: boolean;
    following: boolean;
    virtual_preview: boolean;
    visible: boolean;
    fsm_mode: string;
    error_norm_m: number;
    target_depth_m: number;
    palm_world_xyz: [number, number, number] | null;
    tcp_xyz: [number, number, number] | null;
    camera_ray_end_xyz: [number, number, number] | null;
    q_virtual_rad?: number[] | null;
    virtual_gripper_deg?: number | null;
  } | null;
  tt?: {
    active: boolean;
    mode: TwinTeleopMode;
    armed: boolean;
    operator_synced?: boolean;
    operator_live?: boolean;
    pivot_state?: string;
    pivot_stage_label?: string;
    q_des_rad: number[];
    gripper_des_deg: number;
    ik_target_xyz: [number, number, number];
    pivot_anchor_xyz?: [number, number, number];
    pivot_rpy_deg?: [number, number, number];
    pivot_auto_running?: boolean;
  } | null;
}

export type GraspAlgorithm = "obb" | "graspnet" | "anygrasp";
export type GraspActionMode = "pick_only" | "pick_and_place";
export type VisionGraspSpeed = "slow" | "standard" | "fast" | "turbo";

export interface VisionGraspCapability {
  available: boolean;
  label: string;
  reason: string;
}

export interface VisionGraspConfig {
  detector_model: string;
  conf_threshold: number;
  iou_threshold: number;
  classes: string[];
  grasp_algorithm: GraspAlgorithm;
  use_sidecup: boolean;
  action_mode: GraspActionMode;
  motion_speed?: VisionGraspSpeed;
  selected_target: string;
  destination: string;
  home_before_detect: boolean;
  workspace_max_radius_m?: number;
  workspace_min_m?: number[];
  workspace_max_m?: number[];
  grasp_xyz_offset_m?: [number, number, number];
  cup_grasp_xyz_offset_m?: [number, number, number];
  cup_radial_bias_m?: number;
  place_xyz_offset_m?: [number, number, number];
  grasp_depth_bias_m?: number;
  table_clearance_m?: number;
  force_control_mode?: "tiered" | "stepless" | string;
  force_tier?: string;
  cbf_enabled?: boolean;
  confirm_rehearsal?: boolean;
  observation_pose_rad?: number[] | null;
  observation_pose_deg?: number[] | null;
  observation_pose_saved_at?: number | null;
  has_observation_pose?: boolean;
  updated_at?: number;
}

export type TwinRehearsalStage =
  | "observe"
  | "pregrasp"
  | "grasp"
  | "close"
  | "lift"
  | "transit"
  | "place"
  | "open"
  | "retreat"
  | "return_observe";

export interface TwinRehearsalFrame {
  t_s: number;
  stage: TwinRehearsalStage;
  q_rad: number[];
  gripper_deg: number;
  tcp_pos_m: [number, number, number];
  holding: boolean;
}

export interface TwinRehearsalSafetyCheck {
  passed: boolean;
  ik_max_pos_err_mm: number;
  min_joint_margin_deg: number;
  worst_joint_idx: number;
  min_table_clearance_mm: number;
  min_obstacle_clearance_mm: number | null;
  warnings: string[];
}

export interface TwinRehearsalPlan {
  rehearsal_id: string;
  created_at: number;
  algorithm: string;
  grasp_id: string;
  target_label: string;
  destination: string;
  mode: "pick_only" | "pick_and_place";
  motion_speed: string;
  motion_speed_label: string;
  total_duration_s: number;
  target_pos_m: [number, number, number];
  target_size_m: [number, number, number];
  place_pos_m: [number, number, number] | null;
  pregrasp_pos_m: [number, number, number];
  grasp_pos_m: [number, number, number];
  quat_wxyz: [number, number, number, number];
  width_m: number;
  tcp_path_pick: number[][];
  tcp_path_place: number[][];
  frames: TwinRehearsalFrame[];
  safety_check: TwinRehearsalSafetyCheck;
}

export interface TwinPointCloudResponse {
  obstacles?: ObstacleField;
  objects?: HubStateSnapshot["detected_objects"];
  views?: [number,number,number][];
  unseen?: [number,number,number][];
  ok: boolean;
  count: number;
  frame: string;
  source: string;
  timestamp: number;
  positions_b64: string;
  colors_b64: string;
}

export interface VisionGraspSessionState {
  active: boolean;
  stage: "idle" | "teaching_pose" | "moving_observe" | "moving_home" | "detecting" | "planning" | "rehearsed" | "executing" | "done" | "error";
  at_home: boolean;
  at_observe_pose?: boolean;
  pose_drag_active?: boolean;
  has_observation_pose?: boolean;
  observation_pose_rad?: number[] | null;
  observation_pose_deg?: number[] | null;
  current_q_deg?: number[];
  config: VisionGraspConfig;
  capabilities: Record<string, VisionGraspCapability>;
  detector_backend: "yoloe" | "hsv_fallback" | "mock" | string;
  tactile_mode: "sen0705_closed_loop" | "motor_torque_fallback" | "mock" | string;
  detections_count: number;
  candidates_count: number;
  top_score: number | null;
  last_message: string;
  last_error: string;
  guard_reason?: string;
  tactile_warning?: string;
  stale_calibrations?: string[];
  calibration_status?: Record<string, unknown>;
  right_wall_verified?: boolean;
  right_wall_reason?: string;
  updated_at?: number;
}

export interface HubStateSnapshot {
  control_parameters?: import("./controlParameters").ControlParameters;
  sampled_at_ms?: number;
  has_tactile?: boolean;
  gripper_range?: { closed_deg: number; open_deg: number };
  assembly_hash?: string;
  app_version?: string;
  robot_id: string;
  profile_id?: string;
  backend?: string;
  mock_sensors?: boolean;
  cameras?: HubCameraInfo[];
  joint_state: JointState;
  tactile: TactileFrame;
  tactile_guard?: TactileGuardStatus;
  safety: SafetyStatus;
  detected_objects: DetectedObject[];
  obstacles: ObstacleField;
  grasp_candidates: GraspCandidate[];
  selected_grasp: GraspCandidate | null;
  held_object: string | null;
  shadow_trajectory: number[][];
  shadow_tcp_path: number[][];
  twin_rehearsal?: TwinRehearsalPlan | null;
  active_graph: GraphRunState;
  vram_status: Partial<VramStatus>;
  skill_workspace?: SkillWorkspaceState;
  sorting_session?: SortingSessionState;
  eskf_tracking?: EskfTrackSessionState;
  mit_autotune?: MitAutotuneState;
  tactile_calib_session?: Record<string, unknown>;
  gripper_check_session?: Record<string, unknown>;
  tracks_6d?: ObjectTrack6D[];
  llm?: {
    primary_backend: string;
    active_backend: string;
    active_label?: string;
    active_provider?: string;
    active_model_id?: string;
    effective_backend?: string;
    effective_label?: string;
    effective_model_id?: string;
    live_llm_ready?: boolean;
    ollama_healthy?: boolean;
    ollama_models?: string[];
    local_vllm_healthy: boolean;
    has_gemini_key: boolean;
    has_deepseek_key?: boolean;
    has_kimi_key?: boolean;
    has_dashscope_key: boolean;
    has_zhipu_key?: boolean;
    has_doubao_key?: boolean;
    has_openai_key?: boolean;
    has_claude_key?: boolean;
    configured_providers?: string[];
    model_count?: number;
    vram_failover_active: boolean;
  };
  recording?: { active: boolean; file_id: string };
  voice?: VoiceStatusSnapshot;
  world_watcher?: WorldWatcherStatus;
  vision_models?: VisionModelsStatus;
  free_teach?: FreeTeachStatus;
  gravity_comp_test?: GravityCompTestStatus;
  handeye_session?: HandEyeSessionState;
  vision_grasp_session?: VisionGraspSessionState;
  palm_follow?: PalmFollowV14Status;
  twin_teleop?: DigitalTwinTeleopV15Status;
  cartesian_impedance?: CartesianImpedanceStatus;
  tcp_pivot?: TcpPivotStatus;
  security?: { auth_enforced: boolean };
  mobile?: {
    watchdog: MobileWatchdogStatus;
    companion: CompanionSnapshot;
  };
}

export interface VisionModelsStatus {
  mode: "on_demand" | string;
  idle_timeout_s: number;
  any_loaded: boolean;
  active_consumers: string[];
  yoloe: { loaded: boolean; device: string; idle_s: number | null; classes_count: number };
  graspnet: { loaded: boolean; idle_s: number | null };
  anygrasp: { loaded: boolean; idle_s: number | null };
  foundationpose: { managed_running: boolean; idle_s: number | null };
  last_unload_ts?: number;
  last_unloaded?: string[];
}

export type CartesianImpedanceSubmode = "damped_gravity" | "impedance";

export interface CartesianImpedanceConfig {
  submode: CartesianImpedanceSubmode;
  preset: string;
  k_pos_xyz: [number, number, number];
  k_rot_rpy: [number, number, number];
  d_pos_xyz: [number, number, number];
  d_rot_rpy: [number, number, number];
  use_damping_ratio: boolean;
  damping_ratio: number;
  null_kp: number;
  null_kd: number;
  joint_kd_scale: number;
  coriolis_scale: number;
  return_assist_scale?: number;
  fric_assist_scale?: number | null;
  max_pos_err_m?: number;
  max_rot_err_rad?: number;
  force_ff_xyz?: [number, number, number];
}

export interface CartesianImpedanceTelemetry {
  eq_pos_m: [number, number, number];
  eq_quat_wxyz: [number, number, number, number];
  cur_pos_m: [number, number, number];
  pos_err_mm: [number, number, number];
  rot_err_deg: [number, number, number];
  pos_err_norm_mm: number;
  rot_err_norm_deg: number;
  f_cart_n: [number, number, number];
  m_cart_nm: [number, number, number];
  f_cart_norm_n: number;
  m_cart_norm_nm: number;
  d_pos_eff: [number, number, number];
  d_rot_eff: [number, number, number];
  k_pos_eff?: [number, number, number];
  k_rot_eff?: [number, number, number];
  kd_motor?: number[];
  tau_imp_nm?: number[];
  tau_soft_limits_nm?: number[];
  dq_act_rad_s?: number[];
  f_int_n?: [number, number, number];
  m_int_nm?: [number, number, number];
  f_int_norm_n?: number;
  m_int_norm_nm?: number;
  tau_int_joint_nm?: number[];
  tau_grav_trim_nm?: number[];
  q_err_max_deg?: number;
  ramp_alpha: number;
  saturated: boolean;
}

export interface CartesianImpedancePresetMeta {
  id: string;
  label: string;
  description: string;
  submode: CartesianImpedanceSubmode;
}

export interface CartesianImpedanceStatus {
  ok: boolean;
  active: boolean;
  active_mode?: number;
  motors_enabled?: boolean;
  estop_latched?: boolean;
  config?: CartesianImpedanceConfig;
  telemetry?: CartesianImpedanceTelemetry;
  guard_reason?: string;
  guard_message?: string;
  home_move?: {
    ok: boolean;
    moved: boolean;
    arrived?: boolean;
    home_joints_rad?: number[];
    start_err_rad?: number;
    final_joint_err_rad?: number | null;
    duration_s?: number;
    error?: string;
  } | null;
  gravity_model_mode?: string;
  dynamics_identified_enable?: boolean;
  gravity_stale?: boolean;
  coulomb_calibrated?: boolean;
  dynamics_coulomb_nm?: number[];
  fric_source?: "calibrated" | "nominal_b601_rs";
  presets?: CartesianImpedancePresetMeta[];
}

export interface TcpPivotConfig {
  preset: string;
  pattern: TcpPivotPattern;
  offset_preset: string;
  tcp_offset_xyz_m: [number, number, number];
  pitch_amp_deg: number;
  yaw_amp_deg: number;
  roll_amp_deg: number;
  manual_rpy_deg?: [number, number, number];
  period_s: number;
  max_speed_deg_s: number;
  kp_scale: number;
  kd_scale: number;
  pos_fb_gain: number;
  vel_ff_scale: number;
  dyn_ff_enable: boolean;
  dyn_ff_scale?: number;
  close_gripper: boolean;
  gripper_deg?: number | null;
  record_csv_trace?: boolean;
}

export interface TcpPivotTelemetry {
  state: TcpPivotState;
  stage_label: string;
  phase_rad: number;
  vel_scale: number;
  phase_rate_rad_s: number;
  ramp_alpha: number;
  preclose_waiting: boolean;
  anchor_pos_m: [number, number, number];
  cmd_pos_m: [number, number, number];
  actual_pos_m: [number, number, number];
  actual_pos_err_mm: [number, number, number];
  actual_pos_err_norm_mm: number;
  cmd_pos_err_norm_mm: number;
  rot_err_deg: number;
  rpy_deg: [number, number, number];
  track_err_deg: number[];
  track_err_max_deg: number;
  dq_cmd_rad_s: number[];
  dq_act_rad_s: number[];
  tau_act_nm: number[];
  kp_eff: number[];
  kd_eff: number[];
  pos_fb_offset_mm: [number, number, number];
  min_sv: number;
  saturated: boolean;
  gripper_deg: number;
  trace_file?: string;
  actual_err_max_mm: number;
  actual_err_p95_mm: number;
  cmd_err_max_mm: number;
  sample_count: number;
}

export interface TcpPivotPresetMeta {
  id: string;
  label: string;
  description: string;
  pattern: TcpPivotPattern | string;
}

export interface TcpPivotOffsetPresetMeta {
  id: string;
  label: string;
  description: string;
  tcp_offset_xyz_m: [number, number, number];
}

export interface TcpPivotPatternMeta {
  id: TcpPivotPattern;
  label: string;
}

export interface TcpPivotStatus {
  ok: boolean;
  active: boolean;
  active_mode?: number;
  motors_enabled?: boolean;
  estop_latched?: boolean;
  config?: TcpPivotConfig;
  telemetry?: TcpPivotTelemetry;
  guard_reason?: string;
  presets?: TcpPivotPresetMeta[];
  offset_presets?: TcpPivotOffsetPresetMeta[];
  patterns?: TcpPivotPatternMeta[];
  home_move?: Record<string, unknown> | null;
}

export const CONTROL_MODE_NAMES: Record<number, string> = {
  0: "DISCONNECTED",
  1: "STANDBY_ZERO",
  2: "HOLD_GRAVITY",
  3: "TRAJ_TRACK",
  4: "GMO_OSC",
  5: "VISUAL_SERVO",
  6: "TELEOP_STREAM",
  7: "POLICY_STREAM",
  8: "FREE_TEACH",
  9: "SAFE_HOMING",
  10: "ESTOP_LATCHED",
  11: "CARTESIAN_IMPEDANCE",
  12: "TCP_PIVOT",
};
