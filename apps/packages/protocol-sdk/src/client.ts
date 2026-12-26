import type {
  TactileConfig, TactileGuardStatus,
  AgentStreamEvent,
  AgentTraceStep,
  AgentTurnResponse,
  CalibrationFreshness,
  CameraHardwareScanResult,
  CameraSlotAssignment,
  CartesianImpedanceStatus,
  CartesianImpedanceSubmode,
  CompanionSnapshot,
  CustomCadAttachment,
  CustomCadListResult,
  DetectedUsbCameraItem,
  DigitalTwinTeleopV15Status,
  TcpPivotConfig,
  TcpPivotPattern,
  TcpPivotStatus,
  TwinPointCloudResponse,
  TwinRehearsalPlan,
  TwinTeleopMode,
  ExecutionMode,
  FreeTeachStatus,
  GauntletReport,
  GravityCompTestStatus,
  HandEyeCalibSummary,
  HandEyeMode,
  HandEyeSessionState,
  HandEyeSolveResponse,
  HubStateSnapshot,
  HybridTaskGraphSpec,
  LLMModelItem,
  LLMProviderItem,
  LeRobotExportReport,
  LogCleanupResponse,
  LogDeleteBatchResponse,
  LogDiagnosisAnalysis,
  LogEventRecord,
  LogIncidentDetailResponse,
  LogIncidentSummary,
  LogOperationRecord,
  LogRetentionPolicy,
  LogRetentionResponse,
  LogSessionItem,
  LogStorageStats,
  MLOpsSummary,
  MeshImportResult,
  MobileWatchdogStatus,
  MotorCardInfo,
  MotorStudioCatalog,
  MotorStudioStatus,
  NetworkDiscoverInfo,
  PairingQRInfo,
  PalmFollowV14Status,
  PluginManifest,
  RLSummary,
  SkillItem,
  TaughtPathMeta,
  TeachReplayPreview,
  TeleopDeviceItem,
  TeleopHardwareProbe,
  TwinPoseFrame,
  UrdfComponentSpec,
  UrdfMeshManifest,
  VisionGraspSessionState,
  VisionModelsStatus,
  VoiceProcessResult,
  VoiceStatusSnapshot,
  WorkerSpecItem,
  WorldWatcherStatus,
} from "./types";

export type WallBrakeProbeStatus = {
  ok: boolean;
  active: boolean;
  done: boolean;
  aborted: boolean;
  reason?: string;
  phase?: string;
  signature?: string;
  direction?: number;
  stroke_deg?: number;
  v_peak_rad_s?: number;
  stop_time_ms?: number;
  stop_dist_deg?: number;
  max_loop_dt_ms?: number;
  measured_latency_ms?: number;
  measured_decel_rad_s2?: number;
  recommended_latency_s?: number;
  recommended_min_decel_rad_s2?: number;
  min_clearance_mm?: number;
  error?: string;
};

export interface MotionProposal {
  approval_id: string;
  session_id: string;
  path: string;
  source: string;
  body: Record<string, unknown>;
  query: string;
  detail: { profile: string; assembly: string; epoch: number; plan?: HybridTaskGraphSpec };
  task_version: string;
  expires_in_s: number;
  continuous: string;
  run_id: string;
}

export class ReBotClient {
  readonly baseUrl: string;
  private authToken: string;
  private newSession() { return Array.from(crypto.getRandomValues(new Uint32Array(4))).join("-"); }
  private sessionId = this.newSession();
  private confirmMotion?: (proposal: MotionProposal) => Promise<boolean>;
  private pulseTimer?: number;
  private sessionEpoch = 0;
  private controlScope = "";
  private reviewing = false;

  get twinAuthorized() { return this.controlScope === "twin"; }

  authorizeTwin() {
    return this.req("/api/twin/teleop/authorize", {method: "POST", body: JSON.stringify({mode: "continuous"})});
  }

  private clearHeartbeat() {
    this.controlScope = "";
    window.clearInterval(this.pulseTimer);
    this.pulseTimer = undefined;
  }

  installOperator(confirm: (proposal: MotionProposal) => Promise<boolean>) {
    this.confirmMotion = confirm;
    const releaseAll = () => this.releaseControl();
    const onBlur = () => {
      if (this.reviewing) {
        ++this.sessionEpoch;
      }
      // Keep non-twin continuous sessions (e.g. dedicated 60fps Palm window, gravity/drag teach)
      // alive when another desktop window receives focus; twin hold-to-move still requires focus.
      if (this.controlScope === "twin") {
        this.releaseControl();
      }
    };
    const visibility = () => {
      if (document.hidden && this.controlScope === "twin") {
        this.releaseControl();
      }
    };
    window.addEventListener("blur", onBlur);
    window.addEventListener("pagehide", releaseAll);
    document.addEventListener("visibilitychange", visibility);
    return () => {
      releaseAll();
      this.confirmMotion = undefined;
      window.removeEventListener("blur", onBlur);
      window.removeEventListener("pagehide", releaseAll);
      document.removeEventListener("visibilitychange", visibility);
    };
  }

  releaseControl() {
    ++this.sessionEpoch;
    if (this.pulseTimer === undefined) return;
    this.clearHeartbeat();
    void this.req("/api/motion/session/release", { method: "POST", keepalive: true }).catch(() => {});
    this.sessionId = this.newSession();
  }

  private beginControl() {
    if (this.pulseTimer !== undefined) return;
    let busy = false;
    const epoch = this.sessionEpoch;
    this.pulseTimer = window.setInterval(async () => {
      if (busy) return;
      busy = true;
      try {
        const result = await this.req<{ok: boolean}>("/api/motion/session/pulse", {method: "POST"});
        if (!result.ok && epoch === this.sessionEpoch) this.releaseControl();
      } catch {
        if (epoch === this.sessionEpoch) this.releaseControl();
      } finally { busy = false; }
    }, 150);
  }

  motionInbox() {
    return this.req<{items: MotionProposal[]}>("/api/motion/inbox");
  }

  rejectMotion(key: string) {
    return this.req("/api/motion/reject/" + encodeURIComponent(key), {method: "POST"});
  }

  rejectGraph(id: string) {
    return this.req("/api/agent/reject/" + encodeURIComponent(id), {method: "POST"});
  }

  async reviewMotion(p: MotionProposal) {
    const epoch = this.sessionEpoch;
    this.reviewing = true;
    let accepted = false;
    try {
      accepted = Boolean(this.confirmMotion && (await this.confirmMotion(p)));
    } finally {
      this.reviewing = false;
    }
    if (!accepted || epoch !== this.sessionEpoch || document.hidden) {
      await this.rejectMotion(p.approval_id);
      throw new Error("未放行真机动作");
    }
    return this.sendApproved(p);
  }

  private async sendApproved(p: MotionProposal) {
    if (p.continuous) { this.controlScope = p.continuous; this.beginControl(); }
    try {
      const res = await this.req<{ok?: boolean; summary?: string; error?: string}>(
        "/api/" + p.path + (p.query ? "?" + p.query : ""),
        {method: "POST", body: JSON.stringify(p.body)}, p.approval_id);
      if (res.ok === false) throw new Error(res.summary || res.error || "动作未执行");
      return res;
    } catch (error) {
      if (p.continuous) this.releaseControl();
      throw error;
    }
  }

  constructor(baseUrl = "", authToken = "") {
    this.baseUrl = baseUrl.replace(/\/$/, "");
    this.authToken = authToken.trim();
  }

  setToken(token: string): void {
    this.authToken = token.trim();
  }

  private async req<T>(path: string, init?: RequestInit, approval?: string): Promise<T> {
    const epoch = this.sessionEpoch;
    const authHeaders: Record<string, string> = this.authToken
      ? { "X-ReBot-Token": this.authToken, Authorization: `Bearer ${this.authToken}` }
      : {};
    const res = await fetch(`${this.baseUrl}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...authHeaders,
        "X-ReBot-Session": this.sessionId,
        "X-ReBot-Client": this.confirmMotion ? "desktop" : "mobile",
        ...(approval ? {"X-ReBot-Approval": approval} : {}), ...(init?.headers || {}) },
    });
    if (res.status === 428 && !approval) {
      const {detail} = await res.json();
      if (!detail.local || !this.confirmMotion)
        throw new Error("提案已提交本机，等待工作站确认。真机尚未执行。");
      if (epoch !== this.sessionEpoch || document.hidden) throw new Error("窗口已失焦，请重新操作");
      return await this.reviewMotion(detail.proposal) as T;
    }
    if (!res.ok) {
      const text = await res.text();
      throw new Error(`${res.status} ${res.statusText}: ${text}`);
    }
    const value = await res.json();
    if (value?.ok === false && (path === "/api/agent/approve" || path.startsWith("/api/graph/"))) {
      throw new Error(value.summary || value.error || "操作未成功");
    }
    return value as T;
  }

  getState(): Promise<HubStateSnapshot> {
    return this.req("/api/state");
  }

  getPlugins(): Promise<{ plugins: PluginManifest[] }> {
    return this.req("/api/plugins");
  }

  getSkills(): Promise<{ skills: SkillItem[] }> {
    return this.req("/api/skills");
  }

  getProfiles(): Promise<{
    active_profile_id: string;
    profiles: Array<{
      profile_id: string;
      description: string;
      kind: "user"|"workstation"|"preset";
      assembly: Awaited<ReturnType<ReBotClient["getUrdfComponents"]>>["assembly"];
      wrist: WristSummary | null;
      cameras: Array<{ cam_id: string; driver: string; role: string }>;
      calibration_status: Record<string, boolean>;
      active: boolean;
    }>;
  }> {
    return this.req("/api/profiles");
  }

  manageProfile(action: "create"|"copy"|"save"|"rename"|"delete", name="", profile_id="") {
    return this.req<{profile_id?:string}>("/api/profiles/manage?" + new URLSearchParams({action,name,profile_id}), {method:"POST"});
  }

  previewHardware(payload: Parameters<ReBotClient["assembleUrdf"]>[0], profileId="") {
    return this.req<import("./types").HardwarePreview>("/api/urdf/preview?profile_id="+encodeURIComponent(profileId),
      {method:"POST",body:JSON.stringify(payload)});
  }

  switchProfile(profile_id: string): Promise<{ ok: boolean; profile_id: string }> {
    return this.req("/api/profiles/switch", { method: "POST", body: JSON.stringify({ profile_id }) });
  }

  buildUrdf(): Promise<{
    ok: boolean;
    assembly_hash: string;
    urdf_path: string;
    mjcf_path: string;
    parity: {
      passed: boolean;
      max_fk_pos_err_m: number;
      max_fk_rot_err_rad: number;
      max_gravity_err_nm: number;
      max_inertia_err_kg_m2?: number;
      configs_tested: number;
    };
    snapshot_path: string;
    recommended_calibrations: string[];
  }> {
    return this.req("/api/urdf/build", { method: "POST" });
  }

  async importMesh(file: File, componentId: string, massKg: number, unit = "auto", displayName = ""): Promise<MeshImportResult> {
    const fd = new FormData();
    fd.append("file", file);
    const authHeaders: Record<string, string> = this.authToken
      ? { "X-ReBot-Token": this.authToken, Authorization: `Bearer ${this.authToken}` }
      : {};
    const qs = new URLSearchParams({
      component_id: componentId,
      mass_kg: String(massKg),
      unit,
      display_name: displayName,
    });
    const res = await fetch(
      `${this.baseUrl}/api/urdf/import_mesh?${qs.toString()}`,
      { method: "POST", body: fd, headers: authHeaders }
    );
    if (!res.ok) throw new Error(await res.text());
    return (await res.json()) as MeshImportResult;
  }

  renameCustomMesh(componentId: string, name: string): Promise<{ ok: boolean; component_id: string; name: string }> {
    return this.req(`/api/urdf/custom_meshes/${encodeURIComponent(componentId)}`, {
      method: "PATCH",
      body: JSON.stringify({ name }),
    });
  }

  getCustomMeshes(): Promise<CustomCadListResult> {
    return this.req("/api/urdf/custom_meshes");
  }

  deleteCustomMesh(componentId: string, force = false): Promise<{ ok: boolean; deleted: string }> {
    return this.req(`/api/urdf/custom_meshes/${encodeURIComponent(componentId)}?force=${force ? "true" : "false"}`, {
      method: "DELETE",
    });
  }

  clearAgentMemory(): Promise<{ ok: boolean }> {
    return this.req("/api/agent/clear", { method: "POST" });
  }

  cameraStreamUrl(camId: string): string {
    return `${this.baseUrl}/stream/camera/${encodeURIComponent(camId)}`;
  }

  cameraPreviewUrl(device: string, cacheBust?: number): string {
    const ts = cacheBust ?? Date.now();
    return `${this.baseUrl}/api/hardware/cameras/preview?device=${encodeURIComponent(device)}&t=${ts}`;
  }

  runDoctor(probeMit = false): Promise<{
    ok: boolean;
    summary: Record<string, number>;
    items: Array<{ name: string; status: string; detail: string; hint: string }>;
  }> {
    return this.req(`/api/doctor?probe_mit=${probeMit ? "true" : "false"}`);
  }

  runAutotune(style: string, backend: string, stepDeg = 2.5): Promise<{
    ok: boolean;
    accepted: boolean;
    style: string;
    backend: string;
    rollback_reason: string;
    kp_before: number[];
    kp_after: number[];
    kd_near_after: number[];
    kd_far_after: number[];
    snapshot_path: string;
  }> {
    return this.req("/api/calib/autotune", {
      method: "POST",
      body: JSON.stringify({ style, backend, step_deg: stepDeg }),
    });
  }

  robotCommand(
    op: "enable" | "disable" | "safe_home" | "estop" | "clear_estop",
    opts?: { confirm_viscous_disable?: boolean; disable_on_done?: boolean }
  ): Promise<Record<string, unknown>> {
    if (op === "estop" || op === "disable" || op === "safe_home") {
      this.clearTwinSession();
    }
    const init: RequestInit = { method: "POST" };
    if (op === "disable" && opts?.confirm_viscous_disable !== undefined) {
      init.body = JSON.stringify({ confirm_viscous_disable: opts.confirm_viscous_disable });
    }
    const qs = op === "safe_home" && opts?.disable_on_done ? "?disable_on_done=true" : "";
    return this.req(`/api/robot/${op}${qs}`, init);
  }

  robotJog(deltaQRad: number[], executionMode: ExecutionMode): Promise<Record<string, unknown>> {
    return this.req("/api/robot/jog", {
      method: "POST",
      body: JSON.stringify({ delta_q_rad: deltaQRad, execution_mode: executionMode }),
    });
  }

  agentWorkspace(q="",session=""){
    return this.req<{sessions:{id:string;title:string;count?:number;updated?:number}[];notes:{id:number;category:string;body:string}[];
      history:{question:string;answer:string;extra?:import("./types").AgentExtras}[];files:number}>("/api/agent/sessions?"+new URLSearchParams({q,session}));
  }
  agentGuides(){return this.req<{key:string;panel:string;title:string;content:string;source:string;units?:string;requirements?:string;limits?:string}[]>("/api/agent/guides")}
  removeHistory(kind:"sessions"|"notes",id:string|number){return this.req("/api/agent/"+kind+"/"+encodeURIComponent(id),{method:"DELETE"})}
  saveNote(category:string,body:string){return this.req("/api/agent/notes",{method:"POST",body:JSON.stringify({category,body})})}
  agentJobs(){return this.req<{jobs:import("./types").AgentJob[]}>("/api/agent/jobs")}
  agentJob(key:string,action?:"cancel"|"apply",revision=""){
    return this.req<import("./types").AgentJob>("/api/agent/jobs/"+encodeURIComponent(key),action?
      {method:"POST",body:JSON.stringify({action,revision}),headers:{"X-ReBot-Review":key}}:undefined)
  }
  agentResearchConfig(){
    return this.req<{search_url:string;has_tavily_key:boolean;has_brave_key:boolean;fallback_engines:string[]}>("/api/agent/research_config")
  }
  saveAgentResearchConfig(payload:{search_url?:string;tavily_api_key?:string;brave_api_key?:string}){
    return this.req<{ok:boolean;search_url:string;has_tavily_key:boolean;has_brave_key:boolean}>("/api/agent/research_config",{method:"POST",body:JSON.stringify(payload)})
  }

  chat(message: string, executionMode: ExecutionMode, opts?:import("./types").AgentOptions): Promise<AgentTurnResponse> {
    return this.req("/api/agent/chat", {
      method: "POST", headers:{"X-ReBot-Task":opts?.request_id||""},
      body: JSON.stringify({ message, execution_mode: executionMode, ...opts }),
    });
  }

  async chatStream(
    message: string,
    executionMode: ExecutionMode,
    onEvent: (event: AgentStreamEvent) => void,
    signal?: AbortSignal, opts?:import("./types").AgentOptions
  ): Promise<AgentTurnResponse> {
    const authHeaders: Record<string, string> = this.authToken
      ? { "X-ReBot-Token": this.authToken, Authorization: `Bearer ${this.authToken}` }
      : {};
    const res = await fetch(`${this.baseUrl}/api/agent/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream", "X-ReBot-Task":opts?.request_id||"", ...authHeaders },
      body: JSON.stringify({ message, execution_mode: executionMode, ...opts }),
      signal,
    });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(`${res.status} ${res.statusText}: ${text}`);
    }
    if (!res.body) {
      return this.chat(message, executionMode,opts);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let finalTurn: AgentTurnResponse | null = null;

    const dispatchBlock = (block: string) => {
      const clean = block.replace(/\r/g, "");
      let evName = "message";
      const dataLines: string[] = [];
      for (const rawLine of clean.split("\n")) {
        if (rawLine.startsWith("event:")) {
          evName = rawLine.slice(6).trim();
        } else if (rawLine.startsWith("data:")) {
          dataLines.push(rawLine.slice(5).trimStart());
        }
      }
      if (dataLines.length === 0) return;
      const payloadRaw = dataLines.join("\n");
      let parsed: Record<string, unknown>;
      try {
        parsed = JSON.parse(payloadRaw) as Record<string, unknown>;
      } catch {
        return;
      }
      if (evName === "done") {
        finalTurn = parsed as unknown as AgentTurnResponse;
        onEvent({ type: "done", ...parsed });
        return;
      }
      if (evName === "error") {
        const errMsg = typeof parsed.error === "string" ? parsed.error : "Stream error";
        onEvent({ type: "error", error: errMsg });
        throw new Error(errMsg);
      }
      onEvent({ type: evName, ...parsed } as unknown as AgentStreamEvent);
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let sepIdx: number;
      while ((sepIdx = buffer.search(/\r?\n\r?\n/)) >= 0) {
        const block = buffer.slice(0, sepIdx);
        const match = buffer.slice(sepIdx).match(/^\r?\n\r?\n/);
        buffer = buffer.slice(sepIdx + (match ? match[0].length : 2));
        if (block.trim()) dispatchBlock(block);
      }
    }
    if (buffer.trim()) {
      dispatchBlock(buffer);
    }
    if (!finalTurn) {
      throw new Error("SSE stream closed without done payload");
    }
    return finalTurn;
  }

  refreshAgentModels(): Promise<{
    ok: boolean;
    active_backend: string;
    llm: HubStateSnapshot["llm"];
    models: LLMModelItem[];
    providers: LLMProviderItem[];
  }> {
    return this.req("/api/agent/models/refresh", { method: "POST" });
  }

  approveGraph(graphId: string, executionMode?: ExecutionMode, forceTier?: string): Promise<Record<string, unknown>> {
    return this.req("/api/agent/approve", {
      method: "POST",
      body: JSON.stringify({ graph_id: graphId, execution_mode: executionMode, force_tier:forceTier }),
    });
  }

  setAgentBackend(backend: string): Promise<{ ok: boolean; llm?: HubStateSnapshot["llm"] }> {
    return this.req("/api/agent/backend", { method: "POST", body: JSON.stringify({ backend }) });
  }

  getAgentModels(): Promise<{
    ok: boolean;
    active_backend: string;
    llm: HubStateSnapshot["llm"];
    models: LLMModelItem[];
    providers: LLMProviderItem[];
  }> {
    return this.req("/api/agent/models");
  }

  configureModelProvider(payload: {
    provider_id: string;
    api_key?: string;
    base_url?: string;
    model_id?: string;
    clear_key?: boolean;
  }): Promise<{
    ok: boolean;
    provider_id: string;
    configured: boolean;
    llm: HubStateSnapshot["llm"];
    models: LLMModelItem[];
    providers: LLMProviderItem[];
  }> {
    return this.req("/api/agent/models/config", { method: "POST", body: JSON.stringify(payload) });
  }

  testModelBackend(backend: string): Promise<{
    ok: boolean;
    backend: string;
    label: string;
    model_id: string;
    latency_ms: number;
    reply_preview: string;
    error: string;
  }> {
    return this.req("/api/agent/models/test", { method: "POST", body: JSON.stringify({ backend }) });
  }

  runGraph(graph: HybridTaskGraphSpec): Promise<Record<string, unknown>> {
    return this.req("/api/graph/run", { method: "POST", body: JSON.stringify({ graph }) });
  }

  updateGraph(graph: HybridTaskGraphSpec): Promise<Record<string, unknown>> {
    return this.req("/api/graph/update", { method: "POST", body: JSON.stringify({ graph }) });
  }

  graphControl(op: "pause" | "resume" | "step" | "cancel"): Promise<Record<string, unknown>> {
    return this.req(`/api/graph/${op}`, { method: "POST" });
  }

  saveSkill(payload: {
    name: string;
    title: string;
    description: string;
    category?: string;
    risk_tier?: string;
    triggers: string[];
    graph: HybridTaskGraphSpec;
  }): Promise<Record<string, unknown>> {
    return this.req("/api/graph/save_skill", { method: "POST", body: JSON.stringify(payload) });
  }

  validateGraph(graph: HybridTaskGraphSpec): Promise<{
    ok: boolean;
    errors: string[];
    warnings: string[];
    expanded_node_count: number;
    risk_tier: string;
    safety_scope: string;
  }> {
    return this.req("/api/graph/validate", { method: "POST", body: JSON.stringify({ graph }) });
  }

  expandGraph(graph: HybridTaskGraphSpec): Promise<{ ok: boolean; graph: HybridTaskGraphSpec; macro_meta: Record<string, unknown> }> {
    return this.req("/api/graph/expand", { method: "POST", body: JSON.stringify({ graph }) });
  }

  getSkillWorkspaceConfig(): Promise<{ ok: boolean; skill_workspace: Record<string, unknown> }> {
    return this.req("/api/skills/workspace_config");
  }

  updateSkillWorkspaceConfig(body: Record<string, unknown>): Promise<{ ok: boolean; skill_workspace: Record<string, unknown> }> {
    return this.req("/api/skills/workspace_config", { method: "POST", body: JSON.stringify(body) });
  }

  workspaceTeachEnterDrag(target: string, label = ""): Promise<Record<string, unknown>> {
    return this.req("/api/skills/workspace_teach/enter_drag", { method: "POST", body: JSON.stringify({ target, label }) });
  }

  workspaceTeachRecord(target: string, name = "", extra: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    return this.req("/api/skills/workspace_teach/record", { method: "POST", body: JSON.stringify({ target, name, extra }) });
  }

  workspaceTeachCancelDrag(): Promise<Record<string, unknown>> {
    return this.req("/api/skills/workspace_teach/cancel_drag", { method: "POST" });
  }

  confirmHandoverRelease(): Promise<Record<string, unknown>> {
    return this.req("/api/skills/handover/confirm_release", { method: "POST" });
  }

  getMitAutotuneStatus(): Promise<Record<string, unknown>> {
    return this.req("/api/calibration/mit_autotune/status");
  }

  runMitAutotune(body: { style?: string; backend?: string; step_deg?: number } = {}): Promise<Record<string, unknown>> {
    return this.req("/api/calibration/mit_autotune/run", { method: "POST", body: JSON.stringify(body) });
  }

  applyMitAutotune(): Promise<Record<string, unknown>> {
    return this.req("/api/calibration/mit_autotune/apply", { method: "POST" });
  }

  rollbackMitAutotune(): Promise<Record<string, unknown>> {
    return this.req("/api/calibration/mit_autotune/rollback", { method: "POST" });
  }

  getSortingSession(): Promise<Record<string, unknown>> {
    return this.req("/api/sorting/session");
  }

  upsertSortingZone(zone: Record<string, unknown>): Promise<Record<string, unknown>> {
    return this.req("/api/sorting/zones", { method: "POST", body: JSON.stringify(zone) });
  }

  deleteSortingZone(zoneId: string): Promise<Record<string, unknown>> {
    return this.req(`/api/sorting/zones/${encodeURIComponent(zoneId)}`, { method: "DELETE" });
  }

  updateSortingRules(body: { rule_mode?: string; rules?: Array<Record<string, unknown>>; instruction?: string }): Promise<Record<string, unknown>> {
    return this.req("/api/sorting/rules", { method: "POST", body: JSON.stringify(body) });
  }

  planSorting(body: { rescan?: boolean; rule_mode?: string; instruction?: string } = {}): Promise<Record<string, unknown>> {
    return this.req("/api/sorting/plan", { method: "POST", body: JSON.stringify(body) });
  }

  executeSorting(body: { execution_mode?: ExecutionMode; max_retries_per_item?: number; rescan_each_cycle?: boolean } = {}): Promise<Record<string, unknown>> {
    return this.req("/api/sorting/execute", { method: "POST", body: JSON.stringify(body) });
  }

  cancelSorting(): Promise<Record<string, unknown>> {
    return this.req("/api/sorting/cancel", { method: "POST" });
  }

  getEskfStatus(): Promise<Record<string, unknown>> {
    return this.req("/api/tracking/eskf/status");
  }

  startEskfTracking(body: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    return this.req("/api/tracking/eskf/start", { method: "POST", body: JSON.stringify(body) });
  }

  stopEskfTracking(): Promise<Record<string, unknown>> {
    return this.req("/api/tracking/eskf/stop", { method: "POST" });
  }

  configureEskfTracking(body: Record<string, unknown>): Promise<Record<string, unknown>> {
    return this.req("/api/tracking/eskf/config", { method: "POST", body: JSON.stringify(body) });
  }

  setPointcloudView(body: Record<string, unknown>): Promise<Record<string, unknown>> {
    return this.req("/api/pointcloud/view", { method: "POST", body: JSON.stringify(body) });
  }

  listMcap(): Promise<{
    recording: boolean;
    active_file: string;
    recordings: Array<{ file_id: string; path: string; size_bytes: number; modified_ts: number }>;
  }> {
    return this.req("/api/mcap/list");
  }

  startMcap(tag = "studio"): Promise<{ ok: boolean; file_id: string }> {
    return this.req(`/api/mcap/record/start?tag=${encodeURIComponent(tag)}`, { method: "POST" });
  }

  stopMcap(): Promise<{ ok: boolean; file_id: string; message_count: number }> {
    return this.req("/api/mcap/record/stop", { method: "POST" });
  }

  getMcapTimeline(fileId: string): Promise<{
    file_id: string;
    profile_id: string;
    duration_s: number;
    topics: Record<string, number>;
    total_messages: number;
    events: Array<Record<string, unknown>>;
  }> {
    return this.req(`/api/mcap/${encodeURIComponent(fileId)}/timeline`);
  }

  getMcapFrame(fileId: string, tRelS: number): Promise<{
    t_rel_s: number;
    joint_state: HubStateSnapshot["joint_state"] | null;
    tactile: HubStateSnapshot["tactile"] | null;
    camera_rgb_b64: string | null;
    events_so_far: Array<Record<string, unknown>>;
  }> {
    return this.req(`/api/mcap/${encodeURIComponent(fileId)}/frame?t=${tRelS.toFixed(3)}`);
  }

  deleteMcap(fileId: string): Promise<{ ok: boolean; deleted: string; freed_bytes?: number }> {
    return this.req(`/api/mcap/${encodeURIComponent(fileId)}`, { method: "DELETE" });
  }

  deleteMcapBatch(payload: { file_ids?: string[]; all?: boolean }): Promise<{
    ok: boolean;
    deleted: string[];
    skipped_active: string[];
    not_found: string[];
    freed_bytes: number;
  }> {
    return this.req("/api/mcap/delete_batch", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  mcapDownloadUrl(fileId: string): string {
    return `${this.baseUrl}/api/mcap/${encodeURIComponent(fileId)}/download`;
  }

  // ── Runtime Log Center & Fault Diagnosis APIs (localhost-only) ─────────
  listLogSessions(limit = 50): Promise<{ ok: boolean; sessions: LogSessionItem[] }> {
    return this.req(`/api/logs/sessions?limit=${encodeURIComponent(String(limit))}`);
  }

  getLogRetention(): Promise<LogRetentionResponse> {
    return this.req("/api/logs/retention");
  }

  updateLogRetention(patch: Partial<LogRetentionPolicy> & { reset?: boolean }): Promise<LogRetentionResponse> {
    return this.req("/api/logs/retention", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
  }

  runLogCleanup(params: Partial<LogRetentionPolicy> & { dry_run?: boolean } = {}): Promise<LogCleanupResponse> {
    return this.req("/api/logs/cleanup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });
  }

  deleteLogSession(sessionId: string): Promise<{ ok: boolean; deleted: string[]; freed_bytes: number; storage: LogStorageStats; sessions: LogSessionItem[] }> {
    return this.req(`/api/logs/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
  }

  deleteLogSessionsBatch(payload: { session_ids?: string[]; delete_all_closed?: boolean }): Promise<LogDeleteBatchResponse> {
    return this.req("/api/logs/sessions/delete_batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  }

  pinLogSession(sessionId: string, pinned: boolean): Promise<{ ok: boolean; session_id: string; pinned: boolean; storage: LogStorageStats; sessions: LogSessionItem[] }> {
    return this.req(`/api/logs/sessions/${encodeURIComponent(sessionId)}/pin`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pinned }),
    });
  }

  getLogSummary(session = "latest", refresh = false): Promise<{ ok: boolean } & LogDiagnosisAnalysis> {
    return this.req(`/api/logs/summary?session=${encodeURIComponent(session)}&refresh=${refresh ? "true" : "false"}`);
  }

  getLogDiagnosis(
    session = "latest",
    refresh = false,
  ): Promise<{ ok: boolean; session_id: string; analysis: LogDiagnosisAnalysis; markdown: string }> {
    return this.req(`/api/logs/diagnosis?session=${encodeURIComponent(session)}&refresh=${refresh ? "true" : "false"}`);
  }

  queryLogEvents(params: {
    session?: string;
    subsystem?: string;
    level?: string;
    trace_id?: string;
    run_id?: string;
    reason_code?: string;
    q?: string;
    include_normal_428?: boolean;
    limit?: number;
    offset?: number;
  }): Promise<{ ok: boolean; session_id: string; total: number; corrupted_lines: number; events: LogEventRecord[] }> {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") qs.set(k, String(v));
    });
    return this.req(`/api/logs/events?${qs.toString()}`);
  }

  queryLogOperations(params: {
    session?: string;
    status?: string;
    subsystem?: string;
    q?: string;
    failed_only?: boolean;
    limit?: number;
    offset?: number;
  }): Promise<{ ok: boolean; session_id: string; legacy_synthesized?: boolean; total: number; operations: LogOperationRecord[] }> {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") qs.set(k, String(v));
    });
    return this.req(`/api/logs/operations?${qs.toString()}`);
  }

  traceLogOperation(
    traceId: string,
    session = "latest",
  ): Promise<{
    ok: boolean;
    session_id: string;
    query_id: string;
    operations: LogOperationRecord[];
    events: LogEventRecord[];
    incidents: LogIncidentSummary[];
  }> {
    return this.req(`/api/logs/trace/${encodeURIComponent(traceId)}?session=${encodeURIComponent(session)}`);
  }

  listLogIncidents(session = "latest"): Promise<{ ok: boolean; session_id: string; incidents: LogIncidentSummary[] }> {
    return this.req(`/api/logs/incidents?session=${encodeURIComponent(session)}`);
  }

  getLogIncidentDetail(incidentId: string, session = "latest", maxPoints = 420): Promise<LogIncidentDetailResponse> {
    return this.req(
      `/api/logs/incidents/${encodeURIComponent(incidentId)}?session=${encodeURIComponent(session)}&max_points=${encodeURIComponent(String(maxPoints))}`,
    );
  }

  logExportUrl(session = "latest", includeMcap = false): string {
    return `${this.baseUrl}/api/logs/export?session=${encodeURIComponent(session)}&include_mcap=${includeMcap ? "true" : "false"}`;
  }

  logArtifactUrl(session: string, artifactId: string): string {
    return `${this.baseUrl}/api/logs/artifact?session=${encodeURIComponent(session)}&artifact_id=${encodeURIComponent(artifactId)}`;
  }

  getPairingQR(ip?: string, target?: "mobile" | "apk"): Promise<PairingQRInfo> {
    const params = new URLSearchParams();
    if (ip) params.set("ip", ip);
    if (target) params.set("target", target);
    const qs = params.toString();
    return this.req(`/api/pairing/qr${qs ? `?${qs}` : ""}`);
  }

  verifyPairing(token: string, clientId: string, deviceName = "Mobile Companion"): Promise<{
    ok: boolean;
    client_id: string;
    profile_id: string;
    mobile: MobileWatchdogStatus;
  }> {
    return this.req("/api/pairing/verify", {
      method: "POST",
      body: JSON.stringify({ token, client_id: clientId, device_name: deviceName }),
    });
  }

  getVoiceStatus(): Promise<VoiceStatusSnapshot> {
    return this.req("/api/voice/status");
  }

  toggleVoice(payload: { enabled?: boolean; tts_enabled?: boolean }): Promise<{ ok: boolean; voice: VoiceStatusSnapshot }> {
    return this.req("/api/voice/toggle", { method: "POST", body: JSON.stringify(payload) });
  }

  sendVoiceUtterance(payload: {
    text?: string;
    audio_b64?: string;
    sample_rate_hz?: number;
    source?: "mobile_mic" | "desktop_web_mic" | "usb_uac_mic" | "usb_serial_module";
    execution_mode?: ExecutionMode;
  }): Promise<VoiceProcessResult> {
    return this.req("/api/voice/utterance", { method: "POST", body: JSON.stringify(payload) });
  }

  yahboomBroadcast(broadcast: string | number = "init_done"): Promise<{
    ok: boolean;
    broadcast_id: number;
    broadcast_hex: string;
    text: string;
    frame_hex: string;
    sent_to_hardware: boolean;
    port: string;
  }> {
    return this.req("/api/voice/yahboom/broadcast", { method: "POST", body: JSON.stringify({ broadcast }) });
  }

  mobileHeartbeat(payload: {
    client_id: string;
    device_name?: string;
    armed: boolean;
    screen_locked?: boolean;
    page_hidden?: boolean;
    rtt_ms?: number;
    battery_pct?: number | null;
  }): Promise<{ ok: boolean; watchdog: MobileWatchdogStatus }> {
    return this.req("/api/mobile/heartbeat", { method: "POST", body: JSON.stringify(payload) });
  }

  mobileAnnotate(payload: {
    outcome: "success" | "failure" | "intervention" | "note";
    note?: string;
    tags?: string[];
    source?: string;
  }): Promise<{ ok: boolean; companion: CompanionSnapshot }> {
    return this.req("/api/mobile/companion/annotate", { method: "POST", body: JSON.stringify(payload) });
  }

  mobileCaptureCalib(
    label = "handeye_pose",
    camId = "wrist_rgbd",
    mode: HandEyeMode = "eye_in_hand"
  ): Promise<{
    ok: boolean;
    marker_detected?: boolean;
    sample?: {
      sample_idx: number;
      cam_id: string;
      mode: HandEyeMode;
      marker_detected?: boolean;
      marker_id?: number | null;
      depth_refined?: boolean;
    };
    companion: CompanionSnapshot;
  }> {
    return this.req("/api/mobile/companion/calib_sample", {
      method: "POST",
      body: JSON.stringify({ label, cam_id: camId, mode }),
    });
  }

  mobileTeleop6D(payload: {
    client_id: string;
    delta_xyz_m: [number, number, number];
    delta_rpy_rad?: [number, number, number];
    execution_mode?: ExecutionMode;
  }): Promise<Record<string, unknown>> {
    return this.req("/api/mobile/teleop_6d", { method: "POST", body: JSON.stringify(payload) });
  }

  getMLOpsSummary(): Promise<MLOpsSummary> {
    return this.req("/api/mlops/summary");
  }

  synthesizeCanonicalDemo(taskName = "pick_blue_cup", numSteps = 36): Promise<{ ok: boolean; summary: MLOpsSummary }> {
    return this.req("/api/mlops/canonical/demo", {
      method: "POST",
      body: JSON.stringify({ task_name: taskName, num_steps: numSteps }),
    });
  }

  ingestMcapToCanonical(fileId: string, taskName = "teleop_demo"): Promise<{ ok: boolean; summary: MLOpsSummary }> {
    return this.req("/api/mlops/canonical/ingest", {
      method: "POST",
      body: JSON.stringify({ file_id: fileId, task_name: taskName }),
    });
  }

  exportLeRobot(payload: {
    version: string;
    tactile_mode: "full_matrix" | "summary_vector" | "omit";
    demogen_factor?: number;
    dataset_name?: string;
  }): Promise<{ ok: boolean; report: LeRobotExportReport; summary: MLOpsSummary }> {
    return this.req("/api/mlops/export", { method: "POST", body: JSON.stringify(payload) });
  }

  startBCTraining(payload: {
    policy_arch: string;
    lerobot_version: string;
    dataset_dir?: string;
    total_epochs?: number;
    synchronous?: boolean;
  }): Promise<{ ok: boolean; summary: MLOpsSummary }> {
    return this.req("/api/mlops/train/start", { method: "POST", body: JSON.stringify(payload) });
  }

  getRLSummary(): Promise<RLSummary> {
    return this.req("/api/rl/summary");
  }

  startRLTraining(payload: {
    task_name?: string;
    engine: "sim2real_ppo_sac" | "hil_serl_online" | "bc_to_rl_finetune";
    action_mode: "residual_osc" | "delta_tcp" | "residual_over_bc" | "delta_q";
    total_iterations?: number;
    warmstart_bc_id?: string;
    synchronous?: boolean;
  }): Promise<{ ok: boolean; summary: RLSummary }> {
    return this.req("/api/rl/train/start", { method: "POST", body: JSON.stringify(payload) });
  }

  runRLGauntlet(checkpointId: string, episodesPerTier = 8): Promise<{ ok: boolean; report: GauntletReport; summary: RLSummary }> {
    return this.req("/api/rl/gauntlet/run", {
      method: "POST",
      body: JSON.stringify({ checkpoint_id: checkpointId, episodes_per_tier: episodesPerTier }),
    });
  }

  registerRLPolicyPlugin(checkpointId: string): Promise<{ ok: boolean; plugin_id: string; summary: RLSummary }> {
    return this.req(`/api/rl/checkpoints/${encodeURIComponent(checkpointId)}/register_plugin`, {
      method: "POST",
      body: JSON.stringify({ allow_uncertified: false }),
    });
  }

  listWorkers(): Promise<{ ok: boolean; total: number; installed_count: number; manifest_ready_count: number; workers: WorkerSpecItem[] }> {
    return this.req("/api/workers/list");
  }

  listTeleopDevices(): Promise<{ ok: boolean; devices: TeleopDeviceItem[] }> {
    return this.req("/api/teleop/devices");
  }

  armTeleopDevice(payload: { device_id: string; arm: boolean; leader_q_rad?: number[] }): Promise<{
    ok: boolean;
    armed: boolean;
    summary: string;
    devices: TeleopDeviceItem[];
  }> {
    return this.req("/api/teleop/arm", { method: "POST", body: JSON.stringify(payload) });
  }

  previewWrist(payload: Parameters<ReBotClient["assembleUrdf"]>[0]): Promise<{wrist: WristSummary | null}> {
    return this.req("/api/urdf/wrist_preview", {method: "POST", body: JSON.stringify(payload)});
  }

  getUrdfComponents(): Promise<{
    ok: boolean;
    active_profile_id: string;
    wrist: WristSummary | null;
    mount_models: {id: string; drivers: string[]; angle: number; origin_mm: number[]; source: string; volume_cm3: number}[];
    assembly: { camera_model: string | null; camera_mass_kg: number | null; mount_mass_kg: number | null;
      end_effector: string; wrist_mount: string; tactile_pads: string | null;
      v13_finger_mass_kg: number; wrist_mass_kg: number | null;
      wrist_xyz_m: number[] | null; wrist_rpy_rad: number[] | null; custom_attachments?: CustomCadAttachment[] };
    calibration_status: CalibrationFreshness;
    combinations: import("./types").HardwareCombination[];
    payload: {mass_kg:number;com_m:number[]};
    gripper_capabilities?: import("./types").GripperCapabilities;
    components: UrdfComponentSpec[];
    camera_models: {driver: string; label: string; mount: string; mass_g: number}[];
    assembly_hash: string;
  }> {
    return this.req("/api/urdf/components");
  }

  assembleUrdf(payload: {
    end_effector?: string;
    wrist_mount?: string;
    camera_model?: string;
    camera_mass_kg?: number | null;
    mount_mass_kg?: number | null;
    wrist_mass_kg?: number | null;
    v13_finger_mass_kg?: number;
    wrist_xyz_m?: number[] | null;
    wrist_rpy_rad?: number[] | null;
    tactile_pads?: string;
    custom_attachments?: CustomCadAttachment[];
  }): Promise<{
    ok: boolean;
    changed_fields: string[];
    profile_persisted: boolean;
    assembly: Awaited<ReturnType<ReBotClient["getUrdfComponents"]>>["assembly"];
    assembly_hash: string;
    urdf_path: string;
    mjcf_path: string;
    parity: {
      passed: boolean;
      max_fk_pos_err_m: number;
      max_fk_rot_err_rad: number;
      max_gravity_err_nm: number;
      max_inertia_err_kg_m2?: number;
      configs_tested: number;
    };
    recommended_calibrations: string[];
    calibration_status: CalibrationFreshness;
  }> {
    return this.req("/api/urdf/assemble", { method: "POST", body: JSON.stringify(payload) });
  }

  scanUsbCameras(): Promise<CameraHardwareScanResult> {
    return this.req("/api/hardware/cameras/scan");
  }

  assignUsbCameras(payload: {
    wrist: string;
    front: string;
    side: string;
  }): Promise<{
    ok: boolean;
    changed_slots: string[];
    detected: DetectedUsbCameraItem[];
    assignments: Record<"wrist" | "front" | "side", CameraSlotAssignment>;
    cameras: Array<Record<string, unknown>>;
    active_camera_ids?: string[];
    awaiting_manual_slots?: Array<"front" | "side">;
    rebind?: { ok?: boolean; active_cameras?: string[]; opened?: string[]; errors?: Record<string, string> };
    calibration_status: CalibrationFreshness;
    snapshot_path: string;
    profile_persisted: boolean;
  }> {
    return this.req("/api/hardware/cameras/assign", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  // ── Native MotorBridge Studio Diagnostics, Calibration & Registers ─────
  previewWallStart(): Promise<{
    signature: string; clearance_mm: number; limiting_link: string; margin_mm: number;
    measured_margin: boolean; wall_clear: boolean; collision: string;
    q_act_deg?: number[]; folded_start_hint?: boolean;
    wall_limit_mm?: number; brake_probe_clearance_ok?: boolean;
    brake_probe_direction?: number; brake_probe_hint?: string;
  }> {
    return this.req("/api/motors/right_wall/preview", { method: "POST" });
  }

  startWallBrakeProbe(): Promise<WallBrakeProbeStatus> {
    return this.req("/api/motors/right_wall/brake_probe/start", { method: "POST" });
  }

  getWallBrakeProbeStatus(): Promise<WallBrakeProbeStatus> {
    return this.req("/api/motors/right_wall/brake_probe/status");
  }

  stopWallBrakeProbe(): Promise<WallBrakeProbeStatus> {
    return this.req("/api/motors/right_wall/brake_probe/stop", { method: "POST" });
  }

  submitWallAcceptance(record: {
    signature: string; minus_y_confirmed: boolean; envelope_confirmed: boolean; loaded_stop_verified: boolean;
    margin_m: number; latency_s: number; min_decel_rad_s2: number;
  }): Promise<{ok: boolean; signature: string}> {
    return this.req("/api/motors/right_wall/acceptance", { method: "POST", body: JSON.stringify(record) });
  }

  bringupCan(confirm_reconfigure = false): Promise<{ ok: boolean; message: string }> {
    return this.req("/api/motors/can/bringup", { method: "POST", body: JSON.stringify({ confirm_reconfigure }) });
  }

  setCanAuto(enabled: boolean): Promise<{ ok: boolean; enabled: boolean }> {
    return this.req("/api/motors/can/auto", { method: "POST", body: JSON.stringify({ enabled }) });
  }

  getMotorStudioStatus(): Promise<MotorStudioStatus> {
    return this.req("/api/motors/status");
  }

  getMotorStudioCatalog(): Promise<MotorStudioCatalog> {
    return this.req("/api/motors/catalog");
  }

  scanMotorBus(payload: {
    channel?: string;
    transport?: string;
    vendor?: string;
    model?: string;
    start_id?: number;
    end_id?: number;
    host_ids?: number[];
    timeout_ms?: number;
    use_simulated_if_down?: boolean;
  }): Promise<{
    ok: boolean;
    source: string;
    channel: string;
    can_up: boolean;
    detected_count: number;
    motors: MotorCardInfo[];
    hint: string;
  }> {
    return this.req("/api/motors/scan", { method: "POST", body: JSON.stringify(payload) });
  }

  addManualMotorCard(payload: {
    vendor: string;
    model: string;
    motor_id: number;
    master_id: number;
  }): Promise<{ ok: boolean; motor: MotorCardInfo; motors: MotorCardInfo[] }> {
    return this.req("/api/motors/manual", { method: "POST", body: JSON.stringify(payload) });
  }

  runMotorSelfCheck(channel = "can0"): Promise<{
    ok: boolean;
    source: string;
    summary: Record<string, number>;
    items: Array<{ name: string; status: string; detail: string; hint: string }>;
  }> {
    return this.req(`/api/motors/self_check?channel=${encodeURIComponent(channel)}`, { method: "POST" });
  }

  zeroMotors(payload: {
    motor_ids: number[];
    vendor?: string;
    channel?: string;
    master_id?: number;
    confirm_safe_pose: boolean;
  }): Promise<{
    ok: boolean;
    source: string;
    zeroed_ids: number[];
    results: Array<{ motor_id: number; ok: boolean; pos_after_rad: number; source: string }>;
    motors: MotorCardInfo[];
  }> {
    return this.req("/api/motors/zero", { method: "POST", body: JSON.stringify(payload) });
  }

  setMotorCanId(payload: {
    vendor?: string;
    channel?: string;
    old_id: number;
    new_id: number;
    master_id?: number;
    new_master_id?: number;
    confirm_high_risk: boolean;
  }): Promise<{
    ok: boolean;
    verified: boolean;
    source: string;
    old_id: number;
    new_id: number;
    master_id: number;
    motors: MotorCardInfo[];
  }> {
    return this.req("/api/motors/set_id", { method: "POST", body: JSON.stringify(payload) });
  }

  motorAction(payload: {
    action: "ping" | "refresh" | "fault_report" | "clear_fault" | "store_params" | "ensure_mode" | "enable" | "disable" | "stop" | "move";
    vendor?: string;
    channel?: string;
    motor_id: number;
    master_id?: number;
    mode?: string;
    target_pos?: number;
    target_vel?: number;
    kp?: number;
    kd?: number;
    tau?: number;
  }): Promise<{ ok: boolean; action: string; source: string; motor: MotorCardInfo }> {
    return this.req("/api/motors/action", { method: "POST", body: JSON.stringify(payload) });
  }

  readMotorParam(payload: {
    vendor?: string;
    channel?: string;
    motor_id: number;
    master_id?: number;
    param_addr: number;
    data_type?: string;
  }): Promise<{
    ok: boolean;
    source: string;
    motor_id: number;
    param_addr: number;
    param_hex: string;
    data_type: string;
    value: number;
  }> {
    return this.req("/api/motors/param/read", { method: "POST", body: JSON.stringify(payload) });
  }

  writeMotorParam(payload: {
    vendor?: string;
    channel?: string;
    motor_id: number;
    master_id?: number;
    param_addr: number;
    data_type?: string;
    value: number;
    store?: boolean;
    confirm_high_risk: boolean;
  }): Promise<{
    ok: boolean;
    source: string;
    motor_id: number;
    param_addr: number;
    value: number;
    stored: boolean;
  }> {
    return this.req("/api/motors/param/write", { method: "POST", body: JSON.stringify(payload) });
  }

  exportMotorParamsTsv(): Promise<{ ok: boolean; filename: string; tsv: string }> {
    return this.req("/api/motors/params/export_tsv");
  }

  importMotorParamsTsv(payload: {
    tsv_text: string;
    channel?: string;
    confirm_high_risk: boolean;
  }): Promise<{
    ok: boolean;
    updated_count: number;
    skipped_count: number;
    changes: Array<{ motor_id: number; param: string; old: unknown; new: unknown }>;
  }> {
    return this.req("/api/motors/params/import_tsv", { method: "POST", body: JSON.stringify(payload) });
  }

  writeDefaultMotorParams(payload: {
    channel?: string;
    confirm_high_risk: boolean;
  }): Promise<{
    ok: boolean;
    updated_count: number;
    skipped_count: number;
  }> {
    return this.req("/api/motors/params/write_defaults", { method: "POST", body: JSON.stringify(payload) });
  }

  getCalibrationStatus(): Promise<{
    wrist: WristSummary | null;
    assembly_hash: string;
    v13_levels?: Record<string, {raw: number[]; effective: number[]; touch: number; limited: boolean}> | null;
    tactile_step?: string;
    ok: boolean;
    profile_id: string;
    backend?: string;
    mock_sensors?: boolean;
    calibration_status: CalibrationFreshness;
    handeye_samples: number;
    handeye_samples_by_mode?: { eye_in_hand: number; eye_to_hand: number };
    handeye_samples_by_cam?: Record<string, number>;
    aruco_detected_by_cam?: Record<string, number>;
    handeye_calibrations?: Record<string, HandEyeCalibSummary>;
    camera_options?: Record<HandEyeMode, Array<{ cam_id: string; label: string }>>;
  }> {
    return this.req("/api/calib/status");
  }

  clearHandEyeSamples(
    mode?: HandEyeMode,
    camId?: string
  ): Promise<{
    ok: boolean;
    removed: number;
    handeye_samples: number;
    handeye_samples_by_mode?: { eye_in_hand: number; eye_to_hand: number };
    handeye_samples_by_cam?: Record<string, number>;
  }> {
    return this.req("/api/calib/handeye/clear", {
      method: "POST",
      body: JSON.stringify({ mode: mode ?? null, cam_id: camId ?? null }),
    });
  }

  calibrateTactile(step = "tare", prepareOpen = false): Promise<{
    next_step: string;
    profile_persisted: boolean;
    ok: boolean;
    noise_floor_adc: number;
    tiers: Record<string, Record<string, number>>;
    snapshot_path: string;
    calibration_status: CalibrationFreshness;
  }> {
    return this.req(`/api/calib/tactile?step=${encodeURIComponent(step)}&prepare_open=${prepareOpen}`, { method: "POST" });
  }

  getGravityPlanStatus(): Promise<{
    version: string;
    signature: string;
    presets: Record<string, boolean>;
    real: boolean;
    active_reports?: Record<string, {
      report_digest: string;
      num_poses: number;
      rank: number;
      condition: number;
      visits: number;
      probes: number;
      min_clearance_mm: number;
      min_prediction_mm: number;
      steps_total: number;
      next_step: number;
      next_label: string;
      complete: boolean;
      spot_steps?: Array<{ index: number; label: string; clearance_mm?: number }>;
    }>;
  }> {
    return this.req("/api/calib/gravity_plan/status");
  }

  previewGravityPlan(num_poses: 20 | 40 | 80): Promise<{
    report_digest: string; signature: string; num_poses: number; version: string;
    rank: number; condition: number; visits: number; probes: number;
    min_clearance_mm?: number; min_prediction_mm?: number; shadow_pushed?: boolean;
    spot_steps?: Array<{ index: number; label: string; clearance_mm?: number }>;
    home_rad: number[]; motion: Record<string, unknown>; steps_total: number; first_label: string;
  }> {
    return this.req("/api/calib/gravity_plan/preview", { method: "POST", body: JSON.stringify({ num_poses }) });
  }

  gravityPlanStep(payload: { num_poses: number; report_digest: string; step_index: number }): Promise<{
    ok: boolean; next_step: number; steps_total: number; complete: boolean; next_label: string;
  }> {
    return this.req("/api/calib/gravity_plan/step", { method: "POST", body: JSON.stringify(payload) });
  }

  cancelGravityPlan(payload: { num_poses: number; report_digest: string }): Promise<{ ok: boolean }> {
    return this.req("/api/calib/gravity_plan/cancel", { method: "POST", body: JSON.stringify(payload) });
  }

  acceptGravityPlan(payload: {
    num_poses: number; report_digest: string;
    boundary_verified: boolean; feedback_verified: boolean; hover_verified?: boolean;
  }): Promise<{ ok: boolean }> {
    return this.req("/api/calib/gravity_plan/acceptance", { method: "POST", body: JSON.stringify(payload) });
  }

  calibrateGravity(): Promise<{
    ok: boolean;
    gravity_scale: number[];
    torque_bias_nm: number[];
    coulomb_nm: number[];
    viscous_nms_rad: number[];
    residual_rmse_nm: number;
    snapshot_path: string;
    calibration_status: CalibrationFreshness;
  }> {
    return this.req("/api/calib/gravity", { method: "POST" });
  }

  solveHandEye(payload?: {
    mode?: HandEyeMode;
    cam_id?: string;
    compensation_m?: [number, number, number];
    auto_sample_if_insufficient?: boolean;
    force_save?: boolean;
    marker_size_m?: number;
    aruco_dict?: string;
    exclude_sample_indices?: number[];
  }): Promise<HandEyeSolveResponse> {
    return this.req("/api/calib/handeye/solve", {
      method: "POST",
      body: JSON.stringify(payload || { mode: "eye_in_hand", auto_sample_if_insufficient: true }),
    });
  }

  getHandEyeSession(): Promise<{ ok: boolean; handeye_session: HandEyeSessionState }> {
    return this.req("/api/calib/handeye/session");
  }

  updateHandEyeSession(payload: {
    active?: boolean;
    stage?: "idle" | "confirm_camera" | "confirm_mode" | "calibrate";
    mode?: HandEyeMode;
    cam_id?: string;
    workflow_mode?: "manual" | "auto";
    marker_size_m?: number;
    aruco_dict?: string;
  }): Promise<{ ok: boolean; handeye_session: HandEyeSessionState }> {
    return this.req("/api/calib/handeye/session", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  recordHandEyeAnchor(): Promise<{ok:boolean;handeye_session:HandEyeSessionState}> {
    return this.req("/api/calib/handeye/anchor", { method:"POST" });
  }

  checkerboard(cam_id:string, action:string, square_mm:number, data?:unknown): Promise<{
    count:number;coverage:number;intrinsics?:{rms_px?:number}
  }> {
    return this.req("/api/calib/handeye/intrinsics", { method:"POST", body: JSON.stringify({cam_id,action,square_mm,data}) });
  }

  enterHandEyeDrag(): Promise<{ ok: boolean; handeye_session: HandEyeSessionState }> {
    return this.req("/api/calib/handeye/drag/enter", { method: "POST" });
  }

  exitHandEyeDrag(): Promise<{ ok: boolean; handeye_session: HandEyeSessionState }> {
    return this.req("/api/calib/handeye/drag/exit", { method: "POST" });
  }

  deleteHandEyeSample(
    sampleIdx: number,
    mode?: HandEyeMode,
    camId?: string
  ): Promise<{ ok: boolean; removed: boolean; handeye_session: HandEyeSessionState }> {
    return this.req("/api/calib/handeye/sample/delete", {
      method: "POST",
      body: JSON.stringify({ sample_idx: sampleIdx, mode: mode ?? null, cam_id: camId ?? null }),
    });
  }

  startAutoHandEye(payload?: {
    mode?: HandEyeMode;
    cam_id?: string;
    marker_size_m?: number;
    aruco_dict?: string;
    num_poses?: number;
    max_speed_rad_s?: number;
    execution_mode?: ExecutionMode;
    force_save?: boolean;
    clear_existing?: boolean;
  }): Promise<{ ok: boolean; run_id?: string; graph: HybridTaskGraphSpec; handeye_session: HandEyeSessionState }> {
    return this.req("/api/calib/handeye/auto_start", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  }

  cancelAutoHandEye(): Promise<{ ok: boolean; handeye_session: HandEyeSessionState }> {
    return this.req("/api/calib/handeye/auto_cancel", { method: "POST" });
  }

  getHandEyeRegistry(): Promise<{ ok: boolean; registry: Record<string, unknown> }> {
    return this.req("/api/calib/handeye/registry");
  }

  controlWorldWatcher(payload: { enabled?: boolean; scan_now?: boolean; clear_detections?: boolean }): Promise<{
    ok: boolean;
    world_watcher: WorldWatcherStatus;
    vision_models?: VisionModelsStatus;
  }> {
    return this.req("/api/perception/world_watcher", { method: "POST", body: JSON.stringify(payload) });
  }

  unloadVisionModels(): Promise<{
    ok: boolean;
    unloaded: string[];
    vision_models: VisionModelsStatus;
    world_watcher: WorldWatcherStatus;
    vision_grasp_session?: VisionGraspSessionState;
  }> {
    return this.req("/api/perception/models/unload", { method: "POST", body: "{}" });
  }

  closeVisionGraspSession(): Promise<{
    ok: boolean;
    vision_grasp_session: VisionGraspSessionState;
    world_watcher: WorldWatcherStatus;
  }> {
    return this.req("/api/vision_grasp/close", { method: "POST", body: "{}" });
  }

  // ── Stage B1: Kinesthetic FREE_TEACH ───────────────────────────────────
  getTeachStatus(): Promise<{ ok: boolean; free_teach: FreeTeachStatus }> {
    return this.req("/api/teach/status");
  }

  startFreeTeach(taskName = "kinesthetic_demo", fps = 20): Promise<{ ok: boolean; free_teach: FreeTeachStatus }> {
    return this.req("/api/teach/start", {
      method: "POST",
      body: JSON.stringify({ task_name: taskName, fps }),
    });
  }

  markTeachWaypoint(label = "keyframe"): Promise<{ ok: boolean; waypoint_count: number; free_teach: FreeTeachStatus }> {
    return this.req("/api/teach/waypoint", { method: "POST", body: JSON.stringify({ label }) });
  }

  stopFreeTeach(): Promise<{
    ok: boolean;
    episode?: { episode_id: string; frame_count: number; has_video?: boolean };
    waypoint_count?: number;
    video_frames?: number;
    mlops?: MLOpsSummary;
  }> {
    return this.req("/api/teach/stop", { method: "POST" });
  }

  replayTeachEpisode(payload?: {
    episode_id?: string;
    speed_scale?: number;
    execution_mode?: ExecutionMode;
  }): Promise<{ ok: boolean; episode_id?: string; waypoints_replayed?: number; dry_run?: boolean }> {
    return this.req("/api/teach/replay", {
      method: "POST",
      body: JSON.stringify(payload || { speed_scale: 1.0, execution_mode: "SIM_RUN" }),
    });
  }

  openTeachSession(payload?: {
    fps?: number;
    enable_evdev?: boolean;
  }): Promise<{ ok: boolean; free_teach: FreeTeachStatus }> {
    return this.req("/api/teach/session/open", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  }

  toggleTeachSession(source = "web_ui"): Promise<{
    ok: boolean;
    debounced?: boolean;
    transition?: string;
    free_teach: FreeTeachStatus;
  }> {
    return this.req("/api/teach/session/toggle", {
      method: "POST",
      body: JSON.stringify({ source }),
    });
  }

  toggleTeachGripper(source = "web_ui"): Promise<{
    ok: boolean;
    debounced?: boolean;
    action?: string;
    target_deg?: number;
    error?: string;
    free_teach: FreeTeachStatus;
  }> {
    return this.req("/api/teach/session/gripper", {
      method: "POST",
      body: JSON.stringify({ source }),
    });
  }

  finishTeachSession(source = "web_ui"): Promise<{
    ok: boolean;
    needs_name?: boolean;
    error?: string;
    detail?: string;
    frame_count?: number;
    duration_s?: number;
    gripper_events?: number;
    paths_dir?: string;
    free_teach: FreeTeachStatus;
  }> {
    return this.req("/api/teach/session/finish", {
      method: "POST",
      body: JSON.stringify({ source }),
    });
  }

  saveTeachPath(payload: {
    name: string;
    overwrite?: boolean;
    description?: string;
  }): Promise<{
    ok: boolean;
    error?: string;
    name?: string;
    path?: TaughtPathMeta;
    file_path?: string;
    existing?: TaughtPathMeta;
    canonical_episode_id?: string;
    canonical_warning?: string;
    mlops?: MLOpsSummary;
    free_teach: FreeTeachStatus;
  }> {
    return this.req("/api/teach/session/save", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  discardTeachSession(): Promise<{ ok: boolean; free_teach: FreeTeachStatus }> {
    return this.req("/api/teach/session/discard", { method: "POST" });
  }

  listTeachPaths(): Promise<{ ok: boolean; paths_dir: string; paths: TaughtPathMeta[] }> {
    return this.req("/api/teach/paths");
  }

  previewTeachPath(name: string, speedScale = 1.0): Promise<TeachReplayPreview> {
    return this.req(`/api/teach/paths/${encodeURIComponent(name)}/preview?speed_scale=${encodeURIComponent(String(speedScale))}`);
  }

  deleteTeachPath(name: string): Promise<{ ok: boolean; name: string; paths_dir?: string; error?: string }> {
    return this.req(`/api/teach/paths/${encodeURIComponent(name)}`, { method: "DELETE" });
  }

  renameTeachPath(
    name: string,
    payload: { new_name: string; overwrite?: boolean; description?: string }
  ): Promise<{
    ok: boolean;
    old_name?: string;
    name?: string;
    file_path?: string;
    paths_dir?: string;
    meta?: TaughtPathMeta;
    error?: string;
    detail?: string;
  }> {
    return this.req(`/api/teach/paths/${encodeURIComponent(name)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    });
  }

  cancelTeachApproval(cardId: string): Promise<{ ok: boolean }> {
    return this.req(`/api/teach/approvals/${encodeURIComponent(cardId)}/cancel`, { method: "POST" });
  }

  replayTeachPath(payload: {
    card_id?: string;
    revision?: string;
    name: string;
    speed_scale?: number;
    execution_mode?: ExecutionMode;
    background?: boolean;
  }): Promise<{
    ok: boolean;
    started?: boolean;
    name?: string;
    waypoints_replayed?: number;
    dry_run?: boolean;
    error?: string;
    detail?: string;
    free_teach?: FreeTeachStatus;
  }> {
    return this.req("/api/teach/paths/replay", {
      method: "POST",
      body: JSON.stringify({ background: true, ...payload }),
    });
  }

  toggleTeachReplayPause(source = "web_ui"): Promise<{
    ok: boolean;
    paused?: boolean;
    debounced?: boolean;
    free_teach: FreeTeachStatus;
  }> {
    return this.req("/api/teach/replay/toggle_pause", {
      method: "POST",
      body: JSON.stringify({ source }),
    });
  }

  stopTeachReplay(source = "web_ui"): Promise<{
    ok: boolean;
    stopped?: boolean;
    free_teach: FreeTeachStatus;
  }> {
    return this.req("/api/teach/replay/stop", {
      method: "POST",
      body: JSON.stringify({ source }),
    });
  }

  // ── Stage B2 & C1: Physical Teleop Hardware & Worker Provisioner ───────
  probeTeleopHardware(): Promise<{ ok: boolean; hardware: TeleopHardwareProbe }> {
    return this.req("/api/teleop/hardware");
  }

  startTeleopStream(deviceId: string, serialPort = ""): Promise<{ ok: boolean; hardware: TeleopHardwareProbe }> {
    return this.req("/api/teleop/stream/start", {
      method: "POST",
      body: JSON.stringify({ device_id: deviceId, serial_port: serialPort }),
    });
  }

  stopTeleopStream(): Promise<{ ok: boolean; hardware: TeleopHardwareProbe }> {
    return this.req("/api/teleop/stream/stop", { method: "POST" });
  }

  // ── Stage B3: palm_follow_v14 (Visual Servo) & mujoco_teleop_v15 (3D Twin) ──
  startPalmFollowV14(payload?: {
    force_tier?: string;
    force_control_mode?: "tiered" | "stepless";
    cam_id?: string;
    distance_m?: number;
    enable_gripper?: boolean;
    move_to_home?: boolean;
    virtual_preview?: boolean;
    udp_sync?: boolean;
    start_following?: boolean;
  }): Promise<{ ok: boolean; summary?: string; error?: string; palm_follow: PalmFollowV14Status }> {
    return this.req("/api/palm_follow/start", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  }

  // ── Conversational / Interactive HOME, Gripper & Hand-Eye Calibration ──
  getHomeCalibStatus(): Promise<{
    ok: boolean;
    home_joints_rad: number[];
    home_joints_deg: number[];
    current_q_rad: number[];
    current_q_deg: number[];
    free_teach_active: boolean;
    motors_enabled: boolean;
    estop_latched: boolean;
    profile_path: string;
  }> {
    return this.req("/api/calib/home");
  }

  saveHomePose(payload?: { q_rad?: number[]; use_current?: boolean }): Promise<{
    ok: boolean;
    home_joints_rad: number[];
    home_joints_deg: number[];
    profile_persisted: boolean;
    snapshot_path?: string;
  }> {
    return this.req("/api/calib/home/save", {
      method: "POST",
      body: JSON.stringify(payload || { use_current: true }),
    });
  }

  moveToSavedHome(speedDegS = 25.0): Promise<{
    ok: boolean;
    home_joints_deg: number[];
  }> {
    return this.req("/api/calib/home/move", {
      method: "POST",
      body: JSON.stringify({ speed_deg_s: speedDegS }),
    });
  }

  getGripperCalibStatus(): Promise<{
    ok: boolean;
    closed_deg: number;
    open_deg: number;
    draft_closed_deg: number | null;
    draft_open_deg: number | null;
    current_gripper_deg: number;
    total_force_adc: number;
    free_teach_active: boolean;
    gripper_stale: boolean;
  }> {
    return this.req("/api/calib/gripper");
  }

  jogGripperCalib(payload: { delta_deg?: number; target_deg?: number }): Promise<{
    ok: boolean;
    closed_deg: number;
    open_deg: number;
    draft_closed_deg: number | null;
    draft_open_deg: number | null;
    current_gripper_deg: number;
    total_force_adc: number;
    target_deg: number;
    arrived?: boolean;
    contact_stopped?: boolean;
    mechanical_stop?: boolean;
    note?: string;
  }> {
    return this.req("/api/calib/gripper/jog", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  markGripperLimit(
    which: "closed" | "open",
    angleDeg?: number
  ): Promise<{
    ok: boolean;
    closed_deg: number;
    open_deg: number;
    draft_closed_deg: number | null;
    draft_open_deg: number | null;
    current_gripper_deg: number;
  }> {
    return this.req("/api/calib/gripper/mark", {
      method: "POST",
      body: JSON.stringify({ which, angle_deg: angleDeg ?? null }),
    });
  }

  saveGripperRange(payload?: { closed_deg?: number; open_deg?: number; confirm_current?: boolean }): Promise<{
    ok: boolean;
    closed_deg: number;
    open_deg: number;
    changed?: boolean;
    right_wall_verified?: boolean;
    right_wall_reason?: string;
    current_gripper_deg?: number;
    profile_persisted: boolean;
    calibration_status: CalibrationFreshness;
  }> {
    return this.req("/api/calib/gripper/save", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  }

  getGravityCompTestStatus(): Promise<GravityCompTestStatus> {
    return this.req("/api/calib/gravity_comp/status");
  }

  enterGravityCompTest(): Promise<GravityCompTestStatus> {
    return this.req("/api/calib/gravity_comp/enter", { method: "POST" });
  }

  exitGravityCompTest(): Promise<GravityCompTestStatus> {
    return this.req("/api/calib/gravity_comp/exit", { method: "POST" });
  }

  tuneGravityScale(
    jointIndex: number,
    payload: { delta?: number; value?: number }
  ): Promise<GravityCompTestStatus & { applied_to_rt?: boolean; tuned_joint?: string; tuned_value?: number }> {
    return this.req("/api/calib/gravity_comp/tune", {
      method: "POST",
      body: JSON.stringify({ joint_index: jointIndex, ...payload }),
    });
  }

  saveGravityScale(): Promise<GravityCompTestStatus & { profile_persisted?: boolean; snapshot_path?: string }> {
    return this.req("/api/calib/gravity_comp/save", { method: "POST" });
  }

  resetGravityScale(): Promise<GravityCompTestStatus> {
    return this.req("/api/calib/gravity_comp/reset", { method: "POST" });
  }

  getDynamicsStatus(): Promise<GravityCompTestStatus & {
    ok?: boolean;
    stage1_ready?: boolean;
    right_wall_accepted?: boolean;
    right_wall_reason?: string;
    motors_enabled?: boolean;
    estop_latched?: boolean;
    m6_fault_latched?: boolean;
    preflight_valid?: boolean;
    half_speed_passed?: boolean;
    invalidation_reason?: string;
    recommended_step?: 0 | 1 | 2 | 3 | 4;
    candidate?: {
      ready: boolean;
      reason?: string;
      already_applied?: boolean;
      timestamp_utc?: string;
      compiled_hash?: string;
      two_stage?: boolean;
      gravity_lock_mode?: string;
      val_rmse_nm?: number | null;
      val_r2?: number | null;
      cond_norm?: number | null;
      rank?: number | null;
      n_params?: number | null;
      spd_n_spd?: number | null;
      spd_n_poses?: number | null;
      all_spd?: boolean;
      fc_nm?: number[];
      fv_nms_rad?: number[];
      coulomb_v0_rad_s?: number;
      yaml_path?: string;
      dynamic_npz_path?: string;
    } | null;
  }> {
    return this.req("/api/calibration/dynamics/status");
  }

  promoteDynamicsCandidate(payload?: {
    enable_traj_dyn_ff?: boolean;
    persist?: boolean;
  }): Promise<GravityCompTestStatus & {
    applied_to_rt?: boolean;
    profile_persisted?: boolean;
    promoted_timestamp_utc?: string;
    stage1_ready?: boolean;
    right_wall_accepted?: boolean;
    right_wall_reason?: string;
    motors_enabled?: boolean;
    estop_latched?: boolean;
    m6_fault_latched?: boolean;
    preflight_valid?: boolean;
    half_speed_passed?: boolean;
    invalidation_reason?: string;
    recommended_step?: 0 | 1 | 2 | 3 | 4;
    candidate?: Record<string, unknown> | null;
  }> {
    return this.req("/api/calibration/dynamics/promote_candidate", {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    });
  }

  updateDynamicsRuntime(payload: {
    dynamics_identified_enable?: boolean;
    free_teach_fric_assist_scale?: number;
    free_teach_fric_v0_rad_s?: number;
    traj_dyn_ff_enable?: boolean;
    traj_dyn_ff_scale?: number;
    traj_fric_ff_scale?: number;
    persist?: boolean;
  }): Promise<GravityCompTestStatus & { applied_to_rt?: boolean; profile_persisted?: boolean }> {
    return this.req("/api/calibration/dynamics/runtime", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  importDynamicsNpz(payload: {
    npz_path: string;
    force_override?: boolean;
    enable_identified_inertias?: boolean;
    persist?: boolean;
  }): Promise<{
    ok: boolean;
    accepted: boolean;
    requires_force_override?: boolean;
    payload_mismatch_warning?: boolean;
    warning_message?: string;
    max_gravity_diff_nm?: number;
    kind?: string;
    applied_to_rt?: boolean;
    profile_persisted?: boolean;
    gravity_comp_test?: GravityCompTestStatus;
  }> {
    return this.req("/api/calibration/dynamics/import_npz", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  exportDynamicsNpz(): Promise<{ ok: boolean; static_npz_path?: string; dynamic_npz_path?: string }> {
    return this.req("/api/calibration/dynamics/export_npz");
  }

  captureHandEyeSample(payload?: {
    cam_id?: string;
    mode?: HandEyeMode;
    label?: string;
    marker_size_m?: number;
    aruco_dict?: string;
  }): Promise<{
    ok: boolean;
    marker_detected: boolean;
    sample: Record<string, unknown>;
    companion: {
      calib_sample_count: number;
      calib_sample_counts_by_cam?: Record<string, number>;
      aruco_detected_counts_by_cam?: Record<string, number>;
    };
    handeye_session?: HandEyeSessionState;
  }> {
    return this.req("/api/mobile/companion/calib_sample", {
      method: "POST",
      body: JSON.stringify({
        cam_id: payload?.cam_id ?? "wrist_rgbd",
        mode: payload?.mode ?? "eye_in_hand",
        label: payload?.label ?? "agent_wizard_pose",
        marker_size_m: payload?.marker_size_m ?? 0.05,
        aruco_dict: payload?.aruco_dict ?? "DICT_4X4_50",
      }),
    });
  }

  setPalmSpeed(level: NonNullable<PalmFollowV14Status["speed_level"]>): Promise<{ok:boolean; palm_follow:PalmFollowV14Status}> {
    return this.req("/api/palm_follow/speed", {method:"POST", body:JSON.stringify({level})});
  }

  setPalmOptions(payload: { enable_gripper?: boolean; distance_m?: number; gripper_speed_level?: "slow" | "medium" | "fast" }): Promise<{ ok: boolean; palm_follow: PalmFollowV14Status }> {
    return this.req("/api/palm_follow/options", { method: "POST", body: JSON.stringify(payload) });
  }

  stopPalmFollowV14(): Promise<{ ok: boolean; palm_follow: PalmFollowV14Status }> {
    return this.req("/api/palm_follow/stop", { method: "POST" });
  }

  togglePalmFollowV14(following: boolean): Promise<{ ok: boolean; following: boolean; palm_follow: PalmFollowV14Status }> {
    return this.req("/api/palm_follow/toggle", {
      method: "POST",
      body: JSON.stringify({ following }),
    });
  }

  private twinToken = "";
  private twinSeq = 0;
  private twinPulseSeq = 0;
  private twinGeneration = 0;
  private twinOwnerListeners = new Set<() => void>();
  private twinReleaseListeners = new Set<(err?: unknown) => void>();
  private twinQueueRunning = false;
  private twinPendingPreview: {
    payload: Parameters<ReBotClient["sendTwinTeleopCommand"]>[0];
    live: boolean;
    resolve: (v: {ok:boolean; session?:string; error?:string; twin_teleop?:DigitalTwinTeleopV15Status}) => void;
    reject: (e: unknown) => void;
  } | null = null;
  private pulseInFlight: ReturnType<ReBotClient["_execTwinOperator"]> | null = null;
  private twinQueue: Array<{
    action: "sync" | "preview" | "start" | "run" | "arm_live" | "pulse" | "release" | "leave" | "home";
    payload: Parameters<ReBotClient["sendTwinTeleopCommand"]>[0];
    live: boolean;
    resolve: (v: {ok:boolean; session?:string; error?:string; twin_teleop?:DigitalTwinTeleopV15Status}) => void;
    reject: (e: unknown) => void;
  }> = [];
  get twinOwner() { return Boolean(this.twinToken); }
  onTwinOwnerChange(fn: () => void): () => void {
    this.twinOwnerListeners.add(fn);
    return () => { this.twinOwnerListeners.delete(fn); };
  }
  onTwinForceRelease(fn: (err?: unknown) => void): () => void {
    this.twinReleaseListeners.add(fn);
    return () => { this.twinReleaseListeners.delete(fn); };
  }
  notifyTwinForceRelease(err?: unknown) {
    this.twinReleaseListeners.forEach((fn) => { try { fn(err); } catch { /* ignore */ } });
  }
  clearTwinSession() {
    if (!this.twinToken) return;
    this.twinToken = "";
    ++this.twinGeneration;
    this.twinPendingPreview?.reject(new Error("孪生会话已清除"));
    this.twinPendingPreview = null;
    this.pulseInFlight = null;
    this.twinQueue.splice(0).forEach((item) => item.reject(new Error("孪生会话已清除")));
    this.twinOwnerListeners.forEach((fn) => { try { fn(); } catch { /* ignore */ } });
  }

  private _emitTwinOwnerChange() {
    this.twinOwnerListeners.forEach((fn) => { try { fn(); } catch { /* ignore */ } });
  }

  private async _execTwinOperator(
    action: "sync" | "preview" | "start" | "run" | "arm_live" | "pulse" | "release" | "leave" | "home",
    payload: Parameters<ReBotClient["sendTwinTeleopCommand"]>[0],
    live: boolean,
  ) {
    const token = this.twinToken;
    const generation = this.twinGeneration;
    const seq = action === "pulse" ? ++this.twinPulseSeq : ++this.twinSeq;
    if (action === "leave") {
      this.twinToken = "";
      ++this.twinGeneration;
      this._emitTwinOwnerChange();
    }
    try {
      const result = await this.req<{ok:boolean; session?:string; session_ended?:boolean; error?:string; twin_teleop?:DigitalTwinTeleopV15Status}>(
        "/api/twin/teleop/operator", {
          method: "POST", keepalive: action === "leave" || action === "release",
          body: JSON.stringify({action, token, seq, sent_ms: Date.now(), live, payload}),
        });
      if (generation !== this.twinGeneration && action !== "leave") return {ok: true} as typeof result;
      if (result.session_ended && generation === this.twinGeneration && token === this.twinToken) {
        this.clearTwinSession();
        if (!result.ok) return Promise.reject(new Error(result.error || "控制已停止，请重新同步"));
        return result;
      }
      if (!result.ok) {
        const msg = String(result.error || "");
        if (generation === this.twinGeneration && (
          msg.includes("请同步真机") || msg.includes("重新同步") || msg.includes("已失效") || msg.includes("已超时")
        )) {
          this.twinToken = "";
          this._emitTwinOwnerChange();
        }
        throw new Error(result.error || "孪生控制请求未通过");
      }
      if (result.session && generation === this.twinGeneration) {
        this.twinToken = result.session;
        this._emitTwinOwnerChange();
      }
      return result;
    } catch (err) {
      if (generation !== this.twinGeneration && action !== "leave") return {ok: true};
      const errText = String(err);
      if (action !== "pulse" && action !== "preview" && (errText.includes("409") || errText.includes("403"))) {
        if (generation === this.twinGeneration) {
          this.twinToken = "";
          this._emitTwinOwnerChange();
        }
      }
      throw err;
    }
  }

  private async _drainTwinQueue() {
    if (this.twinQueueRunning) return;
    this.twinQueueRunning = true;
    try {
      while (true) {
        let next = this.twinQueue.shift();
        if (!next && this.twinPendingPreview) {
          const pv = this.twinPendingPreview;
          this.twinPendingPreview = null;
          next = { action: "preview", payload: pv.payload, live: pv.live, resolve: pv.resolve, reject: pv.reject };
        }
        if (!next) break;
        try {
          const res = await this._execTwinOperator(next.action, next.payload, next.live);
          next.resolve(res);
        } catch (err) {
          next.reject(err);
        }
      }
    } finally {
      this.twinQueueRunning = false;
    }
  }

  twinOperator(action: "sync" | "preview" | "start" | "run" | "arm_live" | "pulse" | "release" | "leave" | "home",
    payload: Parameters<ReBotClient["sendTwinTeleopCommand"]>[0] = {}, live = false) {
    if (action === "pulse") {
      // Heartbeat bypasses preview queue so 60 ms MuJoCo path checks never starve the deadman timer.
      if (this.pulseInFlight) return this.pulseInFlight;
      const req = this._execTwinOperator("pulse", {}, live).finally(() => {
        if (this.pulseInFlight === req) this.pulseInFlight = null;
      });
      this.pulseInFlight = req;
      return req;
    }
    if (action === "release" || action === "leave") {
      const wasAuthorized = this.twinAuthorized;
      if (wasAuthorized) this.clearHeartbeat();
      // Priority bypass: drop queued previews/pulses and execute immediately.
      if (this.twinPendingPreview) {
        this.twinPendingPreview.resolve({ ok: true });
        this.twinPendingPreview = null;
      }
      ++this.twinGeneration;
      this.pulseInFlight = null;
      this.twinQueue.splice(0).forEach((item) => {
        if (item.action === "preview" || item.action === "pulse") item.resolve({ ok: true });
        else item.reject(new Error("已被停止/离开命令中断"));
      });
      const releasing = this._execTwinOperator(action, payload, live);
      if (wasAuthorized) this.sessionId = this.newSession();
      return releasing;
    }
    if (action === "preview") {
      return new Promise<{ok:boolean; session?:string; error?:string; twin_teleop?:DigitalTwinTeleopV15Status}>((resolve, reject) => {
        if (this.twinPendingPreview) {
          this.twinPendingPreview.resolve({ ok: true });
        }
        this.twinPendingPreview = { payload, live, resolve, reject };
        void this._drainTwinQueue();
      });
    }
    return new Promise<{ok:boolean; session?:string; error?:string; twin_teleop?:DigitalTwinTeleopV15Status}>((resolve, reject) => {
      this.twinQueue.push({ action, payload, live, resolve, reject });
      void this._drainTwinQueue();
    });
  }

  openGripper() {
    return this.apiPost<{ok: boolean; target_deg: number; measured_deg: number}>(
      "/api/robot/gripper", { action: "open" });
  }

  apiGet<T = Record<string, unknown>>(path: string): Promise<T> {
    return this.req(path, {
      method: "GET",
    });
  }

  apiPost<T = Record<string, unknown>>(path: string, body: Record<string, unknown> = {}): Promise<T> {
    return this.req(path, {
      method: "POST",
      body: JSON.stringify(body),
    });
  }

  apiDelete<T = Record<string, unknown>>(path: string): Promise<T> {
    return this.req(path, { method: "DELETE" });
  }

  deletePanoramicViewpoint(vpId: string): Promise<{ ok: boolean; skill_workspace?: Record<string, unknown>; agent_message?: string }> {
    return this.req(`/api/workspace/panoramic_viewpoints/${encodeURIComponent(vpId)}`, { method: "DELETE" });
  }

  clearPanoramicViewpoints(): Promise<{ ok: boolean; skill_workspace?: Record<string, unknown>; agent_message?: string }> {
    return this.req("/api/workspace/panoramic_viewpoints/clear", { method: "POST", body: "{}" });
  }

  openTwinTeleopV15(payload?: {
    mode?: TwinTeleopMode;
    max_speed_deg_s?: number;
    udp_bridge?: boolean;
  }): Promise<{ ok: boolean; summary?: string; twin_teleop: DigitalTwinTeleopV15Status }> {
    return this.req("/api/twin/teleop/open", {
      method: "POST",
      body: JSON.stringify(payload || { mode: "JOINT", max_speed_deg_s: 25.0 }),
    });
  }

  closeTwinTeleopV15(): Promise<{ ok: boolean; twin_teleop: DigitalTwinTeleopV15Status }> {
    this.clearTwinSession();
    return this.req("/api/twin/teleop/close", { method: "POST" });
  }

  syncTwinTeleopV15(): Promise<{ ok: boolean; twin_teleop: DigitalTwinTeleopV15Status }> {
    return this.req("/api/twin/teleop/sync", { method: "POST" });
  }

  armTwinTeleopV15(armed: boolean): Promise<{ ok: boolean; armed: boolean; summary?: string; error?: string; twin_teleop: DigitalTwinTeleopV15Status }> {
    return this.req("/api/twin/teleop/arm", {
      method: "POST",
      body: JSON.stringify({ armed }),
    });
  }

  sendTwinTeleopCommand(payload: {
    mode?: TwinTeleopMode;
    q_des_rad?: number[];
    gripper_deg?: number;
    max_speed_deg_s?: number;
    ik_target_xyz?: number[];
    ik_lock_orientation?: boolean;
    udp_bridge?: boolean;
    pivot_lock_current?: boolean;
    pivot_reset_attitude?: boolean;
    pivot_tcp_offset_m?: number;
    pivot_rpy_deg?: [number, number, number];
    pivot_pattern?: TcpPivotPattern;
    pivot_auto_running?: boolean;
    pivot_pitch_amp_deg?: number;
    pivot_yaw_amp_deg?: number;
    pivot_roll_amp_deg?: number;
    pivot_period_s?: number;
    pivot_action?: "start" | "pause" | "resume" | "toggle_pause" | "stop";
  }): Promise<{ ok: boolean; twin_teleop: DigitalTwinTeleopV15Status }> {
    return this.req("/api/twin/teleop/command", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  toggleTcpPivotPause(
    running?: boolean
  ): Promise<{ ok: boolean; pivot_state?: string; summary?: string; tcp_pivot?: TcpPivotStatus; twin_teleop: DigitalTwinTeleopV15Status }> {
    return this.req("/api/twin/teleop/pivot/toggle", {
      method: "POST",
      body: JSON.stringify(running === undefined ? {} : { running }),
    });
  }

  stopTcpPivot(
    returnToAnchor = true
  ): Promise<{ ok: boolean; pivot_state?: string; summary?: string; tcp_pivot?: TcpPivotStatus; twin_teleop: DigitalTwinTeleopV15Status }> {
    return this.req("/api/twin/teleop/pivot/stop", {
      method: "POST",
      body: JSON.stringify({ return_to_anchor: returnToAnchor }),
    });
  }

  homeTwinTeleopV15(): Promise<{ ok: boolean; twin_teleop: DigitalTwinTeleopV15Status }> {
    return this.req("/api/twin/teleop/home", { method: "POST" });
  }

  provisionWorker(workerName: string, dryRun = true): Promise<Record<string, unknown>> {
    return this.req(`/api/workers/${encodeURIComponent(workerName)}/provision`, {
      method: "POST",
      body: JSON.stringify({ dry_run: dryRun }),
    });
  }

  // ── Stage D: Real STL CAD Digital Twin, LAN Auth & Discovery ───────────
  getUrdfMeshes(): Promise<UrdfMeshManifest> {
    return this.req("/api/urdf/meshes");
  }

  getSecurityAuth(): Promise<{ ok: boolean; auth_enforced: boolean; estop_always_exempt: boolean; token_preview: string }> {
    return this.req("/api/security/auth");
  }

  setSecurityAuth(authEnforced: boolean): Promise<{ ok: boolean; auth_enforced: boolean; estop_always_exempt: boolean }> {
    return this.req("/api/security/auth", {
      method: "POST",
      body: JSON.stringify({ auth_enforced: authEnforced }),
    });
  }

  discoverNetwork(): Promise<NetworkDiscoverInfo> {
    return this.req("/api/network/discover");
  }

  getVisionGraspSession(): Promise<{ ok: boolean; vision_grasp_session: VisionGraspSessionState }> {
    return this.req("/api/vision_grasp/session");
  }

  setTactileConfig(payload: TactileConfig): Promise<TactileGuardStatus> {
    return this.apiPost("/api/tactile/config", { ...payload });
  }

  getTactileMemory(limit = 20): Promise<{ items: Record<string, unknown>[] }> {
    return this.req(`/api/tactile/memory?limit=${limit}`);
  }

  updateVisionGraspConfig(payload: {
    conf_threshold?: number;
    iou_threshold?: number;
    classes?: string[];
    add_classes?: string[];
    remove_classes?: string[];
    rename_class?: { old: string; new: string };
    reset_classes?: boolean;
    grasp_algorithm?: "obb" | "graspnet" | "anygrasp";
    use_sidecup?: boolean;
    action_mode?: "pick_only" | "pick_and_place";
    motion_speed?: "slow" | "standard" | "fast" | "turbo";
    selected_target?: string;
    destination?: string;
    workspace_max_radius_m?: number;
    grasp_xyz_offset_m?: [number, number, number];
    cup_grasp_xyz_offset_m?: [number, number, number];
    cup_radial_bias_m?: number;
    place_xyz_offset_m?: [number, number, number];
    grasp_depth_bias_m?: number;
    table_clearance_m?: number;
    force_tier?: string;
    cbf_enabled?: boolean;
    confirm_rehearsal?: boolean;
    reset_advanced?: boolean;
    reset_cup_params?: boolean;
    trigger_redetect?: boolean;
  }): Promise<{ ok: boolean; vision_grasp_session: VisionGraspSessionState }> {
    return this.req("/api/vision_grasp/config", { method: "POST", body: JSON.stringify(payload) });
  }

  visionGraspEnterPoseDrag(): Promise<{
    ok: boolean;
    summary?: string;
    vision_grasp_session: VisionGraspSessionState;
  }> {
    return this.req("/api/vision_grasp/pose/enter_drag", { method: "POST", body: JSON.stringify({}) });
  }

  visionGraspCancelPoseDrag(): Promise<{
    ok: boolean;
    summary?: string;
    vision_grasp_session: VisionGraspSessionState;
  }> {
    return this.req("/api/vision_grasp/pose/cancel_drag", { method: "POST", body: JSON.stringify({}) });
  }

  visionGraspRecordPoseAndDetect(payload?: {
    execution_mode?: ExecutionMode;
    auto_detect?: boolean;
    q_rad?: number[];
  }): Promise<{
    ok: boolean;
    summary: string;
    error?: string;
    observation_pose_rad?: number[];
    observation_pose_deg?: number[];
    objects?: HubStateSnapshot["detected_objects"];
    candidates?: HubStateSnapshot["grasp_candidates"];
    vision_grasp_session: VisionGraspSessionState;
  }> {
    return this.req("/api/vision_grasp/pose/record_and_detect", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  }

  visionGraspMoveObserveAndDetect(payload?: {
    execution_mode?: ExecutionMode;
    detect?: boolean;
  }): Promise<{
    ok: boolean;
    dry_run?: boolean;
    summary: string;
    error?: string;
    needs_pose_setup?: boolean;
    objects?: HubStateSnapshot["detected_objects"];
    candidates?: HubStateSnapshot["grasp_candidates"];
    vision_grasp_session: VisionGraspSessionState;
  }> {
    return this.req("/api/vision_grasp/pose/move_and_detect", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  }

  visionGraspClearPose(): Promise<{
    ok: boolean;
    summary?: string;
    vision_grasp_session: VisionGraspSessionState;
  }> {
    return this.req("/api/vision_grasp/pose/clear", { method: "POST", body: JSON.stringify({}) });
  }

  visionGraspHomeAndDetect(executionMode?: ExecutionMode): Promise<{
    ok: boolean;
    summary: string;
    error?: string;
    needs_pose_setup?: boolean;
    objects?: HubStateSnapshot["detected_objects"];
    candidates?: HubStateSnapshot["grasp_candidates"];
    vision_grasp_session: VisionGraspSessionState;
  }> {
    return this.req("/api/vision_grasp/home_and_detect", {
      method: "POST",
      body: JSON.stringify(executionMode ? { execution_mode: executionMode } : {}),
    });
  }

  visionGraspExecute(payload?: {
    target?: string;
    destination?: string;
    mode?: "pick_only" | "pick_and_place";
    algorithm?: "obb" | "graspnet" | "anygrasp";
    motion_speed?: "slow" | "standard" | "fast" | "turbo";
    use_sidecup?: boolean;
    home_first?: boolean;
    move_to_observe_first?: boolean;
    force_tier?: string;
  force_control_mode?: "tiered" | "stepless";
    grasp_id?: string;
    skip_replan?: boolean;
    execution_mode?: ExecutionMode;
  }): Promise<{
    ok: boolean;
    dry_run?: boolean;
    summary: string;
    error?: string;
    needs_pose_setup?: boolean;
    pick?: Record<string, unknown>;
    place?: Record<string, unknown> | null;
    vision_grasp_session: VisionGraspSessionState;
  }> {
    return this.req("/api/vision_grasp/execute", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  }

  visionGraspRehearse(payload?: {
    target?: string;
    destination?: string;
    mode?: "pick_only" | "pick_and_place";
    algorithm?: "obb" | "graspnet" | "anygrasp";
    motion_speed?: "slow" | "standard" | "fast" | "turbo";
    use_sidecup?: boolean;
    grasp_id?: string;
    redetect?: boolean;
    replan?: boolean;
    include_observe_move?: boolean;
  }): Promise<{
    ok: boolean;
    summary: string;
    error?: string;
    rehearsal?: TwinRehearsalPlan;
    selected_grasp?: HubStateSnapshot["selected_grasp"];
    grasp_candidates?: HubStateSnapshot["grasp_candidates"];
    vision_grasp_session: VisionGraspSessionState;
  }> {
    return this.req("/api/vision_grasp/rehearse", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  }

  visionGraspSelectGrasp(payload: {
    grasp_id: string;
    rebuild_rehearsal?: boolean;
  }): Promise<{
    ok: boolean;
    summary: string;
    error?: string;
    selected_grasp?: HubStateSnapshot["selected_grasp"];
    rehearsal?: TwinRehearsalPlan;
    vision_grasp_session: VisionGraspSessionState;
  }> {
    return this.req("/api/vision_grasp/select_grasp", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  visionGraspClearRehearsal(): Promise<{
    ok: boolean;
    summary: string;
    vision_grasp_session: VisionGraspSessionState;
  }> {
    return this.req("/api/vision_grasp/clear_rehearsal", {
      method: "POST",
      body: JSON.stringify({}),
    });
  }

  getLatestScan(): Promise<TwinPointCloudResponse> { return this.req("/api/twin/scan/latest"); }

  getTwinPointCloud(maxPoints = 10000): Promise<TwinPointCloudResponse> {
    return this.req(`/api/twin/pointcloud?max_points=${encodeURIComponent(String(maxPoints))}`);
  }

  // ── Cartesian Impedance & Damped Gravity Compensation ─────────────────
  getCartesianImpedanceStatus(): Promise<CartesianImpedanceStatus> {
    return this.req("/api/impedance/status");
  }

  startCartesianImpedance(payload?: {
    move_to_home?: boolean;
    submode?: CartesianImpedanceSubmode;
    preset?: string;
    k_pos_xyz?: [number, number, number];
    k_rot_rpy?: [number, number, number];
    d_pos_xyz?: [number, number, number];
    d_rot_rpy?: [number, number, number];
    use_damping_ratio?: boolean;
    damping_ratio?: number;
    null_kp?: number;
    null_kd?: number;
    joint_kd_scale?: number;
    coriolis_scale?: number;
    return_assist_scale?: number;
    fric_assist_scale?: number | null;
  }): Promise<CartesianImpedanceStatus> {
    return this.req("/api/impedance/start", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  }

  updateCartesianImpedance(payload: {
    submode?: CartesianImpedanceSubmode;
    preset?: string;
    k_pos_xyz?: [number, number, number];
    k_rot_rpy?: [number, number, number];
    d_pos_xyz?: [number, number, number];
    d_rot_rpy?: [number, number, number];
    use_damping_ratio?: boolean;
    damping_ratio?: number;
    null_kp?: number;
    null_kd?: number;
    joint_kd_scale?: number;
    coriolis_scale?: number;
    return_assist_scale?: number;
    fric_assist_scale?: number | null;
    recenter?: boolean;
  }): Promise<CartesianImpedanceStatus> {
    return this.req("/api/impedance/update", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  recenterCartesianImpedance(): Promise<CartesianImpedanceStatus> {
    return this.req("/api/impedance/recenter", {
      method: "POST",
      body: JSON.stringify({}),
    });
  }

  stopCartesianImpedance(): Promise<CartesianImpedanceStatus> {
    return this.req("/api/impedance/stop", {
      method: "POST",
      body: JSON.stringify({}),
    });
  }

  // ── L0 200 Hz Closed-Loop TCP Fixed-Point Control ─────────────────────
  getTcpPivotStatus(): Promise<TcpPivotStatus> {
    return this.req("/api/control/tcp_pivot");
  }

  startTcpPivot(payload?: Partial<TcpPivotConfig> & { move_to_home?: boolean }): Promise<TcpPivotStatus> {
    return this.req("/api/control/tcp_pivot/start", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  }

  updateTcpPivot(payload: Partial<TcpPivotConfig> & { recenter?: boolean }): Promise<TcpPivotStatus> {
    return this.req("/api/control/tcp_pivot/update", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  recenterTcpPivot(): Promise<TcpPivotStatus> {
    return this.req("/api/control/tcp_pivot/recenter", {
      method: "POST",
      body: JSON.stringify({}),
    });
  }

  toggleTcpPivotControl(running?: boolean): Promise<TcpPivotStatus> {
    return this.req("/api/control/tcp_pivot/toggle", {
      method: "POST",
      body: JSON.stringify(running === undefined ? {} : { running }),
    });
  }

  stopTcpPivotControl(returnToAnchor = true): Promise<TcpPivotStatus> {
    return this.req("/api/control/tcp_pivot/stop", {
      method: "POST",
      body: JSON.stringify({ return_to_anchor: returnToAnchor }),
    });
  }

  private buildWsUrl(path: string): string {
    if (this.baseUrl && /^https?:\/\//i.test(this.baseUrl)) {
      try {
        const parsed = new URL(this.baseUrl);
        const proto = parsed.protocol === "https:" ? "wss:" : "ws:";
        return `${proto}//${parsed.host}${path}`;
      } catch {
        const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
        return `${proto}//${this.baseUrl.replace(/^https?:\/\//i, "")}${path}`;
      }
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}${path}`;
  }

  subscribeTelemetry(onSnapshot: (snap: HubStateSnapshot) => void, onStatus?: (connected: boolean) => void): () => void {
    let closed = false;
    let ws: WebSocket | null = null;
    let retryTimer: number | null = null;

    const connect = () => {
      if (closed) return;
      ws = new WebSocket(this.buildWsUrl("/ws/telemetry"));
      const socket = ws;
      let online = false;
      const stale = () => {
        if (closed) return;
        this.releaseControl();
        onStatus?.(false);
        socket.close();
      };
      let watchdog = window.setTimeout(stale, 4000);
      ws.onmessage = (ev) => {
        try {
          const snap = JSON.parse(ev.data) as HubStateSnapshot;
          if (closed || socket.readyState !== WebSocket.OPEN || !snap.safety || !snap.backend) return;
          window.clearTimeout(watchdog);
          watchdog = window.setTimeout(stale, 1800);
          onSnapshot(snap);
          if (!online) onStatus?.(true);
          online = true;
        } catch {
          /* ignore malformed telemetry */
        }
      };
      ws.onclose = () => {
        window.clearTimeout(watchdog);
        if (closed) return;
        this.releaseControl();
        onStatus?.(false);
        if (!closed) {
          retryTimer = window.setTimeout(connect, 1500);
        }
      };
      ws.onerror = () => ws?.close();
    };
    connect();

    return () => {
      closed = true;
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      ws?.close();
    };
  }

  subscribeTwinPose(onFrame: (frame: TwinPoseFrame) => void, targetHz = 120): () => void {
    let closed = false;
    let ws: WebSocket | null = null;
    let retryTimer: number | null = null;
    const hzClamped = Math.min(120, Math.max(30, Math.round(targetHz || 60)));

    const connect = () => {
      if (closed) return;
      ws = new WebSocket(this.buildWsUrl(`/ws/twin_pose?hz=${hzClamped}`));
      ws.onmessage = (ev) => {
        try {
          onFrame(JSON.parse(ev.data) as TwinPoseFrame);
        } catch {
          /* ignore malformed pose packet */
        }
      };
      ws.onclose = () => {
        if (!closed) {
          retryTimer = window.setTimeout(connect, 1500);
        }
      };
      ws.onerror = () => ws?.close();
    };
    connect();

    return () => {
      closed = true;
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      ws?.close();
    };
  }
}

export interface WristSummary {
  camera: string;
  mount: string;
  mass_kg: number;
  mount_mass_kg: number;
  camera_mass_kg: number;
  mount_source: string;
  camera_source: string;
  com_m: number[];
}
