import { TargetPicker, RecordingEvents } from "./components/WorkstationReview";
import { completedDynamicStep, type DynamicRun } from "./utils/dynamicCalibration";
import { agentId, AgentWorkspace, AssistantText, Evidence } from "./components/AgentWorkspace";
import { HubActionDialog, type HubActionDialogState } from "./components/HubActionDialog";
import { PalmTrackingWindow } from "./components/PalmTrackingWindow";
import type { AgentOptions, AgentExtras, HardwareCombination } from "@rebot/protocol-sdk";
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowUp,
  Box,
  Brain,
  Check,
  CheckCircle2,
  ChevronDown,
  Cpu,
  Disc,
  ExternalLink,
  GitBranch,
  Home,
  LayoutGrid,
  Maximize2,
  Mic,
  MicOff,
  Minimize2,
  OctagonAlert,
  PanelLeftClose,
  PanelLeftOpen,
  Paperclip,
  Play,
  Plus,
  Power,
  PowerOff,
  QrCode,
  RefreshCw,
  RotateCcw,
  Search,
  Sliders,
  Smartphone,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
  Wrench,
  X,
  Zap,
} from "lucide-react";
import {
  ReBotClient,
  type MotionProposal,
  type AgentStreamEvent,
  type AgentTraceStep,
  type AgentTurnResponse,
  type ExecutionMode,
  type HubStateSnapshot,
  type HybridTaskGraphSpec,
  type LLMModelItem,
  type LLMProviderItem,
  type PairingQRInfo,
  type PluginManifest,
  type SkillItem,
  type TaughtPathMeta,
  type UICardSchema,
} from "@rebot/protocol-sdk";
import {
  ConfirmModal,
  ErrorBoundary,
  FivePanelMonitor,
  SafetyTopBar,
  ServerDrivenCard,
  type CardInlineStatus,
  type CardLiveTelemetry,
  type ConfirmDialogOptions,
  type StudioThemePreset,
} from "@rebot/ui-kit";
import { AgentTraceBlock } from "./components/AgentTraceBlock";
import { ModelCatalogSettingsCard } from "./components/ModelCatalogSettingsCard";
import { QuickStartModal } from "./components/QuickStartModal";
import { DigitalTwinControlPanel } from "./components/DigitalTwinControlPanel";
import { TwinVisualGraspBar } from "./components/TwinVisualGraspBar";
import { CartesianImpedanceLiveBar, CartesianImpedancePanel } from "./components/CartesianImpedancePanel";
import { TcpPivotLiveBar, TcpPivotPanel } from "./components/TcpPivotPanel";
import { SkillsLibraryView } from "./components/SkillsLibraryView";
import { HardwareProfiles } from "./components/HardwareProfiles";
import { RuntimeLogCenter } from "./components/RuntimeLogCenter";
import { UrdfHotSwapCard } from "./components/UrdfHotSwapCard";
import { UsbCameraAssignCard } from "./components/UsbCameraAssignCard";
import {
  getDesktopEngine,
  installHighRefreshWheelScroll,
  subscribeDisplayHz,
} from "./utils/highRefreshScroll";
import { installStudioTooltips } from "./utils/studioTooltip";

type TabId = "monitor" | "twin" | "skills" | "graph" | "urdf" | "motors" | "calib" | "mlrl" | "mcap";

interface ChatEntry {
  extra?:AgentExtras;
  id: string;
  role: "user" | "assistant";
  content: string;
  tier?: string;
  backend?: string;
  latencyMs?: number;
  failover?: string;
  card?: UICardSchema | null;
  graph?: HybridTaskGraphSpec | null;
  streaming?: boolean;
  statusText?: string;
  thinking?: string;
  traceSteps?: AgentTraceStep[];
}

const DEFAULT_GRAPH: HybridTaskGraphSpec = {
  graph_id: "default_pick_and_place",
  version: "1.0",
  robot_id: "b601_rs_primary",
  execution_mode: "REAL_DRY_RUN",
  global_safety: { cbf_enabled: true, tactile_guard: true },
  nodes: [
    {
      id: "detect",
      kind: "action",
      plugin: "perception.detect_scene",
      params: { cam_id: "wrist_rgbd", query: "blue_cup" },
      breakpoint: false,
      streaming_nodes: [],
      next: "obstacles",
    },
    {
      id: "obstacles",
      kind: "action",
      plugin: "perception.update_obstacles",
      params: { exclude_label: "blue_cup" },
      breakpoint: false,
      streaming_nodes: [],
      next: "plan_grasp",
    },
    {
      id: "plan_grasp",
      kind: "action",
      plugin: "grasp.plan_candidates",
      params: { target: "blue_cup" },
      breakpoint: false,
      streaming_nodes: [],
      next: "pick",
    },
    {
      id: "pick",
      kind: "pipeline_stage",
      plugin: "grasp.execute_pick",
      params: { target: "blue_cup" },
      breakpoint: false,
      streaming_nodes: [
        { plugin: "force.cbf_filter_toggle", enabled: true },
        { plugin: "tactile_guard", enabled: true },
      ],
      next: "place",
    },
    {
      id: "place",
      kind: "pipeline_stage",
      plugin: "grasp.execute_place",
      params: { destination: "green_tray", rim_clearance_m: 0.1 },
      breakpoint: false,
      streaming_nodes: [{ plugin: "force.cbf_filter_toggle", enabled: true }],
    },
  ],
};

function parseApiErrorMessage(err: unknown): string {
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

function renderInlineFormatted(text: string): React.ReactNode {
  const parts = text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("`") && part.endsWith("`")) {
      return (
        <code key={idx} className="rb-inline-code">
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={idx}>{part.slice(2, -2)}</strong>;
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

function renderFormattedText(text: string): React.ReactNode {
  const lines = text.split("\n");
  const out: React.ReactNode[] = [];
  let prevWasBlock = false;
  lines.forEach((line, lineIdx) => {
    const headingMatch = line.match(/^#{1,4}\s+(.+)$/);
    if (headingMatch) {
      out.push(
        <div key={`h-${lineIdx}`} className="rb-md-h3">
          {renderInlineFormatted(headingMatch[1])}
        </div>
      );
      prevWasBlock = true;
      return;
    }
    const bulletMatch = line.match(/^\s*[-*]\s+(.+)$/);
    if (bulletMatch) {
      out.push(
        <div key={`b-${lineIdx}`} className="rb-md-li">
          <span className="rb-md-bullet" aria-hidden="true">·</span>
          <span>{renderInlineFormatted(bulletMatch[1])}</span>
        </div>
      );
      prevWasBlock = true;
      return;
    }
    if (lineIdx > 0 && !prevWasBlock) {
      out.push("\n");
    }
    out.push(<React.Fragment key={`l-${lineIdx}`}>{renderInlineFormatted(line)}</React.Fragment>);
    prevWasBlock = false;
  });
  return out;
}

const WELCOME_MESSAGE =
  "你好，我是 **ReBot Agent**。请直接通过文字或语音告诉我你想做的项目或操作（例如「我想做机械臂追踪手掌」「我要设置home位置」「当前连接的是什么相机」），我会在对应任务中为你说明简介与步骤。";

const DigitalTwinViewport = React.lazy(() => import("@rebot/ui-kit/src/DigitalTwinViewport").then(module => ({ default: module.DigitalTwinViewport })));
const HybridTaskGraphEditor = React.lazy(() => import("@rebot/graph-editor").then(module => ({ default: module.HybridTaskGraphEditor })));
const MLRLStudio = React.lazy(() => import("./components/MLRLStudio").then(module => ({ default: module.MLRLStudio })));
const CustomCadManagerCard = React.lazy(() => import("./components/CustomCadManagerCard").then(module => ({ default: module.CustomCadManagerCard })));
const MotorStudioView = React.lazy(() => import("./components/MotorStudioView").then(module => ({ default: module.MotorStudioView })));
const GuidedCalibrationCenter = React.lazy(() => import("./components/GuidedCalibrationCenter").then(module => ({ default: module.GuidedCalibrationCenter })));
export const App: React.FC = () => {
  const client = useMemo(() => {
    const isTauri =
      typeof window !== "undefined" &&
      (window.location.protocol === "tauri:" ||
        window.location.hostname === "tauri.localhost" ||
        Boolean((window as unknown as Record<string, unknown>).__TAURI_INTERNALS__));
    return new ReBotClient(isTauri ? "http://127.0.0.1:8080" : "");
  }, []);
  useEffect(() => {
    const tauri = (window as unknown as { __TAURI_INTERNALS__?: { invoke?: (cmd: string) => Promise<unknown> } }).__TAURI_INTERNALS__;
    if (tauri?.invoke) {
      void tauri.invoke("start_hub_backend").catch(() => undefined);
    }
  }, []);
  const [activePanel, setActivePanel] = useState<TabId | null>(null);
  const [lastPanel, setLastPanel] = useState<TabId>("twin");
  const [panelMaximized, setPanelMaximized] = useState(false);
  const [rehearsalPlaying, setRehearsalPlaying] = useState(true);
  const [rehearsalProgress, setRehearsalProgress] = useState(0);
  const [rehearsalSpeed, setRehearsalSpeed] = useState<number>(1);
  const [twinGraspBusy, setTwinGraspBusy] = useState(false);
  const [panelWidthPct, setPanelWidthPct] = useState<number>(() => {
    const raw = Number.parseFloat(window.localStorage.getItem("rebot.sidePanelWidthPct") || "52");
    return Number.isFinite(raw) ? Math.min(76, Math.max(32, raw)) : 52;
  });
  const [panelDragging, setPanelDragging] = useState(false);
  const bodyRef = useRef<HTMLDivElement | null>(null);
  const [themePreset, setThemePreset] = useState<StudioThemePreset>(() => {
    const saved = window.localStorage.getItem("rebot.themePreset");
    return saved === "alabaster" || saved === "obsidian" || saved === "crystal" ? saved : "crystal";
  });
  const [navCollapsed, setNavCollapsed] = useState(false);
  const [profileMenuOpen, setProfileMenuOpen] = useState(false);
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [agentWsTab, setAgentWsTab] = useState("");
  const [agentWsMeta, setAgentWsMeta] = useState<{ pendingReviewCount: number; filesCount?: number }>({ pendingReviewCount: 0 });
  const composerFileRef = useRef<HTMLInputElement | null>(null);
  const prevHandEyeActiveRef = useRef(false);
  const [modelSearch, setModelSearch] = useState("");
  const [modelSwitchingId, setModelSwitchingId] = useState<string | null>(null);
  const [modelSettingsFocus, setModelSettingsFocus] = useState<{
    providerId: string;
    notice: string;
    nonce: number;
  } | null>(null);
  const modelPickerRef = useRef<HTMLDivElement | null>(null);
  const [guideOpen, setGuideOpen] = useState(false);
  const [displayHz, setDisplayHz] = useState<number>(60);

  const [tactileFocusRequest, setTactileFocusRequest] = useState(0);
  const openPanel = useCallback((id: TabId) => {
    setActivePanel(id);
    setPanelMaximized(id === "graph");
    setLastPanel(id);
  }, []);

  const triggerTwinRehearsal = useCallback(
    async (opts?: Parameters<ReBotClient["visionGraspRehearse"]>[0]) => {
      setTwinGraspBusy(true);
      try {
        const res = await client.visionGraspRehearse(opts);
        setSnapshot((prev) =>
          prev
            ? {
                ...prev,
                vision_grasp_session: res.vision_grasp_session ?? prev.vision_grasp_session,
                twin_rehearsal: res.rehearsal ?? prev.twin_rehearsal,
                selected_grasp: res.selected_grasp !== undefined ? res.selected_grasp : prev.selected_grasp,
                grasp_candidates: res.grasp_candidates ?? prev.grasp_candidates,
              }
            : prev
        );
        if (res.ok) {
          setRehearsalProgress(0);
          setRehearsalPlaying(true);
          openPanel("twin");
        } else {
          setUiError(res.summary || res.error || "3D 孪生预演规划未通过");
        }
        return res;
      } finally {
        setTwinGraspBusy(false);
      }
    },
    [client, openPanel]
  );

  const snapshotRef = useRef<HubStateSnapshot | null>(null);
  const closePanel = useCallback(() => {
    setActivePanel((cur) => {
      const vg = snapshotRef.current?.vision_grasp_session;
      if (
        (cur === "monitor" || cur === "twin") &&
        vg?.active &&
        !["executing", "teaching_pose", "moving_observe"].includes(vg.stage || "")
      ) {
        void client.closeVisionGraspSession().catch(() => {});
      }
      return null;
    });
    setPanelMaximized(false);
  }, [client]);

  const toggleNavPanel = useCallback(
    (id: TabId) => {
      setActivePanel((cur) => {
        const vg = snapshotRef.current?.vision_grasp_session;
        const canCloseVg =
          vg?.active &&
          !["executing", "teaching_pose", "moving_observe"].includes(vg.stage || "");
        const leavingVision =
          (cur === "monitor" || cur === "twin") &&
          id !== "monitor" &&
          id !== "twin" &&
          canCloseVg;
        if (leavingVision) {
          void client.closeVisionGraspSession().catch(() => {});
        }
        if (cur === id) {
          if ((cur === "monitor" || cur === "twin") && canCloseVg) {
            void client.closeVisionGraspSession().catch(() => {});
          }
          setPanelMaximized(false);
          return null;
        }
        setPanelMaximized(id === "graph");
        setLastPanel(id);
        return id;
      });
    },
    [client]
  );

  const toggleSidePanel = useCallback(() => {
    setActivePanel((cur) => {
      if (cur !== null) {
        setPanelMaximized(false);
        return null;
      }
      return lastPanel;
    });
  }, [lastPanel]);

  const startPanelResize = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    const bodyEl = bodyRef.current;
    if (!bodyEl) return;
    setPanelDragging(true);
    let latestPct = panelWidthPct;
    const onMove = (ev: PointerEvent) => {
      const rect = bodyEl.getBoundingClientRect();
      const navEl = bodyEl.querySelector<HTMLElement>(".rb-nav");
      const navW = navEl ? navEl.getBoundingClientRect().width : 0;
      const availW = Math.max(420, rect.width - navW);
      const rightPx = rect.right - ev.clientX;
      latestPct = Math.min(76, Math.max(32, (rightPx / availW) * 100));
      setPanelWidthPct(latestPct);
    };
    const onUp = () => {
      setPanelDragging(false);
      window.localStorage.setItem("rebot.sidePanelWidthPct", latestPct.toFixed(1));
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
  }, [panelWidthPct]);
  const [modelCatalog, setModelCatalog] = useState<LLMModelItem[]>([]);
  const [modelProviders, setModelProviders] = useState<LLMProviderItem[]>([]);
  const [llmFallback, setLlmFallback] = useState<HubStateSnapshot["llm"] | null>(null);

  const FALLBACK_MODELS = [
    { id: "local_vllm", provider: "本地 vLLM", provider_id: "local_vllm", label: "Qwen3-VL-32B (Local vLLM)", tier_tag: "4090 D", pricing_tier: "本地免费", configured: false },
    { id: "gemini_4_hydrogen", provider: "Google Gemini", provider_id: "gemini", label: "Gemini 4 Hydrogen", tier_tag: "1M 多模态", pricing_tier: "含免费额度", configured: false },
    { id: "deepseek_flash", provider: "DeepSeek", provider_id: "deepseek", label: "DeepSeek Flash", tier_tag: "原生视觉", pricing_tier: "低价付费", configured: false },
    { id: "kimi_k31_pro", provider: "Kimi (Moonshot)", provider_id: "kimi", label: "Kimi K3.1 Pro", tier_tag: "1M 旗舰", pricing_tier: "按量付费", configured: false },
    { id: "qwen3_vl_235b", provider: "通义千问 (DashScope)", provider_id: "dashscope", label: "Qwen3-VL-235B Vision", tier_tag: "旗舰 VLM", pricing_tier: "含免费额度", configured: false },
    { id: "mock", provider: "离线兜底", provider_id: "mock", label: "Offline Deterministic", tier_tag: "无网兜底", pricing_tier: "离线免费", configured: true },
  ];

  const modelSections = useMemo(() => {
    const src = modelCatalog.length > 0 ? modelCatalog : FALLBACK_MODELS;
    const q = modelSearch.trim().toLowerCase();
    const filtered = q
      ? src.filter(
          (m) =>
            m.label.toLowerCase().includes(q) ||
            m.provider.toLowerCase().includes(q) ||
            m.id.toLowerCase().includes(q) ||
            (m.tier_tag || "").toLowerCase().includes(q)
        )
      : src;

    const readyModels: Array<{
      id: string;
      provider: string;
      provider_id: string;
      label: string;
      tier_tag: string;
      pricing_tier: string;
      configured: boolean;
    }> = [];
    const unconfMap = new Map<
      string,
      Array<{
        id: string;
        provider: string;
        provider_id: string;
        label: string;
        tier_tag: string;
        pricing_tier: string;
        configured: boolean;
      }>
    >();

    for (const m of filtered) {
      const item = {
        id: m.id,
        provider: m.provider,
        provider_id: m.provider_id || "",
        label: m.label,
        tier_tag: m.tier_tag,
        pricing_tier: m.pricing_tier || "按量付费",
        configured: Boolean(m.configured),
      };
      if (item.configured) {
        readyModels.push(item);
      } else {
        const grp = unconfMap.get(item.provider) ?? [];
        grp.push(item);
        unconfMap.set(item.provider, grp);
      }
    }

    readyModels.sort((a, b) => {
      if (a.id === "mock" && b.id !== "mock") return 1;
      if (b.id === "mock" && a.id !== "mock") return -1;
      return 0;
    });

    return {
      totalCount: src.length,
      readyCount: src.filter((m) => m.configured).length,
      readyModels,
      unconfiguredGroups: Array.from(unconfMap.entries()),
    };
  }, [modelCatalog, modelSearch]);

  useEffect(() => {
    if (!modelMenuOpen) return;
    const onPointerDown = (ev: PointerEvent) => {
      const el = modelPickerRef.current;
      if (el && ev.target instanceof Node && !el.contains(ev.target)) {
        setModelMenuOpen(false);
        setModelSearch("");
      }
    };
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        setModelMenuOpen(false);
        setModelSearch("");
      }
    };
    window.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [modelMenuOpen]);

  useEffect(() => {
    document.documentElement.setAttribute("data-rebot-theme", themePreset);
    window.localStorage.setItem("rebot.themePreset", themePreset);
  }, [themePreset]);

  useEffect(() => {
    const unsubHz = subscribeDisplayHz((hz) => setDisplayHz(hz));
    const uninstallWheel = installHighRefreshWheelScroll();
    const uninstallTips = installStudioTooltips();
    return () => {
      unsubHz();
      uninstallWheel();
      uninstallTips();
    };
  }, []);
  const [connected, setConnected] = useState(false);
  const [snapshot, setSnapshot] = useState<HubStateSnapshot | null>(null);
  snapshotRef.current = snapshot;
  const [executionMode, setExecutionMode] = useState<ExecutionMode>("SIM_RUN");
  const [profiles, setProfiles] = useState<Awaited<ReturnType<ReBotClient["getProfiles"]>>["profiles"]>([]);
  const [actionDialog, setActionDialog] = useState<HubActionDialogState | null>(null);
  const switchHardware = async (id: string) => {
    const report = await client.previewHardware({}, id);
    const targetName = profiles.find((p) => p.profile_id === id)?.description || id;
    await new Promise<void>((resolve, reject) => {
      setActionDialog({
        mode: "diff",
        title: `切换硬件档案：${targetName}`,
        preview: report,
        confirmLabel: "确认切换",
        onCancel: () => {
          setActionDialog(null);
          resolve();
        },
        onConfirm: () => {
          setActionDialog(null);
          client
            .switchProfile(id)
            .then(async () => {
              await refreshMetadata();
              setProfileRev((v) => v + 1);
              resolve();
            })
            .catch(reject);
        },
      });
    });
  };
  const [plugins, setPlugins] = useState<PluginManifest[]>([]);
  const [skills, setSkills] = useState<SkillItem[]>([]);
  const [taughtPaths, setTaughtPaths] = useState<TaughtPathMeta[]>([]);
  const [graph, setGraph] = useState<HybridTaskGraphSpec>(DEFAULT_GRAPH);

  // Chat state
  const [agentOptions,setAgentOptions]=useState<AgentOptions>(()=>({mode:"auto",panel:"",control:"",session_id:agentId(),request_id:"",web:false,cloud:false,share:false}));
  const lastControl=useRef("");
  const draftContext=useRef<HardwareCombination|undefined>(undefined);
  useEffect(()=>{
    const remember=(event:Event)=>{
      const target=(event.target as HTMLElement)?.closest?.(".rb-card button, .rb-card select, .rb-card input, .rb-card summary, .rb-card label");
      if(target && !target.closest(".rb-composer-wrap,.rb-chat-list")){
        lastControl.current=[target.closest(".rb-card")?.querySelector("strong,.rb-card-title")?.textContent,
          target.closest(".rb-field")?.querySelector("label")?.textContent,target.getAttribute("title")||target.textContent].filter(Boolean).join(" · ").slice(0,100);
      }
    };
    const draft=(event:Event)=>{draftContext.current=(event as CustomEvent).detail};
    document.addEventListener("pointerdown",remember);
    window.addEventListener("hub-draft",draft);
    return ()=>{document.removeEventListener("pointerdown",remember);window.removeEventListener("hub-draft",draft)};
  },[]);
  const gotoFeature=(panel:string,key:string)=>{
    openPanel(panel as TabId);
    window.setTimeout(()=>{
      const element=document.getElementById("hub-"+key);
      if(element instanceof HTMLDetailsElement)element.open=true;
      element?.scrollIntoView({behavior:"smooth",block:"center"});
      element?.animate([{outline:"2px solid #378cf8"},{outline:"2px solid transparent"}],{duration:1700});
    },180);
  };
  const [chatInput, setChatInput] = useState("");
  const [chatBusy, setChatBusy] = useState(false);
  const chatListRef = useRef<HTMLDivElement | null>(null);
  const [messages, setMessages] = useState<ChatEntry[]>([
    {
      id: "welcome",
      role: "assistant",
      content: WELCOME_MESSAGE,
      tier: "ready",
      backend: "ReBot Agent",
    },
  ]);

  // URDF / Doctor / Autotune / MCAP / Pairing state
  const [urdfResult, setUrdfResult] = useState<{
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
    recommended_calibrations: string[];
  } | null>(null);
  const [doctorReport, setDoctorReport] = useState<{
    summary: Record<string, number>;
    items: Array<{ name: string; status: string; detail: string; hint: string }>;
  } | null>(null);
  const [autotuneStyle, setAutotuneStyle] = useState("precision_grasp");
  const [autotuneBackend, setAutotuneBackend] = useState("mujoco");
  const [autotuneBusy, setAutotuneBusy] = useState(false);
  const [autotuneResult, setAutotuneResult] = useState<{
    accepted: boolean;
    style: string;
    backend: string;
    rollback_reason: string;
    kp_before: number[];
    kp_after: number[];
    kd_near_after: number[];
    kd_far_after: number[];
    snapshot_path: string;
  } | null>(null);

  const [mcapFiles, setMcapFiles] = useState<Array<{ file_id: string; size_bytes: number; modified_ts?: number }>>([]);
  const [mcapSubTab, setMcapSubTab] = useState<"logs" | "mcap" | "settings">("logs");
  const [mcapChecked, setMcapChecked] = useState<Record<string, boolean>>({});
  const [mcapPlaying, setMcapPlaying] = useState(false);
  const [replayCamB64, setReplayCamB64] = useState<string | null>(null);
  const mcapReqSeqRef = useRef(0);
  const mcapScrubLastRef = useRef(0);
  const [selectedMcap, setSelectedMcap] = useState("");
  const [timeline, setTimeline] = useState<Awaited<ReturnType<ReBotClient["getMcapTimeline"]>>>();
  const [mcapDuration, setMcapDuration] = useState(0);
  const [mcapTime, setMcapTime] = useState(0);
  const [replayJoints, setReplayJoints] = useState<number[] | null>(null);
  const [replayGripperDeg, setReplayGripperDeg] = useState<number | null>(null);
  const [pairing, setPairing] = useState<PairingQRInfo | null>(null);
  const [voiceListening, setVoiceListening] = useState(false);
  const [voiceTranscribing, setVoiceTranscribing] = useState(false);
  const [voiceElapsedS, setVoiceElapsedS] = useState(0);
  const [voiceLevelPct, setVoiceLevelPct] = useState(0);
  const [yahboomHelpOpen, setYahboomHelpOpen] = useState(false);
  const [micDevices, setMicDevices] = useState<Array<{ deviceId: string; label: string }>>([]);
  const [selectedMicId, setSelectedMicId] = useState<string>(() => {
    try {
      return localStorage.getItem("rebot_selected_mic_id") || "";
    } catch {
      return "";
    }
  });
  const seenVoiceEventsRef = useRef<Set<string> | null>(null);
  const voiceCaptureRef = useRef<{
    stop: () => Promise<void>;
    cancel: () => void;
  } | null>(null);
  const [uiError, setUiError] = useState<string>("");
  const [cardStatuses, setCardStatuses] = useState<Record<string, CardInlineStatus>>({});
  const [confirmState, setConfirmState] = useState<{ open: boolean; options: ConfirmDialogOptions | null }>({
    open: false,
    options: null,
  });
  const confirmResolverRef = useRef<((ok: boolean) => void) | null>(null);
  const [profileRev, setProfileRev] = useState<number>(0);
  const [dynStep, setDynStep] = useState<0 | 1 | 2>(0);
  const [dynRun, setDynRun] = useState<DynamicRun | null>(null);
  const dynKey = JSON.stringify([snapshot?.backend, snapshot?.assembly_hash, profileRev,
    snapshot?.safety?.safety_fault_epoch]);
  const locked = !connected || !snapshot || Boolean(snapshot?.safety?.estop_latched || snapshot?.safety?.m6_fault_latched
    || snapshot?.safety?.rt_connected === false);
  useEffect(() => {
    setDynStep(0);
    setDynRun(null);
  }, [dynKey, locked]);
  useEffect(() => {
    if (!dynRun) return;
    const step = completedDynamicStep(dynRun, dynKey, locked, snapshot?.active_graph);
    if (step === null) return;
    setDynStep(step);
    setDynRun(null);
  }, [dynKey, dynRun, locked, snapshot?.active_graph]);
  const prevConnectedRef = useRef<boolean>(false);
  const palmStateRef = useRef<HubStateSnapshot["palm_follow"] | undefined>(undefined);
  const [palmWindowMinimized, setPalmWindowMinimized] = useState(false);
  const prevPalmActiveRef = useRef(false);
  const twinStateRef = useRef<HubStateSnapshot["twin_teleop"] | undefined>(undefined);
  const tcpPivotStateRef = useRef<HubStateSnapshot["tcp_pivot"] | undefined>(undefined);
  const teachStateRef = useRef<HubStateSnapshot["free_teach"] | undefined>(undefined);
  const modalOpenRef = useRef<boolean>(false);
  const gravityCompActiveRef = useRef<boolean>(false);
  const latestGravityCardRef = useRef<UICardSchema | null>(null);
  const [scanRequest, setScanRequest] = useState(0);
  const handeyeDragActiveRef = useRef<boolean>(false);
  const handeyeSessionRef = useRef<HubStateSnapshot["handeye_session"] | undefined>(undefined);
  const latestHandEyeCardRef = useRef<UICardSchema | null>(null);
  const lastSpaceToggleRef = useRef<number>(0);
  const graphCardMapRef = useRef<Record<string, string>>({});
  const seenCompletedRunsRef = useRef<Set<string> | null>(null);
  palmStateRef.current = snapshot?.palm_follow;
  useEffect(() => {
    const isActive = Boolean(snapshot?.palm_follow?.active);
    if (isActive && !prevPalmActiveRef.current) {
      setPalmWindowMinimized(false);
    }
    prevPalmActiveRef.current = isActive;
  }, [snapshot?.palm_follow?.active]);
  useEffect(() => {
    const heActive = Boolean(snapshot?.handeye_session?.active);
    if (heActive && !prevHandEyeActiveRef.current) {
      openPanel("calib");
    }
    prevHandEyeActiveRef.current = heActive;
  }, [snapshot?.handeye_session?.active, openPanel]);
  twinStateRef.current = snapshot?.twin_teleop;
  tcpPivotStateRef.current = snapshot?.tcp_pivot;
  teachStateRef.current = snapshot?.free_teach;
  modalOpenRef.current = Boolean(confirmState.open || modelMenuOpen);
  handeyeSessionRef.current = snapshot?.handeye_session;
  handeyeDragActiveRef.current = Boolean(snapshot?.handeye_session?.drag_active);
  gravityCompActiveRef.current = Boolean(snapshot?.gravity_comp_test?.active && !handeyeDragActiveRef.current);
  const latestGravityCard = useMemo(
    () =>
      [...messages]
        .reverse()
        .find(
          (m) =>
            m.card?.card_type === "CalibrationWizardCard" &&
            (m.card.card_id.startsWith("wizard_grav_") || m.card.actions.some((a) => a.startsWith("grav_")))
        )?.card ?? null,
    [messages]
  );
  const latestHandEyeCard = useMemo(
    () =>
      [...messages]
        .reverse()
        .find(
          (m) =>
            m.card?.card_type === "CalibrationWizardCard" &&
            m.card.card_id.startsWith("wizard_he_") &&
            !m.card.card_id.startsWith("wizard_he_cam_") &&
            !m.card.card_id.startsWith("wizard_he_mode_")
        )?.card ?? null,
    [messages]
  );
  latestGravityCardRef.current = latestGravityCard;
  latestHandEyeCardRef.current = latestHandEyeCard;

  const requestConfirm = useCallback((options: ConfirmDialogOptions): Promise<boolean> => {
    if (confirmResolverRef.current) {
      confirmResolverRef.current(false);
      confirmResolverRef.current = null;
    }
    return new Promise<boolean>((resolve) => {
      confirmResolverRef.current = resolve;
      setConfirmState({ open: true, options });
    });
  }, []);

  const [inbox, setInbox] = useState<MotionProposal[]>([]);
  const [lastUpdate, setLastUpdate] = useState("");
  const canOperate = useRef(false);
  canOperate.current = connected && !!snapshot && snapshot.safety?.rt_connected !== false;
  useEffect(() => client.installOperator(async (p) => {
    if (!canOperate.current) return false;
    const MOTION_TITLES: Record<string, { title: string; tip?: string }> = {
      "robot/enable": { title: "使能 48V 实机电机", tip: "确认机械臂周围无人且工作空间净空。" },
      "robot/disable": { title: "失能 48V 实机电机", tip: "确认现场人员已托稳机械臂或已处于零位。" },
      "robot/clear_estop": { title: "手动复位急停及故障", tip: "复位仅清除锁存，不会自动恢复旧任务或归位。" },
      "robot/safe_home": { title: "执行机械臂安全归位", tip: "确认运动路径无障碍物。" },
      "robot/gripper": { title: "执行夹爪开合动作" },
      "robot/jog": { title: "执行关节点动" },
      "vision_grasp/execute": { title: "确认执行视觉抓取", tip: "请核对目标物体与抓取路径。" },
      "vision_grasp/pose/move_and_detect": { title: "移至默认观测位姿并识别" },
      "vision_grasp/home_and_detect": { title: "移至观测位姿并识别" },
      "vision_grasp/pose/enter_drag": { title: "开启自由拖动设定观测位姿", tip: "请先轻扶机械臂再确认。" },
      "palm_follow/start": { title: "启动手掌视觉追踪", tip: "保持 0.35m 安全距离，独立窗口弹出后仍会继续运行。" },
      "calib/handeye/auto_start": { title: "启动自动多视角手眼标定", tip: "确认标定板已就位且周围 0.6m 净空。" },
      "calib/handeye/drag/enter": { title: "开启手眼标定自由拖动", tip: "请先轻扶机械臂再确认。" },
      "calib/gravity_comp/enter": { title: "开启重力补偿自由拖动", tip: "请先轻扶机械臂再确认。" },
      "teach/session/open": { title: "开启交互式拖动示教", tip: "请先轻扶机械臂再确认。" },
      "agent/approve": { title: "批准执行任务图" },
      "graph/run": { title: "运行混合任务图" },
      "graph/resume": { title: "继续执行任务图" },
      "graph/step": { title: "单步放行任务图" },
      "sorting/execute": { title: "确认执行批量分拣" },
      "twin/teleop/authorize": { title: "授权 3D 孪生实时控制会话", tip: "请保持本窗口在前台，失焦或断连将自动释放控制。" },
      "control/tcp_pivot/start": { title: "启动 TCP 定点环绕" },
      "impedance/start": { title: "启动笛卡尔阻抗柔顺控制" },
    };
    const { plan, profile, assembly, epoch } = p.detail;
    const meta = MOTION_TITLES[p.path];
    const steps = plan?.nodes.map(n => n.plugin || n.kind).join(" → ");
    const descParts = [
      meta?.tip || "",
      steps ? `流程：${steps}` : `动作：${p.path}`,
      p.query ? `参数：${p.query}` : "",
    ].filter(Boolean);
    const bodyKeys = Object.keys(p.body || {}).filter((k) => k !== "graph");
    if (!plan && bodyKeys.length > 0) {
      descParts.push(`参数摘要：${JSON.stringify(p.body).slice(0, 220)}`);
    }
    const ok = await requestConfirm({
      title: meta?.title || (p.continuous ? "授权当前控制会话" : "确认单次真机操作"),
      badge: "48V REAL · " + p.source, tone: "danger",
      description: descParts.join("\n"),
      checklist: [
        [profile, assembly?.slice(0, 10), "保护版本 " + epoch].filter(Boolean).join(" · "),
        "校验码 " + p.task_version.slice(0, 10) + " · " + p.expires_in_s + " 秒内有效",
        p.continuous === "twin"
          ? "3D 孪生控制需保持窗口在前台；失焦或断连将立即释放。"
          : p.continuous
          ? "连续控制会话：切至独立视觉窗口可正常运行，关闭页面或断连将释放。"
          : "已核对目标、路径和工作区，确认现场可执行",
      ],
      confirmLabel: p.continuous ? "授权当前会话" : "仅执行本次",
    });
    return ok && canOperate.current;
  }), [client, requestConfirm]);

  useEffect(() => {
    if (!connected || snapshot?.backend !== "real") { setInbox([]); return; }
    let active = true;
    const refresh = () => client.motionInbox().then(r => { if (active) setInbox(r.items); })
      .catch(() => { if (active) setInbox([]); });
    void refresh();
    const timer = window.setInterval(refresh, 2000);
    return () => { active = false; window.clearInterval(timer); };
  }, [client, connected, snapshot?.backend]);

  const settleConfirm = useCallback((accepted: boolean) => {
    setConfirmState({ open: false, options: null });
    const resolver = confirmResolverRef.current;
    confirmResolverRef.current = null;
    resolver?.(accepted);
  }, []);

  const reportError = useCallback((context: string, err: unknown) => {
    setUiError(`${context}: ${parseApiErrorMessage(err)}`);
  }, []);

  const runSafe = useCallback(
    async (context: string, fn: () => Promise<unknown>) => {
      try {
        setUiError("");
        return await fn();
      } catch (err) {
        reportError(context, err);
        return null;
      }
    },
    [reportError]
  );

  const execRobotCommand = useCallback(
    async (
      label: string,
      op: "enable" | "disable" | "safe_home" | "estop" | "clear_estop",
      opts?: { disable_on_done?: boolean }
    ) => {
      let res: unknown = null;
      if (op !== "estop" && !canOperate.current) {
        setUiError("工作站离线，无法发送控制命令");
        return null;
      }
      if (op === "clear_estop" && snapshot?.backend === "real") {
        if (!snapshot.safety?.reset_ready) {
          setUiError(snapshot.safety?.reset_blockers?.join(" · ") || "请等待实时层确认复位条件");
          return null;
        }
        // MotionBroker 428 handler shows the single authoritative local confirmation dialog.
      }
      if (op === "disable") {
        setUiError("");
        try {
          res = await client.robotCommand("disable");
        } catch (err) {
          const msg = parseApiErrorMessage(err);
          if (msg.includes("viscous_disable_confirm_required")) {
            const accepted = await requestConfirm({
              title: "确认执行防摔阻尼失能",
              badge: "48V REAL · VISCOUS DISABLE",
              tone: "danger",
              description: "机械臂当前处于抬起位置，系统禁止自动归零。请现场人员先可靠托住机械臂。",
              checklist: [
                "已由现场人员可靠托住机械臂各连杆",
                "周围无人员及障碍物",
                "确认后将执行 500ms 高阻尼缓降并失能电机",
              ],
              confirmLabel: "已托住，执行阻尼失能",
            });
            if (!accepted) return null;
            res = await runSafe(label, () => client.robotCommand("disable", { confirm_viscous_disable: true }));
          } else {
            reportError(label, err);
            return null;
          }
        }
      } else {
        res = await runSafe(label, () => client.robotCommand(op, opts));
      }
      const safety = (res as { safety?: HubStateSnapshot["safety"] } | null)?.safety;
      if (safety) {
        setSnapshot((prev) => (prev ? { ...prev, safety } : prev));
        if (op === "enable" && safety.motors_enabled) {
          setExecutionMode((prev) => (prev === "REAL_DRY_RUN" ? "REAL_AUTO" : prev));
        }
      }
      return res;
    },
    [client, runSafe, requestConfirm, reportError, snapshot?.backend, snapshot?.safety]
  );

  const refreshMetadata = useCallback(async () => {
    try {
      const [pRes, plRes, skRes, mRes, qrRes, mdlRes] = await Promise.all([
        client.getProfiles(),
        client.getPlugins(),
        client.getSkills(),
        client.listMcap(),
        client.getPairingQR(),
        client.getAgentModels(),
      ]);
      setProfiles(pRes.profiles);
      setPlugins(plRes.plugins);
      setSkills(skRes.skills);
      setMcapFiles(mRes.recordings);
      setPairing(qrRes);
      setModelCatalog(mdlRes.models);
      setModelProviders(mdlRes.providers);
      void client.listTeachPaths().then((r) => setTaughtPaths(r.paths ?? [])).catch(() => {});
      if (mdlRes.llm) {
        setLlmFallback(mdlRes.llm);
        setSnapshot((prev) => (prev ? { ...prev, llm: mdlRes.llm } : prev));
      }
    } catch {
      /* gateway warming up */
    }
  }, [client]);

  useEffect(() => {
    void refreshMetadata();
    let lastCommit = 0;
    let lastCriticalKey = "";
    let lastClock = 0;
    const unsub = client.subscribeTelemetry(
      (snap) => {
        if (Date.now() - lastClock > 1000) {
          lastClock = Date.now();
          setLastUpdate(new Date().toLocaleTimeString());
        }
        const now = performance.now();
        const criticalKey = [
          snap.backend,
          snap.mock_sensors,
          snap.safety?.estop_latched,
          snap.safety?.reset_ready,
          snap.safety?.home_status,
          snap.safety?.safety_fault_epoch,
          snap.safety?.m6_fault_latched,
          snap.safety?.watchdog_tripped,
          snap.safety?.can_consecutive_failures,
          snap.safety?.can_error,
          snap.safety?.can_feedback_fresh,
          snap.safety?.gravity_stale,
          snap.safety?.right_guard_reason,
          snap.safety?.bus_released,
          snap.safety?.motors_enabled,
          snap.safety?.active_mode,
          snap.safety?.evdev_active_devices,
          snap.tactile?.sensor_ok,
          snap.recording?.active,
          snap.active_graph?.status,
          snap.active_graph?.current_node_id,
          snap.active_graph?.pending_card?.card_id,
          snap.active_graph?.logs?.length,
          snap.llm?.active_backend,
          snap.llm?.effective_backend,
          snap.llm?.live_llm_ready,
          snap.detected_objects?.length,
          snap.security?.auth_enforced,
          snap.free_teach?.active,
          snap.free_teach?.state,
          snap.free_teach?.frames_recorded,
          snap.free_teach?.gripper_events,
          snap.free_teach?.replay_step,
          snap.palm_follow?.active,
          snap.palm_follow?.following,
          snap.safety?.gripper_limit_reason,
          snap.tactile_guard?.calibration?.detail,
          snap.safety?.home_status,
          snap.twin_teleop?.last_error,
          snap.twin_teleop?.active,
          snap.twin_teleop?.armed,
          snap.twin_teleop?.operator_synced,
          snap.twin_teleop?.preview_valid,
          snap.twin_teleop?.operator_live,
          snap.twin_teleop?.mode,
          snap.twin_teleop?.pivot_state,
          snap.twin_teleop?.pivot_auto_running,
          snap.cartesian_impedance?.active,
          snap.cartesian_impedance?.guard_reason,
          snap.tcp_pivot?.active,
          snap.tcp_pivot?.telemetry?.state,
          snap.tcp_pivot?.telemetry?.stage_label,
          (snap.skill_workspace?.config?.panoramic_viewpoints ?? []).length,
          snap.skill_workspace?.teach_state?.active,
          snap.skill_workspace?.handover_waiting,
          snap.sorting_session?.status,
          (snap.sorting_session?.config?.zones ?? []).length,
          (snap.sorting_session?.plan as { plan_items?: unknown[]; items?: unknown[] } | null | undefined)?.plan_items?.length ??
            snap.sorting_session?.plan?.items?.length ??
            0,
          snap.eskf_tracking?.frame_seq,
          snap.eskf_tracking?.tracking_state,
          snap.eskf_tracking?.display_mode,
          snap.eskf_tracking?.layers?.join(","),
          snap.eskf_tracking?.last_error,
          snap.skill_workspace?.progress?.progress,
          snap.skill_workspace?.progress?.phase,
          snap.skill_workspace?.progress?.message,
          snap.tactile_guard?.config?.force_tier,
          snap.tactile_guard?.incident?.first?.reason_code,
          snap.handeye_session?.anchor_recorded,
          snap.handeye_session?.anchor_previewed,
          snap.handeye_session?.intrinsics_ready,
          snap.skill_workspace?.config?.updated_at,
          snap.eskf_tracking?.running,
          snap.eskf_tracking?.tracks?.length,
          snap.mit_autotune?.running,
          snap.mit_autotune?.applied,
          snap.tactile_calib_session?.active,
          snap.tactile_calib_session?.step,
          snap.gripper_check_session?.running,
          snap.gripper_check_session?.ok,
          (snap.cameras ?? [])
            .map((c) => `${c.cam_id}:${c.camera_error}:${c.warming}:${c.active ? 1 : 0}:${c.awaiting_selection ? 1 : 0}:${c.device ?? ""}`)
            .join("|"),
        ].join("|");
        // Immediate commit on any critical state transition; throttle routine 20Hz telemetry to ~7Hz for high-Hz UI scroll
        if (criticalKey !== lastCriticalKey || now - lastCommit >= 140) {
          lastCriticalKey = criticalKey;
          lastCommit = now;
          setSnapshot((prev) => {
            if (!prev) return snap;
            return {
              ...snap,
              skill_workspace: snap.skill_workspace !== undefined ? snap.skill_workspace : prev.skill_workspace,
              sorting_session: snap.sorting_session !== undefined ? snap.sorting_session : prev.sorting_session,
              eskf_tracking: snap.eskf_tracking !== undefined ? snap.eskf_tracking : prev.eskf_tracking,
              mit_autotune: snap.mit_autotune !== undefined ? snap.mit_autotune : prev.mit_autotune,
              tactile_calib_session:
                snap.tactile_calib_session !== undefined ? snap.tactile_calib_session : prev.tactile_calib_session,
              gripper_check_session:
                snap.gripper_check_session !== undefined ? snap.gripper_check_session : prev.gripper_check_session,
            };
          });
        }
      },
      (ok) => {
        setConnected(ok);
        if (!ok) {
          canOperate.current = false;
          setSnapshot(null);
          settleConfirm(false);
        }
        if (ok && !prevConnectedRef.current) {
          void refreshMetadata();
        }
        prevConnectedRef.current = ok;
      }
    );
    return unsub;
  }, [client, refreshMetadata]);

  useEffect(() => {
    const onOpenGrip = () => {
      void runSafe("打开夹爪", () => client.openGripper());
    };
    window.addEventListener("rebot:open-gripper", onOpenGrip);
    return () => window.removeEventListener("rebot:open-gripper", onOpenGrip);
  }, [client, runSafe]);

  // Never allow SIM_RUN when connected to real 48V B601-RS hardware backend
  useEffect(() => {
    if (snapshot?.backend === "real" && executionMode === "SIM_RUN") {
      setExecutionMode("REAL_DRY_RUN");
    }
  }, [snapshot?.backend, executionMode]);

  // Auto-open Digital Twin panel when Cartesian impedance enters active state (from skills, chat, or API)
  const prevImpActiveRef = useRef<boolean>(false);
  useEffect(() => {
    const active = Boolean(snapshot?.cartesian_impedance?.active);
    if (active && !prevImpActiveRef.current) {
      openPanel("twin");
    }
    prevImpActiveRef.current = active;
  }, [snapshot?.cartesian_impedance?.active, openPanel]);

  // Auto-open Digital Twin panel when L0 TCP_PIVOT enters active state
  const prevPivotActiveRef = useRef<boolean>(false);
  useEffect(() => {
    const active = Boolean(snapshot?.tcp_pivot?.active);
    if (active && !prevPivotActiveRef.current) {
      openPanel("twin");
    }
    prevPivotActiveRef.current = active;
  }, [snapshot?.tcp_pivot?.active, openPanel]);

  // Global hotkeys: E-STOP (F12 / Pause) & Palm-Tracking Pause/Resume (Space / G)
  useEffect(() => {
    const onGlobalKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "F12" || ev.key === "Pause") {
        ev.preventDefault();
        ev.stopPropagation();
        void execRobotCommand("全局急停", "estop");
        return;
      }
      const palm = palmStateRef.current;
      if (
        palm?.active &&
        !ev.ctrlKey &&
        !ev.altKey &&
        !ev.metaKey &&
        (ev.code === "Space" || ev.key === " " || ev.key.toLowerCase() === "g")
      ) {
        const target = (ev.target as HTMLElement | null) || (document.activeElement as HTMLElement | null);
        const tag = target?.tagName?.toUpperCase() || "";
        const inputType = tag === "INPUT" ? ((target as HTMLInputElement).type || "text").toLowerCase() : "";
        const isEditable =
          tag === "TEXTAREA" ||
          tag === "SELECT" ||
          Boolean(target?.isContentEditable) ||
          (tag === "INPUT" && !["range", "checkbox", "radio", "button", "submit", "reset"].includes(inputType));
        if (isEditable) return;

        ev.preventDefault();
        ev.stopPropagation();
        if (ev.repeat) return;
        const nowMs = performance.now();
        if (nowMs - lastSpaceToggleRef.current < 250) return;
        lastSpaceToggleRef.current = nowMs;

        const nextFollowing = !palm.following;
        palmStateRef.current = { ...palm, following: nextFollowing };
        setSnapshot((prev) =>
          prev?.palm_follow ? { ...prev, palm_follow: { ...prev.palm_follow, following: nextFollowing } } : prev
        );
        void client
          .togglePalmFollowV14(nextFollowing)
          .then((res) => {
            if (res?.palm_follow) {
              palmStateRef.current = res.palm_follow;
              setSnapshot((prev) => (prev ? { ...prev, palm_follow: res.palm_follow } : prev));
            }
          })
          .catch((err) => reportError(nextFollowing ? "恢复手掌跟随" : "暂停手掌跟随", err));
      } else if (
        !palm?.active &&
        !ev.ctrlKey &&
        !ev.altKey &&
        !ev.metaKey &&
        (ev.code === "Space" || ev.key === " ") &&
        handeyeDragActiveRef.current
      ) {
        const target = (ev.target as HTMLElement | null) || (document.activeElement as HTMLElement | null);
        const tag = target?.tagName?.toUpperCase() || "";
        const inputType = tag === "INPUT" ? ((target as HTMLInputElement).type || "text").toLowerCase() : "";
        const isEditable =
          tag === "TEXTAREA" ||
          tag === "SELECT" ||
          Boolean(target?.isContentEditable) ||
          (tag === "INPUT" && !["range", "checkbox", "radio", "button", "submit", "reset"].includes(inputType));
        if (isEditable) return;

        ev.preventDefault();
        ev.stopPropagation();
        if (ev.repeat) return;
        const nowMs = performance.now();
        if (nowMs - lastSpaceToggleRef.current < 350) return;
        lastSpaceToggleRef.current = nowMs;

        const sess = handeyeSessionRef.current;
        const heCard = latestHandEyeCardRef.current;
        const camId = sess?.cam_id || "wrist_rgbd";
        const mode = sess?.mode || "eye_in_hand";
        if (heCard) {
          setCardStatuses((prev) => ({
            ...prev,
            [heCard.card_id]: { tone: "info", text: `正在按 Space 采集 ${camId} 当前姿态样本…`, busy: true },
          }));
        }
        void client
          .captureHandEyeSample({
            cam_id: camId,
            mode,
            marker_size_m: sess?.marker_size_m ?? 0.05,
            aruco_dict: sess?.aruco_dict ?? "DICT_4X4_50",
          })
          .then((res) => {
            if (res.handeye_session) {
              setSnapshot((prev) => (prev ? { ...prev, handeye_session: res.handeye_session } : prev));
            }
            const cnt = res.companion.calib_sample_counts_by_cam?.[camId] ?? res.companion.calib_sample_count ?? 0;
            const validCnt = res.companion.aruco_detected_counts_by_cam?.[camId] ?? 0;
            if (heCard) {
              setCardStatuses((prev) => ({
                ...prev,
                [heCard.card_id]: {
                  tone: res.marker_detected ? "ok" : "warn",
                  text: res.marker_detected
                    ? `✅ Space 已采第 ${cnt} 组（有效 ${validCnt}/4）· ArUco 检出`
                    : `⚠️ Space 已采第 ${cnt} 组，但未检测到 ArUco 板`,
                  busy: false,
                },
              }));
            }
          })
          .catch((err) => {
            if (heCard) {
              setCardStatuses((prev) => ({
                ...prev,
                [heCard.card_id]: { tone: "danger", text: parseApiErrorMessage(err), busy: false },
              }));
            }
          });
      } else if (
        teachStateRef.current?.state === "armed" ||
        (teachStateRef.current?.state === "recording" && !teachStateRef.current?.legacy_mode) ||
        teachStateRef.current?.state === "paused" ||
        teachStateRef.current?.state === "replaying" ||
        teachStateRef.current?.state === "replay_paused"
      ) {
        const target = (ev.target as HTMLElement | null) || (document.activeElement as HTMLElement | null);
        const tag = target?.tagName?.toUpperCase() || "";
        const inputType = tag === "INPUT" ? ((target as HTMLInputElement).type || "text").toLowerCase() : "";
        const isEditable =
          tag === "TEXTAREA" ||
          tag === "SELECT" ||
          Boolean(target?.isContentEditable) ||
          (tag === "INPUT" && !["range", "checkbox", "radio", "button", "submit", "reset"].includes(inputType));
        if (!isEditable && !ev.ctrlKey && !ev.altKey && !ev.metaKey) {
          const tState = teachStateRef.current?.state;
          const isSpace = ev.code === "Space" || ev.key === " ";
          const isEnter = ev.code === "Enter" || ev.code === "NumpadEnter" || ev.key === "Enter";
          const isKeyG = ev.code === "KeyG" || ev.key.toLowerCase() === "g";
          const isEsc = ev.key === "Escape";
          if (tState === "armed" || tState === "recording" || tState === "paused") {
            if (isSpace || isEnter || isKeyG) {
              ev.preventDefault();
              ev.stopPropagation();
              if (ev.repeat) return;
              const reqPromise = isSpace
                ? client.toggleTeachSession("web_ui")
                : isKeyG
                ? client.toggleTeachGripper("web_ui")
                : client.finishTeachSession("web_ui");
              void reqPromise
                .then((res) => {
                  if (res?.free_teach) {
                    teachStateRef.current = res.free_teach;
                    setSnapshot((prev) => (prev ? { ...prev, free_teach: res.free_teach } : prev));
                  }
                })
                .catch((err) => reportError("拖动示教快捷键", err));
            }
          } else if (tState === "replaying" || tState === "replay_paused") {
            if (isSpace || isEsc) {
              ev.preventDefault();
              ev.stopPropagation();
              if (ev.repeat) return;
              const reqPromise = isSpace
                ? client.toggleTeachReplayPause("web_ui")
                : client.stopTeachReplay("web_ui");
              void reqPromise
                .then((res) => {
                  if (res?.free_teach) {
                    teachStateRef.current = res.free_teach;
                    setSnapshot((prev) => (prev ? { ...prev, free_teach: res.free_teach } : prev));
                  }
                })
                .catch((err) => reportError("示教回放快捷键", err));
            }
          }
        }
      } else if (
        !palm?.active &&
        !ev.ctrlKey &&
        !ev.altKey &&
        !ev.metaKey &&
        (ev.code === "Space" || ev.key === " ") &&
        (gravityCompActiveRef.current || latestGravityCardRef.current !== null)
      ) {
        const target = (ev.target as HTMLElement | null) || (document.activeElement as HTMLElement | null);
        const tag = target?.tagName?.toUpperCase() || "";
        const inputType = tag === "INPUT" ? ((target as HTMLInputElement).type || "text").toLowerCase() : "";
        const isEditable =
          tag === "TEXTAREA" ||
          tag === "SELECT" ||
          Boolean(target?.isContentEditable) ||
          (tag === "INPUT" && !["range", "checkbox", "radio", "button", "submit", "reset"].includes(inputType));
        if (isEditable) return;

        ev.preventDefault();
        ev.stopPropagation();
        if (ev.repeat) return;
        const nowMs = performance.now();
        if (nowMs - lastSpaceToggleRef.current < 250) return;
        lastSpaceToggleRef.current = nowMs;

        const targetCard = latestGravityCardRef.current;
        const wasActive = gravityCompActiveRef.current;
        if (wasActive) {
          gravityCompActiveRef.current = false;
          if (targetCard) {
            setCardStatuses((prev) => ({
              ...prev,
              [targetCard.card_id]: { tone: "info", text: "正在按 Space 原地锁紧当前位姿…", busy: true },
            }));
          }
          void client
            .exitGravityCompTest()
            .then((gst) => {
              setSnapshot((prev) => (prev ? { ...prev, gravity_comp_test: gst } : prev));
              if (targetCard) {
                setCardStatuses((prev) => ({
                  ...prev,
                  [targetCard.card_id]: { tone: "ok", text: "✅ 已按 Space 原地平滑锁紧（HOLD_GRAVITY，不下坠）", busy: false },
                }));
              }
            })
            .catch((err) => {
              if (targetCard) {
                setCardStatuses((prev) => ({
                  ...prev,
                  [targetCard.card_id]: { tone: "danger", text: parseApiErrorMessage(err), busy: false },
                }));
              }
              reportError("Space 锁紧重力补偿", err);
            });
        } else {
          if (targetCard) {
            setCardStatuses((prev) => ({
              ...prev,
              [targetCard.card_id]: { tone: "info", text: "正在按 Space 开启纯重力补偿零刚度状态…", busy: true },
            }));
          }
          void client
            .enterGravityCompTest()
            .then((gst) => {
              gravityCompActiveRef.current = Boolean(gst.active);
              setSnapshot((prev) => (prev ? { ...prev, gravity_comp_test: gst } : prev));
              if (targetCard) {
                setCardStatuses((prev) => ({
                  ...prev,
                  [targetCard.card_id]: {
                    tone: "ok",
                    text: "🟢 已开启纯重力补偿（请轻扶机械臂移动至不同姿态并松手观察，按 Space 原地锁紧）",
                    busy: false,
                  },
                }));
              }
            })
            .catch((err) => {
              if (targetCard) {
                setCardStatuses((prev) => ({
                  ...prev,
                  [targetCard.card_id]: { tone: "danger", text: parseApiErrorMessage(err), busy: false },
                }));
              }
            });
        }
      } else if (
        !palm?.active &&
        !handeyeDragActiveRef.current &&
        !gravityCompActiveRef.current &&
        (tcpPivotStateRef.current?.active ||
          (twinStateRef.current?.active && twinStateRef.current.mode === "TCP_PIVOT"))
      ) {
        const l0Active = Boolean(tcpPivotStateRef.current?.active);
        const l0Piv = tcpPivotStateRef.current;
        const twin = twinStateRef.current;
        const pState = l0Active
          ? (l0Piv?.telemetry?.state ?? "IDLE")
          : (twin?.pivot_state ?? (twin?.pivot_auto_running ? "RUNNING" : "IDLE"));
        const pat = l0Active
          ? (l0Piv?.config?.pattern ?? "multi_pose_medley")
          : (twin?.pivot_pattern ?? "multi_pose_medley");
        const isSpace = !ev.ctrlKey && !ev.altKey && !ev.metaKey && (ev.code === "Space" || ev.key === " ");
        const isEsc = !ev.ctrlKey && !ev.altKey && !ev.metaKey && ev.key === "Escape";
        if (isSpace || isEsc) {
          const target = (ev.target as HTMLElement | null) || (document.activeElement as HTMLElement | null);
          const tag = target?.tagName?.toUpperCase() || "";
          const inputType = tag === "INPUT" ? ((target as HTMLInputElement).type || "text").toLowerCase() : "";
          const isEditable =
            tag === "TEXTAREA" ||
            tag === "SELECT" ||
            Boolean(target?.isContentEditable) ||
            (tag === "INPUT" && !["range", "checkbox", "radio", "button", "submit", "reset"].includes(inputType));
          if (isSpace && !isEditable && pat !== "manual" && pState !== "STOPPING") {
            ev.preventDefault();
            ev.stopPropagation();
            if (ev.repeat) return;
            const nowMs = performance.now();
            if (nowMs - lastSpaceToggleRef.current < 250) return;
            lastSpaceToggleRef.current = nowMs;
            if (l0Active) {
              void client
                .toggleTcpPivotControl()
                .then((res) => {
                  tcpPivotStateRef.current = res;
                  setSnapshot((prev) => (prev ? { ...prev, tcp_pivot: res } : prev));
                })
                .catch((err) => reportError("暂停 / 继续 TCP 定点巡游", err));
            } else {
              void client
                .toggleTcpPivotPause()
                .then((res) => {
                  if (res?.twin_teleop) {
                    twinStateRef.current = res.twin_teleop;
                    setSnapshot((prev) => (prev ? { ...prev, twin_teleop: res.twin_teleop } : prev));
                  }
                })
                .catch((err) => reportError("暂停 / 继续 TCP 定点巡游", err));
            }
          } else if (
            isEsc &&
            !modalOpenRef.current &&
            (l0Active || pState === "RUNNING" || pState === "PAUSED" || twin?.pivot_auto_running)
          ) {
            ev.preventDefault();
            ev.stopPropagation();
            if (ev.repeat) return;
            if (l0Active) {
              void client
                .stopTcpPivotControl(true)
                .then((res) => {
                  tcpPivotStateRef.current = res;
                  setSnapshot((prev) => (prev ? { ...prev, tcp_pivot: res } : prev));
                })
                .catch((err) => reportError("停止 TCP 定点巡游并回正", err));
            } else {
              void client
                .stopTcpPivot(true)
                .then((res) => {
                  if (res?.twin_teleop) {
                    twinStateRef.current = res.twin_teleop;
                    setSnapshot((prev) => (prev ? { ...prev, twin_teleop: res.twin_teleop } : prev));
                  }
                })
                .catch((err) => reportError("停止 TCP 定点巡游并回正", err));
            }
          }
        }
      }
    };
    const sendClientLog = (level: string, source: string, message: string, detail?: unknown) => {
      try {
        void fetch("/api/logs/client", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ level, source, message, detail }),
          keepalive: true,
        }).catch(() => {});
      } catch {
        /* ignore */
      }
    };
    const onWinError = (ev: ErrorEvent) => {
      if (ev.message && ev.message.includes("ResizeObserver loop")) return;
      sendClientLog("ERROR", "window.onerror", ev.message || "Unhandled JS error", {
        filename: ev.filename,
        lineno: ev.lineno,
        colno: ev.colno,
      });
    };
    const onUnhandledRej = (ev: PromiseRejectionEvent) => {
      sendClientLog("ERROR", "unhandledrejection", String(ev.reason || "Unhandled promise rejection"));
    };
    window.addEventListener("keydown", onGlobalKeyDown, { capture: true });
    window.addEventListener("error", onWinError);
    window.addEventListener("unhandledrejection", onUnhandledRej);
    return () => {
      window.removeEventListener("keydown", onGlobalKeyDown, { capture: true });
      window.removeEventListener("error", onWinError);
      window.removeEventListener("unhandledrejection", onUnhandledRej);
    };
  }, [client, execRobotCommand, reportError]);

  const handleModeChange = useCallback(
    (nextMode: ExecutionMode) => {
      const isReal = snapshot?.backend === "real";
      if (isReal && nextMode === "SIM_RUN") {
        setUiError("当前已连接 48V 真机后端，禁止切换至 Sim 模式（请选择 Dry-Run / Step / Auto）");
        return;
      }
      if (isReal && (nextMode === "REAL_STEP" || nextMode === "REAL_AUTO") && executionMode !== nextMode) {
        void (async () => {
          const accepted = await requestConfirm(
            nextMode === "REAL_AUTO"
              ? {
                  title: "切换至「Auto 真机连续自动执行」模式",
                  badge: "48V REAL · AUTO",
                  tone: "danger",
                  description: "连续自动模式下，已批准的任务节点将直接下发至 48V B601-RS 实机执行。",
                  checklist: [
                    "确认机械臂工作区 0.6 m 内净空无障碍物",
                    "已完成零点（HOME）与手眼/夹爪标定",
                    "手边已备好物理/键盘急停（F12 / 左侧红色 E-STOP）",
                  ],
                  confirmLabel: "确认切换至 Auto",
                }
              : {
                  title: "切换至「Step 真机单步审批」模式",
                  badge: "48V REAL · STEP",
                  tone: "warning",
                  description: "单步审批模式下，每个真机运动节点执行前均会暂停并弹出人工确认卡片。",
                  checklist: [
                    "确认机械臂周围安全净空",
                    "手边备好急停（F12 / 左侧红色 E-STOP）",
                  ],
                  confirmLabel: "确认切换至 Step",
                }
          );
          if (!accepted) return;
          setUiError("");
          setExecutionMode(nextMode);
        })();
        return;
      }
      setUiError("");
      setExecutionMode(nextMode);
    },
    [snapshot?.backend, executionMode, requestConfirm]
  );

  const lastMessageId = messages[messages.length - 1]?.id;
  useEffect(() => {
    const el = chatListRef.current;
    if (!el) return;
    const rafId = window.requestAnimationFrame(() => {
      el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [
    messages.length,
    lastMessageId,
    snapshot?.active_graph?.pending_card?.card_id,
    snapshot?.active_graph?.pending_card?.title,
    yahboomHelpOpen,
    snapshot?.voice?.yahboom_awake,
    voiceListening,
  ]);

  const ensureRealMotorsEnabled = useCallback(
    (targetGraph: HybridTaskGraphSpec | null | undefined, mode: ExecutionMode): boolean => {
      if (snapshot?.backend !== "real") return true;
      if (mode === "REAL_DRY_RUN" || mode === "SIM_RUN") return true;
      const nodes = targetGraph?.nodes ?? [];
      const hasMotion =
        nodes.length === 0 ||
        nodes.some((n) => {
          const p = n.plugin || "";
          if (p === "teleop.digital_twin_v15" && (n.params?.action ?? "open") === "open") {
            return false;
          }
          if (p === "visual_servo.palm_follow_v14" && Boolean(n.params?.virtual_preview)) {
            return false;
          }
          return (
            p.startsWith("teleop.") ||
            p.startsWith("visual_servo.") ||
            p.startsWith("grasp.") ||
            p.startsWith("force.") ||
            p.startsWith("vla.") ||
            p.startsWith("rl.") ||
            (p === "calibration.dynamic_sdp_sysid" && (n.params?.phase ?? "preflight") !== "preflight") ||
            p === "calibration.auto_gravity_friction" ||
            p === "calibration.gravity_comp_test" ||
            p === "calibration.auto_handeye" ||
            p === "calibration.autotune_mit" ||
            p === "calibration.mit_gain_autotuner" ||
            p === "calibration.gripper_tactile_self_check"
          );
        });
      if (!hasMotion) return true;
      if (snapshot?.safety?.estop_latched || snapshot?.safety?.m6_fault_latched) {
        setUiError("48V 安全急停/过流锁存中：请先点击左侧安全栏「解除急停」恢复，再执行实机运动！");
        return false;
      }
      if (!snapshot?.safety?.motors_enabled) {
        setUiError(
          "48V 实机电机未使能：请先点击左侧安全栏绿色「使能」按钮（待顶部变为 HOLD_GRAVITY），然后再点「批准执行 / 运行」！"
        );
        return false;
      }
      return true;
    },
    [snapshot?.backend, snapshot?.safety?.estop_latched, snapshot?.safety?.m6_fault_latched, snapshot?.safety?.motors_enabled]
  );

  const sendChat = async (text?: string) => {
    const msg = (text ?? chatInput).trim();
    if (!msg || chatBusy) return;
    const options={...agentOptions,request_id:agentId(),panel:activePanel||"",control:lastControl.current,draft:draftContext.current};
    setAgentOptions({...agentOptions,cloud:false,web:false,share:false,image:"",attachment:""});
    setChatInput("");
    const assistantTempId = `stream_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    setMessages((prev) => [
      ...prev,
      { id: `u_${Date.now()}`, role: "user", content: msg },
      {
        id: assistantTempId,
        role: "assistant",
        content: "",
        streaming: true,
        statusText: "正在感知工作站状态并推理…",
        thinking: "",
        traceSteps: [],
      },
    ]);
    setChatBusy(true);

    const updateStreamMsg = (updater: (cur: ChatEntry) => ChatEntry) => {
      setMessages((prev) => prev.map((m) => (m.id === assistantTempId ? updater(m) : m)));
    };

    try {
      const res: AgentTurnResponse = await client.chatStream(msg, executionMode, (ev: AgentStreamEvent) => {
        if (ev.type === "status") {
          updateStreamMsg((cur) => ({ ...cur, statusText: ev.text }));
        } else if (ev.type === "thought") {
          updateStreamMsg((cur) => ({ ...cur, thinking: (cur.thinking || "") + ev.delta }));
        } else if (ev.type === "tool_start") {
          updateStreamMsg((cur) => ({
            ...cur,
            traceSteps: [...(cur.traceSteps || []), ev.step],
          }));
        } else if (ev.type === "tool_result") {
          updateStreamMsg((cur) => {
            const list = [...(cur.traceSteps || [])];
            const idx = list.findIndex((s) => s.id === ev.step.id);
            if (idx >= 0) list[idx] = ev.step;
            else list.push(ev.step);
            return { ...cur, traceSteps: list };
          });
        } else if (ev.type === "token") {
          updateStreamMsg((cur) => ({ ...cur, content: cur.content + ev.delta }));
        } else if (ev.type === "token_reset") {
          updateStreamMsg((cur) => ({ ...cur, content: "" }));
        } else if (ev.type === "card") {
          updateStreamMsg((cur) => ({ ...cur, card: ev.card }));
          if (ev.card.card_type === "VisualGraspCard" || ev.card.card_id.startsWith("wizard_grasp_")) {
            openPanel("monitor");
          } else if (
            ev.card.card_type === "TactileCalibCard" ||
            ev.card.card_id.startsWith("tactile_calib_")
          ) {
            openPanel("calib");
            setTactileFocusRequest((v) => v + 1);
          } else if (ev.card.card_id.startsWith("wizard_he_")) {
            openPanel("calib");
          }
        } else if (ev.type === "graph") {
          setGraph(ev.graph);
          updateStreamMsg((cur) => ({ ...cur, graph: ev.graph }));
        }
      },undefined,options);

      if (res.proposed_graph) {
        setGraph(res.proposed_graph);
      }
      const resOpenPanel = res.extra?.mode ? undefined : res.extra?.open_panel;
      if (resOpenPanel === "twin" || res.reflex_action === "visual_grasp_twin_rehearse") {
        setRehearsalProgress(0);
        setRehearsalPlaying(true);
        openPanel("twin");
      } else if (
        resOpenPanel === "monitor" ||
        res.approval_card?.card_type === "VisualGraspCard" ||
        res.approval_card?.card_id.startsWith("wizard_grasp_")
      ) {
        openPanel("monitor");
      } else if (
        resOpenPanel === "calib" ||
        res.approval_card?.card_type === "TactileCalibCard" ||
        res.approval_card?.card_id.startsWith("tactile_calib_") ||
        res.approval_card?.card_id.startsWith("wizard_he_")
      ) {
        openPanel("calib");
        if (
          res.extra?.calib_focus === "tactile" ||
          res.approval_card?.card_type === "TactileCalibCard" ||
          res.approval_card?.card_id.startsWith("tactile_calib_")
        ) {
          setTactileFocusRequest((v) => v + 1);
        }
      }
      updateStreamMsg((cur) => ({
        ...cur,
        id: res.turn_id || cur.id, extra:res.extra,
        streaming: false,
        statusText: "",
        content: res.reply || cur.content,
        tier: res.tier,
        backend: res.backend_used,
        latencyMs: res.latency_ms,
        failover: res.failover_reason,
        card: res.approval_card ?? cur.card,
        graph: res.proposed_graph ?? cur.graph,
        traceSteps: res.trace_steps && res.trace_steps.length > 0 ? res.trace_steps : cur.traceSteps,
        thinking: res.thinking || cur.thinking,
      }));
    } catch (streamErr) {
      // Fallback gracefully to synchronous /api/agent/chat if SSE stream interrupted
      try {
        const res: AgentTurnResponse = await client.chat(msg, executionMode,options);
        if (res.proposed_graph) {
          setGraph(res.proposed_graph);
        }
        const fbOpenPanel = res.extra?.mode ? undefined : res.extra?.open_panel;
        if (fbOpenPanel === "twin" || res.reflex_action === "visual_grasp_twin_rehearse") {
          setRehearsalProgress(0);
          setRehearsalPlaying(true);
          openPanel("twin");
        } else if (
          fbOpenPanel === "monitor" ||
          res.approval_card?.card_type === "VisualGraspCard" ||
          res.approval_card?.card_id.startsWith("wizard_grasp_")
        ) {
          openPanel("monitor");
        } else if (
          fbOpenPanel === "calib" ||
          res.approval_card?.card_type === "TactileCalibCard" ||
          res.approval_card?.card_id.startsWith("tactile_calib_") ||
          res.approval_card?.card_id.startsWith("wizard_he_")
        ) {
          openPanel("calib");
          if (
            res.extra?.calib_focus === "tactile" ||
            res.approval_card?.card_type === "TactileCalibCard" ||
            res.approval_card?.card_id.startsWith("tactile_calib_")
          ) {
            setTactileFocusRequest((v) => v + 1);
          }
        }
        updateStreamMsg((cur) => ({
          ...cur,
          id: res.turn_id || cur.id, extra:res.extra,
          streaming: false,
          statusText: "",
          content: res.reply,
          tier: res.tier,
          backend: res.backend_used,
          latencyMs: res.latency_ms,
          failover: res.failover_reason,
          card: res.approval_card,
          graph: res.proposed_graph,
          traceSteps: res.trace_steps ?? cur.traceSteps,
          thinking: res.thinking || cur.thinking,
        }));
      } catch (err) {
        updateStreamMsg((cur) => ({
          ...cur,
          streaming: false,
          statusText: "",
          content: cur.content || `请求失败: ${String(err || streamErr)}`,
          tier: "error",
        }));
      }
    } finally {
      setChatBusy(false);
    }
  };

  // Mirror incoming physical hardware voice events (Yahboom CI1302 / USB mic / Mobile mic) into Agent Chat
  useEffect(() => {
    if (!snapshot?.voice) return;
    const events = snapshot.voice.recent_events ?? [];
    if (seenVoiceEventsRef.current === null) {
      seenVoiceEventsRef.current = new Set(events.map((e) => `${e.ts}:${e.source}:${e.transcript}`));
      return;
    }
    if (events.length === 0) return;
    const fresh = [...events].reverse().filter((e) => {
      const key = `${e.ts}:${e.source}:${e.transcript}`;
      if (seenVoiceEventsRef.current!.has(key)) return false;
      seenVoiceEventsRef.current!.add(key);
      return e.source !== "desktop_web_mic";
    });
    if (fresh.length === 0) return;
    for (const ev of fresh) {
      const agTurn = ev.agent_turn as
        | { tier?: string; backend_used?: string; approval_card?: UICardSchema | null; proposed_graph?: HybridTaskGraphSpec | null }
        | null
        | undefined;
      if (agTurn?.proposed_graph) {
        setGraph(agTurn.proposed_graph);
      }
      const srcTag = ev.source === "usb_serial_module" ? "🎙 [Yahboom]" : ev.source === "mobile_mic" ? "🎙 [手机]" : "🎙 [麦阵]";
      setMessages((prev) => [
        ...prev,
        { id: `vh_u_${ev.ts}_${Math.random().toString(36).slice(2, 6)}`, role: "user", content: `${srcTag} ${ev.transcript || "(硬件语音帧)"}` },
        {
          id: `vh_a_${ev.ts}_${Math.random().toString(36).slice(2, 6)}`,
          role: "assistant",
          content: ev.reply,
          tier: ev.intercepted_safety ? `voice_safety:${ev.safety_action}` : agTurn?.tier || "voice",
          backend: ev.bypassed_llm ? "voice_reflex" : agTurn?.backend_used || ev.source,
          latencyMs: ev.latency_ms,
          card: agTurn?.approval_card ?? null,
          graph: agTurn?.proposed_graph ?? null,
        },
      ]);
    }
  }, [snapshot?.voice?.recent_events]);

  const sendVoiceCommand = async (spokenText: string) => {
    const clean = spokenText.trim();
    if (!clean) return;
    setMessages((prev) => [...prev, { id: `vu_${Date.now()}`, role: "user", content: `🎙 ${clean}` }]);
    try {
      const res = await client.sendVoiceUtterance({
        text: clean,
        source: "desktop_web_mic",
        execution_mode: executionMode,
      });
      if (res.agent_turn?.proposed_graph) {
        setGraph(res.agent_turn.proposed_graph);
      }
      setMessages((prev) => [
        ...prev,
        {
          id: `va_${Date.now()}`,
          role: "assistant",
          content: res.reply,
          tier: res.intercepted_safety ? `voice_safety:${res.safety_action}` : res.agent_turn?.tier || "voice",
          backend: res.bypassed_llm ? "voice_reflex" : res.agent_turn?.backend_used || "voice",
          latencyMs: res.latency_ms,
          card: res.agent_turn?.approval_card ?? null,
          graph: res.agent_turn?.proposed_graph ?? null,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { id: `ve_${Date.now()}`, role: "assistant", content: `语音指令处理失败: ${String(err)}`, tier: "error" },
      ]);
    }
  };

  const triggerDesktopMic = () => {
    // If actively recording desktop PCM audio, stop and upload immediately
    if (voiceCaptureRef.current) {
      const stopper = voiceCaptureRef.current;
      voiceCaptureRef.current = null;
      void stopper.stop();
      return;
    }
    if (chatInput.trim()) {
      const t = chatInput.trim();
      setChatInput("");
      void sendVoiceCommand(t);
      return;
    }

    const winAny = window as unknown as {
      __REBOT_QT_WEBENGINE__?: boolean;
      __REBOT_DESKTOP_ENGINE__?: string;
      SpeechRecognition?: new () => unknown;
      webkitSpeechRecognition?: new () => unknown;
    };
    const isQtWebEngine =
      Boolean(winAny.__REBOT_QT_WEBENGINE__) || winAny.__REBOT_DESKTOP_ENGINE__ === "qt6-chromium-high-hz";
    const asrBackend = snapshot?.voice?.asr_backend || "faster_whisper";
    const yahboomAd = (snapshot?.voice?.adapters ?? []).find((a) => a.name === "yahboom_ci1302");

    // Prefer safe local PCM16 recording -> backend faster-whisper/vosk whenever installed (works in Qt6 WebEngine & all browsers)
    if (asrBackend !== "deterministic_fallback" && navigator.mediaDevices?.getUserMedia) {
      setVoiceListening(true);
      setVoiceElapsedS(0);
      setVoiceLevelPct(0);
      void (async () => {
        try {
          const audioConstraint: MediaTrackConstraints = {
            echoCancellation: false,
            noiseSuppression: false,
            autoGainControl: true,
            ...(selectedMicId ? { deviceId: { ideal: selectedMicId } } : {}),
          };
          const stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraint });
          // Refresh microphone device list after permission is granted so real labels are visible
          try {
            const devs = await navigator.mediaDevices.enumerateDevices();
            const inputs = devs
              .filter((d) => d.kind === "audioinput")
              .map((d, idx) => ({
                deviceId: d.deviceId,
                label: d.label || `麦克风 #${idx + 1}`,
              }));
            if (inputs.length > 0) setMicDevices(inputs);
          } catch {
            /* ignore */
          }
          const AudioCtx =
            window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
          const audioCtx = new AudioCtx();
          const source = audioCtx.createMediaStreamSource(stream);
          const processor = audioCtx.createScriptProcessor(2048, 1, 1);
          const silentGain = audioCtx.createGain();
          silentGain.gain.value = 0; // Keep ScriptProcessor ticking without playing mic audio back through speakers
          const chunks: Float32Array[] = [];
          let lastMeterTs = 0;
          processor.onaudioprocess = (ev) => {
            const buf = new Float32Array(ev.inputBuffer.getChannelData(0));
            chunks.push(buf);
            const now = performance.now();
            if (now - lastMeterTs >= 65) {
              lastMeterTs = now;
              let sumSq = 0;
              for (let i = 0; i < buf.length; i++) sumSq += buf[i] * buf[i];
              const rms = Math.sqrt(sumSq / Math.max(1, buf.length));
              // Logarithmic visual scale so soft speech (rms=0.005) still clearly moves the meter
              const pct = rms <= 1e-5 ? 0 : Math.max(2, Math.min(100, Math.round((Math.log10(rms) + 3.6) * 32)));
              setVoiceLevelPct(pct);
            }
          };
          source.connect(processor);
          processor.connect(silentGain);
          silentGain.connect(audioCtx.destination);

          let finalized = false;
          const tStart = Date.now();
          const tickTimer = window.setInterval(() => {
            const sec = Math.floor((Date.now() - tStart) / 1000);
            setVoiceElapsedS(sec);
            if (sec >= 15 && voiceCaptureRef.current) {
              const s = voiceCaptureRef.current;
              voiceCaptureRef.current = null;
              void s.stop();
            }
          }, 250);

          const cleanupHardware = async (): Promise<number> => {
            window.clearInterval(tickTimer);
            setVoiceLevelPct(0);
            const sr = audioCtx.sampleRate || 16000;
            try {
              processor.disconnect();
              source.disconnect();
              silentGain.disconnect();
            } catch {
              /* ignore */
            }
            stream.getTracks().forEach((tr) => tr.stop());
            try {
              await audioCtx.close();
            } catch {
              /* ignore */
            }
            return sr;
          };

          voiceCaptureRef.current = {
            cancel: () => {
              if (finalized) return;
              finalized = true;
              setVoiceListening(false);
              setVoiceElapsedS(0);
              void cleanupHardware();
            },
            stop: async () => {
              if (finalized) return;
              finalized = true;
              setVoiceListening(false);
              setVoiceElapsedS(0);
              setVoiceTranscribing(true);
              try {
                const sr = await cleanupHardware();
                const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
                if (totalLen < sr * 0.15) {
                  setMessages((prev) => [
                    ...prev,
                    { id: `ve_short_${Date.now()}`, role: "assistant", content: "录音时间过短，请点击 🎙 开始说话，说完后再次点击停止。", tier: "voice", backend: asrBackend },
                  ]);
                  return;
                }
                const pcm16 = new Int16Array(totalLen);
                let off = 0;
                for (const c of chunks) {
                  for (let i = 0; i < c.length; i++) {
                    const s = Math.max(-1, Math.min(1, c[i]));
                    pcm16[off++] = s < 0 ? s * 0x8000 : s * 0x7fff;
                  }
                }
                const bytes = new Uint8Array(pcm16.buffer);
                const binParts: string[] = [];
                for (let i = 0; i < bytes.length; i += 8192) {
                  binParts.push(String.fromCharCode(...bytes.subarray(i, i + 8192)));
                }
                const res = await client.sendVoiceUtterance({
                  audio_b64: btoa(binParts.join("")),
                  sample_rate_hz: sr,
                  source: "desktop_web_mic",
                  execution_mode: executionMode,
                });
                const agTurn = res.agent_turn as
                  | { tier?: string; backend_used?: string; approval_card?: UICardSchema | null; proposed_graph?: HybridTaskGraphSpec | null }
                  | null
                  | undefined;
                if (agTurn?.proposed_graph) {
                  setGraph(agTurn.proposed_graph);
                }
                setMessages((prev) => {
                  const next = [...prev];
                  if (res.transcript) {
                    next.push({ id: `vu_mic_${Date.now()}`, role: "user", content: `🎙 ${res.transcript}` });
                  }
                  next.push({
                    id: `va_mic_${Date.now()}`,
                    role: "assistant",
                    content: res.reply,
                    tier: res.intercepted_safety ? `voice_safety:${res.safety_action}` : agTurn?.tier || "voice",
                    backend: res.bypassed_llm ? "voice_reflex" : agTurn?.backend_used || asrBackend,
                    latencyMs: res.latency_ms,
                    card: agTurn?.approval_card ?? null,
                    graph: agTurn?.proposed_graph ?? null,
                  });
                  return next;
                });
              } catch (err) {
                setMessages((prev) => [
                  ...prev,
                  { id: `ve_mic_${Date.now()}`, role: "assistant", content: `本地麦克风录音处理失败: ${String(err)}`, tier: "error" },
                ]);
              } finally {
                setVoiceTranscribing(false);
              }
            },
          };
        } catch (err) {
          setVoiceListening(false);
          const errStr = String(err);
          const isNoMic =
            errStr.includes("NotFoundError") ||
            errStr.includes("DevicesNotFoundError") ||
            errStr.includes("Requested device not found");
          if (isNoMic) {
            const ybTip = yahboomAd?.active
              ? "✅ 当前电脑未启用本地麦克风（USB 摄像头杂音麦已静音），但 **Yahboom 离线语音模块已在线** — 直接喊「你好，小亚」即可语音控制，无需点击 🎙 按钮。\n如需自由口语对话，可插入独立 USB 麦克风/耳机麦，或先在输入框键入指令再点 🎙。"
              : "当前电脑未检测到可用麦克风（USB 摄像头杂音麦已静音）。请插入独立麦克风/耳机麦，或接上 Yahboom 离线语音模块，也可先在输入框打字再点 🎙。";
            setMessages((prev) => [
              ...prev,
              {
                id: `ve_nomic_${Date.now()}`,
                role: "assistant",
                content: ybTip,
                tier: "voice",
                backend: yahboomAd?.active ? "yahboom_ci1302" : "rebot_voice",
              },
            ]);
          } else {
            setMessages((prev) => [
              ...prev,
              { id: `ve_gum_${Date.now()}`, role: "assistant", content: `无法打开桌面麦克风: ${errStr}`, tier: "error" },
            ]);
          }
        }
      })();
      return;
    }

    // In Qt6 WebEngine, never call window.SpeechRecognition (Chromium Mojo SpeechRecognizer is unbound and crashes renderer).
    if (isQtWebEngine || (!winAny.SpeechRecognition && !winAny.webkitSpeechRecognition)) {
      const ybLine = yahboomAd?.active
        ? `✅ **Yahboom 离线语音模块已在线**（\`${yahboomAd.detail}\`）：可直接唤醒并说出 ReBot 语音指令（如「立刻急停 / 安全归位 / 观察桌面 / 抓蓝色杯子 / 闭合夹爪 / 张开夹爪 / 恒力擦拭 / 自动调参」），执行反馈会自动实时显示在本对话栏。`
        : `⚠️ **Yahboom 离线语音模块状态**：\`${yahboomAd?.detail || "未检测到 1a86:7522 / /dev/myspeech"}\`。`;

      setMessages((prev) => [
        ...prev,
        {
          id: `vh_${Date.now()}`,
          role: "assistant",
          content:
            `${ybLine}\n\n` +
            `桌面端语音提示：\n` +
            `- **测试文本/安全直通**：在下方输入框键入指令（如「立刻急停」「安全归位」）后再点 🎙 图标；\n` +
            `- **硬件喇叭测试**：前往「日志 & 设置」→ 点击「Yahboom 喇叭测试」；\n` +
            `- **PC 麦克风离线识别**：请在 \`.envs/hub\` 安装 \`faster-whisper\` 后重启软件。`,
          tier: "voice",
          backend: yahboomAd?.active ? "yahboom_ci1302" : "rebot_voice",
        },
      ]);
      return;
    }

    const SpeechRec = winAny.SpeechRecognition || winAny.webkitSpeechRecognition;
    if (!SpeechRec) return;
    try {
      const rec = new SpeechRec() as {
        lang: string;
        interimResults: boolean;
        onresult: (e: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void;
        onend: () => void;
        onerror: (e: { error?: string }) => void;
        start: () => void;
      };
      rec.lang = "zh-CN";
      rec.interimResults = false;
      rec.onresult = (e) => {
        const txt = e.results?.[0]?.[0]?.transcript || "";
        if (txt) void sendVoiceCommand(txt);
      };
      rec.onend = () => setVoiceListening(false);
      rec.onerror = (e) => {
        setVoiceListening(false);
        setMessages((prev) => [
          ...prev,
          {
            id: `ve_sr_${Date.now()}`,
            role: "assistant",
            content: `浏览器语音识别未就绪（${e?.error || "unavailable"}）。可直接使用 Yahboom 离线语音模块或输入框 + 🎙 测试。`,
            tier: "voice",
            backend: "rebot_voice",
          },
        ]);
      };
      setVoiceListening(true);
      rec.start();
    } catch {
      setVoiceListening(false);
    }
  };

  const setCardStatus = useCallback((cardId: string, status: CardInlineStatus) => {
    setCardStatuses((prev) => ({ ...prev, [cardId]: status }));
  }, []);

  const upsertCardFields = useCallback(
    (
      cardId: string,
      entries: Array<{ match: string; fallbackName: string; value: unknown }>,
      nextTitle?: string
    ) => {
      setMessages((prev) =>
        prev.map((m) => {
          if (m.card?.card_id !== cardId || !m.card) return m;
          const nextFields = m.card.fields.map((f) => ({ ...f }));
          for (const item of entries) {
            const idx = nextFields.findIndex((f) => f.name.includes(item.match));
            if (idx >= 0) {
              nextFields[idx] = { ...nextFields[idx], value: item.value };
            } else {
              nextFields.push({ name: item.fallbackName, value: item.value });
            }
          }
          return {
            ...m,
            card: {
              ...m.card,
              title: nextTitle ?? m.card.title,
              fields: nextFields,
            },
          };
        })
      );
    },
    []
  );

  // Sync live HybridTaskGraph progress into linked chat cards & post completion summaries once per run_id
  useEffect(() => {
    const ag = snapshot?.active_graph;
    if (!ag || !ag.run_id || !ag.graph) return;
    if (seenCompletedRunsRef.current === null) {
      seenCompletedRunsRef.current = new Set<string>();
      if (ag.status === "succeeded" || ag.status === "failed" || ag.status === "cancelled") {
        seenCompletedRunsRef.current.add(ag.run_id);
        return;
      }
    }

    const graphId = ag.graph.graph_id;
    let linkedCardId = graphCardMapRef.current[graphId];
    if (!linkedCardId) {
      const foundMsg = [...messages]
        .reverse()
        .find((m) => m.card?.fields?.some((f) => f.name === "graph_id" && f.value === graphId));
      if (foundMsg?.card?.card_id) {
        linkedCardId = foundMsg.card.card_id;
        graphCardMapRef.current[graphId] = linkedCardId;
      }
    }

    const totalNodes = Math.max(1, ag.graph.nodes?.length || Object.keys(ag.nodes || {}).length);
    const doneNodes = Object.values(ag.nodes || {}).filter((n) => n.status === "succeeded").length;
    const latestLog = ag.logs && ag.logs.length > 0 ? ag.logs[ag.logs.length - 1].message : "";

    if (ag.status === "running" || ag.status === "paused") {
      if (linkedCardId) {
        setCardStatus(linkedCardId, {
          tone: ag.status === "paused" ? "warn" : "info",
          text:
            ag.status === "paused"
              ? `等待步骤确认 [${doneNodes}/${totalNodes} ${ag.current_node_id || ""}]${latestLog ? ` · ${latestLog}` : ""}`
              : `执行中 [${doneNodes}/${totalNodes}${ag.current_node_id ? ` · ${ag.current_node_id}` : ""}]${latestLog ? ` · ${latestLog}` : ""}`,
          busy: ag.status === "running",
        });
      }
      return;
    }

    if (ag.status !== "succeeded" && ag.status !== "failed" && ag.status !== "cancelled") {
      return;
    }
    if (seenCompletedRunsRef.current.has(ag.run_id)) {
      return;
    }
    seenCompletedRunsRef.current.add(ag.run_id);

    const nodeEntries = Object.entries(ag.nodes || {});
    const nodeDefs = new Map((ag.graph.nodes || []).map((n) => [n.id, n]));
    const firstFailed = nodeEntries.find(([, ns]) => ns.status === "failed");
    const gravNode = nodeEntries.find(([nid]) => nodeDefs.get(nid)?.plugin === "calibration.auto_gravity_friction");
    const testNode = nodeEntries.find(([nid]) => nodeDefs.get(nid)?.plugin === "calibration.gravity_comp_test");
    const dynNode = nodeEntries.find(([nid]) => nodeDefs.get(nid)?.plugin === "calibration.dynamic_sdp_sysid");

    const finalTone: CardInlineStatus["tone"] =
      ag.status === "succeeded" ? "ok" : ag.status === "failed" ? "danger" : "warn";
    const finalInline =
      firstFailed?.[1]?.summary || firstFailed?.[1]?.error || latestLog || `任务图结束（${ag.status}）`;

    if (linkedCardId) {
      setCardStatus(linkedCardId, { tone: finalTone, text: finalInline, busy: false });
      setMessages((prev) =>
        prev.map((m) =>
          m.card?.card_id === linkedCardId && m.card
            ? {
                ...m,
                card: {
                  ...m.card,
                  actions: m.card.actions.filter((a) => a !== "abort_graph"),
                },
              }
            : m
        )
      );
    }

    // Ignore non-chat-linked background graphs unless they are gravity calib/test/dynamic SDP runs
    if (!linkedCardId && !gravNode && !testNode && !dynNode) {
      return;
    }

    const fmtArr = (v: unknown) =>
      Array.isArray(v) ? `[${v.map((x) => Number(x).toFixed(3)).join(", ")}]` : "-";

    let resultText = "";
    let resultCard: UICardSchema | null = null;

    if (gravNode) {
      const ns = gravNode[1];
      const out = (ns.output || {}) as Record<string, unknown>;
      if (ag.status === "succeeded" && out.dry_run) {
        resultText =
          "⚠️ 当前仅完成了 **3D 影子预演 (`REAL_DRY_RUN`)**，未驱动真实 48V 机械臂扫动，也未写入新的重力补偿系数。\n确认工作区净空后，可直接点击下方 **「切至真机立即执行」** 开始实机辨识。";
        resultCard = {
          card_id: `res_${ag.run_id}`,
          card_type: "ResultSummaryCard",
          title: "仅完成 3D 预演（尚未真机标定）",
          summary: "本次未采集实机力矩数据，profile 中的 gravity_ff_scale 未改变。",
          risk_tier: "L2_REAL_MOTION",
          fields: [
            { name: "graph_id", value: graphId },
            { name: "模式", value: ag.graph.execution_mode },
            { name: "说明", value: ns.summary || "影子预演完成" },
          ],
          actions: ["rerun_graph_real"],
        };
      } else if (ag.status === "succeeded") {
        const appliedRt = Boolean(out.applied_to_rt);
        const persisted = Boolean(out.profile_persisted);
        const rmse = typeof out.residual_rmse_nm === "number" ? `${out.residual_rmse_nm.toFixed(4)} Nm` : "-";
        const poseCnt = Number(out.static_pose_count || out.pose_count || 0);
        const visitCnt = Number(out.visit_count || 0);
        const isBidir = Boolean(out.bidirectional);
        const hasBias = Array.isArray(out.gravity_bias_nm_after) && out.gravity_bias_nm_after.some((v) => Math.abs(Number(v)) >= 0.01);
        const staticBaseAccepted = Boolean(out.static_base_accepted || out.static_base_active);
        const staticBaseRank = Number(out.static_base_rank ?? 10);
        const tukeyRejected = Number(out.tukey_rejected_count ?? 0);
        const lowKpCollected = Boolean(out.low_kp_collected);
        const baseAccepted = Boolean(staticBaseAccepted || out.base_delta_accepted || out.static_delta_active);
        const cvLabel = out.cv_method === "loo" ? "LOO-CV" : "5 折 CV";
        const torqueSourceStr =
          out.torque_source === "two_stage_tau_ff_probe"
            ? "两阶段 tau_ff 闭环精校 (tau_ff + tau_act)"
            : out.torque_source === "tau_cmd_nm"
            ? "L0 指令力矩 (tau_cmd)"
            : out.torque_source === "sim_mock_pinocchio"
            ? "仿真力矩"
            : String(out.torque_source || "tau_act_nm");
        const probeCnt = Number(out.trim_probe_count || 0);
        const probeRmse = typeof out.trim_probe_rmse_nm === "number" ? out.trim_probe_rmse_nm : null;
        const probeWorst = typeof out.trim_probe_worst_nm === "number" ? out.trim_probe_worst_nm : null;
        const probeStr =
          probeCnt > 0 && probeRmse !== null
            ? `${probeCnt} 姿精校 · RMSE ${probeRmse.toFixed(4)} Nm${probeWorst !== null ? ` (最差 ${probeWorst.toFixed(3)} Nm)` : ""}`
            : "-";
        const zeroOffArr = Array.isArray(out.zero_offset_diag_deg) ? out.zero_offset_diag_deg.map((v) => Number(v)) : [];
        const hasZeroOffWarn =
          zeroOffArr.length >= 3 && (Math.abs(zeroOffArr[1] ?? 0) >= 3.0 || Math.abs(zeroOffArr[2] ?? 0) >= 3.0);
        const tauActVsCmd = Array.isArray(out.tau_act_vs_cmd)
          ? (out.tau_act_vs_cmd as Array<Record<string, unknown>>)
          : [];
        const mismatchNotes = tauActVsCmd
          .filter(
            (row) =>
              ["J2", "J3", "J4"].includes(String(row.joint)) &&
              (Math.abs(Number(row.gain ?? 1) - 1) > 0.03 || Math.abs(Number(row.offset_nm ?? 0)) > 0.06)
          )
          .map(
            (row) =>
              `${String(row.joint)} ${Number(row.gain ?? 1).toFixed(3)}x${
                Number(row.offset_nm ?? 0) >= 0 ? "+" : ""
              }${Number(row.offset_nm ?? 0).toFixed(2)}Nm`
          );
        const cvLegacy = typeof out.cv_rmse_legacy_nm === "number" ? out.cv_rmse_legacy_nm : null;
        const cvBase = typeof out.cv_rmse_base_nm === "number" ? out.cv_rmse_base_nm : null;
        const pdelta = Array.isArray(out.payload_delta_inertial) ? out.payload_delta_inertial.map((v) => Number(v)) : [];
        const pdeltaAccepted = Boolean(out.payload_delta_accepted) && pdelta.length >= 4;
        const dm = pdelta[0] ?? 0;
        const modelStr = staticBaseAccepted
          ? `已生效（精确 ${staticBaseRank} 维 CPQR 基底 · static_base_v2${lowKpCollected ? " · 低刚度采集" : ""}${
              tukeyRejected > 0 ? ` · Tukey剔除${tukeyRejected}点` : ""
            }）`
          : baseAccepted
          ? "已生效（10 维全臂连杆/零偏联合基底模型）"
          : pdeltaAccepted
          ? `已叠加末端负载增量 (Δm=${dm >= 0 ? "+" : ""}${dm.toFixed(3)} kg)`
          : "已安全回退至逐轴比例模型";
        const cvBefore = cvLegacy ?? (typeof out.cv_rmse_before_payload_nm === "number" ? out.cv_rmse_before_payload_nm : null);
        const cvAfter = cvBase ?? (typeof out.cv_rmse_after_payload_nm === "number" ? out.cv_rmse_after_payload_nm : null);
        let cvStr = "-";
        if (cvBefore !== null && cvAfter !== null) {
          const pct = cvBefore > 1e-6 ? ((cvBefore - cvAfter) / cvBefore) * 100 : 0;
          cvStr = `${cvBefore.toFixed(4)} → ${cvAfter.toFixed(4)} Nm (${pct >= 0 ? `改善 ${pct.toFixed(1)}%` : `变化 ${pct.toFixed(1)}%`})`;
        } else if (cvBefore !== null) {
          cvStr = `${cvBefore.toFixed(4)} Nm`;
        }
        const worstPoseInfo = (out.worst_pose && typeof out.worst_pose === "object")
          ? (out.worst_pose as Record<string, unknown>)
          : null;
        const worstPoseStr =
          typeof out.worst_pose_residual_nm === "number"
            ? `${out.worst_pose_residual_nm.toFixed(3)} Nm${
                worstPoseInfo ? ` (位姿#${Number(worstPoseInfo.pose_id ?? 0) + 1} · ${String(worstPoseInfo.joint ?? "-")})` : ""
              }`
            : "-";
        const sweepDesc = poseCnt
          ? `${poseCnt} 姿态${visitCnt ? `/${visitCnt} 次${isBidir ? "双向" : ""}停靠` : ""} · `
          : "";
        resultText =
          `✅ **重力/负载/摩擦辨识已完成**（${sweepDesc}${String(out.samples_collected ?? "-")} 帧 · 残差 RMSE=${rmse}）。\n` +
          `- 重力缩放 (J1–J6)：\`${fmtArr(out.gravity_scale_before)}\` → **\`${fmtArr(out.gravity_scale_after ?? out.gravity_scale)}\`**\n` +
          (hasBias ? `- 静态残差偏置 (Nm)：**\`${fmtArr(out.gravity_bias_nm_after)}\`**\n` : "") +
          `- 全臂重力基底模型：${modelStr}${cvBefore !== null ? `（${cvLabel}: ${cvStr}）` : ""}\n` +
          `- 拟合力矩源：${torqueSourceStr}${mismatchNotes.length ? `（已绕开电流反馈偏差：${mismatchNotes.join("、")}）` : ""}\n` +
          (probeStr !== "-" ? `- 第二阶段闭环精校：${probeStr}\n` : "") +
          (hasZeroOffWarn
            ? `- 等效零点诊断：J2=${(zeroOffArr[1] ?? 0) >= 0 ? "+" : ""}${(zeroOffArr[1] ?? 0).toFixed(1)}°, J3=${
                (zeroOffArr[2] ?? 0) >= 0 ? "+" : ""
              }${(zeroOffArr[2] ?? 0).toFixed(1)}°（仅提示，未修改 joint_offset_rad）\n`
            : "") +
          (worstPoseStr !== "-" ? `- 静态最差姿态残差：${worstPoseStr}\n` : "") +
          `- 状态：${appliedRt ? "已热生效至 200 Hz RT 底层" : "未热重载到 RT"}${persisted ? "，已持久化到当前 Profile" : ""}\n\n` +
          "建议立即点击下方 **「运行 4 姿态悬停自测」** 或 **「打开手动拖拽重力测试」** 验证全工作区效果。";
        resultCard = {
          card_id: `res_${ag.run_id}`,
          card_type: "ResultSummaryCard",
          title: `多姿态${isBidir ? "双向" : ""}重力/摩擦辨识完成（${poseCnt || 16} 位姿）`,
          summary: ns.summary || "已完成全臂基底三阶段辨识并同步至实时控制与配置文件。",
          risk_tier: "L1_SIM_OR_FILTER",
          fields: [
            { name: "辨识前系数", value: fmtArr(out.gravity_scale_before) },
            { name: "辨识后生效 (J1–J6)", value: fmtArr(out.gravity_scale_after ?? out.gravity_scale) },
            ...(hasBias ? [{ name: "静态偏置 (Nm)", value: fmtArr(out.gravity_bias_nm_after) }] : []),
            { name: "全臂重力基底模型", value: modelStr },
            { name: "拟合 RMSE / " + cvLabel, value: `${rmse}${cvStr !== "-" ? ` · CV ${cvStr}` : ""}` },
            { name: "拟合力矩源", value: `${torqueSourceStr}${mismatchNotes.length ? ` (${mismatchNotes.join(", ")})` : ""}` },
            ...(probeStr !== "-" ? [{ name: "Stage2 tau_ff 精校", value: probeStr }] : []),
            ...(hasZeroOffWarn
              ? [
                  {
                    name: "等效零点提示",
                    value: `J2=${(zeroOffArr[1] ?? 0).toFixed(1)}°, J3=${(zeroOffArr[2] ?? 0).toFixed(1)}°`,
                  },
                ]
              : []),
            ...(worstPoseStr !== "-" ? [{ name: "最差姿态残差", value: worstPoseStr }] : []),
            { name: "RT 热生效 / 持久化", value: `${appliedRt ? "已生效" : "未生效"} / ${persisted ? "已保存" : "仅内存"}` },
          ],
          actions: ["run_gravity_comp_test", "open_gravity_comp_wizard", "safe_home_now"],
        };
      } else {
        resultText = `⚠️ 重力/摩擦参数辨识未完成（状态=${ag.status}）：${finalInline}`;
        resultCard = {
          card_id: `res_${ag.run_id}`,
          card_type: "ResultSummaryCard",
          title: `重力/摩擦辨识${ag.status === "cancelled" ? "已取消" : "失败"}`,
          summary: finalInline,
          risk_tier: "L2_REAL_MOTION",
          fields: [{ name: "graph_id", value: graphId }],
          actions: ["rerun_gravity_calib", "safe_home_now"],
        };
      }
    } else if (testNode) {
      const ns = testNode[1];
      const out = (ns.output || {}) as Record<string, unknown>;
      if (ag.status === "succeeded" && out.dry_run) {
        resultText =
          "⚠️ 当前仅完成了悬停自测的 **3D 影子预演 (`REAL_DRY_RUN`)**，尚未实际切入零刚度悬停测试。\n点击下方 **「切至真机立即执行」** 开始实机悬停防下坠测试。";
        resultCard = {
          card_id: `res_${ag.run_id}`,
          card_type: "ResultSummaryCard",
          title: "悬停自测仅完成 3D 预演",
          summary: ns.summary || "尚未驱动真机实测。",
          risk_tier: "L2_REAL_MOTION",
          fields: [
            { name: "graph_id", value: graphId },
            { name: "当前生效系数", value: fmtArr(out.active_gravity_ff_scale) },
          ],
          actions: ["rerun_graph_real"],
        };
      } else if (ag.status === "succeeded") {
        const passed = Boolean(out.passed);
        const earlyAborted = Boolean(out.early_aborted);
        const sagDeg = typeof out.max_sag_deg === "number" ? `${out.max_sag_deg.toFixed(2)}°` : "-";
        const dropNum = typeof out.tcp_drop_mm === "number" ? out.tcp_drop_mm : 0;
        const riseNum = typeof out.tcp_rise_mm === "number" ? out.tcp_rise_mm : 0;
        const poseResults = Array.isArray(out.pose_results)
          ? (out.pose_results as Array<Record<string, unknown>>)
          : [];
        const abortedPose = poseResults.find((pr) => Boolean(pr.early_aborted));
        const refDrop = earlyAborted && abortedPose ? Number(abortedPose.tcp_drop_mm || 0) : dropNum;
        const refRise = earlyAborted && abortedPose ? Number(abortedPose.tcp_rise_mm || 0) : riseNum;
        const upwardDominant =
          earlyAborted && typeof out.abort_direction === "string" && out.abort_direction
            ? out.abort_direction === "upward"
            : refRise > refDrop && refRise >= 2.0;
        const dzDisplay = upwardDominant
          ? `上飘 +${refRise.toFixed(1)} mm`
          : typeof out.tcp_drop_mm === "number" || abortedPose
          ? `垂降 ${refDrop.toFixed(1)} mm`
          : "-";
        const driftArr = Array.isArray(out.per_joint_drift_deg)
          ? `[${out.per_joint_drift_deg.map((x) => `${Number(x) >= 0 ? "+" : ""}${Number(x).toFixed(2)}°`).join(", ")}]`
          : "-";
        const posesTested = Number(out.poses_tested ?? 1);
        const posesPassed = Number(out.poses_passed ?? (passed ? 1 : 0));
        const worstPose = String((earlyAborted && abortedPose?.label) || out.worst_pose_label || "-");
        const poseBreakdown = poseResults
          .map((pr) => {
            const lbl = String(pr.label || "-");
            const okTag = pr.passed ? "✓" : pr.early_aborted ? "✕锁定" : "✕";
            const deg = typeof pr.max_sag_deg === "number" ? `${pr.max_sag_deg.toFixed(2)}°` : "-";
            const dz =
              Number(pr.tcp_rise_mm || 0) > Number(pr.tcp_drop_mm || 0) && Number(pr.tcp_rise_mm || 0) >= 2.0
                ? `+${Number(pr.tcp_rise_mm || 0).toFixed(1)}mm`
                : `-${Number(pr.tcp_drop_mm || 0).toFixed(1)}mm`;
            return `${lbl}:${okTag}(${deg}/${dz})`;
          })
          .join(" · ");
        const precheckSummary = poseResults
          .map((pr) => {
            const lbl = String(pr.label || "-");
            const herr = Array.isArray(pr.hold_vs_ff_err_nm) ? pr.hold_vs_ff_err_nm.map((v) => Number(v)) : [];
            if (herr.length < 4) return "";
            let maxIdx = 1;
            for (let ji = 2; ji <= 3; ji += 1) {
              if (Math.abs(herr[ji]) > Math.abs(herr[maxIdx])) maxIdx = ji;
            }
            const dirTag = pr.predicted_drift === "upward" ? "↑" : pr.predicted_drift === "downward" ? "↓" : "";
            return `${lbl}:J${maxIdx + 1} ${herr[maxIdx] >= 0 ? "+" : ""}${herr[maxIdx].toFixed(2)}Nm${dirTag}`;
          })
          .filter(Boolean)
          .join(" · ");
        const staticBaseFlag = Boolean(out.active_gravity_static_delta_active);
        resultText = passed
          ? `✅ **${posesPassed}/${posesTested} 姿态重力补偿悬停自测通过（无明显上飘/下坠）**：累计悬停 ${String(out.hover_elapsed_s ?? "-")}s，最差姿态「${worstPose}」漂移 **${sagDeg}**（${String(out.worst_joint ?? "-")}），TCP **${dzDisplay}**，已恢复高刚度保位。`
          : `⚠️ **${earlyAborted ? (upwardDominant ? "触发防上飘提前锁回保位" : "触发防摔提前锁回保位") : "多姿态悬停漂移超限"}**（${posesPassed}/${posesTested} 通过）：${String(out.diagnosis || ns.summary)}`;
        resultCard = {
          card_id: `res_${ag.run_id}`,
          card_type: "ResultSummaryCard",
          title: passed
            ? `重力补偿 ${posesPassed}/${posesTested} 姿态悬停通过`
            : earlyAborted
            ? upwardDominant
              ? "悬停自测触发防上飘保护"
              : "悬停自测触发防摔保护"
            : "多姿态悬停自测未全部达标",
          summary: String(out.diagnosis || ns.summary || ""),
          risk_tier: passed ? "L1_SIM_OR_FILTER" : "L3_CONTACT_OR_CALIB",
          fields: [
            { name: "通过姿态 / 最差项", value: `${posesPassed}/${posesTested} · 「${worstPose}」${sagDeg} (${String(out.worst_joint ?? "-")})` },
            { name: upwardDominant ? "最大 TCP 上飘" : "最大 TCP 垂降", value: dzDisplay },
            ...(poseBreakdown ? [{ name: "逐姿态明细", value: poseBreakdown }] : []),
            ...(precheckSummary ? [{ name: "保位 vs 前馈预检 (Nm)", value: precheckSummary }] : []),
            { name: "各轴峰值漂移", value: driftArr },
            { name: "当前生效系数", value: `${fmtArr(out.active_gravity_ff_scale)}${staticBaseFlag ? " + 全臂基底" : ""}` },
          ],
          actions: passed ? ["safe_home_now"] : ["rerun_gravity_calib", "safe_home_now"],
        };
      } else {
        resultText = `⚠️ 重力补偿悬停自测${ag.status === "cancelled" ? "已取消" : "异常中断"}（已自动恢复高刚度保位）：${finalInline}`;
        resultCard = {
          card_id: `res_${ag.run_id}`,
          card_type: "ResultSummaryCard",
          title: `悬停自测${ag.status === "cancelled" ? "已取消" : "未完成"}`,
          summary: finalInline,
          risk_tier: "L2_REAL_MOTION",
          fields: [{ name: "graph_id", value: graphId }],
          actions: ["run_gravity_comp_test", "safe_home_now"],
        };
      }
    } else if (dynNode) {
      const ns = dynNode[1];
      const out = (ns.output || {}) as Record<string, unknown>;
      const defParams = (nodeDefs.get(dynNode[0])?.params || {}) as Record<string, unknown>;
      const phase = String(out.phase || defParams.phase || "full_collect_and_id");
      const preflight = (out.preflight_report && typeof out.preflight_report === "object"
        ? out.preflight_report
        : null) as Record<string, unknown> | null;
      if (phase === "preflight" && preflight) {
        const preOk = Boolean(preflight.ok);
        resultText = `${preOk ? "✅" : "⚠️"} **阶段二动态傅里叶激励离线安全预检${preOk ? "通过" : "发现碰撞/超限风险"}**：${ns.summary || ""}`;
        resultCard = {
          card_id: `res_${ag.run_id}`,
          card_type: "ResultSummaryCard",
          title: preOk ? "阶段二离线安全预检通过" : "阶段二离线安全预检未通过",
          summary: ns.summary || "已完成 C² 傅里叶轨迹运动学与 MuJoCo 自碰撞离线预检。",
          risk_tier: preOk ? "L1_SIM_OR_FILTER" : "L3_CONTACT_OR_CALIB",
          fields: [
            { name: "轨迹时长 (train / val)", value: `${String(preflight.train_duration_s ?? "-")}s / ${String(preflight.val_duration_s ?? "-")}s` },
            { name: "峰值速度 / 加速度", value: `${String(preflight.max_vel_rad_s ?? "-")} rad/s · ${String(preflight.max_acc_rad_s2 ?? "-")} rad/s²` },
            { name: "关节限位余量 / 自碰撞", value: `${String(preflight.min_margin_rad ?? "-")} rad · ${String(preflight.self_collision_violations ?? 0)} 处` },
          ],
          actions: ["safe_home_now"],
        };
      } else if (phase === "half_speed_test") {
        resultText = ag.status === "succeeded"
          ? `✅ **阶段二 0.5x 半速安全试跑通过**：采集 ${String(out.samples ?? "-")} 帧，无碰撞与随动报错，可执行 ③ 1.0x 正式采集+SDP。`
          : `⚠️ 阶段二半速试跑未通过：${finalInline}`;
        resultCard = {
          card_id: `res_${ag.run_id}`,
          card_type: "ResultSummaryCard",
          title: ag.status === "succeeded" ? "阶段二 0.5x 半速试跑通过" : "阶段二半速试跑失败",
          summary: ns.summary || finalInline,
          risk_tier: ag.status === "succeeded" ? "L1_SIM_OR_FILTER" : "L3_CONTACT_OR_CALIB",
          fields: [
            { name: "速度缩放 / 帧数", value: `${String(out.speed_scale ?? 0.5)}x · ${String(out.samples ?? "-")} 帧` },
            ...(preflight ? [{ name: "自碰撞违例", value: String(preflight.self_collision_violations ?? 0) }] : []),
          ],
          actions: ["safe_home_now"],
        };
      } else {
        const suff = (out.data_sufficiency as Record<string, unknown> | undefined) || {};
        const valM = ((out.val_metrics as Record<string, unknown> | undefined)?.overall as Record<string, unknown> | undefined) || {};
        const spdInfo = (out.spd_info as Record<string, unknown> | undefined) || {};
        const accepted = Boolean(out.accepted);
        const appliedRt = Boolean(out.applied_to_rt);
        const candidateReady = Boolean(out.candidate_ready);
        const persisted = Boolean(out.profile_persisted);
        const rmseStr = typeof valM.rmse_nm === "number" ? `${valM.rmse_nm.toFixed(4)} Nm` : "-";
        const r2Str = typeof valM.r2 === "number" ? valM.r2.toFixed(4) : "-";
        const stateLabel = appliedRt
          ? `已热生效至 L0 RT (_id_arm6_model)${persisted ? "，已持久化" : ""}`
          : candidateReady
          ? "候选模型已暂存（请到「标定与调参」点击「④ 验证并应用候选模型」生效）"
          : "未生效至 RT";
        resultText =
          `${accepted ? "✅" : "⚠️"} **阶段二物理可行性 SDP 全动力学辨识${accepted ? "完成并验收通过" : "未通过验收"}**：` +
          `cond=${String(suff.cond_norm ?? "-")} · 验证 RMSE=${rmseStr} · R²=${r2Str} · M(q)正定=${String(spdInfo.n_spd ?? 0)}/${String(spdInfo.n_poses ?? 0)}。\n` +
          `- 库仑摩擦 fc (Nm)：\`${fmtArr(out.fc_nm)}\`\n` +
          `- 粘滞摩擦 fv (Nms/rad)：\`${fmtArr(out.fv_nms_rad)}\`\n` +
          `- 状态：${stateLabel}`;
        resultCard = {
          card_id: `res_${ag.run_id}`,
          card_type: "ResultSummaryCard",
          title: accepted ? "阶段二 SDP 全动力学辨识完成" : "阶段二 SDP 辨识未通过验收",
          summary: ns.summary || finalInline,
          risk_tier: accepted ? "L1_SIM_OR_FILTER" : "L3_CONTACT_OR_CALIB",
          fields: [
            { name: "激励条件数 / 秩", value: `${String(suff.cond_norm ?? "-")} · rank ${String(suff.rank ?? "-")}/${String(suff.n_params ?? "-")}` },
            { name: "验证集 RMSE / R²", value: `${rmseStr} · R² ${r2Str}` },
            { name: "M(q) 全工作区正定", value: `${String(spdInfo.n_spd ?? 0)}/${String(spdInfo.n_poses ?? 0)} 位姿` },
            { name: "库仑摩擦 fc (Nm)", value: fmtArr(out.fc_nm) },
            { name: "粘滞摩擦 fv (Nms/rad)", value: fmtArr(out.fv_nms_rad) },
            ...(typeof out.dynamic_npz_path === "string" && out.dynamic_npz_path
              ? [{ name: "动力学 NPZ", value: out.dynamic_npz_path }]
              : []),
            { name: "RT 热生效 / 持久化", value: `${appliedRt ? "已生效" : "未生效"} / ${persisted ? "已保存" : "仅内存"}` },
          ],
          actions: accepted ? ["open_gravity_comp_wizard", "safe_home_now"] : ["safe_home_now"],
        };
      }
    } else {
      const doneSummary = nodeEntries
        .map(([nid, ns]) => `- \`${nid}\` (${ns.status}): ${ns.summary || ns.error || "-"}`)
        .join("\n");
      resultText =
        ag.status === "succeeded"
          ? `✅ 任务图 \`${graphId}\` 执行完成：\n${doneSummary}`
          : `⚠️ 任务图 \`${graphId}\` 结束（状态=${ag.status}）：\n${doneSummary}`;
    }

    setMessages((prev) => [
      ...prev,
      {
        id: `graph_done_${ag.run_id}`,
        role: "assistant",
        content: resultText,
        tier: "graph",
        backend: ag.graph?.execution_mode || "",
        card: resultCard,
        graph: ag.graph,
      },
    ]);
  }, [snapshot?.active_graph, messages, setCardStatus]);

  const handleGripperJog = useCallback(
    async (card: UICardSchema, opts: { deltaDeg?: number; targetDeg?: number }) => {
      const label =
        typeof opts.targetDeg === "number"
          ? `滑块定位至 ${opts.targetDeg.toFixed(0)}°`
          : `点动 ${opts.deltaDeg && opts.deltaDeg > 0 ? `+${opts.deltaDeg}°` : `${opts.deltaDeg}°`}`;
      setCardStatus(card.card_id, { tone: "info", text: `正在${label}…`, busy: true });
      try {
        const res = await client.jogGripperCalib(
          typeof opts.targetDeg === "number" ? { target_deg: opts.targetDeg } : { delta_deg: opts.deltaDeg }
        );
        upsertCardFields(card.card_id, [
          { match: "当前 J7", fallbackName: "当前 J7 角度", value: `${res.current_gripper_deg.toFixed(1)}°` },
          { match: "触觉合力", fallbackName: "触觉合力", value: `${res.total_force_adc.toFixed(1)} ADC` },
        ]);
        setCardStatus(card.card_id, {
          tone: res.contact_stopped || res.mechanical_stop ? "warn" : "ok",
          text:
            (res.contact_stopped || res.mechanical_stop) && res.note
              ? `${res.note} · 触觉 ${res.total_force_adc.toFixed(1)} ADC`
              : `已${label} → 当前 ${res.current_gripper_deg.toFixed(1)}° · 触觉 ${res.total_force_adc.toFixed(1)} ADC`,
          busy: false,
        });
      } catch (err) {
        setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
      }
    },
    [client, setCardStatus, upsertCardFields]
  );

  const handleGravityTune = useCallback(
    async (jointIndex: number, delta: number, card: UICardSchema) => {
      const axisLabel = `J${jointIndex + 1}`;
      setCardStatus(card.card_id, {
        tone: "info",
        text: `正在实时微调 ${axisLabel} (${delta > 0 ? `+${delta.toFixed(2)}` : delta.toFixed(2)})…`,
        busy: true,
      });
      try {
        const res = await client.tuneGravityScale(jointIndex, { delta });
        setSnapshot((prev) => (prev ? { ...prev, gravity_comp_test: res } : prev));
        const s234 = `[${res.gravity_ff_scale.slice(1, 4).map((v) => v.toFixed(3)).join(", ")}]${
          res.has_unsaved_changes ? " · 未保存" : ""
        }`;
        upsertCardFields(card.card_id, [
          { match: "当前补偿系数", fallbackName: "当前补偿系数 (J2/J3/J4)", value: s234 },
        ]);
        setCardStatus(card.card_id, {
          tone: "ok",
          text: `${axisLabel} 已热生效至 ${res.tuned_value?.toFixed(3) ?? "-"}（请松手感受悬停变化，满意后点「保存当前系数」）`,
          busy: false,
        });
      } catch (err) {
        setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
      }
    },
    [client, setCardStatus, upsertCardFields]
  );

  const handleCardAction = async (action: string, card: UICardSchema) => {
    const taskForce = String(card.fields.find(f=>f.name==="task_force")?.value || "") || undefined;
    const graphIdField = card.fields.find((f) => f.name === "graph_id")?.value;
    await runSafe(`审批卡片操作 (${action})`, async () => {
      // ── Overhauled Skills Actions ──
      if (action.startsWith("ws_teach_enter_drag:")) {
        const tgt = action.slice("ws_teach_enter_drag:".length);
        const r = (await client.workspaceTeachEnterDrag(tgt)) as { skill_workspace?: Record<string, unknown> };
        if (r.skill_workspace) setSnapshot((prev) => (prev ? { ...prev, skill_workspace: r.skill_workspace as never } : prev));
        setCardStatus(card.card_id, { tone: "info", text: `已进入自由拖动示教 (${tgt})，摆好位置后点击「锁定并记录点位」`, busy: false });
        return;
      }
      if (action.startsWith("ws_teach_record:")) {
        const tgt = action.slice("ws_teach_record:".length);
        const r = (await client.workspaceTeachRecord(tgt)) as { pos_m?: number[]; skill_workspace?: Record<string, unknown>; sorting_session?: Record<string, unknown> };
        setSnapshot((prev) =>
          prev
            ? {
                ...prev,
                ...(r.skill_workspace ? { skill_workspace: r.skill_workspace as never } : {}),
                ...(r.sorting_session ? { sorting_session: r.sorting_session as never } : {}),
              }
            : prev
        );
        setCardStatus(card.card_id, { tone: "ok", text: `已记录点位 ${tgt}${r.pos_m ? ` (${r.pos_m.join(", ")} m)` : ""}`, busy: false });
        return;
      }
      if (action === "ws_teach_cancel") {
        const r = (await client.workspaceTeachCancelDrag()) as { skill_workspace?: Record<string, unknown> };
        if (r.skill_workspace) setSnapshot((prev) => (prev ? { ...prev, skill_workspace: r.skill_workspace as never } : prev));
        setCardStatus(card.card_id, { tone: "info", text: "已取消拖动并锁紧保位", busy: false });
        return;
      }
      if (action.startsWith("handover_select:")) {
        const fixed = card.fields.some(f=>f.name==="handover_mode" && f.value==="fixed");
        await sendChat((fixed?"固定交接点，":"")+"请把 #"+action.split(":")[1]+" 递给我");
        return;
      }
      if (action === "handover_confirm_release") {
        await client.confirmHandoverRelease();
        setCardStatus(card.card_id, { tone: "ok", text: "已发送「已接住 · 松爪」信号", busy: false });
        return;
      }
      if (action === "pano_view_model") {
        openPanel("twin");
        setScanRequest(Date.now());
        return;
      }
      if (action === "pano_reset_presets") {
        const r = await client.updateSkillWorkspaceConfig({ reset_panoramic_presets: true });
        setSnapshot((prev) => (prev ? { ...prev, skill_workspace: r.skill_workspace as never } : prev));
        setCardStatus(card.card_id, { tone: "ok", text: "已恢复左/中/右全景观测视角预设", busy: false });
        return;
      }
      if (action.startsWith("pano_delete_vp:")) {
        const vpId = action.slice("pano_delete_vp:".length);
        const r = await client.deletePanoramicViewpoint(vpId);
        if (r.skill_workspace) setSnapshot((prev) => (prev ? { ...prev, skill_workspace: r.skill_workspace as never } : prev));
        if (r.agent_message) setMessages((prev) => [...prev, { id: `ag_${Date.now()}`, role: "assistant", content: r.agent_message! }]);
        setCardStatus(card.card_id, { tone: "ok", text: r.agent_message || "已删除视角", busy: false });
        return;
      }
      if (action === "pano_clear_all") {
        const r = await client.clearPanoramicViewpoints();
        if (r.skill_workspace) setSnapshot((prev) => (prev ? { ...prev, skill_workspace: r.skill_workspace as never } : prev));
        if (r.agent_message) setMessages((prev) => [...prev, { id: `ag_${Date.now()}`, role: "assistant", content: r.agent_message! }]);
        setCardStatus(card.card_id, { tone: "info", text: r.agent_message || "已清空视角", busy: false });
        return;
      }
      if (action === "open_gripper") {
        const opened = await client.openGripper();
        setCardStatus(card.card_id, { tone: "ok", text: `夹爪已张开，实测 ${opened.measured_deg.toFixed(1)}°`, busy: false });
        return;
      }
      if (action === "tcp_pivot_enter_drag") {
        const r = await client.apiPost<{ agent_message?: string }>("/api/control/tcp_pivot/enter_drag", {});
        if (r.agent_message) setMessages((prev) => [...prev, { id: `ag_${Date.now()}`, role: "assistant", content: r.agent_message! }]);
        setCardStatus(card.card_id, { tone: "info", text: r.agent_message || "已开启自由拖动", busy: false });
        return;
      }
      if (action === "tcp_pivot_lock_anchor") {
        const r = await client.apiPost<{ agent_message?: string }>("/api/control/tcp_pivot/lock_anchor", { tcp_offset_preset: "soft_fingertip" });
        if (r.agent_message) setMessages((prev) => [...prev, { id: `ag_${Date.now()}`, role: "assistant", content: r.agent_message! }]);
        setCardStatus(card.card_id, { tone: "ok", text: r.agent_message || "已锁定 TCP 锚点", busy: false });
        return;
      }
      if (action === "tcp_pivot_start_here") {
        await client.startTcpPivot({ preset: "standard", move_to_home: false });
        setCardStatus(card.card_id, { tone: "ok", text: "已从当前锁定锚点启动原地 TCP 环绕", busy: false });
        return;
      }
      if (action === "eskf_enter_drag") {
        const r = await client.apiPost<{ eskf_tracking?: Record<string, unknown>; agent_message?: string }>("/api/perception/eskf/enter_drag", {});
        if (r.eskf_tracking) setSnapshot((prev) => (prev ? { ...prev, eskf_tracking: r.eskf_tracking as never } : prev));
        if (r.agent_message) setMessages((prev) => [...prev, { id: `ag_${Date.now()}`, role: "assistant", content: r.agent_message! }]);
        return;
      }
      if (action === "eskf_lock_aim") {
        const r = await client.apiPost<{ eskf_tracking?: Record<string, unknown>; agent_message?: string }>("/api/perception/eskf/lock_aim", {});
        if (r.eskf_tracking) setSnapshot((prev) => (prev ? { ...prev, eskf_tracking: r.eskf_tracking as never } : prev));
        if (r.agent_message) setMessages((prev) => [...prev, { id: `ag_${Date.now()}`, role: "assistant", content: r.agent_message! }]);
        return;
      }
      if (action === "eskf_start") {
        const r = await client.apiPost<{ eskf_tracking?: Record<string, unknown> }>("/api/tracking/eskf/start", {});
        if (r.eskf_tracking) setSnapshot((prev) => (prev ? { ...prev, eskf_tracking: r.eskf_tracking as never } : prev));
        setCardStatus(card.card_id, { tone: "ok", text: "已启动 6D SE(3) ESKF 追踪", busy: false });
        return;
      }
      if (action === "eskf_stop") {
        const r = await client.apiPost<{ eskf_tracking?: Record<string, unknown> }>("/api/tracking/eskf/stop", {});
        if (r.eskf_tracking) setSnapshot((prev) => (prev ? { ...prev, eskf_tracking: r.eskf_tracking as never } : prev));
        setCardStatus(card.card_id, { tone: "info", text: "已停止 6D ESKF 追踪", busy: false });
        return;
      }
      if (action === "fp_start") {
        const r = await client.apiPost<{ ok?: boolean; error?: string }>("/api/perception/foundationpose/start", {});
        setCardStatus(card.card_id, { tone: r.ok ? "ok" : "warn", text: r.ok ? "FoundationPose :5055 已启动/就绪" : (r.error || "启动失败"), busy: false });
        return;
      }
      if (action === "vlm_start_local") {
        const r = await client.apiPost<{ ok?: boolean; agent_message?: string; error?: string }>("/api/vlm/start", {});
        if (r.agent_message) setMessages((prev) => [...prev, { id: `ag_${Date.now()}`, role: "assistant", content: r.agent_message! }]);
        setCardStatus(card.card_id, { tone: r.ok ? "info" : "warn", text: r.agent_message || r.error || "已触发 Qwen3-VL 启动", busy: false });
        return;
      }
      if (action === "gripper_check_run") {
        setCardStatus(card.card_id, { tone: "info", text: "正在执行夹爪行程与 SEN0705 触觉闭环自检…", busy: true });
        const r = await client.apiPost<{ gripper_check_session?: Record<string, unknown>; agent_message?: string }>("/api/calibration/gripper_check/run", { execution_mode: executionMode });
        if (r.gripper_check_session) setSnapshot((prev) => (prev ? { ...prev, gripper_check_session: r.gripper_check_session as never } : prev));
        if (r.agent_message) setMessages((prev) => [...prev, { id: `ag_${Date.now()}`, role: "assistant", content: r.agent_message! }]);
        setCardStatus(card.card_id, { tone: "ok", text: r.agent_message || "自检完成", busy: false });
        return;
      }
      if (action.startsWith("tactile_wiz_step:")) {
        const step = Number(action.slice("tactile_wiz_step:".length));
        const prepareOpen = step===1 && snapshot?.backend==="real" && !!snapshot?.safety?.motors_enabled &&
          (executionMode==="REAL_AUTO" || executionMode==="REAL_STEP");
        if (step === 1) {
          if (prepareOpen && !await requestConfirm({title:"张开夹爪并归零",badge:"48V REAL",tone:"danger",
            description:"确认夹爪内没有物品，手指离开夹爪。系统将张爪，停稳后采集基线。",
            checklist:["两侧指尖无接触","夹爪周围净空"],confirmLabel:"确认空载并张爪"})) return;
          await client.apiPost("/api/calibration/tactile_wizard/start", {});
        }
        const r = await client.apiPost<{ tactile_calib_session?: Record<string, unknown>; agent_message?: string }>("/api/calibration/tactile_wizard/step", { step, prepare_open:prepareOpen });
        if (r.tactile_calib_session) setSnapshot((prev) => (prev ? { ...prev, tactile_calib_session: r.tactile_calib_session as never } : prev));
        if (r.agent_message) setMessages((prev) => [...prev, { id: `ag_${Date.now()}`, role: "assistant", content: r.agent_message! }]);
        setCardStatus(card.card_id, { tone: "ok", text: r.agent_message || `步骤 ${step} 完成`, busy: false });
        return;
      }
      if (action.startsWith("tactile_wiz_goto:")) {
        const step = Number(action.slice("tactile_wiz_goto:".length));
        const r = await client.apiPost<{ tactile_calib_session?: Record<string, unknown> }>("/api/calibration/tactile_wizard/goto", { step });
        if (r.tactile_calib_session) setSnapshot((prev) => (prev ? { ...prev, tactile_calib_session: r.tactile_calib_session as never } : prev));
        return;
      }
      if (action.startsWith("tactile_wiz_substep:")) {
        const spec = action.slice("tactile_wiz_substep:".length);
        const parts = spec.split(":");
        let subaction = parts[0];
        const payload: Record<string, unknown> = { subaction };
        if (subaction === "capture_anchor" && parts[1]) payload.anchor = parts[1];
        if (subaction === "capture_force_point" && parts[1]) payload.grams = Number(parts[1]);
        if (subaction === "capture_force_point_custom") {
          const gRaw = window.prompt("输入当前砝码/推拉力计克数（例如 250）：", "250");
          if (!gRaw) return;
          const grams = Number(gRaw);
          if (!Number.isFinite(grams) || grams <= 0) {
            setCardStatus(card.card_id, { tone: "warn", text: "请输入大于 0 的克数", busy: false });
            return;
          }
          subaction = "capture_force_point";
          payload.subaction = subaction;
          payload.grams = grams;
        }
        if (subaction === "remove_force_point" && parts[1]) payload.index = Number(parts[1]);
        setCardStatus(card.card_id, { tone: "info", text: "正在采集/处理触觉标定数据…", busy: true });
        const r = await client.apiPost<{ tactile_calib_session?: Record<string, unknown>; agent_message?: string }>("/api/calibration/tactile_wizard/substep", payload);
        if (r.tactile_calib_session) setSnapshot((prev) => (prev ? { ...prev, tactile_calib_session: r.tactile_calib_session as never } : prev));
        if (r.agent_message) setMessages((prev) => [...prev, { id: `ag_${Date.now()}`, role: "assistant", content: r.agent_message! }]);
        setCardStatus(card.card_id, { tone: "ok", text: r.agent_message || "已完成", busy: false });
        return;
      }
      if (action.startsWith("tactile_wiz_skip:")) {
        const step = Number(action.slice("tactile_wiz_skip:".length));
        const r = await client.apiPost<{ tactile_calib_session?: Record<string, unknown>; agent_message?: string }>("/api/calibration/tactile_wizard/skip", { step });
        if (r.tactile_calib_session) setSnapshot((prev) => (prev ? { ...prev, tactile_calib_session: r.tactile_calib_session as never } : prev));
        if (r.agent_message) setMessages((prev) => [...prev, { id: `ag_${Date.now()}`, role: "assistant", content: r.agent_message! }]);
        return;
      }
      if (action === "mit_autotune_verify_real") {
        setCardStatus(card.card_id, { tone: "info", text: "正在运行 ±2° 安全复核…", busy: true });
        const r = await client.apiPost<{ mit_autotune?: Record<string, unknown>; summary?: string }>("/api/calibration/mit_autotune/verify_real", {});
        if (r.mit_autotune) setSnapshot((prev) => (prev ? { ...prev, mit_autotune: r.mit_autotune as never } : prev));
        setCardStatus(card.card_id, { tone: "ok", text: r.summary || "±2° 复核完成", busy: false });
        return;
      }
      if (action === "mit_autotune_run_sim") {
        setCardStatus(card.card_id, { tone: "info", text: "正在运行中文体检与 MuJoCo 闭环仿真调参…", busy: true });
        const r = (await client.runMitAutotune({ backend: "mujoco" })) as { mit_autotune?: Record<string, unknown>; summary?: string };
        if (r.mit_autotune) setSnapshot((prev) => (prev ? { ...prev, mit_autotune: r.mit_autotune as never } : prev));
        setCardStatus(card.card_id, { tone: "ok", text: r.summary || "仿真调参完成，请核对 6 轴对比表后手动确认应用", busy: false });
        return;
      }
      if (action === "mit_autotune_apply") {
        const r = (await client.applyMitAutotune()) as { mit_autotune?: Record<string, unknown>; agent_message?: string };
        if (r.mit_autotune) setSnapshot((prev) => (prev ? { ...prev, mit_autotune: r.mit_autotune as never } : prev));
        if (r.agent_message) setMessages((prev) => [...prev, { id: `ag_${Date.now()}`, role: "assistant", content: r.agent_message! }]);
        setCardStatus(card.card_id, { tone: "ok", text: "已确认应用并持久化 MIT kp/kd 增益", busy: false });
        return;
      }
      if (action === "mit_autotune_rollback") {
        const r = (await client.rollbackMitAutotune()) as { mit_autotune?: Record<string, unknown> };
        if (r.mit_autotune) setSnapshot((prev) => (prev ? { ...prev, mit_autotune: r.mit_autotune as never } : prev));
        setCardStatus(card.card_id, { tone: "info", text: "已回滚至上一组 MIT 增益", busy: false });
        return;
      }
      if (action === "sorting_plan") {
        const r = (await client.planSorting({ rescan: true })) as { sorting_session?: Record<string, unknown>; summary?: string };
        if (r.sorting_session) setSnapshot((prev) => (prev ? { ...prev, sorting_session: r.sorting_session as never } : prev));
        setCardStatus(card.card_id, { tone: "ok", text: r.summary || "已生成批量分拣计划", busy: false });
        return;
      }
      if (action === "sorting_execute") {
        const r = (await client.executeSorting({ execution_mode: executionMode })) as { sorting_session?: Record<string, unknown> };
        if (r.sorting_session) setSnapshot((prev) => (prev ? { ...prev, sorting_session: r.sorting_session as never } : prev));
        setCardStatus(card.card_id, { tone: "info", text: `已启动批量分拣 (${executionMode})`, busy: false });
        return;
      }
      if (action === "sorting_cancel") {
        const r = (await client.cancelSorting()) as { sorting_session?: Record<string, unknown> };
        if (r.sorting_session) setSnapshot((prev) => (prev ? { ...prev, sorting_session: r.sorting_session as never } : prev));
        setCardStatus(card.card_id, { tone: "info", text: "已中止分拣任务", busy: false });
        return;
      }
      if (action === "sorting_enter_drag_zone") {
        const r = (await client.workspaceTeachEnterDrag("sorting_zone", "示教分区")) as { skill_workspace?: Record<string, unknown> };
        if (r.skill_workspace) setSnapshot((prev) => (prev ? { ...prev, skill_workspace: r.skill_workspace as never } : prev));
        setCardStatus(card.card_id, { tone: "info", text: "已进入拖动示教分区，摆好投放区后点「锁定并保存分区」", busy: false });
        return;
      }
      if (action === "sorting_record_zone") {
        const r = (await client.workspaceTeachRecord("sorting_zone", "示教分区")) as { sorting_session?: Record<string, unknown> };
        if (r.sorting_session) setSnapshot((prev) => (prev ? { ...prev, sorting_session: r.sorting_session as never } : prev));
        setCardStatus(card.card_id, { tone: "ok", text: "已保存新分拣目标区", busy: false });
        return;
      }
      if (
        (action === "approve_run" || action === "approve_run_real" || action === "approve_run_sim") &&
        typeof graphIdField === "string"
      ) {
        const matchedGraph =
          messages.find((m) => m.graph?.graph_id === graphIdField)?.graph ??
          (graph?.graph_id === graphIdField ? graph : undefined);
        const targetMode: ExecutionMode =
          action === "approve_run_real"
            ? "REAL_AUTO"
            : action === "approve_run_sim"
            ? "REAL_DRY_RUN"
            : executionMode;
        if (action !== "approve_run_sim" && !ensureRealMotorsEnabled(matchedGraph, targetMode)) {
          return;
        }
        if (action === "approve_run_real") {
          setExecutionMode("REAL_AUTO");
        }
        graphCardMapRef.current[graphIdField] = card.card_id;
        await client.approveGraph(graphIdField, targetMode, taskForce);
        const retainPreview = targetMode==="REAL_DRY_RUN" && (card.card_type==="PanoramicScanCard" || card.fields.some(f=>f.name==="handover_mode"));
        const isPalmV14 = Boolean(
          matchedGraph?.nodes?.some((n) => n.plugin === "visual_servo.palm_follow_v14") ||
            card.fields.some((f) => f.name === "controller" && f.value === "palm_follow_v14")
        );
        const isTwinV15 = Boolean(
          matchedGraph?.nodes?.some((n) => n.plugin === "teleop.digital_twin_v15") ||
            card.fields.some((f) => f.name === "controller" && f.value === "mujoco_teleop_v15")
        );
        const isTcpPivotOrbit = Boolean(
          (matchedGraph?.nodes?.some((n) => n.plugin === "teleop.tcp_pivot_orbit") ||
            card.fields.some((f) => f.name === "plugin" && f.value === "teleop.tcp_pivot_orbit")) &&
            targetMode !== "REAL_DRY_RUN"
        );
        const isTeleopArm = Boolean(
          matchedGraph?.nodes?.some((n) => n.plugin === "teleop.device_arm" && n.params?.arm !== false) ||
            card.fields.some((f) => f.name === "device_id")
        );
        const isGraspOrDetect = Boolean(
          matchedGraph?.nodes?.some(
            (n) => n.plugin.startsWith("grasp.") || n.plugin.startsWith("perception.detect")
          )
        );
        const isVirtPreview =
          isPalmV14 && (action === "approve_run_sim" || (snapshot?.backend === "real" && targetMode === "REAL_DRY_RUN"));

        if (!isPalmV14 && !isTwinV15 && !isTcpPivotOrbit && !isTeleopArm) {
          setCardStatus(card.card_id, {
            tone: "info",
            text: `已提交执行（模式=${targetMode}），正在同步任务图进度…`,
            busy: true,
          });
        }
        setMessages((prev) =>
          prev.map((m) =>
            m.card?.card_id === card.card_id && m.card
              ? {
                  ...m,
                  card: {
                    ...m.card,
                    title: isPalmV14
                      ? isVirtPreview
                        ? `${m.card.title}（3D 孪生预演已启动）`
                        : `${m.card.title}（v14 跟随已启动）`
                      : isTwinV15
                      ? `${m.card.title}（控制台已开启）`
                      : isTcpPivotOrbit
                      ? `${m.card.title}（持续巡游已启动）`
                      : isTeleopArm
                      ? `${m.card.title}（追踪已启动）`
                      : `${m.card.title}（已提交执行）`,
                    actions: isPalmV14
                      ? isVirtPreview
                        ? ["switch_palm_real", "stop_palm_follow"]
                        : ["stop_palm_follow"]
                      : isTwinV15
                      ? ["stop_twin_teleop"]
                      : isTcpPivotOrbit
                      ? ["pause_tcp_pivot", "stop_tcp_pivot"]
                      : isTeleopArm
                      ? ["stop_teleop"]
                      : retainPreview ? [...m.card.actions,"abort_graph"]
                      : m.card.card_type==="PanoramicScanCard" ? ["pano_view_model","abort_graph"] : ["abort_graph"],
                  },
                }
              : m
          )
        );
        openPanel(isPalmV14 || isTwinV15 || isTcpPivotOrbit ? "twin" : isTeleopArm || isGraspOrDetect ? "monitor" : "graph");
        if (isTcpPivotOrbit) {
          setMessages((prev) => [
            ...prev,
            {
              id: `pivot_hint_${Date.now()}`,
              role: "assistant",
              content:
                "已启动 **TCP 定点多姿态持续巡游**：夹爪已保持**闭合**并持续变换多姿态。可随时按 **空格键 (Space)** 原地暂停/继续，或按 **Esc**（及下方红色停止按钮）沿定点平滑回正停止。",
            },
          ]);
        }
        if (isPalmV14 && !isVirtPreview) {
          setMessages((prev) => [
            ...prev,
            {
              id: `palm_hint_${Date.now()}`,
              role: "assistant",
              content:
                "已启动 `palm_follow_v14`：机械臂会先平滑移动到 **HOME 位置**并保持待命，就位后请按 **空格键 (Space)** 开始追踪（再次按 Space 暂停跟随）。",
            },
          ]);
        }
      } else if (action === "switch_palm_real") {
        if (!ensureRealMotorsEnabled(null, "REAL_AUTO")) {
          return;
        }
        setExecutionMode("REAL_AUTO");
        await client.startPalmFollowV14({ force_tier:taskForce, cam_id: "wrist_rgbd", distance_m: 0.35, enable_gripper: true, move_to_home: true, virtual_preview: false });
        setMessages((prev) =>
          prev.map((m) =>
            m.card?.card_id === card.card_id && m.card
              ? {
                  ...m,
                  card: {
                    ...m.card,
                    title: m.card.title.replace(/（3D 孪生预演已启动）$/, "") + "（v14 真机跟随已启动）",
                    actions: ["stop_palm_follow"],
                  },
                }
              : m
          )
        );
        openPanel("twin");
      } else if (action === "stop_palm_follow") {
        await client.stopPalmFollowV14();
        setMessages((prev) => [
          ...prev.map((m) =>
            m.card?.card_id === card.card_id && m.card
              ? {
                  ...m,
                  card: {
                    ...m.card,
                    title: m.card.title.replace(/（[^）]*已启动）$/, "") + "（已停止）",
                    actions: [],
                  },
                }
              : m
          ),
          { id: `palm_stop_${Date.now()}`, role: "assistant", content: "已停止 v14 手掌视觉实时跟随与 3D 孪生同步。" },
        ]);
      } else if (action === "pause_tcp_pivot") {
        const res = await client.toggleTcpPivotPause();
        if (res?.tcp_pivot) {
          tcpPivotStateRef.current = res.tcp_pivot;
          setSnapshot((prev) => (prev ? { ...prev, tcp_pivot: res.tcp_pivot } : prev));
        }
        if (res?.twin_teleop) {
          twinStateRef.current = res.twin_teleop;
          setSnapshot((prev) => (prev ? { ...prev, twin_teleop: res.twin_teleop } : prev));
        }
        setCardStatus(card.card_id, {
          tone: "info",
          text: res?.summary || "已切换 TCP 定点巡游暂停/继续状态（Space）",
          busy: false,
        });
      } else if (action === "stop_tcp_pivot") {
        const res = await client.stopTcpPivot(true);
        if (res?.tcp_pivot) {
          tcpPivotStateRef.current = res.tcp_pivot;
          setSnapshot((prev) => (prev ? { ...prev, tcp_pivot: res.tcp_pivot } : prev));
        }
        if (res?.twin_teleop) {
          twinStateRef.current = res.twin_teleop;
          setSnapshot((prev) => (prev ? { ...prev, twin_teleop: res.twin_teleop } : prev));
        }
        setCardStatus(card.card_id, {
          tone: "ok",
          text: res?.summary || "已触发 TCP 定点平滑回正停止",
          busy: false,
        });
        setMessages((prev) => [
          ...prev.map((m) =>
            m.card?.card_id === card.card_id && m.card
              ? {
                  ...m,
                  card: {
                    ...m.card,
                    title: m.card.title.replace(/（持续巡游已启动）$/, "") + "（已回正停止）",
                    actions: [],
                  },
                }
              : m
          ),
          {
            id: `pivot_stop_${Date.now()}`,
            role: "assistant",
            content: "已沿 TCP 定点平滑回正到初始锚点姿态后停止，夹爪保持闭合。",
          },
        ]);
      } else if (action === "stop_twin_teleop") {
        await client.closeTwinTeleopV15();
        setMessages((prev) => [
          ...prev.map((m) =>
            m.card?.card_id === card.card_id && m.card
              ? {
                  ...m,
                  card: {
                    ...m.card,
                    title: m.card.title.replace(/（控制台已开启）$/, "") + "（已退出）",
                    actions: [],
                  },
                }
              : m
          ),
          { id: `twin_stop_${Date.now()}`, role: "assistant", content: "已退出 v15 双向 3D 数字孪生控制台。" },
        ]);
      } else if (action === "stop_teleop") {
        await client.stopTeleopStream();
        await client.armTeleopDevice({ device_id: "palm_vision_v15", arm: false }).catch(() => undefined);
        setMessages((prev) => [
          ...prev.map((m) =>
            m.card?.card_id === card.card_id && m.card
              ? {
                  ...m,
                  card: {
                    ...m.card,
                    title: m.card.title.replace(/（追踪已启动）$/, "") + "（已停止）",
                    actions: [],
                  },
                }
              : m
          ),
          { id: `teleop_stop_${Date.now()}`, role: "assistant", content: "已停止实时视觉追踪 / 遥操控制流。" },
        ]);
      } else if (action === "abort_graph") {
        setCardStatus(card.card_id, { tone: "warn", text: "正在中止任务图并锁回安全保位…", busy: true });
        await client.graphControl("cancel");
      } else if (action === "safe_home_now") {
        setCardStatus(card.card_id, { tone: "info", text: "正在平滑安全归位…", busy: true });
        const homeRes = await execRobotCommand("安全归位", "safe_home");
        const homeSafety = (homeRes as { safety?: HubStateSnapshot["safety"] } | null)?.safety;
        if (homeRes && !homeSafety?.estop_latched) {
          setCardStatus(card.card_id, { tone: "ok", text: "✅ 已发送安全归位指令（J1–J7 平滑归零）", busy: false });
        } else {
          setCardStatus(card.card_id, {
            tone: "danger",
            text: `安全归位未启动${homeSafety?.estop_source ? `：${homeSafety.estop_source}` : "（请检查上方错误提示）"}`,
            busy: false,
          });
        }
      } else if (action === "run_gravity_comp_test" || action === "rerun_gravity_calib" || action === "rerun_graph_real") {
        const targetMode: ExecutionMode = snapshot?.backend === "real" ? "REAL_AUTO" : executionMode;
        const robotId = snapshot?.profile_id ? snapshot?.joint_state?.robot_id || "b601_rs_primary" : "b601_rs_primary";
        let targetGraph: HybridTaskGraphSpec | null = null;
        if (action === "run_gravity_comp_test") {
          targetGraph = {
            graph_id: `skill_gravity_comp_test_${Date.now().toString(36)}`,
            version: "1.0",
            robot_id: robotId,
            execution_mode: targetMode,
            global_safety: { cbf_enabled: false, tactile_guard: false, max_speed_rad_s: 0.3 },
            nodes: [
              {
                id: "move_ready",
                kind: "action",
                plugin: "teleop.move_ready",
                params: { max_speed_rad_s: 0.3 },
                breakpoint: false,
                streaming_nodes: [],
                next: "gravity_comp_test",
              },
              {
                id: "gravity_comp_test",
                kind: "action",
                plugin: "calibration.gravity_comp_test",
                params: { hover_duration_s: 3.5, pass_sag_deg: 2.5, pass_drop_mm: 15.0, abort_sag_deg: 8.0, max_speed_rad_s: 0.3 },
                breakpoint: false,
                streaming_nodes: [],
              },
            ],
          };
        } else if (action === "rerun_gravity_calib") {
          targetGraph = {
            graph_id: `skill_auto_gravity_friction_calib_${Date.now().toString(36)}`,
            version: "1.0",
            robot_id: robotId,
            execution_mode: targetMode,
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
                params: { max_speed_rad_s: 0.28, preset: "standard", num_poses: 40, bidirectional: true, use_low_kp_collect: true },
                breakpoint: false,
                streaming_nodes: [],
              },
            ],
          };
        } else {
          const matchedMsg = [...messages]
            .reverse()
            .find((m) => (typeof graphIdField === "string" && m.graph?.graph_id === graphIdField) || m.card?.card_id === card.card_id);
          const baseG = matchedMsg?.graph ?? graph;
          targetGraph = {
            ...baseG,
            graph_id: `${baseG.graph_id}_real_${Date.now().toString(36)}`,
            execution_mode: targetMode,
          };
        }
        if (!ensureRealMotorsEnabled(targetGraph, targetMode)) {
          return;
        }
        if (snapshot?.backend === "real") {
          setExecutionMode("REAL_AUTO");
        }
        const wasInteractiveGrav = Boolean(snapshot?.gravity_comp_test?.active);
        if (wasInteractiveGrav) {
          gravityCompActiveRef.current = false;
          setSnapshot((prev) =>
            prev?.gravity_comp_test
              ? { ...prev, gravity_comp_test: { ...prev.gravity_comp_test, active: false, free_teach_active: false } }
              : prev
          );
        }
        graphCardMapRef.current[targetGraph.graph_id] = card.card_id;
        setCardStatus(card.card_id, {
          tone: "info",
          text: wasInteractiveGrav
            ? `已自动退出拖拽模式并锁位，正在以 ${targetMode} 启动任务图…`
            : `正在以 ${targetMode} 启动任务图…`,
          busy: true,
        });
        await client.runGraph(targetGraph);
        openPanel("graph");
      } else if (action === "edit_in_graph") {
        openPanel("graph");
      } else if (action === "approve_step") {
        await client.graphControl("step");
      } else if (action === "resume_all") {
        await client.graphControl("resume");
      } else if (action === "cancel" || action === "reject") {
        if (card.card_type === "TeachPathCard") {
          await client.cancelTeachApproval(card.card_id);
        } else if (typeof graphIdField === "string") {
          await client.rejectGraph(graphIdField);
        } else if (snapshot?.active_graph?.pending_card?.card_id === card.card_id) {
          await client.graphControl("cancel");
        }
        setMessages((prev) =>
          prev.map((m) =>
            m.card?.card_id === card.card_id && m.card
              ? {
                  ...m,
                  card: {
                    ...m.card,
                    title: `${m.card.title}（已取消）`,
                    actions: [],
                  },
                }
              : m
          )
        );
      } else if (action === "retry") {
        if (!ensureRealMotorsEnabled(graph, executionMode)) {
          return;
        }
        await client.runGraph({ ...graph, execution_mode: executionMode });
      } else if (action === "inspect_3d") {
        openPanel("twin");
      } else if (action === "replan") {
        const errDetail = card.summary || card.title;
        await sendChat(`上一步执行失败（${errDetail}），请重新规划更安全的替代方案`);
      } else if (action === "open_calibration") {
        const sess = snapshot?.handeye_session;
        if (card.card_id.startsWith("wizard_he_") && !sess?.active) {
          void client
            .updateHandEyeSession({ active: true, stage: "calibrate" })
            .then((r) => setSnapshot((prev) => (prev ? { ...prev, handeye_session: r.handeye_session } : prev)))
            .catch(() => {});
        }
        openPanel("calib");
      } else if (action === "open_wall_acceptance") {
        openPanel("calib");
      } else if (action.startsWith("handeye_confirm_cam:")) {
        const camId = action.slice("handeye_confirm_cam:".length);
        setCardStatus(card.card_id, { tone: "info", text: `已确认相机 ${camId}，正在进入安装类型选择…`, busy: true });
        await sendChat(`确认使用 ${camId}`);
        setCardStatus(card.card_id, { tone: "ok", text: `已确认相机 ${camId}`, busy: false });
      } else if (action.startsWith("handeye_confirm_mode:")) {
        const modeChoice = action.slice("handeye_confirm_mode:".length);
        setCardStatus(card.card_id, { tone: "info", text: "正在弹出右侧实时标注画面与标定向导…", busy: true });
        openPanel("calib");
        await sendChat(modeChoice === "eye_to_hand" ? "眼在手外" : "眼在手上");
        setCardStatus(card.card_id, {
          tone: "ok",
          text: modeChoice === "eye_to_hand" ? "已确认：眼在手外 (ETH)" : "已确认：眼在手上 (EIH)",
          busy: false,
        });
      } else if (action === "handeye_record_anchor" || action === "handeye_preview") {
        const record = action === "handeye_record_anchor";
        try {
          const r = record ? await client.recordHandEyeAnchor() : await client.startAutoHandEye({execution_mode:"REAL_DRY_RUN",clear_existing:false});
          setSnapshot(prev=>prev ? {...prev,handeye_session:r.handeye_session}:prev);
          setCardStatus(card.card_id,{tone:"ok",text:record?"已记录初始位置，请松手并点击 3D 预演":"正在生成预演，请到数字孪生核对路径",busy:false});
        } catch(err) {setCardStatus(card.card_id,{tone:"danger",text:parseApiErrorMessage(err),busy:false});}
      } else if (action === "handeye_start_auto") {
        const sess = snapshot?.handeye_session;
        const mode = sess?.mode || "eye_in_hand";
        const camId = sess?.cam_id || (mode === "eye_to_hand" ? "front_rgb" : "wrist_rgbd");
        const isRealHw = snapshot?.backend === "real";
        const targetExecMode: ExecutionMode = isRealHw ? "REAL_AUTO" : "SIM_RUN";
        // Real hardware uses the single MotionBroker 428 confirmation modal on startAutoHandEye.
        openPanel("calib");
        setCardStatus(card.card_id, { tone: "info", text: "正在启动多角度自动手眼标定…", busy: true });
        try {
          const r = await client.startAutoHandEye({
            mode,
            cam_id: camId,
            marker_size_m: sess?.marker_size_m ?? 0.05,
            aruco_dict: sess?.aruco_dict ?? "DICT_4X4_50",
            execution_mode: targetExecMode,
            clear_existing: true,
          });
          setSnapshot((prev) => (prev ? { ...prev, handeye_session: r.handeye_session } : prev));
          setCardStatus(card.card_id, {
            tone: "ok",
            text: "已启动多角度自动手眼标定，右侧实时画面正在同步采帧与进度",
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "handeye_enter_free_teach") {
        openPanel("calib");
        setCardStatus(card.card_id, { tone: "info", text: "正在开启纯重力补偿自由拖动…", busy: true });
        try {
          const r = await client.enterHandEyeDrag();
          setSnapshot((prev) => (prev ? { ...prev, handeye_session: r.handeye_session } : prev));
          upsertCardFields(card.card_id, [
            { match: "自由拖动", fallbackName: "自由拖动", value: "ON · 纯重力补偿 (按 Space 采帧)" },
          ]);
          setCardStatus(card.card_id, {
            tone: "ok",
            text: r.handeye_session.workflow_mode==="auto" ? "请将同一标记移到画面中央，扶稳后点击「记录初始位置」。" :
              "已开启自由拖动，请摆 6~8 个不同角度并按 Space 或点击「采集当前样本」",
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "handeye_exit_free_teach") {
        setCardStatus(card.card_id, { tone: "info", text: "正在原地锁紧当前位姿…", busy: true });
        try {
          const r = await client.exitHandEyeDrag();
          setSnapshot((prev) => (prev ? { ...prev, handeye_session: r.handeye_session } : prev));
          upsertCardFields(card.card_id, [{ match: "自由拖动", fallbackName: "自由拖动", value: "OFF" }]);
          setCardStatus(card.card_id, {
            tone: "ok",
            text: "✅ 已原地锁紧机械臂 (HOLD_GRAVITY)",
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "teach_session_toggle") {
        const res = await client.toggleTeachSession("web_ui");
        if (res?.free_teach) {
          teachStateRef.current = res.free_teach;
          setSnapshot((prev) => (prev ? { ...prev, free_teach: res.free_teach } : prev));
        }
      } else if (action === "teach_session_gripper") {
        const res = await client.toggleTeachGripper("web_ui");
        if (res?.free_teach) {
          teachStateRef.current = res.free_teach;
          setSnapshot((prev) => (prev ? { ...prev, free_teach: res.free_teach } : prev));
        }
      } else if (action === "teach_session_finish") {
        const res = await client.finishTeachSession("web_ui");
        if (res?.free_teach) {
          teachStateRef.current = res.free_teach;
          setSnapshot((prev) => (prev ? { ...prev, free_teach: res.free_teach } : prev));
        }
        if (!res.ok) {
          setCardStatus(card.card_id, { tone: "warn", text: res.detail || res.error || "尚未录到有效帧", busy: false });
        }
      } else if (action === "teach_session_discard") {
        const res = await client.discardTeachSession();
        if (res?.free_teach) {
          teachStateRef.current = res.free_teach;
          setSnapshot((prev) => (prev ? { ...prev, free_teach: res.free_teach } : prev));
        }
        setCardStatus(card.card_id, { tone: "info", text: "已放弃本次示教草稿", busy: false });
      } else if (action === "teach_replay_pause") {
        const res = await client.toggleTeachReplayPause("web_ui");
        if (res?.free_teach) {
          teachStateRef.current = res.free_teach;
          setSnapshot((prev) => (prev ? { ...prev, free_teach: res.free_teach } : prev));
        }
      } else if (action === "teach_replay_stop") {
        const res = await client.stopTeachReplay("web_ui");
        if (res?.free_teach) {
          teachStateRef.current = res.free_teach;
          setSnapshot((prev) => (prev ? { ...prev, free_teach: res.free_teach } : prev));
        }
        setCardStatus(card.card_id, { tone: res.stopped ? "info" : "warn",
          text: res.stopped ? "已中止示教路径回放" : "未确认回放已停止，请检查实时状态", busy: false });
      } else if (action === "home_enter_free_teach") {
        setCardStatus(card.card_id, { tone: "info", text: "正在进入 95% 重力补偿自由拖动…", busy: true });
        try {
          await client.startFreeTeach("calib_home", 20);
          upsertCardFields(card.card_id, [
            { match: "自由拖动", fallbackName: "自由拖动", value: "ON · 95% 重力补偿" },
          ]);
          setCardStatus(card.card_id, {
            tone: "ok",
            text: "已进入自由拖动，请轻扶机械臂摆放到理想 HOME 姿态后点击「保存当前为 HOME」",
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "home_exit_free_teach") {
        setCardStatus(card.card_id, { tone: "info", text: "正在退出自由拖动并锁紧当前位姿…", busy: true });
        try {
          await client.stopFreeTeach();
          upsertCardFields(card.card_id, [
            { match: "自由拖动", fallbackName: "自由拖动", value: "OFF" },
          ]);
          setCardStatus(card.card_id, {
            tone: "ok",
            text: "已安全退出自由拖动，当前位姿已锁紧保持",
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "home_save_current") {
        setCardStatus(card.card_id, { tone: "info", text: "正在保存并持久化新 HOME 姿态…", busy: true });
        try {
          const res = await client.saveHomePose({ use_current: true });
          const degText = `[${res.home_joints_deg.map((v) => v.toFixed(1) + "°").join(", ")}]`;
          upsertCardFields(
            card.card_id,
            [{ match: "已保存 HOME", fallbackName: "当前已保存 HOME (°)", value: degText }],
            card.title.replace(/（已保存）$/, "") + "（已保存）"
          );
          setCardStatus(card.card_id, {
            tone: "ok",
            text: `✅ 新 HOME 已保存并热同步：${degText}`,
            busy: false,
          });
          setMessages((prev) => [
            ...prev,
            {
              id: `home_saved_${Date.now()}`,
              role: "assistant",
              content: `✅ 新 HOME 位置已保存：\`${degText}\`（已持久化=${res.profile_persisted}），已热同步至手掌追踪与 3D 数字孪生。`,
            },
          ]);
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "home_move_test") {
        setCardStatus(card.card_id, { tone: "info", text: "正在平滑移动测试到已保存 HOME…", busy: true });
        try {
          const res = await client.moveToSavedHome(25.0);
          const degText = `[${res.home_joints_deg.map((v) => v.toFixed(1) + "°").join(", ")}]`;
          upsertCardFields(card.card_id, [
            { match: "已保存 HOME", fallbackName: "当前已保存 HOME (°)", value: degText },
          ]);
          setCardStatus(card.card_id, {
            tone: "ok",
            text: `✅ 已平滑抵达 HOME 位姿：${degText}`,
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "gripper_jog_close" || action === "gripper_jog_open") {
        await handleGripperJog(card, { deltaDeg: action === "gripper_jog_close" ? -10.0 : 10.0 });
      } else if (action === "gripper_mark_closed" || action === "gripper_mark_open") {
        const which = action === "gripper_mark_closed" ? "closed" : "open";
        setCardStatus(card.card_id, {
          tone: "info",
          text: `正在记录夹爪${which === "closed" ? "闭合" : "张开"}位草稿…`,
          busy: true,
        });
        try {
          const res = await client.markGripperLimit(which);
          const draftStr = `闭合 ${res.draft_closed_deg ?? "未设"}° / 张开 ${res.draft_open_deg ?? "未设"}°`;
          upsertCardFields(card.card_id, [
            { match: "当前 J7", fallbackName: "当前 J7 角度", value: `${res.current_gripper_deg.toFixed(1)}°` },
            { match: "草稿", fallbackName: "草稿 闭合/张开", value: draftStr },
            { match: "配置", fallbackName: "当前配置 闭合/张开", value: `${res.closed_deg}° / ${res.open_deg}°` },
          ]);
          const bothMarked = res.draft_closed_deg !== null && res.draft_open_deg !== null;
          setCardStatus(card.card_id, {
            tone: "ok",
            text: bothMarked
              ? `✅ 草稿就绪（${draftStr}）· 请点击「保存夹爪开合」写入生效`
              : `已记录${which === "closed" ? "闭合" : "张开"}位草稿（${draftStr}），请继续定位另一端限位`,
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "gripper_save_range" || action === "gripper_confirm_current") {
        const confirmCurrent = action === "gripper_confirm_current";
        setCardStatus(card.card_id, {
          tone: "info",
          text: confirmCurrent ? "正在确认当前已验收夹爪行程…" : "正在保存夹爪行程并热更新…",
          busy: true,
        });
        try {
          const res = await client.saveGripperRange(confirmCurrent ? { confirm_current: true } : {});
          if (res.calibration_status) {
            setSnapshot((prev) =>
              prev ? { ...prev, calibration_status: res.calibration_status } : prev
            );
          }
          // Refresh visual grasp session immediately so stale_calibrations clears without delay
          void client.getVisionGraspSession().then((vg) => {
            setSnapshot((prev) =>
              prev && vg.vision_grasp_session ? { ...prev, vision_grasp_session: vg.vision_grasp_session } : prev
            );
          }).catch(() => undefined);
          const nextFields: Array<{ match: string; fallbackName: string; value: unknown }> = [
            { match: "配置", fallbackName: "当前配置 闭合/张开", value: `${res.closed_deg}° / ${res.open_deg}°` },
            { match: "草稿", fallbackName: "草稿 闭合/张开", value: confirmCurrent ? "已沿用当前行程" : "已应用并持久化" },
          ];
          if (typeof res.current_gripper_deg === "number") {
            nextFields.unshift({
              match: "当前 J7",
              fallbackName: "当前 J7 角度",
              value: `${res.current_gripper_deg.toFixed(1)}°`,
            });
          }
          upsertCardFields(
            card.card_id,
            nextFields,
            card.title.replace(/（已保存）$/, "") + "（已保存）"
          );
          setCardStatus(card.card_id, {
            tone: "ok",
            text: confirmCurrent
              ? `✅ 已沿用当前行程 [${res.closed_deg}°, ${res.open_deg}°] 并清除 gripper_stale`
              : `✅ 新行程 [${res.closed_deg}°, ${res.open_deg}°] 已保存并热更新（不影响重力补偿标定）`,
            busy: false,
          });
          setMessages((prev) => [
            ...prev,
            {
              id: `grip_save_${Date.now()}`,
              role: "assistant",
              content: confirmCurrent
                ? `✅ 已确认沿用当前夹爪开合行程：**[${res.closed_deg}°, ${res.open_deg}°]** 并清除 \`gripper_stale\`。`
                : `✅ 已保存新夹爪开合行程：**[${res.closed_deg}°, ${res.open_deg}°]**（持久化=${res.profile_persisted}），已热更新至 L0 守护与手掌捏合映射，且不影响已标定的重力补偿。`,
            },
          ]);
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "gripper_test_close" || action === "gripper_test_open") {
        const isClose = action === "gripper_test_close";
        setCardStatus(card.card_id, { tone: "info", text: `正在测试${isClose ? "闭合" : "张开"}…`, busy: true });
        try {
          const gst = await client.getGripperCalibStatus();
          const target = isClose ? gst.closed_deg : gst.open_deg;
          const res = await client.jogGripperCalib({ target_deg: target });
          upsertCardFields(card.card_id, [
            { match: "当前 J7", fallbackName: "当前 J7 角度", value: `${res.current_gripper_deg.toFixed(1)}°` },
            { match: "触觉合力", fallbackName: "触觉合力", value: `${res.total_force_adc.toFixed(1)} ADC` },
          ]);
          setCardStatus(card.card_id, {
            tone: "ok",
            text: `✅ 测试${isClose ? "闭合" : "张开"}到位：目标 ${target.toFixed(1)}° · 实测 ${res.current_gripper_deg.toFixed(1)}°`,
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "handeye_capture_sample") {
        const sess = snapshot?.handeye_session;
        const camModeField = String(card.fields.find((f) => f.name.includes("模式"))?.value ?? "");
        const mode: "eye_in_hand" | "eye_to_hand" =
          sess?.mode || (camModeField.includes("eye_to_hand") ? "eye_to_hand" : "eye_in_hand");
        const camId =
          sess?.cam_id || (camModeField.includes("side_rgb") ? "side_rgb" : mode === "eye_to_hand" ? "front_rgb" : "wrist_rgbd");
        setCardStatus(card.card_id, { tone: "info", text: `正在采集 ${camId} 当前姿态样本…`, busy: true });
        try {
          const res = await client.captureHandEyeSample({
            cam_id: camId,
            mode,
            marker_size_m: sess?.marker_size_m ?? 0.05,
            aruco_dict: sess?.aruco_dict ?? "DICT_4X4_50",
          });
          if (res.handeye_session) {
            setSnapshot((prev) => (prev ? { ...prev, handeye_session: res.handeye_session } : prev));
          }
          const cnt = res.companion.calib_sample_counts_by_cam?.[camId] ?? res.companion.calib_sample_count ?? 0;
          const validCnt = res.companion.aruco_detected_counts_by_cam?.[camId] ?? 0;
          upsertCardFields(card.card_id, [
            {
              match: "本次检测到 ArUco",
              fallbackName: "本次检测到 ArUco",
              value: res.marker_detected ? "✅ 是" : "❌ 未检测到（请微调角度）",
            },
            { match: "样本", fallbackName: "当前已采 / 有效样本", value: `${cnt} / 有效 ${validCnt} (至少需 4 组)` },
          ]);
          setCardStatus(card.card_id, {
            tone: res.marker_detected ? "ok" : "warn",
            text: res.marker_detected
              ? `✅ 检测到 ArUco 标定板 · ${camId} 样本 ${cnt} 组（有效 ${validCnt}/4）`
              : `⚠️ 未检测到 ArUco 标定板 · ${camId} 累计 ${cnt} 组（有效 ${validCnt}/4），请调整视角重试`,
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "handeye_solve") {
        const sess = snapshot?.handeye_session;
        const camModeField = String(card.fields.find((f) => f.name.includes("模式"))?.value ?? "");
        const mode: "eye_in_hand" | "eye_to_hand" =
          sess?.mode || (camModeField.includes("eye_to_hand") ? "eye_to_hand" : "eye_in_hand");
        const camId =
          sess?.cam_id || (camModeField.includes("side_rgb") ? "side_rgb" : mode === "eye_to_hand" ? "front_rgb" : "wrist_rgbd");
        setCardStatus(card.card_id, { tone: "info", text: `正在求解并评判 ${camId} 手眼标定…`, busy: true });
        try {
          const res = await client.solveHandEye({
            mode,
            cam_id: camId,
            auto_sample_if_insufficient: false,
            marker_size_m: sess?.marker_size_m ?? 0.05,
            aruco_dict: sess?.aruco_dict ?? "DICT_4X4_50",
          });
          const sRes = await client.getHandEyeSession().catch(() => null);
          if (sRes?.handeye_session) {
            setSnapshot((prev) => (prev ? { ...prev, handeye_session: sRes.handeye_session } : prev));
          }
          const grade = res.grade || "GOOD";
          const rotDeg = res.residual_rot_rmse_deg ?? 0;
          upsertCardFields(
            card.card_id,
            [
              {
                match: "残差",
                fallbackName: "评判与精度",
                value: `${grade} · 位置 ${(res.residual_pos_rmse_m * 1000).toFixed(2)}mm · 旋转 ${rotDeg.toFixed(2)}° (${res.samples_used} 组)`,
              },
            ],
            card.title.replace(/（已完成）$/, "") + "（已完成）"
          );
          setCardStatus(card.card_id, {
            tone: res.saved_to_shared ? "ok" : "warn",
            text: res.saved_to_shared
              ? `✅ ${res.cam_id} 评判 ${grade}（位置 ${(res.residual_pos_rmse_m * 1000).toFixed(2)} mm），已写入共享库并热生效`
              : `⚠️ ${res.cam_id} 评判不合格（未覆盖原有共享标定），请剔除异常样本后重算`,
            busy: false,
          });
          setMessages((prev) => [
            ...prev,
            {
              id: `he_solve_${Date.now()}`,
              role: "assistant",
              content:
                `### 手眼标定评判：**${grade}**（${res.verdict_label || ""}）\n` +
                `- 相机=\`${res.cam_id}\` · 模式=\`${res.mode}\` · 样本=${res.samples_used} 组\n` +
                `- 位置 RMSE = **${(res.residual_pos_rmse_m * 1000).toFixed(2)} mm** · 旋转 RMSE = **${rotDeg.toFixed(2)}°**\n` +
                (res.saved_to_shared
                  ? `- **共享目录**：\`${res.shared_file_path || res.shared_dir || ""}\`（已热重载至视觉服务与 \`palm_follow_v14\`）`
                  : "- **共享保护**：本次不合格，已保留原有效共享标定。请在右侧监控区剔除离群样本后重算。"),
            },
          ]);
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "handeye_clear_samples") {
        const sess = snapshot?.handeye_session;
        setCardStatus(card.card_id, { tone: "info", text: "正在清空已采集样本…", busy: true });
        try {
          const res = await client.clearHandEyeSamples(sess?.mode, sess?.cam_id);
          const sRes = await client.getHandEyeSession().catch(() => null);
          if (sRes?.handeye_session) {
            setSnapshot((prev) => (prev ? { ...prev, handeye_session: sRes.handeye_session } : prev));
          }
          upsertCardFields(card.card_id, [
            { match: "样本", fallbackName: "当前已采 / 有效样本", value: "0 / 0 (至少需 4 组)" },
          ]);
          setCardStatus(card.card_id, {
            tone: "info",
            text: `已清空手眼标定样本（移除 ${res.removed} 条），可重新从第 1 组开始采集`,
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "open_gravity_comp_wizard") {
        setCardStatus(card.card_id, { tone: "info", text: "正在打开重力补偿手动拖拽测试向导…", busy: true });
        try {
          const gst = await client.getGravityCompTestStatus();
          setSnapshot((prev) => (prev ? { ...prev, gravity_comp_test: gst } : prev));
          const scaleJ234 = `[${gst.gravity_ff_scale.slice(1, 4).map((v) => v.toFixed(3)).join(", ")}]`;
          const wizardCard: UICardSchema = {
            card_id: `wizard_grav_${Date.now().toString(36)}`,
            card_type: "CalibrationWizardCard",
            title: "重力补偿手动拖拽测试向导",
            summary:
              "开启纯重力补偿零刚度悬停（不录示教数据），用手将机械臂移动至多个姿态后松手观察是否稳定不下坠；支持 J2/J3/J4 实时 ±0.02 微调保存与 Space 快捷锁紧。",
            risk_tier: "L3_CONTACT_OR_CALIB",
            fields: [
              {
                name: "测试状态",
                value: gst.active ? "开启中 · 零刚度重力补偿 (按 Space 锁定)" : "待机 · 高刚度保位 (按 Space 开启)",
              },
              { name: "当前补偿系数 (J2/J3/J4)", value: scaleJ234 },
              { name: "当前实机角度 (°)", value: `[${gst.current_q_deg.map((v) => v.toFixed(1)).join(", ")}]` },
              { name: "松手漂移监测", value: gst.active ? "监测中" : "待开启（锁定保位）" },
            ],
            actions: [
              "grav_enter_comp",
              "grav_exit_lock",
              "grav_save_scale",
              "grav_reset_scale",
              "run_gravity_comp_test",
              "safe_home_now",
            ],
          };
          const guideMsg =
            "### 重力补偿手动拖拽测试向导\n" +
            `- **功能简介**：开启纯重力补偿零刚度状态（当前应用系数 J2/J3/J4 = \`${scaleJ234}\`），不录制示教数据，允许你直接用手将 B601-RS 拖放到空间不同位置并松手验证是否稳定悬停、不下坠。\n\n` +
            "**操作步骤**：\n" +
            "1. **步骤 1（使能与净空）**：确认机械臂周围 **0.6 m** 无障碍，并已在左侧安全栏点击 **「使能」**（急停键 `Pause` / `F12` 就绪）。\n" +
            "2. **步骤 2（开启重力补偿）**：单手轻扶大臂或末端，点击下方 **「开启重力补偿」**（或直接按 **空格键 `Space`**）。\n" +
            "3. **步骤 3（多姿态手移与松手测试）**：用手将机械臂平稳移动至高/中/低及不同伸展位置，每处缓缓松手观察 2–3 秒，结合卡片内「松手漂移监测」确认稳稳悬停、无下坠或上飘。\n" +
            "4. **步骤 4（可选实时微调并保存）**：若某个姿势明显偏沉或偏轻，可在卡片内点击对应轴 **J2 / J3 / J4 的 `+0.02` / `-0.02`** 实时生效感受，满意后点击 **「保存当前系数」** 写入配置。\n" +
            "5. **步骤 5（锁紧与归位）**：测试完成后点击 **「锁定当前位置 (Space)」** 或再按一次 **`Space`**（也可说「退出重力补偿」）原地平滑切回高刚度保位；需要收臂时点击 **「安全归位」**。";
          setCardStatus(card.card_id, { tone: "ok", text: "已在下方生成重力补偿手动拖拽测试向导", busy: false });
          setMessages((prev) => [
            ...prev,
            {
              id: `grav_wizard_${Date.now()}`,
              role: "assistant",
              content: guideMsg,
              card: wizardCard,
            },
          ]);
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "grav_enter_comp") {
        if (snapshot?.backend === "real" && !snapshot?.safety?.motors_enabled) {
          setCardStatus(card.card_id, {
            tone: "warn",
            text: "⚠️ 请先点击左侧安全栏「使能」确认周围净空后，再开启重力补偿",
            busy: false,
          });
          return;
        }
        setCardStatus(card.card_id, { tone: "info", text: "正在开启纯重力补偿零刚度状态…", busy: true });
        try {
          const gst = await client.enterGravityCompTest();
          setSnapshot((prev) => (prev ? { ...prev, gravity_comp_test: gst } : prev));
          setCardStatus(card.card_id, {
            tone: "ok",
            text: "🟢 已开启纯重力补偿：请用手移动到不同位置后松手观察（按 Space 原地锁紧）",
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "grav_exit_lock") {
        setCardStatus(card.card_id, { tone: "info", text: "正在平滑切回高刚度并原地锁紧…", busy: true });
        try {
          const gst = await client.exitGravityCompTest();
          setSnapshot((prev) => (prev ? { ...prev, gravity_comp_test: gst } : prev));
          setCardStatus(card.card_id, {
            tone: "ok",
            text: "✅ 已安全退出重力补偿并原地平滑锁紧（HOLD_GRAVITY，不下坠）",
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "grav_save_scale") {
        setCardStatus(card.card_id, { tone: "info", text: "正在备份快照并持久化当前重力补偿系数…", busy: true });
        try {
          const res = await client.saveGravityScale();
          setSnapshot((prev) => (prev ? { ...prev, gravity_comp_test: res } : prev));
          const s234 = `[${res.gravity_ff_scale.slice(1, 4).map((v) => v.toFixed(3)).join(", ")}]`;
          upsertCardFields(card.card_id, [
            { match: "当前补偿系数", fallbackName: "当前补偿系数 (J2/J3/J4)", value: s234 },
          ]);
          setCardStatus(card.card_id, {
            tone: "ok",
            text: `✅ 已保存并持久化新系数 ${s234}（RT 已同步）`,
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "grav_reset_scale") {
        setCardStatus(card.card_id, { tone: "info", text: "正在还原为上次保存的补偿系数…", busy: true });
        try {
          const res = await client.resetGravityScale();
          setSnapshot((prev) => (prev ? { ...prev, gravity_comp_test: res } : prev));
          const s234 = `[${res.gravity_ff_scale.slice(1, 4).map((v) => v.toFixed(3)).join(", ")}]`;
          upsertCardFields(card.card_id, [
            { match: "当前补偿系数", fallbackName: "当前补偿系数 (J2/J3/J4)", value: s234 },
          ]);
          setCardStatus(card.card_id, {
            tone: "info",
            text: `已还原至已保存系数 ${s234} 并同步到 RT 底层`,
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "grasp_pose_enter_drag") {
        if (!ensureRealMotorsEnabled(null, executionMode)) return;
        setCardStatus(card.card_id, { tone: "info", text: "正在开启重力补偿自由拖动…", busy: true });
        openPanel("monitor");
        try {
          const res = await client.visionGraspEnterPoseDrag();
          if (res.vision_grasp_session) {
            setSnapshot((prev) =>
              prev ? { ...prev, vision_grasp_session: res.vision_grasp_session } : prev
            );
          }
          setCardStatus(card.card_id, {
            tone: "ok",
            text: "已开启自由拖动：请轻扶机械臂拖至桌面最佳俯视观测位姿，然后点击「锁定记录并识别」",
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "grasp_pose_cancel_drag") {
        setCardStatus(card.card_id, { tone: "info", text: "正在退出自由拖动并锁紧当前位姿…", busy: true });
        try {
          const res = await client.visionGraspCancelPoseDrag();
          if (res.vision_grasp_session) {
            setSnapshot((prev) =>
              prev ? { ...prev, vision_grasp_session: res.vision_grasp_session } : prev
            );
          }
          setCardStatus(card.card_id, {
            tone: "ok",
            text: res.summary || "已退出自由拖动并锁紧当前位姿",
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "grasp_pose_record_detect") {
        if (!ensureRealMotorsEnabled(null, executionMode)) return;
        setCardStatus(card.card_id, { tone: "info", text: "正在锁紧机械臂、保存默认观测位姿并识别目标…", busy: true });
        openPanel("monitor");
        try {
          const res = await client.visionGraspRecordPoseAndDetect({
            execution_mode: executionMode,
            auto_detect: true,
          });
          if (res.vision_grasp_session) {
            setSnapshot((prev) =>
              prev ? { ...prev, vision_grasp_session: res.vision_grasp_session } : prev
            );
          }
          const cnt = res.objects?.length ?? res.vision_grasp_session?.detections_count ?? 0;
          const degStr = Array.isArray(res.observation_pose_deg)
            ? `[${res.observation_pose_deg.map((v) => v.toFixed(1) + "°").join(", ")}]`
            : "";
          setCardStatus(card.card_id, {
            tone: res.ok && cnt > 0 ? "ok" : "warn",
            text:
              res.ok && cnt > 0
                ? `已记录默认观测位姿 ${degStr} 并发现 ${cnt} 个目标 · 右侧五联监控已同步`
                : `已记录默认观测位姿 ${degStr}（${res.error || "暂未检出符合阈值目标"}）`,
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (
        action === "grasp_use_default_pose_detect" ||
        action === "grasp_home_detect" ||
        action === "grasp_move_observe_only"
      ) {
        if (!ensureRealMotorsEnabled(null, executionMode)) return;
        const detectNow = action !== "grasp_move_observe_only";
        setCardStatus(card.card_id, {
          tone: "info",
          text: detectNow ? "正在移至已记忆默认观测位姿并识别…" : "正在平滑回到默认观测位姿…",
          busy: true,
        });
        openPanel("monitor");
        try {
          const res = await client.visionGraspMoveObserveAndDetect({
            execution_mode: executionMode,
            detect: detectNow,
          });
          if (res.vision_grasp_session) {
            setSnapshot((prev) =>
              prev ? { ...prev, vision_grasp_session: res.vision_grasp_session } : prev
            );
          }
          if (!res.ok && res.needs_pose_setup) {
            setCardStatus(card.card_id, {
              tone: "warn",
              text: res.summary || "尚未记录默认观测位姿，请先点击「开启自由拖动设定位姿」",
              busy: false,
            });
            return;
          }
          const cnt = res.objects?.length ?? res.vision_grasp_session?.detections_count ?? 0;
          const algo = res.vision_grasp_session?.config?.grasp_algorithm || "obb";
          const isDry = Boolean(res.dry_run) || (snapshot?.backend === "real" && executionMode === "REAL_DRY_RUN");
          setCardStatus(card.card_id, {
            tone: isDry ? "warn" : !detectNow ? "ok" : cnt > 0 ? "ok" : "warn",
            text: isDry
              ? "⚠️ 当前为 Dry-Run 影子预演，真机未移动至默认观测位姿；请点击「切至真机 Auto」后重试"
              : !detectNow
              ? res.summary || "已平滑返回默认观测位姿"
              : cnt > 0
              ? `已完成默认位姿观测识别：发现 ${cnt} 个目标 · 算法 ${algo.toUpperCase()} · 右侧五联监控已就绪`
              : "已移至默认观测位姿扫描，但当前阈值下未检测到目标（可调低 threshold 或添加类别后重试）",
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "grasp_switch_real_auto") {
        setExecutionMode("REAL_AUTO");
        setCardStatus(card.card_id, {
          tone: "ok",
          text: "已切换至真机 Auto 模式，现可执行观测回位与真实视觉抓取",
          busy: false,
        });
      } else if (action === "grasp_rehearse_twin") {
        const vgSess = snapshot?.vision_grasp_session;
        setCardStatus(card.card_id, {
          tone: "info",
          text: "正在 3D 数字孪生中规划全流程预演与安全体检（不驱动真机）…",
          busy: true,
        });
        try {
          const res = await triggerTwinRehearsal({
            target: vgSess?.config?.selected_target || undefined,
            destination: vgSess?.config?.destination || undefined,
            mode: vgSess?.config?.action_mode || undefined,
            algorithm: vgSess?.config?.grasp_algorithm || undefined,
            motion_speed: vgSess?.config?.motion_speed || undefined,
          });
          const sc = res.rehearsal?.safety_check;
          setCardStatus(card.card_id, {
            tone: !res.ok ? "danger" : sc?.passed ? "ok" : "warn",
            text: !res.ok
              ? res.summary || res.error || "3D 孪生预演失败"
              : `${res.summary} · 已切换右侧至「3D 数字孪生」`,
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      } else if (action === "grasp_execute_full" || action === "grasp_execute_now") {
        if (!ensureRealMotorsEnabled(null, executionMode)) return;
        const moveObserveFirst = action === "grasp_execute_full";
        const vgSess = snapshot?.vision_grasp_session;
        setCardStatus(card.card_id, {
          tone: "info",
          text: moveObserveFirst ? "正在执行默认观测位姿 → 识别 → 抓取闭环…" : "正在执行视觉抓取…",
          busy: true,
        });
        openPanel("monitor");
        try {
          const res = await client.visionGraspExecute({
            force_tier:taskForce,
            home_first: moveObserveFirst,
            move_to_observe_first: moveObserveFirst,
            target: vgSess?.config?.selected_target || undefined,
            destination: vgSess?.config?.destination || undefined,
            mode: vgSess?.config?.action_mode || undefined,
            algorithm: vgSess?.config?.grasp_algorithm || undefined,
            motion_speed: vgSess?.config?.motion_speed || undefined,
            execution_mode: executionMode,
          });
          if (res.vision_grasp_session) {
            setSnapshot((prev) =>
              prev ? { ...prev, vision_grasp_session: res.vision_grasp_session } : prev
            );
          }
          if (!res.ok && res.needs_pose_setup) {
            setCardStatus(card.card_id, {
              tone: "warn",
              text: res.summary || "尚未设定默认观测位姿，请先开启自由拖动摆位并记录",
              busy: false,
            });
            return;
          }
          const pickData = res.pick ?? {};
          const isDry =
            Boolean(res.dry_run) ||
            Boolean(pickData["dry_run"]) ||
            (snapshot?.backend === "real" && executionMode === "REAL_DRY_RUN");
          const tactileWarn =
            typeof pickData["tactile_warning"] === "string"
              ? pickData["tactile_warning"]
              : res.vision_grasp_session?.tactile_warning || "";
          const warnMsg = tactileWarn ? `（${tactileWarn}）` : "";
          const algoRaw =
            typeof pickData["algorithm_used"] === "string"
              ? pickData["algorithm_used"]
              : vgSess?.config?.grasp_algorithm || "obb";
          const targetUsed =
            typeof pickData["target_label"] === "string"
              ? pickData["target_label"]
              : typeof pickData["target"] === "string"
              ? pickData["target"]
              : vgSess?.config?.selected_target || "auto";
          setCardStatus(card.card_id, {
            tone: !res.ok ? "danger" : isDry ? "warn" : tactileWarn ? "warn" : "ok",
            text: !res.ok
              ? res.summary || res.error || "视觉抓取失败"
              : isDry
              ? `⚠️ 仅完成 Dry-Run 3D 影子预演，真机未实际动作；点击上方「切至真机 Auto」即可实机抓取`
              : `✅ 视觉抓取完成 · 算法=${algoRaw.toUpperCase()} · 目标=${targetUsed}${warnMsg}`,
            busy: false,
          });
        } catch (err) {
          setCardStatus(card.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
        }
      }
    });
  };

  const handleToggleRecording = async () => {
    await runSafe("MCAP 录包", async () => {
      if (snapshot?.recording?.active) {
        await client.stopMcap();
      } else {
        await client.startMcap("studio");
      }
      const mRes = await client.listMcap();
      setMcapFiles(mRes.recordings);
    });
  };

  const loadMcapFile = async (fileId: string) => {
    setMcapPlaying(false);
    const seq = ++mcapReqSeqRef.current;
    setSelectedMcap(fileId);
    setTimeline(undefined);
    setReplayJoints(null);
    setReplayGripperDeg(null);
    setReplayCamB64(null);
    setMcapDuration(0);
    await runSafe("加载 MCAP", async () => {
      const tl = await client.getMcapTimeline(fileId);
      if (seq !== mcapReqSeqRef.current) return;
      setTimeline(tl);
      setMcapDuration(tl.duration_s);
      setMcapTime(0);
      const fr = await client.getMcapFrame(fileId, 0);
      if (seq !== mcapReqSeqRef.current) return;
      setReplayJoints(fr.joint_state?.q_act_rad ?? null);
      setReplayGripperDeg(fr.joint_state?.gripper_deg ?? null);
      setReplayCamB64(fr.camera_rgb_b64 ?? null);
    });
  };

  const scrubMcap = async (t: number, force = false) => {
    setMcapTime(t);
    if (!selectedMcap) return;
    const now = performance.now();
    if (!force && now - mcapScrubLastRef.current < 80) return;
    mcapScrubLastRef.current = now;
    const seq = ++mcapReqSeqRef.current;
    try {
      const fr = await client.getMcapFrame(selectedMcap, t);
      if (seq !== mcapReqSeqRef.current) return;
      setReplayJoints(fr.joint_state?.q_act_rad ?? null);
      setReplayGripperDeg(fr.joint_state?.gripper_deg ?? null);
      setReplayCamB64(fr.camera_rgb_b64 ?? null);
    } catch {
      if (seq === mcapReqSeqRef.current) {
        setReplayJoints(null);
        setReplayGripperDeg(null);
        setReplayCamB64(null);
        setMcapPlaying(false);
        setUiError("回放帧读取失败，已暂停，请重新定位时间。");
      }
    }
  };

  useEffect(() => {
    if (!mcapPlaying || !selectedMcap || mcapDuration <= 0) return;
    const timer = window.setInterval(() => {
      setMcapTime((prev) => {
        const next = prev + 0.1;
        if (next >= mcapDuration) {
          setMcapPlaying(false);
          void scrubMcap(mcapDuration, true);
          return mcapDuration;
        }
        void scrubMcap(next, true);
        return next;
      });
    }, 100);
    return () => window.clearInterval(timer);
  }, [mcapPlaying, selectedMcap, mcapDuration]);

  const handleDeleteMcap = async (fileId: string) => {
    const ok = await requestConfirm({
      title: "删除 MCAP 录像",
      badge: "不可恢复",
      tone: "danger",
      description: `确认删除黑盒录像「${fileId}」？`,
      confirmLabel: "确认删除",
    });
    if (!ok) return;
    await runSafe("删除 MCAP", async () => {
      await client.deleteMcap(fileId);
      if (selectedMcap === fileId) {
        setMcapPlaying(false);
        setSelectedMcap("");
        setReplayJoints(null);
        setReplayGripperDeg(null);
        setReplayCamB64(null);
      }
      setMcapChecked((prev) => {
        const copy = { ...prev };
        delete copy[fileId];
        return copy;
      });
      setMcapFiles((await client.listMcap()).recordings);
    });
  };

  const handleDeleteMcapBatch = async (opts: { file_ids?: string[]; all?: boolean }) => {
    const count = opts.all ? mcapFiles.length : (opts.file_ids?.length ?? 0);
    if (count === 0) return;
    const ok = await requestConfirm({
      title: opts.all ? "清空全部 MCAP 录像" : `批量删除 ${count} 个 MCAP 录像`,
      badge: "批量清理",
      tone: "danger",
      description: opts.all
        ? "确认清空全部已停止录制的黑盒录像？（正在录制中的文件会自动保留）"
        : `确认删除选中的 ${count} 个黑盒录像？`,
      confirmLabel: "确认删除",
    });
    if (!ok) return;
    await runSafe("批量删除 MCAP", async () => {
      const res = await client.deleteMcapBatch(opts);
      if (res.deleted.includes(selectedMcap)) {
        setMcapPlaying(false);
        setSelectedMcap("");
        setReplayJoints(null);
        setReplayGripperDeg(null);
        setReplayCamB64(null);
      }
      setMcapChecked({});
      setMcapFiles((await client.listMcap()).recordings);
    });
  };

  const cardLiveTelemetry: CardLiveTelemetry | undefined = useMemo(() => {
    if (!snapshot) return undefined;
    const js = snapshot.joint_state;
    const rad = Array.isArray(js?.q_act_rad) ? js.q_act_rad : [];
    const jointsDeg = rad.length === 6 ? rad.map((r) => (r * 180) / Math.PI) : undefined;
    const tauExtArr = Array.isArray(js?.tau_ext_gmo_nm) ? js.tau_ext_gmo_nm : [];
    const tauExtNormNm = Math.sqrt(tauExtArr.reduce((acc, v) => acc + Number(v || 0) ** 2, 0));
    return {
      client, tcp: js?.tcp_pos_m,
      gripperDeg: typeof js?.gripper_deg === "number" ? js.gripper_deg : undefined,
      jointsDeg,
      totalForceAdc: typeof snapshot.tactile?.total_force_adc === "number" ? snapshot.tactile.total_force_adc : undefined,
      freeTeachActive: Boolean(snapshot.free_teach?.active || snapshot.safety?.active_mode === 8),
      freeTeach: snapshot.free_teach,
      motorsEnabled: Boolean(snapshot.safety?.motors_enabled),
      executionMode,
      isRealBackend: snapshot.backend === "real",
      gravityComp: snapshot.gravity_comp_test,
      handeyeSession: snapshot.handeye_session,
      visionGraspSession: snapshot.vision_grasp_session,
      detectedObjects: snapshot.detected_objects ?? [],
      tactileIncident:snapshot.tactile_guard?.incident?.first?.reason_code,
      tactileOnline: snapshot.tactile?.sensor_ok ?? snapshot.mock_sensors !== false,
      tactileLeftAdc: typeof snapshot.tactile?.left_force_adc === "number" ? snapshot.tactile.left_force_adc : undefined,
      tactileRightAdc: typeof snapshot.tactile?.right_force_adc === "number" ? snapshot.tactile.right_force_adc : undefined,
      skillWorkspace: snapshot.skill_workspace as Record<string, unknown> | undefined,
      sortingSession: snapshot.sorting_session as Record<string, unknown> | undefined,
      eskfTracking: snapshot.eskf_tracking as Record<string, unknown> | undefined,
      mitAutotune: snapshot.mit_autotune as Record<string, unknown> | undefined,
      tactileCalibSession: snapshot.tactile_calib_session as Record<string, unknown> | undefined,
      gripperCheckSession: snapshot.gripper_check_session as Record<string, unknown> | undefined,
      tauExtNormNm,
    };
  }, [snapshot, executionMode, client]);

  const navItems: Array<{ id: TabId; label: string; icon: React.ReactNode; badge?: number }> = [
    { id: "monitor", label: "五联监控", icon: <Activity size={15} /> },
    { id: "twin", label: "3D 数字孪生", icon: <Box size={15} /> },
    { id: "skills", label: "技能库", icon: <Zap size={15} />, badge: skills.length || undefined },
    { id: "graph", label: "混合任务图", icon: <GitBranch size={15} /> },
    { id: "urdf", label: "URDF 硬件装配", icon: <Wrench size={15} /> },
    { id: "motors", label: "电机与总线", icon: <Cpu size={15} /> },
    { id: "calib", label: "标定与调参", icon: <Sliders size={15} /> },
    { id: "mlrl", label: "ML & RL 工坊", icon: <Brain size={15} /> },
    { id: "mcap", label: "黑盒与设置", icon: <Disc size={15} /> },
  ];

  const activeNavMeta = activePanel ? navItems.find((n) => n.id === activePanel) : null;
  const lastNavMeta = navItems.find((n) => n.id === lastPanel);
  const isWelcomeOnly = messages.length === 1 && messages[0]?.id === "welcome" && !snapshot?.active_graph?.pending_card;

  return (
    <div className="rb-shell">
      {inbox.length > 0 && <aside className="rb-motion-inbox" aria-live="polite">
        <strong>{inbox.length} 项待本机确认</strong>
        <span>{inbox[0].source} · {inbox[0].path} · {inbox[0].expires_in_s}s</span>
        <button onClick={() => void runSafe("拒绝提案", () => client.rejectMotion(inbox[0].approval_id))}>拒绝</button>
        <button onClick={() => void runSafe("本机确认", () => client.reviewMotion(inbox[0]))}>核对参数</button>
      </aside>}
      <SafetyTopBar
        snapshot={snapshot}
        connected={connected}
        executionMode={executionMode}
        onModeChange={handleModeChange}
        themePreset={themePreset}
        onThemeChange={setThemePreset}
        onRobotCommand={(op) => void execRobotCommand(`机器人指令 (${op})`, op)}
        onToggleRecording={() => void handleToggleRecording()}
        onOpenGuide={() => setGuideOpen(true)}
        sidePanelOpen={activePanel !== null}
        sidePanelLabel={activeNavMeta?.label || lastNavMeta?.label}
        onToggleSidePanel={toggleSidePanel}
      />
      <CartesianImpedanceLiveBar
        client={client}
        snapshot={snapshot}
        runSafe={runSafe}
        activePanel={activePanel}
        onOpenTuning={() => openPanel("twin")}
      />
      <TcpPivotLiveBar
        client={client}
        snapshot={snapshot}
        runSafe={runSafe}
        activePanel={activePanel}
        onOpenTuning={() => openPanel("twin")}
      />
      {snapshot?.handeye_session?.active && activePanel !== "calib" && (
        <div className="rb-live-bar is-cyan">
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <span className="rb-pill rb-pill-ok">手眼标定实时会话</span>
            <span className="rb-mono rb-muted" style={{ fontSize: 11.5 }}>
              {snapshot.handeye_session.cam_id} · {snapshot.handeye_session.mode === "eye_to_hand" ? "ETH" : "EIH"} · 样本{" "}
              {snapshot.handeye_session.valid_count}/{snapshot.handeye_session.sample_count}
            </span>
          </div>
          <button type="button" className="rb-btn rb-btn-primary" onClick={() => openPanel("calib")}>
            查看手眼实时画面
          </button>
        </div>
      )}

      <div
        ref={bodyRef}
        className={`rb-body ${activePanel ? "has-side-panel" : ""} ${navCollapsed ? "nav-collapsed" : ""} ${panelMaximized && activePanel ? "panel-maximized" : ""} ${panelDragging ? "is-resizing" : ""}`}
        style={{ "--panel-width": `${panelWidthPct}%` } as React.CSSProperties}
      >
        {/* Borderless Minimalist Sidebar / 52px Collapsible Zen Rail */}
        <nav className="rb-nav" data-collapsed={navCollapsed ? "true" : "false"}>
          <div className="rb-nav-top">
            {!navCollapsed && (
              <>
                <button
                  type="button"
                  className="rb-nav-profile-trigger rb-mono"
                  onClick={() => setProfileMenuOpen((v) => !v)}
                  title={`当前硬件档案: ${snapshot?.profile_id || profiles[0]?.profile_id || "b601_rs"}`}
                >
                  <span className="rb-nav-profile-name">
                    {(snapshot?.profile_id || profiles[0]?.profile_id || "b601_rs").replace(/^b601_rs_/, "")}
                  </span>
                  <ChevronDown size={11} className="rb-muted" style={{ flexShrink: 0 }} />
                </button>
                {profileMenuOpen && (
                  <div className="rb-popover-menu" style={{ minWidth: 184, maxWidth: 186 }}>
                    {profiles.map((p) => {
                      const active = p.profile_id === (snapshot?.profile_id || profiles[0]?.profile_id);
                      return (
                        <button
                          key={p.profile_id}
                          type="button"
                          className={`rb-popover-item rb-mono ${active ? "active" : ""}`}
                          onClick={async () => {
                            setProfileMenuOpen(false);
                            await runSafe("切换硬件档案", async () => {
                              await switchHardware(p.profile_id);
                            });
                          }}
                          title={p.description}
                        >
                          <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                            {p.description || p.profile_id}
                          </span>
                          {active && <Check size={11} style={{ flexShrink: 0 }} />}
                        </button>
                      );
                    })}
                  </div>
                )}
              </>
            )}
            <button
              type="button"
              className="rb-icon-btn"
              onClick={() => {
                setProfileMenuOpen(false);
                setNavCollapsed((v) => !v);
              }}
              title={navCollapsed ? "展开左侧工作区栏" : "收起为 52px Zen 图标栏"}
              aria-label="Toggle Sidebar"
            >
              {navCollapsed ? <PanelLeftOpen size={15} /> : <PanelLeftClose size={15} />}
            </button>
          </div>

          {!navCollapsed && <div className="rb-nav-label">Workspace</div>}
          {navItems.map((item) => (
            <button
              key={item.id}
              className={`rb-nav-btn ${activePanel === item.id ? "active" : ""}`}
              onClick={() => toggleNavPanel(item.id)}
              title={activePanel === item.id ? `${item.label}（再次点击收起右侧面板）` : `${item.label}（在右侧打开）`}
            >
              {item.icon}
              {!navCollapsed && <span>{item.label}</span>}
              {!navCollapsed && item.badge !== undefined && <span className="rb-nav-badge rb-mono">{item.badge}</span>}
            </button>
          ))}

          {/* Dedicated Left-Sidebar Robot Safety Control Dock (Away from Top-Right Window Close) */}
          <div className={`rb-nav-safety ${navCollapsed ? "collapsed" : ""}`}>
            {!navCollapsed && (
              <div className="rb-nav-safety-head">
                <span>Safety</span>
                <span className="rb-mono">F12</span>
              </div>
            )}
            <div className="rb-nav-safety-row">
              {snapshot?.safety?.motors_enabled ? (
                <button
                  type="button"
                  className="rb-safety-btn"
                  onClick={() => void execRobotCommand("失能电机", "disable")}
                  title="平滑停靠并失能 48V 电机"
                >
                  <PowerOff size={13} />
                  {!navCollapsed && <span>失能</span>}
                </button>
              ) : snapshot?.backend === "real" && (snapshot.safety?.can_error || snapshot.safety?.bus_released || !snapshot.safety?.can_feedback_fresh) ? (
                <button
                  type="button"
                  className="rb-safety-btn"
                  title={snapshot.safety?.can_error || (snapshot.safety?.bus_released ? "CAN 总线正在维护" : "等待七轴反馈，请检查供电、急停和接线")}
                  onClick={() => openPanel("motors")}
                >
                  <Cpu size={13} />
                  {!navCollapsed && <span>{snapshot.safety?.bus_released ? "维护中" : snapshot.safety?.can_error ? "CAN 异常" : "等反馈"}</span>}
                </button>
              ) : (
                <button
                  type="button"
                  className="rb-safety-btn is-ok"
                  disabled={locked}
                  onClick={() => void execRobotCommand("使能电机", "enable")}
                  title="使能 48V 电机进入重力保位"
                >
                  <Power size={13} />
                  {!navCollapsed && <span>使能</span>}
                </button>
              )}

              <button
                type="button"
                className="rb-safety-btn"
                onClick={() => void execRobotCommand("安全归位", "safe_home")}
                disabled={locked || ["planning", "running"].includes(snapshot?.safety?.home_status || "")}
                title={locked ? "请先排除故障并手动复位" : "安全归位（RightCtrl+RightAlt+H）"}
              >
                <Home size={13} />
                {!navCollapsed && <span>归位</span>}
              </button>
            </div>

            {snapshot?.safety?.rt_connected !== false && (snapshot?.safety?.estop_latched || snapshot?.safety?.m6_fault_latched) ? (
              <button
                type="button"
                className="rb-safety-estop is-reset"
                disabled={snapshot?.backend === "real" && !snapshot.safety?.reset_ready}
                onClick={() => void execRobotCommand("复位急停 / 清除故障", "clear_estop")}
                title={
                  snapshot?.safety?.estop_latched
                    ? "解除急停锁存状态"
                    : `清除 M6 伺服保护故障 (${snapshot?.safety?.m6_reason || "fault"})`
                }
              >
                <RotateCcw size={13} />
                {!navCollapsed && <span>{snapshot?.safety?.estop_latched ? "复位急停" : "清除 M6 故障"}</span>}
              </button>
            ) : (
              <button
                type="button"
                className="rb-safety-estop"
                onClick={() => void execRobotCommand("硬急停", "estop")}
                title="全局硬急停（快捷键: F12 / Pause）· 高阻尼保位不坠臂"
              >
                <OctagonAlert size={13} strokeWidth={2.3} />
                {!navCollapsed && <span>E-STOP 急停</span>}
              </button>
            )}
          </div>

          {!navCollapsed && (
            <div className="rb-nav-footer rb-mono">
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <span>Plugins</span>
                <span>{connected ? plugins.length : "未知"}</span>
              </div>
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <span>Engine</span>
                <span>{snapshot?.backend || "未知"}</span>
              </div>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span>Vision</span>
                <button
                  disabled={!connected || !snapshot}
                  type="button"
                  className="rb-mini-btn"
                  style={{ padding: "1px 5px", fontSize: 10 }}
                  onClick={() =>
                    void runSafe("卸载视觉模型", async () => {
                      const r = await client.unloadVisionModels();
                      setSnapshot((prev) =>
                        prev
                          ? {
                              ...prev,
                              vision_models: r.vision_models,
                              world_watcher: r.world_watcher,
                              vision_grasp_session: r.vision_grasp_session ?? prev.vision_grasp_session,
                            }
                          : prev
                      );
                    })
                  }
                  title="按需视觉模型状态（闲置 60s 自动卸载显存；点击立即清框并释放显存）"
                >
                  {!snapshot
                    ? "未知"
                    : snapshot.world_watcher?.enabled || (snapshot.vision_models?.active_consumers?.length ?? 0) > 0
                    ? "运行中"
                    : snapshot.vision_models?.any_loaded
                    ? "已加载"
                    : "待机"}
                </button>
              </div>
              <div
                style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}
                title={`自动同步系统显示器刷新率（当前驱动：${getDesktopEngine()}，支持多屏拖动或系统改频热切换）`}
              >
                <span>Display</span>
                <span className={displayHz >= 100 ? "rb-text-ok" : undefined}>
                  {Math.round(displayHz)} Hz
                </span>
              </div>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  paddingTop: 2,
                  marginTop: 4,
                }}
                title="ReBot Hub Studio 软件版本"
              >
                <span>Version</span>
                <span>{snapshot?.app_version ? "v" + snapshot.app_version : "未知"}</span>
              </div>
            </div>
          )}
          {navCollapsed && (
            <div
              className="rb-mono rb-muted"
              style={{ marginTop: 8, paddingTop: 2, fontSize: 10, textAlign: "center", width: "100%" }}
              title="ReBot Hub Studio 软件版本"
            >
              {snapshot?.app_version ? "v" + snapshot.app_version : "未知"}
            </div>
          )}
        </nav>

        {/* Center Main Canvas: Antigravity-Style Minimalist Agent Chat */}
        <main className={`rb-chat-main ${panelMaximized && activePanel ? "is-hidden" : ""}`}>
          <div className="rb-chat-head">
            <div className="rb-chat-head-left">
              <span className="rb-prism-glyph">
                <Sparkles size={11} />
              </span>
              <span>ReBot Agent</span>
              <span className="rb-pill rb-mono">
                {(snapshot?.llm ?? llmFallback)?.effective_label ||
                  (snapshot?.llm ?? llmFallback)?.active_label ||
                  (snapshot?.llm ?? llmFallback)?.active_backend ||
                  "mock"}
              </span>
            </div>
            <div className="rb-row" style={{ gap: 2 }}>
              <button
                className="rb-icon-btn"
                title={snapshot?.voice?.tts_enabled === false ? "开启语音播报" : "静音语音播报"}
                onClick={() =>
                  void client.toggleVoice({ tts_enabled: !(snapshot?.voice?.tts_enabled ?? true) })
                }
              >
                {snapshot?.voice?.tts_enabled === false ? <VolumeX size={13} /> : <Volume2 size={13} />}
              </button>
              <button
                className="rb-icon-btn"
                title="清空对话与 Agent 短期记忆"
                onClick={async () => {
                  const ok = await requestConfirm({
                    title: "清空当前会话与短期记忆",
                    badge: "SESSION RESET",
                    tone: "warning",
                    description: "将清除当前对话记录与短期上下文记忆，不会影响已保存的技能库、标定参数或历史归档会话。",
                    checklist: [
                      "已保存的示教路径与长期技能保留不变",
                      "如需保留当前对话，可点击「取消」后改用「+ 新会话」",
                    ],
                    confirmLabel: "确认清空",
                    cancelLabel: "取消",
                  });
                  if (!ok) return;
                  void client.removeHistory("sessions",agentOptions.session_id).catch(()=>{});
                  setAgentOptions({...agentOptions,session_id:agentId()});
                  void client.clearAgentMemory().catch(() => {});
                  setMessages([
                    {
                      id: "reset",
                      role: "assistant",
                      content: "会话上下文与 Agent 短期记忆已清空，随时下达新指令。",
                      tier: "ready",
                    },
                  ]);
                }}
              >
                <Trash2 size={13} />
              </button>
            </div>
          </div>

          {/* Sticky Real-Hardware Safety Fault & Degradation Banner */}
          {(() => {
            const sf = snapshot?.safety;
            const faults: Array<{ severity: "danger" | "warn"; text: string; actionLabel?: string; onAction?: () => void }> = [];
            if (snapshot?.backend === "real" && sf?.rt_connected === false) {
              faults.push({ severity: "danger", text: (sf.can_error || "实时服务离线") + "。电机状态未知，无法确认软件急停。请检查现场安全和硬件急停。" });
            } else if (sf && (sf.estop_latched || sf.m6_fault_latched)) {
              const cause = sf.estop_source || sf.m6_reason || "L0";
              const secondary = [...new Set([...(sf.secondary_faults || []), sf.m6_reason])]
                .filter((reason) => reason && reason !== cause);
              faults.push({ severity: "danger", text: [
                "运动已锁定 · 等待人工复位",
                "首次故障 · " + cause,
                secondary.length ? "后续故障 · " + secondary.join("、") : "",
                snapshot?.backend === "real" ? `七轴反馈 · ${sf.can_feedback_count ?? 0}/7${sf.can_missing_ids?.length ? "，缺失 " + sf.can_missing_ids.join("、") : ""}` : "",
                sf.feedback_jump_ids?.length ? "反馈跳变 · " + sf.feedback_jump_ids.map(id => "J" + id).join("、")
                  : snapshot?.backend === "real" ? (sf.feedback_trusted ? "反馈检查通过" : "姿态等待核实") : "",
                ...Object.entries(sf.reset_checks || {}).map(([item, ok]) => (ok ? "✓ " : "待检查 · ") + item),
                ...(sf.reset_blockers || []).map(reason => "待处理 · " + reason),
                sf.home_status === "failed" ? "归位失败 · " + sf.home_error : "归位 · 等待复位",
                sf.reset_ready ? "复位条件已满足，请核实现场。复位后需单独请求归位。" : "",
              ].filter(Boolean).join("\n"),
              actionLabel: sf.reset_ready ? "复位急停及故障" : undefined,
              onAction: () => void execRobotCommand("复位急停及故障", "clear_estop") });
            }
            if (sf?.home_status && sf.home_status !== "idle" && !locked) {
              const angle = sf.home_gripper_deg == null ? "" : `，夹爪实测 ${sf.home_gripper_deg.toFixed(1)}°`;
              const messages = { planning: "检查归位路径", running: "归位中，请等待到位确认",
                arrived: "已确认归位" + angle, arm_arrived: "机械臂已归位，" + (sf.home_error || "夹爪暂停闭合") + angle, failed: "归位失败 · " + sf.home_error };
              faults.push({severity: sf.home_status === "failed" ? "danger" : "warn", text: messages[sf.home_status]});
            }
            if (sf?.watchdog_tripped) {
              faults.push({
                severity: "danger",
                text: "L0 通信看门狗触发超时：已自动切换安全保位，请检查 CAN0 / 遥操链路。",
              });
            }
            if ((sf?.can_consecutive_failures ?? 0) > 0) {
              faults.push({
                severity: "danger",
                text: `CAN 总线连续通信异常 (${sf?.can_consecutive_failures} 次，累计 ${sf?.can_total_failures ?? 0} 次)：请检查 PCAN-USB 接线与 48V 供电。`,
              });
            }
            if (typeof sf?.thermal_speed_scale === "number" && sf.thermal_speed_scale < 0.99) {
              faults.push({
                severity: "warn",
                text: `电机温升限速已激活（最高 MOS ${(sf.max_mos_temp_c ?? 0).toFixed(0)}°C · 速度系数 ${(sf.thermal_speed_scale * 100).toFixed(0)}%）。`,
              });
            }
            if (snapshot?.has_tactile && snapshot?.mock_sensors === false && snapshot?.tactile?.sensor_ok === false) {
              faults.push({
                severity: "warn",
                text: "SEN0705 触觉指垫离线（/dev/tactile_left / /dev/tactile_right 未响应，请检查 CH343P 接线）：V13.1 抓取需恢复双侧触觉并通过核验。",
              });
            }
            if (snapshot?.backend === "real" && sf?.evdev_active_devices === 0) {
              faults.push({
                severity: "warn",
                text: "系统级 /dev/input evdev 全局急停热键未激活（请将用户加入 input 组）；界面内 F12 / Pause 与左侧红色 E-STOP 按钮仍实时生效。",
              });
            }
            for (const c of snapshot?.cameras ?? []) {
              if (c.required && !snapshot?.mock_sensors && (c.warming || c.camera_error || !c.active)) {
                faults.push({severity: "warn", text: `${c.cam_id} · ${c.camera_error || "等待相机就绪"}，依赖该相机的任务暂停`,
                  actionLabel: "检查相机", onAction: () => openPanel("urdf")});
              }
            }
            const awaitingCameraSlots = (snapshot?.cameras ?? [])
              .filter((c) => c.awaiting_selection)
              .map((c) => c.mount_slot);
            if (snapshot?.mock_sensors === false && awaitingCameraSlots.length > 0) {
              faults.push({
                severity: "warn",
                text: `外置 USB 相机（${awaitingCameraSlots.join(" / ")}）尚未绑定。进入硬件页点击「扫描 /dev/video*」即可读取设备并手动选择机位。`,
                actionLabel: "去扫描并绑定",
                onAction: () => {
                  openPanel("urdf");
                  window.setTimeout(() => {
                    document.getElementById("usb-camera-assign-card")?.scrollIntoView({ behavior: "smooth", block: "start" });
                  }, 60);
                },
              });
            }
            if (faults.length === 0 && !uiError) return null;
            const hasDanger = faults.some((f) => f.severity === "danger");
            return (
              <div className="rb-chat-alerts">
                {faults.length > 0 && (
                  <div className={`rb-fault-banner ${hasDanger ? "is-danger" : "is-warn"}`} role="alert">
                    <div className="rb-fault-list">
                      {faults.map((f, idx) => (
                        <div key={idx} className="rb-fault-row">
                          <AlertTriangle size={14} style={{ flexShrink: 0, marginTop: 1 }} />
                          <span style={{whiteSpace: "pre-line"}}>{f.text}</span>
                          {f.actionLabel && f.onAction && (
                            <button type="button" className="rb-btn rb-btn-primary" style={{ padding: "2.5px 9px", fontSize: 11 }} onClick={f.onAction}>
                              <RotateCcw size={11} />
                              {f.actionLabel}
                            </button>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
                {uiError && (
                  <div className="rb-toast-err" role="alert">
                    <div style={{ display: "flex", alignItems: "center", gap: 7, minWidth: 0 }}>
                      <AlertTriangle size={14} style={{ flexShrink: 0 }} />
                      <span className="rb-mono" style={{ fontSize: 11.5, wordBreak: "break-word" }}>
                        {uiError}
                      </span>
                    </div>
                    <button
                      type="button"
                      className="rb-icon-btn"
                      onClick={() => setUiError("")}
                      title="关闭提示"
                      aria-label="Close error"
                    >
                      <X size={13} />
                    </button>
                  </div>
                )}
              </div>
            );
          })()}

          <div className={`rb-chat-list ${isWelcomeOnly && !activePanel ? "is-welcome" : ""}`} ref={chatListRef}>
            <div className="rb-chat-column">
              {isWelcomeOnly && (
                <div className="rb-chat-hero">
                  <span className="rb-chat-hero-mark">
                    <Sparkles size={18} />
                  </span>
                  <h1 className="rb-chat-hero-title">ReBot Agent</h1>
                  <div className="rb-station-summary">
                    <span>{!connected ? "工作站离线" : snapshot?.backend === "real" ? "真机工作站" : "仿真工作站"}</span>
                    <span>{snapshot?.profile_id || "装配未知"}</span>
                    <span>{!connected || !snapshot ? "状态未知" : snapshot.active_graph?.cancel_requested ? "中止中" :
                      snapshot.active_graph?.pause_requested ? "暂停请求中" :
                      ({"running":"运行中","paused":"已暂停","succeeded":"已完成","failed":"执行失败","cancelled":"已取消","idle":"空闲"} as Record<string,string>)[snapshot.active_graph?.status] || "空闲"}</span>
                    {lastUpdate && <time>最近更新 {lastUpdate}</time>}
                  </div>
                  <div className="rb-station-actions">
                    <button onClick={() => openPanel("skills")}>选择技能</button>
                    <button onClick={() => openPanel("graph")}>任务图</button>
                    <button onClick={() => openPanel("motors")}>电机与总线</button>
                  </div>
                </div>
              )}
              {messages.map((m) => (
                <div key={m.id} className={`rb-turn ${m.role}`}>
                  {m.role === "user" ? (
                    <div className="rb-bubble-user">{m.content}</div>
                  ) : (
                    <div className="rb-assistant-block">
                      {!m.streaming && (m.tier || m.backend) && (
                        <div className="rb-turn-meta rb-mono">
                          <span className={`rb-turn-meta-dot ${m.tier === "reflex" ? "is-reflex" : ""}`} />
                          {m.tier && <span>{m.tier}</span>}
                          {m.backend && <span>· {m.backend}</span>}
                          {typeof m.latencyMs === "number" && <span>· {m.latencyMs.toFixed(0)} ms</span>}
                        </div>
                      )}
                      <AgentTraceBlock
                        streaming={m.streaming}
                        statusText={m.statusText}
                        thinking={m.thinking}
                        steps={m.traceSteps}
                        latencyMs={m.latencyMs}
                      />
                      {m.content ? (
                        <><AssistantText text={m.content}/>{m.extra && <>
                          <TargetPicker extra={m.extra} snapshot={snapshot} choose={setChatInput}/>
                          <Evidence client={client} extra={m.extra} go={gotoFeature}/>
                        </>}</>
                      ) : m.streaming ? (
                        <div className="rb-assistant-skeleton" aria-hidden="true">
                          <span />
                          <span />
                        </div>
                      ) : null}
                      {m.card && (
                        <ErrorBoundary resetKey={m.card.card_id} label="交互卡片" compact>
                        <ServerDrivenCard
                          card={m.card}
                          onAction={(a, c) => void handleCardAction(a, c)}
                          liveTelemetry={cardLiveTelemetry}
                          inlineStatus={cardStatuses[m.card.card_id]}
                          onGripperJogTarget={(tgt, c) => void handleGripperJog(c, { targetDeg: tgt })}
                          onGripperJogDelta={(delta, c) => void handleGripperJog(c, { deltaDeg: delta })}
                          onGravityTune={(jointIdx, delta, c) => void handleGravityTune(jointIdx, delta, c)}
                          onHandEyeConfigChange={(patch, c) => {
                            void client
                              .updateHandEyeSession(patch)
                              .then((r) => {
                                setSnapshot((prev) => (prev ? { ...prev, handeye_session: r.handeye_session } : prev));
                                upsertCardFields(c.card_id, [
                                  { match: "相机", fallbackName: "相机 / 型号", value: `${r.handeye_session.cam_id} (${r.handeye_session.camera_model || r.handeye_session.cam_id})` },
                                  { match: "模式", fallbackName: "模式", value: r.handeye_session.mode },
                                  { match: "标定方式", fallbackName: "标定方式", value: r.handeye_session.workflow_mode },
                                  { match: "标定板参数", fallbackName: "标定板参数", value: `${r.handeye_session.aruco_dict} · ${Math.round(r.handeye_session.marker_size_m * 1000)} mm` },
                                ]);
                              })
                              .catch((err) => setCardStatus(c.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false }));
                          }}
                          onHandEyeDeleteOutlier={(sampleIdx, c) => {
                            const sess = snapshot?.handeye_session;
                            void runSafe("剔除离群样本并重算", async () => {
                              const dRes = await client.deleteHandEyeSample(sampleIdx, sess?.mode, sess?.cam_id);
                              setSnapshot((prev) => (prev ? { ...prev, handeye_session: dRes.handeye_session } : prev));
                              await handleCardAction("handeye_solve", c);
                            });
                          }}
                          onHandEyeForceSave={(c) => {
                            const sess = snapshot?.handeye_session;
                            void runSafe("强制覆盖共享库", async () => {
                              const solved = await client.solveHandEye({
                                mode: sess?.mode || "eye_in_hand",
                                cam_id: sess?.cam_id || "wrist_rgbd",
                                auto_sample_if_insufficient: false,
                                force_save: true,
                                marker_size_m: sess?.marker_size_m ?? 0.05,
                                aruco_dict: sess?.aruco_dict ?? "DICT_4X4_50",
                              });
                              const sRes = await client.getHandEyeSession().catch(() => null);
                              if (sRes?.handeye_session) {
                                setSnapshot((prev) => (prev ? { ...prev, handeye_session: sRes.handeye_session } : prev));
                              }
                              setCardStatus(c.card_id, {
                                tone: "ok",
                                text: `已强制写入共享库: ${solved.shared_file_path || solved.shared_dir || ""}`,
                                busy: false,
                              });
                            });
                          }}
                          onVisionGraspConfigChange={(patch, c) => {
                            void client
                              .updateVisionGraspConfig(patch)
                              .then((r) => {
                                if (r.vision_grasp_session) {
                                  setSnapshot((prev) =>
                                    prev ? { ...prev, vision_grasp_session: r.vision_grasp_session } : prev
                                  );
                                }
                              })
                              .catch((err) =>
                                setCardStatus(c.card_id, {
                                  tone: "danger",
                                  text: parseApiErrorMessage(err),
                                  busy: false,
                                })
                              );
                          }}
                          onTeachSavePath={async (name, overwrite, c) => {
                            try {
                              const res = await client.saveTeachPath({ name, overwrite });
                              if (res?.free_teach) {
                                teachStateRef.current = res.free_teach;
                                setSnapshot((prev) => (prev ? { ...prev, free_teach: res.free_teach } : prev));
                              }
                              if (!res.ok) {
                                if (res.error === "name_exists") {
                                  setCardStatus(c.card_id, {
                                    tone: "warn",
                                    text: `路径「${name}」已存在，请点击「覆盖保存」或改名`,
                                    busy: false,
                                  });
                                  return { ok: false, error: "name_exists" };
                                }
                                setCardStatus(c.card_id, { tone: "danger", text: res.error || "保存失败", busy: false });
                                return { ok: false, error: res.error };
                              }
                              const msg = `✅ 已保存「${res.path?.name || name}」至 ${res.file_path || ""}` +
                                (res.canonical_warning ? `。数据集同步失败：${res.canonical_warning}` : "");
                              setCardStatus(c.card_id, { tone: res.canonical_warning ? "warn" : "ok", text: msg, busy: false });
                              return { ok: true, message: msg };
                            } catch (err) {
                              const msg = parseApiErrorMessage(err);
                              setCardStatus(c.card_id, { tone: "danger", text: msg, busy: false });
                              return { ok: false, error: msg };
                            }
                          }}
                          onTeachReplayPath={(pathName, mode, speedScale, c) => {
                            void (async () => {
                              const isReal = snapshot?.backend === "real";
                              const targetMode: ExecutionMode = mode === "dry" ? "REAL_DRY_RUN" : executionMode;
                              if (mode === "run" && isReal && !["REAL_STEP", "REAL_AUTO"].includes(targetMode)) {
                                setCardStatus(c.card_id, { tone: "warn", text: "当前仅允许预演。请切换执行模式后重新申请回放。", busy: false });
                                return;
                              }
                              if (mode === "run" && isReal) {
                                const ok = await requestConfirm({
                                  title: `真机回放示教路径：${pathName}`,
                                  badge: `48V REAL · ${targetMode}`,
                                  tone: "danger",
                                  description: `将以 ${speedScale}x 速度倍率在 48V B601-RS 实机上复现路径「${pathName}」。`,
                                  checklist: [
                                    "确认工作区 0.6 m 内净空无障碍物",
                                    "建议已先执行「3D 影子预演」确认轨迹",
                                    "运行中按 Space 暂停/继续，Esc 中止，F12 急停",
                                  ],
                                  confirmLabel: "确认实机回放",
                                });
                                if (!ok) return;
                              }
                              try {
                                const res = await client.replayTeachPath({
                                  name: pathName,
                                  card_id: mode === "run" ? c.card_id : undefined,
                                  revision: String(c.fields.find((f) => f.name === "revision")?.value || ""),
                                  speed_scale: speedScale,
                                  execution_mode: targetMode,
                                  background: mode === "run",
                                });
                                if (res?.free_teach) {
                                  teachStateRef.current = res.free_teach;
                                  setSnapshot((prev) => (prev ? { ...prev, free_teach: res.free_teach } : prev));
                                }
                                if (!res.ok) {
                                  setCardStatus(c.card_id, {
                                    tone: "danger",
                                    text: res.detail || res.error || "无法回放该路径",
                                    busy: false,
                                  });
                                  return;
                                }
                                setCardStatus(c.card_id, {
                                  tone: "ok",
                                  text:
                                    mode === "dry"
                                      ? `已在 3D 数字孪生生成影子轨迹（${res.waypoints_replayed ?? 0} 路点）`
                                      : `已启动回放「${pathName}」（${speedScale}x，Space 暂停 / Esc 中止）`,
                                  busy: false,
                                });
                                if (mode === "dry") openPanel("twin");
                                else setMessages((prev) => prev.map((m) => m.card?.card_id === c.card_id
                                  ? { ...m, card: { ...c, actions: [] } } : m));
                              } catch (err) {
                                setCardStatus(c.card_id, { tone: "danger", text: parseApiErrorMessage(err), busy: false });
                              }
                            })();
                          }}
                        />
                        </ErrorBoundary>
                      )}
                    </div>
                  )}
                </div>
              ))}
              {snapshot?.active_graph?.pending_card && (
                <div className="rb-turn assistant">
                  <ErrorBoundary resetKey={snapshot.active_graph.pending_card.card_id} label="待审批卡片" compact>
                  <ServerDrivenCard
                    card={snapshot.active_graph.pending_card}
                    onAction={(a, c) => void handleCardAction(a, c)}
                    liveTelemetry={cardLiveTelemetry}
                    inlineStatus={cardStatuses[snapshot.active_graph.pending_card.card_id]}
                  />
                  </ErrorBoundary>
                </div>
              )}
            </div>
          </div>

          {/* Floating Frosted Composer Centered in Reading Column */}
          <div className="rb-composer-wrap">
            <div className="rb-chat-column rb-composer-inner">
              {(() => {
                const ybAd = (snapshot?.voice?.adapters ?? []).find((a) => a.name === "yahboom_ci1302");
                if (!ybAd?.active) return null;
                const awake = Boolean(snapshot?.voice?.yahboom_awake);
                const remS = Math.ceil(Number(snapshot?.voice?.yahboom_awake_remaining_s || 0));
                const lastLbl = snapshot?.voice?.yahboom_last_label || "";
                return (
                  <div className={`rb-yahboom-bar ${awake ? "awake" : ""}`}>
                    <div className="rb-row" style={{ gap: 6, width: "100%" }}>
                      <span className={`rb-yahboom-dot ${awake ? "awake" : ""}`} />
                      <span style={{ flex: 1, fontSize: 11.5 }}>
                        {awake
                          ? `小亚已唤醒（剩余 ${remS}s）— 请直接说离线指令词`
                          : `小亚离线语音在线 · 喊「你好，小亚」唤醒${lastLbl ? ` · 最近: ${lastLbl}` : ""}`}
                      </span>
                      <button
                        type="button"
                        className="rb-mini-btn"
                        style={{ fontSize: 10.5, padding: "1px 6px" }}
                        onClick={() => setYahboomHelpOpen((v) => !v)}
                      >
                        {yahboomHelpOpen || awake ? "收起词表" : "指令词表"}
                      </button>
                    </div>
                    {(awake || yahboomHelpOpen) && (
                      <div className="rb-yahboom-cheatsheet">
                        <span><b>立刻急停</b></span>
                        <span><b>安全归位</b></span>
                        <span><b>暂停任务</b></span>
                        <span><b>继续执行</b></span>
                        <span><b>闭合夹爪</b></span>
                        <span><b>张开夹爪</b></span>
                        <span><b>观察桌面</b></span>
                        <span><b>抓蓝色杯子</b></span>
                        <span><b>抓红色方块</b></span>
                        <span><b>整理桌面</b></span>
                        <span><b>恒力擦拭</b></span>
                        <span><b>开机自检</b></span>
                        <span><b>自动调参</b></span>
                        <span><b>开始/停止录包</b></span>
                      </div>
                    )}
                  </div>
                );
              })()}
              {(voiceListening || voiceTranscribing) && (
                <div className="rb-voice-banner">
                  <div className="rb-row" style={{ gap: 8, width: "100%" }}>
                    <span className={`rb-voice-dot ${voiceListening ? "recording" : "busy"}`} />
                    <span style={{ flex: 1 }}>
                      {voiceListening
                        ? `正在录音 ${voiceElapsedS}s — 说完点击「停止并识别」`
                        : "正在 GPU 离线识别语音（large-v3-turbo）…"}
                    </span>
                    {voiceListening && (
                      <>
                        <div className="rb-voice-meter" title={`当前麦克风音量 ${voiceLevelPct}%`}>
                          <div className="rb-voice-meter-fill" style={{ width: `${voiceLevelPct}%` }} />
                        </div>
                        <button
                          type="button"
                          className="rb-mini-btn"
                          onClick={() => {
                            const c = voiceCaptureRef.current;
                            voiceCaptureRef.current = null;
                            c?.cancel();
                          }}
                        >
                          取消
                        </button>
                        <button
                          type="button"
                          className="rb-mini-btn rb-btn-accent"
                          onClick={triggerDesktopMic}
                        >
                          停止并识别
                        </button>
                      </>
                    )}
                  </div>
                  {voiceListening && micDevices.length > 1 && (
                    <div className="rb-row" style={{ gap: 6, width: "100%", marginTop: 4 }}>
                      <span className="rb-muted" style={{ fontSize: 11 }}>麦克风:</span>
                      <select
                        className="rb-select"
                        style={{ flex: 1, fontSize: 11, padding: "2px 6px", height: 24 }}
                        value={selectedMicId}
                        onChange={(e) => {
                          const nextId = e.target.value;
                          setSelectedMicId(nextId);
                          try {
                            localStorage.setItem("rebot_selected_mic_id", nextId);
                          } catch {
                            /* ignore */
                          }
                        }}
                      >
                        <option value="">系统默认麦克风</option>
                        {micDevices.map((d) => (
                          <option key={d.deviceId} value={d.deviceId}>
                            {d.label}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}
                </div>
              )}

              <AgentWorkspace
                client={client}
                busy={chatBusy}
                tab={agentWsTab}
                setTab={setAgentWsTab}
                config={agentOptions}
                setConfig={setAgentOptions}
                go={gotoFeature}
                onQuickPrompt={(prompt) => void sendChat(prompt)}
                onMeta={setAgentWsMeta}
                restore={history => setMessages(history.length ? history.flatMap((turn, i): ChatEntry[] => [
                  { id: "u" + i, role: "user", content: turn.question },
                  { id: "a" + i, role: "assistant", content: turn.answer, extra: turn.extra },
                ]) : [{ id: "welcome", role: "assistant", content: WELCOME_MESSAGE }])}
              />
              <div
                className="rb-composer rb-prism-rim"
                onPointerMove={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect();
                  e.currentTarget.style.setProperty("--px", `${e.clientX - rect.left}px`);
                  e.currentTarget.style.setProperty("--py", `${e.clientY - rect.top}px`);
                }}
                onPointerLeave={(e) => {
                  e.currentTarget.style.setProperty("--px", "-999px");
                  e.currentTarget.style.setProperty("--py", "-999px");
                }}
              >
                {(agentOptions.attachment || agentOptions.image) && (
                  <div className="rb-composer-attach-row">
                    <span className="rb-composer-attach-chip">
                      <Paperclip size={11} />
                      <span>{agentOptions.image ? "已附加截图" : "已附加文件"}</span>
                      <button
                        type="button"
                        aria-label="移除附件"
                        onClick={() => setAgentOptions({ ...agentOptions, image: "", attachment: "" })}
                      >
                        <X size={11} />
                      </button>
                    </span>
                  </div>
                )}
                <textarea
                  placeholder="向 ReBot Agent 下达指令… (Enter 发送，/ 快捷任务)"
                  value={chatInput}
                  onChange={(e) => {
                    const val = e.target.value;
                    setChatInput(val);
                    if (val === "/") {
                      setAgentWsTab("快捷指令");
                    } else if (agentWsTab === "快捷指令" && !val) {
                      setAgentWsTab("");
                    }
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      setAgentWsTab("");
                      void sendChat();
                    } else if (e.key === "Escape" && agentWsTab) {
                      setAgentWsTab("");
                    }
                  }}
                />
                <input
                  ref={composerFileRef}
                  type="file"
                  hidden
                  accept=".md,.txt,.py,.tsx,.ts,.json,.yaml,.log,.jpg,.jpeg,.png"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) {
                      if (/image\/(jpeg|png)/.test(file.type)) {
                        if (file.size <= 4000000) {
                          const reader = new FileReader();
                          reader.onload = () => setAgentOptions({ ...agentOptions, image: String(reader.result) });
                          reader.readAsDataURL(file);
                        } else {
                          reportError("添加附件", "图片上限为 4 MB");
                        }
                      } else if (file.size <= 18000) {
                        void file.text().then((txt) => setAgentOptions({ ...agentOptions, attachment: `${file.name}\n${txt}` }));
                      } else {
                        reportError("添加附件", "文本附件上限为 18 KB");
                      }
                    }
                    e.target.value = "";
                  }}
                />
                <div className="rb-composer-foot">
                  <div className="rb-composer-left-bar">
                  <div className="rb-composer-model" ref={modelPickerRef}>
                    {(() => {
                      const llm = snapshot?.llm ?? llmFallback;
                      const liveReady = Boolean(llm?.live_llm_ready);
                      const effBackend = llm?.effective_backend || llm?.active_backend || "auto";
                      const modelLabel = liveReady
                        ? llm?.effective_label ||
                          llm?.active_label ||
                          modelCatalog.find((m) => m.id === effBackend)?.label ||
                          "Local LLM"
                        : "离线兜底 · 点击配置";
                      const renderTierText = (tier: string) =>
                        tier === "离线免费"
                          ? "免网免费"
                          : tier === "本地免费"
                          ? "本地免费"
                          : tier === "含免费额度"
                          ? "免费额度"
                          : tier === "低价付费"
                          ? "低价"
                          : "付费";
                      const renderTierColor = (tier: string) =>
                        tier === "离线免费" || tier === "本地免费"
                          ? "var(--ok)"
                          : tier === "含免费额度"
                          ? "var(--accent)"
                          : "var(--muted)";
                      const handleSelectModel = async (opt: {
                        id: string;
                        provider_id: string;
                        label: string;
                        configured: boolean;
                      }) => {
                        if (!opt.configured && opt.id !== "mock") {
                          setModelMenuOpen(false);
                          setModelSearch("");
                          setModelSettingsFocus({
                            providerId: opt.provider_id,
                            notice: `${opt.label} 尚未配置 API Key（或本地服务未启动），请先在此保存配置。`,
                            nonce: Date.now(),
                          });
                          openPanel("mcap");
                          return;
                        }
                        setModelSwitchingId(opt.id);
                        try {
                          const res = await client.setAgentBackend(opt.id);
                          if (res.llm) {
                            setLlmFallback(res.llm);
                            setSnapshot((prev) => (prev ? { ...prev, llm: res.llm } : prev));
                          }
                          setModelMenuOpen(false);
                          setModelSearch("");
                        } catch (err) {
                          reportError("切换推理模型", err);
                        } finally {
                          setModelSwitchingId(null);
                        }
                      };
                      return (
                        <>
                          <button
                            type="button"
                            className={`rb-composer-model-btn ${liveReady ? "is-live" : "is-offline"}`}
                            onClick={() =>
                              setModelMenuOpen((v) => {
                                if (v) setModelSearch("");
                                return !v;
                              })
                            }
                            title={
                              liveReady
                                ? `当前推理模型：${modelLabel}（点击切换或配置）`
                                : "当前未连接本地 Ollama / 云端 LLM（正在使用离线确定性兜底 · 点击切换或刷新）"
                            }
                          >
                            <span
                              className="rb-model-dot"
                              style={{ background: liveReady ? "var(--ok)" : "var(--warn)" }}
                            />
                            <Cpu size={11} className={liveReady ? "rb-text-accent" : "rb-muted"} />
                            <span style={{ maxWidth: 185, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                              {modelLabel}
                            </span>
                            <ChevronDown size={11} className="rb-muted" />
                          </button>
                          {modelMenuOpen && (
                            <div className="rb-popover-menu upward rb-model-popover">
                              <div className="rb-model-search-wrap">
                                <Search size={12} className="rb-muted" style={{ flexShrink: 0 }} />
                                <input
                                  type="text"
                                  className="rb-model-search"
                                  placeholder="搜索模型或厂商…"
                                  value={modelSearch}
                                  onChange={(e) => setModelSearch(e.target.value)}
                                  autoFocus
                                />
                                <span className="rb-mono rb-muted" style={{ fontSize: 10, flexShrink: 0 }}>
                                  就绪 {modelSections.readyCount}/{modelSections.totalCount}
                                </span>
                              </div>
                              <div className="rb-model-list-scroll">
                                {modelSections.readyModels.length > 0 && (
                                  <>
                                    <div className="rb-model-section-head">已就绪 · 立即可用</div>
                                    {modelSections.readyModels.map((opt) => {
                                      const active = opt.id === effBackend;
                                      const busy = modelSwitchingId === opt.id;
                                      return (
                                        <button
                                          key={opt.id}
                                          type="button"
                                          disabled={busy}
                                          className={`rb-popover-item ${active ? "active" : ""}`}
                                          onClick={() => void handleSelectModel(opt)}
                                        >
                                          <span style={{ display: "inline-flex", alignItems: "center", gap: 6, minWidth: 0 }}>
                                            <span className="rb-model-dot" style={{ background: "var(--ok)" }} />
                                            <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                                              {opt.label}
                                            </span>
                                          </span>
                                          <span style={{ display: "inline-flex", alignItems: "center", gap: 4, flexShrink: 0 }}>
                                            <span
                                              className="rb-mono"
                                              style={{ fontSize: 9.5, color: renderTierColor(opt.pricing_tier) }}
                                            >
                                              {busy ? "切换中…" : renderTierText(opt.pricing_tier)}
                                            </span>
                                            {active && <Check size={11} style={{ flexShrink: 0 }} />}
                                          </span>
                                        </button>
                                      );
                                    })}
                                  </>
                                )}
                                {modelSections.unconfiguredGroups.length > 0 && (
                                  <div className="rb-model-section-head" style={{ marginTop: 6 }}>
                                    需配置 API Key（点击去填写）
                                  </div>
                                )}
                                {modelSections.unconfiguredGroups.map(([providerName, items]) => (
                                  <React.Fragment key={providerName}>
                                    <div className="rb-model-group-label">{providerName}</div>
                                    {items.map((opt) => {
                                      const active = opt.id === effBackend;
                                      return (
                                        <button
                                          key={opt.id}
                                          type="button"
                                          className={`rb-popover-item rb-model-item-unconfigured ${active ? "active" : ""}`}
                                          onClick={() => void handleSelectModel(opt)}
                                          title={`${opt.label} 尚未配置，点击前往填入 API Key 或配置本地端点`}
                                        >
                                          <span style={{ display: "inline-flex", alignItems: "center", gap: 6, minWidth: 0 }}>
                                            <span
                                              className="rb-model-dot"
                                              style={{ background: "var(--muted)", opacity: 0.35 }}
                                            />
                                            <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                                              {opt.label}
                                            </span>
                                          </span>
                                          <span style={{ display: "inline-flex", alignItems: "center", gap: 4, flexShrink: 0 }}>
                                            <span className="rb-model-setup-tag">配 Key →</span>
                                          </span>
                                        </button>
                                      );
                                    })}
                                  </React.Fragment>
                                ))}
                                {modelSections.readyModels.length === 0 &&
                                  modelSections.unconfiguredGroups.length === 0 && (
                                    <div className="rb-muted" style={{ fontSize: 11.5, padding: "12px 8px", textAlign: "center" }}>
                                      没有匹配“{modelSearch}”的模型
                                    </div>
                                  )}
                              </div>
                              <div className="rb-model-popover-foot">
                                <button
                                  type="button"
                                  className="rb-popover-item"
                                  style={{ color: "var(--accent)", fontWeight: 600 }}
                                  onClick={() => {
                                    setModelMenuOpen(false);
                                    setModelSearch("");
                                    openPanel("mcap");
                                  }}
                                >
                                  <span>配置 API Key / 管理本地模型 →</span>
                                </button>
                              </div>
                            </div>
                          )}
                        </>
                      );
                    })()}
                  </div>
                  <span className="rb-composer-divider" aria-hidden="true" />
                  <select
                    aria-label="助手模式"
                    className="rb-composer-mode-pill"
                    disabled={chatBusy}
                    value={agentOptions.mode}
                    onChange={(e) => setAgentOptions({ ...agentOptions, mode: e.target.value })}
                    title="切换 Agent 工作模式"
                  >
                    {["auto", "help", "diagnose", "operate", "research", "develop"].map((m, i) => (
                      <option key={m} value={m}>
                        {["自动", "助手", "诊断", "操作", "研究", "开发"][i]}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    className={`rb-composer-icon-btn ${agentWsTab === "快捷指令" ? "active" : ""}`}
                    onClick={() => setAgentWsTab((t) => (t === "快捷指令" ? "" : "快捷指令"))}
                    title="快捷指令（也可输入 /）"
                    aria-label="快捷指令"
                  >
                    <Sparkles size={14} />
                  </button>
                  <button
                    type="button"
                    className="rb-composer-icon-btn"
                    onClick={() => composerFileRef.current?.click()}
                    title="添加附件或截图"
                    aria-label="添加附件"
                  >
                    <Paperclip size={14} />
                  </button>
                  <button
                    type="button"
                    className="rb-composer-icon-btn"
                    disabled={chatBusy}
                    onClick={() => {
                      setMessages([{ id: "welcome", role: "assistant", content: WELCOME_MESSAGE }]);
                      setAgentOptions({ ...agentOptions, session_id: agentId(), image: "", attachment: "", web: false, cloud: false, share: false });
                      setAgentWsTab("");
                    }}
                    title="新建会话"
                    aria-label="新建会话"
                  >
                    <Plus size={15} />
                  </button>
                  <button
                    type="button"
                    className={`rb-composer-icon-btn ${agentWsTab && agentWsTab !== "快捷指令" ? "active" : ""}`}
                    onClick={() => setAgentWsTab((t) => (t && t !== "快捷指令" ? "" : "历史"))}
                    title="工作台（历史 · 记忆 · 功能目录 · 开发任务 · 本次授权）"
                    aria-label="打开工作台"
                  >
                    <LayoutGrid size={14} />
                    {(agentWsMeta.pendingReviewCount > 0 || agentOptions.web || agentOptions.cloud) && (
                      <span className={`rb-dot-badge ${agentOptions.cloud || agentOptions.web ? "is-warn" : ""}`} />
                    )}
                  </button>
                  </div>
                  <div className="rb-row" style={{ gap: 6, flexShrink: 0 }}>
                    <button
                      type="button"
                      className={`rb-mic-btn ${voiceListening ? "listening" : ""}`}
                      disabled={voiceTranscribing}
                      onClick={triggerDesktopMic}
                      title={
                        voiceListening
                          ? "点击停止录音并离线识别"
                          : voiceTranscribing
                            ? "正在离线识别语音…"
                            : "点击开始麦克风语音输入（再次点击结束并识别）"
                      }
                    >
                      {voiceListening ? <MicOff size={13} /> : <Mic size={13} />}
                    </button>
                    <button
                      className="rb-send-circle"
                      disabled={chatBusy || !chatInput.trim()}
                      onClick={() => void sendChat()}
                      title="发送"
                    >
                      <ArrowUp size={14} strokeWidth={2.4} />
                    </button>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </main>

        {/* Draggable Divider + Toggleable Right Side Panel */}
        {activePanel !== null && !panelMaximized && (
          <div
            className="rb-panel-resizer"
            onPointerDown={startPanelResize}
            title="拖动调整右侧面板宽度"
            role="separator"
            aria-orientation="vertical"
          />
        )}
        {activePanel !== null && (
          <aside className={`rb-side-panel ${panelMaximized ? "is-maximized" : ""}`}>
            <div className="rb-side-panel-head">
              <div className="rb-side-panel-title">
                {activeNavMeta?.icon}
                <span>{activeNavMeta?.label}</span>
                {(activePanel === "monitor" || activePanel === "twin") && (
                  <div className="rb-panel-view-switch" role="tablist" aria-label="监控与孪生视图切换">
                    <button
                      type="button"
                      className={activePanel === "monitor" ? "active" : ""}
                      onClick={() => openPanel("monitor")}
                    >
                      五联监控
                    </button>
                    <button
                      type="button"
                      className={activePanel === "twin" ? "active" : ""}
                      onClick={() => openPanel("twin")}
                    >
                      3D 数字孪生
                    </button>
                  </div>
                )}
              </div>
              <div className="rb-row" style={{ gap: 2 }}>
                <button
                  type="button"
                  className="rb-icon-btn"
                  onClick={() => setPanelMaximized((v) => !v)}
                  title={panelMaximized ? "还原分屏宽度" : "全屏展开当前面板"}
                  aria-label="Maximize or Restore Side Panel"
                >
                  {panelMaximized ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
                </button>
                <button
                  type="button"
                  className="rb-icon-btn"
                  onClick={closePanel}
                  title="收起右侧面板（回到纯对话主屏）"
                  aria-label="Close Side Panel"
                >
                  <X size={14} />
                </button>
              </div>
            </div>
            <div className="rb-side-panel-body">
              <React.Suspense fallback={<div className="rb-panel-loading" role="status">正在载入工作区…</div>}>
              <div key={activePanel ?? "none"} className="rb-panel-stage">
              <ErrorBoundary resetKey={activePanel ?? "none"} label="右侧功能面板">
              {activePanel === "monitor" && (
                <FivePanelMonitor
                  onTactileConfig={(patch) => client.setTactileConfig(patch)}
                  snapshot={snapshot}
                  executionMode={executionMode}
                  visionGraspSession={snapshot?.vision_grasp_session ?? null}
                  onSelectObjectPrompt={(p) => setChatInput(p)}
                  onPointcloudView={(body) => void runSafe("点云视角调整", () => client.setPointcloudView(body))}
                  onJog={(dq) => void runSafe("关节点动", () => client.robotJog(dq, executionMode))}
                  onTrackingDisplay={(display_mode, layers) => void runSafe("切换追踪画面", () =>
                    client.apiPost("/api/tracking/eskf/display", { display_mode, layers }))}
                  onScanNow={() => void runSafe("刷新场景识别", () => client.controlWorldWatcher({ scan_now: true }))}
                  onClearDetections={() =>
                    void runSafe("清除识别标注", () =>
                      client.controlWorldWatcher({ enabled: false, clear_detections: true })
                    )
                  }
                  onVisionGraspConfigChange={(patch) => {
                    void client
                      .updateVisionGraspConfig(patch)
                      .then((r) => {
                        if (r.vision_grasp_session) {
                          setSnapshot((prev) =>
                            prev ? { ...prev, vision_grasp_session: r.vision_grasp_session } : prev
                          );
                        }
                      })
                      .catch((err) => setUiError(parseApiErrorMessage(err)));
                  }}
                  onVisionGraspHomeDetect={() => {
                    if (!ensureRealMotorsEnabled(null, executionMode)) return;
                    void runSafe("默认位姿观测并识别", async () => {
                      const r = await client.visionGraspMoveObserveAndDetect({
                        execution_mode: executionMode,
                        detect: true,
                      });
                      if (r.vision_grasp_session) {
                        setSnapshot((prev) =>
                          prev ? { ...prev, vision_grasp_session: r.vision_grasp_session } : prev
                        );
                      }
                      if (!r.ok && r.needs_pose_setup) {
                        setUiError(r.summary || "尚未记录默认观测位姿，请先点击「拖动设定位姿」");
                      }
                    });
                  }}
                  onVisionGraspRehearse={() =>
                    void runSafe("3D 孪生全流程预演", () => triggerTwinRehearsal())
                  }
                  onVisionGraspEnterPoseDrag={() => {
                    if (!ensureRealMotorsEnabled(null, executionMode)) return;
                    void runSafe("开启自由拖动设定观测位姿", async () => {
                      const r = await client.visionGraspEnterPoseDrag();
                      if (r.vision_grasp_session) {
                        setSnapshot((prev) =>
                          prev ? { ...prev, vision_grasp_session: r.vision_grasp_session } : prev
                        );
                      }
                    });
                  }}
                  onVisionGraspRecordPoseDetect={() => {
                    if (!ensureRealMotorsEnabled(null, executionMode)) return;
                    void runSafe("锁定记录观测位姿并识别", async () => {
                      const r = await client.visionGraspRecordPoseAndDetect({
                        execution_mode: executionMode,
                        auto_detect: true,
                      });
                      if (r.vision_grasp_session) {
                        setSnapshot((prev) =>
                          prev ? { ...prev, vision_grasp_session: r.vision_grasp_session } : prev
                        );
                      }
                    });
                  }}
                  onQuickGripper={(action) =>
                    void runSafe("夹爪控制", () =>
                      client.runGraph({
                        graph_id: `quick_grip_${action}`,
                        version: "1.0",
                        robot_id: snapshot?.robot_id || "b601_rs_primary",
                        execution_mode: executionMode,
                        global_safety: { cbf_enabled: false, tactile_guard: true },
                        nodes: [
                          {
                            id: "grip",
                            kind: "action",
                            plugin: "teleop.gripper_set",
                            params: { action },
                            breakpoint: false,
                            streaming_nodes: [],
                          },
                        ],
                      })
                    )
                  }
                />
              )}

              {activePanel === "skills" && (
                <SkillsLibraryView
                  skills={snapshot?.has_tactile === false ? skills.filter(s => !["auto_tactile_zero_calib","pick_and_place_tactile","fragile_gentle_pick_place"].includes(s.name)) : skills}
                  executionMode={executionMode}
                  client={client}
                  freeTeach={snapshot?.free_teach ?? null}
                  isRealBackend={snapshot?.backend === "real"}
                  onFreeTeachUpdate={(ft) => {
                    teachStateRef.current = ft;
                    setSnapshot((prev) => (prev ? { ...prev, free_teach: ft } : prev));
                  }}
                  onOpenTwin={() => openPanel("twin")}
                  onConfirm={requestConfirm}
                  onOpenInGraph={(wf) => {
                    setGraph(wf);
                    openPanel("graph");
                  }}
                  onAddBlockToGraph={(sk) => {
                    const defaultParams: Record<string, unknown> = {};
                    Object.entries(sk.block_params_schema || {}).forEach(([k, spec]) => {
                      if (spec && "default" in spec) defaultParams[k] = spec.default;
                    });
                    setGraph((prev) => {
                      const nodes = [...prev.nodes];
                      const nid = `blk_${sk.name.slice(0, 14)}_${nodes.length + 1}`;
                      const last = nodes[nodes.length - 1];
                      if (last && !last.next && last.kind !== "condition") {
                        nodes[nodes.length - 1] = { ...last, next: nid };
                      }
                      nodes.push({
                        id: nid,
                        kind: "skill",
                        skill_name: sk.name,
                        label: sk.title,
                        plugin: sk.name,
                        params: defaultParams,
                        breakpoint: false,
                        streaming_nodes: [],
                        position: { x: 40 + (nodes.length % 4) * 245, y: 100 + Math.floor(nodes.length / 4) * 145 },
                      });
                      const next = { ...prev, nodes };
                      void runSafe("添加技能积木", () => client.updateGraph(next));
                      return next;
                    });
                    openPanel("graph");
                  }}
                  onRunSkill={async (sk) => {
                    if (!sk.workflow) return;
                    if (sk.name === "auto_handeye_calibration") {
                      try {
                        const r = await client.updateHandEyeSession({ active: true, workflow_mode: "auto" });
                        setSnapshot((prev) => (prev ? { ...prev, handeye_session: r.handeye_session } : prev));
                      } catch {
                        /* non-fatal */
                      }
                      openPanel("calib");
                      void sendChat("[skill:auto_handeye_calibration]");
                      return;
                    }
                    const wf = { ...sk.workflow, execution_mode: executionMode };
                    if (!ensureRealMotorsEnabled(wf, executionMode)) throw new Error("当前设备状态无法启动技能");
                    setGraph(wf);
                    await client.runGraph(wf);
                    const hasPlugin = (pred: (p: string) => boolean) => wf.nodes?.some((n) => pred(n.plugin));
                    const isTwinOrPivot = hasPlugin(
                      (p) =>
                        p === "force.cartesian_impedance" ||
                        p === "teleop.tcp_pivot_orbit" ||
                        p === "teleop.digital_twin_v15" ||
                        p === "visual_servo.palm_follow_v14"
                    );
                    const isGraspSkill = hasPlugin((p) => p.startsWith("grasp."));
                    const isDetectOnly = hasPlugin((p) => p.startsWith("perception.detect"));
                    openPanel(isTwinOrPivot || isGraspSkill ? "twin" : isDetectOnly ? "monitor" : "graph");
                  }}
                  onSendToAgent={(prompt) => void sendChat(prompt)}
                  onInvokeSkillInAgent={(sk) => {
                    if (sk.name === "auto_handeye_calibration") {
                      void client
                        .updateHandEyeSession({ active: true, workflow_mode: "auto" })
                        .then((r) => setSnapshot((prev) => (prev ? { ...prev, handeye_session: r.handeye_session } : prev)))
                        .catch(() => undefined);
                      openPanel("calib");
                    } else if (sk.name === "auto_tactile_zero_calib") {
                      openPanel("calib");
                      setTactileFocusRequest((v) => v + 1);
                    } else if (
                      sk.name === "digital_twin_teleop_v15" ||
                      sk.name === "palm_vision_tracking" ||
                      sk.name === "tcp_pivot_multi_pose" ||
                      sk.name === "cartesian_impedance" ||
                      sk.name.includes("pick") ||
                      sk.name === "tabletop_bin_sorting"
                    ) {
                      openPanel("twin");
                    }
                    void sendChat(`[skill:${sk.name}]`);
                  }}
                />
              )}

              {activePanel === "twin" && (
                <div className="rb-stack">
                  <div className={`rb-twin-operator-split ${snapshot?.twin_teleop?.active ? "is-twin-open" : ""}`}>
                  <DigitalTwinViewport
                    snapshot={snapshot}
                    palmFollow={snapshot?.palm_follow ?? null}
                    twinTeleop={snapshot?.twin_teleop ?? null}
                    tcpPivot={snapshot?.tcp_pivot ?? null}
                    ghostJointsRad={
                      snapshot?.twin_teleop?.active && snapshot.twin_teleop.mode !== "MONITOR"
                        ? snapshot.twin_teleop.q_des_rad
                        : null
                    }
                    ghostGripperDeg={
                      snapshot?.twin_teleop?.active && snapshot.twin_teleop.mode !== "MONITOR"
                        ? snapshot.twin_teleop.gripper_des_deg
                        : null
                    }
                    ikTargetXyz={
                      snapshot?.twin_teleop?.active && snapshot.twin_teleop.mode === "IK_3D"
                        ? snapshot.twin_teleop.ik_target_xyz
                        : null
                    }
                    pivotAnchorXyz={
                      snapshot?.twin_teleop?.active && snapshot.twin_teleop.mode === "TCP_PIVOT"
                        ? (snapshot.twin_teleop.pivot_anchor_xyz ?? null)
                        : null
                    }
                    pivotConeDeg={
                      snapshot?.twin_teleop?.active && snapshot.twin_teleop.mode === "TCP_PIVOT"
                        ? Math.max(
                            snapshot.twin_teleop.pivot_pitch_amp_deg ?? 20,
                            snapshot.twin_teleop.pivot_yaw_amp_deg ?? 20
                          )
                        : null
                    }
                    cameraPipUrl={`${client.baseUrl}/stream/rgb`}
                    livePoseClient={client}
                    pointCloudClient={client}
                    scanRequest={scanRequest}
                    onTwinModeChange={(mode) => {
                      if (snapshot?.backend === "real") {
                        void client
                          .twinOperator("preview", { mode })
                          .then((res) => {
                            if (res.twin_teleop) {
                              setSnapshot((prev) => (prev ? { ...prev, twin_teleop: res.twin_teleop } : prev));
                            }
                          })
                          .catch((err) => reportError("切换孪生模式", err));
                      } else {
                        void client.sendTwinTeleopCommand({ mode }).catch((err) => reportError("切换孪生模式", err));
                      }
                    }}
                    visionGraspSession={snapshot?.vision_grasp_session ?? null}
                    rehearsalPlaying={rehearsalPlaying}
                    rehearsalProgress={rehearsalProgress}
                    rehearsalSpeed={rehearsalSpeed}
                    onRehearsalProgressChange={setRehearsalProgress}
                    onSelectGraspCandidate={(gid) => {
                      void runSafe("切换 3D 候选抓姿并刷新预演", async () => {
                        const r = await client.visionGraspSelectGrasp({
                          grasp_id: gid,
                          rebuild_rehearsal: true,
                        });
                        setSnapshot((prev) =>
                          prev
                            ? {
                                ...prev,
                                selected_grasp: r.selected_grasp ?? prev.selected_grasp,
                                twin_rehearsal: r.rehearsal ?? prev.twin_rehearsal,
                                vision_grasp_session: r.vision_grasp_session ?? prev.vision_grasp_session,
                              }
                            : prev
                        );
                        setRehearsalProgress(0);
                        setRehearsalPlaying(true);
                      });
                    }}
                    onSelectTargetObject={(target, role) => {
                      if (role === "rehearse") {
                        void runSafe(`3D 孪生预演抓取 ${target}`, () =>
                          triggerTwinRehearsal({ target, replan: true })
                        );
                      } else if (role === "place") {
                        void runSafe(`设置放置目标 ${target}`, async () => {
                          const r = await client.updateVisionGraspConfig({
                            destination: target,
                            action_mode: "pick_and_place",
                            trigger_redetect: false,
                          });
                          setSnapshot((prev) =>
                            prev ? { ...prev, vision_grasp_session: r.vision_grasp_session ?? prev.vision_grasp_session } : prev
                          );
                          if (snapshot?.twin_rehearsal) {
                            await triggerTwinRehearsal({ destination: target, mode: "pick_and_place", replan: false });
                          }
                        });
                      } else {
                        void runSafe(`设为抓取目标 ${target}`, async () => {
                          const r = await client.updateVisionGraspConfig({
                            selected_target: target,
                            trigger_redetect: true,
                          });
                          setSnapshot((prev) =>
                            prev ? { ...prev, vision_grasp_session: r.vision_grasp_session ?? prev.vision_grasp_session } : prev
                          );
                          if (snapshot?.twin_rehearsal) {
                            await triggerTwinRehearsal({ target, replan: true });
                          }
                        });
                      }
                    }}
                    displayHz={
                      snapshot?.palm_follow?.active && snapshot?.palm_follow?.dedicated_window
                        ? 10
                        : displayHz
                    }
                    height={panelMaximized ? 580 : 480}
                    themePreset={themePreset}
                    overlayActions={
                      <>
                        <button
                          type="button"
                          className={`rb-btn ${snapshot?.palm_follow?.active ? "rb-btn-danger" : ""}`}
                          onClick={() => {
                            if (snapshot?.palm_follow?.active) {
                              void runSafe("停止手掌追踪", () => client.stopPalmFollowV14());
                            } else {
                              const useVirt = snapshot?.backend === "real" && executionMode === "REAL_DRY_RUN";
                              if (!useVirt && !ensureRealMotorsEnabled(null, executionMode)) return;
                              void runSafe("启动 v14 手掌视觉追踪", () =>
                                client.startPalmFollowV14({
                                  cam_id: "wrist_rgbd",
                                  distance_m: 0.35,
                                  enable_gripper: true,
                                  move_to_home: true,
                                  virtual_preview: useVirt,
                                })
                              );
                            }
                          }}
                        >
                          {snapshot?.palm_follow?.active ? "停止手掌追踪 (v14)" : "手掌视觉追踪 (v14)"}
                        </button>
                        <button
                          type="button"
                          className={`rb-btn ${snapshot?.cartesian_impedance?.active ? "rb-btn-danger" : ""}`}
                          title="先平滑回到 HOME 位姿，到位后以 HOME 为平衡点开启笛卡尔阻抗"
                          onClick={async () => {
                            if (snapshot?.cartesian_impedance?.active) {
                              void runSafe("退出笛卡尔阻抗", () => client.stopCartesianImpedance());
                            } else {
                              if (!ensureRealMotorsEnabled(null, "REAL_AUTO")) return;
                              if (snapshot?.backend === "real") {
                                const accepted = await requestConfirm({
                                  title: "回到 HOME 后开启笛卡尔阻抗 (QQ弹弹)",
                                  badge: "48V REAL · HOME → IMPEDANCE",
                                  tone: "warning",
                                  description:
                                    "确认后机械臂将以 ≤ 17°/s 的平滑加减速运动到 HOME 位姿，到位后以 HOME 末端位姿为弹簧平衡点开启阻抗控制。",
                                  checklist: [
                                    "机械臂到 HOME 的路径上无人、无障碍物",
                                    "手边备好急停（F12 / 左侧红色 E-STOP）",
                                  ],
                                  confirmLabel: "回 HOME 并开启阻抗",
                                });
                                if (!accepted) return;
                              }
                              void runSafe("回 HOME 并开启笛卡尔阻抗 (QQ弹弹)", () =>
                                client.startCartesianImpedance({ preset: "bouncy_qq", move_to_home: true })
                              );
                            }
                          }}
                        >
                          {snapshot?.cartesian_impedance?.active ? "退出笛卡尔阻抗" : "回 HOME → 笛卡尔阻抗 (QQ弹弹)"}
                        </button>
                        <button
                          type="button"
                          className={`rb-btn ${snapshot?.twin_teleop?.active ? "rb-btn-danger" : ""}`}
                          onClick={() => {
                            if (snapshot?.twin_teleop?.active) {
                              void runSafe("关闭数字孪生控制", () => client.closeTwinTeleopV15());
                            } else {
                              void runSafe("开启数字孪生控制 (v15)", () =>
                                client.openTwinTeleopV15({ mode: "IK_3D", max_speed_deg_s: 25.0 })
                              );
                            }
                          }}
                        >
                          {snapshot?.twin_teleop?.active ? "关闭孪生控制 (v15)" : "双向孪生控制 (v15)"}
                        </button>
                        <button
                          type="button"
                          className={`rb-btn ${snapshot?.tcp_pivot?.active ? "rb-btn-danger" : ""}`}
                          title="先平滑回到就绪位并闭合夹爪，再以软指最前端为锚点开启 L0 200Hz 闭环 TCP 定点多姿态巡游"
                          onClick={async () => {
                            if (snapshot?.tcp_pivot?.active) {
                              void runSafe("沿定点平滑回正停止", () => client.stopTcpPivotControl(true));
                            } else {
                              if (!ensureRealMotorsEnabled(null, "REAL_AUTO")) return;
                              if (snapshot?.backend === "real") {
                                const accepted = await requestConfirm({
                                  title: "启动 L0 200Hz 闭环 TCP 定点环绕",
                                  badge: "48V REAL · READY → TCP_PIVOT",
                                  tone: "warning",
                                  description:
                                    "确认后机械臂将平滑移动到 HOME 就绪位并闭合夹爪，然后锁定软指尖最前端（+28.6 mm）执行持续多姿态巡游。",
                                  checklist: [
                                    "机械臂前方工作空间净空、无碰撞障碍物",
                                    "可随时按 Space 暂停/继续，按 Esc 平滑回正停止或 F12 急停",
                                  ],
                                  confirmLabel: "闭合夹爪并启动 TCP 定点",
                                });
                                if (!accepted) return;
                              }
                              void runSafe("启动 L0 200Hz TCP 定点环绕", () =>
                                client.startTcpPivot({ preset: "standard", move_to_home: false })
                              );
                            }
                          }}
                        >
                          {snapshot?.tcp_pivot?.active ? "退出 TCP 定点 (Esc)" : "当前位 → TCP 定点环绕"}
                        </button>
                        {snapshot?.tcp_pivot?.active &&
                          snapshot.tcp_pivot.config?.pattern !== "manual" &&
                          snapshot.tcp_pivot.telemetry?.state !== "STOPPING" && (
                            <button
                              type="button"
                              className="rb-btn rb-btn-primary"
                              onClick={() => void runSafe("暂停/继续 TCP 定点巡游", () => client.toggleTcpPivotControl())}
                            >
                              {snapshot.tcp_pivot.telemetry?.state === "PAUSED" ? "继续巡游 (Space)" : "暂停巡游 (Space)"}
                            </button>
                          )}
                        {!snapshot?.tcp_pivot?.active &&
                          snapshot?.twin_teleop?.active &&
                          snapshot.twin_teleop.mode === "TCP_PIVOT" &&
                          (snapshot.twin_teleop.pivot_state === "RUNNING" ||
                            snapshot.twin_teleop.pivot_state === "PAUSED" ||
                            snapshot.twin_teleop.pivot_auto_running) && (
                            <>
                              <button
                                type="button"
                                className="rb-btn rb-btn-primary"
                                onClick={() => void runSafe("暂停/继续 TCP 定点巡游", () => client.toggleTcpPivotPause())}
                              >
                                {snapshot.twin_teleop.pivot_state === "PAUSED" ? "继续巡游 (Space)" : "暂停巡游 (Space)"}
                              </button>
                              <button
                                type="button"
                                className="rb-btn rb-btn-danger"
                                onClick={() => void runSafe("停止并回正 TCP 定点", () => client.stopTcpPivot(true))}
                              >
                                停止回正 (Esc)
                              </button>
                            </>
                          )}
                        <button
                          className="rb-btn"
                          onClick={() =>
                            void runSafe("影子预演", () => client.runGraph({ ...graph, execution_mode: "REAL_DRY_RUN" }))
                          }
                        >
                          影子预演 (Dry-Run)
                        </button>
                        {snapshot?.backend === "real" ? (
                          <button
                            className="rb-btn rb-btn-primary"
                            onClick={async () => {
                              if (!ensureRealMotorsEnabled(graph, "REAL_STEP")) {
                                return;
                              }
                              const accepted = await requestConfirm({
                                title: "启动 48V 真机单步审批执行",
                                badge: "48V REAL · STEP",
                                tone: "warning",
                                description: "即将在 48V 真机后端以 REAL_STEP 单步审批模式执行当前任务图。",
                                checklist: [
                                  "已先执行「影子预演」确认轨迹安全无碰撞",
                                  "机械臂周围 0.6 m 净空无人员与障碍物",
                                ],
                                confirmLabel: "确认单步实机执行",
                              });
                              if (!accepted) {
                                return;
                              }
                              void runSafe("真机单步执行", async () => {
                                await client.runGraph({ ...graph, execution_mode: "REAL_STEP" });
                                openPanel("graph");
                              });
                            }}
                          >
                            <Play size={12} />
                            Step 单步实机执行
                          </button>
                        ) : (
                          <button
                            className="rb-btn rb-btn-primary"
                            onClick={() =>
                              void runSafe("MuJoCo 闭环执行", () =>
                                client.runGraph({ ...graph, execution_mode: "SIM_RUN" })
                              )
                            }
                          >
                            <Play size={12} />
                            MuJoCo 闭环执行
                          </button>
                        )}
                      </>
                    }
                  />
                  <div className="rb-twin-side-controls">
                    <DigitalTwinControlPanel
                      allowRealMotion={executionMode === "REAL_STEP" || executionMode === "REAL_AUTO"}
                      client={client}
                      snapshot={snapshot}
                      runSafe={runSafe}
                      onTwinState={(twinState) =>
                        setSnapshot((prev) => (prev ? { ...prev, twin_teleop: twinState } : prev))
                      }
                      onSaveVirtualObservePose={(qRad) => {
                        void runSafe("将虚拟臂位姿存为视觉抓取观测位姿", async () => {
                          const r = await client.visionGraspRecordPoseAndDetect({
                            q_rad: qRad,
                            auto_detect: false,
                          });
                          if (r.vision_grasp_session) {
                            setSnapshot((prev) =>
                              prev ? { ...prev, vision_grasp_session: r.vision_grasp_session } : prev
                            );
                          }
                        });
                      }}
                      onSwitchPalmReal={async () => {
                        if (!ensureRealMotorsEnabled(null, "REAL_AUTO")) return;
                        setExecutionMode("REAL_AUTO");
                        await runSafe("切至真机手掌跟随", () =>
                          client.startPalmFollowV14({
                            cam_id: "wrist_rgbd",
                            distance_m: 0.35,
                            enable_gripper: true,
                            move_to_home: true,
                            virtual_preview: false,
                          })
                        );
                      }}
                      onOpenPalmWindow={() => setPalmWindowMinimized(false)}
                    />
                  </div>
                  </div>
                  <TwinVisualGraspBar
                    snapshot={snapshot}
                    executionMode={executionMode}
                    visionGraspSession={snapshot?.vision_grasp_session ?? null}
                    rehearsalPlaying={rehearsalPlaying}
                    rehearsalProgress={rehearsalProgress}
                    rehearsalSpeed={rehearsalSpeed}
                    busy={twinGraspBusy}
                    onTogglePlay={() => setRehearsalPlaying((p) => !p)}
                    onChangeProgress={(p) => {
                      setRehearsalPlaying(false);
                      setRehearsalProgress(p);
                    }}
                    onCycleSpeed={() => setRehearsalSpeed((s) => (s === 0.5 ? 1 : s === 1 ? 2 : 0.5))}
                    onConfigChange={(patch) => {
                      void runSafe("更新孪生视觉抓取配置", async () => {
                        const r = await client.updateVisionGraspConfig(patch);
                        setSnapshot((prev) =>
                          prev
                            ? { ...prev, vision_grasp_session: r.vision_grasp_session ?? prev.vision_grasp_session }
                            : prev
                        );
                        if (snapshot?.twin_rehearsal) {
                          await triggerTwinRehearsal({
                            algorithm: patch.grasp_algorithm,
                            motion_speed: patch.motion_speed,
                            mode: patch.action_mode,
                            replan: Boolean(patch.trigger_redetect),
                          });
                        }
                      });
                    }}
                    onRehearse={() => void runSafe("3D 孪生全流程预演", () => triggerTwinRehearsal())}
                    onScanNow={() =>
                      void runSafe("刷新场景识别并重规划", async () => {
                        await client.controlWorldWatcher({ scan_now: true });
                        if (snapshot?.twin_rehearsal) {
                          await triggerTwinRehearsal({ replan: true });
                        }
                      })
                    }
                    onClearRehearsal={() => {
                      void runSafe("清除 3D 孪生预演", async () => {
                        const r = await client.visionGraspClearRehearsal();
                        setRehearsalPlaying(false);
                        setRehearsalProgress(0);
                        setSnapshot((prev) =>
                          prev
                            ? {
                                ...prev,
                                twin_rehearsal: null,
                                shadow_trajectory: [],
                                shadow_tcp_path: [],
                                vision_grasp_session: r.vision_grasp_session ?? prev.vision_grasp_session,
                              }
                            : prev
                        );
                      });
                    }}
                    onExecuteRehearsed={() => {
                      let effMode = executionMode;
                      if (snapshot?.backend === "real" && effMode === "REAL_DRY_RUN") {
                        if (!ensureRealMotorsEnabled(null, "REAL_AUTO")) return;
                        effMode = "REAL_AUTO";
                        setExecutionMode("REAL_AUTO");
                      } else if (!ensureRealMotorsEnabled(null, effMode)) {
                        return;
                      }
                      const reh = snapshot?.twin_rehearsal;
                      const vgCfg = snapshot?.vision_grasp_session?.config;
                      const atObs = Boolean(snapshot?.vision_grasp_session?.at_observe_pose);
                      void runSafe("执行孪生确认抓放", async () => {
                        const r = await client.visionGraspExecute({
                          target: vgCfg?.selected_target || reh?.target_label || undefined,
                          destination: vgCfg?.destination || reh?.destination || undefined,
                          mode: vgCfg?.action_mode || reh?.mode || undefined,
                          algorithm: vgCfg?.grasp_algorithm || undefined,
                          motion_speed: vgCfg?.motion_speed || undefined,
                          grasp_id: reh?.grasp_id,
                          skip_replan: Boolean(reh?.grasp_id),
                          move_to_observe_first: !atObs,
                          execution_mode: effMode,
                        });
                        setSnapshot((prev) =>
                          prev
                            ? {
                                ...prev,
                                twin_rehearsal: null,
                                vision_grasp_session: r.vision_grasp_session ?? prev.vision_grasp_session,
                              }
                            : prev
                        );
                        if (!r.ok) {
                          setUiError(r.summary || r.error || "执行失败");
                        }
                      });
                    }}
                    onOpenGripperCalib={() => void sendChat("我要设置夹爪开合")}
                    onOpenCalibCenter={() => openPanel("calib")}
                  />
                  <CartesianImpedancePanel client={client} snapshot={snapshot} runSafe={runSafe} />
                  <TcpPivotPanel client={client} snapshot={snapshot} runSafe={runSafe} />
                </div>
              )}

              {activePanel === "graph" && (
                <HybridTaskGraphEditor
                  connected={connected && !!snapshot && snapshot.safety?.rt_connected !== false}
                  graph={graph}
                  runState={snapshot?.active_graph}
                  plugins={plugins}
                  skills={skills}
                  taughtPaths={taughtPaths}
                  executionMode={executionMode}
                  themePreset={themePreset}
                  onChangeGraph={(next) => {
                    setGraph(next);
                    if (connected) void runSafe("同步任务图", () => client.updateGraph(next));
                  }}
                  onValidateGraph={async (g) => {
                    try {
                      return await client.validateGraph(g);
                    } catch {
                      return null;
                    }
                  }}
                  onExpandGraph={async (g) => {
                    try {
                      const r = await client.expandGraph(g);
                      return r.graph;
                    } catch {
                      return null;
                    }
                  }}
                  onRun={(g) => {
                    if (!ensureRealMotorsEnabled(g, g.execution_mode)) return;
                    void runSafe("运行任务图", () => client.runGraph(g));
                  }}
                  onControl={(op) => void runSafe(`任务图控制 (${op})`, () => client.graphControl(op))}
                  onSaveSkill={async (name, title, g, meta) => {
                    await runSafe("保存 Skill", async () => {
                      await client.saveSkill({
                        name,
                        title,
                        description: meta?.description || `Saved from Web Studio (${g.nodes.length} nodes)`,
                        category: meta?.category || "自定义组合",
                        risk_tier: meta?.risk_tier || "L2_REAL_MOTION",
                        triggers: meta?.triggers?.length ? meta.triggers : [name],
                        graph: g,
                      });
                      await refreshMetadata();
                    });
                  }}
                />
              )}

              {activePanel === "urdf" && (
                <div className="rb-stack">
                  <div className="rb-page-head">
                    <div>
                      <h2 className="rb-page-title">URDF / MJCF 模块化硬件装配</h2>
                      <p className="rb-page-sub">更换夹爪、相机支架或导入自定义 CAD 后一键编译并执行 Pinocchio vs MuJoCo 物理一致门禁</p>
                    </div>
                    <button
                      className="rb-btn rb-btn-primary"
                      onClick={async () => {
                        const res = await runSafe("编译 URDF & Parity", () => client.buildUrdf());
                        if (res) setUrdfResult(res as typeof urdfResult);
                      }}
                    >
                      <CheckCircle2 size={14} />
                      重新校验当前装配
                    </button>
                  </div>

                  {urdfResult && (!snapshot?.assembly_hash || urdfResult.assembly_hash === snapshot.assembly_hash) && (
                    <div className="rb-kpi-grid">
                      <div className="rb-kpi">
                        <span className="rb-kpi-label">Parity 门禁 ({urdfResult.parity.configs_tested} 位姿)</span>
                        <span className={`rb-kpi-val ${urdfResult.parity.passed ? "rb-text-ok" : "rb-text-danger"}`}>
                          {urdfResult.parity.passed ? "PASS" : "FAIL"}
                        </span>
                      </div>
                      <div className="rb-kpi">
                        <span className="rb-kpi-label">装配版本 Hash</span>
                        <span className="rb-kpi-val rb-mono">{urdfResult.assembly_hash}</span>
                      </div>
                      <div className="rb-kpi">
                        <span className="rb-kpi-label">FK 最大位置误差</span>
                        <span className="rb-kpi-val rb-mono">{urdfResult.parity.max_fk_pos_err_m.toFixed(6)} m</span>
                      </div>
                      <div className="rb-kpi">
                        <span className="rb-kpi-label">重力项最大偏差</span>
                        <span className="rb-kpi-val rb-mono">{urdfResult.parity.max_gravity_err_nm.toFixed(6)} Nm</span>
                      </div>
                      {urdfResult.parity.max_inertia_err_kg_m2 != null && <div className="rb-kpi">
                        <span className="rb-kpi-label">惯量矩阵最大偏差</span>
                        <span className="rb-kpi-val rb-mono">{urdfResult.parity.max_inertia_err_kg_m2.toExponential(2)} kg·m²</span>
                      </div>}
                    </div>
                  )}

                  <UrdfHotSwapCard
                    assemblyHash={snapshot?.assembly_hash}
                    client={client}
                    onBuilt={(r) => {setUrdfResult(r);setProfileRev(v=>v+1)}}
                    onRefreshProfiles={refreshMetadata}
                    refreshKey={profileRev}
                  />

                  <UsbCameraAssignCard
                    client={client}
                    runtimeCameras={snapshot?.cameras}
                    onAssigned={async () => {
                      setProfileRev(v => v + 1);
                      await refreshMetadata();
                    }}
                  />

                  <HardwareProfiles client={client} profiles={profiles} refresh={refreshMetadata} onSwitch={switchHardware}/>

                  <CustomCadManagerCard
                    client={client}
                    onBuilt={(r) => {setUrdfResult(r);setProfileRev(v=>v+1)}}
                    onRefreshProfiles={refreshMetadata}
                    refreshKey={profileRev}
                  />
                </div>
              )}

              {activePanel === "motors" && <MotorStudioView client={client} real={snapshot?.backend === "real"} safety={snapshot?.safety} />}

              {activePanel === "calib" && (
                <div className="rb-stack">
                  <div className="rb-page-head">
                    <div>
                      <h2 className="rb-page-title">系统体检与 MIT kp/kd 自动整定</h2>
                      <p className="rb-page-sub">工作站软硬件隔离体检与四阶段安全闭环增益自动调参（含震荡自动回滚）</p>
                    </div>
                    <div className="rb-row" style={{ gap: 6 }}>
                      <button className="rb-btn" onClick={() => openPanel("motors")}>
                        <Cpu size={13} />
                        电机信息 / 零点标定 (MotorBridge)
                      </button>
                      <button
                        className="rb-btn rb-btn-primary"
                        onClick={async () => {
                          const rep = await runSafe("Doctor 体检", () => client.runDoctor(false));
                          if (rep) setDoctorReport(rep as typeof doctorReport);
                        }}
                      >
                        <RefreshCw size={13} />
                        运行 Doctor 体检
                      </button>
                    </div>
                  </div>

                  {doctorReport && (
                    <div className="rb-card">
                      <div className="rb-card-head">
                        <span className="rb-card-title">体检结果</span>
                        <div className="rb-row" style={{ gap: 6 }}>
                          <span className="rb-pill rb-pill-ok">OK {doctorReport.summary.OK ?? 0}</span>
                          <span className="rb-pill rb-pill-warn">WARN {doctorReport.summary.WARN ?? 0}</span>
                          <span className="rb-pill rb-pill-danger">FAIL {doctorReport.summary.FAIL ?? 0}</span>
                        </div>
                      </div>
                      <div className="rb-table-wrap">
                        <table className="rb-table">
                          <thead>
                            <tr>
                              <th>检查项</th>
                              <th>状态</th>
                              <th>详情</th>
                              <th>建议</th>
                            </tr>
                          </thead>
                          <tbody>
                            {doctorReport.items.map((it) => (
                              <tr key={it.name}>
                                <td className="rb-mono">{it.name}</td>
                                <td>
                                  <span
                                    className={`rb-pill ${
                                      it.status === "OK"
                                        ? "rb-pill-ok"
                                        : it.status === "WARN"
                                        ? "rb-pill-warn"
                                        : "rb-pill-danger"
                                    }`}
                                  >
                                    {it.status}
                                  </span>
                                </td>
                                <td>{it.detail}</td>
                                <td className="rb-muted">{it.hint}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                  <GuidedCalibrationCenter
                    safety={snapshot?.safety}
                    tactileFocusRequest={tactileFocusRequest}
                    motorsEnabled={Boolean(snapshot?.safety?.motors_enabled)}
                    estopLatched={Boolean(snapshot?.safety?.estop_latched)}
                    m6Latched={Boolean(snapshot?.safety?.m6_fault_latched)}
                    onSafeHomeDisable={() => void execRobotCommand("安全归位并失能", "safe_home", { disable_on_done: true })}
                    onClearEstop={snapshot?.safety?.reset_ready ? () => void execRobotCommand("复位急停及故障", "clear_estop") : undefined}
                    onOpenTwin={() => openPanel("twin")}
                    key={snapshot?.assembly_hash}
                    client={client}
                    executionMode={executionMode}
                    backend={snapshot?.backend || "未知"}
                    robotId={snapshot?.robot_id || "b601_rs_primary"}
                    liveCompanionSamples={snapshot?.mobile?.companion?.calib_sample_count ?? 0}
                    liveSamplesByMode={snapshot?.mobile?.companion?.calib_sample_counts_by_mode}
                    liveSamplesByCam={snapshot?.mobile?.companion?.calib_sample_counts_by_cam}
                    liveArucoByCam={snapshot?.mobile?.companion?.aruco_detected_counts_by_cam}
                    handeyeSession={snapshot?.handeye_session}
                    refreshKey={profileRev}
                    onConfirm={requestConfirm}
                    onHandEyeSessionUpdate={(next) =>
                      setSnapshot((prev) => (prev ? { ...prev, handeye_session: next } : prev))
                    }
                    dynStep={dynStep}
                    dynRunning={Boolean(dynRun)}
                    onRunAutoGraph={async (g) => {
                      if (!ensureRealMotorsEnabled(g, g.execution_mode)) throw new Error("真机预检未通过，任务未启动");
                      setGraph(g);
                      const stageTwo = g.nodes.some(n => n.plugin === "calibration.dynamic_sdp_sysid");
                      if (stageTwo) setDynStep(0);
                      const started = await client.runGraph(g);
                      if (stageTwo) setDynRun({id: String(started.run_id || ""), previous: snapshot?.active_graph?.run_id, key: dynKey});
                      openPanel("graph");
                    }}
                  />

                  <div className="rb-card">
                    <div className="rb-card-head">
                      <span className="rb-card-title">
                        <Sliders size={14} className="rb-text-accent" />
                        MIT kp / kd 四阶段安全闭环自动整定器
                      </span>
                      {autotuneResult && (
                        <span className={`rb-pill ${autotuneResult.accepted ? "rb-pill-ok" : "rb-pill-danger"}`}>
                          {autotuneResult.accepted ? "ACCEPTED" : `ROLLED BACK: ${autotuneResult.rollback_reason}`}
                        </span>
                      )}
                    </div>
                    <div className="rb-row">
                      <select className="rb-select" value={autotuneStyle} onChange={(e) => setAutotuneStyle(e.target.value)}>
                        <option value="precision_grasp">precision_grasp (精准抓取)</option>
                        <option value="soft_teleop">soft_teleop (柔顺遥操)</option>
                        <option value="fast_servo">fast_servo (快速伺服)</option>
                      </select>
                      <select className="rb-select" value={autotuneBackend} onChange={(e) => setAutotuneBackend(e.target.value)}>
                        <option value="mujoco">mujoco (MuJoCo 闭环预演 · 推荐)</option>
                        <option value="mock">mock (快速联调，不改写实机配置)</option>
                        <option value="real" disabled>real (已禁用 · 独立调参缺少 L0 整机保护)</option>
                      </select>
                      <button
                        className="rb-btn rb-btn-ok"
                        disabled={autotuneBusy}
                        onClick={async () => {
                          if (autotuneBackend === "real") {
                            const accepted = await requestConfirm({
                              title: "运行 48V 实机 MIT kp/kd 自动整定",
                              badge: "48V REAL · AUTOTUNE",
                              tone: "danger",
                              description: "即将在 B601-RS 实机上执行小幅闭环阶跃激励 (2.5°) 自动辨识最佳刚度与阻尼参数。",
                              checklist: [
                                "确认机械臂当前工作空间净空且无碰撞风险",
                                "手边已备好急停（F12 / 左侧红色 E-STOP）",
                              ],
                              confirmLabel: "确认运行实机整定",
                            });
                            if (!accepted) return;
                          }
                          setAutotuneBusy(true);
                          try {
                            const res = await runSafe("MIT 自动整定", () =>
                              client.runAutotune(autotuneStyle, autotuneBackend, 2.5)
                            );
                            if (res) setAutotuneResult(res as typeof autotuneResult);
                          } finally {
                            setAutotuneBusy(false);
                          }
                        }}
                      >
                        <Play size={13} />
                        {autotuneBusy ? "正在闭环辨识..." : "运行自动整定"}
                      </button>
                    </div>

                    {autotuneResult && (
                      <div className="rb-table-wrap">
                        <table className="rb-table rb-mono">
                          <thead>
                            <tr>
                              <th>关节</th>
                              <th>kp (原值)</th>
                              <th>kp (整定后)</th>
                              <th>kd_near (近处)</th>
                              <th>kd_far (伸展)</th>
                            </tr>
                          </thead>
                          <tbody>
                            {autotuneResult.kp_after.map((kp, i) => (
                              <tr key={i}>
                                <td>J{i + 1}</td>
                                <td className="rb-muted">{autotuneResult.kp_before[i]?.toFixed(2)}</td>
                                <td className="rb-text-ok">{kp.toFixed(2)}</td>
                                <td>{autotuneResult.kd_near_after[i]?.toFixed(3)}</td>
                                <td>{autotuneResult.kd_far_after[i]?.toFixed(3)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {activePanel === "mlrl" && (
                <MLRLStudio
                  client={client}
                  snapshot={snapshot}
                  executionMode={executionMode}
                  onPluginRegistered={refreshMetadata}
                  onConfirm={requestConfirm}
                />
              )}

              {activePanel === "mcap" && (() => {
                const activeMcapId = snapshot?.recording?.active ? snapshot.recording.file_id : "";
                const checkedIds = mcapFiles.filter((f) => mcapChecked[f.file_id] && f.file_id !== activeMcapId).map((f) => f.file_id);
                const selectableCount = mcapFiles.filter((f) => f.file_id !== activeMcapId).length;
                const allChecked = selectableCount > 0 && checkedIds.length === selectableCount;
                const fmtMcapSize = (bytes: number) =>
                  bytes >= 1024 * 1024 ? `${(bytes / 1024 / 1024).toFixed(2)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;
                const fmtMcapTime = (ts?: number) =>
                  typeof ts === "number" && ts > 0
                    ? new Date(ts * 1000).toLocaleString("zh-CN", { hour12: false })
                    : "—";
                return (
                <div className="rb-stack">
                  <div className="rb-page-head">
                    <div>
                      <h2 className="rb-page-title">MCAP 黑盒回放与系统设置</h2>
                      <p className="rb-page-sub">
                        MCAP 是机器人通用“飞行记录仪”格式，以 15Hz 同步记录关节、触觉、安全状态、画面与任务事件，用于 3D 复盘排障、导入 ML/RL 训练与 Foxglove 波形分析。
                      </p>
                    </div>
                    <div className="rb-row" style={{ gap: 8, flexWrap: "wrap" }}>
                      <label className="rb-row" style={{ gap: 6, fontSize: 12 }}>
                        <span className="rb-muted">全局力控</span>
                        <select
                          className="rb-select"
                          value={snapshot?.tactile_guard?.config?.force_tier ?? "L4_standard"}
                          onChange={(e) => {
                            const force_tier = e.target.value;
                            void runSafe("切换力控", async () => {
                              await client.setTactileConfig({ force_tier });
                            });
                          }}
                        >
                          {["L1_ultra_fragile", "L2_fragile", "L3_soft", "L4_standard", "L5_heavy", "L6_firm", "auto"].map((t) => (
                            <option key={t} value={t}>
                              {t === "auto" ? "无级力控 (AUTO)" : `六档 · ${t.slice(0, 2)}`}
                            </option>
                          ))}
                        </select>
                      </label>
                      <button className="rb-btn rb-btn-primary" onClick={() => void handleToggleRecording()}>
                        {snapshot?.recording?.active ? "停止录制" : "开始录制 MCAP"}
                      </button>
                      <button
                        className="rb-btn"
                        onClick={() => void runSafe("刷新录像列表", async () => setMcapFiles((await client.listMcap()).recordings))}
                      >
                        <RefreshCw size={13} />
                        刷新
                      </button>
                    </div>
                  </div>

                  <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
                    {(
                      [
                        ["logs", "运行日志与诊断"],
                        ["mcap", `MCAP 黑盒回放 (${mcapFiles.length})`],
                        ["settings", "配对与系统设置"],
                      ] as const
                    ).map(([id, label]) => (
                      <button
                        key={id}
                        type="button"
                        className={`rb-chip ${mcapSubTab === id ? "active" : ""}`}
                        onClick={() => setMcapSubTab(id)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>

                  {mcapSubTab === "logs" && (
                    <RuntimeLogCenter
                      client={client}
                      onConfirm={requestConfirm}
                      onOpenMcap={(fileId) => {
                        setMcapSubTab("mcap");
                        void loadMcapFile(fileId);
                      }}
                    />
                  )}

                  {mcapSubTab === "mcap" && (
                  <div className="rb-card">
                    <div className="rb-card-head" style={{ flexWrap: "wrap", gap: 8 }}>
                      <span className="rb-card-title">
                        <Disc size={14} className="rb-text-accent" />
                        录像列表 ({mcapFiles.length})
                      </span>
                      {mcapFiles.length > 0 && (
                        <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
                          <button
                            type="button"
                            className="rb-mini-btn"
                            disabled={selectableCount === 0}
                            onClick={() => {
                              if (allChecked) setMcapChecked({});
                              else {
                                const next: Record<string, boolean> = {};
                                mcapFiles.forEach((f) => {
                                  if (f.file_id !== activeMcapId) next[f.file_id] = true;
                                });
                                setMcapChecked(next);
                              }
                            }}
                          >
                            {allChecked ? "取消全选" : "全选"}
                          </button>
                          <button
                            type="button"
                            className="rb-mini-btn rb-btn-danger"
                            disabled={checkedIds.length === 0}
                            onClick={() => void handleDeleteMcapBatch({ file_ids: checkedIds })}
                          >
                            删除已选 ({checkedIds.length})
                          </button>
                          <button
                            type="button"
                            className="rb-mini-btn"
                            disabled={selectableCount === 0}
                            onClick={() => void handleDeleteMcapBatch({ all: true })}
                          >
                            清空全部
                          </button>
                        </div>
                      )}
                    </div>
                    {mcapFiles.length > 0 ? (
                      <div className="rb-table-wrap">
                        <table className="rb-table">
                          <thead>
                            <tr>
                              <th style={{ width: 32 }} />
                              <th>文件名</th>
                              <th>录制时间</th>
                              <th>大小</th>
                              <th style={{ textAlign: "right" }}>操作</th>
                            </tr>
                          </thead>
                          <tbody>
                            {mcapFiles.map((f) => {
                              const isActiveRec = f.file_id === activeMcapId;
                              const isSel = selectedMcap === f.file_id;
                              return (
                                <tr key={f.file_id} style={isSel ? { background: "var(--accent-soft)" } : undefined}>
                                  <td>
                                    <input
                                      type="checkbox"
                                      disabled={isActiveRec}
                                      checked={Boolean(mcapChecked[f.file_id]) && !isActiveRec}
                                      onChange={(e) =>
                                        setMcapChecked((prev) => ({ ...prev, [f.file_id]: e.target.checked }))
                                      }
                                    />
                                  </td>
                                  <td className="rb-mono" style={{ fontSize: 11.5 }}>
                                    {f.file_id}
                                    {isActiveRec && (
                                      <span className="rb-pill rb-pill-danger" style={{ marginLeft: 8, fontSize: 10 }}>
                                        录制中
                                      </span>
                                    )}
                                  </td>
                                  <td className="rb-muted rb-mono" style={{ fontSize: 11 }}>{fmtMcapTime(f.modified_ts)}</td>
                                  <td className="rb-mono" style={{ fontSize: 11 }}>{fmtMcapSize(f.size_bytes)}</td>
                                  <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                                    <div className="rb-row" style={{ justifyContent: "flex-end", gap: 5 }}>
                                      <button
                                        type="button"
                                        className={`rb-mini-btn ${isSel ? "rb-btn-primary" : ""}`}
                                        disabled={isActiveRec}
                                        onClick={() => void loadMcapFile(f.file_id)}
                                      >
                                        回放
                                      </button>
                                      <a
                                        href={client.mcapDownloadUrl(f.file_id)}
                                        download={f.file_id}
                                        className="rb-mini-btn"
                                        style={{ textDecoration: "none" }}
                                      >
                                        下载
                                      </a>
                                      <button
                                        type="button"
                                        className="rb-mini-btn rb-btn-danger"
                                        disabled={isActiveRec}
                                        title={isActiveRec ? "请先停止录制再删除" : "删除该黑盒录像"}
                                        onClick={() => void handleDeleteMcap(f.file_id)}
                                      >
                                        删除
                                      </button>
                                    </div>
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <span className="rb-muted" style={{ fontSize: 12 }}>
                        暂无录像，点击右上角「开始录制 MCAP」生成首份黑盒日志。
                      </span>
                    )}
                    {selectedMcap && (
                      <>
                        {timeline?.file_id === selectedMcap && <RecordingEvents key={selectedMcap} timeline={timeline}
                          seek={t => { setMcapPlaying(false); void scrubMcap(t, true); }} />}
                        <div className="rb-row" style={{ gap: 8, alignItems: "center" }}>
                          <button
                            type="button"
                            className="rb-mini-btn rb-btn-primary"
                            onClick={() => setMcapPlaying((p) => !p)}
                          >
                            {mcapPlaying ? "暂停" : "播放"}
                          </button>
                          <span className="rb-pill rb-mono">
                            {mcapTime.toFixed(2)}s / {mcapDuration.toFixed(2)}s
                          </span>
                          <input
                            type="range"
                            min={0}
                            max={Math.max(0.1, mcapDuration)}
                            step={0.05}
                            value={mcapTime}
                            onChange={(e) => void scrubMcap(parseFloat(e.target.value))}
                            onPointerUp={(e) => void scrubMcap(parseFloat((e.target as HTMLInputElement).value), true)}
                            style={{ flex: 1, accentColor: "var(--accent)" }}
                          />
                        </div>
                        <div style={{ display: "grid", gridTemplateColumns: replayCamB64 ? "minmax(0, 1.5fr) minmax(220px, 1fr)" : "1fr", gap: 10 }}>
                          {replayJoints ? <DigitalTwinViewport
                            snapshot={snapshot}
                            replayJointsRad={replayJoints}
                            replayGripperDeg={replayGripperDeg}
                            displayHz={
                              snapshot?.palm_follow?.active && snapshot?.palm_follow?.dedicated_window
                                ? 10
                                : displayHz
                            }
                            height={340}
                            themePreset={themePreset}
                          /> : <div className="rb-panel-empty" role="status">该时刻暂无关节反馈</div>}
                          {replayCamB64 && (
                            <div className="rb-card" style={{ padding: 8, gap: 6 }}>
                              <span className="rb-muted rb-mono" style={{ fontSize: 10.5 }}>同步录像画面</span>
                              <img
                                src={`data:image/jpeg;base64,${replayCamB64}`}
                                alt="MCAP 同步回放画面"
                                style={{ width: "100%", borderRadius: 8, objectFit: "contain", maxHeight: 300, background: "#09090b" }}
                              />
                            </div>
                          )}
                        </div>
                      </>
                    )}
                  </div>
                  )}

                  {mcapSubTab === "settings" && (
                  <>
                  <div className="rb-card">
                    <div className="rb-card-head">
                      <span className="rb-card-title">
                        <QrCode size={14} className="rb-text-accent" />
                        手机伴侣 App 扫码配对（Android / iOS 同源 · 300ms 失联保护）
                      </span>
                      <div className="rb-row" style={{ gap: 6 }}>
                        <span className={`rb-pill rb-mono ${(snapshot?.mobile?.watchdog?.online_count ?? 0) > 0 ? "rb-pill-ok" : ""}`}>
                          <Smartphone size={11} />
                          在线 {snapshot?.mobile?.watchdog?.online_count ?? 0} · 武装 {snapshot?.mobile?.watchdog?.armed_count ?? 0}
                        </span>
                        <a
                          href={pairing?.mobile_url ? `/mobile/?token=${encodeURIComponent(pairing.token)}` : "/mobile/"}
                          target="_blank"
                          rel="noreferrer"
                          className="rb-mini-btn"
                          style={{ textDecoration: "none" }}
                        >
                          <ExternalLink size={11} />
                          打开手机伴侣
                        </a>
                      </div>
                    </div>
                    {pairing && (
                      <div className="rb-qr-grid">
                        {pairing.qr_svg && (
                          <div className="rb-qr-box" title="局域网内用手机相机扫码直连 ReBot Mobile 伴侣">
                            <img
                              src={`data:image/svg+xml;charset=utf-8,${encodeURIComponent(pairing.qr_svg)}`}
                              alt="ReBot Mobile Pairing QR Code"
                              width={132}
                              height={132}
                            />
                          </div>
                        )}
                        <div className="rb-stack" style={{ flex: 1, minWidth: 220, gap: 8 }}>
                          <div
                            className="rb-run-log rb-mono"
                            style={{ maxHeight: "none", whiteSpace: "pre-wrap", wordBreak: "break-all" }}
                          >
                            LAN Studio: {pairing.url}
                            {"\n"}Mobile URL: {pairing.mobile_url || `${pairing.url}/mobile/`}
                            {pairing.apk_available && pairing.apk_url
                              ? `\nAndroid APK (${pairing.apk_size_mb ?? 0} MB): ${pairing.apk_url}`
                              : ""}
                            {"\n"}Pairing URI: {pairing.pairing_uri}
                          </div>
                          <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
                            {pairing.apk_available && (
                              <>
                                <button
                                  type="button"
                                  className={`rb-chip ${pairing.qr_target !== "apk" ? "active" : ""}`}
                                  onClick={async () => setPairing(await client.getPairingQR(pairing.lan_ip, "mobile"))}
                                >
                                  扫码打开网页版
                                </button>
                                <button
                                  type="button"
                                  className={`rb-chip ${pairing.qr_target === "apk" ? "active" : ""}`}
                                  onClick={async () => setPairing(await client.getPairingQR(pairing.lan_ip, "apk"))}
                                >
                                  扫码下载安卓 APK ({pairing.apk_size_mb} MB)
                                </button>
                              </>
                            )}
                            <span className="rb-pill rb-pill-ok rb-mono">
                              真实局域网 IP: {pairing.lan_ip}
                            </span>
                            {(pairing.lan_candidates ?? []).map((c) => (
                              <button
                                key={c.ip}
                                type="button"
                                className={`rb-chip ${pairing.lan_ip === c.ip ? "active" : ""}`}
                                onClick={async () => setPairing(await client.getPairingQR(c.ip, pairing.qr_target))}
                                title={`切换到物理网卡 ${c.iface} (${c.ip}) 生成二维码`}
                              >
                                {c.iface}: {c.ip}
                              </button>
                            ))}
                            <span className="rb-pill rb-mono">
                              失联阈值 {snapshot?.mobile?.watchdog?.timeout_ms ?? 300} ms
                            </span>
                            <span className="rb-pill rb-mono">
                              标定样本 {snapshot?.mobile?.companion?.calib_sample_count ?? 0}
                            </span>
                            <span className="rb-pill rb-mono">
                              RL 标注 {snapshot?.mobile?.companion?.annotation_count ?? 0}
                            </span>
                            <button
                              type="button"
                              className={`rb-chip ${snapshot?.security?.auth_enforced ? "active" : ""}`}
                              onClick={() =>
                                void runSafe("切换局域网鉴权", async () => {
                                  const next = !Boolean(snapshot?.security?.auth_enforced);
                                  await client.setSecurityAuth(next);
                                })
                              }
                              title="开启后，非本机局域网控制指令必须携带扫码配对 Token（急停 /api/robot/estop 永久免鉴权零门槛）"
                            >
                              {snapshot?.security?.auth_enforced
                                ? "🔒 局域网 Token 鉴权: 已开启 (E-STOP 免鉴权)"
                                : "🔓 局域网 Token 鉴权: 未开启 (点击启用)"}
                            </button>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>

                  <ModelCatalogSettingsCard
                    client={client}
                    models={modelCatalog}
                    providers={modelProviders}
                    activeBackend={
                      (snapshot?.llm ?? llmFallback)?.effective_backend ||
                      (snapshot?.llm ?? llmFallback)?.active_backend ||
                      "auto"
                    }
                    llmStatus={snapshot?.llm ?? llmFallback ?? undefined}
                    focusProviderId={modelSettingsFocus?.providerId}
                    focusNonce={modelSettingsFocus?.nonce}
                    externalNotice={modelSettingsFocus?.notice}
                    onRefreshModels={async (forceLocalProbe = false) => {
                      const res = forceLocalProbe ? await client.refreshAgentModels() : await client.getAgentModels();
                      setModelCatalog(res.models);
                      setModelProviders(res.providers);
                      if (res.llm) {
                        setLlmFallback(res.llm);
                        setSnapshot((prev) => (prev ? { ...prev, llm: res.llm } : prev));
                      }
                    }}
                  />

                  <div className="rb-card">
                    <div className="rb-card-head">
                      <span className="rb-card-title">
                        <Mic size={14} className="rb-text-ok" />
                        双源统一语音链路（USB 麦阵 · 串口模块 · 手机麦克风 · &lt;50ms 急停直通）
                      </span>
                      <div className="rb-row" style={{ gap: 6 }}>
                        <button
                          className="rb-mini-btn"
                          onClick={() =>
                            void runSafe("切换 TTS 播报", () =>
                              client.toggleVoice({ tts_enabled: !(snapshot?.voice?.tts_enabled ?? true) })
                            )
                          }
                        >
                          {snapshot?.voice?.tts_enabled === false ? <VolumeX size={11} /> : <Volume2 size={11} />}
                          {snapshot?.voice?.tts_enabled === false ? "TTS 静音" : "TTS 开启"}
                        </button>
                        <button
                          className="rb-mini-btn"
                          onClick={() =>
                            void runSafe("Yahboom 喇叭测试", async () => {
                              const res = await client.yahboomBroadcast("init_done");
                              setMessages((prev) => [
                                ...prev,
                                {
                                  id: `yb_${Date.now()}`,
                                  role: "assistant",
                                  content: `Yahboom CI1302 播报帧已生成：\`${res.frame_hex}\`（${res.text}），硬件发送=${res.sent_to_hardware ? `已播报 (${res.port})` : "未接入串口（插入 Type-C 且开关拨右端 STC8 档自动生效）"}`,
                                  tier: "voice",
                                  backend: "yahboom_ci1302",
                                },
                              ]);
                            })
                          }
                        >
                          Yahboom 喇叭测试
                        </button>
                        <button
                          className="rb-mini-btn"
                          onClick={async () => {
                            if (snapshot?.backend === "real") {
                              const ok = await requestConfirm({
                                title: "确认测试语音「安全归位」直通",
                                badge: "48V REAL · SAFE_HOME",
                                tone: "warning",
                                description: "当前连接真机后端，点击确认将立即下发语音安全直通「安全归位」并驱动机械臂回零。",
                                checklist: ["确认机械臂工作空间净空无障碍物"],
                                confirmLabel: "确认回零",
                              });
                              if (!ok) return;
                            }
                            void sendVoiceCommand("安全归位");
                          }}
                        >
                          测试语音安全直通
                        </button>
                      </div>
                    </div>
                    <div className="rb-row" style={{ gap: 6 }}>
                      {(snapshot?.voice?.adapters ?? []).map((ad) => (
                        <span key={ad.name} className={`rb-pill rb-mono ${ad.active ? "rb-pill-ok" : ""}`} title={ad.detail}>
                          {ad.name}: {ad.active ? "ACTIVE" : ad.available ? "STANDBY" : "OFF"}
                        </span>
                      ))}
                      <span className="rb-pill rb-mono">
                        ASR: {snapshot?.voice?.asr_backend || "fallback"} · TTS: {snapshot?.voice?.tts_backend || "silent"}
                      </span>
                      {typeof snapshot?.voice?.last_safety_latency_ms === "number" && (
                        <span className="rb-pill rb-pill-ok rb-mono">
                          最近安全拦截 {snapshot.voice.last_safety_latency_ms.toFixed(2)} ms
                        </span>
                      )}
                    </div>
                  </div>
                  </>
                  )}
                </div>
                );
              })()}
              </ErrorBoundary>
              </div>
              </React.Suspense>
            </div>
          </aside>
        )}
      </div>

      <QuickStartModal
        open={guideOpen}
        configuredProviders={snapshot?.llm?.configured_providers ?? []}
        onClose={() => setGuideOpen(false)}
        onNavigate={(nextTab) => openPanel(nextTab)}
        onTryPrompt={(p) => void sendChat(p)}
      />

      <ConfirmModal
        open={confirmState.open}
        options={confirmState.options}
        onConfirm={() => settleConfirm(true)}
        onCancel={() => settleConfirm(false)}
      />
      <HubActionDialog dialog={actionDialog} />
      {snapshot?.palm_follow?.active && (
        <PalmTrackingWindow
          safety={snapshot.safety}
          client={client}
          palm={snapshot.palm_follow}
          backend={snapshot.backend}
          minimized={palmWindowMinimized}
          onMinimizedChange={setPalmWindowMinimized}
          onClose={() => runSafe("停止手掌追踪", () => client.stopPalmFollowV14())}
          onEstop={() => execRobotCommand("全局急停", "estop")}
          onStateChange={(pf) => setSnapshot((prev) => (prev ? { ...prev, palm_follow: pf } : prev))}
          onSwitchReal={async () => {
            if (!ensureRealMotorsEnabled(null, "REAL_AUTO")) return;
            setExecutionMode("REAL_AUTO");
            await runSafe("切至真机手掌跟随", () =>
              client.startPalmFollowV14({
                cam_id: "wrist_rgbd",
                distance_m: 0.35,
                enable_gripper: true,
                move_to_home: true,
                virtual_preview: false,
              })
            );
          }}
          runSafe={runSafe}
        />
      )}
    </div>
  );
};
