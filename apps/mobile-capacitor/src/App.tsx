import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Brain,
  Camera,
  CheckCircle2,
  Compass,
  Disc,
  Download,
  Flag,
  Hand,
  Home,
  Link2,
  Mic,
  MicOff,
  OctagonAlert,
  Play,
  QrCode,
  Radar,
  Radio,
  RotateCcw,
  Send,
  ShieldCheck,
  Smartphone,
  Sparkles,
  Square,
  ThumbsDown,
  ThumbsUp,
  Volume2,
  VolumeX,
  Wrench,
  Zap,
} from "lucide-react";
import {
  CONTROL_MODE_NAMES,
  operatorGuide,
  ReBotClient,
  type ExecutionMode,
  type HandEyeMode,
  type HubStateSnapshot,
  type UICardSchema,
  type VoiceProcessResult,
} from "@rebot/protocol-sdk";
import { QRScannerModal } from "./components/QRScannerModal";
import { RLMonitorPanel } from "./RLMonitorPanel";
import { SwipeApproveSlider } from "./SwipeApproveSlider";
import { Teleop6DPad } from "./Teleop6DPad";

type MobileTab = "mirror" | "approve" | "rl" | "companion" | "pair";
type StreamKind = "rgb" | "depth" | "pointcloud";
type ThemePreset = "crystal" | "alabaster" | "obsidian";

function vibrate(pattern: number | number[]) {
  if (typeof navigator === "undefined" || typeof navigator.vibrate !== "function") return;
  const ua = (navigator as Navigator & { userActivation?: { hasBeenActive?: boolean } }).userActivation;
  if (ua && !ua.hasBeenActive) return;
  navigator.vibrate(pattern);
}

function detectNativeCapacitor(): boolean {
  if (typeof window === "undefined") return false;
  const cap = (window as unknown as { Capacitor?: { isNativePlatform?: () => boolean } }).Capacitor;
  if (cap?.isNativePlatform?.()) return true;
  // Capacitor Android WebView serves bundled files from http://localhost (port empty)
  return window.location.hostname === "localhost" && window.location.port === "";
}

const DEFAULT_NATIVE_HUB_URL = "";

function parseInitialConfig(): { hubUrl: string; token: string; isNative: boolean } {
  const isNative = detectNativeCapacitor();
  const params = new URLSearchParams(window.location.search);
  const qHub = params.get("hub") || "";
  const qToken = params.get("token") || "";
  if (qHub) window.localStorage.setItem("rebot.mobile.hubUrl", qHub);
  if (qToken) window.localStorage.setItem("rebot.mobile.token", qToken);
  const savedHub = window.localStorage.getItem("rebot.mobile.hubUrl") || "";
  return {
    hubUrl: qHub || savedHub || (isNative ? DEFAULT_NATIVE_HUB_URL : ""),
    token: qToken || window.localStorage.getItem("rebot.mobile.token") || "",
    isNative,
  };
}

export const MobileApp: React.FC = () => {
  const initial = useMemo(() => parseInitialConfig(), []);
  const isNativeApp = initial.isNative;
  const [hubUrl, setHubUrl] = useState(initial.hubUrl);
  const [gatewayDraft, setGatewayDraft] = useState(initial.hubUrl || "");
  const [token, setToken] = useState(initial.token);
  const [pairUriInput, setPairUriInput] = useState("");
  const [pairStatus, setPairStatus] = useState("");
  const [qrOpen, setQrOpen] = useState(false);
  const [discovering, setDiscovering] = useState(false);
  const [tab, setTab] = useState<MobileTab>("mirror");
  const [streamKind, setStreamKind] = useState<StreamKind>("rgb");
  const [streamFailed, setStreamFailed] = useState(false);
  const [execMode, setExecMode] = useState<ExecutionMode>("SIM_RUN");
  const [theme, setTheme] = useState<ThemePreset>(() => {
    const saved = window.localStorage.getItem("rebot.mobile.theme");
    return saved === "alabaster" || saved === "obsidian" || saved === "crystal" ? saved : "crystal";
  });

  const [connected, setConnected] = useState(false);
  useEffect(() => setStreamFailed(false), [streamKind, connected, tab]);
  const [snapshot, setSnapshot] = useState<HubStateSnapshot | null>(null);
  const [voiceInput, setVoiceInput] = useState("");
  const [listening, setListening] = useState(false);
  const [ttsSpeak, setTtsSpeak] = useState(true);
  const [voiceLog, setVoiceLog] = useState<VoiceProcessResult[]>([]);

  // Armed Deadman (200ms heartbeat; >300ms disconnect or screen lock triggers L0 E-Stop)
  const [armed, setArmed] = useState(false);
  const [rttMs, setRttMs] = useState(0);
  const rttMsRef = useRef(0);
  const [companionMsg, setCompanionMsg] = useState("");
  const [lastSeen, setLastSeen] = useState("");
  const [calibLabel, setCalibLabel] = useState("handeye_pose");
  const [calibMode, setCalibMode] = useState<HandEyeMode>("eye_in_hand");
  const [calibCamId, setCalibCamId] = useState<string>("wrist_rgbd");

  // Standalone Home-Screen App (PWA) install prompt state
  const [installPrompt, setInstallPrompt] = useState<{ prompt: () => Promise<void> } | null>(null);
  const [isStandalone, setIsStandalone] = useState<boolean>(() => {
    if (typeof window === "undefined") return false;
    return (
      window.matchMedia?.("(display-mode: standalone)").matches ||
      Boolean((navigator as Navigator & { standalone?: boolean }).standalone)
    );
  });

  useEffect(() => {
    const onBeforeInstall = (ev: Event) => {
      ev.preventDefault();
      setInstallPrompt(ev as unknown as { prompt: () => Promise<void> });
    };
    const onAppInstalled = () => {
      setIsStandalone(true);
      setInstallPrompt(null);
    };
    window.addEventListener("beforeinstallprompt", onBeforeInstall);
    window.addEventListener("appinstalled", onAppInstalled);
    return () => {
      window.removeEventListener("beforeinstallprompt", onBeforeInstall);
      window.removeEventListener("appinstalled", onAppInstalled);
    };
  }, []);

  const clientIdRef = useRef<string>(
    window.localStorage.getItem("rebot.mobile.clientId") ||
      (() => {
        const id = `mobile_${Math.random().toString(36).slice(2, 8)}`;
        window.localStorage.setItem("rebot.mobile.clientId", id);
        return id;
      })()
  );

  const client = useMemo(() => new ReBotClient(hubUrl, token), [hubUrl, token]);
  const lastAlertKeyRef = useRef<string>("");

  useEffect(() => {
    document.documentElement.setAttribute("data-rebot-theme", theme);
    window.localStorage.setItem("rebot.mobile.theme", theme);
  }, [theme]);

  // Subscribe 20Hz live telemetry mirror with ~8 Hz routine throttle (instant on critical safety/card transitions)
  useEffect(() => {
    let lastCommit = 0;
    let lastCrit = "";
    const unsub = client.subscribeTelemetry(
      (snap) => {
        if (snap.backend === "real") setArmed(false);
        const now = performance.now();
        const crit = [
          snap.backend,
          snap.safety?.estop_latched,
          snap.safety?.m6_fault_latched,
          snap.safety?.motors_enabled,
          snap.safety?.active_mode,
          snap.active_graph?.pending_card?.card_id,
          snap.mobile?.companion?.mirrored_card?.card_id,
          snap.mobile?.companion?.calib_sample_count,
          snap.free_teach?.active,
          snap.recording?.active,
        ].join("|");
        if (crit !== lastCrit || now - lastCommit >= 125) {
          lastCrit = crit;
          lastCommit = now;
          setSnapshot(snap);
          setLastSeen(new Date().toLocaleTimeString());
        }
      },
      (ok) => {
        setConnected(ok);
        if (!ok) { setSnapshot(null); setArmed(false); }
      }
    );
    return unsub;
  }, [client]);

  // Never allow SIM_RUN when connected to real 48V B601-RS hardware backend
  useEffect(() => {
    if (snapshot?.backend === "real" && execMode === "SIM_RUN") {
      setExecMode("REAL_DRY_RUN");
    }
  }, [snapshot?.backend, execMode]);

  // Auto-verify pairing token if opened via QR link
  useEffect(() => {
    if (!token) return;
    void client
      .verifyPairing(token, clientIdRef.current, "ReBot Mobile")
      .then((res) => setPairStatus(`已配对 ${res.profile_id}`))
      .catch(() => setPairStatus("等待有效配对 Token"));
  }, [client, token]);

  // Haptic alert whenever E-Stop / M6 fault / new high-risk ApprovalCard arrives
  const activeCard: UICardSchema | null =
    snapshot?.active_graph?.pending_card ?? snapshot?.mobile?.companion?.mirrored_card ?? null;

  useEffect(() => {
    const safety = snapshot?.safety;
    const key = `${Boolean(safety?.estop_latched)}_${Boolean(safety?.m6_fault_latched)}_${activeCard?.card_id ?? ""}`;
    if (key === lastAlertKeyRef.current) return;
    lastAlertKeyRef.current = key;
    if (safety?.estop_latched || safety?.m6_fault_latched) {
      vibrate([120, 50, 120, 50, 180]);
    } else if (activeCard) {
      vibrate([45, 35, 45]);
    }
  }, [snapshot?.safety?.estop_latched, snapshot?.safety?.m6_fault_latched, activeCard?.card_id]);

  // 200ms Mobile Safety Heartbeat + Instant Lock-Screen / Background Safe-Stop (>300ms watchdog)
  useEffect(() => {
    const sendBeat = async (opts?: { screenLocked?: boolean; pageHidden?: boolean; forceArmed?: boolean }) => {
      const t0 = performance.now();
      try {
        const res = await client.mobileHeartbeat({
          client_id: clientIdRef.current,
          device_name: "ReBot Mobile",
          armed: opts?.forceArmed ?? armed,
          screen_locked: opts?.screenLocked ?? false,
          page_hidden: opts?.pageHidden ?? document.hidden,
          rtt_ms: rttMsRef.current,
        });
        const measured = Math.round(performance.now() - t0);
        rttMsRef.current = measured;
        setRttMs(measured);
        if (res.watchdog.tripped) {
          setArmed(false);
          vibrate([150, 60, 150]);
        }
      } catch {
        if (armed) setArmed(false);
      }
    };

    let active = true;
    let beatTimer: number | undefined;
    const intervalMs = armed ? 140 : 2000;
    const loopBeat = async () => {
      await sendBeat();
      if (!active) return;
      beatTimer = window.setTimeout(() => void loopBeat(), intervalMs);
    };
    void loopBeat();

    const onVisibility = () => {
      if (document.hidden && armed) {
        setArmed(false);
        const body = JSON.stringify({
          client_id: clientIdRef.current,
          device_name: "ReBot Mobile",
          armed: false,
          screen_locked: true,
          page_hidden: true,
        });
        const tokSuffix = token ? `?token=${encodeURIComponent(token)}` : "";
        const endpoint = `${client.baseUrl}/api/mobile/heartbeat${tokSuffix}`;
        if (navigator.sendBeacon) {
          navigator.sendBeacon(endpoint, new Blob([body], { type: "application/json" }));
        } else {
          const headers: Record<string, string> = { "Content-Type": "application/json" };
          if (token) {
            headers["X-ReBot-Token"] = token;
            headers.Authorization = `Bearer ${token}`;
          }
          void fetch(endpoint, { method: "POST", headers, body, keepalive: true });
        }
      }
    };
    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("pagehide", onVisibility);
    return () => {
      active = false;
      window.clearTimeout(beatTimer);
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("pagehide", onVisibility);
    };
  }, [client, armed, token]);

  const speakLocal = (text: string) => {
    if (!ttsSpeak || !text || typeof window === "undefined" || !("speechSynthesis" in window)) return;
    try {
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.lang = "zh-CN";
      u.rate = 1.08;
      window.speechSynthesis.speak(u);
    } catch {
      /* speechSynthesis unavailable */
    }
  };

  const sendVoiceText = async (raw?: string) => {
    const text = (raw ?? voiceInput).trim();
    if (!text) return;
    setVoiceInput("");
    try {
      const res = await client.sendVoiceUtterance({
        text,
        source: "mobile_mic",
        execution_mode: execMode,
      });
      setVoiceLog((prev) => [res, ...prev].slice(0, 12));
      if (res.intercepted_safety) {
        vibrate([90, 40, 90]);
      }
      if (res.tts_spoken) speakLocal(res.tts_spoken);
    } catch (err) {
      setCompanionMsg(`语音发送失败: ${String(err)}`);
    }
  };

  const recordAudioClipToGateway = async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      setCompanionMsg("当前设备未开放麦克风接口，请使用下方输入框或快捷语音按钮。");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, sampleRate: 16000 } });
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const actx = new AudioCtx({ sampleRate: 16000 });
      const src = actx.createMediaStreamSource(stream);
      const proc = actx.createScriptProcessor(4096, 1, 1);
      const chunks: Int16Array[] = [];
      proc.onaudioprocess = (ev) => {
        const input = ev.inputBuffer.getChannelData(0);
        const pcm = new Int16Array(input.length);
        for (let i = 0; i < input.length; i++) {
          const s = Math.max(-1, Math.min(1, input[i]));
          pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
        }
        chunks.push(pcm);
      };
      src.connect(proc);
      proc.connect(actx.destination);
      setListening(true);
      vibrate(25);
      // Record 2.6 seconds of mono 16kHz PCM16 and send to workstation offline ASR (faster-whisper / fallback)
      window.setTimeout(async () => {
        try {
          proc.disconnect();
          src.disconnect();
          stream.getTracks().forEach((t) => t.stop());
          await actx.close();
          const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
          const merged = new Int16Array(totalLen);
          let off = 0;
          for (const c of chunks) {
            merged.set(c, off);
            off += c.length;
          }
          const bytes = new Uint8Array(merged.buffer);
          let bin = "";
          for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
          const b64 = window.btoa(bin);
          const res = await client.sendVoiceUtterance({
            audio_b64: b64,
            sample_rate_hz: 16000,
            source: "mobile_mic",
            execution_mode: execMode,
          });
          setVoiceLog((prev) => [res, ...prev].slice(0, 12));
          if (res.tts_spoken) speakLocal(res.tts_spoken);
        } catch (err) {
          setCompanionMsg(`离线语音上传失败: ${String(err)}`);
        } finally {
          setListening(false);
        }
      }, 2600);
    } catch (err) {
      setListening(false);
      setCompanionMsg(`麦克风授权失败: ${String(err)}`);
    }
  };

  const startWebSpeech = () => {
    if (listening) return;
    const SpeechRec =
      (window as unknown as { SpeechRecognition?: new () => unknown; webkitSpeechRecognition?: new () => unknown })
        .SpeechRecognition ||
      (window as unknown as { webkitSpeechRecognition?: new () => unknown }).webkitSpeechRecognition;

    if (!SpeechRec) {
      // Xiaomi/HyperOS WebView & Android APK fallback: capture 16kHz PCM16 directly to workstation offline ASR
      void recordAudioClipToGateway();
      return;
    }
    try {
      const rec = new SpeechRec() as {
        lang: string;
        interimResults: boolean;
        onresult: (e: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void;
        onend: () => void;
        onerror: () => void;
        start: () => void;
      };
      rec.lang = "zh-CN";
      rec.interimResults = false;
      rec.onresult = (e) => {
        const text = e.results?.[0]?.[0]?.transcript || "";
        if (text) void sendVoiceText(text);
      };
      rec.onend = () => setListening(false);
      rec.onerror = () => {
        setListening(false);
        void recordAudioClipToGateway();
      };
      setListening(true);
      vibrate(25);
      rec.start();
    } catch {
      setListening(false);
      void recordAudioClipToGateway();
    }
  };

  const handleCardAction = async (action: string, card: UICardSchema) => {
    const graphId = card.fields.find((f) => f.name === "graph_id")?.value;
    if (!connected || !snapshot) throw new Error("连接已失效");
    if (action === "approve_run_sim" && typeof graphId === "string") {
      await client.approveGraph(graphId,"REAL_DRY_RUN");
      setCompanionMsg("已提交预演，请核对路径和状态");
    } else if (action === "approve_run" && typeof graphId === "string") {
      await client.approveGraph(graphId, isRealBackend ? (execMode === "REAL_STEP" ? "REAL_STEP" : "REAL_AUTO") : execMode);
      setCompanionMsg(`已批准执行 ${graphId}`);
    } else if (action === "approve_step") {
      await client.graphControl("step");
    } else if (action === "resume_all") {
      await client.graphControl("resume");
    } else if (action === "cancel" || action === "reject") {
      if (typeof graphId === "string") {
        await client.rejectGraph(graphId);
        setCompanionMsg("已拒绝待审批提案");
      } else if (card.card_type === "TeachPathCard") {
        await client.cancelTeachApproval(card.card_id);
        setCompanionMsg("已撤销回放提案");
      } else {
        await client.graphControl("cancel");
        setCompanionMsg("已请求中止任务");
      }
    }
  };

  const applyPairingRaw = async (rawInput: string) => {
    const raw = rawInput.trim();
    if (!raw) return;
    try {
      const normalized = raw.startsWith("rebot-hub://")
        ? raw.replace(/^rebot-hub:\/\/pair/, "http://pair.local")
        : raw;
      const u = new URL(normalized);
      const originCandidate = u.origin && u.origin !== "http://pair.local" ? u.origin : "";
      const nextUrl = (u.searchParams.get("url") || u.searchParams.get("hub") || originCandidate || hubUrl).replace(/\/$/, "");
      const nextTok = u.searchParams.get("token") || token;
      setHubUrl(nextUrl);
      setGatewayDraft(nextUrl);
      setToken(nextTok);
      setPairUriInput(raw);
      window.localStorage.setItem("rebot.mobile.hubUrl", nextUrl);
      window.localStorage.setItem("rebot.mobile.token", nextTok);
      const nextClient = new ReBotClient(nextUrl, nextTok);
      const res = await nextClient.verifyPairing(nextTok, clientIdRef.current, "ReBot Mobile");
      setPairStatus(`配对成功 · ${res.profile_id} (${nextUrl})`);
      vibrate([30, 30, 50]);
    } catch (err) {
      setPairStatus(`配对失败: ${String(err)}`);
    }
  };

  const applyPairingUri = async () => {
    await applyPairingRaw(pairUriInput);
  };

  const discoverLanGateway = async () => {
    if (discovering) return;
    setDiscovering(true);
    setPairStatus("正在探测局域网内的 ReBot Hub 网关...");
    try {
      const candidates = new Set<string>();
      if (hubUrl) candidates.add(hubUrl.replace(/\/$/, ""));
      if (gatewayDraft.trim()) {
        const g = gatewayDraft.trim().replace(/\/$/, "");
        candidates.add(/^https?:\/\//i.test(g) ? g : `http://${g}`);
      }
      if (!isNativeApp && window.location.origin.startsWith("http")) {
        candidates.add(window.location.origin.replace(/\/$/, ""));
      }
      if (DEFAULT_NATIVE_HUB_URL) candidates.add(DEFAULT_NATIVE_HUB_URL);

      // Extract active /24 prefix from known candidate to probe nearby workstation IPs
      const probeUrls = Array.from(candidates);
      let found: { url: string; profile_id: string; backend: string } | null = null;

      const probeOne = async (base: string) => {
        const ctrl = new AbortController();
        const tid = window.setTimeout(() => ctrl.abort(), 1400);
        try {
          const r = await fetch(`${base}/api/network/discover`, { signal: ctrl.signal });
          if (r.ok) {
            const j = (await r.json()) as { ok?: boolean; url?: string; profile_id?: string; backend?: string };
            if (j.ok) {
              return { url: (j.url || base).replace(/\/$/, ""), profile_id: j.profile_id || "b601_rs", backend: j.backend || "mujoco" };
            }
          }
        } catch {
          /* candidate unreachable */
        } finally {
          window.clearTimeout(tid);
        }
        return null;
      };

      const directResults = await Promise.all(probeUrls.map((u) => probeOne(u)));
      found = directResults.find(Boolean) ?? null;

      if (found) {
        setHubUrl(found.url);
        setGatewayDraft(found.url);
        window.localStorage.setItem("rebot.mobile.hubUrl", found.url);
        setPairStatus(`已发现局域网网关: ${found.url} (${found.profile_id} · ${found.backend})`);
        vibrate([25, 25]);
      } else {
        setPairStatus("未自动探测到网关，请点击「相机扫码直连」或核对工作站局域网 IP。");
      }
    } finally {
      setDiscovering(false);
    }
  };

  const safety = snapshot?.safety;
  const estop = Boolean(safety?.estop_latched);
  const enabled = Boolean(safety?.motors_enabled);
  const isRealBackend = snapshot?.backend === "real";
  useEffect(() => {
    if (snapshot?.backend) setExecMode(isRealBackend ? "REAL_STEP" : "SIM_RUN");
  }, [snapshot?.backend, isRealBackend]);
  const modeName = safety ? CONTROL_MODE_NAMES[safety.active_mode] ?? String(safety.active_mode) : "OFFLINE";
  const js = snapshot?.joint_state;
  const tac = snapshot?.tactile;
  const wd = snapshot?.mobile?.watchdog;
  const comp = snapshot?.mobile?.companion;
  const recording = Boolean(snapshot?.recording?.active);
  const streamBase = client.baseUrl || "";

  const handleTeleopDelta = useCallback(
    (d: [number, number, number]) => {
      void client
        .mobileTeleop6D({
          client_id: clientIdRef.current,
          delta_xyz_m: d,
          execution_mode: isRealBackend ? "REAL_AUTO" : execMode,
        })
        .catch(e => setCompanionMsg(String(e)));
    },
    [client, execMode, isRealBackend]
  );

  const handleQrDetected = useCallback(
    (raw: string) => {
      setQrOpen(false);
      vibrate([30, 30]);
      void applyPairingRaw(raw);
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [hubUrl, token]
  );

  return (
    <div className="rm-shell">
      {/* Sticky Top Safety Bar (Always Visible, Thumb-Reachable E-STOP) */}
      <header className="rm-header">
        <div className="rm-brand">
          <span className="rm-brand-mark">
            <Sparkles size={14} strokeWidth={2.2} />
          </span>
          <div>
            <div className="rm-brand-title">ReBot Mobile</div>
            <div className="rm-brand-meta rm-mono">
              <span className={`rm-dot ${!connected || estop ? "err" : enabled ? "ok" : "warn"}`} />
              <span>{modeName}</span>
              <span>· {!connected || safety?.max_mos_temp_c == null || (isRealBackend && (!enabled || !safety?.can_feedback_fresh)) ? "未知" : safety.max_mos_temp_c.toFixed(0) + "°C"}</span>
            </div>
          </div>
        </div>

        {estop && safety?.rt_connected !== false ? (
          <button
            className="rm-estop-btn reset"
            onClick={() => {
              vibrate(30);
              void client.robotCommand("clear_estop").catch(e => setCompanionMsg(String(e)));
            }}
          >
            <RotateCcw size={14} />
            {isRealBackend ? "申请复位" : "复位急停"}
          </button>
        ) : (
          <button
            className="rm-estop-btn"
            onClick={() => {
              vibrate([80, 40, 120]);
              setArmed(false);
              void client.robotCommand("estop").catch(() => setCompanionMsg("未收到急停回执，请立即检查现场急停装置"));
            }}
          >
            <OctagonAlert size={14} />
            E-STOP
          </button>
        )}
      </header>

      {/* Main Content */}
      <main className="rm-main">
        {!connected && <div className="rm-notice" role="status">工作站离线 · 数据未知，正在重新连接{lastSeen && " · 最后更新 " + lastSeen}</div>}
        {connected && isRealBackend && <div className="rm-notice">真机 · 动作需在本机确认
          {snapshot?.free_teach?.replaying || snapshot?.free_teach?.replay_paused ? <>
            <button onClick={() => void client.toggleTeachReplayPause("mobile").then(r => setCompanionMsg(
              r.ok ? "已提交回放控制请求" : "未能切换回放状态")).catch(e => setCompanionMsg(String(e)))}>
              {snapshot.free_teach.replay_paused ? "申请继续" : "暂停回放"}</button>
            <button onClick={() => void client.stopTeachReplay("mobile").then(r =>
              setCompanionMsg(r.ok ? "已请求中止回放" : "回放未运行")).catch(e => setCompanionMsg(String(e)))}>中止回放</button>
          </> : <>
            <button onClick={() => void client.graphControl("pause").catch(e => setCompanionMsg(String(e)))}>暂停</button>
            <button onClick={() => void client.graphControl("cancel").catch(e => setCompanionMsg(String(e)))}>中止</button>
          </>}
        </div>}
        {companionMsg && tab !== "companion" && <div className="rm-notice" role="status">{companionMsg}</div>}
        {(estop || safety?.m6_fault_latched || safety?.right_guard_reason) && (
          <div className="rm-alert-banner">
            <AlertTriangle size={16} style={{ flexShrink: 0 }} />
            <span>
              {safety?.rt_connected === false ? "实时服务通信异常，电机状态未知。请检查现场安全和硬件急停。" :
                safety?.m6_fault_latched && !estop ? `M6 安全监督锁存: ${safety.m6_reason || "请检查现场与负载"}` :
                "急停已锁存，请确认机械臂状态及现场安全，排除故障后再手动复位。"}
            </span>
          </div>
        )}

        {wd?.last_trip_reason && (
          <div className="rm-card" style={{ padding: "8px 12px", borderColor: "var(--warn-border)" }}>
            <span className="rm-mono" style={{ fontSize: 11, color: "var(--warn)" }}>
              最近失联/锁屏保护记录: {wd.last_trip_reason} (累计 {wd.trip_count} 次)
            </span>
          </div>
        )}

        {/* TAB 1: Live Mirror & Dual-Source Voice */}
        {tab === "mirror" && (
          <>
            <section className="rm-card">
              <div className="rm-card-head">
                <span className="rm-card-title">
                  <Camera size={14} />
                  实时多端镜像
                </span>
                <div className="rm-seg">
                  {(["rgb", "depth", "pointcloud"] as StreamKind[]).map((k) => (
                    <button
                      key={k}
                      className={`rm-seg-btn ${streamKind === k ? "active" : ""}`}
                      onClick={() => setStreamKind(k)}
                    >
                      {k === "rgb" ? "RGB" : k === "depth" ? "深度" : "点云"}
                    </button>
                  ))}
                </div>
              </div>
              <div className="rm-stage">
                {!connected || !snapshot || streamFailed ?
                  <div className="rm-stream-status" role="status">
                    {streamFailed ? "画面已中断" : "等待工作站连接"}
                    {connected && streamFailed && <button className="rm-btn" onClick={() => setStreamFailed(false)}>重试</button>}
                  </div> :
                  <img src={streamBase + "/stream/" + streamKind} alt="实时镜像" onError={() => setStreamFailed(true)} />}
              </div>
              <div className="rm-stat-row rm-mono">
                <div className="rm-stat">
                  <span className="rm-stat-k">TCP XYZ (m)</span>
                  <span className="rm-stat-v">
                    {js?.tcp_pos_m ? js.tcp_pos_m.map(x => x.toFixed(2)).join(", ") : "未知"}
                  </span>
                </div>
                <div className="rm-stat">
                  <span className="rm-stat-k">双指触觉</span>
                  <span className="rm-stat-v">{tac ? tac.total_force_adc.toFixed(0) + " ADC" : "未知"}</span>
                  <small>{snapshot?.tactile_guard?.config?.force_tier==="auto"?"无级力控":snapshot?.tactile_guard?.config?.force_tier || "档位未知"}</small>
                  {snapshot?.tactile_guard?.session_id && <small>AUTO · {snapshot.tactile_guard.phase}
                    {snapshot.tactile_guard.probe?.buckling_detected && " · 屈曲保护"}
                    {snapshot.tactile_guard.last_block_reason}</small>}
                </div>
                <div className="rm-stat">
                  <span className="rm-stat-k">目标 / 抓姿</span>
                  <span className="rm-stat-v">
                    {snapshot?.detected_objects?.length ?? "—"} / {snapshot?.grasp_candidates?.length ?? "—"}
                  </span>
                </div>
              </div>
            </section>

            {/* Voice Orb & <50ms Safety Reflex Console */}
            <section className="rm-card">
              <div className="rm-card-head">
                <span className="rm-card-title">
                  <Mic size={14} />
                  语音提案与急停
                </span>
                <button
                  className="rm-btn"
                  style={{ padding: "4px 8px", fontSize: 11 }}
                  onClick={() => setTtsSpeak((v) => !v)}
                >
                  {ttsSpeak ? <Volume2 size={12} /> : <VolumeX size={12} />}
                  {ttsSpeak ? "播报开" : "静音"}
                </button>
              </div>

              <div className="rm-voice-deck">
                <button
                  className={`rm-voice-orb ${listening ? "listening" : ""}`}
                  onClick={startWebSpeech}
                  aria-label="点击说话"
                >
                  {listening ? <MicOff size={26} /> : <Mic size={26} />}
                </button>
                <span style={{ fontSize: 11.5, color: "var(--muted)" }}>
                  {listening ? "正在聆听，急停直通，真机动作需本机确认" : "轻点麦克风下达语音任务或直通安全词"}
                </span>

                <div className="rm-voice-input-row">
                  <input
                    className="rm-input"
                    placeholder="输入或语音转写指令…"
                    value={voiceInput}
                    onChange={(e) => setVoiceInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") void sendVoiceText();
                    }}
                  />
                  <button className="rm-btn rm-btn-primary" onClick={() => void sendVoiceText()}>
                    <Send size={14} />
                  </button>
                </div>
              </div>

              <div className="rm-chips">
                <button className="rm-chip danger" onClick={() => void sendVoiceText("立刻急停")}>
                  急停
                </button>
                <button className="rm-chip" onClick={() => void sendVoiceText("安全归位")}>
                  安全归位
                </button>
                <button className="rm-chip" onClick={() => void sendVoiceText("抓取蓝色杯子放到托盘，轻一点")}>
                  抓杯放盘
                </button>
                <button className="rm-chip" onClick={() => void sendVoiceText("识别桌面有什么物体")}>
                  观察场景
                </button>
              </div>

              {voiceLog.length > 0 && (
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  {voiceLog.slice(0, 3).map((ev, i) => (
                    <div key={`${ev.ts}_${i}`} className="rm-log-item">
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5, color: "var(--muted)" }} className="rm-mono">
                        <span>
                          {ev.intercepted_safety ? `SAFETY REFLEX · ${ev.safety_action.toUpperCase()}` : ev.source}
                        </span>
                        <span>{ev.latency_ms.toFixed(1)} ms</span>
                      </div>
                      <div>
                        <strong>“{ev.transcript}”</strong>
                      </div>
                      <div style={{ color: "var(--text-2)" }}>{ev.reply}</div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </>
        )}

        {/* TAB 2: Swipe-to-Approve Safety Deck */}
        {tab === "approve" && (
          <section className="rm-card">
            <div className="rm-card-head">
              <span className="rm-card-title">
                <ShieldCheck size={14} />
                危险动作右滑审批台
              </span>
              <span className={`rm-pill ${activeCard ? "warn" : "ok"}`}>{activeCard ? "待审批" : "空闲"}</span>
            </div>

            {activeCard ? (
              <>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
                  <strong style={{ fontSize: 14 }}>{activeCard.title}</strong>
                  <span className="rm-pill warn rm-mono">{activeCard.risk_tier.replace(/_/g, " ")}</span>
                </div>
                <div role="status">{operatorGuide(activeCard,snapshot?.handeye_session,snapshot?.skill_workspace?.progress,
                  snapshot?.tactile_guard?.incident?.first?.reason_code)}</div>
                {activeCard.summary && <p style={{ margin: 0, fontSize: 12.5, color: "var(--text-2)" }}>{activeCard.summary}</p>}

                {/* Step Chain */}
                {(() => {
                  const nodesVal = activeCard.fields.find((f) => f.name === "nodes")?.value;
                  const steps = Array.isArray(nodesVal) ? nodesVal.map(String) : [];
                  if (steps.length === 0) return null;
                  return (
                    <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 5, padding: 8, background: "var(--bg-well)", borderRadius: 7 }}>
                      {steps.map((s, idx) => (
                        <React.Fragment key={`${s}_${idx}`}>
                          <span className="rm-pill rm-mono">{s.split(":")[0]}</span>
                          {idx < steps.length - 1 && <ArrowRight size={11} color="var(--muted)" />}
                        </React.Fragment>
                      ))}
                    </div>
                  );
                })()}

                {/* Structured Metadata */}
                <div style={{ padding: 8, background: "var(--bg-well)", borderRadius: 7 }} className="rm-mono">
                  {activeCard.fields
                    .filter((f) => f.name !== "nodes")
                    .map((f) => (
                      <div key={f.name} className="rm-kv">
                        <span className="rm-kv-k">{f.name}</span>
                        <span className="rm-kv-v">{typeof f.value === "string" ? f.value : JSON.stringify(f.value)}</span>
                      </div>
                    ))}
                </div>

                {activeCard.actions.includes("approve_run_sim") && <button className="rm-btn" disabled={!connected}
                  onClick={()=>void handleCardAction("approve_run_sim",activeCard).catch(e => setCompanionMsg(String(e)))}>先预演并检查路径</button>}
                {isRealBackend ? (
                  <button className="rm-btn" disabled={!connected || estop}
                    onClick={() => void handleCardAction(activeCard.actions.includes("approve_step") ? "approve_step" :
                      activeCard.actions.includes("resume_all") ? "resume_all" : "approve_run", activeCard)
                      .catch(e => setCompanionMsg(String(e)))}>提交本机确认</button>
                ) : activeCard.actions.some(a=>["approve_run","approve_step","resume_all"].includes(a)) && (
                  <SwipeApproveSlider key={activeCard.card_id}
                    label="从左滑至右端执行模拟"
                    disabled={estop || !connected}
                    onConfirm={() => handleCardAction(activeCard.actions.find(a=>["approve_run","approve_step","resume_all"].includes(a))!, activeCard)}
                  />)}

                <div className="rm-seg" style={{ width: "100%", justifyContent: "space-between" }}>
                  {((isRealBackend ? ["REAL_STEP", "REAL_AUTO"] : ["SIM_RUN", "REAL_DRY_RUN"]) as ExecutionMode[]).map((m) => {
                    const locked = isRealBackend && m === "SIM_RUN";
                    return (
                      <button
                        key={m}
                        className={`rm-seg-btn ${execMode === m ? "active" : ""}`}
                        style={{ flex: 1, opacity: locked ? 0.35 : 1 }}
                        disabled={locked}
                        onClick={() => !locked && setExecMode(m)}
                      >
                        {m === "SIM_RUN" ? "Sim" : m === "REAL_DRY_RUN" ? "Dry" : m === "REAL_STEP" ? "Step" : "Auto"}
                      </button>
                    );
                  })}
                </div>

                <div className="rm-grid-2">
                  <button className="rm-btn rm-mono" disabled>
                    {isRealBackend ? "REAL" : "SIM"} · {execMode}
                  </button>
                  <button className="rm-btn rm-btn-danger" onClick={() => void handleCardAction("cancel", activeCard).catch(e => setCompanionMsg(String(e)))}>
                    {activeCard.fields.some(f => f.name === "graph_id") ? "拒绝提案" : "中止任务"}
                  </button>
                </div>
              </>
            ) : (
              <div style={{ textAlign: "center", padding: "22px 8px", color: "var(--muted)" }}>
                <CheckCircle2 size={28} style={{ marginBottom: 8, opacity: 0.6 }} />
                <div>当前暂无待审批任务卡。</div>
                <div style={{ fontSize: 11.5, marginTop: 4 }}>
                  在桌面端或手机语音下达抓放任务后，审批卡会实时镜像到这里并震动提醒。
                </div>
                <button
                  className="rm-btn rm-btn-primary"
                  style={{ marginTop: 12 }}
                  onClick={() => {
                    void sendVoiceText("抓取蓝色杯子放到托盘，轻一点");
                  }}
                >
                  生成测试审批卡
                </button>
              </div>
            )}
          </section>
        )}

        {/* TAB 2.5: RL Live Training & 4090 D VRAM Monitor */}
        {(tab === "rl" || tab === "companion") && (!connected || !snapshot) && (
          <section className="rm-card">
            <strong>{tab === "rl" ? "训练状态未知" : "示教和遥操作暂不可用"}</strong>
            <span>请检查工作站连接，恢复后将自动更新。</span>
            <button className="rm-btn" onClick={() => setTab("pair")}>检查配对设置</button>
          </section>
        )}
        {tab === "rl" && connected && snapshot && <RLMonitorPanel client={client} snapshot={snapshot} onHaptic={vibrate} />}

        {/* TAB 3: Arm-Side Companion (Deadman + Calib + MCAP/RL Annotation + 6D Teleop) */}
        {tab === "companion" && connected && snapshot && (
          <>
            {isRealBackend ? <section className="rm-card">
              <div className="rm-card-head"><strong>本机确认</strong><span>手机仅提交提案</span></div>
              <button className="rm-btn" disabled={!connected}
                onClick={() => void client.robotCommand("safe_home").catch(e => setCompanionMsg(String(e)))}>
                <Home size={14}/>申请归位</button>
            </section> : <section className="rm-card">
              <div className="rm-card-head">
                <span className="rm-card-title">
                  <ShieldCheck size={14} />
                  失联 / 锁屏 &gt;300ms 安全武装
                </span>
                <span className={`rm-pill rm-mono ${armed ? "ok" : ""}`}>
                  {armed ? `ARMED · ${rttMs}ms` : "STANDBY"}
                </span>
              </div>
              <div style={{ fontSize: 12, color: "var(--text-2)" }}>
                开启后每 140 ms 发送心跳；若手机息屏、切后台或 Wi-Fi 断联超过 300 ms，网关立刻触发 L0 重力保位急停。
              </div>
              <div className="rm-grid-2">
                <button
                  className={`rm-btn ${armed ? "rm-btn-danger" : "rm-btn-ok"}`}
                  onClick={() => {
                    vibrate(30);
                    setArmed((v) => !v);
                  }}
                >
                  {armed ? "解除武装 (Standby)" : "开启武装 (Arm 300ms)"}
                </button>
                <button className="rm-btn" onClick={() => void client.robotCommand("safe_home")}>
                  <Home size={13} />
                  安全归位
                </button>
              </div>
            </section>}

            {/* Stage B1: FREE_TEACH Gravity Drag Teaching & 1:1 Replay */}
            <section className="rm-card">
              <div className="rm-card-head">
                <span className="rm-card-title">
                  <Hand size={14} />
                  零刚度重力拖拽示教 (FREE_TEACH)
                </span>
                <span className={`rm-pill rm-mono ${snapshot?.free_teach?.active ? "ok" : ""}`}>
                  {snapshot?.free_teach?.active
                    ? `${snapshot.free_teach.frames_recorded} 帧 · ${snapshot.free_teach.duration_s.toFixed(1)}s`
                    : "待机"}
                </span>
              </div>
              <div className="rm-grid-2">
                {!snapshot?.free_teach?.active ? (
                  <button
                    className="rm-btn rm-btn-primary"
                    onClick={async () => {
                      vibrate(25);
                      try {
                        await client.startFreeTeach("mobile_kinesthetic_demo", 20);
                        setCompanionMsg("已开启 L0 零刚度重力拖拽示教，可直接牵引 B601-RS。");
                      } catch (err) {
                        setCompanionMsg(err instanceof Error ? err.message : String(err));
                      }
                    }}
                  >
                    <Hand size={13} />
                    {isRealBackend ? "申请拖拽示教" : "开始拖拽示教"}
                  </button>
                ) : (
                  <button
                    className="rm-btn rm-btn-danger"
                    onClick={async () => {
                      vibrate([30, 30]);
                      try {
                        const r = await client.stopFreeTeach();
                        setCompanionMsg(
                          r.ok
                            ? `拖拽示教已保存 (${r.episode?.episode_id}, ${r.episode?.frame_count ?? 0} 帧)`
                            : "拖拽示教已结束"
                        );
                      } catch (err) {
                        setCompanionMsg(`保存拖拽示教失败: ${String(err)}`);
                      }
                    }}
                  >
                    <Square size={12} />
                    保存并结束
                  </button>
                )}
                {snapshot?.free_teach?.active ? (
                  <button
                    className="rm-btn"
                    onClick={async () => {
                      vibrate(15);
                      try {
                        const r = await client.markTeachWaypoint(`wp_${(snapshot.free_teach?.waypoint_count ?? 0) + 1}`);
                        setCompanionMsg(`已打点关键帧 #${r.waypoint_count}`);
                      } catch (err) {
                        setCompanionMsg(`打点失败: ${String(err)}`);
                      }
                    }}
                  >
                    <Flag size={13} />
                    打点关键帧 ({snapshot.free_teach.waypoint_count})
                  </button>
                ) : (
                  <button
                    className="rm-btn rm-btn-ok"
                    onClick={async () => {
                      vibrate(20);
                      try {
                        const r = await client.replayTeachEpisode({
                          episode_id: snapshot?.free_teach?.last_episode_id || undefined,
                          execution_mode: isRealBackend && execMode !== "REAL_DRY_RUN" ? "REAL_AUTO" : execMode,
                        });
                        setCompanionMsg(
                          r.ok
                            ? `1:1 复现完成 (${r.episode_id}, ${r.waypoints_replayed} 点)`
                            : "暂无可复现示范"
                        );
                      } catch (err) {
                        setCompanionMsg(err instanceof Error ? err.message : String(err));
                      }
                    }}
                  >
                    <Play size={13} />
                    {isRealBackend ? "提交回放提案" : "1:1 轨迹复现"}
                  </button>
                )}
              </div>
            </section>

            {/* LeRobot / MCAP Recording & RL Reward Annotation */}
            <section className="rm-card">
              <div className="rm-card-head">
                <span className="rm-card-title">
                  <Disc size={14} />
                  臂旁数采录包 & RL 奖励标注
                </span>
                <span className={`rm-pill rm-mono ${recording ? "danger" : ""}`}>
                  {recording ? "REC ON" : `标注 ${comp?.annotation_count ?? 0}`}
                </span>
              </div>
              <button
                className={`rm-btn ${recording ? "rm-btn-danger" : "rm-btn-primary"}`}
                onClick={async () => {
                  vibrate(25);
                  try {
                    if (recording) {
                      const r = await client.stopMcap();
                      setCompanionMsg(`已停止录包: ${r.file_id}`);
                    } else {
                      const r = await client.startMcap("mobile_companion");
                      setCompanionMsg(`开始录包: ${r.file_id}`);
                    }
                  } catch (err) {
                    setCompanionMsg(`录包操作失败: ${String(err)}`);
                  }
                }}
              >
                <Radio size={14} />
                {recording ? "停止 MCAP 录包" : "开始 Canonical MCAP 录包"}
              </button>
              <div className="rm-grid-3">
                <button
                  className="rm-btn rm-btn-ok"
                  onClick={async () => {
                    vibrate(20);
                    try {
                      await client.mobileAnnotate({ outcome: "success", tags: ["mobile_rl"] });
                      setCompanionMsg("已标记本回合: 成功 (Reward +1)");
                    } catch (err) {
                      setCompanionMsg(`标注失败: ${String(err)}`);
                    }
                  }}
                >
                  <ThumbsUp size={13} />
                  成功
                </button>
                <button
                  className="rm-btn rm-btn-danger"
                  onClick={async () => {
                    vibrate(20);
                    try {
                      await client.mobileAnnotate({ outcome: "failure", tags: ["mobile_rl"] });
                      setCompanionMsg("已标记本回合: 失败 (Reward 0)");
                    } catch (err) {
                      setCompanionMsg(`标注失败: ${String(err)}`);
                    }
                  }}
                >
                  <ThumbsDown size={13} />
                  失败
                </button>
                <button
                  className="rm-btn rm-btn-warn"
                  onClick={async () => {
                    vibrate(20);
                    try {
                      await client.mobileAnnotate({ outcome: "intervention", tags: ["hil_serl"] });
                      setCompanionMsg("已记录人工接管干预片段");
                    } catch (err) {
                      setCompanionMsg(`标注失败: ${String(err)}`);
                    }
                  }}
                >
                  <Zap size={13} />
                  干预
                </button>
              </div>
            </section>

            {/* One-Hand Calibration Sample & 6D Relative Pose Teleop Hook */}
            <section className="rm-card">
              <div className="rm-card-head">
                <span className="rm-card-title">
                  <Wrench size={14} />
                  单手标定采集 & 6D 相对位姿微调
                </span>
                <span className="rm-pill rm-mono">
                  {calibCamId} 样本 {comp?.calib_sample_counts_by_cam?.[calibCamId] ?? comp?.calib_sample_count ?? 0}
                </span>
              </div>
              <div className="rm-grid-2">
                <button
                  className={`rm-btn ${calibMode === "eye_in_hand" ? "rm-btn-primary" : ""}`}
                  style={{ fontSize: 11.5, padding: "6px 8px" }}
                  onClick={() => {
                    setCalibMode("eye_in_hand");
                    setCalibCamId("wrist_rgbd");
                  }}
                >
                  眼在手上 (EIH)
                </button>
                <button
                  className={`rm-btn ${calibMode === "eye_to_hand" ? "rm-btn-primary" : ""}`}
                  style={{ fontSize: 11.5, padding: "6px 8px" }}
                  onClick={() => {
                    setCalibMode("eye_to_hand");
                    if (calibCamId === "wrist_rgbd") setCalibCamId("front_rgb");
                  }}
                >
                  眼在手外 (ETH)
                </button>
              </div>
              {calibMode === "eye_to_hand" && (
                <div className="rm-grid-2">
                  {(["front_rgb", "side_rgb"] as const).map((cid) => (
                    <button
                      key={cid}
                      className={`rm-btn rm-mono ${calibCamId === cid ? "rm-btn-primary" : ""}`}
                      style={{ fontSize: 11, padding: "5px 6px" }}
                      onClick={() => setCalibCamId(cid)}
                    >
                      {cid === "front_rgb" ? "Front (front_rgb)" : "Side (side_rgb)"}
                    </button>
                  ))}
                </div>
              )}
              <div className="rm-voice-input-row">
                <input
                  className="rm-input"
                  value={calibLabel}
                  onChange={(e) => setCalibLabel(e.target.value)}
                  placeholder="标定位姿标签"
                />
                <button
                  className="rm-btn rm-btn-primary"
                  onClick={async () => {
                    vibrate(25);
                    try {
                      const r = await client.mobileCaptureCalib(
                        calibLabel || (calibMode === "eye_to_hand" ? "eth_pose" : "eih_pose"),
                        calibCamId,
                        calibMode
                      );
                      const det = Boolean(r.marker_detected ?? r.sample?.marker_detected);
                      const cnt = r.companion.calib_sample_counts_by_cam?.[calibCamId] ?? r.companion.calib_sample_count;
                      setCompanionMsg(
                        `已采集 ${calibCamId} #${cnt} · ${det ? "ArUco 检出 ✓" : "未检测到 ArUco 板"}`
                      );
                    } catch (err) {
                      setCompanionMsg(`采集失败: ${String(err)}`);
                    }
                  }}
                >
                  采集
                </button>
              </div>

              <div style={{ fontSize: 11, color: "var(--muted)", marginTop: 2 }}>
                {isRealBackend ? "6D 位姿提案 · 松手后提交一次微调" : "6D 相对位姿遥操 · 请先开启武装"}
              </div>
              <Teleop6DPad proposeOnly={isRealBackend} armed={connected && !estop && (armed || isRealBackend)} onDelta={handleTeleopDelta} />
              <div className="rm-grid-3">
                {[
                  { label: "X +1cm", d: [0.01, 0, 0] as [number, number, number] },
                  { label: "X -1cm", d: [-0.01, 0, 0] as [number, number, number] },
                  { label: "Z +1cm", d: [0, 0, 0.01] as [number, number, number] },
                  { label: "Y +1cm", d: [0, 0.01, 0] as [number, number, number] },
                  { label: "Y -1cm", d: [0, -0.01, 0] as [number, number, number] },
                  { label: "Z -1cm", d: [0, 0, -0.01] as [number, number, number] },
                ].map((b) => (
                  <button
                    key={b.label}
                    className="rm-btn rm-mono"
                    style={{ fontSize: 11.5, padding: "7px 4px" }}
                    disabled={!connected || estop || (!isRealBackend && !armed)}
                    onClick={async () => {
                      vibrate(15);
                      try {
                        await client.mobileTeleop6D({
                          client_id: clientIdRef.current,
                          delta_xyz_m: b.d,
                          execution_mode: isRealBackend ? "REAL_AUTO" : execMode,
                        });
                        setCompanionMsg(`6D 微调已执行: ${b.label}`);
                      } catch (err) {
                        setCompanionMsg(String(err));
                      }
                    }}
                  >
                    {b.label}
                  </button>
                ))}
              </div>
              {snapshot?.skill_workspace?.progress?.task==="handover" &&
                <div role="status">{String(snapshot.skill_workspace.progress.message || "")}</div>}
              {companionMsg && (
                <div className="rm-log-item rm-mono" style={{ fontSize: 11.5 }}>
                  {companionMsg}
                </div>
              )}
            </section>
          </>
        )}

        {/* TAB 4: LAN QR Pairing & Preferences */}
        {tab === "pair" && (
          <section className="rm-card">
            <div className="rm-card-head">
              <span className="rm-card-title">
                <Link2 size={14} />
                局域网扫码配对与终端配置
              </span>
              <span className={`rm-pill ${connected ? "ok" : "danger"}`}>{connected ? "已连接" : "离线"}</span>
            </div>

            <div className="rm-grid-2" style={{ marginBottom: 4 }}>
              <button
                className="rm-btn rm-btn-primary"
                onClick={() => {
                  vibrate(20);
                  setQrOpen(true);
                }}
              >
                <QrCode size={14} />
                相机扫码直连
              </button>
              <button
                className="rm-btn"
                disabled={discovering}
                onClick={() => {
                  vibrate(15);
                  void discoverLanGateway();
                }}
              >
                <Radar size={14} />
                {discovering ? "探测中..." : "局域网自动发现"}
              </button>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <label style={{ fontSize: 11, color: "var(--muted)" }}>局域网网关地址（原生 App 默认直连）</label>
              <div className="rm-voice-input-row">
                <input
                  className="rm-input rm-mono"
                  placeholder="http://<workstation-ip>:8080"
                  value={gatewayDraft}
                  onChange={(e) => setGatewayDraft(e.target.value)}
                />
                <button
                  className="rm-btn rm-btn-primary"
                  onClick={() => {
                    const clean = gatewayDraft.trim().replace(/\/$/, "");
                    if (!clean) return;
                    const normalized = /^https?:\/\//i.test(clean) ? clean : `http://${clean}`;
                    setHubUrl(normalized);
                    setGatewayDraft(normalized);
                    window.localStorage.setItem("rebot.mobile.hubUrl", normalized);
                    setPairStatus(`已切换网关至 ${normalized}`);
                    vibrate(25);
                  }}
                >
                  连接
                </button>
              </div>
              <label style={{ fontSize: 11, color: "var(--muted)", marginTop: 4 }}>
                或粘贴扫码得到的 Pairing URI（自动填入地址与 Token）
              </label>
              <input
                className="rm-input rm-mono"
                placeholder="rebot-hub://pair?url=http://192.168.x.x:8080&token=..."
                value={pairUriInput}
                onChange={(e) => setPairUriInput(e.target.value)}
              />
              <button className="rm-btn" onClick={() => void applyPairingUri()}>
                校验并绑定 Pairing URI
              </button>
              {pairStatus && <div className="rm-log-item rm-mono">{pairStatus}</div>}
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 4 }}>
              <label style={{ fontSize: 11, color: "var(--muted)" }}>界面主题（与桌面端同源）</label>
              <div className="rm-grid-3">
                {(
                  [
                    { id: "crystal", label: "极简纯白" },
                    { id: "alabaster", label: "暖白画册" },
                    { id: "obsidian", label: "黑曜暗色" },
                  ] as Array<{ id: ThemePreset; label: string }>
                ).map((t) => (
                  <button
                    key={t.id}
                    className={`rm-btn ${theme === t.id ? "rm-btn-primary" : ""}`}
                    onClick={() => setTheme(t.id)}
                  >
                    {t.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="rm-log-item rm-mono" style={{ fontSize: 11 }}>
              <div>Client ID: {clientIdRef.current}</div>
              <div>Gateway:   {hubUrl || window.location.origin}</div>
              <div>Profile:   {snapshot?.profile_id || "—"}</div>
              <div>
                App Mode:{" "}
                {isNativeApp
                  ? `Android 原生 App v${snapshot?.app_version || "1.0"} (APK)`
                  : isStandalone
                  ? `独立桌面 App v${snapshot?.app_version || "1.0"}`
                  : `手机浏览器 v${snapshot?.app_version || "1.0"}`}
              </div>
              <div>LAN Auth:  {snapshot?.security?.auth_enforced ? "Bearer Token 已启用 (E-STOP 免鉴权)" : "开放局域网模式"}</div>
            </div>

            {!isNativeApp && (
              <div
                style={{
                  display: "flex",
                  flexDirection: "column",
                  gap: 8,
                  marginTop: 6,
                  padding: 10,
                  borderRadius: 10,
                  background: "var(--bg-well)",
                  border: "1px solid var(--border)",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                  <span style={{ fontSize: 12.5, fontWeight: 600, display: "inline-flex", alignItems: "center", gap: 6 }}>
                    <Smartphone size={14} />
                    安装手机桌面原生 App（推荐）
                  </span>
                </div>
                <a
                  href={`${streamBase}/downloads/ReBot-Mobile.apk`}
                  download="ReBot-Mobile.apk"
                  className="rm-btn rm-btn-primary"
                  style={{ textDecoration: "none", justifyContent: "center" }}
                >
                  <Download size={14} />
                  下载安装 Android 原生 App (.apk)
                </a>
                <div style={{ fontSize: 11, color: "var(--muted)", lineHeight: 1.5 }}>
                  下载后直接点击安装即可在手机桌面生成 <strong>ReBot Mobile</strong> 原生独立图标（无浏览器地址栏，支持局域网直连、麦克风与震动）。
                  {installPrompt && (
                    <button
                      className="rm-btn"
                      style={{ marginTop: 6, width: "100%" }}
                      onClick={async () => {
                        await installPrompt.prompt();
                        setInstallPrompt(null);
                      }}
                    >
                      或尝试 PWA 安装
                    </button>
                  )}
                </div>
              </div>
            )}
          </section>
        )}
      </main>

      {/* Bottom Ergonomic Tab Bar */}
      <nav className="rm-tabbar">
        <button className={`rm-tab-btn ${tab === "mirror" ? "active" : ""}`} onClick={() => setTab("mirror")}>
          <Mic size={18} />
          <span>监控语音</span>
        </button>
        <button className={`rm-tab-btn ${tab === "approve" ? "active" : ""}`} onClick={() => setTab("approve")}>
          <ShieldCheck size={17} />
          <span>右滑审批</span>
          {activeCard && <span className="rm-tab-badge" />}
        </button>
        <button className={`rm-tab-btn ${tab === "rl" ? "active" : ""}`} onClick={() => setTab("rl")}>
          <Brain size={17} />
          <span>RL 监控</span>
        </button>
        <button className={`rm-tab-btn ${tab === "companion" ? "active" : ""}`} onClick={() => setTab("companion")}>
          <Compass size={17} />
          <span>臂旁伴侣</span>
        </button>
        <button className={`rm-tab-btn ${tab === "pair" ? "active" : ""}`} onClick={() => setTab("pair")}>
          <Link2 size={18} />
          <span>配对设置</span>
        </button>
      </nav>

      <QRScannerModal
        open={qrOpen}
        onClose={() => setQrOpen(false)}
        onDetected={handleQrDetected}
      />
    </div>
  );
};
