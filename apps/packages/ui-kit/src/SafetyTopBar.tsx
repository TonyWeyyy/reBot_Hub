import React, { useEffect, useRef, useState } from "react";
import {
  Copy,
  HelpCircle,
  Minus,
  PanelRightClose,
  PanelRightOpen,
  Radio,
  Sparkles,
  Square,
  Thermometer,
  X,
} from "lucide-react";
import { CONTROL_MODE_NAMES, type ExecutionMode, type HubStateSnapshot } from "@rebot/protocol-sdk";

export type StudioThemePreset = "crystal" | "alabaster" | "obsidian";

interface SafetyTopBarProps {
  snapshot: HubStateSnapshot | null;
  connected: boolean;
  executionMode: ExecutionMode;
  onModeChange: (mode: ExecutionMode) => void;
  themePreset: StudioThemePreset;
  onThemeChange: (theme: StudioThemePreset) => void;
  profiles?: Array<{ profile_id: string; description: string; active: boolean }>;
  onSwitchProfile?: (id: string) => void;
  onRobotCommand?: (op: "enable" | "disable" | "safe_home" | "estop" | "clear_estop") => void;
  onToggleRecording: () => void;
  onOpenGuide?: () => void;
  sidePanelOpen?: boolean;
  sidePanelLabel?: string;
  onToggleSidePanel?: () => void;
}

type WinBridgeWindow = Window & {
  __REBOT_FRAMELESS__?: boolean;
  __REBOT_NATIVE_WIN_CONTROLS__?: boolean;
  __REBOT_WIN_MAXIMIZED__?: boolean;
  __rebotWinCmd?: (cmd: "move" | "minimize" | "toggle_maximize" | "close") => void;
  __rebotSetDragZones?: (brandEnd: number, centerStart: number, centerEnd: number) => void;
  __rebotSetTheme?: (theme: string) => void;
};

function isQtDesktopRuntime(): boolean {
  if (typeof window === "undefined") return false;
  const w = window as WinBridgeWindow;
  return Boolean(
    w.__REBOT_NATIVE_WIN_CONTROLS__ ||
      w.__REBOT_FRAMELESS__ ||
      (typeof navigator !== "undefined" && navigator.userAgent.includes("QtWebEngine"))
  );
}

const MODES: Array<{ value: ExecutionMode; label: string; tip: string }> = [
  { value: "SIM_RUN", label: "Sim", tip: "MuJoCo 仿真闭环运行 · 零真机风险，新手推荐" },
  { value: "REAL_DRY_RUN", label: "Dry-Run", tip: "影子预演模式 · 仅在 3D 数字孪生展示轨迹，不动真机" },
  { value: "REAL_STEP", label: "Step", tip: "单步确认模式 · 每步运动需人工审批，适合真机初测" },
  { value: "REAL_AUTO", label: "Auto", tip: "真机连续自动执行 · 全程受 L0 急停与 CBF-QP 护航" },
];

const THEME_SWATCHES: Array<{ id: StudioThemePreset; title: string; swatch: string }> = [
  { id: "crystal", title: "极简纯白 · Antigravity Light", swatch: "linear-gradient(135deg,#ffffff 0%,#ececef 100%)" },
  { id: "alabaster", title: "暖白画册 · Warm Alabaster", swatch: "linear-gradient(135deg,#fffdf9 0%,#e5d8c5 100%)" },
  { id: "obsidian", title: "黑曜钛金 · Obsidian Dark", swatch: "linear-gradient(135deg,#27272a 0%,#09090b 100%)" },
];

export const SafetyTopBar: React.FC<SafetyTopBarProps> = ({
  snapshot,
  connected,
  executionMode,
  onModeChange,
  themePreset,
  onThemeChange,
  onToggleRecording,
  onOpenGuide,
  sidePanelOpen = false,
  sidePanelLabel,
  onToggleSidePanel,
}) => {
  const headerRef = useRef<HTMLElement | null>(null);
  const brandRef = useRef<HTMLDivElement | null>(null);
  const leftRef = useRef<HTMLDivElement | null>(null);
  const rightRef = useRef<HTMLDivElement | null>(null);

  const [frameless, setFrameless] = useState<boolean>(() => isQtDesktopRuntime());
  const [nativeWinControls, setNativeWinControls] = useState<boolean>(() => isQtDesktopRuntime());
  const [maximized, setMaximized] = useState<boolean>(() =>
    typeof window !== "undefined" ? Boolean((window as WinBridgeWindow).__REBOT_WIN_MAXIMIZED__) : false
  );

  useEffect(() => {
    const w = window as WinBridgeWindow;
    if (isQtDesktopRuntime()) {
      setFrameless(true);
      setNativeWinControls(true);
    }
    const onWinState = (ev: Event) => {
      const detail = (ev as CustomEvent<{ maximized?: boolean }>).detail;
      setFrameless(true);
      setNativeWinControls(true);
      if (detail && typeof detail.maximized === "boolean") {
        setMaximized(detail.maximized);
      }
    };
    window.addEventListener("rebot:win-state", onWinState);
    return () => window.removeEventListener("rebot:win-state", onWinState);
  }, []);

  // Sync theme colors immediately to native Qt6 window controls & border
  useEffect(() => {
    const w = window as WinBridgeWindow;
    if (w.__rebotSetTheme) {
      w.__rebotSetTheme(themePreset);
    } else if (isQtDesktopRuntime()) {
      try {
        console.debug(`__REBOT_THEME__:${themePreset}`);
      } catch {
        /* ignore */
      }
    }
  }, [themePreset]);

  // Report exact pixel bounds of draggable header regions to Qt6 native QML drag handlers
  useEffect(() => {
    if (!isQtDesktopRuntime()) return;
    let rafId = 0;
    const syncZones = () => {
      if (rafId) cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        rafId = 0;
        const brandR = brandRef.current?.getBoundingClientRect();
        const leftR = leftRef.current?.getBoundingClientRect();
        const rightR = rightRef.current?.getBoundingClientRect();
        if (!leftR || !rightR) return;
        const brandEnd = Math.round(brandR ? brandR.right : 82);
        const centerStart = Math.round(leftR.right + 6);
        const centerEnd = Math.round(rightR.left - 6);
        const w = window as WinBridgeWindow;
        if (w.__rebotSetDragZones) {
          w.__rebotSetDragZones(brandEnd, centerStart, centerEnd);
        } else {
          try {
            console.debug(`__REBOT_DRAG__:${brandEnd},${centerStart},${centerEnd}`);
          } catch {
            /* ignore */
          }
        }
      });
    };
    syncZones();
    const ro = new ResizeObserver(syncZones);
    if (headerRef.current) ro.observe(headerRef.current);
    if (leftRef.current) ro.observe(leftRef.current);
    if (rightRef.current) ro.observe(rightRef.current);
    window.addEventListener("resize", syncZones);
    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      ro.disconnect();
      window.removeEventListener("resize", syncZones);
    };
  }, [frameless, nativeWinControls, executionMode, snapshot?.recording?.active, sidePanelOpen]);

  const winCmd = (cmd: "move" | "minimize" | "toggle_maximize" | "close") => {
    (window as WinBridgeWindow).__rebotWinCmd?.(cmd);
  };

  const safety = snapshot?.safety;
  const estop = Boolean(safety?.estop_latched);
  const m6Fault = Boolean(safety?.m6_fault_latched);
  const enabled = Boolean(safety?.motors_enabled);
  const backendName = connected ? snapshot?.backend : undefined;
  const isRealBackend = backendName === "real";
  const modeName = safety ? CONTROL_MODE_NAMES[safety.active_mode] ?? String(safety.active_mode) : "OFFLINE";
  const maxTemp = safety?.max_mos_temp_c ?? NaN;
  const recording = Boolean(snapshot?.recording?.active);
  const vram = snapshot?.vram_status;
  const vramUsedGb = Math.round((vram?.hw_used_mb || 0) / 1024);
  const vramTotalGb = Math.max(1, Math.round((vram?.total_mb || 0) / 1024));
  const vramPct = Math.min(100, Math.max(10, Math.round((vramUsedGb / vramTotalGb) * 100)));

  return (
    <header
      ref={headerRef}
      className={`rb-topbar ${frameless ? "is-frameless" : ""} ${nativeWinControls ? "has-native-controls" : ""}`}
    >
      {/* Left: Minimal Brand + Backend Identity Badge + Flat Segmented Execution Switch */}
      <div ref={leftRef} className="rb-topbar-left">
        <div ref={brandRef} className="rb-brand" title="ReBot Hub · 拖动此处可移动窗口">
          <span className="rb-brand-mark">
            <Sparkles size={11} strokeWidth={2.3} />
          </span>
          <span>ReBot</span>
        </div>

        <span
          className={`rb-backend-badge rb-mono ${isRealBackend ? "is-real" : "is-sim"}`}
          title={
            !backendName ? "等待工作站实时数据" : isRealBackend
              ? "当前运行在 48V B601-RS 真实硬件后端 (can0) · Sim 模式已锁定"
              : `当前运行在仿真后端 (${backendName}) · 零真机碰撞风险`
          }
          data-no-drag="true"
        >
          <span className={`rb-status-dot ${!backendName ? "err" : isRealBackend ? (estop || m6Fault ? "err" : "warn") : "ok"}`} />
          {!backendName ? "离线 · 未知" : isRealBackend ? "REAL · CAN0" : `SIM · ${backendName.toUpperCase()}`}
        </span>

        <span className="rb-topbar-divider" />

        <div className="rb-segmented rb-segmented-slim" role="group" aria-label="Execution Mode" data-no-drag="true">
          {MODES.map((m) => {
            const lockedOut = isRealBackend && m.value === "SIM_RUN";
            return (
              <button
                key={m.value}
                type="button"
                className={`rb-seg-btn ${executionMode === m.value ? "active" : ""}`}
                disabled={lockedOut}
                onClick={() => !lockedOut && onModeChange(m.value)}
                title={
                  lockedOut
                    ? "当前已连接 48V 真机后端，禁止选择 Sim 模式（请使用 Dry-Run / Step / Auto）"
                    : m.tip
                }
              >
                {m.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Center: Quiet Inline Telemetry Whisper (Generous Open Native Drag Area) */}
      <div className="rb-topbar-center">
        <div className="rb-telemetry-inline rb-mono">
          <span className={`rb-status-dot ${!connected || estop || m6Fault ? "err" : enabled ? "ok" : "warn"}`} />
          <span className="rb-telemetry-mode">{m6Fault && !estop ? "M6_FAULT" : modeName}</span>
          <span className="rb-cap-sep" />
          <span className={maxTemp > 75 ? "rb-text-danger" : ""} title={!vram?.total_mb ? "实时显存未知" : `电机最高 MOS 温度 · 显存 ${vramUsedGb}/${vramTotalGb}G (${vramPct}%)`}>
            <Thermometer size={11} style={{ verticalAlign: "-1.5px", marginRight: 2 }} />
            {!connected || !Number.isFinite(maxTemp) || (isRealBackend && (!enabled || !safety?.can_feedback_fresh)) ? "未知" : maxTemp.toFixed(0) + "°C"}
          </span>
        </div>
      </div>

      {/* Right: Minimalist Utilities & Antigravity Side-Panel Toggle */}
      <div ref={rightRef} className="rb-topbar-right">
        <div className="rb-theme-pills rb-theme-minimal" role="group" aria-label="Theme Preset" data-no-drag="true">
          {THEME_SWATCHES.map((sw) => (
            <button
              key={sw.id}
              type="button"
              className={`rb-theme-dot ${themePreset === sw.id ? "active" : ""}`}
              onClick={() => onThemeChange(sw.id)}
              title={sw.title}
              aria-label={sw.title}
            >
              <span className="rb-swatch" style={{ background: sw.swatch }} />
            </button>
          ))}
        </div>

        <button
          type="button"
          className={`rb-topbar-btn ${recording ? "is-danger" : ""}`}
          onClick={onToggleRecording}
          title={recording ? "停止录制 MCAP 黑盒日志" : "录制 MCAP 黑盒数据日志"}
        >
          <Radio size={13} />
          <span>{recording ? "停止" : "MCAP"}</span>
        </button>

        {onOpenGuide && (
          <button
            type="button"
            className="rb-topbar-btn"
            onClick={onOpenGuide}
            title="快速上手指南 · 模型说明与真机安全须知"
          >
            <HelpCircle size={13} />
          </button>
        )}

        {onToggleSidePanel && (
          <button
            type="button"
            className={`rb-topbar-btn ${sidePanelOpen ? "is-panel-active" : ""}`}
            onClick={onToggleSidePanel}
            title={sidePanelOpen ? `收起右侧面板 (${sidePanelLabel || ""})` : `展开右侧面板 (${sidePanelLabel || "3D 数字孪生"})`}
            aria-label="Toggle Side Panel"
          >
            {sidePanelOpen ? <PanelRightClose size={14} /> : <PanelRightOpen size={14} />}
          </button>
        )}

        {frameless && !nativeWinControls && (
          <div className="rb-win-controls" data-no-drag="true">
            <span className="rb-topbar-divider" style={{ marginRight: 2 }} />
            <button
              type="button"
              className="rb-win-btn"
              onClick={() => winCmd("minimize")}
              title="最小化窗口"
              aria-label="Minimize"
            >
              <Minus size={13} strokeWidth={1.8} />
            </button>
            <button
              type="button"
              className="rb-win-btn"
              onClick={() => winCmd("toggle_maximize")}
              title={maximized ? "还原窗口大小" : "最大化窗口"}
              aria-label={maximized ? "Restore" : "Maximize"}
            >
              {maximized ? <Copy size={11} strokeWidth={1.8} /> : <Square size={11} strokeWidth={1.8} />}
            </button>
            <button
              type="button"
              className="rb-win-btn is-close"
              onClick={() => winCmd("close")}
              title="关闭 ReBot Hub"
              aria-label="Close"
            >
              <X size={13.5} strokeWidth={1.8} />
            </button>
          </div>
        )}
      </div>
    </header>
  );
};
