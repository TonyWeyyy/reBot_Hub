import React, { useEffect, useRef, useState } from "react";
import {
  AlertOctagon,
  GripHorizontal,
  Maximize2,
  Minimize2,
  Minus,
  Pause,
  Play,
  SlidersHorizontal,
  Square,
  X,
} from "lucide-react";
import type { PalmFollowV14Status, ReBotClient } from "@rebot/protocol-sdk";

interface PalmTrackingWindowProps {
  client: ReBotClient;
  palm: PalmFollowV14Status;
  backend?: string;
  minimized: boolean;
  onMinimizedChange: (v: boolean) => void;
  onClose: () => Promise<unknown> | void;
  onSwitchReal?: () => Promise<unknown> | void;
  onEstop: () => Promise<unknown> | void;
  onStateChange?: (next: PalmFollowV14Status) => void;
  runSafe: (label: string, fn: () => Promise<unknown>) => Promise<unknown>;
}

const SPEED_OPTIONS: Array<{ level: "low" | "medium" | "high" | "full"; label: string }> = [
  { level: "low", label: "低速" },
  { level: "medium", label: "中速" },
  { level: "high", label: "高速" },
  { level: "full", label: "全速" },
];
const GRIPPER_SPEED_OPTIONS: Array<{ level: "slow" | "medium" | "fast"; label: string; title: string }> = [
  { level: "slow", label: "慢 90°/s", title: "慢速防抖 (90°/s)" },
  { level: "medium", label: "中 180°/s", title: "默认均衡 (180°/s)" },
  { level: "fast", label: "快 280°/s", title: "快速响应 (280°/s，受反馈超前<=22°保护)" },
];

export const PalmTrackingWindow: React.FC<PalmTrackingWindowProps> = ({
  client,
  palm,
  backend,
  minimized,
  onMinimizedChange,
  onClose,
  onSwitchReal,
  onEstop,
  onStateChange,
  runSafe,
}) => {
  const [maximized, setMaximized] = useState(false);
  const [pos, setPos] = useState<{ x: number; y: number }>(() => {
    const w = typeof window !== "undefined" ? window.innerWidth : 1280;
    const h = typeof window !== "undefined" ? window.innerHeight : 800;
    return {
      x: Math.max(24, Math.round((w - 860) / 2)),
      y: Math.max(54, Math.round((h - 620) / 2)),
    };
  });
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 860, h: 610 });
  const [distanceDraft, setDistanceDraft] = useState<number>(palm.distance_m || 0.35);
  const [streamKey, setStreamKey] = useState<number>(() => Date.now());
  const dragRef = useRef<{ dx: number; dy: number } | null>(null);
  const resizeRef = useRef<{ sx: number; sy: number; sw: number; sh: number } | null>(null);
  const prevActiveRef = useRef(false);

  useEffect(() => {
    if (palm.active && !prevActiveRef.current) {
      setStreamKey(Date.now());
      setDistanceDraft(palm.distance_m || 0.35);
    }
    prevActiveRef.current = palm.active;
  }, [palm.active, palm.distance_m]);

  useEffect(() => {
    const onMove = (e: PointerEvent) => {
      if (dragRef.current) {
        const nx = Math.max(8, Math.min(window.innerWidth - 260, e.clientX - dragRef.current.dx));
        const ny = Math.max(44, Math.min(window.innerHeight - 100, e.clientY - dragRef.current.dy));
        setPos({ x: nx, y: ny });
      } else if (resizeRef.current) {
        const nw = Math.max(560, Math.min(window.innerWidth - pos.x - 12, resizeRef.current.sw + (e.clientX - resizeRef.current.sx)));
        const nh = Math.max(400, Math.min(window.innerHeight - pos.y - 12, resizeRef.current.sh + (e.clientY - resizeRef.current.sy)));
        setSize({ w: nw, h: nh });
      }
    };
    const onUp = () => {
      dragRef.current = null;
      resizeRef.current = null;
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
    };
  }, [pos.x, pos.y]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && palm.active && !minimized) {
        e.preventDefault();
        void onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [palm.active, minimized, onClose]);

  if (!palm.active) return null;

  const streamUrl = `${client.baseUrl}/stream/palm_dedicated?_s=${streamKey}`;
  const modeLabel = palm.virtual_preview ? "3D 预演" : `${(palm.mode_tag || "REAL").toUpperCase()} 伺服`;
  const gripperOn = palm.enable_gripper !== false;

  const toggleFollow = () => {
    void runSafe(palm.following ? "暂停跟随" : "开始追踪", async () => {
      const res = await client.togglePalmFollowV14(!palm.following);
      if (res?.palm_follow && onStateChange) onStateChange(res.palm_follow);
    });
  };

  if (minimized) {
    return (
      <div className="rb-palm-pill-dock" role="region" aria-label="手掌追踪悬浮状态条">
        <span className={`rb-palm-dot ${palm.following ? "is-on" : "is-wait"}`} />
        <strong style={{ fontSize: 12 }}>手掌追踪</strong>
        <span className="rb-pill rb-mono" style={{ fontSize: 10.5 }}>
          {palm.following ? "追踪中" : "待命"} · {palm.fsm_mode}
        </span>
        <span className="rb-muted rb-mono" style={{ fontSize: 10.5 }}>
          {palm.vision_fps ?? 0} FPS
        </span>
        <button type="button" className="rb-mini-btn" onClick={toggleFollow}>
          {palm.following ? <Pause size={11} /> : <Play size={11} />}
          {palm.following ? "暂停" : "开始"}
        </button>
        <button type="button" className="rb-mini-btn active" onClick={() => onMinimizedChange(false)}>
          展开窗口
        </button>
        <button
          type="button"
          className="rb-mini-btn"
          style={{ color: "var(--danger)" }}
          onClick={() => void onClose()}
          title="停止手掌追踪并归还相机"
        >
          <X size={12} />
        </button>
      </div>
    );
  }

  const winStyle: React.CSSProperties = maximized
    ? { left: 16, top: 48, width: "calc(100vw - 32px)", height: "calc(100vh - 64px)" }
    : { left: pos.x, top: pos.y, width: size.w, height: size.h };

  return (
    <div
      className="rb-palm-window"
      style={winStyle}
      role="dialog"
      aria-label="手掌视觉追踪独立窗口"
    >
      <div
        className="rb-palm-window-head"
        onPointerDown={(e) => {
          if (maximized || (e.target as HTMLElement).closest("button")) return;
          dragRef.current = { dx: e.clientX - pos.x, dy: e.clientY - pos.y };
        }}
      >
        <div className="rb-palm-window-title">
          <GripHorizontal size={14} className="rb-muted" />
          <span className={`rb-palm-dot ${palm.following ? "is-on" : "is-wait"}`} />
          <strong>手掌视觉追踪 · 独立窗口 (v14)</strong>
          <span className={`rb-pill rb-mono ${palm.virtual_preview ? "rb-pill-warn" : "rb-pill-ok"}`}>
            {modeLabel}
          </span>
          <span className="rb-pill rb-mono">{palm.fsm_mode}</span>
          {palm.camera_resolution && (
            <span className="rb-pill rb-mono">{palm.camera_resolution}</span>
          )}
        </div>
        <div className="rb-palm-window-actions">
          <button
            type="button"
            className="rb-icon-btn"
            title="最小化为底部状态胶囊（保持后台追踪）"
            onClick={() => onMinimizedChange(true)}
          >
            <Minus size={14} />
          </button>
          <button
            type="button"
            className="rb-icon-btn"
            title={maximized ? "还原窗口" : "最大化窗口"}
            onClick={() => setMaximized((v) => !v)}
          >
            {maximized ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
          </button>
          <button
            type="button"
            className="rb-icon-btn rb-palm-close-btn"
            title="停止追踪、悬停保位并归还相机 (Esc)"
            onClick={() => void onClose()}
          >
            <X size={14} />
          </button>
        </div>
      </div>

      <div className="rb-palm-window-stage">
        <img
          src={streamUrl}
          alt="Dedicated Palm Tracking Stream"
          className="rb-palm-window-img"
          draggable={false}
        />
        <div className="rb-palm-stage-badge rb-mono">
          {palm.visible
            ? `已锁定手掌 · 深度 ${palm.target_depth_m.toFixed(2)}m · 误差 ${(palm.error_norm_m * 100).toFixed(1)}cm`
            : "等待手掌进入画面"}
        </div>
      </div>

      <div className="rb-palm-window-foot">
        <div className="rb-palm-ctrl-row">
          <button
            type="button"
            className={`rb-btn ${!palm.following ? "rb-btn-primary" : ""}`}
            onClick={toggleFollow}
          >
            {palm.following ? <Pause size={13} /> : <Play size={13} />}
            {palm.following ? "暂停追踪 (Space / G)" : "开始追踪 (Space / G)"}
          </button>

          <div className="rb-seg" role="group" aria-label="追踪速度档位">
            {SPEED_OPTIONS.map((opt) => (
              <button
                key={opt.level}
                type="button"
                className={palm.speed_level === opt.level ? "active" : ""}
                onClick={() =>
                  void runSafe("切换追踪速度", async () => {
                    const res = await client.setPalmSpeed(opt.level);
                    if (res?.palm_follow && onStateChange) onStateChange(res.palm_follow);
                  })
                }
              >
                {opt.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            className={`rb-btn ${gripperOn ? "rb-btn-primary" : ""}`}
            onClick={() =>
              void runSafe("切换夹爪捏合", async () => {
                const res = await client.setPalmOptions({ enable_gripper: !gripperOn });
                if (res?.palm_follow && onStateChange) onStateChange(res.palm_follow);
              })
            }
          >
            <SlidersHorizontal size={12} />
            捏合夹爪: {gripperOn ? "ON" : "OFF"}
          </button>

          <div className="rb-seg" role="group" aria-label="夹爪开合速度档位">
            {GRIPPER_SPEED_OPTIONS.map((opt) => (
              <button
                key={opt.level}
                type="button"
                title={opt.title}
                className={(palm.gripper_speed_level || "medium") === opt.level ? "active" : ""}
                onClick={() =>
                  void runSafe("切换夹爪速度", async () => {
                    const res = await client.setPalmOptions({ gripper_speed_level: opt.level });
                    if (res?.palm_follow && onStateChange) onStateChange(res.palm_follow);
                  })
                }
              >
                {opt.label}
              </button>
            ))}
          </div>

          <label className="rb-palm-dist-ctrl rb-mono">
            <span>距离 {distanceDraft.toFixed(2)}m</span>
            <input
              type="range"
              min={0.15}
              max={0.58}
              step={0.01}
              value={distanceDraft}
              onChange={(e) => setDistanceDraft(parseFloat(e.target.value))}
              onPointerUp={() =>
                void runSafe("调整跟随距离", async () => {
                  const res = await client.setPalmOptions({ distance_m: distanceDraft });
                  if (res?.palm_follow && onStateChange) onStateChange(res.palm_follow);
                })
              }
            />
          </label>

          <div style={{ flex: 1 }} />

          {palm.virtual_preview && backend === "real" && onSwitchReal && (
            <button type="button" className="rb-btn rb-btn-primary" onClick={() => void onSwitchReal()}>
              切至真机跟随
            </button>
          )}
          <button type="button" className="rb-btn rb-btn-danger" onClick={() => void onEstop()}>
            <AlertOctagon size={13} />
            急停
          </button>
          <button type="button" className="rb-btn" onClick={() => void onClose()}>
            <Square size={12} />
            停止并关闭
          </button>
        </div>

        <div className="rb-palm-telem-row rb-mono rb-muted">
          <span>识别 {palm.vision_fps ?? 0} FPS</span>
          <span>彩色 {palm.color_fps ?? 0} / 深度 {palm.depth_fps ?? 0} FPS</span>
          <span>伺服 {palm.servo_hz ?? 0} Hz</span>
          <span>推理 {palm.det_avg_ms ?? 0} ms</span>
          <span>延迟 {palm.obs_age_ms_avg ?? 0} ms</span>
          <span>夹爪 {palm.gripper_deg.toFixed(1)}° {palm.pinch_frozen ? "[移动冻结]" : "[随动]"}</span>
          <span>峰值速 {palm.joint_speed_max.toFixed(2)} rad/s</span>
          <span>拍数 {palm.frames_processed}/{palm.servo_ticks}</span>
          {palm.last_error && <span className="rb-text-danger">错误: {palm.last_error}</span>}
        </div>
      </div>

      {!maximized && (
        <div
          className="rb-palm-resize-handle"
          onPointerDown={(e) => {
            e.preventDefault();
            e.stopPropagation();
            resizeRef.current = { sx: e.clientX, sy: e.clientY, sw: size.w, sh: size.h };
          }}
        />
      )}
    </div>
  );
};
