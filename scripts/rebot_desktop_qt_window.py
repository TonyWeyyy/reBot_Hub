#!/usr/bin/env python3
"""Native High-Refresh-Rate Frameless Desktop Shell for ReBot Hub (Qt6 QQuickWindow + Chromium WebEngine).

Key Architecture:
- Antigravity-style unified 40px frameless single-topbar chrome (`Qt.FramelessWindowHint`):
  - Native QML window controls (`—`, `□/❐`, `×`) pinned permanently top-right (always visible & clickable
    even during splash/loading, automatically matching Crystal / Alabaster / Obsidian themes).
  - Native QML topbar drag zones (`startSystemMove()` + smooth fallback manual drag + double-click maximize)
    synchronized pixel-accurately with React's open topbar regions so Chromium never swallows drag events on X11.
  - 8-direction native OS resize handles (`startSystemResize`) cleanly yielding top-right priority to window controls.
- Hardware GLX VSync (`QSG_RHI_BACKEND=opengl`, `swapInterval=1`) + dynamic OS monitor refresh-rate pacing
  (`QWindow.screenChanged` + `QScreen.refreshRateChanged`, verified ~200 FPS on 200 Hz DP-0, 0% idle spin).
- Drop-proof instant teardown (<0.4 s), redundant F12/Pause E-Stop, F11 fullscreen, and Ctrl+R reload.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any


class _DesktopSessionLogger:
    """Zero-dependency logger for .envs/desktop writing into `<hub_root>/hub_log/<session>/desktop_qt.log`."""

    _DEDUP_WINDOW_S = 60.0
    _MAX_FILE_BYTES = 20 * 1024 * 1024
    _BACKUP_COUNT = 3

    def __init__(self, hub_root: Path, *, backend: str, profile: str) -> None:
        import re as _re
        self._lock = threading.Lock()
        self._dedup: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._secret_pats = (
            (_re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-~+/=]{8,}"), r"\1***REDACTED***"),
            (_re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"), "sk-***REDACTED***"),
            (_re.compile(r"(?i)\b(api[_-]?key|token|secret|password|x-rebot-token|x-rebot-approval)\s*([=:])\s*([^\s&;,\"'}\]]{4,})"), r"\1\2***REDACTED***"),
        )
        env_s = os.environ.get("REBOT_LOG_SESSION_DIR", "").strip()
        if env_s:
            self.session_dir = Path(env_s).expanduser().resolve()
            self.session_dir.mkdir(parents=True, exist_ok=True)
        else:
            log_root = (hub_root / "hub_log").resolve()
            log_root.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.session_dir = log_root / f"{ts}_desktop_{backend}"
            self.session_dir.mkdir(parents=True, exist_ok=True)
            try:
                (self.session_dir / ".rebot_managed").write_text("managed_by=rebot_hub\n", encoding="utf-8")
            except OSError:
                pass
            latest = log_root / "latest"
            tmp = log_root / f".latest.tmp.{os.getpid()}"
            try:
                if tmp.exists() or tmp.is_symlink():
                    tmp.unlink()
                tmp.symlink_to(self.session_dir.name)
                os.replace(tmp, latest)
            except OSError:
                pass
            os.environ["REBOT_LOG_SESSION_DIR"] = str(self.session_dir)
        self.qt_log_path = self.session_dir / "desktop_qt.log"
        self.err_log_path = self.session_dir / "errors.log"
        self.events_path = self.session_dir / "events.jsonl"
        self.qt_log_path.touch(exist_ok=True)
        self.err_log_path.touch(exist_ok=True)
        self.events_path.touch(exist_ok=True)
        self.log("INFO", "desktop_init", f"Qt6 desktop session attached (profile={profile}, backend={backend})")

    def _redact(self, text: str) -> str:
        out = str(text)
        for pat, repl in self._secret_pats:
            out = pat.sub(repl, out)
        return out[:1200]

    def _append_locked(self, target: Path, line: str) -> None:
        import fcntl as _fcntl
        lock_path = target.parent / f".{target.name}.lock"
        blob = line.encode("utf-8", errors="replace")
        with lock_path.open("a+b") as lfh:
            try:
                _fcntl.flock(lfh.fileno(), _fcntl.LOCK_EX)
            except OSError:
                pass
            try:
                if target.is_file() and target.stat().st_size + len(blob) > self._MAX_FILE_BYTES:
                    for idx in range(self._BACKUP_COUNT, 0, -1):
                        src = target if idx == 1 else target.with_name(f"{target.name}.{idx - 1}")
                        dst = target.with_name(f"{target.name}.{idx}")
                        if src.exists():
                            try:
                                os.replace(src, dst)
                            except OSError:
                                pass
                with target.open("ab") as fh:
                    fh.write(blob)
                    fh.flush()
            finally:
                try:
                    _fcntl.flock(lfh.fileno(), _fcntl.LOCK_UN)
                except OSError:
                    pass

    def log(self, level: str, event: str, message: str, data: dict[str, Any] | None = None) -> None:
        lvl = (level or "INFO").strip().upper()
        if lvl == "WARN":
            lvl = "WARNING"
        safe_msg = self._redact(message)
        now_mono = time.monotonic()
        now_dt = datetime.now()
        ts_str = now_dt.strftime("%Y-%m-%d %H:%M:%S") + f".{now_dt.microsecond // 1000:03d}"
        repeat_count = 1
        first_iso = now_dt.isoformat(timespec="milliseconds")
        with self._lock:
            if lvl in ("WARNING", "ERROR", "CRITICAL"):
                sig = (lvl, event, safe_msg[:160])
                entry = self._dedup.get(sig)
                if entry and (now_mono - entry["last_mono"]) < self._DEDUP_WINDOW_S:
                    entry["count"] += 1
                    entry["last_mono"] = now_mono
                    entry["last_iso"] = first_iso
                    # Emit compact rollup on powers of 10 or every 20 repeats
                    if entry["count"] not in (2, 5, 10, 20, 50, 100) and entry["count"] % 100 != 0:
                        return
                    repeat_count = entry["count"]
                    first_iso = entry["first_iso"]
                else:
                    if len(self._dedup) > 128:
                        self._dedup.clear()
                    self._dedup[sig] = {"first_iso": first_iso, "last_iso": first_iso, "last_mono": now_mono, "count": 1}

            suffix = f" (repeat={repeat_count}, first={first_iso})" if repeat_count > 1 else ""
            line = f"{ts_str} | {lvl:<7s} | pid={os.getpid()} | desktop_qt | [{event}] {safe_msg}{suffix}\n"
            rec: dict[str, Any] = {
                "ts": round(time.time(), 4),
                "iso": now_dt.isoformat(timespec="milliseconds"),
                "monotonic_ns": time.monotonic_ns(),
                "pid": os.getpid(),
                "thread": threading.current_thread().name,
                "level": lvl,
                "subsystem": "desktop_qt",
                "event": event,
                "summary": safe_msg + suffix,
                "log_session_id": self.session_dir.name,
            }
            payload = dict(data) if data else {}
            if repeat_count > 1:
                payload.update({"repeat_count": repeat_count, "first_iso": first_iso})
            if payload:
                rec["data"] = payload
            ev_line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
            try:
                self._append_locked(self.qt_log_path, line)
                if lvl in ("WARNING", "ERROR", "CRITICAL"):
                    self._append_locked(self.err_log_path, line)
                self._append_locked(self.events_path, ev_line)
            except OSError:
                pass

REQUIRED_CHROMIUM_FLAGS = (
    "--use-gl=angle",
    "--use-angle=gl",
    "--ignore-gpu-blocklist",
    "--enable-gpu-rasterization",
    "--enable-smooth-scrolling",
    "--disable-gpu-vsync",
    "--disable-frame-rate-limit",
)

SPLASH_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  body { margin:0; height:100vh; display:flex; flex-direction:column; align-items:center; justify-content:center;
         background:#ffffff;
         color:#18181b; font-family:"Inter","PingFang SC",-apple-system,sans-serif; }
  .ring { width:34px; height:34px; border:2.5px solid #e4e4e7; border-top-color:#18181b; border-radius:50%;
          animation:spin 0.8s linear infinite; margin-bottom:14px; }
  @keyframes spin { to { transform:rotate(360deg); } }
  h2 { margin:0 0 5px 0; font-size:15px; font-weight:640; color:#18181b; letter-spacing:-0.02em; }
  p { margin:0; font-size:12px; color:#71757c; }
</style>
</head>
<body>
  <div class="ring"></div>
  <h2>ReBot Hub</h2>
  <p>正在连接实时安全核与高刷视图...</p>
</body>
</html>"""


def clamp_display_hz(hz: float | int | None) -> float:
    """Clamp OS monitor refresh rate into a safe physical display range [30.0, 360.0] Hz."""
    try:
        val = float(hz if hz is not None else 60.0)
    except (TypeError, ValueError):
        return 60.0
    if val != val or val < 30.0:  # NaN or invalid
        return 60.0
    return max(30.0, min(360.0, val))


def configure_gpu_high_hz_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Configure Qt Quick OpenGL VSync and unlocked Chromium BeginFrame BEFORE importing PyQt6."""
    target = os.environ if env is None else env
    target.setdefault("QSG_RHI_BACKEND", "opengl")
    target.setdefault("__GL_SYNC_TO_VBLANK", "1")
    existing = target.get("QTWEBENGINE_CHROMIUM_FLAGS", "").strip()
    merged = existing.split() if existing else []
    for flag in REQUIRED_CHROMIUM_FLAGS:
        if flag not in merged:
            merged.append(flag)
    target["QTWEBENGINE_CHROMIUM_FLAGS"] = " ".join(merged)
    return target


def build_dynamic_hz_pacer_js(initial_hz: float) -> str:
    """Return JS injected at DocumentCreation for dynamic OS refresh-rate rAF pacing & frameless chrome sync."""
    hz = clamp_display_hz(initial_hz)
    return f"""
(() => {{
  if (window.__REBOT_HZ_PACER_INSTALLED__) return;
  window.__REBOT_HZ_PACER_INSTALLED__ = true;
  window.__REBOT_DISPLAY_HZ__ = {hz:.3f};
  window.__REBOT_DESKTOP_ENGINE__ = "qt6-chromium-high-hz";
  window.__REBOT_QT_WEBENGINE__ = true;
  window.__REBOT_FRAMELESS__ = true;
  // Qt6 WebEngine does not bind media.mojom.SpeechRecognizer; invoking it kills the Chromium renderer (reason 123).
  try {{
    Object.defineProperty(window, "SpeechRecognition", {{ value: undefined, writable: true, configurable: true }});
    Object.defineProperty(window, "webkitSpeechRecognition", {{ value: undefined, writable: true, configurable: true }});
  }} catch (_) {{}}
  window.__REBOT_NATIVE_WIN_CONTROLS__ = true;
  window.__REBOT_WIN_MAXIMIZED__ = false;
  window.__rebotWinCmd = (cmd) => {{
    try {{ console.debug("__REBOT_WIN__:" + String(cmd)); }} catch (_) {{}}
  }};
  window.__rebotSetDragZones = (brandEnd, centerStart, centerEnd) => {{
    try {{
      console.debug(
        "__REBOT_DRAG__:" +
        Math.round(Number(brandEnd) || 82) + "," +
        Math.round(Number(centerStart) || 280) + "," +
        Math.round(Number(centerEnd) || 960)
      );
    }} catch (_) {{}}
  }};
  window.__rebotSetTheme = (theme) => {{
    try {{ console.debug("__REBOT_THEME__:" + String(theme || "crystal")); }} catch (_) {{}}
  }};

  const origRAF = window.requestAnimationFrame.bind(window);
  const origCancel = window.cancelAnimationFrame.bind(window);
  let nextId = 1;
  let pending = new Map();
  let activeRaf = 0;
  let lastFire = 0;
  let pulseFlip = 0;
  let pulseEl = null;

  function ensurePulseEl() {{
    if (pulseEl) return pulseEl;
    const host = document.body || document.documentElement;
    if (!host) return null;
    pulseEl = document.createElement("div");
    pulseEl.setAttribute("aria-hidden", "true");
    pulseEl.style.cssText =
      "position:fixed;top:0;left:0;width:1px;height:1px;pointer-events:none;opacity:0.004;will-change:transform;z-index:-1;";
    host.appendChild(pulseEl);
    return pulseEl;
  }}

  function pump(now) {{
    activeRaf = 0;
    if (pending.size === 0) return;
    const targetHz = Math.max(30, Math.min(360, Number(window.__REBOT_DISPLAY_HZ__) || 60));
    const interval = 1000.0 / targetHz;
    if (now - lastFire + 0.15 >= interval) {{
      lastFire = now;
      const batch = Array.from(pending.entries());
      pending.clear();
      for (const [, cb] of batch) {{
        try {{ cb(now); }} catch (e) {{ console.error(e); }}
      }}
    }} else {{
      // Keep Chromium BackToBackBeginFrame awake ONLY while an animation or smooth scroll is active (0% CPU when idle)
      const p = ensurePulseEl();
      if (p) {{
        pulseFlip ^= 1;
        p.style.transform = pulseFlip ? "translateZ(0) translateX(0.1px)" : "translateZ(0)";
      }}
    }}
    if (pending.size > 0 && !activeRaf) {{
      activeRaf = origRAF(pump);
    }}
  }}

  window.requestAnimationFrame = (cb) => {{
    const id = nextId++;
    pending.set(id, cb);
    if (!activeRaf) activeRaf = origRAF(pump);
    return id;
  }};

  window.cancelAnimationFrame = (id) => {{
    pending.delete(id);
    if (pending.size === 0 && activeRaf) {{
      origCancel(activeRaf);
      activeRaf = 0;
    }}
  }};

  window.__rebotSetDisplayHz = (newHz) => {{
    const clamped = Math.max(30, Math.min(360, Number(newHz) || 60));
    window.__REBOT_DISPLAY_HZ__ = clamped;
    window.dispatchEvent(new CustomEvent("rebot:display-hz", {{ detail: {{ hz: clamped }} }}));
  }};

  window.__rebotSetWinState = (maximized) => {{
    window.__REBOT_WIN_MAXIMIZED__ = Boolean(maximized);
    window.dispatchEvent(new CustomEvent("rebot:win-state", {{ detail: {{ maximized: Boolean(maximized) }} }}));
  }};
}})();
"""


QML_WINDOW = """
import QtQuick
import QtQuick.Window
import QtWebEngine

Window {
    id: win
    objectName: "mainWindow"
    title: "ReBot Hub"
    width: 1500
    height: 920
    minimumWidth: 1024
    minimumHeight: 680
    visible: true
    color: win.chromeBg
    flags: Qt.Window | Qt.FramelessWindowHint

    property bool isMaximizedOrFull: win.visibility === Window.Maximized || win.visibility === Window.FullScreen
    property string themePreset: "crystal"
    property bool pageReady: false
    property real brandDragEnd: 86
    property real centerDragStart: 280
    property real centerDragEnd: 940

    // Theme-matched colors synced live with Antigravity Light / Alabaster / Obsidian presets
    property color chromeBg: themePreset === "obsidian" ? "#09090b" : (themePreset === "alabaster" ? "#ece7dd" : "#f7f7f8")
    property color iconColor: themePreset === "obsidian" ? "#a1a1aa" : (themePreset === "alabaster" ? "#574e44" : "#5f6368")
    property color iconHoverColor: themePreset === "obsidian" ? "#f4f4f8" : "#18181b"
    property color btnHoverBg: themePreset === "obsidian" ? "#1e2028" : (themePreset === "alabaster" ? "#e2dbd0" : "#e8e8ec")
    property color dividerColor: themePreset === "obsidian" ? "#26ffffff" : "#14000000"
    property color frameBorderColor: themePreset === "obsidian" ? "#30ffffff" : "#1c000000"

    function toggleMaximize() {
        if (win.visibility === Window.Maximized || win.visibility === Window.FullScreen) {
            win.showNormal()
        } else {
            win.showMaximized()
        }
    }

    function pushWinState() {
        var m = (win.visibility === Window.Maximized || win.visibility === Window.FullScreen)
        wv.runJavaScript("window.__rebotSetWinState && window.__rebotSetWinState(" + (m ? "true" : "false") + ");")
    }

    onVisibilityChanged: pushWinState()

    onClosing: function(close) {
        wv.stop()
        wv.loadHtml("", "about:blank")
        if (bridge) bridge.beginClose()
    }

    Connections {
        target: bridge
        function onStartupMessage(content) {
            win.pageReady = false
            wv.loadHtml(content, "about:blank")
        }
        function onNavigateRequested(uri) {
            wv.url = uri
        }
        function onEvalJsRequested(code) {
            wv.runJavaScript(code)
        }
    }

    Shortcut {
        sequences: ["F12", "Pause"]
        onActivated: if (bridge) bridge.triggerEstop()
    }
    Shortcut {
        sequence: "F11"
        onActivated: {
            if (win.visibility === Window.FullScreen) {
                win.showNormal()
            } else {
                win.showFullScreen()
            }
        }
    }
    Shortcut {
        sequence: "Ctrl+R"
        onActivated: bridge.retryStartup()
    }

    WebEngineView {
        id: wv
        objectName: "webView"
        anchors.fill: parent
        backgroundColor: win.chromeBg
        settings.javascriptEnabled: true
        settings.localStorageEnabled: true
        settings.webGLEnabled: true
        settings.accelerated2dCanvasEnabled: true
        settings.playbackRequiresUserGesture: false
        settings.screenCaptureEnabled: true

        Component.onCompleted: {
            if (wv.profile) {
                wv.profile.httpCacheType = WebEngineProfile.NoCache
            }
            if (bridge) {
                wv.userScripts.collection = [
                    {
                        name: "rebot_dynamic_hz_pacer",
                        injectionPoint: WebEngineScript.DocumentCreation,
                        worldId: WebEngineScript.MainWorld,
                        runOnSubFrames: true,
                        sourceCode: bridge.pacerScript()
                    }
                ]
                wv.loadHtml(bridge.splashHtml(), "about:blank")
            }
        }

        onUrlChanged: if (String(url) === "about:blank#retry" && bridge) bridge.retryStartup()
        onLoadingChanged: function(loadRequest) {
            if (bridge && loadRequest.status === WebEngineView.LoadFailedStatus && String(loadRequest.url).indexOf("http") === 0) {
                win.pageReady = false
                wv.loadHtml(bridge.splashHtml(), "about:blank")
                bridge.retryStartup()
            }
            if (loadRequest.status === WebEngineView.LoadSucceededStatus && bridge) {
                win.pageReady = String(loadRequest.url).indexOf("http") === 0
                bridge.syncDisplayHz()
                win.pushWinState()
            }
        }

        property int renderCrashCount: 0
        property double lastRenderCrashMs: 0

        onRenderProcessTerminated: function(terminationStatus, exitCode) {
            console.warn("[ReBot Qt6] WebEngine renderer terminated: status=" + terminationStatus + " exitCode=" + exitCode)
            if (bridge) bridge.logWebEvent("ERROR", "render_process_terminated", "WebEngine renderer terminated: status=" + terminationStatus + " exitCode=" + exitCode)
            var now = Date.now()
            if (now - lastRenderCrashMs > 30000) {
                renderCrashCount = 0
            }
            lastRenderCrashMs = now
            renderCrashCount += 1
            if (renderCrashCount <= 3) {
                reloadAfterCrashTimer.restart()
            }
        }

        Timer {
            id: reloadAfterCrashTimer
            interval: 250
            repeat: false
            onTriggered: wv.reloadAndBypassCache()
        }

        onJavaScriptConsoleMessage: function(level, message, lineNumber, sourceID) {
            if (!message) return
            if (message.startsWith("__REBOT_WIN__:")) {
                var cmd = message.slice(14)
                if (cmd === "move") {
                    win.startSystemMove()
                } else if (cmd === "minimize") {
                    win.showMinimized()
                } else if (cmd === "toggle_maximize") {
                    win.toggleMaximize()
                } else if (cmd === "close") {
                    win.close()
                }
            } else if (message.startsWith("__REBOT_DRAG__:")) {
                var parts = message.slice(15).split(",")
                if (parts.length === 3) {
                    var bEnd = Number(parts[0])
                    var cStart = Number(parts[1])
                    var cEnd = Number(parts[2])
                    if (isFinite(bEnd) && bEnd > 20) win.brandDragEnd = bEnd
                    if (isFinite(cStart) && isFinite(cEnd) && cEnd > cStart + 24) {
                        win.centerDragStart = cStart
                        win.centerDragEnd = cEnd
                    }
                }
            } else if (message.startsWith("__REBOT_THEME__:")) {
                var t = message.slice(16).trim()
                if (t === "crystal" || t === "alabaster" || t === "obsidian") {
                    win.themePreset = t
                }
            } else if (bridge && level >= 1) {
                var lvlName = level >= 2 ? "ERROR" : "WARNING"
                bridge.logWebEvent(lvlName, "js_console", message + " (" + (sourceID || "inline") + ":" + lineNumber + ")")
            }
        }

        onPermissionRequested: function(permission) {
            permission.grant()
        }
    }

    // ── Native QML Window Drag Zones (Guaranteed X11 Drag + Double-Click Maximize) ──
    // 1. Splash drag bar (covers full top 40px left of window buttons before React app loads)
    MouseArea {
        id: splashDragArea
        visible: !win.pageReady
        x: 6
        y: 4
        width: Math.max(0, win.width - 134)
        height: 36
        z: 75
        property real pressX: 0
        property real pressY: 0
        property bool manualDrag: false
        onPressed: function(mouse) {
            if (mouse.button !== Qt.LeftButton) return
            if (!win.startSystemMove()) {
                pressX = mouse.x; pressY = mouse.y; manualDrag = true
            }
        }
        onPositionChanged: function(mouse) {
            if (manualDrag && (mouse.buttons & Qt.LeftButton)) {
                win.x += mouse.x - pressX
                win.y += mouse.y - pressY
            }
        }
        onReleased: manualDrag = false
        onDoubleClicked: win.toggleMaximize()
    }

    // 2. Left Brand Logo Drag Zone (drag "✦ ReBot" to move window)
    MouseArea {
        id: brandDragArea
        visible: win.pageReady
        x: 6
        y: 4
        width: Math.max(40, win.brandDragEnd - 6)
        height: 35
        z: 75
        property real pressX: 0
        property real pressY: 0
        property bool manualDrag: false
        onPressed: function(mouse) {
            if (mouse.button !== Qt.LeftButton) return
            if (!win.startSystemMove()) {
                pressX = mouse.x; pressY = mouse.y; manualDrag = true
            }
        }
        onPositionChanged: function(mouse) {
            if (manualDrag && (mouse.buttons & Qt.LeftButton)) {
                if (win.isMaximizedOrFull) win.showNormal()
                win.x += mouse.x - pressX
                win.y += mouse.y - pressY
            }
        }
        onReleased: manualDrag = false
        onDoubleClicked: win.toggleMaximize()
    }

    // 3. Center Open Topbar Drag Zone (entire span between mode pills and right action buttons)
    MouseArea {
        id: centerDragArea
        visible: win.pageReady && (win.centerDragEnd - win.centerDragStart > 24)
        x: win.centerDragStart
        y: 4
        width: Math.max(0, Math.min(win.centerDragEnd, win.width - 132) - win.centerDragStart)
        height: 35
        z: 75
        property real pressX: 0
        property real pressY: 0
        property bool manualDrag: false
        onPressed: function(mouse) {
            if (mouse.button !== Qt.LeftButton) return
            if (!win.startSystemMove()) {
                pressX = mouse.x; pressY = mouse.y; manualDrag = true
            }
        }
        onPositionChanged: function(mouse) {
            if (manualDrag && (mouse.buttons & Qt.LeftButton)) {
                if (win.isMaximizedOrFull) win.showNormal()
                win.x += mouse.x - pressX
                win.y += mouse.y - pressY
            }
        }
        onReleased: manualDrag = false
        onDoubleClicked: win.toggleMaximize()
    }

    // ── Native QML Minimalist Window Controls (Always Visible Top-Right inside 40px Bar) ──
    Rectangle {
        id: winControlsBg
        anchors.top: parent.top
        anchors.right: parent.right
        width: winControlsRow.width
        height: 39
        color: win.chromeBg
        z: 89
    }
    Row {
        id: winControlsRow
        objectName: "winControlsRow"
        anchors.top: parent.top
        anchors.right: parent.right
        height: 39
        z: 90

        // Subtle hairline divider matching Antigravity topbar
        Rectangle {
            width: 1
            height: 14
            anchors.verticalCenter: parent.verticalCenter
            color: win.dividerColor
        }

        Item { width: 4; height: 39 }

        // Minimize Button (—)
        Rectangle {
            id: minBtn
            objectName: "minBtn"
            width: 40
            height: 39
            color: minMa.containsMouse ? win.btnHoverBg : "transparent"
            Rectangle {
                width: 11
                height: 1.4
                radius: 0.7
                anchors.centerIn: parent
                color: minMa.containsMouse ? win.iconHoverColor : win.iconColor
            }
            MouseArea {
                id: minMa
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: win.showMinimized()
            }
        }

        // Maximize / Restore Button (□ / ❐)
        Rectangle {
            id: maxBtn
            objectName: "maxBtn"
            width: 40
            height: 39
            color: maxMa.containsMouse ? win.btnHoverBg : "transparent"

            // Single crisp square when normal
            Rectangle {
                visible: !win.isMaximizedOrFull
                width: 10
                height: 10
                radius: 1.5
                anchors.centerIn: parent
                color: "transparent"
                border.width: 1.4
                border.color: maxMa.containsMouse ? win.iconHoverColor : win.iconColor
            }
            // Twin overlapping squares when maximized
            Item {
                visible: win.isMaximizedOrFull
                width: 11
                height: 11
                anchors.centerIn: parent
                Rectangle {
                    x: 2.5; y: 0
                    width: 8.5; height: 8.5; radius: 1.2
                    color: "transparent"
                    border.width: 1.3
                    border.color: maxMa.containsMouse ? win.iconHoverColor : win.iconColor
                }
                Rectangle {
                    x: 0; y: 2.5
                    width: 8.5; height: 8.5; radius: 1.2
                    color: maxMa.containsMouse ? win.btnHoverBg : win.chromeBg
                    border.width: 1.3
                    border.color: maxMa.containsMouse ? win.iconHoverColor : win.iconColor
                }
            }
            MouseArea {
                id: maxMa
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: win.toggleMaximize()
            }
        }

        // Close Button (×)
        Rectangle {
            id: closeBtn
            objectName: "closeBtn"
            width: 42
            height: 39
            color: closeMa.containsMouse ? "#e11d48" : "transparent"
            Item {
                width: 11
                height: 11
                anchors.centerIn: parent
                Rectangle {
                    width: 13
                    height: 1.4
                    radius: 0.7
                    anchors.centerIn: parent
                    rotation: 45
                    antialiasing: true
                    color: closeMa.containsMouse ? "#ffffff" : win.iconColor
                }
                Rectangle {
                    width: 13
                    height: 1.4
                    radius: 0.7
                    anchors.centerIn: parent
                    rotation: -45
                    antialiasing: true
                    color: closeMa.containsMouse ? "#ffffff" : win.iconColor
                }
            }
            MouseArea {
                id: closeMa
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: win.close()
            }
        }
    }

    // Hairline subtle window frame border when not maximized
    Rectangle {
        anchors.fill: parent
        color: "transparent"
        border.width: win.isMaximizedOrFull ? 0 : 1
        border.color: win.frameBorderColor
        z: 95
    }

    // 8-direction native OS resize handles (yielding top-right 128px cleanly to window buttons)
    MouseArea {
        visible: !win.isMaximizedOrFull
        z: 80
        anchors { top: parent.top; left: parent.left; right: parent.right; leftMargin: 8; rightMargin: 128 }
        height: 4
        cursorShape: Qt.SizeVerCursor
        onPressed: win.startSystemResize(Qt.TopEdge)
    }
    MouseArea {
        visible: !win.isMaximizedOrFull
        z: 80
        anchors { bottom: parent.bottom; left: parent.left; right: parent.right; leftMargin: 8; rightMargin: 8 }
        height: 5
        cursorShape: Qt.SizeVerCursor
        onPressed: win.startSystemResize(Qt.BottomEdge)
    }
    MouseArea {
        visible: !win.isMaximizedOrFull
        z: 80
        anchors { left: parent.left; top: parent.top; bottom: parent.bottom; topMargin: 8; bottomMargin: 8 }
        width: 5
        cursorShape: Qt.SizeHorCursor
        onPressed: win.startSystemResize(Qt.LeftEdge)
    }
    MouseArea {
        visible: !win.isMaximizedOrFull
        z: 80
        anchors { right: parent.right; top: parent.top; bottom: parent.bottom; topMargin: 42; bottomMargin: 8 }
        width: 5
        cursorShape: Qt.SizeHorCursor
        onPressed: win.startSystemResize(Qt.RightEdge)
    }
    MouseArea {
        visible: !win.isMaximizedOrFull
        z: 81
        anchors { top: parent.top; left: parent.left }
        width: 8; height: 8
        cursorShape: Qt.SizeFDiagCursor
        onPressed: win.startSystemResize(Qt.TopEdge | Qt.LeftEdge)
    }
    MouseArea {
        visible: !win.isMaximizedOrFull
        z: 81
        anchors { bottom: parent.bottom; left: parent.left }
        width: 10; height: 10
        cursorShape: Qt.SizeBDiagCursor
        onPressed: win.startSystemResize(Qt.BottomEdge | Qt.LeftEdge)
    }
    MouseArea {
        visible: !win.isMaximizedOrFull
        z: 81
        anchors { bottom: parent.bottom; right: parent.right }
        width: 10; height: 10
        cursorShape: Qt.SizeFDiagCursor
        onPressed: win.startSystemResize(Qt.BottomEdge | Qt.RightEdge)
    }
}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="ReBot Hub High-Refresh-Rate Frameless Desktop App (Qt6 WebEngine)")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--profile", help="Override the default profile in configs/hub.yaml")
    parser.add_argument("--backend", default="mujoco", choices=["mock", "mujoco", "real"])
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--real-sensors", action="store_true")
    parser.add_argument("--attach-only", action="store_true", help="Attach to an already-running gateway without spawning")
    args = parser.parse_args()

    configure_gpu_high_hz_env()

    from PyQt6.QtCore import QObject, QTimer, pyqtSignal, pyqtSlot
    from PyQt6.QtGui import QGuiApplication, QIcon, QSurfaceFormat
    from PyQt6.QtQml import QQmlApplicationEngine
    from PyQt6.QtWebEngineQuick import QtWebEngineQuick

    class DesktopBridge(QObject):
        """Bridges QML window lifecycle, dynamic OS refresh-rate tracking, and drop-proof backend teardown."""

        navigateRequested = pyqtSignal(str)
        startupMessage = pyqtSignal(str)
        evalJsRequested = pyqtSignal(str)

        def __init__(
            self,
            *,
            url: str,
            initial_hz: float,
            managed_backend_proc: subprocess.Popen[bytes] | None = None,
            session_logger: _DesktopSessionLogger | None = None,
        ) -> None:
            super().__init__()
            self.url = url.rstrip("/")
            self._hz = clamp_display_hz(initial_hz)
            self._pacer_code = build_dynamic_hz_pacer_js(self._hz)
            self._backend_proc = managed_backend_proc
            self._retry = threading.Event()
            self._startup_lock = threading.Lock()
            self._logger = session_logger
            self._closing = False
            self._win: Any = None
            self._bound_screen: Any = None

        @pyqtSlot(str, str, str)
        def logWebEvent(self, level: str, event: str, message: str) -> None:
            if self._logger is not None:
                self._logger.log(level, event, message)

        @pyqtSlot(result=str)
        def pacerScript(self) -> str:
            return self._pacer_code

        @pyqtSlot(result=str)
        def splashHtml(self) -> str:
            return SPLASH_HTML

        @pyqtSlot()
        def syncDisplayHz(self) -> None:
            if not self._closing:
                self.evalJsRequested.emit(
                    f"window.__rebotSetDisplayHz && window.__rebotSetDisplayHz({self._hz:.3f});"
                )

        def attach(self, win: Any) -> None:
            self._win = win
            # Track live OS monitor refresh rate dynamically (handles monitor drag & display setting switches)
            if hasattr(win, "screenChanged"):
                win.screenChanged.connect(self._on_screen_changed)
            if hasattr(win, "screen") and win.screen() is not None:
                self._bind_screen(win.screen())

            from desktop_startup import monitor_backend
            threading.Thread(target=self._wait_and_load_url, daemon=True).start()
            threading.Thread(target=monitor_backend, args=(self,), daemon=True).start()

        def _bind_screen(self, screen: Any) -> None:
            if self._bound_screen is screen:
                return
            if self._bound_screen is not None and hasattr(self._bound_screen, "refreshRateChanged"):
                try:
                    self._bound_screen.refreshRateChanged.disconnect(self._on_refresh_rate_changed)
                except Exception:
                    pass
            self._bound_screen = screen
            if hasattr(screen, "refreshRateChanged"):
                screen.refreshRateChanged.connect(self._on_refresh_rate_changed)
            if hasattr(screen, "refreshRate"):
                self._on_refresh_rate_changed(float(screen.refreshRate()))

        def _on_screen_changed(self, screen: Any) -> None:
            if screen is not None:
                self._bind_screen(screen)

        def _on_refresh_rate_changed(self, new_hz: float) -> None:
            hz = clamp_display_hz(new_hz)
            self._hz = hz
            self._pacer_code = build_dynamic_hz_pacer_js(hz)
            self.syncDisplayHz()

        @pyqtSlot()
        def retryStartup(self) -> None:
            self._retry.set()
            threading.Thread(target=self._wait_and_load_url, daemon=True).start()

        def _wait_and_load_url(self) -> None:
            from desktop_startup import wait_ready
            if self._startup_lock.acquire(False):
                try:
                    wait_ready(self, args.backend, args.profile, self.startupMessage.emit, self.navigateRequested.emit)
                finally:
                    self._startup_lock.release()

        @pyqtSlot()
        def triggerEstop(self) -> None:
            def _post() -> None:
                try:
                    req = urllib.request.Request(f"{self.url}/api/robot/estop", method="POST")
                    urllib.request.urlopen(req, timeout=1.0).read()
                except Exception:
                    pass

            threading.Thread(target=_post, daemon=True).start()

        @pyqtSlot()
        def beginClose(self) -> None:
            if self._closing:
                return
            self._closing = True
            if self._win is not None:
                try:
                    self._win.hide()
                except Exception:
                    pass
            proc = self._backend_proc
            if proc is not None and proc.poll() is None:
                try:
                    proc.send_signal(signal.SIGTERM)
                except Exception:
                    pass

    # Enable physical GLX VSync on Qt Quick scene graph window
    fmt = QSurfaceFormat.defaultFormat()
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)
    QtWebEngineQuick.initialize()

    app = QGuiApplication(sys.argv)
    app.setApplicationName("ReBot Hub")
    app.setDesktopFileName("rebot-hub-studio")

    hub_root = Path(__file__).resolve().parent.parent
    dlog = _DesktopSessionLogger(hub_root, backend=args.backend, profile=args.profile or "hub default")
    icons_dir = hub_root / "apps" / "desktop-tauri" / "icons"
    icon_path = icons_dir / "rebot-hub-256.png"
    if not icon_path.is_file():
        icon_path = icons_dir / "rebot-hub.svg"
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))

    url = f"http://127.0.0.1:{args.port}" if args.url == "http://127.0.0.1:8080" else args.url

    backend_proc: subprocess.Popen[bytes] | None = None
    if not args.attach_only:
        from desktop_startup import reserve_startup
        # Keep this descriptor alive until process teardown has completed.
        launch_guard = reserve_startup(args.port)
        if launch_guard is not None:
            use_real_sensors = bool(args.real_sensors or args.backend == "real")
            rebot_bin = hub_root / ".envs" / "hub" / "bin" / "rebot"
            cmd = [
                str(rebot_bin),
                "up",
                *(["--profile", args.profile] if args.profile else []),
                "--backend",
                args.backend,
                "--port",
                str(args.port),
                "--real-sensors" if use_real_sensors else "--mock-sensors",
            ]
            dlog.log("INFO", "spawn_backend", f"Spawning backend gateway: {' '.join(cmd)}")
            backend_proc = subprocess.Popen(cmd, cwd=str(hub_root), start_new_session=True)

    primary = app.primaryScreen()
    initial_hz = clamp_display_hz(primary.refreshRate() if primary is not None else 60.0)
    dlog.log("INFO", "display_ready", f"Screen={primary.name() if primary else 'unknown'} @ {initial_hz:.1f} Hz, url={url}")
    print(
        f"[ReBot Desktop] Qt6 Frameless GPU High-Hz shell active · Screen={primary.name() if primary else 'unknown'} @ {initial_hz:.1f} Hz · Logs={dlog.session_dir}",
        flush=True,
    )

    bridge = DesktopBridge(url=url, initial_hz=initial_hz, managed_backend_proc=backend_proc, session_logger=dlog)
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.loadData(QML_WINDOW.encode("utf-8"))

    roots = engine.rootObjects()
    if not roots:
        sys.exit(1)
    win = roots[0]
    bridge.attach(win)

    exit_requested = False

    def _sig_exit(*_a: object) -> None:
        nonlocal exit_requested
        exit_requested = True

    signal.signal(signal.SIGINT, _sig_exit)
    signal.signal(signal.SIGTERM, _sig_exit)

    # Periodic signal-safe pump so Python catches SIGINT/SIGTERM cleanly inside Qt event loop
    def _poll_sig() -> None:
        if exit_requested:
            sig_pump.stop()
            bridge.beginClose()
            app.quit()

    sig_pump = QTimer()
    sig_pump.start(80)
    sig_pump.timeout.connect(_poll_sig)

    def _wait_port_free(port: int, timeout_s: float = 4.0) -> None:
        import socket as _sock

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM) as s:
                s.setsockopt(_sock.SOL_SOCKET, _sock.SO_REUSEADDR, 1)
                try:
                    s.bind(("127.0.0.1", int(port)))
                    return
                except OSError:
                    time.sleep(0.1)

    try:
        app.exec()
    finally:
        # 1. Destroy QML/WebEngine scene FIRST so Chromium QtWebEngineProcess releases GPU VRAM & WebSockets immediately
        try:
            bridge.beginClose()
        except Exception:
            pass
        try:
            win = None
            engine.clearComponentCache()
            del engine
            app.processEvents()
        except Exception:
            pass

        # 2. Gracefully wait for backend drop-proof safe-home, then sweep its ENTIRE process group (zero orphans)
        if backend_proc is not None:
            pgid: int | None = None
            try:
                pgid = os.getpgid(backend_proc.pid)
            except Exception:
                pgid = backend_proc.pid

            wait_budget = 16.0 if args.backend == "real" else 6.0
            if backend_proc.poll() is None:
                try:
                    backend_proc.wait(timeout=wait_budget)
                except Exception:
                    try:
                        if pgid is not None:
                            os.killpg(pgid, signal.SIGKILL)
                        else:
                            backend_proc.kill()
                        backend_proc.wait(timeout=2.0)
                    except Exception:
                        pass
            # Sweep any stray grandchild in the backend process group (e.g. RT subprocess / audio / workers)
            if pgid is not None:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except Exception:
                    pass
            _wait_port_free(args.port, timeout_s=4.0)
            # IPC owners unlink their own resources. Other workstations may still be live.
        backend_rc = backend_proc.returncode if backend_proc is not None else None
        if backend_rc not in (None, 0):
            dlog.log(
                "WARNING",
                "desktop_exit_abnormal",
                f"Backend exited with non-zero code {backend_rc}",
                data={"backend_returncode": backend_rc},
            )
        else:
            dlog.log(
                "INFO",
                "desktop_teardown_complete",
                "Desktop shell and backend teardown finished cleanly",
                data={"backend_returncode": backend_rc},
            )


if __name__ == "__main__":
    main()
