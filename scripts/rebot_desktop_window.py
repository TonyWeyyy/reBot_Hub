#!/usr/bin/env python3
"""Native Linux standalone Desktop Application window for ReBot Hub Studio.

Uses Ubuntu's native GTK 3 + WebKit2GTK 4.0 (the same native WebKitGTK engine used by Tauri 2 on Linux):
- Standalone OS application window (zero browser address bar or browser tabs)
- Hardware-accelerated WebGL enabled for Three.js 3D Digital Twin
- Built-in dark loading splash while ReBot Hub backend boots
- Redundant F12 / Pause E-Stop hook (in addition to L0 kernel evdev)
- Drop-proof backend shutdown (SIGTERM) automatically triggered when the app window closes
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("WebKit2", "4.0")
from gi.repository import Gdk, GLib, Gtk, WebKit2  # noqa: E402

SPLASH_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  body { margin:0; height:100vh; display:flex; flex-direction:column; align-items:center; justify-content:center;
         background: radial-gradient(60% 80% at 35% 100%, rgba(56,189,248,0.22), transparent 65%),
                     radial-gradient(55% 80% at 68% 100%, rgba(139,92,246,0.18), transparent 65%),
                     #f4f7fb;
         color:#0f172a; font-family:"Plus Jakarta Sans",Inter,-apple-system,sans-serif; }
  .ring { width:44px; height:44px; border:3.5px solid #dbe4f0; border-top-color:#2563eb; border-radius:50%;
          animation:spin 0.85s linear infinite; margin-bottom:16px; }
  @keyframes spin { to { transform:rotate(360deg); } }
  h2 { margin:0 0 6px 0; font-size:18px; font-weight:700; color:#0f172a; letter-spacing:-0.02em; }
  p { margin:0; font-size:13px; color:#475569; }
</style>
</head>
<body>
  <div class="ring"></div>
  <h2>ReBot Hub Studio</h2>
  <p>正在启动 B601-RS 实时安全核、多传感守护进程与 Agent 网关...</p>
</body>
</html>"""


class ReBotDesktopWindow(Gtk.Window):
    def __init__(
        self,
        *,
        url: str,
        icon_path: Path | None = None,
        managed_backend_proc: subprocess.Popen[bytes] | None = None,
        backend: str = "real", profile: str = "",
    ) -> None:
        super().__init__(title="ReBot Hub Studio — B601-RS Embodied AI Platform")
        self.url = url.rstrip("/")
        self._backend_proc = managed_backend_proc
        self._is_fullscreen = False

        # Daylight Crystal light native Linux window chrome
        gtk_settings = Gtk.Settings.get_default()
        if gtk_settings is not None:
            gtk_settings.set_property("gtk-application-prefer-dark-theme", False)

        self.set_default_size(1500, 920)
        self.set_size_request(1024, 680)
        self.set_position(Gtk.WindowPosition.CENTER)
        if icon_path is not None and icon_path.is_file():
            try:
                self.set_icon_from_file(str(icon_path))
                Gtk.Window.set_default_icon_from_file(str(icon_path))
            except Exception:
                pass

        # Use an ephemeral WebKit2 WebContext + DOCUMENT_VIEWER cache model:
        # 100% immune to stale disk-cached UI builds and WebKit2GTK WebsiteDataManager.clear() segfaults.
        web_ctx = WebKit2.WebContext.new_ephemeral()
        web_ctx.set_cache_model(WebKit2.CacheModel.DOCUMENT_VIEWER)

        settings = WebKit2.Settings()
        settings.set_enable_javascript(True)
        settings.set_enable_webgl(True)
        settings.set_enable_accelerated_2d_canvas(True)
        settings.set_enable_html5_local_storage(True)
        settings.set_enable_developer_extras(True)
        settings.set_hardware_acceleration_policy(WebKit2.HardwareAccelerationPolicy.ALWAYS)

        self.webview = WebKit2.WebView.new_with_context(web_ctx)
        self.webview.set_settings(settings)
        self.webview.set_background_color(Gdk.RGBA(0.957, 0.969, 0.984, 1.0))
        self.webview.load_html(SPLASH_HTML, "about:blank")
        self.add(self.webview)

        self.connect("key-press-event", self._on_key_press)
        self.connect("delete-event", self._on_delete_event)
        self.connect("destroy", self._on_destroy)
        self._closing = False
        self._backend, self._profile = backend, profile
        self._retry = threading.Event()
        self._startup_lock = threading.Lock()
        self.webview.connect("load-failed", self._load_failed)
        self.webview.connect("notify::uri", lambda view, _: self._retry.set() if view.get_uri() == "about:blank#retry" else None)

        from desktop_startup import monitor_backend
        threading.Thread(target=self._wait_and_load_url, daemon=True).start()
        threading.Thread(target=monitor_backend, args=(self,), daemon=True).start()

    def _load_failed(self, view, event, uri, error):
        if self._closing or not uri.startswith("http"):
            return False
        view.load_html(SPLASH_HTML, "about:blank")
        threading.Thread(target=self._wait_and_load_url, daemon=True).start()
        return True

    def _wait_and_load_url(self) -> None:
        from desktop_startup import wait_ready
        if self._startup_lock.acquire(False):
            try:
                wait_ready(self, self._backend, self._profile,
                           lambda page: GLib.idle_add(self.webview.load_html, page, "about:blank"),
                           lambda uri: GLib.idle_add(self.webview.load_uri, uri))
            finally:
                self._startup_lock.release()

    def _trigger_estop_async(self) -> None:
        def _post() -> None:
            try:
                req = urllib.request.Request(f"{self.url}/api/robot/estop", method="POST")
                urllib.request.urlopen(req, timeout=1.0).read()
            except Exception:
                pass

        threading.Thread(target=_post, daemon=True).start()

    def _on_key_press(self, _widget: Gtk.Widget, event: Gdk.EventKey) -> bool:
        keyval = event.keyval
        state = event.state
        # Redundant window-level E-Stop on F12 / Pause
        if keyval in (Gdk.KEY_F12, Gdk.KEY_Pause):
            self._trigger_estop_async()
            return True
        if keyval == Gdk.KEY_F11:
            if self._is_fullscreen:
                self.unfullscreen()
            else:
                self.fullscreen()
            self._is_fullscreen = not self._is_fullscreen
            return True
        if (state & Gdk.ModifierType.CONTROL_MASK) and keyval in (Gdk.KEY_r, Gdk.KEY_R):
            if self._startup_lock.locked():
                self._retry.set()
            else:
                threading.Thread(target=self._wait_and_load_url, daemon=True).start()
            return True
        return False

    def _begin_close(self) -> None:
        if self._closing:
            return
        self._closing = True
        # 1. Hide native GTK window immediately (<16ms) so GNOME Shell never shows "Not Responding"
        try:
            self.hide()
        except Exception:
            pass
        # 2. Sever active MJPEG streams & WebSocket in WebKit immediately so Uvicorn drains in <100ms
        try:
            self.webview.stop_loading()
            self.webview.load_html("", "about:blank")
        except Exception:
            pass
        # 3. Signal backend SIGTERM asynchronously without blocking the GTK main loop
        proc = self._backend_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.send_signal(signal.SIGTERM)
            except Exception:
                pass

    def _on_delete_event(self, _widget: Gtk.Widget, _event: Gdk.Event) -> bool:
        self._begin_close()
        Gtk.main_quit()
        return True

    def _on_destroy(self, _widget: Gtk.Widget) -> None:
        self._begin_close()
        if Gtk.main_level() > 0:
            Gtk.main_quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="ReBot Hub Studio Native Linux Desktop App")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--profile", help="Override the default profile in configs/hub.yaml")
    parser.add_argument("--backend", default="mujoco", choices=["mock", "mujoco", "real"])
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--real-sensors", action="store_true")
    parser.add_argument("--attach-only", action="store_true", help="Attach to an already-running gateway without spawning")
    args = parser.parse_args()

    GLib.set_prgname("rebot-hub-studio")
    GLib.set_application_name("ReBot Hub Studio")

    hub_root = Path(__file__).resolve().parent.parent
    icons_dir = hub_root / "apps" / "desktop-tauri" / "icons"
    icon_path = icons_dir / "rebot-hub-256.png"
    if not icon_path.is_file():
        icon_path = icons_dir / "rebot-hub.svg"
    url = f"http://127.0.0.1:{args.port}" if args.url == "http://127.0.0.1:8080" else args.url

    backend_proc: subprocess.Popen[bytes] | None = None
    if not args.attach_only:
        from desktop_startup import reserve_startup
        # Keep this descriptor alive until process teardown has completed.
        launch_guard = reserve_startup(args.port)
        if launch_guard is not None:
            rebot_bin = hub_root / ".envs" / "hub" / "bin" / "rebot"
            cmd = [
                str(rebot_bin),
                "up",
                *(["--profile", args.profile] if args.profile else []),
                "--backend",
                args.backend,
                "--port",
                str(args.port),
                "--real-sensors" if args.real_sensors or args.backend == "real" else "--mock-sensors",
            ]
            backend_proc = subprocess.Popen(cmd, cwd=str(hub_root), start_new_session=True)

    try:
        win = ReBotDesktopWindow(url=url, icon_path=icon_path, managed_backend_proc=backend_proc, backend=args.backend, profile=args.profile)

        def _sig_exit(*_a: object) -> None:
            GLib.idle_add(win._on_destroy, win)

        signal.signal(signal.SIGINT, _sig_exit)
        signal.signal(signal.SIGTERM, _sig_exit)

        win.show_all()
        Gtk.main()
    finally:
        # Reap backend cleanly AFTER GTK window is hidden & main loop has exited (single SIGTERM, >=16s homing wait)
        if backend_proc is not None and backend_proc.poll() is None:
            try:
                backend_proc.wait(timeout=16.0)
            except Exception:
                try:
                    backend_proc.kill()
                    backend_proc.wait(timeout=1.5)
                except Exception:
                    pass


if __name__ == "__main__":
    main()
