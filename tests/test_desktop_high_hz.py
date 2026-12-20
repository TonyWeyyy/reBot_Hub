"""Tests for dynamic high-refresh-rate desktop shell & launcher resolution."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HUB_ROOT = Path(__file__).resolve().parent.parent


def _load_script_module(name: str, rel_path: str):
    path = HUB_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_clamp_display_hz_handles_physical_and_invalid_values() -> None:
    qtw = _load_script_module("rebot_desktop_qt_window", "scripts/rebot_desktop_qt_window.py")
    assert qtw.clamp_display_hz(200.0) == 200.0
    assert qtw.clamp_display_hz(144) == 144.0
    assert qtw.clamp_display_hz(60) == 60.0
    assert qtw.clamp_display_hz(240.0) == 240.0
    assert qtw.clamp_display_hz(500.0) == 360.0
    assert qtw.clamp_display_hz(0) == 60.0
    assert qtw.clamp_display_hz(-12) == 60.0
    assert qtw.clamp_display_hz(None) == 60.0
    assert qtw.clamp_display_hz(float("nan")) == 60.0


def test_configure_gpu_high_hz_env_is_idempotent() -> None:
    qtw = _load_script_module("rebot_desktop_qt_window", "scripts/rebot_desktop_qt_window.py")
    env = {"QTWEBENGINE_CHROMIUM_FLAGS": "--custom-flag --use-gl=angle"}
    qtw.configure_gpu_high_hz_env(env)
    qtw.configure_gpu_high_hz_env(env)  # second call must not duplicate flags

    assert env["QSG_RHI_BACKEND"] == "opengl"
    assert env["__GL_SYNC_TO_VBLANK"] == "1"
    tokens = env["QTWEBENGINE_CHROMIUM_FLAGS"].split()
    assert "--custom-flag" in tokens
    for flag in qtw.REQUIRED_CHROMIUM_FLAGS:
        assert tokens.count(flag) == 1


def test_dynamic_hz_pacer_js_contains_runtime_update_and_idle_guard() -> None:
    qtw = _load_script_module("rebot_desktop_qt_window", "scripts/rebot_desktop_qt_window.py")
    js = qtw.build_dynamic_hz_pacer_js(200.0)
    assert "window.__REBOT_DISPLAY_HZ__ = 200.000;" in js
    assert 'window.__REBOT_DESKTOP_ENGINE__ = "qt6-chromium-high-hz";' in js
    assert "window.__REBOT_FRAMELESS__ = true;" in js
    assert "window.__REBOT_NATIVE_WIN_CONTROLS__ = true;" in js
    assert "window.__rebotWinCmd" in js
    assert "window.__rebotSetDragZones" in js
    assert "window.__rebotSetTheme" in js
    assert "window.__rebotSetDisplayHz" in js
    assert 'CustomEvent("rebot:display-hz"' in js
    assert "if (pending.size === 0) return;" in js
    assert "Qt.FramelessWindowHint" in qtw.QML_WINDOW
    assert 'objectName: "winControlsRow"' in qtw.QML_WINDOW
    assert "win.startSystemMove()" in qtw.QML_WINDOW
    assert 'title: "ReBot Hub"' in qtw.QML_WINDOW


def test_rebot_cli_prefers_qt6_high_hz_and_supports_webkit_fallback() -> None:
    cli = _load_script_module("rebot_cli_under_test", "scripts/rebot_cli.py")
    resolved = cli._resolve_desktop_launcher(HUB_ROOT, engine="auto")
    assert resolved is not None
    kind, cmd = resolved
    if (HUB_ROOT / ".envs" / "desktop" / "bin" / "python").is_file():
        assert kind == "qt6"
        assert cmd[1].endswith("scripts/rebot_desktop_qt_window.py")
    else:
        assert kind in {"tauri", "webkit"}

    wk = cli._resolve_desktop_launcher(HUB_ROOT, engine="webkit")
    if wk is not None:
        assert wk[0] == "webkit"
        assert wk[1][1].endswith("scripts/rebot_desktop_window.py")
