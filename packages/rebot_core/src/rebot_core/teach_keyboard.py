"""Non-grabbing Linux evdev global hotkey listener for interactive kinesthetic teach & replay."""

from __future__ import annotations

import select
import threading
from typing import Callable, Literal

try:
    import evdev
    from evdev import ecodes
except Exception:  # pragma: no cover
    evdev = None
    ecodes = None

TeachKeyAction = Literal["toggle", "finish", "gripper", "replay_toggle_pause", "replay_stop"]

DEFAULT_TEACH_KEYMAP: dict[str, TeachKeyAction] = {
    "KEY_SPACE": "toggle",
    "KEY_ENTER": "finish",
    "KEY_KPENTER": "finish",
    "KEY_G": "gripper",
}

DEFAULT_REPLAY_KEYMAP: dict[str, TeachKeyAction] = {
    "KEY_SPACE": "replay_toggle_pause",
    "KEY_ESC": "replay_stop",
}


class TeachEvdevKeyListener:
    """Lightweight read-only evdev keyboard listener (NEVER calls EVIOCGRAB).

    Runs only while an interactive teach session is in armed/recording/paused or
    while a named path is replaying, and closes all device FDs immediately upon
    entering ``naming`` or ``idle`` so typing never triggers hotkeys.
    """

    def __init__(
        self,
        *,
        toggle_key: str = "KEY_SPACE",
        finish_key: str = "KEY_ENTER",
        gripper_key: str = "KEY_G",
        device_paths: list[str] | None = None,
    ) -> None:
        self.toggle_key = str(toggle_key or "KEY_SPACE")
        self.finish_key = str(finish_key or "KEY_ENTER")
        self.gripper_key = str(gripper_key or "KEY_G")
        keys = {self.toggle_key, self.finish_key, self.gripper_key}
        if len(keys) != 3 or keys & {"KEY_F12", "KEY_PAUSE", "KEY_ESC", "KEY_KPENTER"}:
            raise ValueError("示教热键重复或与安全键冲突")
        self._device_paths = device_paths
        # Device discovery can report an error while start() holds this lock.
        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._threads: list[threading.Thread] = []
        self._callback: Callable[[TeachKeyAction, str], None] | None = None
        self._mode: Literal["teach", "replay"] = "teach"
        self._active = False
        self._active_devices: list[str] = []
        self._last_error = ""

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def active_devices(self) -> list[str]:
        with self._lock:
            return list(self._active_devices)

    @property
    def device_count(self) -> int:
        with self._lock:
            return len(self._active_devices)

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    def _keymap_for(self, mode: Literal["teach", "replay"]) -> dict[str, TeachKeyAction]:
        if mode == "replay":
            return {self.toggle_key: "replay_toggle_pause", "KEY_ESC": "replay_stop"}
        km: dict[str, TeachKeyAction] = {
            self.toggle_key: "toggle",
            self.finish_key: "finish",
            "KEY_KPENTER": "finish",
            self.gripper_key: "gripper",
        }
        return km

    def _discover_keyboards(self) -> list[str]:
        if self._device_paths is not None:
            return list(self._device_paths)
        if evdev is None or ecodes is None:
            return []
        found: list[str] = []
        try:
            paths = evdev.list_devices()
        except Exception as exc:
            with self._lock:
                self._last_error = f"evdev_list_failed:{exc}"
            return []
        for path in paths:
            try:
                dev = evdev.InputDevice(path)
                caps = dev.capabilities()
                if ecodes.EV_KEY in caps:
                    keys = set(caps[ecodes.EV_KEY])
                    if ecodes.KEY_SPACE in keys or ecodes.KEY_ENTER in keys or ecodes.KEY_A in keys:
                        found.append(path)
                dev.close()
            except Exception:
                continue
        return found

    def inject_key(self, key_name: str, pressed: bool = True, source: str = "evdev_injected") -> bool:
        """Process a key-down event (used by evdev threads and deterministic unit tests)."""
        if not pressed:
            return False
        with self._lock:
            if not self._active or self._callback is None:
                return False
            action = self._keymap_for(self._mode).get(str(key_name))
            cb = self._callback
        if action is None or cb is None:
            return False
        cb(action, source)
        return True

    def _reader_loop(self, dev_path: str, stop: threading.Event) -> None:  # pragma: no cover - requires live /dev/input
        if evdev is None or ecodes is None:
            return
        try:
            dev = evdev.InputDevice(dev_path)
        except Exception as exc:
            with self._lock:
                if not stop.is_set():
                    self._last_error = f"evdev_open_failed:{dev_path}:{exc}"
                    self._active_devices = [d for d in self._active_devices if d != dev_path]
            return
        try:
            while not stop.is_set():
                r, _, _ = select.select([dev.fd], [], [], 0.1)
                if not r:
                    continue
                for event in dev.read():
                    if stop.is_set():
                        return
                    if event.type != ecodes.EV_KEY or event.value != 1:
                        # Strictly ignore key release (0) and key repeat (2)
                        continue
                    key_name = ecodes.KEY.get(event.code, "")
                    if isinstance(key_name, list):
                        key_name = key_name[0]
                    if key_name:
                        self.inject_key(str(key_name), pressed=True, source=f"evdev:{dev_path}")
        except Exception as exc:
            with self._lock:
                if not stop.is_set():
                    self._last_error = f"evdev_read_stopped:{exc}"
                    self._active_devices = [d for d in self._active_devices if d != dev_path]
        finally:
            try:
                dev.close()
            except Exception:
                pass

    def start(
        self,
        callback: Callable[[TeachKeyAction, str], None],
        *,
        mode: Literal["teach", "replay"] = "teach",
    ) -> dict[str, object]:
        self.stop()
        with self._lock:
            self._callback = callback
            self._mode = mode
            self._stop_evt = threading.Event()
            self._last_error = ""
            if evdev is None or ecodes is None:
                self._active = False
                self._active_devices = []
                self._last_error = "evdev_not_installed"
                return {"evdev_active": False, "devices": [], "error": self._last_error}
            devices = self._discover_keyboards()
            self._active = True
            self._active_devices = list(devices)
            if not devices:
                self._last_error = self._last_error or "no_accessible_keyboard_devices"
            for path in devices:
                t = threading.Thread(target=self._reader_loop, args=(path, self._stop_evt), daemon=True, name=f"teach-evdev-{path}")
                t.start()
                self._threads.append(t)
            return {
                "evdev_active": bool(devices),
                "devices": list(devices),
                "error": self._last_error,
            }

    def stop(self, *, wait: bool = True) -> None:
        with self._lock:
            self._active = False
            self._callback = None
            self._stop_evt.set()
            threads = list(self._threads)
            self._threads.clear()
            self._active_devices = []
        for t in threads:
            if wait and t is not threading.current_thread():
                t.join(timeout=0.35)
