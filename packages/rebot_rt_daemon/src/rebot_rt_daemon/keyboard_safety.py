"""SafetyInputAdapter & <2 ms Linux evdev keyboard E-Stop / Safe-Home / Deadman listener."""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Literal

try:
    import evdev
    from evdev import ecodes
except Exception:  # pragma: no cover
    evdev = None
    ecodes = None


@dataclass(frozen=True)
class SafetyEvent:
    kind: Literal["estop", "safe_home", "deadman_down", "deadman_up"]
    source: str
    key_name: str
    monotonic_ns: int


class SafetyInputAdapter(ABC):
    """Unified hardware safety input abstraction (keyboard evdev, future USB pedal / E-Stop button)."""

    @abstractmethod
    def start(self, callback: Callable[[SafetyEvent], None]) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...


class EvdevKeyboardSafetyAdapter(SafetyInputAdapter):
    """Blocking kernel-level Linux evdev keyboard safety monitor (<2 ms direct to L0).

    Supports dual-key separation:
    - E-Stop Latch keys (default KEY_PAUSE, KEY_F12): instant high-damping stop -> HOLD_GRAVITY
    - Safe-Home combo (default KEY_RIGHTCTRL + KEY_RIGHTALT + KEY_H): smooth park
    - Optional Deadman Hold key (default KEY_RIGHTCTRL): hold-to-enable motion
    """

    def __init__(
        self,
        estop_keys: tuple[str, ...] = ("KEY_PAUSE", "KEY_F12"),
        safe_home_combo: tuple[str, ...] = ("KEY_RIGHTCTRL", "KEY_RIGHTALT", "KEY_H"),
        deadman_key: str = "KEY_RIGHTCTRL",
        device_paths: list[str] | None = None,
    ) -> None:
        self.estop_keys = set(estop_keys)
        self.safe_home_combo = set(safe_home_combo)
        self.deadman_key = deadman_key
        self._device_paths = device_paths
        self._callback: Callable[[SafetyEvent], None] | None = None
        self._stop_evt = threading.Event()
        self._threads: list[threading.Thread] = []
        self._pressed_by_source: dict[str, set[str]] = {}
        self._lock = threading.Lock()
        self.active_devices: list[str] = []

    @property
    def active_device_count(self) -> int:
        return len(self.active_devices)

    def _discover_keyboards(self) -> list[str]:
        if self._device_paths is not None:
            return list(self._device_paths)
        if evdev is None or ecodes is None:
            return []
        found: list[str] = []
        for path in evdev.list_devices():
            try:
                dev = evdev.InputDevice(path)
                caps = dev.capabilities()
                if ecodes.EV_KEY in caps:
                    keys = set(caps[ecodes.EV_KEY])
                    if ecodes.KEY_F12 in keys or ecodes.KEY_SPACE in keys or ecodes.KEY_A in keys:
                        found.append(path)
                dev.close()
            except Exception:
                continue
        return found

    def inject_key_event(self, key_name: str, pressed: bool, source: str = "evdev_injected") -> None:
        """Process a key down/up event (used by evdev threads and deterministic unit tests)."""
        ts = time.monotonic_ns()
        events: list[SafetyEvent] = []
        with self._lock:
            src_keys = self._pressed_by_source.setdefault(source, set())
            if pressed:
                src_keys.add(key_name)
                all_pressed: set[str] = set()
                for ks in self._pressed_by_source.values():
                    all_pressed.update(ks)
                if key_name in self.estop_keys:
                    events.append(SafetyEvent("estop", source, key_name, ts))
                elif self.safe_home_combo and self.safe_home_combo.issubset(all_pressed):
                    events.append(SafetyEvent("safe_home", source, "+".join(sorted(self.safe_home_combo)), ts))
                if key_name == self.deadman_key:
                    events.append(SafetyEvent("deadman_down", source, key_name, ts))
            else:
                src_keys.discard(key_name)
                still_held = any(self.deadman_key in ks for ks in self._pressed_by_source.values())
                if key_name == self.deadman_key and not still_held:
                    events.append(SafetyEvent("deadman_up", source, key_name, ts))

        cb = self._callback
        if cb is not None:
            for evt in events:
                cb(evt)

    def _clear_source_keys(self, source: str) -> None:
        """Clear leaked pressed keys if a USB keyboard unplugs while keys were held."""
        emit_up = False
        with self._lock:
            removed = self._pressed_by_source.pop(source, set())
            if self.deadman_key in removed:
                still_held = any(self.deadman_key in ks for ks in self._pressed_by_source.values())
                emit_up = not still_held
        if emit_up and self._callback is not None:
            self._callback(SafetyEvent("deadman_up", source, self.deadman_key, time.monotonic_ns()))

    def _reader_loop(self, dev_path: str) -> None:  # pragma: no cover - requires live /dev/input
        if evdev is None or ecodes is None:
            return
        try:
            dev = evdev.InputDevice(dev_path)
        except Exception:
            return
        try:
            import select

            while not self._stop_evt.is_set():
                r, _, _ = select.select([dev.fd], [], [], 0.1)
                if not r:
                    continue
                for event in dev.read():
                    if event.type != ecodes.EV_KEY or event.value not in (0, 1):
                        continue
                    key_name = ecodes.KEY.get(event.code, "")
                    if isinstance(key_name, list):
                        key_name = key_name[0]
                    if key_name:
                        self.inject_key_event(str(key_name), pressed=(event.value == 1), source=f"evdev:{dev_path}")
        except Exception:
            pass
        finally:
            self._clear_source_keys(f"evdev:{dev_path}")
            try:
                dev.close()
            except Exception:
                pass

    def start(self, callback: Callable[[SafetyEvent], None]) -> None:
        self._callback = callback
        self._stop_evt.clear()
        self.active_devices = self._discover_keyboards()
        for path in self.active_devices:
            t = threading.Thread(target=self._reader_loop, args=(path,), daemon=True, name=f"evdev-{path}")
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._stop_evt.set()
        for t in self._threads:
            t.join(timeout=0.3)
        self._threads.clear()
