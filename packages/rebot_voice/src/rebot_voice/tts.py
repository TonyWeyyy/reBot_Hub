"""Non-blocking TTS status & safety announcer (spd-say / espeak-ng / silent event broadcast)."""

from __future__ import annotations

import queue
import shutil
import subprocess
import threading
from typing import Callable


class LocalTTSAnnouncer:
    """Queues short status / approval / safety voice prompts without ever blocking control loops."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        backend: str = "auto",
        on_spoken: Callable[[str], None] | None = None,
    ) -> None:
        self.enabled = enabled
        self._on_spoken = on_spoken
        self._queue: queue.Queue[str] = queue.Queue(maxsize=16)
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self.backend_name = self._detect_backend(backend)

    def _detect_backend(self, preferred: str) -> str:
        if preferred == "silent":
            return "silent"
        if preferred in ("auto", "spd-say") and shutil.which("spd-say"):
            return "spd-say"
        if preferred in ("auto", "espeak-ng") and shutil.which("espeak-ng"):
            return "espeak-ng"
        return "silent"

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._worker, daemon=True, name="rebot-tts-announcer")
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        try:
            self._queue.put_nowait("")
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def speak(self, text: str) -> str:
        clean = text.strip()
        if not clean:
            return ""
        if self._on_spoken is not None:
            try:
                self._on_spoken(clean)
            except Exception:
                pass
        if not self.enabled or self.backend_name == "silent":
            return clean
        try:
            self._queue.put_nowait(clean[:180])
        except queue.Full:
            pass
        return clean

    def _worker(self) -> None:
        while not self._stop_evt.is_set():
            try:
                msg = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if not msg or self._stop_evt.is_set():
                continue
            try:
                if self.backend_name == "spd-say":
                    subprocess.run(
                        ["spd-say", "-l", "zh", "-r", "10", msg],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=4.0,
                        check=False,
                    )
                elif self.backend_name == "espeak-ng":
                    subprocess.run(
                        ["espeak-ng", "-v", "zh", msg],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=4.0,
                        check=False,
                    )
            except Exception:
                pass
