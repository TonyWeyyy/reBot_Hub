"""Lightweight UDP LAN auto-discovery responder for ReBot Hub Mobile Companion."""

from __future__ import annotations

import json
import socket
import threading
from typing import Any, Callable


DISCOVERY_PORT = 18080
DISCOVERY_PROBE = b"REBOT_DISCOVER"


class LanDiscoveryResponder:
    """Listens for UDP broadcast probes and replies with the gateway's real LAN IP & port."""

    def __init__(self, info_provider: Callable[[], dict[str, Any]], *, port: int = DISCOVERY_PORT) -> None:
        self._info_provider = info_provider
        self._port = int(port)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sock: socket.socket | None = None
        self.bound_port: int = 0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            except OSError:
                pass
            sock.bind(("0.0.0.0", self._port))
            sock.settimeout(0.25)
            self._sock = sock
            self.bound_port = sock.getsockname()[1]
        except OSError:
            # Port already in use (e.g. second test instance running alongside live Studio): degrade gracefully
            self._sock = None
            self.bound_port = 0
            return

        self._thread = threading.Thread(target=self._loop, name="rebot-lan-discovery", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        sock = self._sock
        if sock is None:
            return
        while not self._stop.is_set():
            try:
                data, addr = sock.recvfrom(1024)
            except socket.timeout:
                continue
            except OSError:
                break
            if DISCOVERY_PROBE in data:
                try:
                    payload = json.dumps(self._info_provider(), ensure_ascii=False).encode("utf-8")
                    sock.sendto(payload, addr)
                except OSError:
                    pass

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self._thread = None
