"""One serialized sample per interval shared by active subscribers."""
import asyncio
import json
import math
import time


def _sanitize_json(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(v) for v in obj]
    # Handle NumPy scalar floats without importing numpy unconditionally
    if type(obj).__module__ == "numpy" and hasattr(obj, "item"):
        val = obj.item()
        if isinstance(val, float):
            return val if math.isfinite(val) else None
        return val
    return obj


class SharedTelemetry:
    def __init__(self, producer, interval=0.05):
        self.producer = producer
        self.interval = interval
        self._last = None
        self._deadline = 0
        self._lock = asyncio.Lock()

    async def sample(self):
        async with self._lock:
            if self._last is None or time.monotonic() >= self._deadline:
                sample = await self.producer()
                self._last = json.dumps(
                    _sanitize_json(sample),
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                self._deadline = time.monotonic() + self.interval
            return self._last
