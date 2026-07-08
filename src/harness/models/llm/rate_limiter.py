from __future__ import annotations

import asyncio
import time
from collections.abc import Callable


class TokenBucket:
    """Async token bucket: `rate_rps` refill, `burst` capacity. `now` injectable for tests."""

    def __init__(self, rate_rps: float, burst: float | None = None,
                 now: Callable[[], float] = time.monotonic):
        self.rate = rate_rps
        self.capacity = burst if burst is not None else max(1.0, rate_rps)
        self.tokens = self.capacity
        self._now = now
        self._last = now()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            async with self._lock:
                t = self._now()
                self.tokens = min(self.capacity, self.tokens + (t - self._last) * self.rate)
                self._last = t
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                wait = (1.0 - self.tokens) / self.rate
            await asyncio.sleep(wait)


class NullLimiter:
    async def acquire(self) -> None:
        return
