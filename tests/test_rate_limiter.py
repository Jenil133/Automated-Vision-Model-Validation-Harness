import asyncio
from time import perf_counter

from harness.models.llm.rate_limiter import NullLimiter, TokenBucket


def test_bucket_paces_requests():
    async def run():
        bucket = TokenBucket(rate_rps=5, burst=1)
        t0 = perf_counter()
        for _ in range(6):
            await bucket.acquire()
        return perf_counter() - t0

    # burst 1 -> 5 of the 6 acquires wait ~0.2 s each
    assert asyncio.run(run()) > 0.8


def test_null_limiter_is_instant():
    async def run():
        limiter = NullLimiter()
        t0 = perf_counter()
        for _ in range(1000):
            await limiter.acquire()
        return perf_counter() - t0

    assert asyncio.run(run()) < 0.5


def test_refill_math_with_fake_clock():
    clock = {"t": 0.0}

    async def run():
        bucket = TokenBucket(rate_rps=2, burst=2, now=lambda: clock["t"])
        await bucket.acquire()          # tokens 2 -> 1, no waiting
        await bucket.acquire()          # tokens 1 -> 0
        clock["t"] += 0.5               # refill 0.5 s * 2 rps = 1 token
        await bucket.acquire()          # consumes the refilled token, no sleep path
        assert bucket.tokens < 1.0
        clock["t"] += 10.0              # long idle refills to capacity, never beyond
        await bucket.acquire()
        assert bucket.tokens == 1.0     # capped at burst=2, then -1

    asyncio.run(run())
