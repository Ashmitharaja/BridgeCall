import asyncio
import time

import pytest

from server.batching import DynamicBatcher, OverloadedError


def run(coro):
    return asyncio.run(coro)


def test_concurrent_requests_are_batched_and_ordered():
    calls = []

    def fn(key, items):
        calls.append((key, list(items)))
        return [f"{key}:{x}" for x in items]

    async def main():
        b = DynamicBatcher(fn, max_batch=8, max_wait_ms=30)
        b.start()
        out = await asyncio.gather(*(b.submit("zh", i) for i in range(5)))
        await b.stop()
        return out

    out = run(main())
    assert out == [f"zh:{i}" for i in range(5)]
    assert len(calls) == 1 and len(calls[0][1]) == 5  # one model call for five requests


def test_batches_never_mix_keys_and_respect_max_batch():
    calls = []

    def fn(key, items):
        calls.append((key, len(items)))
        return items

    async def main():
        b = DynamicBatcher(fn, max_batch=4, max_wait_ms=20)
        b.start()
        reqs = [b.submit("zh", i) for i in range(6)] + [b.submit("ta", i) for i in range(3)]
        await asyncio.gather(*reqs)
        await b.stop()

    run(main())
    assert all(n <= 4 for _, n in calls)
    assert sum(n for k, n in calls if k == "zh") == 6
    assert sum(n for k, n in calls if k == "ta") == 3


def test_single_request_waits_at_most_max_wait():
    async def main():
        b = DynamicBatcher(lambda k, xs: xs, max_batch=16, max_wait_ms=20)
        b.start()
        t0 = time.perf_counter()
        await b.submit("en", 1)
        dt = time.perf_counter() - t0
        await b.stop()
        return dt

    assert run(main()) < 0.2


def test_errors_propagate_to_every_caller():
    def fn(key, items):
        raise ValueError("boom")

    async def main():
        b = DynamicBatcher(fn, max_batch=4, max_wait_ms=10)
        b.start()
        res = await asyncio.gather(b.submit("x", 1), b.submit("x", 2), return_exceptions=True)
        await b.stop()
        return res

    res = run(main())
    assert all(isinstance(r, ValueError) for r in res)


def test_queue_limit_raises_overloaded():
    async def main():
        b = DynamicBatcher(lambda k, xs: xs, max_batch=1, max_wait_ms=1000, max_queue=2)
        # not started: items stay queued
        t1 = asyncio.create_task(b.submit("x", 1))
        t2 = asyncio.create_task(b.submit("x", 2))
        await asyncio.sleep(0)
        with pytest.raises(OverloadedError):
            await b.submit("x", 3)
        await b.stop()
        await asyncio.gather(t1, t2, return_exceptions=True)

    run(main())
