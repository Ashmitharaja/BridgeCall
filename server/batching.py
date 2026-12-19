"""Dynamic micro-batching for the GPU fallback.

Concurrent requests from many calls are gathered for up to `max_wait_ms` (or until
`max_batch` items are queued) and run as ONE batched model call in a worker thread.
On a GPU this multiplies throughput with only a few milliseconds of added latency.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Hashable, Sequence

log = logging.getLogger("bridgecall.batch")

BatchFn = Callable[[Hashable, Sequence[Any]], Sequence[Any]]


@dataclass
class _Item:
    payload: Any
    future: asyncio.Future
    enqueued: float = field(default_factory=time.perf_counter)


class DynamicBatcher:
    """Groups requests by `key` (e.g. language pair) so a batch never mixes models."""

    def __init__(self, fn: BatchFn, *, max_batch: int = 16, max_wait_ms: float = 15.0,
                 max_queue: int = 512, name: str = "batcher"):
        self._fn = fn
        self._max_batch = max_batch
        self._max_wait = max_wait_ms / 1000.0
        self._max_queue = max_queue
        self._name = name
        self._queues: dict[Hashable, list[_Item]] = defaultdict(list)
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._lock = asyncio.Lock()  # one batch on the device at a time
        self.stats = {"batches": 0, "items": 0, "max_batch_seen": 0}

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name=self._name)

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        for items in self._queues.values():
            for it in items:
                if not it.future.done():
                    it.future.set_exception(RuntimeError("batcher stopped"))
        self._queues.clear()

    def pending(self) -> int:
        return sum(len(q) for q in self._queues.values())

    async def submit(self, key: Hashable, payload: Any) -> Any:
        if self.pending() >= self._max_queue:
            raise OverloadedError(f"{self._name} queue full")
        fut = asyncio.get_running_loop().create_future()
        self._queues[key].append(_Item(payload, fut))
        self._wake.set()
        return await fut

    async def _loop(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            while self.pending():
                key, items = await self._collect()
                if items:
                    await self._run(key, items)

    async def _collect(self) -> tuple[Hashable, list[_Item]]:
        # Serve the key whose oldest item has waited longest (fairness across pairs).
        key = min((k for k, q in self._queues.items() if q), key=lambda k: self._queues[k][0].enqueued)
        deadline = self._queues[key][0].enqueued + self._max_wait
        while len(self._queues[key]) < self._max_batch:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), remaining)
            except asyncio.TimeoutError:
                break
        q = self._queues[key]
        items, self._queues[key] = q[: self._max_batch], q[self._max_batch:]
        if not self._queues[key]:
            del self._queues[key]
        return key, items

    async def _run(self, key: Hashable, items: list[_Item]) -> None:
        live = [it for it in items if not it.future.cancelled()]
        if not live:
            return
        async with self._lock:
            try:
                results = await asyncio.to_thread(self._fn, key, [it.payload for it in live])
                if len(results) != len(live):
                    raise RuntimeError(f"batch fn returned {len(results)} results for {len(live)} items")
            except Exception as exc:  # noqa: BLE001 - propagate to every caller
                log.exception("%s batch failed (key=%s, n=%d)", self._name, key, len(live))
                for it in live:
                    if not it.future.done():
                        it.future.set_exception(exc)
                return
        self.stats["batches"] += 1
        self.stats["items"] += len(live)
        self.stats["max_batch_seen"] = max(self.stats["max_batch_seen"], len(live))
        for it, res in zip(live, results):
            if not it.future.done():
                it.future.set_result(res)


class OverloadedError(RuntimeError):
    pass
