"""定时任务调度循环：认领到点任务并派发执行。

分工（三件事互相不许兼职）：
- ``tools/scheduled_timer`` 写意图：校验 cron、算下次触发、落库
- 本模块读表与认领：``claim_due`` 一步完成「取出 + 推进」，避免重复触发
- ``dispatch`` 真执行：由调用方注入，通常是开独立任务会话跑 request

``tick(now)`` 接受显式时钟，测试里不 sleep、不依赖真实时间；
``run_forever`` 是唯一接触真实时间的入口。

接线示例（FastAPI 单 worker）::

    scheduler = Scheduler(dispatch=lambda job: asyncio.create_task(run_job(job)))
    stop = asyncio.Event()
    task = asyncio.create_task(scheduler.run_forever(stop))

新建任务不需要主动唤醒循环：``next_delay`` 每轮重新计算，最坏延迟一个 ``interval``。
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone as dt_timezone
from typing import Callable

from .tools.scheduled_timer import ScheduledJob, claim_due, list_jobs


def _utc_now() -> datetime:
    return datetime.now(dt_timezone.utc)


@dataclass
class Scheduler:
    dispatch: Callable[[ScheduledJob], None]
    interval: float = 20.0
    clock: Callable[[], datetime] = _utc_now

    def tick(self, now: datetime | None = None) -> list[ScheduledJob]:
        """跑一轮：认领到点任务并派发，返回本轮认领到的任务（便于断言）。"""
        claimed = claim_due(now or self.clock())
        for job in claimed:
            self.dispatch(job)
        return claimed

    def next_delay(self, now: datetime | None = None) -> float:
        """距离最近一次到点的秒数；没有任务时退化为 interval，且不超过 interval。"""
        now = now or self.clock()
        upcoming = [
            job.next_run_at
            for job in list_jobs()
            if job.enabled and job.next_run_at is not None
        ]
        if not upcoming:
            return self.interval
        soonest = min((dt - now).total_seconds() for dt in upcoming)
        return max(0.05, min(soonest, self.interval))

    async def run_forever(self, stop: asyncio.Event | None = None) -> None:
        """真实循环：跑一轮 → 睡到最近一次到点或 interval → 再跑。

        stop 被 set 时立即退出（等待中的 sleep 会被打断，不需要等 sleep 走完）。
        """
        stop = stop or asyncio.Event()
        while not stop.is_set():
            self.tick()
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.next_delay())
            except asyncio.TimeoutError:
                continue
