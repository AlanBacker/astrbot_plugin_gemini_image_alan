"""登记正在进行的生图任务，供“取消生图”指令取消还没生成出图片的任务"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field


@dataclass
class GenerationTask:
    task_id: str
    origin: str
    user_id: str
    task: asyncio.Task | None
    # 取消时退回的额度份数，未开启频率限制时为 0
    quota_cost: int
    # 图片已经生成出来，不能再取消
    generated: bool = False
    # 图片发送成功的时间，之后一小段时间内取消会提示已生成
    sent_at: float | None = None


@dataclass
class CancelResult:
    # 已取消并退回额度的任务
    cancelled: list[GenerationTask] = field(default_factory=list)
    # 图片已生成（正在发送或刚发送成功），无法取消的任务
    generated: list[GenerationTask] = field(default_factory=list)


class GenerationTracker:
    # 图片发送成功后记住多久，期间“取消生图”会提示图片已生成、额度不能退回
    RECENT_SECONDS = 120
    # 取消后最多等多久，让任务退回额度再回复用户
    CANCEL_WAIT_SECONDS = 10

    def __init__(self):
        self._tasks: dict[str, GenerationTask] = {}

    def start(
        self, task_id: str, origin: str, user_id: str, quota_cost: int
    ) -> GenerationTask:
        """在生图任务内部调用，登记当前任务"""
        entry = GenerationTask(
            task_id=task_id,
            origin=origin,
            user_id=str(user_id),
            task=asyncio.current_task(),
            quota_cost=quota_cost,
        )
        self._tasks[task_id] = entry
        return entry

    def mark_generated(self, task_id: str) -> None:
        if entry := self._tasks.get(task_id):
            entry.generated = True

    def finish(self, task_id: str, sent: bool, now: float | None = None) -> None:
        """任务结束：发送成功的暂时保留，其余直接移除"""
        entry = self._tasks.get(task_id)
        if entry is None:
            return
        if sent:
            entry.sent_at = time.monotonic() if now is None else now
        else:
            del self._tasks[task_id]

    def _prune(self, now: float) -> None:
        for task_id, entry in list(self._tasks.items()):
            if entry.sent_at is None:
                # 任务已经结束却没来得及登记结果（例如插件卸载时被取消）
                stale = entry.task is not None and entry.task.done()
            else:
                stale = now - entry.sent_at > self.RECENT_SECONDS
            if stale:
                del self._tasks[task_id]

    async def cancel(
        self, origin: str, user_id: str, now: float | None = None
    ) -> CancelResult:
        """取消该用户在当前会话里还没生成出图片的任务，并等它们退回额度"""
        self._prune(time.monotonic() if now is None else now)
        user_id = str(user_id)
        mine = [
            entry
            for entry in self._tasks.values()
            if entry.origin == origin and entry.user_id == user_id
        ]
        running = [entry for entry in mine if entry.sent_at is None]
        result = CancelResult()
        if not running:
            # 没有进行中的任务时，看是不是刚刚已经生成并发出去了
            result.generated = mine
            return result

        to_cancel = []
        for entry in running:
            if entry.generated or entry.task is None:
                result.generated.append(entry)
            else:
                entry.task.cancel()
                to_cancel.append(entry)
        if to_cancel:
            await asyncio.wait(
                [entry.task for entry in to_cancel], timeout=self.CANCEL_WAIT_SECONDS
            )
        for entry in to_cancel:
            # 取消前一刻刚好发送成功的，额度已经扣了
            if entry.sent_at is not None:
                result.generated.append(entry)
            else:
                result.cancelled.append(entry)
        return result
