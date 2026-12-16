from __future__ import annotations

import asyncio
import unittest

from test_hd_command import FakeEvent, build_plugin_class

from generation_tasks import CancelResult, GenerationTask, GenerationTracker


class GenerationTrackerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tracker = GenerationTracker()
        self.refunded = []
        self.tasks = []

    def start(self, task_id, user_id="u1", origin="group", cost=1):
        """启动一个一直等待的假生图任务，被取消时记录退回的额度"""

        async def job():
            self.tracker.start(task_id, origin, user_id, cost)
            try:
                await asyncio.Event().wait()
            finally:
                self.refunded.append(task_id)
                self.tracker.finish(task_id, sent=False)

        task = asyncio.create_task(job())
        self.tasks.append(task)
        return task

    async def asyncTearDown(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    async def test_cancels_all_unfinished_tasks_of_the_user(self):
        self.start("a", cost=2)
        self.start("b", cost=1)
        other = self.start("c", user_id="u2")
        await asyncio.sleep(0)
        self.tracker.mark_generated("b")

        result = await self.tracker.cancel("group", "u1")

        self.assertEqual([entry.task_id for entry in result.cancelled], ["a"])
        self.assertEqual([entry.task_id for entry in result.generated], ["b"])
        self.assertEqual(self.refunded, ["a"])
        self.assertFalse(other.done())

    async def test_sent_task_is_remembered_for_a_while(self):
        self.start("a")
        await asyncio.sleep(0)
        self.tracker.mark_generated("a")
        self.tracker.finish("a", sent=True, now=1000)

        result = await self.tracker.cancel("group", "u1", now=1000 + 60)
        self.assertEqual([entry.task_id for entry in result.generated], ["a"])

        # 有新任务在跑时，只处理新任务
        self.start("b")
        await asyncio.sleep(0)
        result = await self.tracker.cancel("group", "u1", now=1000 + 61)
        self.assertEqual([entry.task_id for entry in result.cancelled], ["b"])
        self.assertEqual(result.generated, [])

        result = await self.tracker.cancel(
            "group", "u1", now=1000 + GenerationTracker.RECENT_SECONDS + 1
        )
        self.assertEqual((result.cancelled, result.generated), ([], []))

    async def test_ended_task_without_result_is_ignored(self):
        async def job():
            self.tracker.start("a", "group", "u1", 1)

        await asyncio.create_task(job())

        result = await self.tracker.cancel("group", "u1")
        self.assertEqual((result.cancelled, result.generated), ([], []))

    async def test_task_sent_right_before_cancel_is_reported_as_generated(self):
        async def job():
            self.tracker.start("a", "group", "u1", 1)
            try:
                await asyncio.Event().wait()
            finally:
                # 被取消前一刻已经发送成功
                self.tracker.finish("a", sent=True)

        task = asyncio.create_task(job())
        self.tasks.append(task)
        await asyncio.sleep(0)

        result = await self.tracker.cancel("group", "u1")

        self.assertEqual(result.cancelled, [])
        self.assertEqual([entry.task_id for entry in result.generated], ["a"])


class FakeComp:
    class Reply:
        def __init__(self, sender_id):
            self.sender_id = sender_id

    class At:
        def __init__(self, qq):
            self.qq = qq


class CancelEvent(FakeEvent):
    def __init__(self, admin=False, components=()):
        super().__init__("取消生图")
        self.admin = admin
        self.message_obj = type("MessageObject", (), {"message": list(components)})()

    def is_admin(self):
        return self.admin

    @staticmethod
    def get_self_id():
        return "bot"


class CancelCommandTests(unittest.IsolatedAsyncioTestCase):
    def make_plugin(self, result: CancelResult):
        plugin = build_plugin_class("cancel_generation_command")()
        plugin.cancel_generation_command.__func__.__globals__["Comp"] = FakeComp
        self.calls = []

        class FakeTracker:
            async def cancel(tracker, origin, user_id):
                self.calls.append((origin, user_id))
                return result

        plugin.generation_tracker = FakeTracker()
        plugin._get_event_user_id = lambda event: "u1"
        return plugin

    @staticmethod
    def entry(task_id, cost):
        return GenerationTask(task_id, "group", "u1", None, cost)

    async def reply(
        self, result: CancelResult, event: CancelEvent | None = None, target="u1"
    ) -> str:
        plugin = self.make_plugin(result)
        replies = [
            text
            async for text in plugin.cancel_generation_command(event or CancelEvent())
        ]
        self.assertEqual(self.calls, [("qq:GroupMessage:1", target)])
        self.assertEqual(len(replies), 1)
        return replies[0]

    async def test_messages(self):
        self.assertEqual(
            await self.reply(CancelResult(cancelled=[self.entry("a", 2)])),
            "✅ 已取消生图任务，2 次额度已退回",
        )
        self.assertEqual(
            await self.reply(
                CancelResult(cancelled=[self.entry("a", 2), self.entry("b", 1)])
            ),
            "✅ 已取消 2 个生图任务，3 次额度已退回",
        )
        # 未开启频率限制时没有额度可退
        self.assertEqual(
            await self.reply(CancelResult(cancelled=[self.entry("a", 0)])),
            "✅ 已取消生图任务",
        )
        self.assertEqual(
            await self.reply(CancelResult(generated=[self.entry("a", 1)])),
            "❌ 图片已经生成好了，无法取消，额度不能退回",
        )
        self.assertEqual(
            await self.reply(CancelResult(generated=[self.entry("a", 0)])),
            "❌ 图片已经生成好了，无法取消",
        )
        self.assertEqual(
            await self.reply(
                CancelResult(
                    cancelled=[self.entry("a", 1)], generated=[self.entry("b", 2)]
                )
            ),
            "✅ 已取消生图任务，1 次额度已退回\n❌ 图片已经生成好了，无法取消，额度不能退回",
        )
        self.assertEqual(
            await self.reply(CancelResult()), "ℹ️ 你当前没有正在进行的生图任务"
        )

    async def test_admin_cancels_the_task_of_the_user_they_reply_to_or_at(self):
        cancelled = CancelResult(cancelled=[self.entry("a", 1)])
        for components in (
            [FakeComp.Reply("u2"), FakeComp.At("u2")],
            [FakeComp.At("bot"), FakeComp.At("u2")],
        ):
            self.assertEqual(
                await self.reply(cancelled, CancelEvent(True, components), "u2"),
                "✅ 已取消该用户的生图任务，1 次额度已退回",
            )
        self.assertEqual(
            await self.reply(
                CancelResult(), CancelEvent(True, [FakeComp.Reply("u2")]), "u2"
            ),
            "ℹ️ 该用户当前没有正在进行的生图任务",
        )

    async def test_reply_to_the_bot_or_by_non_admin_cancels_own_tasks(self):
        hint = "\n要取消别人的任务，请引用对方的生图消息或 @ 对方再发“取消生图”"
        # 管理员引用机器人的消息，或者什么都没引用：取消自己的，并提示怎么取消别人的
        self.assertEqual(
            await self.reply(
                CancelResult(), CancelEvent(True, [FakeComp.Reply("bot")])
            ),
            "ℹ️ 你当前没有正在进行的生图任务" + hint,
        )
        self.assertEqual(
            await self.reply(CancelResult(), CancelEvent(True)),
            "ℹ️ 你当前没有正在进行的生图任务" + hint,
        )
        # 普通用户引用别人也只能取消自己的
        self.assertEqual(
            await self.reply(
                CancelResult(), CancelEvent(False, [FakeComp.Reply("u2")])
            ),
            "ℹ️ 你当前没有正在进行的生图任务",
        )


if __name__ == "__main__":
    unittest.main()
