from __future__ import annotations

import datetime
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any


class UsageStats:
    """按天累计生图任务、中继和 API 的调用次数以及 API 实际计费的 token，供 WebUI 统计展示。

    每天一条记录，键为服务器本地日期（YYYY-MM-DD），值为各计数：
    tasks / tasks_sent：生图任务数和图片成功发到会话里的任务数；
    relay_requests / relay_images：发给中继的请求数和中继出图的次数；
    api_requests / api_images / api_errors：API 请求数（含每次重试）、返回了图片的请求数、
    报错或连接失败的请求数（其余为正常返回但没有图片）；
    input_tokens / text_tokens / image_tokens：API 返回的 usageMetadata 中的输入、
    文字与思考输出、图片输出 token，只有 Gemini 接口格式会返回。

    每次记录都重新读取文件再原子写回，中间没有 await，
    插件重载时新旧实例交替写入也不会互相覆盖。
    """

    KEEP_DAYS = 90

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.path = self.data_dir / "usage_stats.json"

    def _read(self) -> tuple[dict[str, dict[str, int]], float | None]:
        if not self.path.exists():
            return {}, None
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        days = payload.get("days") if isinstance(payload, dict) else None
        if not isinstance(days, dict):
            raise ValueError("统计文件格式无效")
        since = payload.get("since")
        return (
            {
                str(day): counts
                for day, counts in days.items()
                if isinstance(counts, dict)
            },
            since if isinstance(since, (int, float)) else None,
        )

    def _write(self, days: dict[str, dict[str, int]], since: float) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{self.path.name}-", dir=self.data_dir
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(
                    {"version": 1, "since": since, "days": days},
                    handle,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, self.path)
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise

    def add(self, *, now: float | None = None, **counts: int) -> None:
        """把一次调用的计数累加到当天。

        Args:
            now: 记录时间戳，测试时指定，默认当前时间。
            **counts: 要累加的计数，键见类说明，值为 0 的会被忽略。

        Raises:
            ValueError: 统计文件格式无效。
            OSError: 统计文件无法读写。
        """
        counts = {key: int(value) for key, value in counts.items() if value}
        if not counts:
            return
        now = time.time() if now is None else now
        days, since = self._read()
        day = datetime.date.fromtimestamp(now).isoformat()
        record = days.setdefault(day, {})
        for key, value in counts.items():
            record[key] = int(record.get(key) or 0) + value
        # 日期字符串按字典序排列即时间顺序，只保留最近 KEEP_DAYS 天
        for old_day in sorted(days)[: -self.KEEP_DAYS]:
            del days[old_day]
        self._write(days, now if since is None else since)

    def daily(self, days: int, *, now: float | None = None) -> dict[str, Any]:
        """返回最近若干天每天的计数，从早到晚排列。

        开始统计之前的日子不返回，之后没有调用的日子计数为空。

        Args:
            days: 最多返回的天数（含今天）。
            now: 当前时间戳，测试时指定。

        Returns:
            {"since": 第一次记录的时间戳或 None, "days": [{"date", "start", 各计数}]}，
            start 为该天本地零点的时间戳。

        Raises:
            ValueError: 统计文件格式无效。
            OSError: 统计文件无法读取。
        """
        now = time.time() if now is None else now
        stored, since = self._read()
        today = datetime.date.fromtimestamp(now)
        first_day = datetime.date.fromtimestamp(since) if since else today
        result = []
        for offset in range(days - 1, -1, -1):
            day = today - datetime.timedelta(days=offset)
            if since is None or day < first_day:
                continue
            counts = stored.get(day.isoformat(), {})
            result.append(
                {
                    "date": day.isoformat(),
                    "start": datetime.datetime.combine(
                        day, datetime.time()
                    ).timestamp(),
                    **{key: int(value or 0) for key, value in counts.items()},
                }
            )
        return {"since": since, "days": result}
