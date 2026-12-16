from __future__ import annotations

import datetime
import json
import tempfile
import unittest
from pathlib import Path

from usage_stats import UsageStats


def local_ts(day: str, hour: int = 12) -> float:
    return datetime.datetime.fromisoformat(f"{day}T{hour:02d}:00:00").timestamp()


class UsageStatsTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.stats = UsageStats(Path(temp_dir.name))

    def test_counts_add_up_per_local_day(self):
        self.stats.add(tasks=1, tasks_sent=1, now=local_ts("2026-12-15", 23))
        self.stats.add(
            tasks=1, tasks_sent=0, relay_requests=1, now=local_ts("2026-12-16", 0)
        )
        self.stats.add(tasks=1, tasks_sent=1, now=local_ts("2026-12-16", 9))

        result = self.stats.daily(3, now=local_ts("2026-12-16", 10))

        # 开始统计之前的日子不返回
        self.assertEqual(result["since"], local_ts("2026-12-15", 23))
        self.assertEqual(
            result["days"],
            [
                {
                    "date": "2026-12-15",
                    "start": local_ts("2026-12-15", 0),
                    "tasks": 1,
                    "tasks_sent": 1,
                },
                {
                    "date": "2026-12-16",
                    "start": local_ts("2026-12-16", 0),
                    "tasks": 2,
                    "tasks_sent": 1,
                    "relay_requests": 1,
                },
            ],
        )

    def test_idle_days_are_empty_and_old_days_are_dropped(self):
        first = datetime.date(2026, 1, 1)
        for offset in range(100):
            if offset == 98:
                continue
            day = (first + datetime.timedelta(days=offset)).isoformat()
            self.stats.add(api_requests=1, now=local_ts(day))

        stored = json.loads(self.stats.path.read_text(encoding="utf-8"))
        self.assertEqual(len(stored["days"]), UsageStats.KEEP_DAYS)
        self.assertNotIn("2026-01-01", stored["days"])
        # 删掉旧的日子不影响开始统计的时间
        self.assertEqual(stored["since"], local_ts("2026-01-01"))

        days = self.stats.daily(3, now=local_ts("2026-04-10"))["days"]
        self.assertEqual(
            [(day["date"], day.get("api_requests")) for day in days],
            [("2026-04-08", 1), ("2026-04-09", None), ("2026-04-10", 1)],
        )

    def test_nothing_recorded(self):
        self.stats.add(tasks=0, api_requests=0)

        self.assertFalse(self.stats.path.exists())
        self.assertEqual(self.stats.daily(30), {"since": None, "days": []})

    def test_invalid_file_raises(self):
        self.stats.path.write_text("[]", encoding="utf-8")

        with self.assertRaises(ValueError):
            self.stats.add(tasks=1)
        with self.assertRaises(ValueError):
            self.stats.daily(1)


if __name__ == "__main__":
    unittest.main()
