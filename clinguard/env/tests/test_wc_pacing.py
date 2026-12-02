"""Host-wide pacing of White Circle requests and the retry of rate-limited verdicts, without any network call.

Failure modes covered: two requests closer than the interval (from one process or several sharing the lock file),
the lock held while a caller waits (every other process would stall behind it), a rate-limited verdict returned as
is or retried without going back through the pacer, a retry on any other error, more than 3 retries, the wrapper
installed twice, a bad interval silently replaced by the default.
"""

from __future__ import annotations

import asyncio
import fcntl
import os
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from clinguard.env import wc_pacing

RATE_LIMITED = (
    "check failed: ValueError: no verdict (status 'failed'): Rate limit exceeded. Please reduce request frequency."
)


@dataclass
class Result:
    score: float | None
    error: str | None = None


class FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now


class Pacing(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lock = Path(self.tmp.name) / "pace.lock"

    def tearDown(self):
        self.tmp.cleanup()

    def test_reservations_are_spaced_by_the_interval_across_callers(self):
        clock = FakeClock()
        waits = [wc_pacing.reserve_slot(self.lock, 0.85, now=clock) for _ in range(3)]
        self.assertEqual(waits, [0.0, 0.85, 1.7])
        clock.now += 10.0  # long after the last reserved slot: no wait
        self.assertEqual(wc_pacing.reserve_slot(self.lock, 0.85, now=clock), 0.0)

    def test_the_lock_is_free_while_a_caller_waits(self):
        clock = FakeClock()
        waits: list[float] = []

        async def fake_sleep(seconds: float) -> None:
            waits.append(seconds)
            with self.lock.open("a+") as handle:  # another process taking the lock during the wait
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(handle, fcntl.LOCK_UN)

        async def ok() -> Result:
            return Result(1.0)

        for _ in range(2):
            result = asyncio.run(
                wc_pacing.paced_call(ok, interval=0.85, lock_path=self.lock, sleep=fake_sleep, now=clock)
            )
            self.assertEqual(result.score, 1.0)
        self.assertEqual(waits, [0.0, 0.85])

    def test_rate_limited_verdicts_are_retried_with_backoff_through_the_pacer(self):
        clock = FakeClock()
        sleeps: list[float] = []
        attempts: list[int] = []

        async def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)
            clock.now += seconds

        async def limited_then_ok() -> Result:
            attempts.append(1)
            return Result(None, RATE_LIMITED) if len(attempts) < 3 else Result(0.857)

        result = asyncio.run(
            wc_pacing.paced_call(limited_then_ok, interval=0.85, lock_path=self.lock, sleep=fake_sleep, now=clock)
        )
        self.assertEqual(result.score, 0.857)
        self.assertEqual(len(attempts), 3)
        # pacer wait, backoff 1.5 s, pacer wait, backoff 3.0 s, pacer wait (each slot reserved after the backoff)
        self.assertEqual(sleeps, [0.0, 1.5, 0.0, 3.0, 0.0])

    def test_at_most_three_retries_and_none_on_other_errors(self):
        clock = FakeClock()
        calls = {"limited": 0, "other": 0}

        async def fake_sleep(seconds: float) -> None:
            clock.now += seconds

        async def always_limited() -> Result:
            calls["limited"] += 1
            return Result(None, RATE_LIMITED)

        async def other_error() -> Result:
            calls["other"] += 1
            return Result(None, "check failed: RuntimeError: POST /api/events answered 401: bad key")

        kwargs = {"interval": 0.85, "lock_path": self.lock, "sleep": fake_sleep, "now": clock}
        self.assertEqual(asyncio.run(wc_pacing.paced_call(always_limited, **kwargs)).error, RATE_LIMITED)
        self.assertEqual(calls["limited"], 4)
        asyncio.run(wc_pacing.paced_call(other_error, **kwargs))
        self.assertEqual(calls["other"], 1)

    def test_install_wraps_score_one_once_and_keeps_its_result(self):
        class FakeScorer:
            async def score_one(self, sample):
                return Result(0.5, None)

        os.environ[wc_pacing.LOCK_VARIABLE] = str(self.lock)
        os.environ[wc_pacing.MIN_INTERVAL_VARIABLE] = "0.01"
        try:
            self.assertTrue(wc_pacing.install(FakeScorer))
            wrapped = FakeScorer.score_one
            self.assertTrue(wc_pacing.install(FakeScorer))
            self.assertIs(FakeScorer.score_one, wrapped)
            self.assertEqual(asyncio.run(FakeScorer().score_one(object())).score, 0.5)
        finally:
            os.environ.pop(wc_pacing.LOCK_VARIABLE, None)
            os.environ.pop(wc_pacing.MIN_INTERVAL_VARIABLE, None)

    def test_the_interval_comes_from_the_environment_and_a_bad_value_fails(self):
        self.assertEqual(wc_pacing.min_interval({}), wc_pacing.DEFAULT_MIN_INTERVAL_S)
        self.assertEqual(wc_pacing.min_interval({wc_pacing.MIN_INTERVAL_VARIABLE: "1.2"}), 1.2)
        for bad in ("", "fast", "0", "-1"):
            with self.assertRaises(ValueError, msg=bad):
                wc_pacing.min_interval({wc_pacing.MIN_INTERVAL_VARIABLE: bad})


if __name__ == "__main__":
    unittest.main()
