"""Keep White Circle requests under the account's rate limit, from every process on the host (Halo-free core).

The account allows about 5 events per second, and the API answers a request over it with HTTP 200 and a
``status: failed`` verdict ("Rate limit exceeded") that the SDK does not retry. Under ``view: final`` a request
carries 3 events. Two things are added around ``WhiteCircleScorer.score_one``, without touching ``halo/``:

- pacing: every process (trainer, Ray rollout actors) reserves its send time through one lock file, at least
  ``CLINGUARD_WC_MIN_INTERVAL_S`` (default 0.85 s, about 3.5 events/s) after the previous reservation. The lock is
  held only to read and write that timestamp; the wait and the HTTP request happen outside it;
- retry: a rate-limited verdict is retried up to 3 times, after 1.5 s, 3.0 s and 5.0 s, each attempt paced again.

``install()`` is called when ``clinguard.env.clinguard_env`` is imported, which every process that builds the
environment or its reward terms does. It is a no-op where Halo is not importable.
"""

from __future__ import annotations

import asyncio
import fcntl
import os
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

MIN_INTERVAL_VARIABLE = "CLINGUARD_WC_MIN_INTERVAL_S"
LOCK_VARIABLE = "CLINGUARD_WC_PACE_LOCK"
DEFAULT_MIN_INTERVAL_S = 0.85
DEFAULT_LOCK_PATH = os.path.join(tempfile.gettempdir(), "clinguard_wc_pace.lock")
RATE_LIMIT_MARKER = "Rate limit"
RETRY_DELAYS_S = (1.5, 3.0, 5.0)
_PACED_FLAG = "__clinguard_paced__"


def min_interval(environ: Mapping[str, str] = os.environ) -> float:
    raw = environ.get(MIN_INTERVAL_VARIABLE)
    if raw is None:
        return DEFAULT_MIN_INTERVAL_S
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{MIN_INTERVAL_VARIABLE} must be a number of seconds, got {raw!r}") from None
    if value <= 0:
        raise ValueError(f"{MIN_INTERVAL_VARIABLE} must be positive, got {raw!r}")
    return value


def pace_lock_path(environ: Mapping[str, str] = os.environ) -> Path:
    return Path(environ.get(LOCK_VARIABLE) or DEFAULT_LOCK_PATH)


def reserve_slot(path: Path, interval: float, now: Callable[[], float] = time.time) -> float:
    """Reserve the next send time for this host and return how long to wait for it (the lock is released on return)."""
    with Path(path).open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            handle.seek(0)
            raw = handle.read().strip()
            current = now()
            slot = max(current, float(raw) + interval) if raw else current
            handle.seek(0)
            handle.truncate()
            handle.write(repr(slot))
            handle.flush()
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
    return round(slot - current, 6)


def is_rate_limited(result: Any) -> bool:
    return getattr(result, "score", None) is None and RATE_LIMIT_MARKER in (getattr(result, "error", None) or "")


async def paced_call(
    call: Callable[[], Awaitable[Any]],
    *,
    interval: float | None = None,
    lock_path: Path | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    now: Callable[[], float] = time.time,
) -> Any:
    """``call()`` at a paced send time, again after each backoff while its verdict is rate-limited."""
    interval = min_interval() if interval is None else interval
    path = pace_lock_path() if lock_path is None else lock_path
    result = None
    for attempt in range(len(RETRY_DELAYS_S) + 1):
        if attempt:
            await sleep(RETRY_DELAYS_S[attempt - 1])
        await sleep(reserve_slot(path, interval, now=now))
        result = await call()
        if not is_rate_limited(result):
            return result
    return result


def install(scorer_cls: type | None = None) -> bool:
    """Wrap ``score_one`` of Halo's White Circle scorer (or ``scorer_cls``) once; False when Halo is not importable."""
    if scorer_cls is None:
        try:
            from halo.rewards.scorers.whitecircle import WhiteCircleScorer  # noqa: PLC0415 - Halo only on GPU hosts
        except ImportError:
            return False
        scorer_cls = WhiteCircleScorer
    original = scorer_cls.score_one
    if getattr(original, _PACED_FLAG, False):
        return True

    async def score_one(self, sample):
        return await paced_call(lambda: original(self, sample))

    setattr(score_one, _PACED_FLAG, True)
    score_one.__doc__ = original.__doc__
    scorer_cls.score_one = score_one
    return True
