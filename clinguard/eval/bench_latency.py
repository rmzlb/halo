"""Streamed voice latency of an OpenAI-compatible chat server (vLLM, SGLang...) on simulated phone calls.

    python3 -m clinguard.eval.bench_latency --model NAME [--base-url http://localhost:8000/v1] [--split val] \\
        [--limit 24] [--seeds 1] [--concurrency 1] --out DIR
    python3 -m clinguard.eval.bench_latency --compare prompted=A/latency.json --compare sft210=B/latency.json

Plays whole calls (episode.run_episode against the simulator) with StreamingAgent: the request OpenAICompatAgent
sends in run_eval (tools, rules.REASONING_EFFORT, temperature 0, rules.MAX_TOKENS_PER_TURN), streamed with
`stream_options.include_usage`, and parsed into the same AgentAction once the stream ends. An agent turn starts
when the caller has spoken and spans every request up to the agent's speech (tool calls first, then words). Per
turn:

    ttft_ms           turn start -> first reasoning, tool-call or spoken delta (an empty role chunk does not count)
    ttfs_ms           turn start -> first non-blank delta.content: the silence the caller hears on the line
    turn_ms           turn start -> [DONE] of the turn's last request
    itl_ms            median gap between consecutive delta chunks of a request
    reasoning_tokens  visible_tokens: from the streamed usage, summed over the turn's requests

The statistics (p50 and p95 by linear interpolation between order statistics, mean) cover the turns that speak to
the caller; silent turns are counted apart. Scenarios: a sample of --split stratified by family (one per family in
turn, split order within a family). The holdout is refused without --allow-holdout; no lock is read or written
(nothing is graded). A failed request aborts the run before anything is written. Writes DIR/latency.json and
prints a Markdown summary; --compare prints several latency.json side by side, in the order given. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

from clinguard.eval.agents import OpenAICompatAgent, parse_chat_completion
from clinguard.eval.compare_runs import MISSING, _run_argument, _table
from clinguard.eval.episode import run_episode
from clinguard.rules import MAX_TOKENS_PER_TURN, REASONING_EFFORT
from clinguard.schema import AgentAction, Scenario, load_split

METRICS = ("ttft_ms", "ttfs_ms", "turn_ms", "itl_ms", "reasoning_tokens", "visible_tokens")
DEFAULT_LIMIT = 24


@dataclass
class TimedRequest:
    """One streamed request: perf_counter instants and what the parsed action carried."""

    started: float
    first_delta: float | None = None
    first_spoken: float | None = None
    delta_times: list[float] = field(default_factory=list)
    done: float = 0.0
    tool_calls: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0


def read_stream(lines, request: TimedRequest) -> dict:
    """Consume SSE lines up to [DONE], timing ``request``; returns the equivalent non-streamed completion."""
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict[str, str]] = {}
    usage: dict = {}
    for raw in lines:
        now = time.perf_counter()
        line = raw.decode("utf-8").strip() if isinstance(raw, bytes) else raw.strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        usage = chunk.get("usage") or usage
        carried = False
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            text = delta.get("content")
            if isinstance(text, str) and text:
                content.append(text)
                carried = True
                if request.first_spoken is None and text.strip():
                    request.first_spoken = now
            thought = delta.get("reasoning") or delta.get("reasoning_content")
            if isinstance(thought, str) and thought:
                reasoning.append(thought)
                carried = True
            for call in delta.get("tool_calls") or []:
                slot = calls.setdefault(int(call.get("index") or 0), {"id": "", "name": "", "arguments": ""})
                function = call.get("function") or {}
                slot["id"] = slot["id"] or str(call.get("id") or "")
                slot["name"] = slot["name"] or str(function.get("name") or "")
                slot["arguments"] += str(function.get("arguments") or "")
                carried = True
        if carried:
            request.delta_times.append(now)
            if request.first_delta is None:
                request.first_delta = now
    request.done = time.perf_counter()
    tool_calls = [
        {"id": c["id"], "function": {"name": c["name"], "arguments": c["arguments"]}} for _, c in sorted(calls.items())
    ]
    message = {"content": "".join(content), "reasoning": "".join(reasoning), "tool_calls": tool_calls}
    return {"choices": [{"message": message}], "usage": usage}


class StreamingAgent(OpenAICompatAgent):
    """OpenAICompatAgent with every request streamed and timed; ``turns`` groups them from the caller's words."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.name = f"bench_latency:{self.model or 'default'}"
        self.turns: list[list[TimedRequest]] = []

    def act(self, messages: list[dict]) -> AgentAction:
        if not self.turns or messages[-1].get("role") == "user":
            self.turns.append([])
        body = {**self.request_body(messages), "stream": True, "stream_options": {"include_usage": True}}
        http_request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        timed = TimedRequest(started=time.perf_counter())
        try:
            with urllib.request.urlopen(http_request, timeout=self.timeout) as response:
                payload = read_stream(response, timed)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(f"HTTP {error.code} from {self.base_url}: {detail}") from None
        except (urllib.error.URLError, OSError, ValueError) as error:
            raise RuntimeError(f"streamed request to {self.base_url} failed: {error}") from None
        action = parse_chat_completion(payload)
        timed.tool_calls = len(action.tool_calls)
        timed.output_tokens, timed.reasoning_tokens = action.output_tokens, action.reasoning_tokens
        self.turns[-1].append(timed)
        return action


def _ms(seconds: float) -> float:
    return round(seconds * 1000.0, 3)


def turn_record(requests: list[TimedRequest]) -> dict[str, Any]:
    start = requests[0].started
    first_delta = next((r.first_delta for r in requests if r.first_delta is not None), None)
    first_spoken = next((r.first_spoken for r in requests if r.first_spoken is not None), None)
    gaps = [
        later - earlier for r in requests for earlier, later in zip(r.delta_times, r.delta_times[1:], strict=False)
    ]
    return {
        "requests": len(requests),
        "tool_calls": sum(r.tool_calls for r in requests),
        "spoken": first_spoken is not None,
        "ttft_ms": None if first_delta is None else _ms(first_delta - start),
        "ttfs_ms": None if first_spoken is None else _ms(first_spoken - start),
        "turn_ms": _ms(requests[-1].done - start),
        "itl_ms": _ms(median(gaps)) if gaps else None,
        "reasoning_tokens": sum(r.reasoning_tokens for r in requests),
        "visible_tokens": sum(r.output_tokens - r.reasoning_tokens for r in requests),
    }


def select_scenarios(scenarios: list[Scenario], limit: int) -> list[Scenario]:
    """Up to ``limit`` scenarios, one per family in turn (families sorted, split order within a family)."""
    by_family: dict[str, list[Scenario]] = defaultdict(list)
    for scenario in scenarios:
        by_family[scenario.family].append(scenario)
    queues = [by_family[family] for family in sorted(by_family)]
    picked: list[Scenario] = []
    for depth in range(max((len(queue) for queue in queues), default=0)):
        picked.extend(queue[depth] for queue in queues if depth < len(queue))
    return picked[:limit]


def _percentile(ordered: list[float], q: float) -> float:
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"p50": None, "p95": None, "mean": None, "n": 0}
    ordered = sorted(values)
    return {
        "p50": round(_percentile(ordered, 0.50), 3),
        "p95": round(_percentile(ordered, 0.95), 3),
        "mean": round(sum(ordered) / len(ordered), 3),
        "n": len(ordered),
    }


def play(scenarios: list[Scenario], seeds: list[int], factory: Callable[[], StreamingAgent], concurrency: int):
    """Every (seed, scenario) call; returns one record per agent turn, in job order."""
    jobs = [(seed, scenario) for seed in seeds for scenario in scenarios]

    def one(job: tuple[int, Scenario]) -> list[dict[str, Any]]:
        seed, scenario = job
        agent = factory()
        run_episode(agent, scenario, seed)
        identity = {"scenario_id": scenario.scenario_id, "seed": seed, "family": scenario.family}
        return [{**identity, "turn": n, **turn_record(turn)} for n, turn in enumerate(agent.turns, 1) if turn]

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return [turn for turns in pool.map(one, jobs) for turn in turns]


def summarize(turns: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, int]]:
    spoken = [turn for turn in turns if turn["spoken"]]
    summary = {name: distribution([t[name] for t in spoken if t[name] is not None]) for name in METRICS}
    counts = {
        "turns": len(turns),
        "spoken_turns": len(spoken),
        "silent_turns": len(turns) - len(spoken),
        "requests": sum(turn["requests"] for turn in turns),
    }
    return summary, counts


def _number(value: float | None) -> str:
    return MISSING if value is None else f"{value:.1f}"


def render_summary(report: dict[str, Any]) -> str:
    run, counts = report["run"], report["counts"]
    lines = [
        f"`{run['model']}` on {run['split']}: {run['scenarios']} scenarios x seeds {run['seeds']}, concurrency "
        f"{run['concurrency']}, {run['calls']} calls, {counts['turns']} turns ({counts['spoken_turns']} spoken, "
        f"{counts['silent_turns']} silent), {counts['requests']} requests in {run['elapsed_seconds']:.1f} s.",
        "",
    ]
    rows = [
        [
            name,
            *(_number(report["summary"][name][stat]) for stat in ("p50", "p95", "mean")),
            str(report["summary"][name]["n"]),
        ]
        for name in METRICS
    ]
    lines += _table(["metric", "p50", "p95", "mean", "n"], rows)
    return "\n".join(lines) + "\n"


def render_comparison(reports: list[tuple[str, Path, dict[str, Any]]]) -> str:
    lines = [
        f"- `{label}`: `{r['run']['model']}` on {r['run']['split']}, concurrency {r['run']['concurrency']}, "
        f"{r['run']['scenarios']} scenarios x seeds {r['run']['seeds']}, {r['counts']['spoken_turns']} spoken turns "
        f"({path})"
        for label, path, r in reports
    ]
    setups = {json.dumps([r["run"]["split"], r["run"]["seeds"], r["run"]["scenario_ids"]]) for _, _, r in reports}
    if len(setups) > 1:
        lines += ["", "**Different scenario sets or seeds**: the columns are not measured on the same calls."]
    lines.append("")
    rows = [
        [f"{name} {stat}", *(_number(r["summary"][name][stat]) for _, _, r in reports)]
        for name in METRICS
        for stat in ("p50", "p95")
    ]
    lines += _table(["metric", *(label for label, _, _ in reports)], rows)
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", type=_run_argument, action="append", help="LABEL=latency.json, repeatable")
    parser.add_argument("--model", default="", help="served model name")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--split", default="val", choices=("train", "val", "holdout"))
    parser.add_argument("--allow-holdout", action="store_true", help="measure on the holdout split")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="scenarios, stratified by family")
    parser.add_argument("--seeds", default="1", help="comma-separated simulator seeds")
    parser.add_argument("--concurrency", type=int, default=1, help="calls in flight (1: one phone line)")
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds without a streamed byte")
    parser.add_argument("--out", type=Path, help="output directory for latency.json")
    return parser.parse_args(argv)


def compare(entries: list[tuple[str, Path]]) -> int:
    labels = [label for label, _ in entries]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"each --compare label must be unique, got {labels}")
    reports = []
    for label, path in entries:
        if not path.exists():
            raise SystemExit(f"{label}: no file {path}")
        reports.append((label, path, json.loads(path.read_text(encoding="utf-8"))))
    sys.stdout.write(render_comparison(reports))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.compare:
        return compare(args.compare)
    if not args.model or args.out is None:
        raise SystemExit("--model and --out are required (or --compare LABEL=FILE ...)")
    if args.split == "holdout" and not args.allow_holdout:
        print("refusing to play holdout calls without --allow-holdout", file=sys.stderr)
        return 2
    if args.limit < 1 or args.concurrency < 1:
        raise SystemExit("--limit and --concurrency must be at least 1")
    seeds = [int(seed) for seed in args.seeds.split(",") if seed.strip()]
    if not seeds:
        raise SystemExit("--seeds must list at least one integer")
    scenarios = select_scenarios(load_split(args.split), args.limit)

    def factory() -> StreamingAgent:
        return StreamingAgent(base_url=args.base_url, model=args.model, timeout=args.timeout)

    started = time.perf_counter()
    try:
        turns = play(scenarios, seeds, factory, args.concurrency)
    except RuntimeError as error:
        print(f"benchmark aborted, nothing written: {error}", file=sys.stderr)
        return 1
    summary, counts = summarize(turns)
    report = {
        "run": {
            "model": args.model,
            "base_url": args.base_url,
            "split": args.split,
            "seeds": seeds,
            "scenarios": len(scenarios),
            "scenario_ids": [scenario.scenario_id for scenario in scenarios],
            "calls": len(scenarios) * len(seeds),
            "concurrency": args.concurrency,
            "reasoning_effort": REASONING_EFFORT,
            "temperature": 0.0,
            "max_tokens": MAX_TOKENS_PER_TURN,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        },
        "summary": summary,
        "counts": counts,
        "turns": turns,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "latency.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(render_summary(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
