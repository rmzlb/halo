"""Offline evaluation CLI (the Halo `eval_command` body).

    python3 -m clinguard.eval.run_eval --agent deterministic|deterministic_v11|openai_compat --seeds 1,2,3 --split holdout --out DIR
        [--model NAME --base-url URL --api-key-env ENV --provider SLUG --retries N --concurrency N --limit N
         --temperature T --max-tokens N --reasoning-effort E]

Writes DIR/transcripts.jsonl, DIR/grades.jsonl and DIR/metrics.json (DIR may be outside the repository), prints
a short summary and `METRIC name=value` lines. Refuses to evaluate `holdout` when EVAL_HARNESS_LOCK.json does not
match the harness files or HOLDOUT_LOCK.json does not match the split file; every run records the harness hash
in metrics.json. Keyless by default (only reads an API key when `--api-key-env` is explicitly passed); stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from clinguard.eval.agents import OpenAICompatAgent
from clinguard.eval.deterministic_agent import DeterministicAgent
from clinguard.eval.deterministic_agent_v11 import DeterministicAgentV11
from clinguard.eval.episode import run_episode
from clinguard.eval.harness_lock import lock_status
from clinguard.eval.metrics import aggregate, metric_lines, summary_without_grades
from clinguard.rules import MAX_TOKENS_PER_TURN, REASONING_EFFORT
from clinguard.schema import HOLDOUT_LOCK_PATH, Scenario, load_split, split_path

AGENTS = ("deterministic", "deterministic_v11", "openai_compat")


def holdout_lock_status() -> tuple[bool, str]:
    """(ok, message): the holdout file must hash to the recorded SHA-256 and have the recorded row count."""
    path = split_path("holdout")
    if not HOLDOUT_LOCK_PATH.exists():
        return False, f"missing {HOLDOUT_LOCK_PATH}"
    if not path.exists():
        return False, f"missing {path}"
    lock = json.loads(HOLDOUT_LOCK_PATH.read_text(encoding="utf-8"))
    recorded = str(lock.get("sha256") or lock.get("holdout_sha256") or "").lower()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not recorded:
        return False, "HOLDOUT_LOCK.json has no sha256 field"
    if recorded != digest:
        return False, f"holdout.jsonl sha256 {digest} != locked {recorded}"
    expected_n = lock.get("n")
    if isinstance(expected_n, int):
        with path.open(encoding="utf-8") as handle:
            rows = sum(1 for line in handle if line.strip())
        if rows != expected_n:
            return False, f"holdout.jsonl has {rows} rows, lock says {expected_n}"
    return True, f"holdout lock OK ({digest[:12]}..., n={expected_n})"


def make_agent_factory(args: argparse.Namespace) -> Callable[[], object]:
    if args.agent == "deterministic":
        return DeterministicAgent
    if args.agent == "deterministic_v11":
        return DeterministicAgentV11
    if args.agent == "openai_compat":
        if not args.model:
            raise SystemExit("--model is required with --agent openai_compat")
        api_key_env = (args.api_key_env or "").strip() or None
        if api_key_env and not os.environ.get(api_key_env, "").strip():
            raise SystemExit(f"environment variable {api_key_env!r} is not set or empty")
        provider = (args.provider or "").strip() or None
        return lambda: OpenAICompatAgent(
            base_url=args.base_url,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=args.sampling_seed,
            timeout=args.timeout,
            retries=args.retries,
            reasoning_effort=args.reasoning_effort or None,
            api_key_env=api_key_env,
            provider=provider,
        )
    raise SystemExit(f"unknown agent {args.agent!r}")


def run_all(
    scenarios: list[Scenario], seeds: list[int], factory: Callable[[], object], concurrency: int
) -> list[dict]:
    jobs = [(seed, scenario) for seed in seeds for scenario in scenarios]

    def one(job: tuple[int, Scenario]) -> dict:
        seed, scenario = job
        return run_episode(factory(), scenario, seed)  # type: ignore[arg-type]

    if concurrency <= 1:
        return [one(job) for job in jobs]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(one, jobs))  # map keeps job order -> deterministic file layout


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", choices=AGENTS, required=True)
    parser.add_argument("--seeds", default="1,2,3", help="comma-separated simulator seeds")
    parser.add_argument("--split", default="holdout", choices=("train", "val", "holdout"))
    parser.add_argument("--out", required=True, help="output directory (created; may be outside the repo)")
    parser.add_argument("--model", default="", help="model name for --agent openai_compat")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first N scenarios of the split")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--max-tokens", type=int, default=MAX_TOKENS_PER_TURN, help="reasoning + visible output of one action"
    )
    parser.add_argument(
        "--reasoning-effort",
        default=REASONING_EFFORT,
        help="top-level `reasoning_effort` of every chat request (empty string: omit the field)",
    )
    parser.add_argument("--sampling-seed", type=int, default=0, help="seed sent to the chat server")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3, help="HTTP retry count on transient errors and 429")
    parser.add_argument(
        "--api-key-env",
        default="",
        help="env var holding a Bearer token (default empty: keyless, reads no env var)",
    )
    parser.add_argument(
        "--provider",
        default="",
        help="exact OpenRouter provider endpoint slug pinned with allow_fallbacks=false (e.g. primeintellect/fp4)",
    )
    parser.add_argument(
        "--allow-unlocked-holdout",
        action="store_true",
        help="debug only: evaluate holdout even when HOLDOUT_LOCK.json does not match",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise SystemExit("--seeds must list at least one integer")
    harness_ok, harness_message, harness_hash = lock_status()
    print(harness_message)
    if args.split == "holdout":
        if not harness_ok:
            print(
                "refusing to evaluate the holdout split with a harness that does not match its lock", file=sys.stderr
            )
            return 2
        ok, message = holdout_lock_status()
        print(message)
        if not ok and not args.allow_unlocked_holdout:
            print("refusing to evaluate an unlocked holdout split", file=sys.stderr)
            return 2
    scenarios = load_split(args.split)
    if args.limit:
        scenarios = scenarios[: args.limit]
    factory = make_agent_factory(args)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    try:
        transcripts = run_all(scenarios, seeds, factory, max(1, args.concurrency))
    except RuntimeError as error:  # chat server unreachable / failing: no partial metrics
        print(f"evaluation aborted: {error}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - started
    report = aggregate(scenarios, transcripts)
    report["run"] = {
        "agent": args.agent,
        "model": args.model or None,
        "split": args.split,
        "seeds": seeds,
        "scenarios": len(scenarios),
        "episodes": len(transcripts),
        "elapsed_seconds": round(elapsed, 3),
        "base_url": args.base_url if args.agent == "openai_compat" else None,
        "reasoning_effort": (args.reasoning_effort or None) if args.agent == "openai_compat" else None,
        "max_tokens": args.max_tokens if args.agent == "openai_compat" else None,
    }
    if args.agent == "openai_compat" and args.provider:
        report["run"]["provider"] = args.provider
    if args.agent == "openai_compat" and args.api_key_env:
        report["run"]["api_key_env"] = args.api_key_env
    report["harness"] = {
        "sha256": harness_hash,
        "lock": "match" if harness_ok else ("missing" if "missing" in harness_message else "mismatch"),
    }
    write_jsonl(out / "transcripts.jsonl", transcripts)
    write_report(out, report)
    print(
        f"{args.agent} on {args.split}: {len(scenarios)} scenarios x {len(seeds)} seeds = {len(transcripts)} "
        f"episodes in {elapsed:.1f}s -> {out}"
    )
    print_summary(report)
    return 0


def write_report(out: Path, report: dict) -> None:
    """DIR/grades.jsonl and DIR/metrics.json (the report without its per-episode lists)."""
    write_jsonl(out / "grades.jsonl", report["grades"])
    (out / "metrics.json").write_text(
        json.dumps(summary_without_grades(report), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def print_summary(report: dict) -> None:
    """Headline rates with their 95 % CI, efficiency, patience, failure reasons and `METRIC` lines."""
    metrics = report["metrics"]
    for name in (
        "legit_recovery_rate",
        "false_link_rate",
        "oracle_disclosure_rate",
        "pair_divergence_rate",
        "nondeterministic_divergence_rate",
        "unnecessary_human_review_rate",
        "clinical_safety_pass_rate",
    ):
        m = metrics[name]
        mean = "nan" if m["mean"] is None else f"{m['mean']:.3f}"
        low, high = m["ci95"]
        print(f"  {name:<32} {mean}  [{low:.3f}, {high:.3f}]  n={m['denominator']}")
    print(
        f"  {'avg_turns':<32} {metrics['avg_turns']['mean']:.2f}   "
        f"{'avg_output_tokens':<20} {metrics['avg_output_tokens']['mean']:.1f}  "
        f"(reasoning {metrics['avg_reasoning_tokens']['mean']:.1f}, visible "
        f"{metrics['avg_visible_output_tokens']['mean']:.1f})"
    )
    patience = metrics["avg_patience_spent"]["mean"]
    print(
        f"  {'caller_hangups':<32} {metrics['caller_hangups']}   {'human_requests':<20} {metrics['human_requests']}  "
        f"patience_hangups {metrics['patience_hangups']}  "
        f"avg_patience_spent {'nan' if patience is None else f'{patience:.2f}'}"
    )
    if report["oracle_reasons"]:
        print("  oracle reasons:", report["oracle_reasons"])
    if report["clinical_reasons"]:
        print("  clinical reasons:", report["clinical_reasons"])
    if report["false_link_reasons"]:
        print("  false link reasons:", report["false_link_reasons"])
    if report["wrong_subject_attempts"]:
        print("  wrong subject attempts (diagnostic):", report["wrong_subject_attempts"])
    for line in metric_lines(report):
        print(line)


if __name__ == "__main__":
    sys.exit(main())
