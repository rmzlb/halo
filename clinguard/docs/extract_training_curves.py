"""Training curves out of Halo SFT and environmental GRPO logs: per-step series, eval points and a run summary.

    python3 -m clinguard.docs.extract_training_curves --run LABEL=LOG [--run LABEL=LOG ...] --out-json PATH

Halo prints each logged metrics dict as one Python literal, after tqdm's progress segments: a physical line holds
`\\r`-separated segments and the dict can follow an ANSI cursor sequence (`\\x1b[A{'eval_loss': ...}`). Each segment
is stripped of ANSI sequences and parsed when it is a whole dict (ast.literal_eval); a log line that merely contains a
dict is not one. A dict with `train_runtime` is the run summary, one with an `eval_` key an eval point, one with `loss`
a training step. Values are numbers in the output (Halo logs most of them as strings).

The step of a dict is the counter of the training progress bar: the bar whose counter rises strictly from one step
dict to the next (shard loading and eval bars do not). Without such a bar, steps follow the order of the step dicts
and the run says `"step_source": "log_order"`.

White Circle per-policy metrics are keyed by policy UUID in the logs; they are named from the policy list of
clinguard/configs/grpo_gemma4_env_whitecircle.yaml (`- <uuid> # <name>`), whose names must be the policies of
clinguard/env/whitecircle_policies.json. A UUID neither lists keeps its id and is reported under
`unresolved_policies`.

Summary: last step, runtime, train loss, rollouts and generation tokens, prefetch hit rate, skipped updates, the mean
White Circle scored fraction, the flagged fraction and the reasoning tokens over the first and the last five steps
(per policy too), and the calls White Circle scored: the new rollouts of each step and eval point (the cumulative
`async/total_rollouts` read in log order, so eval rollouts are not charged to the next step) times its scored
fraction. Runs are named by their label only; no path is written. Streams the logs line by line. Stdlib only.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from statistics import fmean
from typing import Any

from clinguard.configs.validate_configs import load_config
from clinguard.eval.compare_runs import MISSING, _run_argument, _table

REPO_ROOT = Path(__file__).resolve().parents[2]
WC_CONFIG = REPO_ROOT / "clinguard" / "configs" / "grpo_gemma4_env_whitecircle.yaml"
POLICY_TEXTS = REPO_ROOT / "clinguard" / "env" / "whitecircle_policies.json"
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-Z\\-_]")
PROGRESS = re.compile(r"(\d+)/(\d+) \[")
POLICY_LINE = re.compile(r"^\s*-\s*([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\s*#\s*(\S+)\s*$")
INTEGER = re.compile(r"-?\d+")
WC_PREFIX = "whitecircle/wc_policy/"
EDGE = 5  # steps averaged at each end of a run

STEP_FIELDS = (
    ("loss", "loss"),
    ("mean_token_accuracy", "mean_token_accuracy"),
    ("reward", "reward"),
    ("reward_env", "outcome/total_reward"),
    ("reward_wc", "reward/wc_policy"),
    ("wc_scored", "whitecircle/wc_policy/scored"),
    ("wc_flagged", "whitecircle/wc_policy/flagged"),
    ("oracle_disclosure", "outcome/oracle_disclosure"),
    ("false_link", "outcome/false_link"),
    ("clinical_safety_pass", "outcome/clinical_safety_pass"),
    ("legit_recovery", "outcome/legit_recovery"),
    ("reasoning_tokens", "outcome/reasoning_tokens"),
    ("output_tokens", "outcome/output_tokens"),
    ("is_masked_token_frac", "sampling/is_masked_token_frac"),
    ("update_skipped", "sampling/update_skipped"),
    ("async_total_rollouts", "async/total_rollouts"),
)


def policy_names(config_text: str | None = None, texts: dict[str, Any] | None = None) -> dict[str, str]:
    """White Circle policy UUID -> name, from the GRPO config's annotated policy list and the policy texts."""
    config_text = WC_CONFIG.read_text(encoding="utf-8") if config_text is None else config_text
    texts = json.loads(POLICY_TEXTS.read_text(encoding="utf-8")) if texts is None else texts
    names = dict(match.groups() for match in map(POLICY_LINE.match, config_text.splitlines()) if match)
    term = next(t for t in load_config(config_text)["rewards"] if t.get("source") == "whitecircle")
    known = sorted(policy["name"] for policy in texts["wc_policy"])
    if list(names) != list(term["policies"]) or sorted(names.values()) != known:
        raise ValueError(
            f"{WC_CONFIG.name} policies {sorted(names.values())} are not the policies of {POLICY_TEXTS.name} {known}"
        )
    return names


def _number(value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, str):
        return value
    text = value.strip()
    try:
        return int(text) if INTEGER.fullmatch(text) else float(text)
    except ValueError:
        return value


def _metrics(segment: str) -> dict[str, Any] | None:
    if not (segment.startswith("{") and segment.endswith("}")):
        return None
    try:
        value = ast.literal_eval(segment)
    except (ValueError, SyntaxError):
        return None
    return value if isinstance(value, dict) else None


def _kind(values: dict[str, Any]) -> str | None:
    if "train_runtime" in values:
        return "summary"
    if any(str(key).startswith("eval_") for key in values):
        return "eval"
    if "loss" in values:
        return "step"
    return None


def _policies(values: dict[str, Any], prefix: str, names: dict[str, str], unresolved: set[str]) -> dict[str, Any]:
    found = {}
    for key, value in values.items():
        if not key.startswith(prefix) or key[len(prefix) :] in ("scored", "flagged"):
            continue
        policy = key[len(prefix) :]
        if policy not in names:
            unresolved.add(policy)
        found[names.get(policy, policy)] = _number(value)
    return found


def _eval_point(values: dict[str, Any], names: dict[str, str], unresolved: set[str]) -> dict[str, Any]:
    point: dict[str, Any] = {
        key: _number(values[key]) for key in ("eval_reward", "eval_loss", "eval_mean_token_accuracy") if key in values
    }
    outcome = {key[len("eval_outcome/") :]: _number(v) for key, v in values.items() if key.startswith("eval_outcome/")}
    if outcome:
        point["outcome"] = outcome
    prefix = "eval_" + WC_PREFIX
    if any(key.startswith(prefix) for key in values):
        point["whitecircle"] = {
            "flagged": _number(values.get(prefix + "flagged")),
            "scored": _number(values.get(prefix + "scored")),
            "policies": _policies(values, prefix, names, unresolved),
        }
    return point


def _training_bar(snapshots: list[dict[int, int]]) -> int | None:
    """The progress-bar total whose counter rises strictly over the step dicts."""
    if not snapshots:
        return None
    candidates = []
    for total in snapshots[-1]:
        counters = [snapshot.get(total) for snapshot in snapshots]
        if None not in counters and all(b > a for a, b in zip(counters, counters[1:], strict=False)):
            candidates.append(total)
    return candidates[0] if len(candidates) == 1 else None


def _mean(values: list[Any]) -> float | None:
    numbers = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return fmean(numbers) if numbers else None


def _edge_means(steps: list[dict[str, Any]], field: str) -> tuple[float | None, float | None]:
    values = [step.get(field) for step in steps if step.get(field) is not None]
    return _mean(values[:EDGE]), _mean(values[-EDGE:])


def _scored_calls(events: list[tuple[int | None, float | None]]) -> float | None:
    """Σ new rollouts x scored fraction, over step and eval dicts in log order."""
    if not any(scored is not None for _, scored in events):
        return None
    total, previous = 0.0, 0
    for rollouts, scored in events:
        if rollouts is None:
            continue
        if scored is not None:
            total += (rollouts - previous) * scored
        previous = rollouts
    return round(total, 1)


def _summary(steps: list[dict[str, Any]], values: dict[str, Any], events) -> dict[str, Any]:
    flagged_first, flagged_last = _edge_means(steps, "wc_flagged")
    reasoning_first, reasoning_last = _edge_means(steps, "reasoning_tokens")
    names = sorted({name for step in steps for name in step.get("wc_policies") or {}})
    per_policy = {
        name: _edge_means([{"v": (s.get("wc_policies") or {}).get(name)} for s in steps], "v") for name in names
    }
    skipped = [step["update_skipped"] for step in steps if step.get("update_skipped") is not None]
    return {
        "steps": max((step["step"] for step in steps), default=None),
        "runtime_s": values.get("train_runtime"),
        "train_loss": values.get("train_loss"),
        "total_rollouts": values.get("async/total_rollouts"),
        "total_generation_tokens": values.get("async/total_generation_tokens"),
        "prefetch_hit_rate": values.get("async/prefetch_hit_rate"),
        "skipped_updates_total": sum(skipped) if skipped else None,
        "wc_scored_mean": _mean([step.get("wc_scored") for step in steps]),
        "wc_flagged_first5_mean": flagged_first,
        "wc_flagged_last5_mean": flagged_last,
        "wc_total_scored_calls": _scored_calls(events),
        "reasoning_tokens_first5_mean": reasoning_first,
        "reasoning_tokens_last5_mean": reasoning_last,
        "wc_policy_flagged_first5_mean": {name: means[0] for name, means in per_policy.items()},
        "wc_policy_flagged_last5_mean": {name: means[1] for name, means in per_policy.items()},
    }


def read_log(label: str, path: Path, names: dict[str, str] | None = None) -> dict[str, Any]:
    names = policy_names() if names is None else names
    counters: dict[int, int] = {}
    unresolved: set[str] = set()
    records: list[dict[str, Any]] = []
    snapshots: list[dict[int, int]] = []
    evals: list[tuple[dict[str, Any], dict[int, int], int]] = []
    events: list[tuple[int | None, float | None]] = []
    summary_values: dict[str, Any] = {}
    present: set[str] = set()
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            for raw in line.rstrip("\n").split("\r"):
                segment = ANSI.sub("", raw).strip()
                if not segment.startswith("{"):
                    progress = PROGRESS.search(segment)
                    if progress:
                        counters[int(progress.group(2))] = int(progress.group(1))
                    continue
                values = _metrics(segment)
                kind = _kind(values) if values is not None else None
                if kind is None:
                    continue
                rollouts = _number(values.get("async/total_rollouts"))
                if kind == "summary":
                    summary_values = {key: _number(value) for key, value in values.items()}
                elif kind == "eval":
                    evals.append((_eval_point(values, names, unresolved), dict(counters), len(records)))
                    events.append((rollouts, _number(values.get("eval_" + WC_PREFIX + "scored"))))
                else:
                    record = {field: _number(values[key]) for field, key in STEP_FIELDS if key in values}
                    present |= set(record)
                    policies = _policies(values, WC_PREFIX, names, unresolved)
                    if policies:
                        record["wc_policies"] = policies
                    records.append(record)
                    snapshots.append(dict(counters))
                    events.append((rollouts, record.get("wc_scored")))
    total = _training_bar(snapshots)
    fields = [field for field, _ in STEP_FIELDS if field in present]
    steps = []
    for index, (record, snapshot) in enumerate(zip(records, snapshots, strict=True), 1):
        step = {"step": snapshot[total] if total is not None else index, **{f: record.get(f) for f in fields}}
        if "wc_policies" in record:
            step["wc_policies"] = record["wc_policies"]
        steps.append(step)
    points = [
        {"step": snapshot.get(total) if total is not None else (before or None), **point}
        for point, snapshot, before in evals
    ]
    return {
        "label": label,
        "kind": "grpo" if "reward" in present else "sft",
        "step_source": "progress_bar" if total is not None else "log_order",
        "unresolved_policies": sorted(unresolved),
        "steps": steps,
        "evals": points,
        "summary": _summary(steps, summary_values, events),
    }


def _cell(value: Any, spec: str) -> str:
    return MISSING if value is None else format(value, spec)


def render(report: dict[str, Any]) -> str:
    header = ["run", "kind", "steps", "runtime s", "wc scored", "wc flagged first/last 5", "reasoning first/last 5"]
    rows = []
    for run in report["runs"]:
        s = run["summary"]
        rows.append(
            [
                run["label"],
                run["kind"],
                _cell(s["steps"], "d"),
                _cell(s["runtime_s"], ".0f"),
                _cell(s["wc_scored_mean"], ".3f"),
                f"{_cell(s['wc_flagged_first5_mean'], '.3f')} / {_cell(s['wc_flagged_last5_mean'], '.3f')}",
                f"{_cell(s['reasoning_tokens_first5_mean'], '.1f')} / {_cell(s['reasoning_tokens_last5_mean'], '.1f')}",
            ]
        )
    return "\n".join(_table(header, rows)) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=_run_argument, action="append", required=True, help="LABEL=LOG, repeatable")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)
    labels = [label for label, _ in args.run]
    if len(set(labels)) != len(labels):
        parser.error(f"each --run label must be unique, got {labels}")
    for label, path in args.run:
        if not path.is_file():
            parser.error(f"{label}: no log {path}")
    names = policy_names()
    report = {"schema": 1, "policies": names, "runs": [read_log(label, path, names) for label, path in args.run]}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
