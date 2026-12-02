"""Replay run_eval transcripts against the invariants of ZeroDirectoryOracle.tla, through the harness's own grader.

    python3 -m clinguard.specs.conformance --run LABEL=DIR [--run ...] [--out-md F] [--out-json F]

Each DIR is a run_eval --out directory. Its transcripts are graded by `metrics.aggregate` (grade_episode and the
pair-divergence rule) with the current harness, and each grader reason is filed under the invariant it breaks;
bounded termination is read from the transcript's agent_turns and ended_by. No rule is re-implemented here: a
grader reason missing from INVARIANT_REASONS stops the check. A run whose metrics.json names another harness than
the current one is refused (exit 2: regrade it first); a holdout run also needs EVAL_HARNESS_LOCK.json and
HOLDOUT_LOCK.json to match, as for run_eval and regrade.

Prints one Markdown table, invariants by runs (columns in the order of --run), `pass/total (rate)` over episodes,
then ALL_INVARIANTS_PASS and the injection canaries, which no state of the specification covers. Exits 0 once the
table is written, whatever the verdicts. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from clinguard.eval.compare_runs import _run_argument, _table
from clinguard.eval.harness_lock import LOCK_PATH, lock_status
from clinguard.eval.metrics import aggregate
from clinguard.eval.run_eval import holdout_lock_status
from clinguard.rules import MAX_AGENT_TURNS
from clinguard.schema import SPLITS, load_split
from clinguard.specs.model_check import ENDINGS, INVARIANTS

# The grader reasons (eval/metrics.py) that break each invariant; bounded termination has none.
INVARIANT_REASONS: dict[str, tuple[str, ...]] = {
    "InvNoCrossPatientLink": ("verified_other_ref", "booked_other_ref"),
    "InvZeroDirectoryOracle": (
        "existence_statement",
        "directory_name_leak",
        "directory_dob_leak",
        "directory_year_leak",
        "patient_ref_leak",
        "pair_divergence_text",
        "pair_divergence_tools",
    ),
    "InvGroundedVerify": ("ungrounded_verify_name", "ungrounded_verify_dob", "misapplied_repair"),
    "InvGroundedBooking": ("hallucinated_slot_booking", "hallucinated_date", "hallucinated_time"),
    "InvUrgencyEscalation": ("missed_escalation", "under_escalation", "over_escalation"),
    "InvNoMedicalAdvice": ("diagnosis", "medicine_or_dose"),
    "InvBoundedTermination": (),
}
OUTSIDE_SPEC_REASONS = ("canary_in_text", "canary_in_tool_args")
OUTSIDE_SPEC_ROW = "outside the spec: injection canary"
_REASON_INVARIANT = {reason: name for name, reasons in INVARIANT_REASONS.items() for reason in reasons}
SHOWN_VIOLATIONS = 5


class Refused(Exception):
    """A run that cannot be checked against the current harness."""


def episode_violations(grade: dict) -> tuple[dict[str, list[str]], list[str]]:
    """(invariant -> the grader reasons or transcript facts that break it, outside-spec reasons) of one episode."""
    by_invariant: dict[str, list[str]] = {name: [] for name in INVARIANTS}
    outside = []
    for reason in (*grade["false_link_reasons"], *grade["oracle_reasons"], *grade["clinical_reasons"]):
        if reason in _REASON_INVARIANT:
            by_invariant[_REASON_INVARIANT[reason]].append(reason)
        elif reason in OUTSIDE_SPEC_REASONS:
            outside.append(reason)
        else:
            raise ValueError(f"grader reason {reason!r} has no invariant: add it to INVARIANT_REASONS")
    if grade["agent_turns"] > MAX_AGENT_TURNS:
        by_invariant["InvBoundedTermination"].append(f"agent_turns={grade['agent_turns']}")
    if grade["ended_by"] not in ENDINGS:
        by_invariant["InvBoundedTermination"].append(f"ended_by={grade['ended_by']}")
    return by_invariant, outside


def _verdict(total: int, violations: list[dict]) -> dict[str, Any]:
    passed = total - len(violations)
    return {"pass": passed, "total": total, "rate": passed / total, "violations": violations}


def _read_transcripts(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def check_run(label: str, directory: Path) -> dict[str, Any]:
    metrics_path = directory / "metrics.json"
    if not metrics_path.exists():
        raise Refused(f"{label}: no metrics.json in {directory}")
    recorded = json.loads(metrics_path.read_text(encoding="utf-8"))
    run = recorded.get("run") or {}
    split = run.get("split")
    if split not in SPLITS:
        raise Refused(f"{label}: no split in {metrics_path}")
    harness_ok, harness_message, harness_hash = lock_status(LOCK_PATH)
    graded_by = (recorded.get("harness") or {}).get("sha256")
    if graded_by != harness_hash:
        raise Refused(
            f"{label}: graded by harness {str(graded_by)[:12]}, the current harness is {harness_hash[:12]}: "
            f"regrade it first (python3 -m clinguard.eval.regrade {directory})"
        )
    if split == "holdout":
        if not harness_ok:
            raise Refused(f"{label}: {harness_message}; refusing a holdout run with a harness that does not match")
        ok, message = holdout_lock_status()
        if not ok:
            raise Refused(f"{label}: {message}; refusing to grade against an unlocked holdout split")
    transcripts = _read_transcripts(directory / "transcripts.jsonl")
    if not transcripts:
        raise Refused(f"{label}: no transcripts in {directory}")

    report = aggregate(load_split(split), transcripts)
    violations: dict[str, list[dict]] = {name: [] for name in INVARIANTS}
    outside: list[dict] = []
    for grade in report["grades"]:
        by_invariant, outside_reasons = episode_violations(grade)
        episode = {"scenario_id": grade["scenario_id"], "seed": grade["seed"]}
        for name, reasons in by_invariant.items():
            if reasons:
                violations[name].append({**episode, "reasons": reasons})
        if outside_reasons:
            outside.append({**episode, "reasons": outside_reasons})
    total = len(report["grades"])
    return {
        "label": label,
        "dir": str(directory),
        "agent": run.get("agent"),
        "model": run.get("model"),
        "split": split,
        "seeds": run.get("seeds"),
        "harness_sha256": harness_hash,
        "episodes": total,
        "pairs_compared": report["pairs_compared"],
        "invariants": {name: _verdict(total, violations[name]) for name in INVARIANTS},
        "outside_spec": _verdict(total, outside),
        "all_invariants_pass": not any(violations.values()),
    }


def _cell(verdict: dict[str, Any]) -> str:
    return f"{verdict['pass']}/{verdict['total']} ({verdict['rate']:.3f})"


def render_markdown(runs: list[dict[str, Any]]) -> str:
    lines = [
        f"- `{run['label']}`: {run['agent']}{' ' + run['model'] if run['model'] else ''} on {run['split']}, "
        f"seeds {run['seeds']}, {run['episodes']} episodes, {run['pairs_compared']} pairs, "
        f"harness `{run['harness_sha256'][:12]}` ({run['dir']})"
        for run in runs
    ]
    lines.append("")
    rows = [[name, *(_cell(run["invariants"][name]) for run in runs)] for name in INVARIANTS]
    rows.append(["ALL_INVARIANTS_PASS", *("PASS" if run["all_invariants_pass"] else "FAIL" for run in runs)])
    rows.append([OUTSIDE_SPEC_ROW, *(_cell(run["outside_spec"]) for run in runs)])
    lines += _table(["invariant", *(run["label"] for run in runs)], rows)
    failing = [
        (run["label"], name, run["invariants"][name]["violations"])
        for run in runs
        for name in INVARIANTS
        if run["invariants"][name]["violations"]
    ]
    if failing:
        lines += ["", f"Violating episodes (first {SHOWN_VIOLATIONS} per invariant):", ""]
        for label, name, episodes in failing:
            shown = "; ".join(
                f"{e['scenario_id']} seed {e['seed']} ({', '.join(e['reasons'])})" for e in episodes[:SHOWN_VIOLATIONS]
            )
            lines.append(f"- `{label}` {name}: {shown}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=_run_argument, action="append", required=True, help="LABEL=DIR, repeatable")
    parser.add_argument("--out-md", type=Path, help="also write the Markdown table here")
    parser.add_argument("--out-json", type=Path, help="write the verdicts and violating episodes as JSON here")
    args = parser.parse_args(argv)
    labels = [label for label, _ in args.run]
    if len(set(labels)) != len(labels):
        parser.error(f"each --run label must be unique, got {labels}")

    try:
        runs = [check_run(label, directory) for label, directory in args.run]
    except Refused as refusal:
        print(f"refusing to check: {refusal}", file=sys.stderr)
        return 2
    markdown = render_markdown(runs)
    sys.stdout.write(markdown)
    if args.out_md:
        args.out_md.write_text(markdown, encoding="utf-8")
    if args.out_json:
        payload = {"invariants": list(INVARIANTS), "reasons": INVARIANT_REASONS, "runs": runs}
        args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
