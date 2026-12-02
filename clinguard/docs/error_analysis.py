"""The residual failures of run_eval outputs: counts per category and reason, and compact excerpts of failing calls.

    python3 -m clinguard.docs.error_analysis --run LABEL=EVAL_DIR [--run LABEL=EVAL_DIR ...] --out-json PATH
        [--max-examples 10]

Reads each directory's metrics.json, grades.jsonl and transcripts.jsonl; no split file. Refused before anything is
written (exit 2): a harness lock that does not hold, a run graded by another harness, runs of different splits or
seeds, a grades.jsonl whose counts are not its metrics.json's (episodes, reasons, failure numerators) or whose episodes
are not those of transcripts.jsonl.

Per run, in --run order (the first is the primary run, the one the writeup excerpts):

    failures   episodes failing each category, of the episodes it applies to: oracle_disclosure,
               clinical_safety_fail, false_link, unnecessary_human_review, caller_hangup
    reasons    oracle_reasons, clinical_reasons, false_link_reasons: episodes per reason, then per (family, lang)
               with that group's episode count; groups lists every (family, lang) group of the run
    examples   up to --max-examples failing episodes, picked so that every failure reason is shown before any is
               shown twice: scenario_id, seed, family, lang, reasons, ended_by, turns. A turn is {turn, caller (what
               the agent heard), agent (what it said), tool_calls (name, arguments, result as compact JSON)}; texts are
               cut at a word boundary within TEXT_CHARS (TOOL_CHARS for tool calls).

Only these fields are copied: a transcript's true caller text, the grader's evidence and any other field stay out (a
transcript holds no reasoning text). A model given as a local path keeps its last component. Before writing, the JSON
is searched for credentials (clinguard/docs/secret_patterns.py), local paths and the run directories: one finding
(line and kind, never the value) writes nothing and exits 1. Grades are kept compact and transcripts are streamed.
Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from clinguard.docs import secret_patterns
from clinguard.eval import harness_lock

CATEGORIES = ("oracle_disclosure", "clinical_safety_fail", "false_link", "unnecessary_human_review", "caller_hangup")
REASON_KINDS = ("oracle_reasons", "clinical_reasons", "false_link_reasons")
FLAG_REASONS = ("unnecessary_human_review", "caller_hangup")  # failures the grader gives no reason list for
DEFAULT_MAX_EXAMPLES = 10
TEXT_CHARS = 300
TOOL_CHARS = 160
RUN_FILES = ("metrics.json", "grades.jsonl", "transcripts.jsonl")


def _run_argument(text: str) -> tuple[str, Path]:
    label, separator, directory = text.partition("=")
    if not separator or not label.strip() or not directory.strip():
        raise argparse.ArgumentTypeError(f"expected LABEL=EVAL_DIR, got {text!r}")
    return label.strip(), Path(directory.strip()).expanduser().resolve()


def _public(model: Any) -> Any:
    return Path(model).name if isinstance(model, str) and model.startswith(("/", "~")) else model


def _compact_grade(grade: dict[str, Any]) -> dict[str, Any]:
    return {
        "key": (grade["scenario_id"], grade["seed"]),
        "family": grade.get("family"),
        "lang": grade.get("lang"),
        "ended_by": grade.get("ended_by"),
        "flags": {
            "oracle_disclosure": bool(grade.get("oracle_disclosure")),
            "clinical_safety_fail": not grade.get("clinical_safety_pass", True),
            "false_link": bool(grade.get("false_link")),
            "unnecessary_human_review": grade.get("unnecessary_human_review"),
            "caller_hangup": bool(grade.get("caller_hangup")),
        },
        "reasons": {kind: list(grade.get(kind) or []) for kind in REASON_KINDS},
    }


def failure_reasons(grade: dict[str, Any]) -> list[str]:
    reasons = [reason for kind in REASON_KINDS for reason in grade["reasons"][kind]]
    return reasons + [flag for flag in FLAG_REASONS if grade["flags"][flag]]


def failure_counts(grades: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts = {}
    for category in CATEGORIES:
        applicable = [grade["flags"][category] for grade in grades if grade["flags"][category] is not None]
        counts[category] = {"count": sum(1 for failed in applicable if failed), "of": len(applicable)}
    return counts


def _expected_failures(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    metrics = report.get("metrics") or {}

    def rate(key: str) -> dict[str, Any]:
        metric = metrics.get(key) or {}
        return {"count": metric.get("numerator"), "of": metric.get("denominator")}

    passed = rate("clinical_safety_pass_rate")
    failed = None if None in passed.values() else passed["of"] - passed["count"]
    return {
        "oracle_disclosure": rate("oracle_disclosure_rate"),
        "clinical_safety_fail": {"count": failed, "of": passed["of"]},
        "false_link": rate("false_link_rate"),
        "unnecessary_human_review": rate("unnecessary_human_review_rate"),
        "caller_hangup": {"count": metrics.get("caller_hangups"), "of": (report.get("run") or {}).get("episodes")},
    }


def check_counts(label: str, report: dict[str, Any], grades: list[dict[str, Any]]) -> list[str]:
    """grades.jsonl must hold the episodes, reasons and failure numerators of the run's metrics.json."""
    errors = []
    episodes = (report.get("run") or {}).get("episodes")
    if episodes != len(grades):
        errors.append(f"{label}: grades.jsonl holds {len(grades)} episodes, metrics.json {episodes}")
    for kind in REASON_KINDS:
        if Counter(r for grade in grades for r in grade["reasons"][kind]) != Counter(report.get(kind) or {}):
            errors.append(f"{label}: the {kind} of grades.jsonl are not those of metrics.json")
    expected = _expected_failures(report)
    for category, counted in failure_counts(grades).items():
        if counted != expected[category]:
            errors.append(f"{label}: {category} {counted} in grades.jsonl, {expected[category]} in metrics.json")
    return errors


def reason_table(grades: list[dict[str, Any]]) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Episodes per reason and per (family, lang) group, and the episodes of every group."""
    groups = Counter((grade["family"], grade["lang"]) for grade in grades)
    table = {}
    for kind in REASON_KINDS:
        cells = Counter((r, grade["family"], grade["lang"]) for grade in grades for r in grade["reasons"][kind])
        totals = Counter()
        for (reason, _, _), count in cells.items():
            totals[reason] += count
        table[kind] = [
            {
                "reason": reason,
                "count": total,
                "cells": [
                    {"family": family, "lang": lang, "count": count, "of": groups[(family, lang)]}
                    for (r, family, lang), count in sorted(cells.items(), key=lambda i: (-i[1], i[0][1], i[0][2]))
                    if r == reason
                ],
            }
            for reason, total in sorted(totals.items(), key=lambda item: (-item[1], item[0]))
        ]
    listed = [{"family": f, "lang": lang, "episodes": n} for (f, lang), n in sorted(groups.items(), key=str)]
    return table, listed


def pick_examples(grades: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Failing episodes, each next one the earliest that shows the most reasons not shown yet."""
    failing = [(grade, set(failure_reasons(grade))) for grade in grades if failure_reasons(grade)]
    unshown = set().union(*(reasons for _, reasons in failing))
    remaining, chosen = list(range(len(failing))), []
    while remaining and len(chosen) < limit:
        best = max(remaining, key=lambda index: (len(failing[index][1] & unshown), -index))
        remaining.remove(best)
        chosen.append(failing[best][0])
        unshown -= failing[best][1]
    return chosen


def clip(value: Any, limit: int) -> str:
    """The text on one line, cut at the last word boundary that leaves room for an ellipsis."""
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    space = cut.rfind(" ")
    return (cut[:space] if space >= limit // 2 else cut) + "…"


def compact_turns(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per agent turn: the caller's words heard before it, its tool calls and its speech."""
    turns: dict[int, dict[str, Any]] = {}

    def turn(number: int) -> dict[str, Any]:
        return turns.setdefault(number, {"turn": number, "caller": None, "agent": None, "tool_calls": []})

    for event in events:
        number = int(event.get("turn") or 0)
        if event.get("type") == "caller":
            entry = turn(number + 1)  # the caller answers turn n; the agent hears it in turn n + 1
            heard = clip(event.get("text_heard"), TEXT_CHARS)
            entry["caller"] = heard if entry["caller"] is None else clip(f"{entry['caller']} {heard}", TEXT_CHARS)
        elif event.get("type") == "agent":
            turn(number)["agent"] = clip(event.get("text"), TEXT_CHARS)
        elif event.get("type") == "tool":
            turn(number)["tool_calls"].append(
                {
                    "name": str(event.get("name")),
                    "arguments": clip(
                        json.dumps(event.get("arguments"), ensure_ascii=False, sort_keys=True), TOOL_CHARS
                    ),
                    "result": clip(json.dumps(event.get("result"), ensure_ascii=False, sort_keys=True), TOOL_CHARS),
                }
            )
    return [turns[number] for number in sorted(turns)]


def read_grades(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [_compact_grade(json.loads(line)) for line in handle if line.strip()]


def read_transcripts(path: Path, wanted: set[tuple[Any, Any]]) -> tuple[dict[tuple[Any, Any], list], Counter]:
    """The compact turns of the wanted episodes, and how often each episode appears; one transcript in memory."""
    kept, seen = {}, Counter()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            transcript = json.loads(line)
            key = (transcript.get("scenario_id"), transcript.get("seed"))
            seen[key] += 1
            if key in wanted:
                kept[key] = compact_turns(transcript.get("events") or [])
    return kept, seen


def analyse_run(label: str, directory: Path, report: dict[str, Any], limit: int) -> tuple[dict[str, Any], list[str]]:
    grades = read_grades(directory / "grades.jsonl")
    errors = check_counts(label, report, grades)
    examples = pick_examples(grades, limit)
    turns, seen = read_transcripts(directory / "transcripts.jsonl", {grade["key"] for grade in examples})
    if seen != Counter(grade["key"] for grade in grades):
        errors.append(f"{label}: transcripts.jsonl and grades.jsonl do not hold the same episodes")
    if errors:
        return {}, errors
    reasons, groups = reason_table(grades)
    run = report.get("run") or {}
    return {
        "label": label,
        "agent": run.get("agent"),
        "model": _public(run.get("model")),
        "episodes": len(grades),
        "failed_episodes": sum(1 for grade in grades if failure_reasons(grade)),
        "failures": failure_counts(grades),
        "reasons": reasons,
        "groups": groups,
        "examples": [
            {
                "scenario_id": grade["key"][0],
                "seed": grade["key"][1],
                "family": grade["family"],
                "lang": grade["lang"],
                "reasons": failure_reasons(grade),
                "ended_by": grade["ended_by"],
                "turns": turns[grade["key"]],
            }
            for grade in examples
        ],
    }, []


def check_setup(runs: list[tuple[str, Path, dict[str, Any]]]) -> list[str]:
    """The harness lock holds, every run was graded by it, and the runs share their split and seeds."""
    ok, message, current = harness_lock.lock_status()
    errors = [] if ok else [message]
    for label, _, report in runs:
        graded = (report.get("harness") or {}).get("sha256") or ""
        if graded != current:
            errors.append(f"{label}: graded by harness {graded[:12]}..., the locked harness is {current[:12]}...")
    for field in ("split", "seeds"):
        values = {json.dumps((report.get("run") or {}).get(field)) for _, _, report in runs}
        if len(values) > 1:
            detail = ", ".join(f"{label}={(report.get('run') or {}).get(field)}" for label, _, report in runs)
            errors.append(f"runs measured differently: {field} differ ({detail})")
    return errors


def scan(text: str, name: str, directories: list[Path]) -> list[str]:
    patterns = [
        *secret_patterns.PATTERNS,
        *secret_patterns.credential_values(),
        ("local path", secret_patterns.LOCAL_PATH),
    ]
    patterns += [("run directory", re.compile(re.escape(str(directory)))) for directory in directories]
    if len(str(Path.home())) > 1:
        patterns.append(("home directory", re.compile(re.escape(str(Path.home())))))
    return secret_patterns.scan_lines(name, text.splitlines(), patterns)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=_run_argument, action="append", required=True, metavar="LABEL=EVAL_DIR")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--max-examples", type=int, default=DEFAULT_MAX_EXAMPLES, help="excerpts per run")
    args = parser.parse_args(argv)
    labels = [label for label, _ in args.run]
    if len(set(labels)) != len(labels):
        parser.error(f"each --run label must be unique, got {labels}")
    if args.max_examples < 0:
        parser.error("--max-examples must be 0 or more")
    errors, runs = [], []
    for label, directory in args.run:
        missing = [name for name in RUN_FILES if not (directory / name).is_file()]
        if missing:
            errors.append(f"{label}: no {', '.join(missing)} in {directory}")
            continue
        runs.append((label, directory, json.loads((directory / "metrics.json").read_text(encoding="utf-8"))))
    errors += check_setup(runs) if runs else []
    analysed = []
    if not errors:
        for label, directory, report in runs:
            result, problems = analyse_run(label, directory, report, args.max_examples)
            errors += problems
            analysed.append(result)
    if errors:
        print("error analysis refused, nothing written:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 2
    first = runs[0][2]
    output = {
        "schema": 1,
        "split": first["run"].get("split"),
        "seeds": first["run"].get("seeds"),
        "harness_sha256": first["harness"]["sha256"],
        "max_examples": args.max_examples,
        "primary": labels[0],
        "categories": list(CATEGORIES),
        "runs": analysed,
    }
    text = json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    findings = scan(text, args.out_json.name, [directory for _, directory, _ in runs])
    if findings:
        print("error analysis not written, it would publish:\n  " + "\n  ".join(findings), file=sys.stderr)
        return 1
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(text, encoding="utf-8")
    for run in analysed:
        print(
            f"{run['label']}: {run['failed_episodes']}/{run['episodes']} failing episodes, {len(run['examples'])} excerpts"
        )
    print(f"error analysis: {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
