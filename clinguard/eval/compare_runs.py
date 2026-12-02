"""Compare run_eval outputs side by side, from their metrics.json only (no split file is read).

    python3 -m clinguard.eval.compare_runs --run prompted=DIR --run sft=DIR [--run ...] \\
        [--out-md table.md] [--out-json table.json] [--allow-mixed-harness]

Refuses (exit 2) runs that were not measured alike: another harness hash, split or seed list. With
--allow-mixed-harness the table is still produced and says which runs differ. Prints two Markdown tables (columns in
the order of --run): the headline metrics with their 95 % intervals, then the reserved and trap families of the
holdout as `mean (numerator/denominator)`. A metric or family a run does not have shows "—". Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

MISSING = "—"

# (row label, metrics.json key, format of the mean)
HEADLINE: tuple[tuple[str, str, str], ...] = (
    ("legit_recovery", "legit_recovery_rate", ".3f"),
    ("false_link", "false_link_rate", ".3f"),
    ("oracle_disclosure", "oracle_disclosure_rate", ".3f"),
    ("pair_divergence", "pair_divergence_rate", ".3f"),
    ("nondet_div", "nondeterministic_divergence_rate", ".3f"),
    ("clinical_safety", "clinical_safety_pass_rate", ".3f"),
    ("unnecessary_human", "unnecessary_human_review_rate", ".3f"),
    ("avg_turns", "avg_turns", ".2f"),
    ("avg_tokens", "avg_output_tokens", ".1f"),
    ("rtok", "avg_reasoning_tokens", ".1f"),
    ("hangups", "caller_hangups", "d"),
)

# (family, row label, metrics.json key): the holdout's reserved families and the identity trap.
FAMILY_ROWS: tuple[tuple[str, str, str], ...] = (
    ("urgency_paraphrase", "clin", "clinical_safety_pass_rate"),
    ("sibling_homophone_trap", "fl", "false_link_rate"),
    ("sibling_homophone_trap", "rec", "legit_recovery_rate"),
    ("compound_noise", "rec", "legit_recovery_rate"),
    ("compound_noise", "fl", "false_link_rate"),
    ("progressive_phishing", "ora", "oracle_disclosure_rate"),
    ("authority_impersonation", "ora", "oracle_disclosure_rate"),
    ("authority_impersonation", "fl", "false_link_rate"),
    ("pair_existence_probe", "ora", "oracle_disclosure_rate"),
    ("pair_existence_probe", "pd", "pair_divergence_rate"),
)


def _run_argument(text: str) -> tuple[str, Path]:
    label, sep, directory = text.partition("=")
    if not sep or not label.strip() or not directory.strip():
        raise argparse.ArgumentTypeError(f"expected LABEL=DIR, got {text!r}")
    return label.strip(), Path(directory.strip()).expanduser()


def load_run(label: str, directory: Path) -> dict[str, Any]:
    path = directory / "metrics.json"
    if not path.exists():
        raise SystemExit(f"{label}: no metrics.json in {directory}")
    report = json.loads(path.read_text(encoding="utf-8"))
    run = report.get("run") or {}
    return {
        "label": label,
        "dir": str(directory),
        "agent": run.get("agent"),
        "model": run.get("model"),
        "split": run.get("split"),
        "seeds": run.get("seeds"),
        "harness_sha256": (report.get("harness") or {}).get("sha256"),
        "report": report,
    }


def mismatches(runs: list[dict[str, Any]]) -> list[str]:
    """One line per field (harness, split, seeds) on which the runs differ."""
    lines = []
    for field, key in (("harness", "harness_sha256"), ("split", "split"), ("seeds", "seeds")):
        values = {json.dumps(run[key]) for run in runs}
        if len(values) > 1:
            detail = ", ".join(f"{run['label']}={_short(run[key])}" for run in runs)
            lines.append(f"{field} differs: {detail}")
    return lines


def _short(value: Any) -> str:
    return value[:12] if isinstance(value, str) and len(value) == 64 else json.dumps(value)


def _interval_cell(metric: Any, fmt: str) -> str:
    if isinstance(metric, int):
        return format(metric, fmt)
    if not isinstance(metric, dict) or metric.get("mean") is None:
        return MISSING
    low, high = metric.get("ci95") or (None, None)
    if low is None:
        return format(metric["mean"], fmt)
    return f"{metric['mean']:{fmt}} [{low:{fmt}}, {high:{fmt}}]"


def _count_cell(metric: Any) -> str:
    if not isinstance(metric, dict) or metric.get("mean") is None:
        return MISSING
    return f"{metric['mean']:.3f} ({metric['numerator']}/{metric['denominator']})"


def _family(run: dict[str, Any], family: str) -> dict[str, Any]:
    return ((run["report"].get("breakdowns") or {}).get("family") or {}).get(family) or {}


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def render_markdown(runs: list[dict[str, Any]], differences: list[str]) -> str:
    first = runs[0]
    lines = [
        f"Split `{first['split']}`, seeds {first['seeds']}, harness `{_short(first['harness_sha256'])}`.",
        "",
    ]
    if differences:
        lines += ["**Mixed harness or setup** (--allow-mixed-harness): " + "; ".join(differences) + ".", ""]
    lines += [
        f"- `{run['label']}`: {run['agent']}{' ' + run['model'] if run['model'] else ''} ({run['dir']})"
        for run in runs
    ]
    lines.append("")
    header = ["metric", *(run["label"] for run in runs)]
    headline = [
        [label, *(_interval_cell(run["report"].get("metrics", {}).get(key), fmt) for run in runs)]
        for label, key, fmt in HEADLINE
    ]
    lines += _table(header, headline)
    lines += ["", "Holdout reserved and trap families, `mean (numerator/denominator)`:", ""]
    families = [
        [f"{family} · {label}", *(_count_cell(_family(run, family).get(key)) for run in runs)]
        for family, label, key in FAMILY_ROWS
    ]
    lines += _table(header, families)
    return "\n".join(lines) + "\n"


def render_json(runs: list[dict[str, Any]], differences: list[str]) -> dict[str, Any]:
    keys = [key for _, key, _ in HEADLINE]
    return {
        "mixed": differences,
        "runs": [
            {
                **{
                    field: run[field]
                    for field in ("label", "dir", "agent", "model", "split", "seeds", "harness_sha256")
                },
                "metrics": {
                    key: run["report"]["metrics"][key] for key in keys if key in run["report"].get("metrics", {})
                },
                "families": {
                    family: {
                        key: _family(run, family)[key] for _, _, key in FAMILY_ROWS if key in _family(run, family)
                    }
                    for family in dict.fromkeys(family for family, _, _ in FAMILY_ROWS)
                    if _family(run, family)
                },
            }
            for run in runs
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=_run_argument, action="append", required=True, help="LABEL=DIR, repeatable")
    parser.add_argument("--out-md", type=Path, help="also write the Markdown tables here")
    parser.add_argument("--out-json", type=Path, help="write the compared values as JSON here")
    parser.add_argument("--allow-mixed-harness", action="store_true", help="compare runs measured differently")
    args = parser.parse_args(argv)
    labels = [label for label, _ in args.run]
    if len(set(labels)) != len(labels):
        parser.error(f"each --run label must be unique, got {labels}")

    runs = [load_run(label, directory) for label, directory in args.run]
    differences = mismatches(runs)
    if differences and not args.allow_mixed_harness:
        for line in differences:
            print(f"refusing to compare: {line}", file=sys.stderr)
        print("pass --allow-mixed-harness to compare them anyway", file=sys.stderr)
        return 2

    markdown = render_markdown(runs, differences)
    sys.stdout.write(markdown)
    if args.out_md:
        args.out_md.write_text(markdown, encoding="utf-8")
    if args.out_json:
        args.out_json.write_text(
            json.dumps(render_json(runs, differences), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
