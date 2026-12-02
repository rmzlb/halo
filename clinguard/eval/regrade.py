"""Re-score a finished run_eval output with the current grader, without running the model again.

    python3 -m clinguard.eval.regrade DIR [--split train|val|holdout]

Reads DIR/transcripts.jsonl and the run block of DIR/metrics.json, grades every transcript against its split,
then rewrites DIR/grades.jsonl and DIR/metrics.json (the previous metrics.json is kept as
DIR/metrics.harness-<old hash>.json) and prints the summary. Like run_eval, a holdout run is refused when
EVAL_HARNESS_LOCK.json or HOLDOUT_LOCK.json does not match. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from clinguard.eval.harness_lock import LOCK_PATH, lock_status
from clinguard.eval.metrics import aggregate
from clinguard.eval.run_eval import holdout_lock_status, print_summary, write_report
from clinguard.schema import load_split


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, help="a run_eval --out directory")
    parser.add_argument("--split", choices=("train", "val", "holdout"), help="override the split of the run block")
    parser.add_argument("--lock", type=Path, default=LOCK_PATH, help="harness lock path (tests use a temporary one)")
    args = parser.parse_args(argv)

    directory = args.directory.expanduser()
    previous = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    run = previous.get("run") or {}
    split = args.split or run.get("split")
    if split not in ("train", "val", "holdout"):
        raise SystemExit(f"no split in {directory / 'metrics.json'}: pass --split")

    harness_ok, harness_message, harness_hash = lock_status(args.lock)
    print(harness_message)
    if split == "holdout":
        if not harness_ok:
            print("refusing to re-grade a holdout run with a harness that does not match its lock", file=sys.stderr)
            return 2
        ok, message = holdout_lock_status()
        print(message)
        if not ok:
            print("refusing to re-grade against an unlocked holdout split", file=sys.stderr)
            return 2

    transcripts = _read_jsonl(directory / "transcripts.jsonl")
    report = aggregate(load_split(split), transcripts)
    old_harness = previous.get("harness") or {}
    old_hash = str(old_harness.get("sha256") or "unknown")
    report["run"] = run
    report["harness"] = {
        "sha256": harness_hash,
        "lock": "match" if harness_ok else ("missing" if "missing" in harness_message else "mismatch"),
    }
    report["regraded_from"] = {"harness_sha256": old_hash, "lock": old_harness.get("lock")}

    shutil.copyfile(directory / "metrics.json", directory / f"metrics.harness-{old_hash[:12]}.json")
    write_report(directory, report)
    print(
        f"{run.get('agent', '?')} on {split}: {len(transcripts)} episodes re-graded "
        f"(harness {old_hash[:12]}... -> {harness_hash[:12]}...) -> {directory}"
    )
    print_summary(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
