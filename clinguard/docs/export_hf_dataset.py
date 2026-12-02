"""The ClinGuard-RL dataset as a folder ready to upload to the Hugging Face Hub.

    python3 -m clinguard.docs.export_hf_dataset --out-dir DIR [--sft-transcripts RUN_DIR [--allow-partial-sft]]
        [--grpo-seeds 1]

Before anything is written: the harness files must hash as clinguard/eval/EVAL_HARNESS_LOCK.json records, the holdout
split as clinguard/data/HOLDOUT_LOCK.json records, and `verify_splits` must pass. The folder (outside the repository,
new or empty):

    data/scenarios/{train,val,holdout}.jsonl   the generated splits, byte for byte
    data/sft/train.jsonl                       export_sft over the transcripts of SFT_RUN_EVAL (deterministic_v11 on
                                               train, seed 1), the shipped supervised data
    data/grpo/{train,val}.jsonl                export_grpo prompt rows of the train and val splits (JSONL only)
    locks/                                     HOLDOUT_LOCK.json, EVAL_HARNESS_LOCK.json, whitecircle_policies.json
    README.md                                  clinguard/docs/DATASET_CARD.md, its frontmatter given the Hub's
                                               `configs:` (subsets scenarios, sft, grpo) and a table of the files
    manifest.json                              every file's bytes, SHA-256 and row count; the source commit, the
                                               locks' hashes, the SFT source and the GRPO seeds; no host path

The SFT transcripts are produced by run_eval unless --sft-transcripts names an existing run_eval directory, which must
be that run: same agent, split and seeds, the locked harness, and the whole split unless --allow-partial-sft. Every
file is then scanned for credentials (clinguard/docs/secret_patterns.py); a finding is reported by file, line and
pattern, and no manifest.json is written, so the folder does not pass as complete. The generators run as child
processes one after the other, which keeps each step's memory apart; this process streams files. Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from clinguard.docs import secret_patterns
from clinguard.eval import harness_lock, run_eval
from clinguard.schema import HOLDOUT_LOCK_PATH, split_path

REPO_ROOT = Path(__file__).resolve().parents[2]
CARD = REPO_ROOT / "clinguard" / "docs" / "DATASET_CARD.md"
POLICIES = REPO_ROOT / "clinguard" / "env" / "whitecircle_policies.json"
SFT_RUN_EVAL = ("--agent", "deterministic_v11", "--split", "train", "--seeds", "1")
SFT_SOURCE = {"agent": "deterministic_v11", "split": "train", "seeds": [1]}
DEFAULT_GRPO_SEEDS = "1"
SCENARIO_FILES = (("train", "train"), ("val", "val"), ("holdout", "holdout"))
CONFIGS = (
    (
        "scenarios",
        (
            ("train", "data/scenarios/train.jsonl"),
            ("validation", "data/scenarios/val.jsonl"),
            ("holdout", "data/scenarios/holdout.jsonl"),
        ),
    ),
    ("sft", (("train", "data/sft/train.jsonl"),)),
    ("grpo", (("train", "data/grpo/train.jsonl"), ("validation", "data/grpo/val.jsonl"))),
)


def _module(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False)


def _failure(step: str, result: subprocess.CompletedProcess[str]) -> str:
    detail = (result.stderr or result.stdout).strip().splitlines()[-3:]
    return f"{step} failed (exit {result.returncode}): " + " | ".join(detail)


def _lines(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_sources() -> list[str]:
    """Locks first, then verify_splits; an empty list means the splits may be published."""
    errors = []
    ok, message, _ = harness_lock.lock_status()
    if not ok:
        errors.append(message)
    ok, message = run_eval.holdout_lock_status()
    if not ok:
        errors.append(message)
    if errors:
        return errors
    result = _module("clinguard.data.verify_splits", "--json")
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError:
        return [_failure("verify_splits", result)]
    return [f"verify_splits: {violation}" for violation in report.get("violations", [])] or (
        [] if report.get("ok") else ["verify_splits did not pass"]
    )


def check_sft_run(directory: Path, allow_partial: bool) -> tuple[list[str], dict[str, Any]]:
    """The run_eval directory must be SFT_RUN_EVAL's run on the locked harness."""
    metrics_path = directory / "metrics.json"
    if not metrics_path.is_file():
        return [f"{directory.name}: no metrics.json, not a run_eval output"], {}
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    run = metrics.get("run") or {}
    errors = [
        f"SFT transcripts: {key} is {run.get(key)!r}, the shipped SFT data uses {expected!r}"
        for key, expected in SFT_SOURCE.items()
        if run.get(key) != expected
    ]
    current = harness_lock.lock_status()[2]
    if (metrics.get("harness") or {}).get("sha256") != current:
        errors.append(f"SFT transcripts: graded by another harness (current {current[:12]}...)")
    scenarios = _lines(split_path(SFT_SOURCE["split"]))
    if run.get("scenarios") != scenarios and not allow_partial:
        errors.append(
            f"SFT transcripts: {run.get('scenarios')} of the {scenarios} {SFT_SOURCE['split']} scenarios "
            "(--allow-partial-sft to publish a partial set)"
        )
    source = {**SFT_SOURCE, "scenarios": run.get("scenarios"), "episodes": run.get("episodes")}
    return errors, source


def _configs_yaml() -> list[str]:
    lines = ["configs:"]
    for index, (name, files) in enumerate(CONFIGS):
        lines.append(f"  - config_name: {name}")
        if index == 0:
            lines.append("    default: true")
        lines.append("    data_files:")
        for split, path in files:
            lines += [f"      - split: {split}", f"        path: {path}"]
    return lines


def readme(entries: list[dict[str, Any]]) -> str:
    card = CARD.read_text(encoding="utf-8")
    front, _, body = card.removeprefix("---\n").partition("\n---\n")
    table = ["| file | rows | bytes |", "|---|---|---|"]
    table += [f"| `{e['path']}` | {e.get('rows', '')} | {e['bytes']} |" for e in entries]
    files = "\n## Files\n\n" + "\n".join(table) + "\n\nSHA-256 of every file: `manifest.json`.\n"
    return "---\n" + front + "\n" + "\n".join(_configs_yaml()) + "\n---\n" + body.rstrip("\n") + "\n" + files


def _entry(out_dir: Path, path: Path) -> dict[str, Any]:
    entry: dict[str, Any] = {"path": path.relative_to(out_dir).as_posix(), "bytes": path.stat().st_size}
    entry["sha256"] = _sha256(path)
    if path.suffix == ".jsonl":
        entry["rows"] = _lines(path)
    return entry


def scan(out_dir: Path) -> list[str]:
    patterns = [*secret_patterns.PATTERNS, *secret_patterns.credential_values()]
    found = []
    for path in sorted(p for p in out_dir.rglob("*") if p.is_file()):
        with path.open(encoding="utf-8", errors="replace") as handle:
            found += secret_patterns.scan_lines(path.relative_to(out_dir).as_posix(), handle, patterns)
    return found


def _git(*args: str) -> str | None:
    result = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def build(out_dir: Path, transcripts: Path, source: dict[str, Any], grpo_seeds: str, work: Path) -> list[str]:
    """Write the folder; the credential findings, or [] once manifest.json is written."""
    for name, split in SCENARIO_FILES:
        target = out_dir / "data" / "scenarios" / f"{name}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(split_path(split), target)
    sft = out_dir / "data" / "sft" / "train.jsonl"
    sft.parent.mkdir(parents=True, exist_ok=True)
    result = _module("clinguard.env.export_sft", "--transcripts", str(transcripts), "--out", str(sft))
    if result.returncode != 0:
        return [_failure("export_sft", result)]
    counts = json.loads(result.stdout.strip().splitlines()[-1])
    source = {**source, "kept": counts["kept"], "dropped": counts["dropped"]}
    result = _module("clinguard.env.export_grpo", "--out-dir", str(work / "grpo"), "--seeds", grpo_seeds)
    if result.returncode != 0:
        return [_failure("export_grpo", result)]
    grpo = out_dir / "data" / "grpo"
    grpo.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(work / "grpo" / "train.jsonl", grpo / "train.jsonl")
    shutil.copyfile(work / "grpo" / "test.jsonl", grpo / "val.jsonl")  # export_grpo names Halo's val split "test"
    (out_dir / "locks").mkdir(exist_ok=True)
    for lock in (HOLDOUT_LOCK_PATH, harness_lock.LOCK_PATH, POLICIES):
        shutil.copyfile(lock, out_dir / "locks" / lock.name)
    entries = [_entry(out_dir, path) for path in sorted(p for p in out_dir.rglob("*") if p.is_file())]
    (out_dir / "README.md").write_text(readme(entries), encoding="utf-8")
    findings = scan(out_dir)
    if findings:
        return findings
    holdout_lock = json.loads(HOLDOUT_LOCK_PATH.read_text(encoding="utf-8"))
    manifest = {
        "schema": 1,
        "source_commit": _git("rev-parse", "HEAD"),
        "source_tree_clean": _git("status", "--porcelain") == "",
        "generator_version": holdout_lock.get("generator_version"),
        "master_seed": holdout_lock.get("master_seed"),
        "holdout_sha256": holdout_lock.get("sha256"),
        "harness_sha256": harness_lock.lock_status()[2],
        "sft_source": source,
        "grpo_seeds": [int(seed) for seed in grpo_seeds.split(",")],
        "files": sorted([*entries, _entry(out_dir, out_dir / "README.md")], key=lambda e: e["path"]),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True, help="new or empty, outside the repository")
    parser.add_argument("--sft-transcripts", type=Path, help="an existing run_eval output of SFT_RUN_EVAL")
    parser.add_argument("--allow-partial-sft", action="store_true", help="accept a run over part of the split")
    parser.add_argument("--grpo-seeds", default=DEFAULT_GRPO_SEEDS, help="comma-separated seeds of the GRPO rows")
    args = parser.parse_args(argv)
    out_dir = args.out_dir.expanduser().resolve()
    if out_dir.is_relative_to(REPO_ROOT):
        print(f"--out-dir must be outside the repository ({REPO_ROOT})", file=sys.stderr)
        return 2
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        print(f"--out-dir {out_dir} exists and is not empty", file=sys.stderr)
        return 2
    errors = check_sources()
    if errors:
        print("export refused, nothing written:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory(prefix="clinguard-export-") as tmp:
        work = Path(tmp)
        transcripts = args.sft_transcripts
        if transcripts is None:
            transcripts = work / "sft-run"
            print("running the SFT source calls: run_eval " + " ".join(SFT_RUN_EVAL))
            result = _module("clinguard.eval.run_eval", *SFT_RUN_EVAL, "--out", str(transcripts))
            if result.returncode != 0:
                print(_failure("run_eval", result), file=sys.stderr)
                return 1
        errors, source = check_sft_run(transcripts, args.allow_partial_sft)
        if errors:
            print("export refused, nothing written:\n  " + "\n  ".join(errors), file=sys.stderr)
            return 1
        out_dir.mkdir(parents=True, exist_ok=True)
        problems = build(out_dir, transcripts, source, args.grpo_seeds, work)
    if problems:
        print(
            f"export of {out_dir} incomplete, no manifest.json written:\n  " + "\n  ".join(problems), file=sys.stderr
        )
        return 1
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        print(f"{entry['path']}: {entry.get('rows', '-')} rows, {entry['bytes']} bytes")
    print(f"dataset folder ready: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
