"""Harness lock (CONTRACT.md "Harness v1.1 / Lock"): a SHA-256 over the files that define the game and its grading.

    python3 -m clinguard.eval.harness_lock            # verify EVAL_HARNESS_LOCK.json, print the hashes, exit 1 on mismatch
    python3 -m clinguard.eval.harness_lock --write    # (re)write the lock: done once at freeze, never during tuning

`run_eval --split holdout` refuses to run when the lock does not match; every run records the harness hash in
metrics.json. Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from clinguard.schema import PACKAGE_DIR

HARNESS_FILES: tuple[str, ...] = (
    "schema.py",
    "rules.py",
    "data/directory.py",
    "data/asr_noise.py",
    "eval/textparse.py",
    "eval/phone_noise.py",
    "eval/simulator.py",
    "eval/episode.py",
    "eval/metrics.py",
)
LOCK_PATH = PACKAGE_DIR / "eval" / "EVAL_HARNESS_LOCK.json"
LOCK_VERSION = "1.1.1"


def file_hashes(package_dir: Path = PACKAGE_DIR) -> dict[str, str]:
    """SHA-256 of each harness file's bytes, keyed by its path relative to the package ('' when missing)."""
    hashes: dict[str, str] = {}
    for name in HARNESS_FILES:
        path = Path(package_dir) / name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""
    return hashes


def combined_hash(hashes: dict[str, str]) -> str:
    """One SHA-256 over 'name sha256' lines in HARNESS_FILES order: the harness hash recorded in metrics.json."""
    lines = "".join(f"{name} {hashes.get(name, '')}\n" for name in HARNESS_FILES)
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def write_lock(lock_path: Path = LOCK_PATH, package_dir: Path = PACKAGE_DIR) -> dict:
    hashes = file_hashes(package_dir)
    lock = {"version": LOCK_VERSION, "harness_sha256": combined_hash(hashes), "files": hashes}
    Path(lock_path).write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return lock


def lock_status(lock_path: Path = LOCK_PATH, package_dir: Path = PACKAGE_DIR) -> tuple[bool, str, str]:
    """(ok, message, current harness hash). ok only when the lock exists and every file hashes as recorded."""
    hashes = file_hashes(package_dir)
    current = combined_hash(hashes)
    lock_path = Path(lock_path)
    if not lock_path.exists():
        return False, f"harness lock missing: {lock_path} (current harness {current[:12]}...)", current
    try:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return False, f"harness lock unreadable: {error}", current
    recorded = str(lock.get("harness_sha256") or "")
    changed = sorted(
        name for name in HARNESS_FILES if (lock.get("files") or {}).get(name) != hashes[name] or not hashes[name]
    )
    if recorded == current and not changed:
        return True, f"harness lock OK ({current[:12]}...)", current
    detail = ", ".join(changed) if changed else "combined hash"
    return False, f"harness lock mismatch: {detail} (locked {recorded[:12]}..., current {current[:12]}...)", current


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write the lock from the current files (freeze step)")
    parser.add_argument("--lock", type=Path, default=LOCK_PATH, help="lock file path (tests use a temporary one)")
    parser.add_argument("--package-dir", type=Path, default=PACKAGE_DIR, help="package root holding the files")
    args = parser.parse_args(argv)
    for name, digest in file_hashes(args.package_dir).items():
        sys.stdout.write(f"{digest or '(missing)':<64}  {name}\n")
    if args.write:
        lock = write_lock(args.lock, args.package_dir)
        sys.stdout.write(f"harness lock written: {args.lock} ({lock['harness_sha256'][:12]}...)\n")
        return 0
    ok, message, _ = lock_status(args.lock, args.package_dir)
    (sys.stdout if ok else sys.stderr).write(message + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
