"""Checks to pass before pushing the Halo Competition submission: exit 0 when green, 1 with the list of errors.

    python3 -m clinguard.docs.preflight_submission [--draft | --final] [--deny-list FILE ...]

--draft (default) is for every push of work in progress; --final for the public push with final_review: true.

1. competition/submission.yaml reads with the competition's YAML subset and keeps to the template of the Halo base
   commit (`git show <base_commit>:competition/submission.yaml`): no key the template does not have, each value of
   the template's type (a quoted number is an error), every value under `extra` a string. schema 1, track ft-gemma,
   base_commit 40 lowercase hex characters naming a commit of this repository, extra.model the base model. Every
   partner track needs its row in the writeup's Platforms used section (build_report's rows from
   clinguard/docs/platform.json, `other_platforms` included): a warning in --draft, an error in --final.
2. clinguard/data/HOLDOUT_LOCK.json and clinguard/eval/EVAL_HARNESS_LOCK.json are tracked and equal to HEAD, the
   holdout lock is well formed, and the harness files hash as locked. The holdout split itself is never opened:
   run_eval checks it against its lock before any holdout evaluation.
3. Tracked files (`git ls-files`): none over 10 MB, no dotenv file (.env, .env.<suffix>; .env.example and the like are templates). In the
   files the submission adds or changes since base_commit: no credential pattern (Hugging Face, White Circle,
   OpenAI-style, GitHub and AWS keys, private key blocks) and no value of a credential variable of this environment
   (a name ending in TOKEN, API_KEY, SECRET, PASSWORD or ACCESS_KEY); a finding names the file, the line and the
   pattern, never the value. Under clinguard/ and competition/: no internal note marker or working note, no local
   home path, no agent session path, and no entry of the --deny-list files (one name per line, `#` comments; kept
   outside the repository, since the names it holds must not be published).
4. --final only: final_review true; writeup an HTTPS address; finetune.checkpoint and finetune.dataset Hugging Face
   HTTPS addresses (the template's field for the model is `checkpoint`); finetune.post an X post address;
   result.baseline and result.value numbers. No POPULATE_FROM_COMPARE_RUNS marker in platform.json, MODEL_CARD.md or
   DATASET_CARD.md, no null in platform.json or in the cards' frontmatter.

Stdlib only; files are read one at a time.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from clinguard.configs.validate_configs import load_config
from clinguard.docs import build_report
from clinguard.eval import harness_lock

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "competition/submission.yaml"
HOLDOUT_LOCK = "clinguard/data/HOLDOUT_LOCK.json"
HARNESS_LOCK = "clinguard/eval/EVAL_HARNESS_LOCK.json"
DOCS = "clinguard/docs"
CARDS = ("MODEL_CARD.md", "DATASET_CARD.md")
MARKER = "POPULATE_FROM_COMPARE_RUNS"
TRACK = "ft-gemma"
MODEL = "google/gemma-4-26B-A4B-it"
MAX_FILE_BYTES = 10_000_000
NOTE_SCOPE = ("clinguard/", "competition/")
ENV_TEMPLATES = ("example", "sample", "template")
HEX40 = re.compile(r"[0-9a-f]{40}")
HF_URL = re.compile(r"https://huggingface\.co/\S+")
X_POST = re.compile(r"https://x\.com/\w+/status/\d+")
CREDENTIAL_VARIABLE = re.compile(r"(?:TOKEN|API_KEY|SECRET|PASSWORD|ACCESS_KEY)$")
SECRET_PATTERNS = (
    ("Hugging Face token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("White Circle key", re.compile(r"wc-[A-Za-z0-9]{16,}")),
    ("OpenAI-style key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("GitHub token", re.compile(r"gh[pousr]_[A-Za-z0-9]{36}")),
    ("AWS access key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("private key", re.compile(r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----")),
)
# One letter of each word is bracketed so that this file does not match its own patterns.
NOTE_PATTERNS = (
    ("internal note marker", re.compile(r"\b(?:TO[D]O|FIX[M]E|X[X]X|HA[C]K)\b")),
    ("internal working note", re.compile(r"\b(?:ja[l]on|chanti[e]r|co-research[e]r)\b", re.IGNORECASE)),
    ("local path", re.compile(r"/home/[a-z_][\w.-]*/|/Users/[A-Za-z][\w.-]*/|\b[A-Za-z]:\\Users\\")),
    ("agent session path", re.compile(r"\.claude[/]projects|\.codex[/]sessions")),
)


# ---------------------------------------------------------------------------------------------------
# 1 and 4: the manifest
# ---------------------------------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _type_error(value: Any, template: Any) -> str | None:
    """What the template's value says this one must be, when it is not."""
    if isinstance(template, bool):
        return None if isinstance(value, bool) else "true or false"
    if isinstance(template, int):
        return None if isinstance(value, int) and not isinstance(value, bool) else "an integer"
    if template is None or isinstance(template, float):
        return None if value is None or _is_number(value) else "a number or null (unquoted)"
    if isinstance(template, str):
        return None if isinstance(value, str) else "a quoted string"
    if isinstance(template, list):
        return None if isinstance(value, list) else "a list"
    return None


def _shape_errors(value: dict[str, Any], template: dict[str, Any], prefix: str = "") -> list[str]:
    errors = []
    for key, item in value.items():
        where = f"{prefix}{key}"
        if where == "extra":
            if not isinstance(item, dict):
                errors.append(f"{MANIFEST}: extra must be a mapping of quoted strings")
                continue
            errors += [
                f"{MANIFEST}: extra.{name} must be a quoted string (every value under extra is)"
                for name, entry in item.items()
                if not isinstance(entry, str)
            ]
            continue
        if key not in template:
            errors.append(f"{MANIFEST}: {where} is not a key of the template; the competition cannot read the file")
            continue
        expected = template[key]
        if isinstance(expected, dict):
            if isinstance(item, dict):
                errors += _shape_errors(item, expected, f"{where}.")
            else:
                errors.append(f"{MANIFEST}: {where} must be a mapping")
            continue
        kind = _type_error(item, expected)
        if kind:
            errors.append(f"{MANIFEST}: {where} must be {kind}, got {item!r}")
    return errors


def _get(manifest: dict[str, Any], path: str) -> Any:
    node: Any = manifest
    for part in path.split("."):
        node = node.get(part) if isinstance(node, dict) else None
    return node


def _final_errors(manifest: dict[str, Any]) -> list[str]:
    errors = []
    if manifest.get("final_review") is not True:
        errors.append(f"{MANIFEST}: final_review must be true for the final push")
    writeup = _get(manifest, "writeup")
    if not (isinstance(writeup, str) and writeup.startswith("https://") and len(writeup) > len("https://")):
        errors.append(f"{MANIFEST}: writeup must be the HTTPS address of the public writeup")
    for path in ("finetune.checkpoint", "finetune.dataset"):
        value = _get(manifest, path)
        if not (isinstance(value, str) and HF_URL.fullmatch(value)):
            errors.append(f"{MANIFEST}: {path} must be an https://huggingface.co/ address, got {value!r}")
    post = _get(manifest, "finetune.post")
    if not (isinstance(post, str) and X_POST.fullmatch(post)):
        errors.append(
            f"{MANIFEST}: finetune.post must be an https://x.com/<you>/status/<number> address, got {post!r}"
        )
    for path in ("result.baseline", "result.value"):
        if not _is_number(_get(manifest, path)):
            errors.append(f"{MANIFEST}: {path} must be the measured number, got {_get(manifest, path)!r}")
    return errors


def check_manifest(
    text: str, template_text: str | None, final: bool, platform_names: list[str]
) -> tuple[list[str], list[str]]:
    """(errors, warnings) of submission.yaml; ``template_text`` None skips the template comparison."""
    try:
        manifest = load_config(text)
    except ValueError as error:
        return [f"{MANIFEST}: unreadable ({error}); the competition cannot read the file"], []
    errors: list[str] = []
    if template_text is not None:
        errors += _shape_errors(manifest, load_config(template_text))
    schema = manifest.get("schema")
    if not (schema == 1 and not isinstance(schema, bool)):
        errors.append(f"{MANIFEST}: schema must be 1, got {schema!r}")
    if manifest.get("track") != TRACK:
        errors.append(f"{MANIFEST}: track must be {TRACK!r}, got {manifest.get('track')!r}")
    base = manifest.get("base_commit")
    if not (isinstance(base, str) and HEX40.fullmatch(base)):
        errors.append(f"{MANIFEST}: base_commit must be 40 lowercase hex characters, got {base!r}")
    if _get(manifest, "extra.model") != MODEL:
        errors.append(f"{MANIFEST}: extra.model must be {MODEL!r}, got {_get(manifest, 'extra.model')!r}")
    tracks = manifest.get("partner_tracks") or []
    rows = [{"name": name} for name in platform_names]
    undisclosed = build_report.undisclosed_partner_tracks(tracks if isinstance(tracks, list) else [], rows)
    found = [
        f"{MANIFEST}: partner track {track!r} has no row in Platforms used (clinguard/docs/platform.json "
        "other_platforms); a platform the writeup does not disclose cannot count toward its track"
        for track in undisclosed
    ]
    warnings = []
    if final:
        errors += found + _final_errors(manifest)
    else:
        warnings += found
    return errors, warnings


def platform_names(platform: dict[str, Any]) -> list[str]:
    """Names of the writeup's Platforms used rows, built exactly as build_report builds them."""
    return [str(row.get("name")) for row in build_report.project_facts(platform)["platforms"]]


def _null_paths(value: Any, prefix: str = "") -> list[str]:
    if value is None:
        return [prefix or "(root)"]
    if isinstance(value, dict):
        return [path for key, item in value.items() for path in _null_paths(item, f"{prefix}{key}.")]
    if isinstance(value, list):
        return [path for index, item in enumerate(value) for path in _null_paths(item, f"{prefix}{index}.")]
    return []


def _marker_lines(name: str, text: str) -> list[str]:
    return [
        f"{name}: {MARKER} marker left (line {number}); fill it from compare_runs"
        for number, line in enumerate(text.splitlines(), 1)
        if MARKER in line
    ]


def check_publication(docs: Path) -> list[str]:
    """--final: nothing left to fill in platform.json and the cards."""
    errors = []
    text = (docs / "platform.json").read_text(encoding="utf-8")
    errors += _marker_lines("platform.json", text)
    errors += [f"platform.json: {path.rstrip('.')} is null" for path in _null_paths(json.loads(text))]
    for card in CARDS:
        text = (docs / card).read_text(encoding="utf-8")
        errors += _marker_lines(card, text)
        if not text.startswith("---\n") or "\n---\n" not in text:
            errors.append(f"{card}: no YAML frontmatter")
            continue
        try:
            front = load_config(text.removeprefix("---\n").partition("\n---\n")[0])
        except ValueError as error:
            errors.append(f"{card}: unreadable frontmatter ({error})")
            continue
        errors += [f"{card}: {path.rstrip('.')} is null in the frontmatter" for path in _null_paths(front)]
    return errors


# ---------------------------------------------------------------------------------------------------
# 2 and 3: the repository
# ---------------------------------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=False)


def _paths(output: bytes) -> list[str]:
    return [name for name in output.decode("utf-8", "surrogateescape").split("\0") if name]


def check_locks(repo: Path) -> list[str]:
    errors = []
    for lock in (HOLDOUT_LOCK, HARNESS_LOCK):
        if not (repo / lock).is_file():
            errors.append(f"{lock}: missing")
        elif _git(repo, "ls-files", "--error-unmatch", "--", lock).returncode != 0:
            errors.append(f"{lock}: not tracked by git")
        elif _git(repo, "diff", "--quiet", "HEAD", "--", lock).returncode != 0:
            errors.append(f"{lock}: differs from HEAD; a lock is only rewritten when the split or harness is frozen")
    if (repo / HOLDOUT_LOCK).is_file():
        try:
            lock = json.loads((repo / HOLDOUT_LOCK).read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            lock = {}
            errors.append(f"{HOLDOUT_LOCK}: unreadable ({error})")
        if not (isinstance(lock.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", lock["sha256"])):
            errors.append(f"{HOLDOUT_LOCK}: sha256 must be 64 lowercase hex characters")
        if not (isinstance(lock.get("n"), int) and lock["n"] > 0 and isinstance(lock.get("split_file"), str)):
            errors.append(f"{HOLDOUT_LOCK}: n (scenario count) and split_file are required")
    ok, message, _ = harness_lock.lock_status(repo / HARNESS_LOCK, repo / "clinguard")
    if not ok:
        errors.append(f"{HARNESS_LOCK}: {message}")
    return errors


def _is_env_file(name: str) -> bool:
    """A dotenv file: .env or .env.<suffix>, templates (.env.example...) aside."""
    return name == ".env" or (name.startswith(".env.") and name.rsplit(".", 1)[-1] not in ENV_TEMPLATES)


def _deny_patterns(names: list[str]) -> list[tuple[str, re.Pattern[str]]]:
    return [
        (f"deny-listed name {name!r}", re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)) for name in names
    ]


def _credential_values() -> list[tuple[str, re.Pattern[str]]]:
    return [
        (f"value of ${name}", re.compile(re.escape(value)))
        for name, value in sorted(os.environ.items())
        if CREDENTIAL_VARIABLE.search(name) and len(value) >= 16
    ]


def _findings(relative: str, text: str, patterns, show_match: bool) -> list[str]:
    found = []
    for label, pattern in patterns:
        if not pattern.search(text):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            match = pattern.search(line)
            if match:
                shown = f" ({match.group(0)!r})" if show_match else ""
                found.append(f"{relative}:{number}: {label}{shown}")
    return found


def check_hygiene(repo: Path, base: str | None, deny: list[str]) -> list[str]:
    """``base`` None scans every tracked file for credentials, not only the submission's."""
    listed = _git(repo, "ls-files", "-z")
    if listed.returncode != 0:
        return [f"git ls-files failed: {listed.stderr.decode('utf-8', 'replace').strip()}"]
    tracked = _paths(listed.stdout)
    if base is None:
        submitted = set(tracked)
    else:
        changed = _git(repo, "diff", "--name-only", "-z", base, "--")
        if changed.returncode != 0:
            return [f"git diff {base} failed: {changed.stderr.decode('utf-8', 'replace').strip()}"]
        submitted = set(_paths(changed.stdout))
    secrets = [*SECRET_PATTERNS, *_credential_values()]
    notes = [*NOTE_PATTERNS, *_deny_patterns(deny)]
    errors = []
    for relative in tracked:
        path = repo / relative
        if path.is_symlink() or not path.is_file():
            continue
        if _is_env_file(path.name):
            errors.append(f"{relative}: a .env file is tracked")
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            errors.append(f"{relative}: {size} bytes, over the {MAX_FILE_BYTES} byte limit for a committed file")
            continue
        scan_secrets, scan_notes = relative in submitted, relative.startswith(NOTE_SCOPE)
        if not (scan_secrets or scan_notes):
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            continue
        text = data.decode("utf-8", "replace")
        if scan_secrets:
            errors += _findings(relative, text, secrets, show_match=False)
        if scan_notes:
            errors += _findings(relative, text, notes, show_match=True)
    return errors


# ---------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------


def _deny_list(paths: list[Path]) -> list[str]:
    names = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            entry = line.strip()
            if entry and not entry.startswith("#"):
                names.append(entry)
    return names


def _template(base: Any) -> tuple[str | None, str | None]:
    """(template text, error) for the manifest's base commit."""
    if not (isinstance(base, str) and HEX40.fullmatch(base)):
        return None, None  # check_manifest reports the malformed base_commit
    shown = _git(REPO_ROOT, "show", f"{base}:{MANIFEST}")
    if shown.returncode != 0:
        return None, f"{MANIFEST}: base_commit {base} is not a commit of this repository (fetch whitecircle/halo)"
    return shown.stdout.decode("utf-8"), None


def run(final: bool, deny: list[str]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    text = (REPO_ROOT / MANIFEST).read_text(encoding="utf-8")
    try:
        base = load_config(text).get("base_commit")
    except ValueError:
        base = None
    template, problem = _template(base)
    errors += [problem] if problem else []
    names: list[str] = []
    try:
        names = platform_names(json.loads((REPO_ROOT / DOCS / "platform.json").read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, SystemExit) as error:
        errors.append(f"{DOCS}/platform.json: the Platforms used rows cannot be built ({error})")
    found, notes = check_manifest(text, template, final, names)
    errors += found
    warnings += notes
    errors += check_locks(REPO_ROOT)
    errors += check_hygiene(REPO_ROOT, base if template is not None else None, deny)
    if final:
        errors += check_publication(REPO_ROOT / DOCS)
        if not deny:
            warnings.append("no --deny-list given: names that must not be published were not checked")
    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--draft", action="store_true", help="a push of work in progress (default)")
    mode.add_argument("--final", action="store_true", help="the public push with final_review: true")
    parser.add_argument(
        "--deny-list", type=Path, action="append", default=[], help="file of names that must not be published"
    )
    args = parser.parse_args(argv)
    for path in args.deny_list:
        if not path.is_file():
            parser.error(f"no deny list {path}")
    errors, warnings = run(args.final, _deny_list(args.deny_list))
    label = "--final" if args.final else "--draft"
    verdict = "FAIL" if errors else "OK"
    print(f"preflight {label}: {verdict}, {len(errors)} error(s), {len(warnings)} warning(s)")
    for error in errors:
        print(f"  error    {error}")
    for warning in warnings:
        print(f"  warning  {warning}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
