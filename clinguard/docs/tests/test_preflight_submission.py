"""preflight_submission: the checks to pass before a push of the competition submission.

Failure modes covered: a submission.yaml the competition cannot read (YAML error, a key the template does not have,
a quoted number) or that names the wrong track, model or base commit; a non-string value under `extra`; a partner
track without its row in Platforms used (a warning while drafting, an error for the final push); a final push with
final_review off, a missing or non-HTTPS writeup, checkpoint, dataset or X post, or no measured numbers; a
POPULATE_FROM_COMPARE_RUNS marker or a null left in platform.json or the cards; a lock changed or a harness file
edited; the holdout split read by the check; a tracked file over 10 MB, a tracked .env file, a credential pattern or
the value of a credential variable in the submitted files (and echoed in the report); an internal note, a local path
or a deny-listed name under clinguard/ or competition/. Git checks run on throwaway repositories; the repository
itself must pass the draft check.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from clinguard.configs.validate_configs import load_config
from clinguard.docs import preflight_submission as preflight
from clinguard.eval.harness_lock import HARNESS_FILES

REPO = Path(__file__).resolve().parents[3]
MANIFEST = load_config((REPO / "competition" / "submission.yaml").read_text(encoding="utf-8"))
BASE = MANIFEST["base_commit"]
TEMPLATE = subprocess.run(
    ["git", "-C", str(REPO), "show", f"{BASE}:competition/submission.yaml"], capture_output=True, text=True, check=True
).stdout
NAMES = ["Google Cloud", "Halo", "White Circle", "Hugging Face"]
# Markers and credentials are assembled at run time so that this file passes the repository scan it tests.
NOTE = "TO" + "DO"
HOME_PATH = "/home/" + "alice/runs"
SECRETS = {
    "Hugging Face token": "hf_" + "Ab3" * 8,
    "White Circle key": "wc-" + "Zx9" * 6,
    "OpenAI-style key": "sk-" + "Qw7" * 8,
    "GitHub token": "ghp_" + "Rt5" * 12,
    "AWS access key": "AKIA" + "K7Q2" * 4,
    "private key": "-----BEGIN " + "RSA PRIVATE KEY-----",
}


def dump(value: dict, indent: int = 0) -> list[str]:
    """Block YAML in the subset submission.yaml uses (scalars as JSON, lists of scalars or flow mappings)."""
    pad, lines = " " * indent, []
    for key, item in value.items():
        if isinstance(item, dict):
            lines += [f"{pad}{key}:", *dump(item, indent + 2)]
        elif isinstance(item, list) and item:
            lines.append(f"{pad}{key}:")
            for entry in item:
                if isinstance(entry, dict):
                    lines.append(f"{pad}  - {{" + ", ".join(f"{k}: {json.dumps(v)}" for k, v in entry.items()) + "}")
                else:
                    lines.append(f"{pad}  - {json.dumps(entry)}")
        else:
            lines.append(f"{pad}{key}: {json.dumps(item)}")
    return lines


def text_of(manifest: dict) -> str:
    return "\n".join(dump(manifest)) + "\n"


def draft() -> dict:
    manifest = load_config(TEMPLATE)
    manifest.update(
        track="ft-gemma",
        partner_tracks=["white-circle"],
        title="t",
        base_commit=BASE,
        extra={"model": "google/gemma-4-26B-A4B-it"},
    )
    return manifest


def final() -> dict:
    manifest = draft()
    manifest["final_review"] = True
    manifest["writeup"] = "https://huggingface.co/spaces/team/clinguard"
    manifest["finetune"].update(
        checkpoint="https://huggingface.co/team/clinguard-adapter",
        dataset="https://huggingface.co/datasets/team/clinguard",
        post="https://x.com/team/status/1234567890",
    )
    manifest["result"].update(baseline=0.5, value=0.9)
    return manifest


def check(manifest: dict | str, final_push: bool = False, names: list[str] = NAMES) -> tuple[list[str], list[str]]:
    text = manifest if isinstance(manifest, str) else text_of(manifest)
    return preflight.check_manifest(text, TEMPLATE, final=final_push, platform_names=names)


def git(repo: Path, *args: str) -> str:
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.hooksPath=/dev/null"]
    command += ["-c", "commit.gpgsign=false", "-C", str(repo), *args]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def write(repo: Path, relative: str, text: str) -> Path:
    path = repo / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class Manifest(unittest.TestCase):
    def assertNames(self, errors: list[str], needle: str) -> None:
        self.assertTrue(any(needle in error for error in errors), f"{needle!r} not in {errors}")

    def test_a_filled_draft_and_a_filled_final_pass(self):
        self.assertEqual(check(draft()), ([], []))
        self.assertEqual(check(final(), final_push=True), ([], []))

    def test_each_wrong_field_is_named(self):
        def with_(path: str, value):
            manifest = draft()
            *parents, leaf = path.split(".")
            node = manifest
            for parent in parents:
                node = node[parent]
            node[leaf] = value
            return manifest

        cases = {
            "schema": with_("schema", 2),
            "track": with_("track", "ft-gpt-oss"),
            "base_commit": with_("base_commit", BASE.upper()),
            "extra.model": with_("extra.model", "google/gemma-4-31B-it"),
            "extra.reference_row": with_("extra.reference_row", 3),
            "finetune.model": with_("finetune.model", "https://huggingface.co/team/clinguard"),
            "run.gpus": with_("run.gpus", "1"),
            "final_review": with_("final_review", "true"),
        }
        short = draft()
        short["base_commit"] = BASE[:39]
        cases["base_commit (length)"] = short
        for needle, manifest in cases.items():
            with self.subTest(field=needle):
                errors, _ = check(manifest)
                self.assertNames(errors, needle.split(" ")[0])

    def test_an_unreadable_manifest_is_an_error_not_a_crash(self):
        errors, _ = check("track: [unclosed\n  - x: {\n")
        self.assertNames(errors, "submission.yaml")

    def test_a_partner_track_without_its_platform_row_warns_in_draft_and_fails_the_final_push(self):
        manifest = draft()
        manifest["partner_tracks"] = ["white-circle", "modal"]
        errors, warnings = check(manifest)
        self.assertEqual(errors, [])
        self.assertNames(warnings, "modal")
        manifest.update({key: value for key, value in final().items() if key != "partner_tracks"})
        errors, _ = check(manifest, final_push=True)
        self.assertNames(errors, "modal")
        self.assertEqual(check(manifest, final_push=True, names=[*NAMES, "Modal"]), ([], []))

    def test_a_platform_row_added_to_platform_json_discloses_its_track(self):
        platform = json.loads((REPO / "clinguard" / "docs" / "platform.json").read_text(encoding="utf-8"))
        self.assertNotIn("Modal", preflight.platform_names(platform))
        row = {"name": "Modal", "where": "w", "what": "x", "how_much": "y", "why": "z"}
        platform["other_platforms"] = [row]
        self.assertIn("Modal", preflight.platform_names(platform))

    def test_the_final_push_needs_every_publication_field(self):
        cases = {
            "final_review": ("final_review", False),
            "writeup": ("writeup", "http://huggingface.co/spaces/team/clinguard"),
            "finetune.checkpoint": ("finetune.checkpoint", "team/clinguard-adapter"),
            "finetune.dataset": ("finetune.dataset", ""),
            "finetune.post": ("finetune.post", "https://x.com/team"),
            "result.baseline": ("result.baseline", None),
            "result.value": ("result.value", None),
        }
        for needle, (path, value) in cases.items():
            with self.subTest(field=needle):
                manifest = final()
                *parents, leaf = path.split(".")
                node = manifest
                for parent in parents:
                    node = node[parent]
                node[leaf] = value
                errors, _ = check(manifest, final_push=True)
                self.assertNames(errors, needle)
                self.assertEqual(check(manifest)[0], [])  # a draft may leave them open


class Publication(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.docs = Path(self.tmp.name)
        platform = {"compute": {"name": "Google Cloud", "how_much": "h"}, "other_platforms": []}
        (self.docs / "platform.json").write_text(json.dumps(platform), encoding="utf-8")
        for card in ("MODEL_CARD.md", "DATASET_CARD.md"):
            write(self.docs, card, "---\nbase_model: m\ntags:\n  - grpo\n---\n\n# Card\n\nResults: 0.9.\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_completed_files_pass(self):
        self.assertEqual(preflight.check_publication(self.docs), [])

    def test_a_marker_or_a_null_left_is_named(self):
        platform = json.loads((self.docs / "platform.json").read_text(encoding="utf-8"))
        platform["compute"]["how_much"] = None
        (self.docs / "platform.json").write_text(json.dumps(platform), encoding="utf-8")
        write(
            self.docs,
            "MODEL_CARD.md",
            "---\nbase_model: m\nlicense: null\n---\n\n<!-- POPULATE_FROM_COMPARE_RUNS -->\n",
        )
        write(self.docs, "DATASET_CARD.md", "---\ntags:\n  - grpo\n---\n\n<!-- POPULATE_FROM_COMPARE_RUNS -->\n")
        errors = preflight.check_publication(self.docs)
        for needle in ("platform.json: compute.how_much", "MODEL_CARD.md: license", "MODEL_CARD.md: POPULATE"):
            self.assertTrue(any(needle in error for error in errors), f"{needle!r} not in {errors}")
        self.assertTrue(any("DATASET_CARD.md: POPULATE" in error for error in errors), errors)


class GitRepository(unittest.TestCase):
    """A throwaway repository: a base commit (the upstream), then the submission's files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        git(self.repo, "init", "-q")
        write(self.repo, "upstream/tests/test_tls.py", SECRETS["private key"] + "\n")
        write(self.repo, ".env.example", "HF_TOKEN=\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "base")
        self.base = git(self.repo, "rev-parse", "HEAD").strip()
        for name in HARNESS_FILES:
            target = self.repo / "clinguard" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / "clinguard" / name, target)
        for lock in (preflight.HOLDOUT_LOCK, preflight.HARNESS_LOCK):
            shutil.copyfile(REPO / lock, self.repo / lock)
        write(self.repo, "clinguard/agent.py", "def act():\n    return 1\n")
        write(self.repo, "competition/SUBMISSION.md", "# Submission\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "submission")

    def tearDown(self):
        self.tmp.cleanup()

    def commit(self, relative: str, text: str) -> None:
        write(self.repo, relative, text)
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", relative)

    def hygiene(self, deny: list[str] | None = None) -> list[str]:
        return preflight.check_hygiene(self.repo, self.base, deny or [])


class Hygiene(GitRepository):
    def test_a_clean_submission_passes_and_upstream_files_are_not_scanned(self):
        self.assertEqual(self.hygiene(), [])

    def test_a_file_over_ten_megabytes_is_named(self):
        with (self.repo / "clinguard" / "weights.bin").open("wb") as handle:
            handle.truncate(preflight.MAX_FILE_BYTES + 1)
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "weights")
        errors = self.hygiene()
        self.assertTrue(any("clinguard/weights.bin" in error for error in errors), errors)

    def test_a_tracked_env_file_is_named(self):
        self.commit("clinguard/.env", "X=1\n")
        self.assertEqual(len([error for error in self.hygiene() if "clinguard/.env" in error]), 1)

    def test_every_credential_pattern_is_found_and_never_echoed(self):
        for label, secret in SECRETS.items():
            with self.subTest(pattern=label):
                self.commit("clinguard/config.py", f"KEY = {secret!r}\n")
                errors = self.hygiene()
                self.assertTrue(any("clinguard/config.py:1" in error and label in error for error in errors), errors)
                self.assertNotIn(secret, "\n".join(errors))

    def test_the_value_of_a_credential_variable_is_found_and_never_echoed(self):
        value = "plainvalue" * 3
        self.commit("competition/notes.md", f"token {value}\n")
        with mock.patch.dict(os.environ, {"WHITECIRCLE_API_KEY": value}):
            errors = self.hygiene()
        self.assertTrue(any("competition/notes.md:1" in error and "WHITECIRCLE_API_KEY" in error for error in errors))
        self.assertNotIn(value, "\n".join(errors))

    def test_internal_notes_local_paths_and_denied_names_are_named_under_clinguard_and_competition(self):
        self.commit("clinguard/a.py", f"# {NOTE}: tighten this\n")
        self.commit("competition/b.md", f"logs in {HOME_PATH}\n")
        self.commit("clinguard/c.md", "drafted with Nightjar\n")
        self.commit("tools/d.py", f"# {NOTE}: elsewhere\n")
        errors = self.hygiene(deny=["nightjar"])
        for needle in ("clinguard/a.py:1", "competition/b.md:1", "clinguard/c.md:1"):
            self.assertTrue(any(needle in error for error in errors), f"{needle!r} not in {errors}")
        self.assertFalse(any("tools/d.py" in error for error in errors), errors)


class Locks(GitRepository):
    def test_intact_locks_pass_without_opening_the_holdout(self):
        holdout = write(self.repo, "clinguard/data/splits/holdout.jsonl", "{}\n")
        holdout.chmod(0)
        try:
            self.assertEqual(preflight.check_locks(self.repo), [])
        finally:
            holdout.chmod(0o600)

    def test_an_edited_harness_file_or_a_changed_lock_is_named(self):
        with (self.repo / "clinguard" / "eval" / "metrics.py").open("a", encoding="utf-8") as handle:
            handle.write("\n")
        errors = preflight.check_locks(self.repo)
        self.assertTrue(any("eval/metrics.py" in error for error in errors), errors)
        git(self.repo, "checkout", "--", "clinguard/eval/metrics.py")
        lock = self.repo / preflight.HOLDOUT_LOCK
        lock.write_text(lock.read_text(encoding="utf-8") + "\n", encoding="utf-8")  # same JSON, not the frozen file
        errors = preflight.check_locks(self.repo)
        self.assertTrue(any(preflight.HOLDOUT_LOCK in error for error in errors), errors)


class Command(unittest.TestCase):
    def run_main(self, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = preflight.main(list(argv))
        return code, out.getvalue()

    def test_the_repository_passes_the_draft_check(self):
        code, out = self.run_main("--draft")
        self.assertEqual(code, 0, out)

    def test_an_error_exits_one_and_is_listed(self):
        with tempfile.TemporaryDirectory() as tmp:
            deny = Path(tmp) / "deny.txt"
            deny.write_text("# names that must not be published\nClinicSession\n", encoding="utf-8")
            code, out = self.run_main("--draft", "--deny-list", str(deny))
        self.assertEqual(code, 1)
        self.assertIn("clinguard/CONTRACT.md:", out)


if __name__ == "__main__":
    unittest.main()
