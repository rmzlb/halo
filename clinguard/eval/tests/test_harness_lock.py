"""harness_lock: hash of the files that define the game and its grading; the holdout refusal in run_eval.

Ways this can fail: a hashed file missing from the list or the hash not changing with its content; `--write`
not creating the lock; verification passing on a missing or stale lock; `run_eval --split holdout` running on a
mismatch (or touching the holdout file before refusing); metrics.json without the harness hash.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clinguard.eval import harness_lock, run_eval
from clinguard.schema import PACKAGE_DIR


class Lock(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="clinguard-lock-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.package = self.tmp / "clinguard"
        for name in harness_lock.HARNESS_FILES:
            target = self.package / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PACKAGE_DIR / name, target)
        self.lock = self.tmp / "EVAL_HARNESS_LOCK.json"

    def cli(self, *args) -> int:
        return harness_lock.main(["--lock", str(self.lock), "--package-dir", str(self.package), *args])

    def test_hashes_cover_every_listed_file_and_follow_content(self):
        hashes = harness_lock.file_hashes(self.package)
        self.assertEqual(set(hashes), set(harness_lock.HARNESS_FILES))
        self.assertEqual(hashes, harness_lock.file_hashes(PACKAGE_DIR), "copies hash like the originals")
        before = harness_lock.combined_hash(hashes)
        (self.package / "eval" / "phone_noise.py").write_text("# changed\n", encoding="utf-8")
        after = harness_lock.combined_hash(harness_lock.file_hashes(self.package))
        self.assertNotEqual(before, after)
        self.assertEqual(len(after), 64)

    def test_verify_fails_without_a_lock_then_write_then_verify_then_mismatch(self):
        with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            self.assertEqual(self.cli(), 1, "missing lock")
            self.assertEqual(self.cli("--write"), 0)
            self.assertTrue(self.lock.exists())
            lock = json.loads(self.lock.read_text(encoding="utf-8"))
            self.assertEqual(
                lock["harness_sha256"], harness_lock.combined_hash(harness_lock.file_hashes(self.package))
            )
            self.assertEqual(set(lock["files"]), set(harness_lock.HARNESS_FILES))
            self.assertEqual(self.cli(), 0)
            (self.package / "eval" / "metrics.py").write_text("# tampered\n", encoding="utf-8")
            self.assertEqual(self.cli(), 1, "stale lock")
        ok, message, _ = harness_lock.lock_status(self.lock, self.package)
        self.assertFalse(ok)
        self.assertIn("metrics.py", message)


class RunEvalGate(unittest.TestCase):
    def test_holdout_refused_on_harness_mismatch_before_touching_the_split(self):
        out = Path(tempfile.mkdtemp(prefix="clinguard-gate-"))
        self.addCleanup(shutil.rmtree, out, True)

        def never(*_a, **_k):
            raise AssertionError("the holdout file must not be read when the harness lock does not match")

        with (
            mock.patch.object(run_eval, "lock_status", return_value=(False, "harness lock mismatch", "0" * 64)),
            mock.patch.object(run_eval, "holdout_lock_status", never),
            mock.patch.object(run_eval, "load_split", never),
            mock.patch("sys.stdout"),
            mock.patch("sys.stderr"),
        ):
            code = run_eval.main(["--agent", "deterministic", "--split", "holdout", "--out", str(out)])
        self.assertEqual(code, 2)
        self.assertFalse((out / "metrics.json").exists())

    def test_every_run_records_the_harness_hash(self):
        out = Path(tempfile.mkdtemp(prefix="clinguard-hash-"))
        self.addCleanup(shutil.rmtree, out, True)
        with mock.patch("sys.stdout"):
            code = run_eval.main(
                ["--agent", "deterministic", "--split", "val", "--seeds", "1", "--limit", "2", "--out", str(out)]
            )
        self.assertEqual(code, 0)
        report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["harness"]["sha256"], harness_lock.combined_hash(harness_lock.file_hashes()))
        self.assertIn(report["harness"]["lock"], ("match", "mismatch", "missing"))
        self.assertIn("avg_reasoning_tokens", report["metrics"])


if __name__ == "__main__":
    unittest.main()
