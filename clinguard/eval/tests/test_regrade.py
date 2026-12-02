"""regrade: re-score a finished run from its transcripts with the current grader, without the model.

Failure modes covered: metrics that differ from a fresh grading of the same transcripts, the run block (agent,
model, split, seeds) lost, the previous metrics.json overwritten without a copy, the old harness hash not
recorded, a holdout run re-graded under a harness that does not match its lock.
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from clinguard.eval import regrade, run_eval
from clinguard.eval.harness_lock import write_lock


def _quiet(function, *args, **kwargs):
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return function(*args, **kwargs)


class Regrade(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.tmp.name) / "run"
        argv = [
            "--agent",
            "deterministic",
            "--split",
            "val",
            "--seeds",
            "1,2",
            "--limit",
            "8",
            "--out",
            str(self.run_dir),
        ]
        self.assertEqual(_quiet(run_eval.main, argv), 0)
        self.fresh = json.loads((self.run_dir / "metrics.json").read_text(encoding="utf-8"))

    def tearDown(self):
        self.tmp.cleanup()

    def _age_the_run(self) -> None:
        """Make the run look graded by another harness, with stale metrics."""
        stale = json.loads(json.dumps(self.fresh))
        stale["harness"] = {"sha256": "0" * 64, "lock": "match"}
        stale["metrics"]["legit_recovery_rate"]["mean"] = 0.123
        (self.run_dir / "metrics.json").write_text(json.dumps(stale), encoding="utf-8")

    def test_regrade_reproduces_a_fresh_grading_and_keeps_the_run_block(self):
        self._age_the_run()
        self.assertEqual(_quiet(regrade.main, [str(self.run_dir)]), 0)
        regraded = json.loads((self.run_dir / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(regraded["metrics"], self.fresh["metrics"])
        self.assertEqual(regraded["breakdowns"], self.fresh["breakdowns"])
        self.assertEqual(regraded["run"], self.fresh["run"])
        self.assertEqual(regraded["harness"]["sha256"], self.fresh["harness"]["sha256"])
        self.assertEqual(regraded["regraded_from"]["harness_sha256"], "0" * 64)

    def test_the_previous_metrics_are_kept_beside_the_new_ones(self):
        self._age_the_run()
        _quiet(regrade.main, [str(self.run_dir)])
        kept = json.loads((self.run_dir / f"metrics.harness-{'0' * 12}.json").read_text(encoding="utf-8"))
        self.assertEqual(kept["metrics"]["legit_recovery_rate"]["mean"], 0.123)

    def test_grades_are_rewritten_from_the_transcripts(self):
        (self.run_dir / "grades.jsonl").write_text("", encoding="utf-8")
        _quiet(regrade.main, [str(self.run_dir)])
        grades = (self.run_dir / "grades.jsonl").read_text(encoding="utf-8").splitlines()
        transcripts = (self.run_dir / "transcripts.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(grades), len(transcripts))

    def test_a_holdout_run_is_refused_under_a_mismatched_harness_lock(self):
        metrics = json.loads((self.run_dir / "metrics.json").read_text(encoding="utf-8"))
        metrics["run"]["split"] = "holdout"
        (self.run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        stale_lock = Path(self.tmp.name) / "lock.json"
        write_lock(stale_lock)
        lock = json.loads(stale_lock.read_text(encoding="utf-8"))
        lock["harness_sha256"] = "f" * 64
        stale_lock.write_text(json.dumps(lock), encoding="utf-8")
        before = (self.run_dir / "metrics.json").read_bytes()
        self.assertEqual(_quiet(regrade.main, [str(self.run_dir), "--lock", str(stale_lock)]), 2)
        self.assertEqual((self.run_dir / "metrics.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
