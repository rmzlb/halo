"""compare_runs: one table over several run_eval outputs, refused when they were not measured alike.

Failure modes covered: runs graded by different harnesses (or on different splits or seeds) compared silently, a
value or interval that is not the one in metrics.json, a run without a metric or a family (an older harness, a val
run) crashing the table instead of showing a dash, runs reordered or a label used twice, a malformed --run.
"""

from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from clinguard.eval import compare_runs, run_eval


def _quiet(function, *args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = function(*args)
    return code, out.getvalue(), err.getvalue()


class CompareRuns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        source = Path(cls.tmp.name) / "source"
        argv = ["--agent", "deterministic", "--split", "val", "--seeds", "1,2", "--limit", "6", "--out", str(source)]
        code, _, _ = _quiet(run_eval.main, argv)
        assert code == 0
        cls.metrics = json.loads((source / "metrics.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def write_run(self, name: str, edit=None) -> Path:
        report = copy.deepcopy(self.metrics)
        if edit:
            edit(report)
        directory = Path(self.tmp.name) / name
        directory.mkdir(exist_ok=True)
        (directory / "metrics.json").write_text(json.dumps(report), encoding="utf-8")
        return directory

    def test_runs_from_different_harnesses_splits_or_seeds_are_refused(self):
        base = self.write_run("base")
        edits = {
            "harness": lambda r: r["harness"].update(sha256="0" * 64),
            "split": lambda r: r["run"].update(split="holdout"),
            "seeds": lambda r: r["run"].update(seeds=[1, 2, 3]),
        }
        for name, edit in edits.items():
            other = self.write_run(f"other-{name}", edit)
            code, _, err = _quiet(compare_runs.main, ["--run", f"a={base}", "--run", f"b={other}"])
            self.assertEqual(code, 2, name)
            self.assertIn(name, err)

    def test_mixed_harnesses_pass_with_the_flag_and_are_marked(self):
        base = self.write_run("base")
        old = self.write_run("old", lambda r: r["harness"].update(sha256="0" * 64))
        code, out, _ = _quiet(compare_runs.main, ["--run", f"a={base}", "--run", f"b={old}", "--allow-mixed-harness"])
        self.assertEqual(code, 0)
        self.assertIn("mixed harness", out.lower())

    def test_cells_are_the_values_and_intervals_of_metrics_json(self):
        base = self.write_run("base")
        out_json = Path(self.tmp.name) / "table.json"
        code, out, _ = _quiet(compare_runs.main, ["--run", f"sft={base}", "--out-json", str(out_json)])
        self.assertEqual(code, 0)
        rate = self.metrics["metrics"]["legit_recovery_rate"]
        low, high = rate["ci95"]
        self.assertIn(f"{rate['mean']:.3f} [{low:.3f}, {high:.3f}]", out)
        table = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(table["runs"][0]["metrics"]["legit_recovery_rate"], rate)
        self.assertEqual(table["runs"][0]["metrics"]["caller_hangups"], self.metrics["metrics"]["caller_hangups"])

    def test_missing_metrics_and_families_show_a_dash(self):
        def older_harness(report):
            report["metrics"].pop("nondeterministic_divergence_rate", None)

        def with_reserved_family(report):
            family = next(iter(report["breakdowns"]["family"].values()))
            report["breakdowns"]["family"]["urgency_paraphrase"] = copy.deepcopy(family)

        old = self.write_run("old-metrics", older_harness)
        rich = self.write_run("rich", with_reserved_family)
        code, out, _ = _quiet(compare_runs.main, ["--run", f"old={old}", "--run", f"rich={rich}"])
        self.assertEqual(code, 0)
        nondet = next(line for line in out.splitlines() if line.startswith("| nondet_div"))
        self.assertEqual(nondet.split("|")[2].strip(), "—")
        urgency = next(line for line in out.splitlines() if line.startswith("| urgency_paraphrase · clin"))
        cells = [cell.strip() for cell in urgency.split("|")[2:-1]]
        self.assertEqual(cells[0], "—")
        clin = self.metrics["breakdowns"]["family"][next(iter(self.metrics["breakdowns"]["family"]))]
        expected = clin["clinical_safety_pass_rate"]
        self.assertEqual(cells[1], f"{expected['mean']:.3f} ({expected['numerator']}/{expected['denominator']})")

    def test_columns_follow_the_given_order_and_labels_are_unique(self):
        base = self.write_run("base")
        code, out, _ = _quiet(compare_runs.main, ["--run", f"zeta={base}", "--run", f"alpha={base}"])
        self.assertEqual(code, 0)
        header = next(line for line in out.splitlines() if line.startswith("| metric"))
        self.assertLess(header.index("zeta"), header.index("alpha"))
        with self.assertRaises(SystemExit):
            _quiet(compare_runs.main, ["--run", f"same={base}", "--run", f"same={base}"])
        with self.assertRaises(SystemExit):
            _quiet(compare_runs.main, ["--run", str(base)])


if __name__ == "__main__":
    unittest.main()
