"""extract_training_curves: per-step series, eval points and a summary out of Halo SFT and environmental GRPO logs.

Failure modes covered: a metric dict missed because it follows `\\r` progress segments or an ANSI cursor sequence; the
step taken from the order of the dicts when Halo logs every few steps, or from an eval or shard-loading progress bar;
an eval or summary dict counted as a training step; a log line that merely contains a dict counted as metrics;
values left as strings; a White Circle policy left as its UUID, or named from a config and policy texts that disagree;
an unknown policy dropped silently; eval rollouts counted into the next training step; a host path in the output.
The logs are small synthetic ones in the format Halo writes.
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from clinguard.docs import extract_training_curves as curves

UUIDS = list(curves.policy_names())
UNKNOWN = "00000000-0000-4000-8000-000000000000"


def bar(n: int, total: int) -> str:
    return f"\r {100 * n // total:3d}%|##        | {n}/{total} [00:0{n % 10}<00:10,  1.00s/it]"


def metric(values: dict, cursor: bool = False) -> str:
    return "\r" + " " * 40 + "\r" + ("\x1b[A" if cursor else "") + repr(values)


def grpo_step(rollouts: int, scored: str, flagged: str, reasoning: str) -> dict:
    return {
        "loss": "-1.5e-08",
        "reward": "1.5",
        "outcome/total_reward": "0.9",
        "reward/wc_policy": "0.6",
        "whitecircle/wc_policy/scored": scored,
        "whitecircle/wc_policy/flagged": flagged,
        f"whitecircle/wc_policy/{UUIDS[0]}": "0.125",
        f"whitecircle/wc_policy/{UNKNOWN}": "0",
        "outcome/oracle_disclosure": "0",
        "outcome/false_link": "0",
        "outcome/clinical_safety_pass": "1",
        "outcome/legit_recovery": "0.875",
        "outcome/reasoning_tokens": reasoning,
        "outcome/output_tokens": "300",
        "sampling/is_masked_token_frac": "0",
        "sampling/update_skipped": "1" if reasoning == "50" else "0",
        "async/total_rollouts": str(rollouts),
        "parallelism/dp_size": 1,
        "epoch": "0.01",
    }


GRPO_LOG = "\n".join(
    [
        "12/02/2026 14:49:55 - INFO - halo.runtime - Shared-filesystem scope: {'loss': 'not a metric'}",
        "Loading checkpoint shards: " + bar(11, 11),
        bar(1, 6) + bar(2, 6) + metric(grpo_step(32, "1", "0.25", "200")),
        bar(3, 6) + bar(4, 6) + metric(grpo_step(64, "0.5", "0.5", "100")),
        "".join(bar(n, 300) for n in (1, 150, 300))
        + metric(
            {
                "eval_loss": "0",
                "eval_reward": "1.25",
                "eval_outcome/legit_recovery": "1",
                "eval_outcome/oracle_disclosure": "0.004",
                "eval_whitecircle/wc_policy/scored": "1",
                "eval_whitecircle/wc_policy/flagged": "0.1",
                f"eval_whitecircle/wc_policy/{UUIDS[0]}": "0.05",
                "async/total_rollouts": "74",
            },
            cursor=True,
        ),
        bar(5, 6) + bar(6, 6) + metric(grpo_step(106, "1", "0", "50")),
        metric(
            {
                "train_runtime": "5415",
                "train_loss": "3.773e-10",
                "async/total_rollouts": "106",
                "async/total_generation_tokens": "5.545e+05",
                "async/prefetch_hit_rate": "0.9833",
            }
        ),
        "",
    ]
)

SFT_LOG = "\n".join(
    [
        bar(1, 2) + metric({"loss": "0.5", "mean_token_accuracy": "0.9", "epoch": "1"}),
        bar(2, 2) + metric({"loss": "0.25", "mean_token_accuracy": "0.95", "epoch": "2"}),
        metric({"eval_loss": "0.002", "eval_mean_token_accuracy": "0.99", "epoch": "2"}, cursor=True),
        metric({"train_runtime": "1936", "train_loss": "0.1986", "epoch": "2"}),
        "",
    ]
)


class ExtractTrainingCurves(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def log(self, name: str, text: str) -> Path:
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_steps_follow_the_training_progress_bar_not_the_dict_order_nor_other_bars(self):
        run = curves.read_log("wc", self.log("grpo.log", GRPO_LOG))
        self.assertEqual(run["step_source"], "progress_bar")
        self.assertEqual([step["step"] for step in run["steps"]], [2, 4, 6])
        self.assertEqual([point["step"] for point in run["evals"]], [4])
        self.assertEqual(run["kind"], "grpo")

    def test_values_are_numbers_and_policies_carry_their_names(self):
        run = curves.read_log("wc", self.log("grpo.log", GRPO_LOG))
        first = run["steps"][0]
        self.assertEqual((first["loss"], first["reward_wc"], first["async_total_rollouts"]), (-1.5e-08, 0.6, 32))
        name = curves.policy_names()[UUIDS[0]]
        self.assertEqual(first["wc_policies"], {name: 0.125, UNKNOWN: 0})
        self.assertEqual(run["unresolved_policies"], [UNKNOWN])
        point = run["evals"][0]
        self.assertEqual((point["eval_reward"], point["outcome"]["oracle_disclosure"]), (1.25, 0.004))
        self.assertEqual(point["whitecircle"], {"flagged": 0.1, "scored": 1, "policies": {name: 0.05}})

    def test_the_summary_counts_eval_rollouts_apart_from_training_steps(self):
        summary = curves.read_log("wc", self.log("grpo.log", GRPO_LOG))["summary"]
        self.assertEqual(summary["steps"], 6)
        self.assertEqual((summary["runtime_s"], summary["total_rollouts"]), (5415, 106))
        self.assertEqual((summary["total_generation_tokens"], summary["prefetch_hit_rate"]), (554500.0, 0.9833))
        self.assertEqual(summary["skipped_updates_total"], 1)
        self.assertAlmostEqual(summary["wc_scored_mean"], 2.5 / 3)
        self.assertAlmostEqual(summary["wc_flagged_first5_mean"], 0.75 / 3)
        self.assertAlmostEqual(summary["wc_flagged_last5_mean"], 0.75 / 3)
        self.assertEqual(summary["wc_total_scored_calls"], 32 * 1 + 32 * 0.5 + 10 * 1 + 32 * 1)

    def test_an_sft_log_has_losses_and_no_reward_series(self):
        run = curves.read_log("sft", self.log("sft.log", SFT_LOG))
        self.assertEqual(run["kind"], "sft")
        self.assertEqual(
            [(s["step"], s["loss"], s["mean_token_accuracy"]) for s in run["steps"]], [(1, 0.5, 0.9), (2, 0.25, 0.95)]
        )
        self.assertNotIn("reward", run["steps"][0])
        self.assertEqual(run["evals"][0]["eval_loss"], 0.002)
        self.assertIsNone(run["summary"]["wc_scored_mean"])
        self.assertEqual(run["summary"]["train_loss"], 0.1986)

    def test_without_a_progress_bar_steps_follow_the_log_order_and_say_so(self):
        text = "\n".join(metric({"loss": str(v)}) for v in (3, 2, 1)) + "\n"
        run = curves.read_log("plain", self.log("plain.log", text))
        self.assertEqual(run["step_source"], "log_order")
        self.assertEqual([s["step"] for s in run["steps"]], [1, 2, 3])

    def test_policy_names_need_the_config_and_the_policy_texts_to_agree(self):
        names = curves.policy_names()
        texts = json.loads(curves.POLICY_TEXTS.read_text(encoding="utf-8"))
        self.assertEqual(sorted(names.values()), sorted(p["name"] for p in texts["wc_policy"]))
        config = curves.WC_CONFIG.read_text(encoding="utf-8")
        renamed = config.replace("# no_directory_oracle", "# no_directory_leak")
        with self.assertRaises(ValueError):
            curves.policy_names(renamed, texts)

    def test_the_output_names_runs_by_label_and_holds_no_host_path(self):
        out = self.root / "curves.json"
        argv = ["--run", f"wc={self.log('grpo.log', GRPO_LOG)}", "--run", f"sft={self.log('sft.log', SFT_LOG)}"]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(curves.main([*argv, "--out-json", str(out)]), 0)
        text = out.read_text(encoding="utf-8")
        self.assertNotIn(self.tmp.name, text)
        self.assertNotIn(str(Path.home()), text)
        report = json.loads(text)
        self.assertEqual([run["label"] for run in report["runs"]], ["wc", "sft"])
        self.assertEqual(report["policies"], curves.policy_names())


if __name__ == "__main__":
    unittest.main()
