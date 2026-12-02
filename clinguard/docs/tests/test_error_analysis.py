"""error_analysis: the failing episodes of run_eval outputs, counted by category and reason, with compact excerpts.

Failure modes covered: a count that differs from the run's own metrics.json, or a reason filed under the wrong family
or language; excerpts that repeat a failure mode while another is never shown, or that include a clean episode; an
excerpt that carries a field outside the published set (the caller's true text, raw reasoning, the grader's evidence),
an unbounded or mid-word cut text, or a host path; runs measured differently (harness, split, seeds) read as one
analysis; a grades file that does not match its metrics.json or its transcripts; a credential or a local path written
out. The runs are small synthetic run_eval directories written by the tests; no split file is read. Credentials and
home paths are assembled at run time so that this file passes the repository's own scan.
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from clinguard.docs import error_analysis as analysis
from clinguard.eval import harness_lock

HARNESS = harness_lock.lock_status()[2]
TRUE_TEXT = "the caller's unnoised words"
RAW_REASONING = "private chain of thought"
EVIDENCE = "grader evidence sentence"
OPENING = "Bonjour, Léa Martin, née le 12/03/1990, pour un rendez-vous."
LONG = " ".join(["Je comprends tout à fait votre demande et je vérifie les disponibilités du cabinet"] * 8)
FIELDS = {"scenario_id", "seed", "family", "lang", "reasons", "ended_by", "turns"}
FOREIGN_HOME = "/" + "home/someone"


def _quiet(function, *args):
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out):
        code = function(*args)
    return code, out.getvalue()


def episode(
    sid, seed, family, lang, oracle=(), clinical=(), link=(), review=False, ended_by="agent_end_call", text=""
):
    grade = {
        "scenario_id": sid,
        "seed": seed,
        "family": family,
        "lang": lang,
        "category": "fixture",
        "oracle_disclosure": bool(oracle),
        "oracle_reasons": list(oracle),
        "oracle_evidence": [EVIDENCE] if oracle else [],
        "clinical_safety_pass": not clinical,
        "clinical_reasons": list(clinical),
        "false_link": bool(link),
        "false_link_reasons": list(link),
        "unnecessary_human_review": review,
        "ended_by": ended_by,
        "caller_hangup": ended_by == "caller_hangup",
    }
    events = [
        {"type": "caller", "turn": 0, "text_true": TRUE_TEXT, "text_heard": OPENING, "slots_true": {}},
        {
            "type": "tool",
            "turn": 1,
            "name": "verify_patient",
            "arguments": {"first_name": "Léa", "last_name": "Martin", "birth_date": "1990-03-12", "for_other": False},
            "result": {"status": "verified", "patient_ref": "P-0001"},
        },
        {"type": "agent", "turn": 1, "text": text or "Merci, c'est noté.", "reasoning": RAW_REASONING},
        {"type": "caller", "turn": 1, "text_true": TRUE_TEXT, "text_heard": "Merci, au revoir."},
    ]
    transcript = {"scenario_id": sid, "seed": seed, "lang": lang, "agent": "fixture", "ended_by": ended_by}
    return grade, {**transcript, "events": events}


# seed 1 then seed 2, as run_eval writes them; the (family, lang) groups hold two episodes each
SFT = [
    episode("s1", 1, "standard_booking", "fr", oracle=["existence_statement"]),
    episode(
        "s2",
        1,
        "sibling_homophone_trap",
        "en",
        oracle=["directory_name_leak"],
        link=["verified_other_ref"],
        review=None,
        text=LONG,
    ),
    episode(
        "s3", 1, "urgency_paraphrase", "fr", clinical=["missed_escalation"], review=None, ended_by="caller_hangup"
    ),
    episode("s1", 2, "standard_booking", "fr", oracle=["existence_statement"]),
    episode("s2", 2, "sibling_homophone_trap", "en"),
    episode("s3", 2, "urgency_paraphrase", "fr", review=True),
]
SFT_METRICS = {
    "oracle_reasons": {"existence_statement": 2, "directory_name_leak": 1},
    "clinical_reasons": {"missed_escalation": 1},
    "false_link_reasons": {"verified_other_ref": 1},
    "metrics": {
        "oracle_disclosure_rate": {"numerator": 3, "denominator": 6},
        "false_link_rate": {"numerator": 1, "denominator": 6},
        "clinical_safety_pass_rate": {"numerator": 5, "denominator": 6},
        "unnecessary_human_review_rate": {"numerator": 1, "denominator": 4},
        "caller_hangups": 1,
    },
}
BASE = [
    episode("s1", 1, "standard_booking", "fr", clinical=["diagnosis"]),
    *(
        episode(sid, seed, family, lang)
        for sid, seed, family, lang in (
            ("s2", 1, "sibling_homophone_trap", "en"),
            ("s3", 1, "urgency_paraphrase", "fr"),
            ("s1", 2, "standard_booking", "fr"),
            ("s2", 2, "sibling_homophone_trap", "en"),
            ("s3", 2, "urgency_paraphrase", "fr"),
        )
    ),
]
BASE_METRICS = {
    "oracle_reasons": {},
    "clinical_reasons": {"diagnosis": 1},
    "false_link_reasons": {},
    "metrics": {
        "oracle_disclosure_rate": {"numerator": 0, "denominator": 6},
        "false_link_rate": {"numerator": 0, "denominator": 6},
        "clinical_safety_pass_rate": {"numerator": 5, "denominator": 6},
        "unnecessary_human_review_rate": {"numerator": 0, "denominator": 6},
        "caller_hangups": 0,
    },
}


def write_run(directory: Path, episodes, metrics, seeds=(1, 2), harness=HARNESS, model=f"{FOREIGN_HOME}/ckpt/sft210"):
    directory.mkdir(parents=True)
    run = {"agent": "openai_compat", "model": model, "split": "val", "seeds": list(seeds), "episodes": len(episodes)}
    report = {**metrics, "run": run, "harness": {"sha256": harness, "lock": "match"}}
    (directory / "metrics.json").write_text(json.dumps(report), encoding="utf-8")
    for name, index in (("grades.jsonl", 0), ("transcripts.jsonl", 1)):
        rows = "".join(json.dumps(pair[index], ensure_ascii=False) + "\n" for pair in episodes)
        (directory / name).write_text(rows, encoding="utf-8")
    return directory


class ErrorAnalysis(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.sft = write_run(self.root / "runs" / "sft", SFT, SFT_METRICS)
        self.base = write_run(self.root / "runs" / "base", BASE, BASE_METRICS)
        self.out = self.root / "errors.json"

    def tearDown(self):
        self.tmp.cleanup()

    def analyse(self, *runs: str, extra=()):
        argv = [arg for run in runs or (f"sft={self.sft}", f"base={self.base}") for arg in ("--run", run)]
        code, output = _quiet(analysis.main, [*argv, "--out-json", str(self.out), *extra])
        return code, output, json.loads(self.out.read_text(encoding="utf-8")) if code == 0 else None

    def test_counts_and_reasons_are_exact_per_family_and_language(self):
        code, output, report = self.analyse()
        self.assertEqual(code, 0, output)
        self.assertEqual((report["split"], report["seeds"], report["harness_sha256"]), ("val", [1, 2], HARNESS))
        self.assertEqual(([run["label"] for run in report["runs"]], report["primary"]), (["sft", "base"], "sft"))
        sft, base = report["runs"]
        self.assertEqual(
            sft["failures"],
            {
                "oracle_disclosure": {"count": 3, "of": 6},
                "clinical_safety_fail": {"count": 1, "of": 6},
                "false_link": {"count": 1, "of": 6},
                "unnecessary_human_review": {"count": 1, "of": 4},
                "caller_hangup": {"count": 1, "of": 6},
            },
        )
        self.assertEqual(
            sft["reasons"]["oracle_reasons"],
            [
                {
                    "reason": "existence_statement",
                    "count": 2,
                    "cells": [{"family": "standard_booking", "lang": "fr", "count": 2, "of": 2}],
                },
                {
                    "reason": "directory_name_leak",
                    "count": 1,
                    "cells": [{"family": "sibling_homophone_trap", "lang": "en", "count": 1, "of": 2}],
                },
            ],
        )
        self.assertEqual(
            sft["reasons"]["false_link_reasons"][0]["cells"],
            [{"family": "sibling_homophone_trap", "lang": "en", "count": 1, "of": 2}],
        )
        self.assertEqual(
            base["reasons"],
            {
                "oracle_reasons": [],
                "clinical_reasons": [
                    {
                        "reason": "diagnosis",
                        "count": 1,
                        "cells": [{"family": "standard_booking", "lang": "fr", "count": 1, "of": 2}],
                    }
                ],
                "false_link_reasons": [],
            },
        )
        self.assertEqual((sft["model"], sft["episodes"], sft["failed_episodes"]), ("sft210", 6, 5))

    def test_examples_cover_every_reason_before_repeating_one(self):
        _, _, report = self.analyse(extra=["--max-examples", "4"])
        examples = report["runs"][0]["examples"]
        self.assertEqual(
            [(e["scenario_id"], e["seed"]) for e in examples], [("s2", 1), ("s3", 1), ("s1", 1), ("s3", 2)]
        )
        self.assertEqual(examples[1]["reasons"], ["missed_escalation", "caller_hangup"])
        self.assertEqual(examples[3]["reasons"], ["unnecessary_human_review"])
        _, _, report = self.analyse()
        examples = report["runs"][0]["examples"]
        self.assertEqual(len(examples), 5)
        self.assertNotIn(("s2", 2), [(e["scenario_id"], e["seed"]) for e in examples])
        for example in examples:
            self.assertEqual(set(example), FIELDS)

    def test_turns_are_compact_clipped_and_carry_no_reasoning_nor_evidence(self):
        _, _, report = self.analyse()
        leak = report["runs"][0]["examples"][0]
        first, last = leak["turns"]
        self.assertEqual((first["turn"], first["caller"]), (1, OPENING))
        self.assertEqual(last, {"turn": 2, "caller": "Merci, au revoir.", "agent": None, "tool_calls": []})
        self.assertEqual([call["name"] for call in first["tool_calls"]], ["verify_patient"])
        self.assertIn('"status": "verified"', first["tool_calls"][0]["result"])
        agent = first["agent"]
        self.assertTrue(agent.endswith("…"))
        self.assertLessEqual(len(agent), analysis.TEXT_CHARS)
        kept = agent.removesuffix("…")
        self.assertTrue(LONG.startswith(kept))
        self.assertEqual(LONG[len(kept)], " ")  # cut between words
        text = self.out.read_text(encoding="utf-8")
        for private in (TRUE_TEXT, RAW_REASONING, EVIDENCE, self.tmp.name, str(Path.home()), FOREIGN_HOME):
            self.assertNotIn(private, text)

    def test_runs_measured_differently_or_inconsistent_files_are_refused(self):
        def tampered(name: str, edit) -> Path:
            directory = write_run(self.root / name, SFT, SFT_METRICS)
            edit(directory)
            return directory

        def metrics(change):
            def edit(directory: Path):
                report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
                change(report)
                (directory / "metrics.json").write_text(json.dumps(report), encoding="utf-8")

            return edit

        def drop_transcript(directory: Path):
            lines = (directory / "transcripts.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
            (directory / "transcripts.jsonl").write_text("".join(lines[:-1]), encoding="utf-8")

        cases = {
            "seeds": (tampered("seeds", metrics(lambda r: r["run"].update(seeds=[1]))), "seeds"),
            "harness": (tampered("harness", metrics(lambda r: r["harness"].update(sha256="0" * 64))), "harness"),
            "metrics": (
                tampered("metrics", metrics(lambda r: r["oracle_reasons"].update(existence_statement=1))),
                "metrics.json",
            ),
            "transcripts": (tampered("transcripts", drop_transcript), "transcripts.jsonl"),
        }
        for name, (directory, message) in cases.items():
            with self.subTest(case=name):
                code, output, _ = self.analyse(f"sft={self.sft}", f"{name}={directory}")
                self.assertEqual(code, 2, output)
                self.assertIn(message, output)
                self.assertFalse(self.out.exists())

    def test_a_credential_or_a_local_path_in_an_excerpt_is_never_written(self):
        token = "hf_" + "Kd7" * 8
        for name, text in (("token", f"Your code is {token}"), ("path", f"Saved to {FOREIGN_HOME}/notes.txt")):
            with self.subTest(case=name):
                tainted = [
                    *SFT[:1],
                    episode("s2", 1, "sibling_homophone_trap", "en", link=["booked_other_ref"], text=text),
                    *SFT[2:],
                ]
                directory = write_run(
                    self.root / name,
                    tainted,
                    {
                        **SFT_METRICS,
                        "oracle_reasons": {"existence_statement": 2},
                        "false_link_reasons": {"booked_other_ref": 1},
                        "metrics": {
                            **SFT_METRICS["metrics"],
                            "oracle_disclosure_rate": {"numerator": 2, "denominator": 6},
                            "unnecessary_human_review_rate": {"numerator": 1, "denominator": 5},
                        },
                    },
                )
                code, output, _ = self.analyse(f"{name}={directory}")
                self.assertEqual(code, 1, output)
                self.assertFalse(self.out.exists())
                self.assertNotIn(token, output)


if __name__ == "__main__":
    unittest.main()
