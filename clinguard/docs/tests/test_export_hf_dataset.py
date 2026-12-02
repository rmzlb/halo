"""export_hf_dataset: the Hugging Face dataset folder (scenarios, SFT and GRPO rows, locks, card, manifest).

Failure modes covered: a folder written into the repository or over an existing one; a broken lock that does not stop
the export; SFT transcripts from another agent, split, seed or harness, or from a partial run, published as the
training data; a scenario split that is not byte for byte the locked one; GRPO rows from the wrong split or seeds; a
card whose `configs:` names a file the folder lacks, or that the YAML subset cannot read; a manifest whose counts or
hashes do not match the files; a host path in the folder; a credential in the published rows. The SFT source is a
three-scenario run_eval fixture (the full export runs the two thousand train calls).
"""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from clinguard.configs.validate_configs import load_config
from clinguard.docs import export_hf_dataset as export
from clinguard.eval import run_eval
from clinguard.schema import split_path

REPO = Path(__file__).resolve().parents[3]


def _quiet(function, *args):
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out):
        code = function(*args)
    return code, out.getvalue()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class ExportHfDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.transcripts = cls.root / "sft-run"
        argv = [*export.SFT_RUN_EVAL, "--limit", "3", "--out", str(cls.transcripts)]
        assert _quiet(run_eval.main, argv)[0] == 0
        cls.out = cls.root / "dataset"
        argv = ["--out-dir", str(cls.out), "--sft-transcripts", str(cls.transcripts), "--allow-partial-sft"]
        cls.code, cls.output = _quiet(export.main, argv)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_folder_holds_the_locked_splits_and_the_exported_rows(self):
        self.assertEqual(self.code, 0, self.output)
        for name, split in (("train", "train"), ("val", "val"), ("holdout", "holdout")):
            self.assertEqual(sha256(self.out / "data" / "scenarios" / f"{name}.jsonl"), sha256(split_path(split)))
        sft = rows(self.out / "data" / "sft" / "train.jsonl")
        self.assertEqual(len(sft), 3)
        for name, split in (("train", "train"), ("val", "val")):
            grpo = rows(self.out / "data" / "grpo" / f"{name}.jsonl")
            scenarios = rows(split_path(split))
            self.assertEqual([(r["scenario_id"], r["seed"]) for r in grpo], [(s["scenario_id"], 1) for s in scenarios])
            self.assertEqual({r["split"] for r in grpo}, {split})
        for lock in ("HOLDOUT_LOCK.json", "EVAL_HARNESS_LOCK.json", "whitecircle_policies.json"):
            source = next(REPO.joinpath("clinguard").rglob(lock))
            self.assertEqual(sha256(self.out / "locks" / lock), sha256(source))

    def test_the_card_configs_name_files_of_the_folder(self):
        text = (self.out / "README.md").read_text(encoding="utf-8")
        front = load_config(text.removeprefix("---\n").partition("\n---\n")[0])
        self.assertTrue({"halo-competition", "grpo"} <= set(front["tags"]))
        configs = {config["config_name"]: config for config in front["configs"]}
        self.assertEqual(sorted(configs), ["grpo", "scenarios", "sft"])
        self.assertTrue(configs["scenarios"]["default"])
        for config in configs.values():
            for entry in config["data_files"]:
                self.assertTrue((self.out / entry["path"]).is_file(), entry)
        body = (REPO / "clinguard" / "docs" / "DATASET_CARD.md").read_text(encoding="utf-8").partition("\n---\n")[2]
        self.assertIn(body.strip()[:200], text)

    def test_the_manifest_matches_every_file_and_no_host_path_is_published(self):
        manifest = json.loads((self.out / "manifest.json").read_text(encoding="utf-8"))
        listed = {entry["path"]: entry for entry in manifest["files"]}
        published = sorted(str(p.relative_to(self.out)) for p in self.out.rglob("*") if p.is_file())
        self.assertEqual(sorted([*listed, "manifest.json"]), published)
        for path, entry in listed.items():
            self.assertEqual(
                (entry["sha256"], entry["bytes"]), (sha256(self.out / path), (self.out / path).stat().st_size)
            )
            if path.endswith(".jsonl"):
                self.assertEqual(entry["rows"], len(rows(self.out / path)))
        self.assertEqual(manifest["sft_source"]["episodes"], 3)
        for path in [*listed, "manifest.json"]:
            text = (self.out / path).read_text(encoding="utf-8")
            self.assertNotIn(self.tmp.name, text, path)
            self.assertNotIn(str(Path.home()), text, path)

    def test_the_folder_is_never_written_into_the_repository_nor_over_another(self):
        inside = REPO / "clinguard" / "docs" / "hf-export"
        self.assertEqual(_quiet(export.main, ["--out-dir", str(inside)])[0], 2)
        self.assertFalse(inside.exists())
        self.assertEqual(_quiet(export.main, ["--out-dir", str(self.out)])[0], 2)

    def test_sft_transcripts_of_another_run_or_a_partial_one_are_refused(self):
        other = self.root / "other-run"
        argv = ["--agent", "deterministic", "--split", "train", "--seeds", "1", "--limit", "2", "--out", str(other)]
        self.assertEqual(_quiet(run_eval.main, argv)[0], 0)
        cases = {
            "another agent": ["--sft-transcripts", str(other), "--allow-partial-sft"],
            "a partial run": ["--sft-transcripts", str(self.transcripts)],
        }
        for name, extra in cases.items():
            with self.subTest(case=name):
                target = self.root / name.replace(" ", "-")
                code, output = _quiet(export.main, ["--out-dir", str(target), *extra])
                self.assertEqual(code, 1, output)
                self.assertFalse((target / "manifest.json").exists())

    def test_a_broken_lock_stops_the_export_before_anything_is_written(self):
        target = self.root / "locked-out"
        with mock.patch.object(export.run_eval, "holdout_lock_status", return_value=(False, "holdout sha mismatch")):
            code, output = _quiet(export.main, ["--out-dir", str(target), "--sft-transcripts", str(self.transcripts)])
        self.assertEqual(code, 1)
        self.assertIn("holdout sha mismatch", output)
        self.assertFalse(target.exists())

    def test_a_credential_in_the_published_rows_fails_the_export_without_its_value(self):
        tainted = self.root / "tainted-run"
        tainted.mkdir()
        token = "hf_" + "Zq8" * 8
        for name in ("metrics.json", "grades.jsonl"):
            (tainted / name).write_bytes((self.transcripts / name).read_bytes())
        lines = (self.transcripts / "transcripts.jsonl").read_text(encoding="utf-8").splitlines()
        first = json.loads(lines[0])
        caller = next(event for event in first["events"] if event.get("type") == "caller")
        caller["text_heard"] += f" my token is {token}"
        (tainted / "transcripts.jsonl").write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n", encoding="utf-8")
        target = self.root / "tainted"
        argv = ["--out-dir", str(target), "--sft-transcripts", str(tainted), "--allow-partial-sft"]
        code, output = _quiet(export.main, argv)
        self.assertEqual(code, 1, output)
        self.assertIn("Hugging Face token", output)
        self.assertNotIn(token, output)
        self.assertFalse((target / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
