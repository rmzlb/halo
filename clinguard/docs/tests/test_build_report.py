"""build_report: the public writeup (data.json and a self-contained index.html) built from the tools' JSON outputs.

Failure modes covered: a number on the page that no input holds (typed into the template, or rounded from another
value); a value copied wrong from compare_runs, conformance, bench_latency or the model check; a local path of the
build host published; an external resource (CDN font or script) that breaks on a Static Space or offline; broken
markup; a missing optional input crashing the build instead of showing a dash; a section the competition requires
(Team lead, Platforms used, Third-party materials) missing; a partner track the Platforms used section does not
disclose; a report written into the repository; the cards drifting from submission.yaml, SUBMISSION.md or
eval_command.sh; training curves or an error analysis passed but not embedded; an error analysis of other runs (split,
seeds, harness) shown beside the results; the residual excerpts of the primary run missing; the SFT data command of the
writeup and the cards drifting from the run the dataset export makes. Only val runs are built, in a temporary
directory.
"""

from __future__ import annotations

import importlib.util
import io
import json
import re
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from html import escape as html_escape
from html.parser import HTMLParser
from http.server import ThreadingHTTPServer
from pathlib import Path

from clinguard.configs.validate_configs import load_config
from clinguard.docs import build_report, error_analysis, export_hf_dataset, extract_training_curves
from clinguard.docs.tests.test_extract_training_curves import GRPO_LOG, SFT_LOG
from clinguard.eval import bench_latency, compare_runs, run_eval
from clinguard.eval.tests.test_bench_latency import _Handler, speaking_script
from clinguard.specs import conformance, model_check

REPO = Path(__file__).resolve().parents[3]
DOCS = REPO / "clinguard" / "docs"
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)*(?!\w)")
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
REQUIRED_TAGS = {"halo-competition", "ft-gemma", "grpo", "white-circle", "telephony", "privacy"}


def _quiet(function, *args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = function(*args)
    return code, out.getvalue(), err.getvalue()


class _Page(HTMLParser):
    """Visible text and accessible labels (outside style, script and axis ticks), tag balance, resources."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, bool]] = []
        self.texts: list[str] = []
        self.errors: list[str] = []
        self.resources: list[str] = []

    def _hidden(self) -> bool:
        return any(hidden for _, hidden in self.stack)

    def _attributes(self, tag: str, attributes: dict) -> None:
        for name in ("src", "href"):
            if attributes.get(name) and not attributes[name].startswith("#"):
                self.resources.append(f"{tag} {name}={attributes[name]}")
        if tag == "link":
            self.resources.append(f"link {attributes}")
        if not self._hidden():
            self.texts += [attributes[name] for name in ("aria-label", "title", "data-tip") if attributes.get(name)]

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        self._attributes(tag, attributes)
        if tag not in VOID:
            hidden = tag in ("style", "script") or "tick" in (attributes.get("class") or "").split()
            self.stack.append((tag, hidden))

    def handle_startendtag(self, tag, attrs):
        self._attributes(tag, dict(attrs))  # a self-closed element (an SVG shape) has nothing to close

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.stack or self.stack[-1][0] != tag:
            self.errors.append(f"</{tag}> closes <{self.stack[-1][0] if self.stack else None}>")
            return
        self.stack.pop()

    def handle_data(self, data):
        if not self._hidden() and data.strip():
            self.texts.append(data)


def esc_text(value) -> str:
    return html_escape(str(value), quote=True)


def _numbers_of(value) -> tuple[list[float], set[str]]:
    numbers: list[float] = []
    tokens: set[str] = set()
    if isinstance(value, dict):
        for item in value.values():
            more, found = _numbers_of(item)
            numbers += more
            tokens |= found
    elif isinstance(value, list):
        for item in value:
            more, found = _numbers_of(item)
            numbers += more
            tokens |= found
    elif isinstance(value, bool):
        pass
    elif isinstance(value, (int, float)):
        numbers.append(float(value))
    elif isinstance(value, str):
        tokens |= set(NUMBER.findall(value))
    return numbers, tokens


def _from_data(token: str, numbers: list[float], tokens: set[str]) -> bool:
    if token in tokens:
        return True
    decimals = len(token.split(".")[1]) if "." in token else 0
    if token.count(".") > 1:
        return False
    if decimals == 0:
        return any(number == int(token) for number in numbers)
    return any(format(number, f".{decimals}f") == token for number in numbers)


class BuildReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.root = root
        runs = []
        for agent in ("deterministic", "deterministic_v11"):
            out = root / agent
            argv = ["--agent", agent, "--split", "val", "--seeds", "1,2", "--limit", "8", "--out", str(out)]
            assert _quiet(run_eval.main, argv)[0] == 0
            runs += ["--run", f"{agent}={out}"]
        cls.compare_json = root / "compare.json"
        assert _quiet(compare_runs.main, [*runs, "--out-json", str(cls.compare_json)])[0] == 0
        cls.conformance_json = root / "conformance.json"
        assert _quiet(conformance.main, [*runs, "--out-json", str(cls.conformance_json)])[0] == 0
        cls.latency_json = cls.bench_latency(root / "latency")
        cls.curves_json = root / "curves.json"
        logs = []
        for label, text in (("sft", SFT_LOG), ("grpo-wc", GRPO_LOG)):
            (root / f"{label}.log").write_text(text, encoding="utf-8")
            logs += ["--run", f"{label}={root / f'{label}.log'}"]
        assert _quiet(extract_training_curves.main, [*logs, "--out-json", str(cls.curves_json)])[0] == 0
        cls.errors_json = root / "errors.json"
        assert _quiet(error_analysis.main, [*runs, "--out-json", str(cls.errors_json)])[0] == 0

        cls.full = root / "full"
        argv = [
            "--compare-json",
            str(cls.compare_json),
            "--conformance-json",
            str(cls.conformance_json),
            "--latency-json",
            f"sft210={cls.latency_json}",
            "--training-curves-json",
            str(cls.curves_json),
            "--error-analysis-json",
            str(cls.errors_json),
            "--model-check",
            "--out-dir",
            str(cls.full),
        ]
        code, _, cls.full_stderr = _quiet(build_report.main, argv)
        assert code == 0, cls.full_stderr
        cls.minimal = root / "minimal"
        assert (
            _quiet(build_report.main, ["--compare-json", str(cls.compare_json), "--out-dir", str(cls.minimal)])[0] == 0
        )

    @classmethod
    def bench_latency(cls, out: Path) -> Path:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        server.daemon_threads, server.requests, server.script = True, [], speaking_script
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/v1"
            argv = ["--base-url", url, "--model", "m", "--limit", "2", "--out", str(out)]
            assert _quiet(bench_latency.main, argv)[0] == 0
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
        return out / "latency.json"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def page(self, directory: Path) -> tuple[str, dict, _Page]:
        html = (directory / "index.html").read_text(encoding="utf-8")
        data = json.loads((directory / "data.json").read_text(encoding="utf-8"))
        parsed = _Page()
        parsed.feed(html)
        parsed.close()
        return html, data, parsed

    def test_every_number_on_the_page_comes_from_data_json(self):
        for directory in (self.full, self.minimal):
            with self.subTest(report=directory.name):
                _, data, parsed = self.page(directory)
                numbers, tokens = _numbers_of(data)
                shown = [token for text in parsed.texts for token in NUMBER.findall(text)]
                self.assertTrue(shown)
                self.assertEqual([t for t in shown if not _from_data(t, numbers, tokens)], [])

    def test_data_json_holds_the_tool_outputs_and_no_local_path(self):
        _, data, _ = self.page(self.full)
        compared = json.loads(self.compare_json.read_text(encoding="utf-8"))
        for source, kept in zip(compared["runs"], data["results"]["runs"], strict=True):
            self.assertEqual(kept["label"], source["label"])
            self.assertEqual(kept["metrics"], source["metrics"])
        checked = json.loads(self.conformance_json.read_text(encoding="utf-8"))["runs"][0]
        kept = data["conformance"]["runs"][0]
        for invariant in model_check.INVARIANTS:
            self.assertEqual(
                {k: kept["invariants"][invariant][k] for k in ("pass", "total")},
                {k: checked["invariants"][invariant][k] for k in ("pass", "total")},
            )
        clean = model_check.explore()
        self.assertEqual(
            (data["model_check"]["states"], data["model_check"]["transitions"]), (clean.states, clean.transitions)
        )
        mutations = data["model_check"]["mutations"]
        self.assertEqual([m["name"] for m in mutations], list(model_check.MUTATIONS))
        self.assertTrue(all(m["caught"] and m["steps"] == len(m["trace"]) - 1 for m in mutations))
        latency = json.loads(self.latency_json.read_text(encoding="utf-8"))
        self.assertEqual(data["latency"][0]["summary"], latency["summary"])
        self.assertEqual(data["training_curves"], json.loads(self.curves_json.read_text(encoding="utf-8")))
        self.assertEqual(data["error_analysis"], json.loads(self.errors_json.read_text(encoding="utf-8")))
        for name in ("data.json", "index.html"):
            text = (self.full / name).read_text(encoding="utf-8")
            self.assertNotIn(self.tmp.name, text, name)
            self.assertNotIn(str(Path.home()), text, name)

    def test_the_page_is_well_formed_self_contained_and_embeds_its_data(self):
        html, data, parsed = self.page(self.full)
        self.assertTrue(html.startswith("<!doctype html>"))
        self.assertEqual(parsed.errors, [])
        self.assertEqual(parsed.stack, [])
        self.assertEqual(parsed.resources, [])
        self.assertNotRegex(html, r"@import|url\(|https?://")
        embedded = re.search(r'<script type="application/json" id="report-data">(.*?)</script>', html, re.S)
        self.assertEqual(json.loads(embedded.group(1)), data)

    def test_the_sections_the_competition_requires_are_there(self):
        html, data, parsed = self.page(self.full)
        text = " ".join(parsed.texts)
        self.assertIn("Team lead: @rmzlb", text)
        for heading in ("Platforms used", "Third-party materials"):
            self.assertIn(f">{heading}</h2>", html)
        for platform in data["platforms"]:
            self.assertIn(platform["name"], text)
        self.assertIn(data["third_party"][0]["name"], text)
        for tab in (
            "Overview",
            "Results",
            "Training",
            "Formal Verification",
            "Latency",
            "White Circle",
            "Reproducibility",
        ):
            self.assertIn(tab, text)

    def test_missing_optional_inputs_show_a_dash(self):
        _, data, parsed = self.page(self.minimal)
        optional = (data["conformance"], data["latency"], data["model_check"], data["training_curves"])
        self.assertEqual((*optional, data["error_analysis"]), (None, [], None, None, None))
        self.assertIn(build_report.MISSING, parsed.texts)

    def test_an_undisclosed_partner_track_is_reported(self):
        platforms = [{"name": "White Circle"}, {"name": "Google Cloud"}]
        self.assertEqual(build_report.undisclosed_partner_tracks(["white-circle", "modal"], platforms), ["modal"])
        self.assertEqual(build_report.undisclosed_partner_tracks(["white-circle"], platforms), [])

    def test_the_report_is_never_written_into_the_repository(self):
        self.assertFalse(build_report.DEFAULT_OUT_DIR.resolve().is_relative_to(REPO))
        inside = REPO / "clinguard" / "docs" / "site"
        code, _, err = _quiet(build_report.main, ["--compare-json", str(self.compare_json), "--out-dir", str(inside)])
        self.assertEqual(code, 2)
        self.assertFalse(inside.exists())

    def test_the_results_show_the_residual_failures_and_the_primary_run_excerpts(self):
        html, data, _ = self.page(self.full)
        analysis = data["error_analysis"]
        primary = next(run for run in analysis["runs"] if run["label"] == analysis["primary"])
        results = html.partition('<section id="results"')[2].partition("</section>")[0]
        self.assertIn("Residual Failure Analysis", results)
        self.assertTrue(primary["examples"])
        self.assertEqual(results.count('<details class="excerpt">'), len(primary["examples"]))
        for example in primary["examples"]:
            self.assertIn(esc_text(example["scenario_id"]), results)
            for turn in example["turns"]:
                if turn["agent"]:
                    self.assertIn(esc_text(turn["agent"]), results)

    def test_an_error_analysis_of_other_runs_is_refused(self):
        other = self.root / "other-seeds"
        argv = ["--agent", "deterministic", "--split", "val", "--seeds", "1", "--limit", "2", "--out", str(other)]
        self.assertEqual(_quiet(run_eval.main, argv)[0], 0)
        errors = self.root / "other-errors.json"
        self.assertEqual(_quiet(error_analysis.main, ["--run", f"d={other}", "--out-json", str(errors)])[0], 0)
        argv = ["--compare-json", str(self.compare_json), "--error-analysis-json", str(errors)]
        with self.assertRaises(SystemExit) as raised:
            _quiet(build_report.main, [*argv, "--out-dir", str(self.root / "mixed")])
        self.assertIn("seeds", str(raised.exception))
        self.assertFalse((self.root / "mixed").exists())

    def test_the_sft_data_command_is_the_one_the_dataset_export_runs(self):
        command = " ".join(["python3 -m clinguard.eval.run_eval", *export_hf_dataset.SFT_RUN_EVAL, "--out DIR"])
        self.assertIn(command, build_report.DATA_COMMANDS)
        for card in ("MODEL_CARD.md", "DATASET_CARD.md"):
            self.assertIn(command, (DOCS / card).read_text(encoding="utf-8"), card)

    def test_the_cards_follow_the_manifest_and_the_eval_command(self):
        manifest = load_config((REPO / "competition" / "submission.yaml").read_text(encoding="utf-8"))
        lead = re.search(r"Team lead: `(@[\w-]+)`", (REPO / "competition" / "SUBMISSION.md").read_text()).group(1)
        usage = next(
            line.lstrip("# ").strip()
            for line in (REPO / "clinguard" / "eval" / "eval_command.sh").read_text().splitlines()
            if "bash clinguard/eval/eval_command.sh" in line
        )
        for card in ("MODEL_CARD.md", "DATASET_CARD.md"):
            with self.subTest(card=card):
                text = (DOCS / card).read_text(encoding="utf-8")
                front, _, body = text.removeprefix("---\n").partition("\n---\n")
                meta = load_config(front)
                self.assertLessEqual(REQUIRED_TAGS, set(meta["tags"]))
                self.assertIn(f"Team lead: {lead}", body)
                self.assertNotIn("<!-- POPULATE_FROM_COMPARE_RUNS -->", body)
                self.assertIn("| metric |", body)
                self.assertIn("ClinGuard-RL", body)
                self.assertIn(usage, body)
                for module in re.findall(r"python3 -m ([\w.]+)", body):
                    self.assertIsNotNone(importlib.util.find_spec(module), module)
        model_meta = load_config((DOCS / "MODEL_CARD.md").read_text().removeprefix("---\n").partition("\n---\n")[0])
        self.assertEqual(model_meta["base_model"], manifest["extra"]["model"])


if __name__ == "__main__":
    unittest.main()
