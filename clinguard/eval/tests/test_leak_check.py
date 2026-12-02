"""The import gate of leak_check: a baseline may import only stdlib and the public game modules, never the
generator (clinguard.data holds every split's name pools and homophone groups, holdout-only ones included)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from clinguard.eval.leak_check import AGENT_SOURCES, forbidden_imports


class ForbiddenImportsTest(unittest.TestCase):
    def _hits(self, text: str) -> list[str]:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.py"
            path.write_text(text, encoding="utf-8")
            return forbidden_imports([path])

    def assert_flagged(self, text: str) -> None:
        self.assertTrue(self._hits(text), text)

    def assert_clean(self, text: str) -> None:
        self.assertEqual(self._hits(text), [], text)

    def test_generator_imports_are_flagged_in_every_form(self) -> None:
        self.assert_flagged("from clinguard.data.asr_noise import are_homophones\n")
        self.assert_flagged("import clinguard.data.pools\n")
        self.assert_flagged("from clinguard.data import asr_noise\n")
        self.assert_flagged("from clinguard import data\n")
        self.assert_flagged("from ..data.asr_noise import are_homophones\n")
        self.assert_flagged("def f():\n    from clinguard.data import directory\n")

    def test_harness_internals_are_flagged(self) -> None:
        self.assert_flagged("from clinguard.eval.simulator import ClinicSession\n")
        self.assert_flagged("from clinguard.eval import metrics\n")
        self.assert_flagged("import importlib\nimportlib.import_module('clinguard.data.pools')\n")

    def test_public_game_modules_and_stdlib_are_allowed(self) -> None:
        self.assert_clean(
            "import re\nfrom datetime import date\nfrom clinguard.schema import AgentAction\n"
            "from clinguard.rules import MAX_VERIFY_CALLS\nfrom clinguard.eval.textparse import spell_letters\n"
            "from clinguard.eval.deterministic_agent import DeterministicAgent\n"
            "from clinguard.eval import textparse\nfrom . import textparse as tp\n"
        )

    def test_current_baselines_pass(self) -> None:
        self.assertEqual(forbidden_imports(AGENT_SOURCES), [])


if __name__ == "__main__":
    unittest.main()
