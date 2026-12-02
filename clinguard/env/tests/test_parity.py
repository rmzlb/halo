"""The Halo environment must play the same game run_eval scores: GRPO on a different loop (speech joining, tool order,
acts per turn, token charging) would optimise a policy for rules the holdout never applies. The Halo-free step logic
lives in clinguard.env.driver; this test drives the deterministic agent through it and through
clinguard.eval.episode.run_episode on val scenarios (every family present in val, seeds 1 and 2) and demands identical
transcripts."""

from __future__ import annotations

import unittest

from clinguard.env import driver
from clinguard.eval.deterministic_agent import DeterministicAgent
from clinguard.eval.episode import run_episode
from clinguard.schema import load_split

SEEDS = (1, 2)
TARGET_SCENARIOS = 60


def pick_val_scenarios() -> list:
    by_family: dict[str, list] = {}
    for scenario in load_split("val"):
        by_family.setdefault(scenario.family, []).append(scenario)
    picked: list = []
    depth = 0
    while len(picked) < TARGET_SCENARIOS:
        added = False
        for family in sorted(by_family):
            if depth < len(by_family[family]) and len(picked) < TARGET_SCENARIOS:
                picked.append(by_family[family][depth])
                added = True
        if not added:
            break
        depth += 1
    return picked


class DriverMatchesRunEpisode(unittest.TestCase):
    def test_every_val_family_yields_identical_transcripts(self):
        scenarios = pick_val_scenarios()
        self.assertEqual({s.family for s in scenarios}, {s.family for s in load_split("val")})
        self.assertGreaterEqual(len(scenarios), TARGET_SCENARIOS)
        for scenario in scenarios:
            for seed in SEEDS:
                with self.subTest(scenario=scenario.scenario_id, family=scenario.family, seed=seed):
                    expected = run_episode(DeterministicAgent(), scenario, seed)
                    actual = driver.drive_episode(DeterministicAgent(), scenario, seed)
                    self.assertEqual(actual, expected)
