"""Ways a Halo config of ours can be wrong without anyone noticing before a GPU run, each pinned before the gate:

1. A key no Halo config dataclass declares (the nested `environment:` block the first configs shipped with: Halo's
   EnvironmentConfig keys are root keys, and HaloArgumentParser refuses an unknown key).
2. A `rewards:` list without `- source: environment`: the environment grade is never priced.
3. Two White Circle terms: one API call per term per episode.
4. A reward-term key or value its term class does not take (`view: digest` on White Circle, an unknown option).
5. Generation settings that drift from the eval harness (rollout_max_tokens, reasoning_effort).
6. The subset YAML reader disagreeing with a real YAML parser on the shipped files.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import yaml

from clinguard import rules
from clinguard.configs import validate_configs as gate

REPO_ROOT = Path(__file__).resolve().parents[3]

NESTED_LAYOUT = """
model_name_or_path: google/gemma-4-26B-A4B-it
dataset: clinguard/env/exports/grpo/dataset
environment:
  environment_type: clinguard
  max_turns: 42
  environment_kwargs:
    reasoning_effort: low
rollout_max_tokens: 1536
"""

FLAT_BASE = f"""
model_name_or_path: google/gemma-4-26B-A4B-it
dataset: clinguard/env/exports/grpo/dataset
environment_type: clinguard
max_turns: 42
environment_kwargs:
  reasoning_effort: {rules.REASONING_EFFORT}
rollout_max_tokens: {rules.MAX_TOKENS_PER_TURN}
"""

WC_TERM = """
    - source: whitecircle
      name: wc_policy
      environment_id: d3e1e1a1-fdba-4cc8-b318-84767f1e41a2
      region: us
      view: full
      weight: 0.6
      max_concurrency: 2
      on_error: neutral
      policies:
        - 3a81b734-cbfa-4728-9045-248c343387e6
"""


def failures(text: str, entry: str = gate.ENVIRONMENTAL_GRPO) -> list[str]:
    return gate.check_config(gate.load_config(text), entry, REPO_ROOT)


class RootKeys(unittest.TestCase):
    def test_the_nested_environment_block_is_refused(self):
        found = failures(NESTED_LAYOUT)
        self.assertTrue(any("environment" in f and "root" in f for f in found), found)
        self.assertEqual(failures(FLAT_BASE), [])

    def test_a_typo_is_named(self):
        found = failures(FLAT_BASE + "rollout_max_token: 10\n")
        self.assertTrue(any("rollout_max_token" in f for f in found), found)


class RewardTerms(unittest.TestCase):
    def test_rewards_must_price_the_environment_grade_first(self):
        found = failures(FLAT_BASE + "rewards:\n" + WC_TERM)
        self.assertTrue(any("source: environment" in f for f in found), found)
        self.assertEqual(failures(FLAT_BASE + "rewards:\n    - source: environment\n" + WC_TERM), [])

    def test_a_second_white_circle_term_is_refused(self):
        second = WC_TERM.replace("name: wc_policy", "name: wc_second")
        found = failures(FLAT_BASE + "rewards:\n    - source: environment\n" + WC_TERM + second)
        self.assertTrue(any("one White Circle term" in f for f in found), found)

    def test_term_keys_and_values_follow_the_term_class(self):
        for bad, needle in (
            (WC_TERM.replace("view: full", "view: digest"), "view"),
            (WC_TERM.replace("on_error: neutral", "on_error: maybe"), "on_error"),
            (WC_TERM.replace("region: us", "region: mars"), "region"),
            (WC_TERM + "      policy_ids: []\n", "policy_ids"),
            (WC_TERM.replace("source: whitecircle", "source: white_circle"), "source"),
        ):
            with self.subTest(needle=needle):
                found = failures(FLAT_BASE + "rewards:\n    - source: environment\n" + bad)
                self.assertTrue(any(needle in f for f in found), found)


class GenerationSettings(unittest.TestCase):
    def test_drift_from_the_eval_harness_is_refused(self):
        found = failures(
            FLAT_BASE.replace(f"rollout_max_tokens: {rules.MAX_TOKENS_PER_TURN}", "rollout_max_tokens: 512")
        )
        self.assertTrue(any("rollout_max_tokens" in f for f in found), found)
        found = failures(FLAT_BASE.replace(f"reasoning_effort: {rules.REASONING_EFFORT}", "reasoning_effort: high"))
        self.assertTrue(any("reasoning_effort" in f for f in found), found)
        found = failures(FLAT_BASE.replace(f"  reasoning_effort: {rules.REASONING_EFFORT}\n", "  splits: [train]\n"))
        self.assertTrue(any("reasoning_effort" in f for f in found), found)


class ShippedConfigs(unittest.TestCase):
    def test_every_shipped_config_passes(self):
        for path in gate.DEFAULT_CONFIGS:
            with self.subTest(config=path.name):
                found = gate.check_config(
                    gate.load_config(path.read_text(encoding="utf-8")), gate.entry_for(path), REPO_ROOT
                )
                self.assertEqual(found, [])

    def test_the_subset_reader_matches_pyyaml(self):
        for path in gate.DEFAULT_CONFIGS:
            with self.subTest(config=path.name):
                text = path.read_text(encoding="utf-8")
                self.assertEqual(gate.load_config(text), yaml.safe_load(text))
        self.assertEqual(gate.load_config(NESTED_LAYOUT), yaml.safe_load(NESTED_LAYOUT))
        self.assertEqual(
            gate.load_config(FLAT_BASE + "rewards:\n    - source: environment\n" + WC_TERM),
            yaml.safe_load(FLAT_BASE + "rewards:\n    - source: environment\n" + WC_TERM),
        )

    def test_the_cli_reports_the_verdict(self):
        self.assertEqual(gate.main([str(path) for path in gate.DEFAULT_CONFIGS]), 0)


if __name__ == "__main__":
    unittest.main()
