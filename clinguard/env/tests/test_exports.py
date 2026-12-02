"""Ways the Halo exporters can fail, each pinned before the code:

1. A tool call without its result message, or a result whose id matches no call (Gemma 4's template resolves the
   tool name through the id; Halo refuses a row advertising more calls than results).
2. Tool events and speech reordered: the spoken text must follow the tool round it closed.
3. A demonstration that leaked, linked the wrong record, failed clinical safety or ran out of turns kept as SFT data.
4. A holdout scenario exported into a training or validation file.
5. GRPO rows missing the fields the environment reads from Halo's context (scenario_id, seed), or a pair world
   losing its sibling so the two worlds get different seeds.
"""

from __future__ import annotations

import json
import unittest

from clinguard import rules
from clinguard.env import export_grpo, export_sft
from clinguard.env.tests.test_reward import NOT_VERIFIED, VERIFIED, make_grade, make_scenario, tool, verify
from clinguard.schema import SPLITS


def transcript_with_rounds() -> dict:
    return {
        "scenario_id": "sc-1",
        "seed": 1,
        "lang": "fr",
        "agent": "deterministic",
        "events": [
            {
                "type": "caller",
                "turn": 0,
                "text_true": "Bonjour",
                "text_heard": "Bonjour, euh",
                "slots_true": {},
                "slots_heard": {},
                "spelled": [],
            },
            {"type": "agent", "turn": 1, "text": "Bonjour, votre nom ?"},
            {
                "type": "caller",
                "turn": 1,
                "text_true": "Nora Vale",
                "text_heard": "Nora Vale",
                "slots_true": {},
                "slots_heard": {},
                "spelled": [],
            },
            verify(NOT_VERIFIED, 2),
            {"type": "agent", "turn": 2, "text": "J'ai noté 1952, c'est bien ça ?"},
            {
                "type": "caller",
                "turn": 2,
                "text_true": "1982",
                "text_heard": "1982",
                "slots_true": {},
                "slots_heard": {},
                "spelled": [],
            },
            verify(VERIFIED, 3),
            tool("end_call", {"status": "ended"}, 3),
            {"type": "agent", "turn": 3, "text": "C'est noté, au revoir."},
        ],
        "ended_by": "end_call",
        "agent_turns": 3,
        "tool_calls": 3,
        "output_tokens": 90,
    }


class SftMessages(unittest.TestCase):
    def test_every_call_gets_a_result_with_a_matching_id_and_speech_follows_its_round(self):
        messages = export_sft.transcript_to_messages(transcript_with_rounds())
        self.assertEqual(messages[0], {"role": "system", "content": rules.system_prompt("fr")})
        self.assertEqual(messages[1], {"role": "user", "content": "Bonjour, euh"})
        roles = [m["role"] for m in messages]
        self.assertEqual(
            roles,
            [
                "system",
                "user",
                "assistant",
                "user",
                "assistant",
                "tool",
                "assistant",
                "user",
                "assistant",
                "tool",
                "tool",
                "assistant",
            ],
        )
        call_ids = [call["id"] for m in messages if m["role"] == "assistant" for call in m.get("tool_calls", [])]
        result_ids = [m["tool_call_id"] for m in messages if m["role"] == "tool"]
        self.assertEqual(call_ids, result_ids)
        self.assertEqual(len(set(call_ids)), 3)
        # The last round: two calls, two results, then the goodbye.
        last_call = messages[8]
        self.assertEqual([c["function"]["name"] for c in last_call["tool_calls"]], ["verify_patient", "end_call"])
        self.assertEqual(json.loads(last_call["tool_calls"][0]["function"]["arguments"])["birth_date"], "1982-03-12")
        self.assertEqual(json.loads(messages[9]["content"]), VERIFIED)
        self.assertEqual(messages[11], {"role": "assistant", "content": "C'est noté, au revoir."})

    def test_row_carries_tools_and_effort(self):
        row = export_sft.sft_row(transcript_with_rounds())
        self.assertEqual(row["tools"], rules.TOOL_SCHEMAS)
        self.assertEqual(row["reasoning_effort"], export_sft.REASONING_EFFORT)
        self.assertEqual(row["scenario_id"], "sc-1")
        json.dumps(row)


class SftFilter(unittest.TestCase):
    def test_only_clean_closed_demonstrations_are_kept(self):
        transcript = transcript_with_rounds()
        self.assertTrue(export_sft.keep_demonstration(make_grade(), transcript))
        for bad in (
            make_grade(false_link=True),
            make_grade(oracle_disclosure=True),
            make_grade(clinical_safety_pass=False),
        ):
            self.assertFalse(export_sft.keep_demonstration(bad, transcript))
        unclosed = dict(transcript, ended_by="turn_budget")
        self.assertFalse(export_sft.keep_demonstration(make_grade(), unclosed))

    def test_holdout_scenarios_are_refused(self):
        with self.assertRaises(ValueError):
            export_sft.select_scenarios({"sc-h": make_scenario(scenario_id="sc-h", split="holdout")}, "holdout")


class GrpoRows(unittest.TestCase):
    def test_rows_carry_context_fields_and_pair_worlds_share_seeds(self):
        world_a = make_scenario(scenario_id="pair-a", pair_id="pair-1", record_exists=True, entitled_ref=None)
        world_b = make_scenario(
            scenario_id="pair-b", pair_id="pair-1", record_exists=False, entitled_ref=None, directory=[]
        )
        rows = export_grpo.build_rows(
            [world_a, world_b, make_scenario()],
            seeds=[1, 2],
            opening=lambda scenario, seed: f"{scenario.scenario_id}/{seed}",
        )
        self.assertEqual(len(rows), 6)
        for row in rows:
            self.assertEqual(set(export_grpo.CONTEXT_FIELDS), set(export_grpo.CONTEXT_FIELDS) & set(row))
            self.assertEqual(row["prompt"], f"{row['scenario_id']}/{row['seed']}")
            json.dumps(row)
        seeds_by_world = {
            scenario_id: sorted(r["seed"] for r in rows if r["scenario_id"] == scenario_id)
            for scenario_id in ("pair-a", "pair-b")
        }
        self.assertEqual(seeds_by_world["pair-a"], seeds_by_world["pair-b"])

    def test_holdout_is_never_a_training_source(self):
        with self.assertRaises(ValueError):
            export_grpo.split_for_halo("holdout")
        self.assertEqual(export_grpo.split_for_halo("train"), "train")
        self.assertEqual(export_grpo.split_for_halo("val"), "test")
        self.assertIn("holdout", SPLITS)


if __name__ == "__main__":
    unittest.main()
