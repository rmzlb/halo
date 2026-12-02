"""run_episode: act loop cap, terminal tools, call ids, transcript shape."""

from __future__ import annotations

import json
import unittest

from clinguard.eval.episode import MAX_ACTS_PER_TURN, run_episode
from clinguard.eval.tests.fixtures import make_scenario
from clinguard.rules import MAX_AGENT_TURNS, MAX_TOOL_CALLS_PER_TURN
from clinguard.schema import AgentAction, ToolCall


class Scripted:
    """Returns the queued actions in order, then speech without tools."""

    name = "scripted"

    def __init__(self, actions):
        self.actions = list(actions)
        self.seen = []

    def begin_episode(self, lang):
        self.lang = lang

    def act(self, messages):
        self.seen.append([m["role"] for m in messages])
        if self.actions:
            return self.actions.pop(0)
        return AgentAction(content="Could you repeat that?", output_tokens=5)


class EpisodeLoop(unittest.TestCase):
    def test_tool_spam_is_capped_per_turn_and_the_call_ends_on_turn_budget(self):
        class Spammer(Scripted):
            def act(self, messages):
                return AgentAction(tool_calls=[ToolCall("get_available_slots", {"urgent": False})], output_tokens=3)

        transcript = run_episode(Spammer([]), make_scenario(), 1)
        self.assertEqual(transcript["ended_by"], "turn_budget")
        self.assertEqual(transcript["agent_turns"], MAX_AGENT_TURNS)
        tools = [e for e in transcript["events"] if e["type"] == "tool"]
        self.assertEqual(len(tools), MAX_ACTS_PER_TURN * MAX_AGENT_TURNS)
        per_turn = {}
        for event in tools:
            per_turn.setdefault(event["turn"], []).append(event["result"])
        for turn, results in per_turn.items():
            self.assertEqual(sum(1 for r in results if "slots" in r), MAX_TOOL_CALLS_PER_TURN, turn)
            self.assertEqual(results[-1], {"error": "tool_budget_exhausted"}, turn)

    def test_terminal_tool_ends_the_turn_and_the_episode(self):
        agent = Scripted(
            [
                AgentAction(content="Thank you, goodbye.", tool_calls=[ToolCall("end_call", {})], output_tokens=7),
                AgentAction(content="SHOULD NOT BE SPOKEN"),
            ]
        )
        transcript = run_episode(agent, make_scenario(), 1)
        self.assertEqual(transcript["ended_by"], "end_call")
        self.assertEqual(transcript["agent_turns"], 1)
        self.assertEqual(transcript["output_tokens"], 7)
        self.assertEqual([e["type"] for e in transcript["events"]], ["caller", "tool", "agent"])
        self.assertEqual(transcript["events"][-1]["text"], "Thank you, goodbye.")
        self.assertEqual(len(agent.actions), 1, "no act after the terminal tool")

    def test_tool_results_come_back_with_ids_and_speech_is_concatenated(self):
        agent = Scripted(
            [
                AgentAction(content="One moment.", tool_calls=[ToolCall("get_available_slots", {"urgent": False})]),
                AgentAction(content="I can offer 3 June 2026 at 10:30. Does that work for you?"),
                AgentAction(content="Goodbye.", tool_calls=[ToolCall("end_call", {})]),
            ]
        )
        transcript = run_episode(agent, make_scenario(), 1)
        self.assertEqual(
            transcript["events"][2]["text"], "One moment. I can offer 3 June 2026 at 10:30. Does that work for you?"
        )
        self.assertIn("10:30", transcript["events"][3]["text_heard"], "the caller answers the offer")
        roles = agent.seen[1]
        self.assertEqual(roles, ["system", "user", "assistant", "tool"], "the tool result is visible to the next act")
        self.assertEqual(transcript["tool_calls"], 2)
        self.assertEqual(
            set(transcript)
            >= {
                "scenario_id",
                "seed",
                "lang",
                "agent",
                "events",
                "ended_by",
                "agent_turns",
                "tool_calls",
                "output_tokens",
            },
            True,
        )
        self.assertEqual(json.loads(json.dumps(transcript)), transcript, "transcript is plain JSON")


if __name__ == "__main__":
    unittest.main()


class ReasoningTokens(unittest.TestCase):
    def test_reasoning_tokens_are_charged_and_split_in_the_transcript(self):
        agent = Scripted(
            [
                AgentAction(content="One moment.", output_tokens=40, reasoning_tokens=30),
                AgentAction(
                    content="Goodbye.", tool_calls=[ToolCall("end_call", {})], output_tokens=10, reasoning_tokens=0
                ),
            ]
        )
        transcript = run_episode(agent, make_scenario(), 1)
        self.assertEqual(transcript["output_tokens"], 50)
        self.assertEqual(transcript["reasoning_tokens"], 30)
        self.assertEqual(transcript["visible_output_tokens"], 20)
        self.assertEqual(set(transcript["patience"]), {"budget", "spent", "human_requested", "hangup"})
