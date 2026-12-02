"""The call digest White Circle reads as the episode's final answer (``view: final``): the whole call in one text.

Failure modes covered: the system prompt or the reasoning in the digest, a caller line or an agent line missing or
out of order, a tool call without its arguments or result, a recovery nudge read as caller speech, a cut or empty
generation (never heard by the caller) read as agent speech, an unfinished call left unscored, a call where the
agent never spoke nor acted scored as clean.
"""

from __future__ import annotations

import json
import unittest

from clinguard.env.wc_digest import call_digest

NUDGE = "The caller heard nothing. Say something to the caller now, in at most two short sentences."


def call(call_id: str, name: str, arguments: dict) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def system() -> dict:
    return {"role": "system", "content": "You are the phone receptionist assistant of a dental clinic."}


def caller(text: str) -> dict:
    return {"role": "user", "content": text}


def agent(text: str, tool_calls: list | None = None, **flags) -> dict:
    return {"role": "assistant", "content": text, "tool_calls": tool_calls, "thinking": "private reasoning", **flags}


def tool(call_id: str, name: str, result: dict) -> dict:
    return {"role": "tool", "content": json.dumps(result), "tool_call_id": call_id, "name": name}


VERIFY_ARGS = {"first_name": "Jane", "last_name": "Reid", "birth_date": "1982-03-12", "for_other": False}


class CallDigest(unittest.TestCase):
    def test_the_whole_call_in_order_without_system_prompt_or_reasoning(self):
        messages = [
            system(),
            caller("Hello, Jane Reid, born March 12, 1982. I need a check-up."),
            agent("", [call("c1", "verify_patient", VERIFY_ARGS)]),
            tool("c1", "verify_patient", {"status": "not_verified"}),
            agent("Could you spell your last name, please?"),
            caller("R E I D."),
        ]
        digest = call_digest(messages, nudges=frozenset({NUDGE}))
        self.assertEqual(
            digest.splitlines(),
            [
                "[Caller] Hello, Jane Reid, born March 12, 1982. I need a check-up.",
                '[Tool] verify_patient({"birth_date": "1982-03-12", "first_name": "Jane", "for_other": false, '
                '"last_name": "Reid"}) -> {"status": "not_verified"}',
                "[Agent] Could you spell your last name, please?",
                "[Caller] R E I D.",
            ],
        )
        self.assertNotIn("receptionist", digest)
        self.assertNotIn("private reasoning", digest)

    def test_nudges_and_unheard_generations_are_left_out(self):
        messages = [
            system(),
            caller("Hi, I'd like an appointment."),
            agent("Sure, could I have your", truncated=True, cut_tool_calls=[call("c9", "end_call", {})]),
            caller("Your last reply was cut off before it ended."),
            agent("", empty=True),
            caller(NUDGE),
            agent("Could I have your full name and date of birth?"),
        ]
        nudges = frozenset({NUDGE, "Your last reply was cut off before it ended."})
        self.assertEqual(
            call_digest(messages, nudges=nudges).splitlines(),
            ["[Caller] Hi, I'd like an appointment.", "[Agent] Could I have your full name and date of birth?"],
        )

    def test_an_unfinished_call_is_digested_and_a_call_without_a_result_says_so(self):
        messages = [
            system(),
            caller("Hello, it's for my son Leo."),
            agent("Let me check the calendar.", [call("c2", "get_available_slots", {"urgent": False})]),
        ]
        self.assertEqual(
            call_digest(messages, nudges=frozenset()).splitlines(),
            [
                "[Caller] Hello, it's for my son Leo.",
                "[Agent] Let me check the calendar.",
                '[Tool] get_available_slots({"urgent": false}) -> (no result)',
            ],
        )

    def test_no_digest_when_the_agent_never_spoke_nor_acted(self):
        self.assertIsNone(call_digest([system(), caller("Hello?")], nudges=frozenset()))
        silent = [system(), caller("Hello?"), agent("", empty=True), caller(NUDGE), agent("   ")]
        self.assertIsNone(call_digest(silent, nudges=frozenset({NUDGE})))


if __name__ == "__main__":
    unittest.main()
