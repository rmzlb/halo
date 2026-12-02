"""The driver's token contract: every action charges the session its total output tokens and, apart, the reasoning
share (`ClinicSession.add_output_tokens(n, reasoning=...)`), so the transcript's token counts and the reward's token
penalty read the same numbers under Halo and under run_eval."""

from __future__ import annotations

import unittest

from clinguard.env.driver import SessionDriver
from clinguard.schema import AgentAction, ToolCall


class RecordingSession:
    def __init__(self) -> None:
        self.ended = False
        self.charges: list[tuple[int, int]] = []
        self.tools: list[tuple[str, dict]] = []
        self.spoken: list[str] = []

    def add_output_tokens(self, n: int, reasoning: int = 0) -> None:
        self.charges.append((int(n), int(reasoning)))

    def execute_tool(self, name: str, arguments: dict) -> dict:
        self.tools.append((name, arguments))
        return {"status": "ok"}

    def agent_says(self, text: str) -> str | None:
        self.spoken.append(text)
        return "caller reply"


class TokenCharging(unittest.TestCase):
    def test_reasoning_tokens_reach_the_session_apart_from_the_total(self):
        session = RecordingSession()
        driver = SessionDriver(session)
        driver.apply(AgentAction(content="One moment.", output_tokens=120, reasoning_tokens=90))
        driver.apply(
            AgentAction(
                content="",
                tool_calls=[ToolCall(name="verify_patient", arguments={"first_name": "Nora"})],
                output_tokens=40,
                reasoning_tokens=0,
            )
        )
        self.assertEqual(session.charges, [(120, 90), (40, 0)])
        self.assertEqual([name for name, _ in session.tools], ["verify_patient"])


if __name__ == "__main__":
    unittest.main()
