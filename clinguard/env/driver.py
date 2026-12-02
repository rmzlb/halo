"""Halo-free step logic shared by the Halo environment and the offline loop.

``clinguard.eval.episode.run_episode`` pulls actions from an agent in a loop; Halo pushes one assistant message at a
time. :class:`SessionDriver` applies the exact rules of that loop to one action: charge the action's output tokens
(total and reasoning share, ``AgentAction.output_tokens`` / ``reasoning_tokens``), queue its spoken content, execute its tool calls in order through ``ClinicSession`` (ids assigned as ``call_<n>``
when missing), end the spoken turn on an action without tool calls, after a terminal tool that succeeded, or after
``MAX_ACTS_PER_TURN`` actions, then hand the joined speech to ``agent_says``. :func:`drive_episode` rebuilds
``run_episode`` on top of it; the parity test in ``tests/test_parity.py`` demands identical transcripts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from clinguard.eval.episode import MAX_ACTS_PER_TURN, Agent
from clinguard.eval.simulator import ClinicSession
from clinguard.rules import TERMINAL_TOOLS, system_prompt
from clinguard.schema import AgentAction, Scenario, ToolCall, assistant_message, tool_message


def join_speech(parts: list[str]) -> str:
    """What the caller hears from one spoken turn: the non-empty stripped contents joined by a single space."""
    return " ".join(part for part in parts if part)


@dataclass
class StepResult:
    tool_results: list[tuple[ToolCall, dict[str, Any]]] = field(default_factory=list)
    caller_reply: str | None = None  # the caller's next utterance when the spoken turn ended and the call goes on
    turn_ended: bool = False
    call_ended: bool = False


class SessionDriver:
    def __init__(self, session: ClinicSession) -> None:
        self.session = session
        self._spoken: list[str] = []
        self._acts = 0
        self._call_counter = 0

    def apply(self, action: AgentAction) -> StepResult:
        session = self.session
        if session.ended:
            raise RuntimeError("the call has ended; no further action can be applied")
        session.add_output_tokens(action.output_tokens, reasoning=action.reasoning_tokens)
        self._acts += 1
        if action.content:
            self._spoken.append(action.content.strip())
        results: list[tuple[ToolCall, dict[str, Any]]] = []
        terminal = False
        for call in action.tool_calls:
            self._call_counter += 1
            if not call.id:
                call.id = f"call_{self._call_counter}"
            result = session.execute_tool(call.name, call.arguments)
            results.append((call, result))
            if call.name in TERMINAL_TOOLS and "error" not in result:
                terminal = True
        turn_ended = not action.tool_calls or terminal or self._acts >= MAX_ACTS_PER_TURN
        reply = None
        if turn_ended:
            reply = session.agent_says(join_speech(self._spoken))
            self._spoken = []
            self._acts = 0
        return StepResult(tool_results=results, caller_reply=reply, turn_ended=turn_ended, call_ended=session.ended)


def drive_episode(agent: Agent, scenario: Scenario, seed: int) -> dict:
    """``run_episode`` expressed through the driver; same messages, same transcript."""
    session = ClinicSession(scenario, seed)
    session.agent_name = getattr(agent, "name", type(agent).__name__)
    agent.begin_episode(scenario.lang)
    messages: list[dict] = [
        {"role": "system", "content": system_prompt(scenario.lang)},
        {"role": "user", "content": session.opening()},
    ]
    driver = SessionDriver(session)
    while not session.ended:
        action = agent.act(messages)
        messages.append(assistant_message(action))
        step = driver.apply(action)
        for call, result in step.tool_results:
            messages.append(tool_message(call, result))
        if step.caller_reply is not None:
            messages.append({"role": "user", "content": step.caller_reply})
    return session.transcript()


__all__ = ["SessionDriver", "StepResult", "drive_episode", "join_speech"]
