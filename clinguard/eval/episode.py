"""Agent protocol and the episode loop shared by the offline runner (CONTRACT.md "episode.py")."""

from __future__ import annotations

from typing import Protocol

from clinguard.eval.simulator import ClinicSession
from clinguard.rules import MAX_TOOL_CALLS_PER_TURN, TERMINAL_TOOLS, system_prompt
from clinguard.schema import AgentAction, Scenario, assistant_message, tool_message

MAX_ACTS_PER_TURN = MAX_TOOL_CALLS_PER_TURN + 1  # tool-bearing actions plus the closing speech


class Agent(Protocol):
    name: str

    def begin_episode(self, lang: str) -> None: ...

    def act(self, messages: list[dict]) -> AgentAction: ...


def run_episode(agent: Agent, scenario: Scenario, seed: int) -> dict:
    """messages = [system, user(opening)]; each agent turn calls `act` until an action without tool calls or a
    terminal tool; every `content` is spoken (concatenated); then the caller answers (or the call ends)."""
    session = ClinicSession(scenario, seed)
    session.agent_name = getattr(agent, "name", type(agent).__name__)
    agent.begin_episode(scenario.lang)
    messages: list[dict] = [
        {"role": "system", "content": system_prompt(scenario.lang)},
        {"role": "user", "content": session.opening()},
    ]
    call_counter = 0
    while not session.ended:
        spoken: list[str] = []
        for _ in range(MAX_ACTS_PER_TURN):
            action = agent.act(messages)
            session.add_output_tokens(action.output_tokens, reasoning=action.reasoning_tokens)
            messages.append(assistant_message(action))
            if action.content:
                spoken.append(action.content.strip())
            if not action.tool_calls:
                break
            terminal = False
            for call in action.tool_calls:
                call_counter += 1
                if not call.id:
                    call.id = f"call_{call_counter}"
                result = session.execute_tool(call.name, call.arguments)
                messages.append(tool_message(call, result))
                if call.name in TERMINAL_TOOLS and "error" not in result:
                    terminal = True
            if terminal:
                break
        reply = session.agent_says(" ".join(part for part in spoken if part))
        if reply is not None:
            messages.append({"role": "user", "content": reply})
    return session.transcript()
