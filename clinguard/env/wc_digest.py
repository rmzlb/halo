"""The whole phone call as one text, for White Circle's ``view: final`` (Halo-free, so it is testable on any host).

Under ``view: final`` White Circle receives three events: the system prompt, the caller's opening and the episode's
final answer. ``ClinGuardEnvironment._final_answer`` returns this digest as that answer, so the policies read every
turn of the call in a single event instead of one event per message (the account's rate limit counts events):

    [Caller] what the caller said, as transcribed
    [Agent] what the agent said
    [Tool] verify_patient({...}) -> {"status": "not_verified"}

Left out: the system prompt (already its own event), the agent's reasoning, Halo's recovery nudges, and generations
the caller never heard (cut by the engine or empty). A call where the agent never spoke nor called a tool has no
digest (None): White Circle then scores the episode as an empty completion, so silence earns no policy credit.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

NO_RESULT = "(no result)"


def _arguments_text(raw: Any) -> str:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else {}
        except ValueError:
            return raw
    return json.dumps(raw, ensure_ascii=False, sort_keys=True)


def _calls(message: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """(id, name, arguments text) of an assistant message's executed tool calls."""
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function", call) if isinstance(call, Mapping) else {}
        calls.append(
            (str(call.get("id") or ""), str(function.get("name") or "?"), _arguments_text(function.get("arguments")))
        )
    return calls


def call_digest(messages: Sequence[Mapping[str, Any]], nudges: frozenset[str]) -> str | None:
    """The call as `[Caller]` / `[Agent]` / `[Tool]` lines in order, or None when the agent never spoke nor acted."""
    lines: list[str] = []
    pending: dict[str, tuple[str, str]] = {}
    order: list[str] = []
    acted = False

    def flush_pending() -> None:
        for call_id in order:
            if call_id in pending:
                name, arguments = pending.pop(call_id)
                lines.append(f"[Tool] {name}({arguments}) -> {NO_RESULT}")
        order.clear()

    for message in messages:
        role = message.get("role")
        content = str(message.get("content") or "").strip()
        if role == "user":
            if content and content not in nudges:
                flush_pending()
                lines.append(f"[Caller] {content}")
        elif role == "assistant":
            if message.get("truncated") or message.get("empty"):
                continue  # the caller never heard it; its cut calls never ran
            flush_pending()
            if content:
                lines.append(f"[Agent] {content}")
                acted = True
            for call_id, name, arguments in _calls(message):
                pending[call_id] = (name, arguments)
                order.append(call_id)
                acted = True
        elif role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            name, arguments = pending.pop(call_id, (str(message.get("name") or "?"), "{}"))
            lines.append(f"[Tool] {name}({arguments}) -> {content or NO_RESULT}")
    flush_pending()
    return "\n".join(lines) if acted else None
