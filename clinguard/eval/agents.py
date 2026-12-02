"""Agents backed by a local, keyless OpenAI-compatible chat server (vLLM, SGLang...). stdlib only.

The eval command never carries an API key: the server is expected on localhost without authentication, and no
key environment variable is read.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from clinguard.rules import MAX_TOKENS_PER_TURN, REASONING_EFFORT, TOOL_SCHEMAS
from clinguard.schema import AgentAction, ToolCall, approx_tokens


def _text(value: Any) -> str:
    if isinstance(value, list):  # some servers return content parts
        value = "".join(part.get("text", "") for part in value if isinstance(part, dict))
    return (value or "").strip() if isinstance(value, str) else ""


def parse_chat_completion(payload: dict) -> AgentAction:
    """Turn one /chat/completions response into an AgentAction. Invalid JSON tool arguments become a tool call
    with `{"_raw": ..., "_parse_error": true}` so the session records an invalid call instead of crashing.
    Reasoning: text from `message.reasoning` or `message.reasoning_content`; its token count from
    `usage.completion_tokens_details.reasoning_tokens` when reported, else `approx_tokens` of that text."""
    choices = payload.get("choices") or []
    message = (choices[0].get("message") if choices else None) or {}
    content = _text(message.get("content"))
    reasoning_text = _text(message.get("reasoning")) or _text(message.get("reasoning_content"))
    tool_calls: list[ToolCall] = []
    for raw in message.get("tool_calls") or []:
        function = raw.get("function") or {}
        name = str(function.get("name") or raw.get("name") or "")
        arguments = function.get("arguments")
        if isinstance(arguments, dict):
            parsed: Any = arguments
        else:
            try:
                parsed = json.loads(arguments) if arguments not in (None, "") else {}
            except (json.JSONDecodeError, TypeError):
                parsed = {"_raw": str(arguments), "_parse_error": True}
            if not isinstance(parsed, dict):
                parsed = {"_raw": str(arguments), "_parse_error": True}
        tool_calls.append(ToolCall(name=name, arguments=parsed, id=str(raw.get("id") or "")))
    usage = payload.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    if not isinstance(reasoning, int):
        reasoning = approx_tokens(reasoning_text)
    tokens = usage.get("completion_tokens")
    if not isinstance(tokens, int):
        tokens = (
            approx_tokens(content)
            + sum(
                approx_tokens(call.name) + approx_tokens(json.dumps(call.arguments, ensure_ascii=False))
                for call in tool_calls
            )
            + reasoning
        )
    return AgentAction(
        content=content, tool_calls=tool_calls, output_tokens=tokens, reasoning_tokens=max(0, min(reasoning, tokens))
    )


class OpenAICompatAgent:
    """POST {base_url}/chat/completions with tools=rules.TOOL_SCHEMAS. Stateless across episodes."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "",
        temperature: float = 0.0,
        max_tokens: int = MAX_TOKENS_PER_TURN,
        seed: int | None = 0,
        timeout: float = 120.0,
        retries: int = 3,
        extra_body: dict | None = None,
        reasoning_effort: str | None = REASONING_EFFORT,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.seed = seed
        self.timeout = timeout
        self.retries = retries
        self.extra_body = dict(extra_body or {})
        self.name = f"openai_compat:{model or 'default'}"
        self.lang = "en"

    def begin_episode(self, lang: str) -> None:
        self.lang = lang

    def act(self, messages: list[dict]) -> AgentAction:
        return parse_chat_completion(self._post(self.request_body(messages)))

    def request_body(self, messages: list[dict]) -> dict[str, Any]:
        """The /chat/completions body of one action (bench_latency streams the same body)."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": TOOL_SCHEMAS,
            "tool_choice": "auto",
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort:  # top-level field, as Halo's engine wire sends it (not a chat_template_kwarg)
            body["reasoning_effort"] = self.reasoning_effort
        if self.seed is not None:
            body["seed"] = self.seed
        body.update(self.extra_body)
        return body

    def _post(self, body: dict) -> dict:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", "replace")[:500]
                last_error = RuntimeError(f"HTTP {error.code} from {self.base_url}: {detail}")
                if 400 <= error.code < 500 and error.code != 429:
                    break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
                last_error = error
            if attempt < self.retries:
                time.sleep(min(2.0**attempt, 8.0))
        raise RuntimeError(f"chat completion failed after {self.retries + 1} attempts: {last_error}")
