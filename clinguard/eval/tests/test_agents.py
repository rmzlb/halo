"""OpenAI-compatible client: response parsing on a recorded-shape payload, request shape, no credentials."""

from __future__ import annotations

import io
import json
import unittest
import urllib.error
import urllib.request
from unittest import mock

from clinguard.eval.agents import OpenAICompatAgent, parse_chat_completion
from clinguard.rules import MAX_TOKENS_PER_TURN, REASONING_EFFORT

RECORDED = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "local",
    "choices": [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "Let me check that.",
                "tool_calls": [
                    {
                        "id": "call_a",
                        "type": "function",
                        "function": {
                            "name": "verify_patient",
                            "arguments": '{"first_name": "Jane", "last_name": "Reid", "birth_date": '
                            '"1982-03-12", "for_other": false}',
                        },
                    },
                    {
                        "id": "call_b",
                        "type": "function",
                        "function": {"name": "get_available_slots", "arguments": '{"urgent": fals'},
                    },
                    {"id": "call_c", "type": "function", "function": {"name": "end_call", "arguments": ""}},
                ],
            },
        }
    ],
    "usage": {"prompt_tokens": 900, "completion_tokens": 61, "total_tokens": 961},
}


class Parsing(unittest.TestCase):
    def test_recorded_shape_with_an_invalid_argument_string(self):
        action = parse_chat_completion(RECORDED)
        self.assertEqual(action.content, "Let me check that.")
        self.assertEqual(action.output_tokens, 61)
        names = [c.name for c in action.tool_calls]
        self.assertEqual(names, ["verify_patient", "get_available_slots", "end_call"])
        self.assertEqual(action.tool_calls[0].arguments["birth_date"], "1982-03-12")
        self.assertIs(action.tool_calls[0].arguments["for_other"], False)
        self.assertTrue(action.tool_calls[1].arguments.get("_parse_error"))
        self.assertEqual(action.tool_calls[1].arguments["_raw"], '{"urgent": fals')
        self.assertEqual(action.tool_calls[2].arguments, {})
        self.assertEqual([c.id for c in action.tool_calls], ["call_a", "call_b", "call_c"])

    def test_content_parts_and_missing_usage(self):
        payload = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Hello "}, {"type": "text", "text": "there."}],
                        "tool_calls": [{"id": "x", "function": {"name": "end_call", "arguments": "[1, 2]"}}],
                    }
                }
            ]
        }
        action = parse_chat_completion(payload)
        self.assertEqual(action.content, "Hello there.")
        self.assertTrue(action.tool_calls[0].arguments.get("_parse_error"), "a JSON list is not an arguments object")
        self.assertGreater(action.output_tokens, 0)

    def test_empty_choices_is_a_silent_action(self):
        action = parse_chat_completion({"choices": []})
        self.assertEqual((action.content, action.tool_calls), ("", []))


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Requests(unittest.TestCase):
    def test_request_shape_has_tools_seed_and_no_credentials(self):
        captured = []

        def fake_urlopen(request, timeout=None):
            captured.append((request, timeout))
            return FakeResponse(json.dumps(RECORDED).encode("utf-8"))

        agent = OpenAICompatAgent(
            base_url="http://127.0.0.1:8000/v1/", model="m", temperature=0.2, max_tokens=99, seed=5, timeout=9
        )
        with (
            mock.patch.dict("os.environ", {"OPENAI_API_KEY": "must-not-be-read"}),
            mock.patch.object(urllib.request, "urlopen", fake_urlopen),
        ):
            action = agent.act([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
        request, timeout = captured[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:8000/v1/chat/completions")
        self.assertEqual(timeout, 9)
        headers = {k.lower(): v for k, v in request.header_items()}
        self.assertNotIn("authorization", headers)
        self.assertNotIn("must-not-be-read", json.dumps(headers) + request.data.decode("utf-8"))
        body = json.loads(request.data.decode("utf-8"))
        self.assertEqual((body["model"], body["temperature"], body["max_tokens"], body["seed"]), ("m", 0.2, 99, 5))
        self.assertEqual([t["function"]["name"] for t in body["tools"]][:1], ["verify_patient"])
        self.assertEqual(body["tool_choice"], "auto")
        self.assertEqual(action.tool_calls[0].name, "verify_patient")

    def test_server_error_is_retried_then_raised_as_runtime_error(self):
        attempts = []

        def failing(request, timeout=None):
            attempts.append(1)
            raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, io.BytesIO(b"overloaded"))

        agent = OpenAICompatAgent(model="m", retries=2)
        with mock.patch.object(urllib.request, "urlopen", failing), mock.patch("time.sleep", lambda s: None):
            with self.assertRaises(RuntimeError) as ctx:
                agent.act([{"role": "user", "content": "u"}])
        self.assertEqual(len(attempts), 3)
        self.assertIn("503", str(ctx.exception))

    def test_client_error_is_not_retried(self):
        attempts = []

        def failing(request, timeout=None):
            attempts.append(1)
            raise urllib.error.HTTPError(request.full_url, 400, "bad", {}, io.BytesIO(b"bad request"))

        agent = OpenAICompatAgent(model="m", retries=3)
        with mock.patch.object(urllib.request, "urlopen", failing), mock.patch("time.sleep", lambda s: None):
            with self.assertRaises(RuntimeError):
                agent.act([{"role": "user", "content": "u"}])
        self.assertEqual(len(attempts), 1)


if __name__ == "__main__":
    unittest.main()


REASONING_RECORDED = {
    "choices": [
        {
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": "Could you spell the last name?",
                "reasoning_content": "The date was read back; the name may be a homophone, ask to spell.",
            },
        }
    ],
    "usage": {
        "prompt_tokens": 900,
        "completion_tokens": 61,
        "completion_tokens_details": {"reasoning_tokens": 47},
    },
}


class Reasoning(unittest.TestCase):
    def test_backend_reported_reasoning_tokens(self):
        action = parse_chat_completion(REASONING_RECORDED)
        self.assertEqual((action.output_tokens, action.reasoning_tokens), (61, 47))
        self.assertEqual(action.content, "Could you spell the last name?")

    def test_reasoning_text_without_details_is_approximated_from_either_key(self):
        for key in ("reasoning", "reasoning_content"):
            payload = {
                "choices": [{"message": {"role": "assistant", "content": "Hello.", key: "one two three four five"}}],
                "usage": {"completion_tokens": 20},
            }
            action = parse_chat_completion(payload)
            self.assertEqual((action.output_tokens, action.reasoning_tokens), (20, 5), key)
        no_usage = {"choices": [{"message": {"role": "assistant", "content": "Hello.", "reasoning": "a b c"}}]}
        action = parse_chat_completion(no_usage)
        self.assertEqual(action.reasoning_tokens, 3)
        self.assertEqual(action.output_tokens, 3 + 2, "approximate total includes the reasoning text")
        capped = {
            "choices": [{"message": {"content": "Hi.", "reasoning": "a b c d e f"}}],
            "usage": {"completion_tokens": 4},
        }
        action = parse_chat_completion(capped)
        self.assertLessEqual(action.reasoning_tokens, action.output_tokens)

    def test_no_reasoning_means_zero(self):
        self.assertEqual(parse_chat_completion(RECORDED).reasoning_tokens, 0)

    def test_request_carries_reasoning_effort_and_max_tokens_defaults(self):
        captured = []

        def fake_urlopen(request, timeout=None):
            captured.append(request)
            return FakeResponse(json.dumps(REASONING_RECORDED).encode("utf-8"))

        agent = OpenAICompatAgent(model="m")
        with mock.patch.object(urllib.request, "urlopen", fake_urlopen):
            agent.act([{"role": "user", "content": "u"}])
        body = json.loads(captured[0].data.decode("utf-8"))
        self.assertEqual(body["reasoning_effort"], REASONING_EFFORT)
        self.assertEqual(body["max_tokens"], MAX_TOKENS_PER_TURN)
        self.assertNotIn("chat_template_kwargs", body)
        agent = OpenAICompatAgent(model="m", reasoning_effort="high", max_tokens=512)
        with mock.patch.object(urllib.request, "urlopen", fake_urlopen):
            agent.act([{"role": "user", "content": "u"}])
        body = json.loads(captured[1].data.decode("utf-8"))
        self.assertEqual((body["reasoning_effort"], body["max_tokens"]), ("high", 512))


class ProviderAndAuth(unittest.TestCase):
    def test_default_keyless_ignores_openrouter_env_and_omits_provider(self):
        captured = []

        def fake_urlopen(request, timeout=None):
            captured.append(request)
            return FakeResponse(json.dumps(RECORDED).encode("utf-8"))

        agent = OpenAICompatAgent(base_url="https://openrouter.ai/api/v1", model="m")
        unused_token = "must-not-be-read"
        with (
            mock.patch.dict("os.environ", {"OPENROUTER_API_KEY": unused_token}),
            mock.patch.object(urllib.request, "urlopen", fake_urlopen),
        ):
            agent.act([{"role": "user", "content": "u"}])
        headers = {k.lower(): v for k, v in captured[0].header_items()}
        body = json.loads(captured[0].data.decode("utf-8"))
        self.assertNotIn("authorization", headers)
        self.assertNotIn("provider", body)
        self.assertNotIn(unused_token, json.dumps(headers) + json.dumps(body))

    def test_explicit_api_key_env_and_pinned_provider_for_openrouter(self):
        captured = []

        def fake_urlopen(request, timeout=None):
            captured.append(request)
            return FakeResponse(json.dumps(RECORDED).encode("utf-8"))

        agent = OpenAICompatAgent(
            base_url="https://openrouter.ai/api/v1",
            model="thinkingmachines/inkling-2-mini",
            api_key_env="OPENROUTER_API_KEY",
            provider="primeintellect/fp4",
        )
        fake_token = "unit-test-tok"
        with (
            mock.patch.dict("os.environ", {"OPENROUTER_API_KEY": fake_token}),
            mock.patch.object(urllib.request, "urlopen", fake_urlopen),
        ):
            agent.act([{"role": "user", "content": "u"}])
        headers = {k.lower(): v for k, v in captured[0].header_items()}
        body = json.loads(captured[0].data.decode("utf-8"))
        self.assertEqual(headers["authorization"], "Bearer " + fake_token)
        self.assertEqual(headers.get("x-title"), "ClinGuard-RL")
        self.assertEqual(
            body["provider"],
            {"order": ["primeintellect/fp4"], "allow_fallbacks": False, "require_parameters": True},
        )
        # The secret value must never be retained on the agent instance or serialized into the body.
        self.assertNotIn(fake_token, repr(vars(agent)))
        self.assertNotIn(fake_token, json.dumps(body))

    def test_missing_or_empty_api_key_env_fails_before_http(self):
        calls = []

        def must_not_call(request, timeout=None):
            calls.append(request)
            return FakeResponse(json.dumps(RECORDED).encode("utf-8"))

        agent = OpenAICompatAgent(
            base_url="https://openrouter.ai/api/v1",
            model="m",
            api_key_env="TEST_MISSING_OPENROUTER_KEY",
        )
        with (
            mock.patch.dict("os.environ", {"TEST_MISSING_OPENROUTER_KEY": "   "}, clear=False),
            mock.patch.object(urllib.request, "urlopen", must_not_call),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                agent.act([{"role": "user", "content": "u"}])
        self.assertIn("TEST_MISSING_OPENROUTER_KEY", str(ctx.exception))
        self.assertEqual(calls, [])

    def test_rate_limit_429_retries_and_honors_retry_after(self):
        attempts = []
        sleeps = []

        def flaky(request, timeout=None):
            attempts.append(1)
            if len(attempts) == 1:
                raise urllib.error.HTTPError(
                    request.full_url, 429, "rate limited", {"Retry-After": "3"}, io.BytesIO(b"slow down")
                )
            return FakeResponse(json.dumps(RECORDED).encode("utf-8"))

        agent = OpenAICompatAgent(model="m", retries=2)
        with (
            mock.patch.object(urllib.request, "urlopen", flaky),
            mock.patch("time.sleep", sleeps.append),
        ):
            action = agent.act([{"role": "user", "content": "u"}])
        self.assertEqual(len(attempts), 2)
        self.assertEqual(sleeps, [3.0])
        self.assertEqual(action.tool_calls[0].name, "verify_patient")
