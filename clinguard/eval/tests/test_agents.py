"""OpenAI-compatible client: response parsing on a recorded-shape payload, request shape, no credentials."""

from __future__ import annotations

import io
import json
import unittest
import urllib.error
import urllib.request
from unittest import mock

from clinguard.eval.agents import OpenAICompatAgent, parse_chat_completion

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
