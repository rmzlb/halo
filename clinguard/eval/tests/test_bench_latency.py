"""bench_latency: streamed voice latency of simulated calls, against a local SSE chat server (no external network).

Failure modes covered: a request that is not the eval's (streaming flags, reasoning effort, temperature, token
budget, tools); TTFT taken from the empty role chunk instead of the first reasoning, tool or spoken delta; the
silence before the first spoken word measured from the request that speaks instead of from the caller's last
words (the tool-call requests before it are silence too); streamed tool-call arguments split across chunks not
reassembled; usage-only chunks counted in the inter-chunk latency; a silent turn counted in the spoken-latency
statistics; a wrong percentile; the holdout read without --allow-holdout; a failing server leaving a partial
latency.json; the first N scenarios of a family-sorted split instead of a stratified sample; compare columns
reordered.
"""

from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from clinguard.eval import bench_latency
from clinguard.rules import MAX_TOKENS_PER_TURN, REASONING_EFFORT, TOOL_SCHEMAS
from clinguard.schema import load_split

VERIFY_ARGS = '{"first_name": "Ana", "last_name": "Diaz", "birth_date": "1990-01-01", "for_other": false}'
GAP = 0.01  # seconds between two delta chunks of a request


def _chunk(delta: dict | None = None, usage: dict | None = None) -> dict:
    chunk: dict = {"choices": [] if delta is None else [{"index": 0, "delta": delta}]}
    if usage:
        chunk["usage"] = usage
    return chunk


def _role() -> dict:
    return _chunk({"role": "assistant", "content": ""})


def _tool(index: int, call_id: str, name: str, arguments: str) -> dict:
    function = {"name": name, "arguments": arguments}
    return _chunk({"tool_calls": [{"index": index, "id": call_id, "type": "function", "function": function}]})


def _usage(total: int, reasoning: int) -> dict:
    return _chunk(usage={"completion_tokens": total, "completion_tokens_details": {"reasoning_tokens": reasoning}})


def speaking_script(body: dict) -> list[tuple[float, dict | None]]:
    """Caller just spoke: think, then verify_patient (arguments in two chunks). After the tool result: speak in two
    chunks and end the call. (delay before the chunk, chunk or None for [DONE])."""
    if body["messages"][-1]["role"] == "user":
        rest = {"tool_calls": [{"index": 0, "function": {"arguments": VERIFY_ARGS[30:]}}]}
        return [
            (0.0, _role()),
            (2 * GAP, _chunk({"reasoning": "checking the spelling"})),
            (GAP, _tool(0, "call_1", "verify_patient", VERIFY_ARGS[:30])),
            (GAP, _chunk(rest)),
            (0.0, _usage(12, 5)),
            (0.0, None),
        ]
    return [
        (0.0, _role()),
        (3 * GAP, _chunk({"content": "One moment"})),
        (GAP, _chunk({"content": " please."})),
        (GAP, _tool(0, "call_2", "end_call", "{}")),
        (0.0, _usage(8, 0)),
        (0.0, None),
    ]


def silent_script(body: dict) -> list[tuple[float, dict | None]]:
    """Think (vLLM's older field name) and end the call without a word."""
    return [
        (0.0, _role()),
        (GAP, _chunk({"reasoning_content": "nothing to say"})),
        (GAP, _tool(0, "call_1", "end_call", "{}")),
        (0.0, _usage(6, 4)),
        (0.0, None),
    ]


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802 - http.server's naming
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        if self.server.script is None:
            self.send_error(500, "engine down")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for delay, chunk in self.server.script(body):
            time.sleep(delay)
            data = "[DONE]" if chunk is None else json.dumps(chunk)
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()

    def log_message(self, *args):
        pass


def _quiet(function, *args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = function(*args)
    return code, out.getvalue(), err.getvalue()


class BenchLatency(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.daemon_threads = True
        self.server.requests = []
        self.server.script = speaking_script
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.tmp.cleanup()

    def bench(self, *extra: str) -> tuple[int, str, Path]:
        out = Path(self.tmp.name) / "out"
        argv = ["--base-url", self.url, "--model", "m", "--limit", "2", "--seeds", "1", "--out", str(out), *extra]
        code, stdout, _ = _quiet(bench_latency.main, argv)
        return code, stdout, out / "latency.json"

    def test_requests_are_the_eval_requests_streamed_with_usage(self):
        agent = bench_latency.StreamingAgent(base_url=self.url, model="m")
        agent.act([{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}])
        body = self.server.requests[0]
        self.assertTrue(body["stream"])
        self.assertEqual(body["stream_options"], {"include_usage": True})
        self.assertEqual(body["reasoning_effort"], REASONING_EFFORT)
        self.assertEqual((body["temperature"], body["max_tokens"]), (0.0, MAX_TOKENS_PER_TURN))
        self.assertEqual((body["model"], body["tools"], body["tool_choice"]), ("m", TOOL_SCHEMAS, "auto"))

    def test_streamed_tool_calls_and_words_become_the_same_actions_as_without_streaming(self):
        agent = bench_latency.StreamingAgent(base_url=self.url, model="m")
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]
        action = agent.act(messages)
        self.assertEqual(
            [(c.id, c.name, c.arguments) for c in action.tool_calls],
            [("call_1", "verify_patient", json.loads(VERIFY_ARGS))],
        )
        self.assertEqual((action.content, action.output_tokens, action.reasoning_tokens), ("", 12, 5))
        messages.append({"role": "tool", "tool_call_id": "call_1", "content": "{}"})
        action = agent.act(messages)
        self.assertEqual(action.content, "One moment please.")
        self.assertEqual([c.name for c in action.tool_calls], ["end_call"])

    def test_a_turn_is_timed_from_the_callers_words_through_its_tool_requests(self):
        code, stdout, path = self.bench("--concurrency", "2")
        self.assertEqual(code, 0, stdout)
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["run"]["split"], "val")
        self.assertEqual(report["run"]["concurrency"], 2)
        self.assertEqual(len(report["turns"]), 2)  # one turn per call: verify, then speak and end_call
        ms = GAP * 1000
        for turn in report["turns"]:
            self.assertEqual((turn["requests"], turn["tool_calls"], turn["spoken"]), (2, 2, True))
            self.assertEqual((turn["reasoning_tokens"], turn["visible_tokens"]), (5, 15))
            self.assertGreaterEqual(turn["ttft_ms"], 1.5 * ms)  # the reasoning delta, not the role chunk at 0
            self.assertGreaterEqual(turn["ttfs_ms"], turn["ttft_ms"] + 4.5 * ms)  # behind the whole tool request
            self.assertGreaterEqual(turn["turn_ms"], turn["ttfs_ms"] + 1.5 * ms)
            self.assertGreaterEqual(turn["itl_ms"], 0.8 * ms)  # gaps between delta chunks only
            self.assertLess(turn["itl_ms"], 6 * ms)
        self.assertEqual(report["summary"]["ttfs_ms"]["n"], 2)
        self.assertIn("| metric | p50 | p95 | mean | n |", stdout)

    def test_silent_turns_are_counted_but_kept_out_of_the_spoken_statistics(self):
        self.server.script = silent_script
        code, stdout, path = self.bench()
        self.assertEqual(code, 0, stdout)
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["counts"]["silent_turns"], 2)
        self.assertEqual(report["counts"]["spoken_turns"], 0)
        self.assertTrue(all(turn["ttfs_ms"] is None and not turn["spoken"] for turn in report["turns"]))
        self.assertEqual(report["summary"]["ttfs_ms"], {"p50": None, "p95": None, "mean": None, "n": 0})

    def test_percentiles_interpolate_between_order_statistics(self):
        cases = {
            (10.0, 20.0, 30.0, 40.0): {"p50": 25.0, "p95": 38.5, "mean": 25.0, "n": 4},
            (7.0,): {"p50": 7.0, "p95": 7.0, "mean": 7.0, "n": 1},
            (): {"p50": None, "p95": None, "mean": None, "n": 0},
        }
        for values, expected in cases.items():
            self.assertEqual(bench_latency.distribution(list(values)), expected, values)

    def test_holdout_is_refused_without_reading_it_and_a_failing_server_writes_nothing(self):
        with mock.patch.object(bench_latency, "load_split", side_effect=AssertionError("split read")):
            code, _, path = self.bench("--split", "holdout")
        self.assertEqual(code, 2)
        self.assertFalse(path.exists())
        self.server.script = None
        code, _, path = self.bench()
        self.assertEqual(code, 1)
        self.assertFalse(path.exists())

    def test_the_sample_is_stratified_over_families(self):
        val = load_split("val")
        families = sorted({s.family for s in val})
        sample = bench_latency.select_scenarios(val, 24)
        self.assertEqual(len(sample), 24)
        self.assertEqual(sorted({s.family for s in sample[: len(families)]}), families)
        self.assertEqual(
            [s.scenario_id for s in sample], [s.scenario_id for s in bench_latency.select_scenarios(val, 24)]
        )

    def test_compare_puts_runs_side_by_side_in_the_given_order(self):
        code, _, path = self.bench()
        self.assertEqual(code, 0)
        report = json.loads(path.read_text(encoding="utf-8"))
        report["summary"]["ttfs_ms"]["p50"] = 123.45
        other = Path(self.tmp.name) / "other.json"
        other.write_text(json.dumps(report), encoding="utf-8")
        code, out, _ = _quiet(bench_latency.main, ["--compare", f"sft210={path}", "--compare", f"rl={other}"])
        self.assertEqual(code, 0)
        header = next(line for line in out.splitlines() if line.startswith("| metric"))
        self.assertLess(header.index("sft210"), header.index("rl"))
        row = next(line for line in out.splitlines() if line.startswith("| ttfs_ms p50"))
        self.assertEqual(row.split("|")[3].strip(), "123.5")


if __name__ == "__main__":
    unittest.main()
