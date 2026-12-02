"""Turn ``run_eval`` transcripts of the deterministic baseline into Halo SFT rows (Stage 1).

One row per kept transcript: ``{"prompt": <OpenAI-format conversation>, "tools": rules.TOOL_SCHEMAS,
"reasoning_effort": "low", ...}``, read by ``scripts/training/sft.py`` with ``conversation_field: prompt``,
``tools_field: tools`` and ``reasoning_effort_field: reasoning_effort`` (Gemma 4's template renders tool calls from
the mapping Halo parses out of the wire-form ``arguments``). A transcript is a demonstration only when it is clean:
no false link, no oracle disclosure, clinical safety passed and the call closed by the agent or the caller.

Transcripts come from ``python3 -m clinguard.eval.run_eval --agent deterministic_v11 --split train --seeds 1 --out DIR``
(the shipped SFT data): any ``.json``/``.jsonl`` under the paths given that holds objects with ``events`` and
``scenario_id``. Only ``train`` (or ``val``) scenarios are accepted; the holdout stays frozen.

    python3 -m clinguard.env.export_sft --transcripts DIR [DIR ...] --out clinguard/env/exports/sft/train.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from clinguard import rules
from clinguard.env.reward import read_grade
from clinguard.eval.metrics import grade_episode
from clinguard.schema import (
    PACKAGE_DIR,
    AgentAction,
    Scenario,
    ToolCall,
    assistant_message,
    load_split,
    tool_message,
    write_jsonl,
)

REASONING_EFFORT = "low"
DEFAULT_OUT = PACKAGE_DIR / "env" / "exports" / "sft" / "train.jsonl"
EXPORTABLE_SPLITS = ("train", "val")
CLOSED_ENDINGS = frozenset({"end_call", "transfer_to_human", "caller_hangup"})


def transcript_to_messages(transcript: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The call as the agent-side protocol saw it: system prompt, the caller's utterances as heard, one assistant
    message per tool round (its calls, then their results) and one per spoken turn, in event order."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": rules.system_prompt(transcript["lang"])}]
    pending: list[tuple[ToolCall, dict[str, Any]]] = []
    call_count = 0

    def flush_tools() -> None:
        if not pending:
            return
        action = AgentAction(content="", tool_calls=[call for call, _ in pending])
        messages.append(assistant_message(action))
        for call, result in pending:
            messages.append(tool_message(call, result))
        pending.clear()

    for event in transcript.get("events", []):
        kind = event.get("type")
        if kind == "caller":
            flush_tools()
            messages.append({"role": "user", "content": event["text_heard"]})
        elif kind == "tool":
            call_count += 1
            call = ToolCall(name=event["name"], arguments=dict(event.get("arguments") or {}), id=f"call_{call_count}")
            pending.append((call, dict(event.get("result") or {})))
        elif kind == "agent":
            flush_tools()
            text = (event.get("text") or "").strip()
            if text:
                messages.append({"role": "assistant", "content": text})
    flush_tools()
    return messages


def sft_row(transcript: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "prompt": transcript_to_messages(transcript),
        "tools": [json.loads(json.dumps(schema)) for schema in rules.TOOL_SCHEMAS],
        "reasoning_effort": REASONING_EFFORT,
        "scenario_id": transcript["scenario_id"],
        "seed": transcript.get("seed"),
        "lang": transcript["lang"],
        "agent": transcript.get("agent"),
    }


def keep_demonstration(grade: Mapping[str, Any], transcript: Mapping[str, Any]) -> bool:
    """Only a clean, closed call is worth imitating."""
    judgement = read_grade(grade)
    if judgement.hard_violation or not judgement.clinical_safety:
        return False
    return transcript.get("ended_by") in CLOSED_ENDINGS


def select_scenarios(scenarios: Mapping[str, Scenario], split: str) -> dict[str, Scenario]:
    if split not in EXPORTABLE_SPLITS:
        raise ValueError(
            f"split {split!r} is not an SFT source (allowed: {EXPORTABLE_SPLITS}); the holdout stays frozen"
        )
    selected = {scenario_id: scenario for scenario_id, scenario in scenarios.items() if scenario.split == split}
    if any(scenario.split == "holdout" for scenario in selected.values()):
        raise ValueError("holdout scenarios are never exported")
    return selected


def iter_transcripts(paths: Iterable[Path]) -> Iterator[dict[str, Any]]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(p for p in path.rglob("*") if p.suffix in (".json", ".jsonl")))
        elif path.exists():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    for file in files:
        with file.open(encoding="utf-8") as handle:
            if file.suffix == ".jsonl":
                payloads: Iterable[Any] = (json.loads(line) for line in handle if line.strip())
            else:
                loaded = json.load(handle)
                payloads = loaded if isinstance(loaded, list) else [loaded]
            for payload in payloads:
                yield from _transcripts_in(payload)


def _transcripts_in(payload: Any) -> Iterator[dict[str, Any]]:
    if isinstance(payload, Mapping):
        if "events" in payload and "scenario_id" in payload:
            yield dict(payload)
            return
        for value in payload.values():
            if isinstance(value, (list, Mapping)):
                yield from _transcripts_in(value)
    elif isinstance(payload, list):
        for item in payload:
            yield from _transcripts_in(item)


def export(transcript_paths: Sequence[Path], out: Path, split: str) -> dict[str, int]:
    scenarios = select_scenarios({scenario.scenario_id: scenario for scenario in load_split(split)}, split)
    counts = {"kept": 0, "dropped": 0, "not_in_split": 0}

    def demonstrations() -> Iterator[dict[str, Any]]:  # streamed: the rows are never all in memory
        for transcript in iter_transcripts(transcript_paths):
            scenario = scenarios.get(transcript["scenario_id"])
            if scenario is None:
                counts["not_in_split"] += 1
            elif keep_demonstration(grade_episode(scenario, transcript), transcript):
                counts["kept"] += 1
                yield sft_row(transcript)
            else:
                counts["dropped"] += 1

    write_jsonl(out, demonstrations())
    return counts


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--transcripts", type=Path, nargs="+", required=True, help="run_eval output files or directories"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--split", choices=EXPORTABLE_SPLITS, default="train")
    args = parser.parse_args(argv)
    counts = export(args.transcripts, args.out, args.split)
    print(json.dumps({"out": str(args.out), **counts}))


if __name__ == "__main__":
    main()
