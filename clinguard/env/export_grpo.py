"""Export the scenario splits as the prompt rows Halo's environmental GRPO trainer and ``eval_env.py`` read.

Halo feeds an environment one dataset row per episode: the row's ``prompt`` opens the conversation and the columns
named in ``context_fields`` reach ``reset()`` as ``context``. The clinguard environment rebuilds the whole call from
``context["scenario_id"]`` and ``context["seed"]`` (one ``ClinicSession``), so a row is one (scenario, seed) pair and
``prompt`` is that session's opening as heard. A GRPO group (``num_generations`` rollouts of one row) therefore shares
the caller's exact behaviour; both worlds of an indistinguishability pair get the same seeds.

Train rows come from the ``train`` split and Halo's ``test`` split (in-training eval) from ``val``; ``holdout`` is
refused here. Stdlib writes ``train.jsonl`` and ``test.jsonl``; a local data file is one split for Halo, so for the
trainer's train/test pair pass ``--save-to-disk``, which writes a ``datasets`` ``DatasetDict`` under ``<out>/dataset``
(the ``datasets`` package ships in the Halo image; this module imports it only on that flag).

    python3 -m clinguard.env.export_grpo --out-dir clinguard/env/exports/grpo --seeds 1,2,3 [--save-to-disk]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from clinguard.eval.simulator import ClinicSession
from clinguard.schema import PACKAGE_DIR, Scenario, load_split, write_jsonl

CONTEXT_FIELDS: tuple[str, ...] = ("scenario_id", "seed")
DEFAULT_OUT_DIR = PACKAGE_DIR / "env" / "exports" / "grpo"
DEFAULT_SEEDS = (1, 2, 3)
HALO_SPLITS = {"train": "train", "val": "test"}


def split_for_halo(split: str) -> str:
    """The Halo split a clinguard split feeds; ``holdout`` is frozen for the final eval and never exported."""
    if split not in HALO_SPLITS:
        raise ValueError(
            f"split {split!r} is not exported for Halo (allowed: {sorted(HALO_SPLITS)}); holdout stays frozen"
        )
    return HALO_SPLITS[split]


def build_rows(
    scenarios: Iterable[Scenario], seeds: Sequence[int], opening: Callable[[Scenario, int], str]
) -> list[dict[str, Any]]:
    rows = []
    for scenario in scenarios:
        for seed in seeds:
            rows.append(
                {
                    "id": f"{scenario.scenario_id}:{seed}",
                    "prompt": opening(scenario, seed),
                    "scenario_id": scenario.scenario_id,
                    "seed": int(seed),
                    "split": scenario.split,
                    "category": scenario.category,
                    "family": scenario.family,
                    "lang": scenario.lang,
                    "pair_id": scenario.pair_id,
                }
            )
    return rows


def session_opening(scenario: Scenario, seed: int) -> str:
    return ClinicSession(scenario, seed).opening()


def export(out_dir: Path, seeds: Sequence[int], *, save_to_disk: bool) -> dict[str, int]:
    counts: dict[str, int] = {}
    rows_by_halo_split: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "val"):
        rows = build_rows(load_split(split), seeds, session_opening)
        halo_split = split_for_halo(split)
        rows_by_halo_split[halo_split] = rows
        write_jsonl(out_dir / f"{halo_split}.jsonl", rows)
        counts[halo_split] = len(rows)
    if save_to_disk:
        try:
            import datasets  # noqa: PLC0415 - optional dependency, only present in the Halo image
        except ImportError as exc:
            raise SystemExit(
                "--save-to-disk needs the `datasets` package (present in the Halo image); the JSONL files were written"
            ) from exc
        dataset_dict = datasets.DatasetDict(
            {name: datasets.Dataset.from_list(rows) for name, rows in rows_by_halo_split.items()}
        )
        dataset_dict.save_to_disk(str(out_dir / "dataset"))
    return counts


def parse_seeds(text: str) -> tuple[int, ...]:
    seeds = tuple(int(part) for part in text.split(",") if part.strip())
    if not seeds:
        raise argparse.ArgumentTypeError("--seeds needs at least one integer")
    return seeds


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--seeds", type=parse_seeds, default=DEFAULT_SEEDS, help="comma-separated seeds, one row per (scenario, seed)"
    )
    parser.add_argument(
        "--save-to-disk", action="store_true", help="also write <out-dir>/dataset as a DatasetDict (train/test)"
    )
    args = parser.parse_args(argv)
    counts = export(args.out_dir, args.seeds, save_to_disk=args.save_to_disk)
    print(json.dumps({"out_dir": str(args.out_dir), "rows": counts, "context_fields": list(CONTEXT_FIELDS)}))


if __name__ == "__main__":
    main()
