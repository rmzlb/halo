"""Launch Halo's environmental GRPO trainer with the ``clinguard`` environment registered.

Halo resolves ``environment_type`` through its registry at import time, so the environment module must be imported
before the stock script runs, and the factory is pickled to Ray rollout actors, so the repository root must sit on
``PYTHONPATH`` for every process (this wrapper exports it before Ray starts). Run from the repository root:

    torchrun --nproc_per_node=2 clinguard/env/train_clinguard.py clinguard/configs/grpo_gemma4_env.yaml [--field=value ...]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.environ["PYTHONPATH"] = os.pathsep.join(part for part in (str(REPO_ROOT), os.environ.get("PYTHONPATH", "")) if part)

import clinguard.env.clinguard_env  # noqa: E402,F401  (registers the "clinguard" environment type)
from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402

if __name__ == "__main__":
    with_distributed_teardown(main)()
