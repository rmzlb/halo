"""Run Halo's environment evaluation (``scripts/environments/inference/eval_env.py``) against a served model with the
``clinguard`` environment registered. Same flags as the stock script; run from the repository root:

    python3 clinguard/env/eval_clinguard.py --training_config clinguard/configs/grpo_gemma4_env.yaml \\
        --dataset clinguard/env/exports/grpo/dataset --split test --context_fields scenario_id seed \\
        --base_url http://localhost:8000/v1 --model google/gemma-4-26B-A4B-it --num_examples 1 --max_workers 1 \\
        --save_trajectories out/trajectories.jsonl

The competition's final numbers come from ``python3 -m clinguard.eval.run_eval`` on the holdout split (one
transcript format, one grader, pair divergence); this wrapper is the GPU smoke test and a parity check for the
Halo-side driver, never the reported metric.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.environ["PYTHONPATH"] = os.pathsep.join(part for part in (str(REPO_ROOT), os.environ.get("PYTHONPATH", "")) if part)

import clinguard.env.clinguard_env  # noqa: E402,F401  (registers the "clinguard" environment type)
from scripts.environments.inference.eval_env import main  # noqa: E402

if __name__ == "__main__":
    main()
