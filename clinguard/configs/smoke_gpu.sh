#!/usr/bin/env bash
# ClinGuard-RL GPU smoke test: 1 trajectory through the Halo driver, 1 async GRPO step, checkpoint reload.
# Runs inside the Halo image (whitehalo==1.3.0), from any directory; logging is off (--report_to=none).
#
# Hardware: one GPU for the vLLM server (started separately, see below) + TRAIN_GPUS for the trainer.
#   Recommended 3 x H200/B200 (26B bf16 + LoRA + activations is tight on 80 GB cards; use expert_parallel_size 2).
# Environment variables (names only): HF_TOKEN (gated Gemma weights), HF_HOME, HALO_SCRATCH (compose scratch dir),
#   VLLM_URL (default http://localhost:8000), TRAIN_GPUS (default 0,1), SMOKE_OUT (default ${HALO_DATA_ROOT:-/tmp}/clinguard-smoke).
#   WHITECIRCLE_API_KEY only for the White Circle config, which this script does not exercise.
# Server, before this script (GPU disjoint from TRAIN_GPUS):
#   VLLM_MODEL=google/gemma-4-26B-A4B-it VLLM_CUDA_DEVICES=2 VLLM_TOOL_PARSER=gemma4 VLLM_REASONING_PARSER=gemma4 \
#   VLLM_CHAT_TEMPLATE=/jinja-templates/gemma4/gemma4-reasoning-effort.jinja HALO_SCRATCH="$HALO_SCRATCH" \
#   docker compose -f docker-compose.vllm.yml up -d vllm-server
#
#   bash clinguard/configs/smoke_gpu.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

VLLM_URL="${VLLM_URL:-http://localhost:8000}"
TRAIN_GPUS="${TRAIN_GPUS:-0,1}"
SMOKE_OUT="${SMOKE_OUT:-${HALO_DATA_ROOT:-/tmp}/clinguard-smoke}"
SEEDS="${SEEDS:-1}"
MODEL="${MODEL:-google/gemma-4-26B-A4B-it}"
CONFIG="clinguard/configs/grpo_gemma4_env.yaml"
DATASET_DIR="clinguard/env/exports/grpo"
NPROC="$(awk -F, '{print NF}' <<<"${TRAIN_GPUS}")"

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${SMOKE_OUT}"

log() { printf '\n==> %s\n' "$*"; }

log "Halo-free unit tests"
python3 -m unittest discover -s clinguard/env -t . -p 'test_*.py'

log "Export scenario rows (train -> train, val -> test) with seeds ${SEEDS}"
python3 -m clinguard.env.export_grpo --out-dir "${DATASET_DIR}" --seeds "${SEEDS}" --save-to-disk

log "Wait for the vLLM server at ${VLLM_URL}"
for _ in $(seq 1 120); do
  if curl -fsS "${VLLM_URL}/health" >/dev/null 2>&1; then break; fi
  sleep 5
done
curl -fsS "${VLLM_URL}/health" >/dev/null

log "1 trajectory through the Halo driver (eval_env, val split, served base model)"
python3 clinguard/env/eval_clinguard.py \
  --training_config "${CONFIG}" \
  --dataset "${DATASET_DIR}/dataset" \
  --split test \
  --context_fields scenario_id seed \
  --base_url "${VLLM_URL}/v1" \
  --model "${MODEL}" \
  --num_examples 1 \
  --num_samples 1 \
  --max_workers 1 \
  --save_trajectories "${SMOKE_OUT}/trajectory.jsonl"
test -s "${SMOKE_OUT}/trajectory.jsonl"

SMOKE_ARGS=(
  --output_dir="${SMOKE_OUT}/ckpt"
  --num_generations=2
  --gradient_accumulation_steps=2
  --rollout_actor_budget=4
  --max_concurrent_rollouts=4
  --eval_rollout_batch_size=4
  --eval_strategy=no
  --eval_on_start=false
  --save_steps=1
  --save_total_limit=2
  --logging_steps=1
  --report_to=none
)

log "1 async GRPO step on GPUs ${TRAIN_GPUS}"
CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" torchrun --nproc_per_node="${NPROC}" \
  clinguard/env/train_clinguard.py "${CONFIG}" "${SMOKE_ARGS[@]}" --max_steps=1
test -d "${SMOKE_OUT}/ckpt/checkpoint-1"

log "Reload checkpoint-1 and train one more step"
CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" torchrun --nproc_per_node="${NPROC}" \
  clinguard/env/train_clinguard.py "${CONFIG}" "${SMOKE_ARGS[@]}" --max_steps=2 \
  --resume_from_checkpoint="${SMOKE_OUT}/ckpt/checkpoint-1"
test -d "${SMOKE_OUT}/ckpt/checkpoint-2"

log "Checkpoints"
find "${SMOKE_OUT}/ckpt" -maxdepth 2 -mindepth 1 | sort
log "Smoke test passed: ${SMOKE_OUT}"
