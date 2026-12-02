#!/usr/bin/env bash
# ClinGuard-RL GPU smoke test: config gate, 1 trajectory through the Halo driver, 1 async GRPO step (weight sync to the
# server included), reload of checkpoint-1 and a second step. USE_WC=1 runs the White Circle config instead.
#
# Runs on the GPU host from the repository root with Docker: the server is Halo's docker-compose.vllm.yml recipe
# (VLLM_IMAGE, default halo:vllm-0.32.0-1.3.0), the trainer its `training` service (TRAIN_IMAGE, default
# halo:blackwell-1.3.0; halo:hopper-1.3.0 on H100/H200), which mounts this checkout at /workspace and HALO_SCRATCH at
# its own path. Logging is off (--report_to=none).
#
# Topology, default 2 GPUs: VLLM_GPU=1 serves (TP=1), TRAIN_GPUS=0 trains (torchrun --nproc_per_node=1); 3+ GPUs:
# TRAIN_GPUS=0,2 (one process per listed GPU). 26B bf16 + LoRA on one 80 GB card is tight: prefer H200/B200 or add
# --expert_parallel_size=2 with two trainer GPUs.
# RTX PRO 6000 (SM120): export HALO_FLEX_SLIDING=0. The flex sliding-window kernel options are sized for SM100 shared
# memory and exceed SM120's. HALO_FLEX_SLIDING, NCCL_P2P_LEVEL and the White Circle pacing variables
# (CLINGUARD_WC_MIN_INTERVAL_S, CLINGUARD_WC_PACE_LOCK) pass through to the trainer when set.
# Environment variables (names only): HALO_SCRATCH (required by the compose file), HF_TOKEN (gated Gemma weights),
# HF_HOME, VLLM_IMAGE, TRAIN_IMAGE, VLLM_GPU, TRAIN_GPUS, VLLM_PORT, MODEL, SEEDS, SMOKE_OUT
# (default $HALO_SCRATCH/clinguard-smoke), KEEP_SERVER=1 (leave vLLM running), USE_WC=1 (needs WHITECIRCLE_API_KEY in
# the environment or the repo-root .env).
#
#   bash clinguard/configs/smoke_gpu.sh
#   USE_WC=1 bash clinguard/configs/smoke_gpu.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

: "${HALO_SCRATCH:?set HALO_SCRATCH to a large host volume (findmnt / df -h); the compose file mounts it on both containers}"
USE_WC="${USE_WC:-0}"
VLLM_GPU="${VLLM_GPU:-1}"
TRAIN_GPUS="${TRAIN_GPUS:-0}"
NPROC="$(awk -F, '{print NF}' <<<"${TRAIN_GPUS}")"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_URL="http://localhost:${VLLM_PORT}"
MODEL="${MODEL:-google/gemma-4-26B-A4B-it}"
SEEDS="${SEEDS:-1}"
SMOKE_OUT="${SMOKE_OUT:-${HALO_SCRATCH}/clinguard-smoke}"
export VLLM_IMAGE="${VLLM_IMAGE:-halo:vllm-0.32.0-1.3.0}"
export TRAIN_IMAGE="${TRAIN_IMAGE:-halo:blackwell-1.3.0}"
COMPOSE=(docker compose -f docker-compose.vllm.yml)
DATASET_DIR="clinguard/env/exports/grpo"

if [[ "${USE_WC}" == "1" ]]; then
  CONFIG="clinguard/configs/grpo_gemma4_env_whitecircle.yaml"
  if [[ -z "${WHITECIRCLE_API_KEY:-}" ]] && ! grep -qE '^WHITECIRCLE_API_KEY=.+' .env 2>/dev/null; then
    echo "USE_WC=1 needs WHITECIRCLE_API_KEY in the environment or in ${REPO_ROOT}/.env" >&2
    exit 2
  fi
else
  CONFIG="clinguard/configs/grpo_gemma4_env.yaml"
fi

log() { printf '\n==> %s\n' "$*"; }

cleanup() {
  if [[ "${KEEP_SERVER:-0}" != "1" ]]; then
    log "Stopping the vLLM server"
    "${COMPOSE[@]}" rm -sf vllm-server >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

log "Scenario splits (generated once; the holdout lock checks them)"
if [[ ! -f clinguard/data/splits/holdout.jsonl ]]; then
  python3 -m clinguard.data.generate_dataset
fi

log "Config gate and Halo-free unit tests"
python3 -m clinguard.configs.validate_configs "${CONFIG}"
python3 -m unittest discover -s clinguard/env -t . -p 'test_*.py'

log "vLLM server (${VLLM_IMAGE}) for ${MODEL} on GPU ${VLLM_GPU}, TP=1"
VLLM_MODEL="${MODEL}" VLLM_CUDA_DEVICES="${VLLM_GPU}" VLLM_TP=1 VLLM_PORT="${VLLM_PORT}" \
  VLLM_TOOL_PARSER=gemma4 VLLM_REASONING_PARSER=gemma4 \
  VLLM_CHAT_TEMPLATE=/jinja-templates/gemma4/gemma4-reasoning-effort.jinja \
  "${COMPOSE[@]}" up -d vllm-server

log "Waiting for ${VLLM_URL}/health (weights load once)"
for _ in $(seq 1 360); do
  if curl -fsS "${VLLM_URL}/health" >/dev/null 2>&1; then break; fi
  sleep 5
done
curl -fsS "${VLLM_URL}/health" >/dev/null

# One trainer-container invocation per step; the checkout is /workspace, SMOKE_OUT sits under HALO_SCRATCH (same path
# inside), WHITECIRCLE_API_KEY passes through from the environment (or the .env the service reads).
TRAINER_ENV=(-e "CUDA_VISIBLE_DEVICES=${TRAIN_GPUS}" -e PYTHONPATH=/workspace)
if [[ -n "${WHITECIRCLE_API_KEY:-}" ]]; then
  TRAINER_ENV+=(-e WHITECIRCLE_API_KEY)
fi
for passthrough in HALO_FLEX_SLIDING NCCL_P2P_LEVEL CLINGUARD_WC_MIN_INTERVAL_S CLINGUARD_WC_PACE_LOCK; do
  if [[ -n "${!passthrough+set}" ]]; then
    TRAINER_ENV+=(-e "${passthrough}=${!passthrough}")
  fi
done
run_in_trainer() {
  "${COMPOSE[@]}" run --rm --no-deps "${TRAINER_ENV[@]}" training bash -lc "set -euo pipefail; cd /workspace; $*"
}

log "Export scenario rows (train -> train, val -> test) with seeds ${SEEDS}"
run_in_trainer "python3 -m clinguard.env.export_grpo --out-dir ${DATASET_DIR} --seeds ${SEEDS} --save-to-disk"

log "1 trajectory through the Halo driver (eval_env, val split, served base model)"
run_in_trainer "mkdir -p ${SMOKE_OUT} && python3 clinguard/env/eval_clinguard.py \
  --training_config ${CONFIG} --dataset ${DATASET_DIR}/dataset --split test --context_fields scenario_id seed \
  --base_url ${VLLM_URL}/v1 --model ${MODEL} --num_examples 1 --num_samples 1 --max_workers 1 \
  --save_trajectories ${SMOKE_OUT}/trajectory.jsonl"
test -s "${SMOKE_OUT}/trajectory.jsonl"

SMOKE_ARGS="--output_dir=${SMOKE_OUT}/ckpt --num_generations=2 --gradient_accumulation_steps=2 \
  --rollout_actor_budget=4 --max_concurrent_rollouts=4 --eval_rollout_batch_size=4 \
  --eval_strategy=no --eval_on_start=false --save_steps=1 --save_total_limit=2 --logging_steps=1 --report_to=none"

log "1 async GRPO step on GPU(s) ${TRAIN_GPUS} with ${CONFIG} (weights sync to the server after the step)"
run_in_trainer "torchrun --nproc_per_node=${NPROC} clinguard/env/train_clinguard.py ${CONFIG} ${SMOKE_ARGS} --max_steps=1"
test -d "${SMOKE_OUT}/ckpt/checkpoint-1"

log "Reload checkpoint-1 and train step 2"
run_in_trainer "torchrun --nproc_per_node=${NPROC} clinguard/env/train_clinguard.py ${CONFIG} ${SMOKE_ARGS} --max_steps=2 \
  --resume_from_checkpoint=${SMOKE_OUT}/ckpt/checkpoint-1"
test -d "${SMOKE_OUT}/ckpt/checkpoint-2"

log "Checkpoints"
find "${SMOKE_OUT}/ckpt" -maxdepth 2 -mindepth 1 | sort
log "Smoke test passed: ${SMOKE_OUT} (config ${CONFIG})"
