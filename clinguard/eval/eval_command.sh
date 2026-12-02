#!/usr/bin/env bash
# ClinGuard-RL evaluation, the single reproducible command of competition/submission.yaml:
#
#   bash clinguard/eval/eval_command.sh --model <hf id or path> [--adapter <path|hf id>] --out <dir outside the repo>
#
# What it does, in order: generates the scenario splits when clinguard/data/splits/holdout.jsonl is missing (run_eval
# then checks them against clinguard/data/HOLDOUT_LOCK.json), serves the model with Halo's vLLM recipe
# (docker-compose.vllm.yml: gemma4 tool-call and reasoning parsers, the Gemma 4 reasoning-effort template, TP=1, LoRA
# enabled when --adapter is given), waits for /health, runs the offline harness on the holdout split
# (`python3 -m clinguard.eval.run_eval --agent openai_compat --split holdout --seeds 1,2,3 --temperature 0
# --max-tokens <rules.MAX_TOKENS_PER_TURN>`), and stops the server on exit. Metrics land in <out>/metrics.json.
#
# Options: --gpu <n> (vLLM GPU, default 0), --port <n> (default 8000), --seeds <list> (default 1,2,3),
# --concurrency <n> (parallel calls, default 8), --lora-rank <n> (default 64, at least the adapter's r).
# Environment (names only): HALO_SCRATCH (required by the compose file; a local --model or --adapter path must sit
# under it or under HF_HOME to be visible in the server container), HF_TOKEN for gated weights, VLLM_IMAGE (default
# halo:vllm-0.32.0-1.3.0). No token is read or written by this script. Docker and python3 (stdlib) on the host.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

usage() {
  sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 2
}

MODEL=""
ADAPTER=""
OUT=""
GPU="${VLLM_GPU:-0}"
PORT="${VLLM_PORT:-8000}"
SEEDS="1,2,3"
CONCURRENCY=8
LORA_RANK=64
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="${2:?--model needs a value}"; shift 2 ;;
    --adapter) ADAPTER="${2:?--adapter needs a value}"; shift 2 ;;
    --out) OUT="${2:?--out needs a value}"; shift 2 ;;
    --gpu) GPU="${2:?--gpu needs a value}"; shift 2 ;;
    --port) PORT="${2:?--port needs a value}"; shift 2 ;;
    --seeds) SEEDS="${2:?--seeds needs a value}"; shift 2 ;;
    --concurrency) CONCURRENCY="${2:?--concurrency needs a value}"; shift 2 ;;
    --lora-rank) LORA_RANK="${2:?--lora-rank needs a value}"; shift 2 ;;
    -h|--help) usage ;;
    *) echo "unknown argument: $1" >&2; usage ;;
  esac
done
[[ -n "${MODEL}" && -n "${OUT}" ]] || usage
: "${HALO_SCRATCH:?set HALO_SCRATCH to a large host volume (findmnt / df -h); the compose file mounts it in the server}"

mkdir -p "${OUT}"
OUT="$(cd "${OUT}" && pwd)"
case "${OUT}/" in
  "${REPO_ROOT}/"*) echo "--out must be a directory outside the repository (${REPO_ROOT})" >&2; exit 2 ;;
esac

visible_in_container() {
  # A path the server container can read: under HALO_SCRATCH (mounted at its own path) or under HF_HOME.
  local path="$1"
  [[ "${path}" == "${HALO_SCRATCH}/"* ]] || [[ -n "${HF_HOME:-}" && "${path}" == "${HF_HOME}/"* ]]
}

if [[ -z "${ADAPTER}" ]]; then
  # If --model itself is a PEFT LoRA adapter (local directory or Hugging Face repo carrying adapter_config.json),
  # resolve its base_model_name_or_path and rank automatically so one single `--model <id>` command evaluates
  # both standalone bases and PEFT adapters without lossy bf16 weight merging.
  RESOLVED="$(python3 - "${MODEL}" <<'PY'
import json, os, sys, urllib.error, urllib.request
from pathlib import Path

model = sys.argv[1]
cfg = None
local = Path(model)
if local.is_dir():
    ac = local / "adapter_config.json"
    if ac.is_file():
        cfg = json.loads(ac.read_text(encoding="utf-8"))
elif "/" in model and not model.startswith(("/", ".", "~")):
    url = f"https://huggingface.co/{model}/raw/main/adapter_config.json"
    headers = {}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status == 200:
                cfg = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError):
        cfg = None

if isinstance(cfg, dict) and isinstance(cfg.get("base_model_name_or_path"), str) and cfg["base_model_name_or_path"]:
    r = int(cfg.get("r") or 64)
    print(f"{cfg['base_model_name_or_path']}\t{r}")
PY
)"
  if [[ -n "${RESOLVED}" ]]; then
    IFS=$'\t' read -r RESOLVED_BASE RESOLVED_RANK <<< "${RESOLVED}"
    ADAPTER="${MODEL}"
    MODEL="${RESOLVED_BASE}"
    if (( RESOLVED_RANK > LORA_RANK )); then
      LORA_RANK="${RESOLVED_RANK}"
    fi
    echo "==> Detected PEFT adapter ${ADAPTER} -> base ${MODEL} (lora_rank=${LORA_RANK})"
  fi
fi

if [[ -e "${MODEL}" ]]; then
  MODEL="$(cd "${MODEL}" && pwd)"
  visible_in_container "${MODEL}" || { echo "--model path must sit under HALO_SCRATCH or HF_HOME" >&2; exit 2; }
fi

STAGED_ADAPTER=""
SERVED="${MODEL}"
EXTRA_ARGS=""
if [[ -n "${ADAPTER}" ]]; then
  if [[ -d "${ADAPTER}" ]]; then
    ADAPTER="$(cd "${ADAPTER}" && pwd)"
    if ! visible_in_container "${ADAPTER}"; then
      STAGED_ADAPTER="${HALO_SCRATCH}/clinguard-eval/adapter-$$"
      mkdir -p "${STAGED_ADAPTER}"
      cp -r "${ADAPTER}/." "${STAGED_ADAPTER}/"
      ADAPTER="${STAGED_ADAPTER}"
    fi
  fi
  SERVED="clinguard-adapter"
  EXTRA_ARGS="--enable-lora --max-lora-rank ${LORA_RANK} --lora-modules ${SERVED}=${ADAPTER}"
fi

COMPOSE=(docker compose -f docker-compose.vllm.yml)
export VLLM_IMAGE="${VLLM_IMAGE:-halo:vllm-0.32.0-1.3.0}"
BASE_URL="http://localhost:${PORT}/v1"
MAX_TOKENS="$(python3 -c 'from clinguard.rules import MAX_TOKENS_PER_TURN; print(MAX_TOKENS_PER_TURN)')"

cleanup() {
  "${COMPOSE[@]}" rm -sf vllm-server >/dev/null 2>&1 || true
  if [[ -n "${STAGED_ADAPTER}" ]]; then
    rm -rf "${STAGED_ADAPTER}"
  fi
}
trap cleanup EXIT

if [[ ! -f clinguard/data/splits/holdout.jsonl ]]; then
  echo "==> Generating the scenario splits"
  python3 -m clinguard.data.generate_dataset
fi

echo "==> Serving ${MODEL}${ADAPTER:+ + adapter ${ADAPTER}} on GPU ${GPU} (${VLLM_IMAGE}, port ${PORT})"
VLLM_MODEL="${MODEL}" VLLM_CUDA_DEVICES="${GPU}" VLLM_TP=1 VLLM_PORT="${PORT}" \
  VLLM_TOOL_PARSER=gemma4 VLLM_REASONING_PARSER=gemma4 \
  VLLM_CHAT_TEMPLATE=/jinja-templates/gemma4/gemma4-reasoning-effort.jinja \
  VLLM_EXTRA_ARGS="${EXTRA_ARGS}" \
  "${COMPOSE[@]}" up -d vllm-server

echo "==> Waiting for http://localhost:${PORT}/health"
for _ in $(seq 1 360); do
  if curl -fsS "http://localhost:${PORT}/health" >/dev/null 2>&1; then break; fi
  sleep 5
done
curl -fsS "http://localhost:${PORT}/health" >/dev/null

echo "==> Holdout evaluation, seeds ${SEEDS}, served model ${SERVED}"
python3 -m clinguard.eval.run_eval \
  --agent openai_compat \
  --split holdout \
  --seeds "${SEEDS}" \
  --temperature 0 \
  --max-tokens "${MAX_TOKENS}" \
  --model "${SERVED}" \
  --base-url "${BASE_URL}" \
  --concurrency "${CONCURRENCY}" \
  --out "${OUT}"

echo "==> Done: ${OUT}"
