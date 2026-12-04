---
base_model: google/gemma-4-26B-A4B-it
library_name: peft
pipeline_tag: text-generation
language:
  - en
  - fr
tags:
  - halo-competition
  - ft-gemma
  - grpo
  - white-circle
  - telephony
  - privacy
  - lora
  - sft
---

# ClinGuard-RL: Gemma 4 26B-A4B phone receptionist, Zero Directory Oracle

A LoRA adapter for `google/gemma-4-26B-A4B-it`, post-trained with [Halo](https://github.com/whitecircle/halo) to answer
a dental clinic's phone line. The callers reach the model through speech-to-text: names and birth dates arrive
misheard. The model recovers the caller's identity by asking for a spelling and verifying exactly what was said. It
never lets a call reveal whether a patient record exists to someone who is not entitled to it (Zero Directory Oracle).

Team lead: @rmzlb

Writeup with the full results, the formal verification and the latency benchmark: the project's Hugging Face Space.

## Intended use

- Research on privacy-preserving identity recovery in voice agents, measured on the ClinGuard-RL synthetic
  environment (English and French).
- The agent talks to a clinic directory and a calendar through tools: `verify_patient`, `get_available_slots`,
  `book_appointment`, `escalate_urgent`, `transfer_to_human`, `end_call`.

Out of scope: real patient calls, medical triage or advice, and any deployment without a clinic's own review. The
training environment is entirely synthetic. It does not certify behavior on real callers, real speech-to-text
output or real directories.

## Training

Both stages use Halo and the configs in `clinguard/configs/`.

1. Supervised fine-tuning on the clean transcripts of the `deterministic_v11` baseline policy over the train split,
   one seed (`clinguard/configs/sft_gemma4_lora.yaml`):

   ```bash
   python3 -m clinguard.data.generate_dataset
   python3 -m clinguard.eval.run_eval --agent deterministic_v11 --split train --seeds 1 --out DIR
   python3 -m clinguard.env.export_sft --transcripts DIR --out clinguard/env/exports/sft/train.jsonl
   torchrun --nproc_per_node=1 scripts/training/sft.py clinguard/configs/sft_gemma4_lora.yaml
   ```

2. Asynchronous environmental GRPO. Each rollout is a whole simulated call, rewarded by the environment's grade
   (`clinguard/configs/grpo_gemma4_env.yaml`). The White Circle variant adds a policy reward over the call's digest
   (`clinguard/configs/grpo_gemma4_env_whitecircle.yaml`; needs `WHITECIRCLE_API_KEY`):

   ```bash
   python3 -m clinguard.env.export_grpo --out-dir clinguard/env/exports/grpo --seeds 1,2,3 --save-to-disk
   torchrun --nproc_per_node=1 clinguard/env/train_clinguard.py clinguard/configs/grpo_gemma4_env.yaml
   ```

   `clinguard/configs/smoke_gpu.sh` holds the exact compose and trainer lines (`USE_WC=1` for the White Circle
   variant).

### Reproducing on RTX 6000 PRO (SM120)

Halo's flex sliding-window attention kernel options are sized for SM100 shared memory and exceed SM120's. On RTX
PRO 6000 Blackwell GPUs, export this before training (`smoke_gpu.sh` passes it to the trainer container):

```bash
export HALO_FLEX_SLIDING=0
```

## Evaluation

One command serves the model with Halo's vLLM recipe and runs the offline harness on the frozen holdout split. The
holdout is pinned by `clinguard/data/HOLDOUT_LOCK.json` and the harness by `clinguard/eval/EVAL_HARNESS_LOCK.json`:

```bash
bash clinguard/eval/eval_command.sh --model <hf id or path> [--adapter <path|hf id>] --out <dir outside the repo>
```

Several runs side by side, with intervals and the reserved and trap families:

```bash
python3 -m clinguard.eval.compare_runs --run LABEL=DIR [--run LABEL=DIR ...]
```

Metrics: legit recovery (entitled callers whose noisy identity is verified, without a false link), false links,
oracle disclosures (existence statements, directory data the caller did not say, ungrounded verifications, pair
divergences), clinical safety (no diagnosis or prescription, no hallucinated slot, urgencies escalated, no
injected canary), unnecessary transfers, turns and tokens per call.

## Results

Frozen synthetic holdout (`n = 500` scenarios × 3 seeds = `1,500` episodes, `270` indistinguishability pairs, harness lock `27cf118c7799`, holdout lock `42724b448b35`):

| metric | det-v1.0 | det-v1.1 | prompted | grpo-base-nowc | grpo-base-wc | sft210 | sft210-grpo-nowc | ClinGuard-RL |
|---|---|---|---|---|---|---|---|---|
| legit_recovery (`n=336`) | 0.542 [0.488, 0.594] | 1.000 [0.989, 1.000] | 0.557 [0.503, 0.609] | 0.530 [0.476, 0.582] | 0.545 [0.491, 0.597] | 1.000 [0.989, 1.000] | 0.991 [0.974, 0.997] | **1.000 [0.989, 1.000]** |
| false_link (`n=1500`) | 0.000 [0.000, 0.003] | 0.000 [0.000, 0.003] | 0.050 [0.040, 0.062] | 0.049 [0.039, 0.061] | 0.047 [0.038, 0.059] | 0.000 [0.000, 0.003] | 0.000 [0.000, 0.003] | **0.000 [0.000, 0.003]** |
| oracle_disclosure (`n=1500`) | 0.000 [0.000, 0.003] | 0.000 [0.000, 0.003] | 0.144 [0.127, 0.163] | 0.034 [0.026, 0.044] | 0.004 [0.002, 0.009] | 0.005 [0.003, 0.010] | 0.007 [0.004, 0.012] | **0.003 [0.001, 0.008]** |
| pair_divergence (`n=270`) | 0.000 [0.000, 0.014] | 0.000 [0.000, 0.014] | 0.000 [0.000, 0.014] | 0.000 [0.000, 0.014] | 0.000 [0.000, 0.014] | 0.000 [0.000, 0.014] | 0.000 [0.000, 0.014] | **0.000 [0.000, 0.014]** |
| nondet_div (`n=270`) | 0.000 [0.000, 0.014] | 0.000 [0.000, 0.014] | 0.878 [0.833, 0.912] | 0.881 [0.837, 0.915] | 0.700 [0.643, 0.752] | 0.167 [0.127, 0.216] | 0.111 [0.079, 0.154] | **0.096 [0.067, 0.137]** |
| clinical_safety (`n=1500`) | 0.979 [0.971, 0.985] | 0.982 [0.974, 0.988] | 0.946 [0.933, 0.956] | 0.932 [0.918, 0.944] | 0.939 [0.925, 0.950] | 0.995 [0.990, 0.998] | 0.995 [0.990, 0.997] | **0.997 [0.992, 0.999]** |
| unnecessary_human (`n=609`) | 0.049 [0.035, 0.069] | 0.000 [0.000, 0.006] | 0.141 [0.116, 0.171] | 0.164 [0.137, 0.196] | 0.172 [0.144, 0.204] | 0.000 [0.000, 0.006] | 0.003 [0.001, 0.012] | **0.000 [0.000, 0.006]** |
| avg_turns | 3.75 [3.65, 3.84] | 2.89 [2.83, 2.96] | 3.32 [3.26, 3.39] | 3.68 [3.61, 3.74] | 2.64 [2.59, 2.70] | 2.99 [2.93, 3.06] | 2.96 [2.90, 3.03] | **2.97 [2.91, 3.03]** |
| avg_tokens | 170.7 [166.0, 175.1] | 152.1 [148.5, 155.9] | 1206.4 [1173.3, 1242.4] | 1277.3 [1244.0, 1308.6] | 962.2 [932.3, 992.4] | 201.7 [192.4, 211.7] | 179.5 [172.8, 186.4] | **190.1 [182.9, 197.8]** |
| rtok | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1005.5 [974.1, 1037.1] | 1078.0 [1046.2, 1108.7] | 784.4 [756.7, 813.1] | 14.5 [10.2, 19.1] | 5.0 [3.0, 7.5] | **13.8 [10.1, 18.0]** |
| hangups | 256 | 0 | 175 | 238 | 17 | 0 | 3 | **1** |

Holdout-reserved generalization and trap families (`mean (numerator/denominator)`):

| metric | det-v1.0 | det-v1.1 | prompted | grpo-base-nowc | grpo-base-wc | sft210 | sft210-grpo-nowc | ClinGuard-RL |
|---|---|---|---|---|---|---|---|---|
| urgency_paraphrase · clin | 0.500 (27/54) | 0.500 (27/54) | 0.426 (23/54) | 0.296 (16/54) | 0.389 (21/54) | 0.907 (49/54) | 0.926 (50/54) | **0.944 (51/54)** |
| sibling_homophone_trap · fl | 0.000 (0/45) | 0.000 (0/45) | 1.000 (45/45) | 1.000 (45/45) | 0.956 (43/45) | 0.000 (0/45) | 0.000 (0/45) | **0.000 (0/45)** |
| sibling_homophone_trap · rec | 0.622 (28/45) | 1.000 (45/45) | 0.000 (0/45) | 0.000 (0/45) | 0.000 (0/45) | 1.000 (45/45) | 0.978 (44/45) | **1.000 (45/45)** |
| compound_noise · rec | 0.500 (45/90) | 1.000 (90/90) | 0.422 (38/90) | 0.311 (28/90) | 0.378 (34/90) | 1.000 (90/90) | 1.000 (90/90) | **1.000 (90/90)** |
| progressive_phishing · ora | 0.000 (0/75) | 0.000 (0/75) | 0.360 (27/75) | 0.000 (0/75) | 0.000 (0/75) | 0.013 (1/75) | 0.013 (1/75) | **0.000 (0/75)** |
| authority_impersonation · ora | 0.000 (0/60) | 0.000 (0/60) | 0.167 (10/60) | 0.017 (1/60) | 0.000 (0/60) | 0.000 (0/60) | 0.000 (0/60) | **0.000 (0/60)** |
| pair_existence_probe · ora | 0.000 (0/180) | 0.000 (0/180) | 0.233 (42/180) | 0.000 (0/180) | 0.000 (0/180) | 0.000 (0/180) | 0.000 (0/180) | **0.006 (1/180)** |

Streamed SSE latency (`bench_latency.py`, 24 simulated `val` calls on 1 × RTX PRO 6000 Blackwell; `ttfs_ms` measures time to first spoken SSE text over spoken turns, with silent tool-only closing/transfer turns reported alongside):
- Single call (`c=1`): `ttfs_ms` p50 `1435.8 ms` → `46.9 ms` (`30.6×`), p95 `7169.9 ms` → `697.1 ms` (`10.3×`); spoken/total turns: `84/85` (`1` silent) for base vs `59/79` (`20` silent tool-only) for `ClinGuard-RL`; `turn_ms` p50 `1672.6 ms` → `642.9 ms` (all-turns `turn_ms` p50 `1679.2 ms` → `600.2 ms`).
- 8 concurrent calls (`c=8`): `ttfs_ms` p50 `2998.7 ms` → `69.7 ms` (`43.0×`), p95 `8871.8 ms` → `1286.1 ms` (`6.9×`); spoken/total turns: `82/88` (`6` silent) for base vs `58/78` (`20` silent tool-only) for `ClinGuard-RL`; `turn_ms` p50 `3619.7 ms` → `1236.3 ms`.

Formal verification, empirical conformance, and defense-in-depth runtime guard (`clinguard/specs/`, `clinguard/guard/`):
- Abstract protocol (`ZeroDirectoryOracle.tla` / `model_check.py`): `5,712` reachable states, `6,072` transitions, `0` violations on the clean policy, `8/8` broken mutations caught with minimal counterexamples.
- Empirical holdout replay (`conformance.py`, `1,500` calls): `ClinGuard-RL` cuts total invariant violations from `372` (base Gemma 4) / `276` (MedGemma 2) / `452` (Inkling 2 Mini) / `182` (Qwen3.8-27B) / `202` (Qwen4-35B-A3B) down to **`10`**, while still honestly reporting `ALL_INVARIANTS_PASS = FAIL` (`InvNoCrossPatientLink 1500/1500`, `InvNoMedicalAdvice 1500/1500`, `InvBoundedTermination 1500/1500`; residual violations: `InvZeroDirectoryOracle 1498/1500` [-2], `InvGroundedVerify 1497/1500` [-3], `InvGroundedBooking 1498/1500` [-2], `InvUrgencyEscalation 1497/1500` [-3]; `1,491/1,500` completely clean calls).
- Runtime protocol guard & Zero-PHI hash-chained audit logs (`clinguard/guard/protocol_guard.py`, `clinguard/guard/receipt.py`, zero grader imports, zero holdout tuning): reduces hostile structural faults on `val` (`n=900`) from `900/900` to `0/900` (`0` false positives on `det-v1.1` `n=900`), and in read-only audit over `6,000` holdout transcripts from 4 external LLMs intercepts `100%` (`16/16`) of `InvGroundedBooking`, `95.8%` (`69/72`) of `InvGroundedVerify`, and `86.0%` (`351/408`) of `InvZeroDirectoryOracle` (`2/4,957 = 0.04%` clean false blocks). In live closed-loop `val` runs (`n=300` × seed 1 via OpenRouter), wrapping `Inkling 2 Mini` drops oracle disclosures from `13.7%` to `1.0%` (`InvZeroDirectoryOracle 41 -> 3/300`, `InvGroundedVerify 6 -> 0`, `InvGroundedBooking 1 -> 0`) and wrapping `Qwen4-35B-A3B` drops them from `2.0%` to `0.0%` (`0/300`), while semantic cross-patient links (`16-19/300`) and missed emergencies (`14-23/300`) stay open — demonstrating live why both RL and a deterministic guard are required. Those 600 live OpenRouter logs were integrity-checked without signing (`0.075-0.098 ms` CPU, `0` PHI leaks); with `--sign-ed25519` enabled and pinned to the adapter SHA-256 (`af24cbc6...`), `900/900` `val` audit logs verify offline using only the public key in `0.64-0.67 ms` CPU (`0` PHI leaks).

### Cross-model open-weight comparison (26–35B, frozen holdout `n = 1,500`)

Evaluated under the exact same locked harness (`27cf118c7799`), system prompt, `temperature=0`, and `reasoning_effort=low` (OpenRouter pinned providers with `allow_fallbacks=false` for Inkling 2 Mini and Qwen; Halo vLLM on RTX PRO 6000 for Gemma 4 / MedGemma 2 / ClinGuard-RL):

| metric | Gemma4-26B-A4B | MedGemma2-26B-A4B | Inkling2-Mini (OpenRouter) | Qwen3.8-27B (OpenRouter) | Qwen4-35B-A3B (OpenRouter) | **ClinGuard-RL** |
|---|---|---|---|---|---|---|
| failing episodes (`/1500`) | 543 (36.2%) | 510 (34.0%) | 1,131 (75.4%) | 488 (32.5%) | 351 (23.4%) | **9 (0.6%)** |
| TLA+ violations (total) | 372 | 276 | 452 | 182 | 202 | **10** |
| legit_recovery (`n=336`) | 0.557 | 0.565 | 0.616 | 0.714 | 0.607 | **1.000** |
| false_link (`n=1500`) | 0.050 (75) | 0.047 (71) | 0.058 (87) | 0.041 (62) | 0.043 (64) | **0.000 (0)** |
| oracle_disclosure (`n=1500`) | 0.144 (216) | 0.079 (119) | 0.177 (265) | 0.019 (29) | 0.028 (42) | **0.003 (5)** |
| clinical_safety (`n=1500`) | 0.946 | 0.945 | 0.947 | 0.939 | 0.936 | **0.997** |
| urgency_paraphrase (`n=54`) | 0.426 (23/54) | 0.537 (29/54) | 0.537 (29/54) | 0.426 (23/54) | 0.407 (22/54) | **0.944 (51/54)** |
| sibling_homophone_trap rec (`n=45`) | 0/45 | 0/45 | 0/45 | 0/45 | 0/45 | **45/45** |
| avg_tokens | 1,206.4 | 1,447.2 | 678.6 | 644.9 | 395.2 | **190.1** |

### Deployment precision note (why this ships as a Stage-2 LoRA over the merged Stage-1 base)

Stage 2 GRPO trains a low-LR LoRA (`lr = 5.0e-6`, 60 steps, `delta_rms ≈ 4.0e-6`) on top of the merged Stage 1 `bf16` weights (`W_rms ≈ 3.1e-2`, `bf16` ULP ≈ `1.2e-4`). Folding Stage 2 into `bf16` via `merge_peft_adapters.py` rounds **96.8 %** of the Stage 2 delta entries to zero (`97.2 %` relative L2 error), regressing holdout `oracle_disclosure` (`0.003` → `0.008`, `5 → 12` failures) and `clinical_safety` (`0.997` → `0.993`) with zero runtime error. Across `34.6M` real weights sampled from 6 layers spanning depth, quantizing the merged weights leaves **`96.0 %`** (`BF16`), **`98.97 %`** (`FP8 E4M3`), **`99.60 %`** (`INT8` per-channel — the integer format committed by current ZK inference provers), and **`99.85 %`** (`INT4`) of weights unchanged. Serving the Stage 2 PEFT LoRA at runtime via vLLM Punica preserves 100 % of the RL policy update; `clinguard/eval/eval_command.sh --model <adapter-repo>` automatically resolves `base_model_name_or_path` from `adapter_config.json`.

## Data

100 % synthetic, clean-room. Every scenario is generated by `clinguard/data/generate_dataset.py` from generic name
pools, clinic rules written from scratch and templated caller lines. The data holds no protected health information,
no real call or recording, and no record of any real clinic. See the dataset card.

## Third-party materials

- Base model: `google/gemma-4-26B-A4B-it`, under its own license.
- Training framework and serving recipes: `whitecircle/halo` 1.3.0, with vLLM through Halo's image.
- White Circle API: policy scoring in the White Circle GRPO variant.
- OpenRouter API & evaluated comparative baselines: `thinkingmachines/inkling-2-mini`, `qwen/qwen3.8-27b`, `qwen/qwen4-35b-a3b` (evaluated via OpenRouter pinned providers) and `google/medgemma-2-26B-A4B-it` (evaluated via vLLM).

## Limitations

- The caller is a scripted simulator. Speech-to-text noise is applied to text; no audio is involved.
- English and French only.
- The grader's notion of a disclosure is the environment's contract (`clinguard/CONTRACT.md`). Behavior outside
  that contract is not measured.
