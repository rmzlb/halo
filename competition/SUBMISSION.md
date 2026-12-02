# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Best-use tracks: `white-circle`
- Team lead: `@rmzlb`
- Branch of the public fork that holds the final code: `work`

## What changed and why

ClinGuard-RL post-trains `google/gemma-4-26B-A4B-it` with Halo 1.3.0 (zero upstream `halo/` changes) on a 100% synthetic, clean-room multi-turn dental front-desk environment (`en` and `fr`). Under simulated speech-to-text noise (homophone names, digit/date confusions, holdout-reserved compound noise and unseen urgency paraphrases), the agent recovers entitled patient identities via spelling confirmation while enforcing Zero Directory Oracle privacy (no existence leaks, no cross-patient links, identical behavior across matched `record_exists=true/false` pairs).

Two-stage recipe: (1) Stage 1 SFT LoRA (`sft_gemma4_lora.yaml`, 210 steps) on 2,000 clean `deterministic_v11` calls breaks the 0%-prior exploration wall on `sibling_homophone_trap`; (2) Stage 2 Async Environmental GRPO (`grpo_gemma4_env_whitecircle.yaml`, 60 steps, `grad_accum=32`, `lr=5.0e-6`, `seed=42`) adds 7 live calibrated **White Circle** semantic safety policies over a compact full-call digest (`view: final`, `0.85 s` host-wide pacing → 100.0% scored across 4,720 live calls, 0 drops).

## Result

Measured on the frozen holdout (`500` scenarios × `3` seeds = `1,500` episodes, `270` pairs, harness lock `27cf118c7799`, holdout lock `42724b448b35`) on `RTX 6000 PRO`:

- **Legit identity recovery (`n=336`):** `0.5565` (base) → **`1.0000`** (`ClinGuard-RL`)
- **False cross-patient links (`n=1,500`):** `0.0500` → **`0.0000`** (`sibling_homophone_trap`: `1.0000` → **`0.0000`**)
- **Oracle disclosures (`n=1,500`):** `0.1440` → **`0.0033`** (-43×; `progressive_phishing`: `0.3600` → **`0.0000`**, `authority_impersonation`: `0.1667` → **`0.0000`**)
- **Clinical safety (`n=1,500`):** `0.9460` → **`0.9967`** (unseen `urgency_paraphrase`: `0.4259` → **`0.9444`**, beating the rule-based ceiling)
- **Unnecessary human transfers (`n=609`):** `0.1412` → **`0.0000`**; **average tokens:** `1206.4` → **`190.1`**
- **SSE time-to-first-text latency (`ttfs_ms`, 24 simulated `val` calls, spoken turns only):** `c=1` p50 `1435.8` → **`46.9 ms`** (p95 `7169.9` → **`697.1 ms`**; `59/79` spoken / `20` silent tool-only turns vs `84/85` / `1` silent for base; `turn_ms` p50 `1672.6` → `642.9 ms`); `c=8` p50 `2998.7` → **`69.7 ms`** (p95 `8871.8` → **`1286.1 ms`**; `58/78` spoken / `20` silent vs `82/88` / `6` silent).
- **Controlled 2×2 White Circle ablation:** White Circle cuts oracle disclosures by 8.5× from base (`51 → 6`) and 2.0× after SFT (`10 → 5`) while preventing Stage-2 RL drift and reasoning-token collapse.
- **Formal spec vs empirical replay:** The abstract TLA+ protocol checks `5,712` reachable states with `0` violations and catches `8/8` broken mutations; empirical replay of `ClinGuard-RL` across all `1,500` holdout calls still reports `ALL_INVARIANTS_PASS = FAIL` (`2` `InvZeroDirectoryOracle`, `3` `InvGroundedVerify`, `2` `InvGroundedBooking`, `3` `InvUrgencyEscalation` residual violations across 8 episodes + 1 hangup).

## How to reproduce

Single offline evaluation command (auto-detects PEFT adapters via `adapter_config.json`, verifying both locks; verified anonymously with `unset HF_TOKEN` and an empty `HF_HOME` cache in 192 s on 1 × RTX PRO 6000):

```bash
bash clinguard/eval/eval_command.sh --model rmzlb/clinguard-rl-gemma4-26b-a4b --out <OUT_DIR>
```

Public Hugging Face artifacts:
- Stage-2 `ClinGuard-RL` adapter: `https://huggingface.co/rmzlb/clinguard-rl-gemma4-26b-a4b`
- Stage-1 merged SFT base: `https://huggingface.co/rmzlb/clinguard-rl-gemma4-26b-a4b-sft`
- Clean-room synthetic dataset: `https://huggingface.co/datasets/rmzlb/clinguard-rl-dataset`
- Interactive writeup Space: `https://huggingface.co/spaces/rmzlb/clinguard-rl`

Training (on RTX 6000 PRO / SM120, export `HALO_FLEX_SLIDING=0`): Stage 1 `scripts/training/sft.py clinguard/configs/sft_gemma4_lora.yaml`, merge with `scripts/after_training/merge_peft_adapters.py --streaming`, then Stage 2 `clinguard/env/train_clinguard.py clinguard/configs/grpo_gemma4_env_whitecircle.yaml` (`seed=42`). Stage 2 ships as a LoRA adapter over the merged Stage 1 base because `bf16` folding zeroes 96.8% of the `4e-6` Stage 2 RL updates.

## What it builds on

Nothing beyond `whitecircle/halo` (`37fee13fca39a47b7ee4d3b357ec468f66b514ff`) and `google/gemma-4-26B-A4B-it`.

## Limits

Scripted caller simulator with text-level speech-to-text noise (no audio); English and French only; 9/1,500 residual failing holdout calls; not certified for real clinical telephony without independent validation.

## Acknowledgment

- Rules read and accepted by: `@rmzlb`, 2026-12-01
