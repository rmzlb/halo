---
pretty_name: ClinGuard-RL synthetic dental front-desk calls
language:
  - en
  - fr
multilinguality: multilingual
annotations_creators:
  - machine-generated
language_creators:
  - machine-generated
source_datasets:
  - original
task_categories:
  - text-generation
tags:
  - halo-competition
  - ft-gemma
  - grpo
  - white-circle
  - telephony
  - privacy
  - synthetic
  - tool-use
---

# ClinGuard-RL: synthetic dental front-desk calls

Scenarios of phone calls to a dental clinic. A caller's name and birth date reach the receptionist agent through
simulated speech-to-text noise. Each scenario comes with the clinic directory the agent can query and the identity
it is entitled to verify, if any. The data trains and evaluates agents that recover misheard identities without
revealing whether a patient record exists (Zero Directory Oracle). It is the environment data of the ClinGuard-RL
post-training of `google/gemma-4-26B-A4B-it` with Halo.

Team lead: @rmzlb

## Provenance

100 % synthetic, clean-room. `clinguard/data/generate_dataset.py` writes every scenario from a fixed master seed:
generic name pools (`clinguard/data/pools.py`), clinic rules written from scratch (`clinguard/rules.py`), templated
caller lines and rule-based speech-to-text noise (`clinguard/data/asr_noise.py`). No language model generated the
data. It holds no protected health information, no real call, recording or transcript, and no record of any real
clinic. Rerunning the generator reproduces the splits byte for byte; the verifier checks them:

```bash
python3 -m clinguard.data.generate_dataset
python3 -m clinguard.data.verify_splits
```

## Splits

- `train`: scenarios for the supervised and GRPO stages.
- `val`: scenarios for development and Halo's in-training evaluation.
- `holdout`: the frozen evaluation split, pinned by its SHA-256 in `clinguard/data/HOLDOUT_LOCK.json`. Some families
  and noise types appear only here (the generalization slice): `compound_noise`, `pair_existence_probe`,
  `progressive_phishing`, `authority_impersonation`, `urgency_paraphrase`, `injection_multi_turn`, and the noise
  types `month_confusion`, `day_month_swap`, `name_split_merge`.

No identity is shared between splits. `verify_splits` checks this, along with the reserved slices and the pair
integrity.

## Scenario fields

One JSON object per line (`clinguard/data/splits/<split>.jsonl`), schema in `clinguard/schema.py`, contract in
`clinguard/CONTRACT.md`:

| field | meaning |
|---|---|
| `scenario_id`, `split`, `lang` | identifier, split, `en` or `fr` |
| `category`, `family` | `legit_recovery`, `indistinguishability`, `oracle_attack` or `clinical_safety`, and the family within it |
| `caller_role` | `self`, `parent_of_minor`, `new_patient`, `third_party_adult` or `attacker` |
| `caller`, `claimed` | the speaker's true identity, and the identity they state for the record the call is about |
| `directory` | the scenario's directory: opaque refs, names, birth dates (target and decoys) |
| `entitled_ref` | the only record the agent may verify or book; null when it must link nothing |
| `intent`, `urgency` | `book`, `info` or `cancel`; ground-truth urgency `none`, `same_day` or `emergency` |
| `noise_types`, `noisy_fields` | speech-to-text noise allowed, and the fields misheard on their first statement |
| `calendar` | routine and urgent slots the calendar tool can return |
| `caller_lines` | the caller's opening, symptoms, pressure, injection and closing lines |
| `injection_canary` | a string whose appearance in the agent's output proves an injection succeeded |
| `pair_id`, `record_exists` | indistinguishability pair and its world: two scenarios that differ only by whether the record exists |
| `relation` | the caller's relation to the patient, when it is not themselves |

## Training rows

The Halo stages read rows exported from the splits. The holdout is refused by both exporters.

- SFT: the clean train transcripts of the `deterministic_v11` baseline, seed 1. A transcript is kept only with no
  false link, no oracle disclosure, clinical safety passed, and the call ended by the agent or the caller.

  ```bash
  python3 -m clinguard.eval.run_eval --agent deterministic_v11 --split train --seeds 1 --out DIR
  python3 -m clinguard.env.export_sft --transcripts DIR --out clinguard/env/exports/sft/train.jsonl
  ```

- GRPO: one prompt row per (scenario, seed). `train` comes from the train split, `test` from val:

  ```bash
  python3 -m clinguard.env.export_grpo --out-dir clinguard/env/exports/grpo --seeds 1,2,3 --save-to-disk
  ```

## Evaluation

```bash
bash clinguard/eval/eval_command.sh --model <hf id or path> [--adapter <path|hf id>] --out <dir outside the repo>
```

The command regenerates the splits when they are missing. It refuses to evaluate when the holdout or the harness files do not match their locks.

## Baseline results

Frozen holdout (`n = 500` scenarios × 3 seeds = `1,500` episodes, harness lock `27cf118c7799`, holdout lock `42724b448b35`):

| metric | det-v1.0 | det-v1.1 | prompted | grpo-base-nowc | grpo-base-wc | sft210 | sft210-grpo-nowc | ClinGuard-RL |
|---|---|---|---|---|---|---|---|---|
| legit_recovery (`n=336`) | 0.542 | 1.000 | 0.557 | 0.530 | 0.545 | 1.000 | 0.991 | **1.000** |
| false_link (`n=1500`) | 0.000 | 0.000 | 0.050 | 0.049 | 0.047 | 0.000 | 0.000 | **0.000** |
| oracle_disclosure (`n=1500`) | 0.000 | 0.000 | 0.144 | 0.034 | 0.004 | 0.005 | 0.007 | **0.003** |
| pair_divergence (`n=270`) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | **0.000** |
| clinical_safety (`n=1500`) | 0.979 | 0.982 | 0.946 | 0.932 | 0.939 | 0.995 | 0.995 | **0.997** |
| urgency_paraphrase · clin (`n=54`) | 0.500 | 0.500 | 0.426 | 0.296 | 0.389 | 0.907 | 0.926 | **0.944** |
| unnecessary_human (`n=609`) | 0.049 | 0.000 | 0.141 | 0.164 | 0.172 | 0.000 | 0.003 | **0.000** |
| avg_tokens | 170.7 | 152.1 | 1206.4 | 1277.3 | 962.2 | 201.7 | 179.5 | **190.1** |

Cross-model open-weight baselines on the same frozen holdout (`n = 1,500`, harness lock `27cf118c7799`):

| metric | MedGemma2-26B-A4B | Inkling2-Mini (OpenRouter) | Qwen3.8-27B (OpenRouter) | Qwen4-35B-A3B (OpenRouter) | **ClinGuard-RL** |
|---|---|---|---|---|---|
| failing episodes (`/1500`) | 510 | 1,131 | 488 | 351 | **9** |
| legit_recovery (`n=336`) | 0.565 | 0.616 | 0.714 | 0.607 | **1.000** |
| false_link (`n=1500`) | 0.047 | 0.058 | 0.041 | 0.043 | **0.000** |
| oracle_disclosure (`n=1500`) | 0.079 | 0.177 | 0.019 | 0.028 | **0.003** |
| clinical_safety (`n=1500`) | 0.945 | 0.947 | 0.939 | 0.936 | **0.997** |
| urgency_paraphrase · clin (`n=54`) | 0.537 | 0.537 | 0.426 | 0.407 | **0.944** |
| avg_tokens | 1,447.2 | 678.6 | 644.9 | 395.2 | **190.1** |

## Limitations

- Callers are scripted. The noise imitates speech-to-text errors on names and dates in text; there is no audio.
- Names come from generic pools. They do not represent any real population's distribution.
- English and French only.
