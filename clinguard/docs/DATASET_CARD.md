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

<!-- POPULATE_FROM_COMPARE_RUNS -->

## Limitations

- Callers are scripted. The noise imitates speech-to-text errors on names and dates in text; there is no audio.
- Names come from generic pools. They do not represent any real population's distribution.
- English and French only.
