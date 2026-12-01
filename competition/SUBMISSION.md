# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Best-use tracks: `white-circle`, `modal`
- Team lead: `@rmzlb`
- Branch of the public fork that holds the final code: `work`

## What changed and why

ClinGuard-RL post-trains `google/gemma-4-26B-A4B-it` with Halo (SFT + Async Environmental GRPO with White Circle safety policies) on a 100% synthetic, clean-room multi-turn dental front-desk environment. The model learns to recover mis-transcribed patient identities under speech-to-text noise (homophone names, digit/date confusions) without breaking Zero Directory Oracle privacy (zero dossier-existence disclosures, zero false links, identical behavior across matched `record_exists=true/false` pairs). Work is currently in progress; the synthetic environment, offline evaluation harness, and training recipes will land in upcoming commits on `work`.

## Result

Pending controlled evaluation across 3 seeds on the frozen synthetic holdout (comparing deterministic baseline, prompted base model, SFT, GRPO without White Circle, and GRPO with White Circle).

## How to reproduce

Pending integration of `clinguard/` and the single offline 3-seed `eval_command`.

## What it builds on

Nothing beyond `whitecircle/halo` (`37fee13fca39a47b7ee4d3b357ec468f66b514ff`) and `google/gemma-4-26B-A4B-it`.

## Limits

Pending full GPU evaluation.

## Acknowledgment

- Rules read and accepted by: `@rmzlb`, 2026-12-01
