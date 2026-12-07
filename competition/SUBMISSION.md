# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: modal
- Team lead: @kevintheo-ai
- Branch of the public fork that holds the final code: submission

## What changed and why

We post-trained `google/gemma-4-26B-A4B-it` with Halo SMPO (`scripts/training/preference/smpo.py`) and `ttab/configs/gemma4-26b-a4b-ttab-smpo-dupont.yaml`, applying LoRA (`r=32`, `alpha=64`) to language-model attention (`q/k/v/o`) and all 30 dense per-layer MLPs (`mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj`) while keeping the 128 routed experts and router frozen. Data comes from `ttab/build_data.py` over public-domain USPTO TTAB decisions: all Section 2(d) labels and 4,706 DuPont Factor 1 (mark similarity) and Factor 2 (goods relatedness) verdicts are extracted strictly by fixed rules, with zero model-generated training text. Evaluation (`ttab/run_eval.py --proceeding --mode=blend`) deterministically blends the direct Section 2(d) log-odds with exact 4-path Law-of-Total-Probability marginalization over DuPont Factors 1 and 2.

## Result

Balanced accuracy on 281 fresh TTAB Section 2(d) decisions (2025-02-04 to 2026-11-10): 0.5226 without the adapter, 0.6849 with it. Unit: fraction, 0 to 1.

Conditions:
- Model: google/gemma-4-26B-A4B-it in bf16, thinking off. The baseline is the same model and exact same eval command without `--adapter`.
- Hardware: one H200 (Modal).
- Score: proceeding-conditioned log-odds blend of direct P(YES)/(P(YES)+P(NO)) and exact 4-path DuPont Factor 1 & Factor 2 marginalization, YES at >= 0.5.
- No generation and no sampling, so eval seeds 1, 2 and 3 give identical scores.
- Training seed: 42. Repeats: 3 on each side. Exact command in `run.command` of the manifest.

Measured points, baseline -> value:
- test, AUROC: 0.6073 -> 0.7507
- test, MCC: 0.0533 -> 0.2673
- test, macro-F1: 0.5239 -> 0.5912
- test, accuracy: 0.8078 -> 0.7046 (worse)
- test, Brier score (lower is better): 0.1828 -> 0.2041 (worse)
- test, expected calibration error (lower is better): 0.1787 -> 0.1301
- test, balanced accuracy, ex parte appeals (215 items, 20 NO): 0.5064 -> 0.6141
- test, balanced accuracy, oppositions (48 items, 15 NO): 0.5545 -> 0.7182
- test, balanced accuracy, cancellations (18 items, 3 NO): 0.4667 -> 0.8333
- dev (215 items, 2024-01-04 to 2025-01-31), balanced accuracy: 0.583 -> 0.6528
- dev, AUROC: 0.6494 -> 0.7199
- general check, MMLU accuracy (300 fixed questions): 0.8567 -> 0.85 (worse)
- general check, GSM8K accuracy (100 fixed problems): 0.95 -> 0.95

## How to reproduce

```bash
python ttab/run_eval.py --model google/gemma-4-26B-A4B-it --adapter kevintheo-ai/gemma-4-26b-a4b-ttab-2d-lora --proceeding --mode=blend --seed 1 --seed 2 --seed 3
```

One H200. Drop `--adapter` to score the base model. Training: `python scripts/training/preference/smpo.py ttab/configs/gemma4-26b-a4b-ttab-smpo-dupont.yaml --report_to=none`, data from `ttab/build_data.py` or https://huggingface.co/datasets/kevintheo-ai/ttab-2d-confusion. Logs of every reported run: `ttab/results/`.

## What it builds on

- `google/gemma-4-26B-A4B-it` (base model)
- USPTO TTAB Reading Room e-FOIA public-domain trademark decisions

## Limits

- Plain accuracy falls (0.8078 -> 0.7046) and Brier score rises (0.1828 -> 0.2041): the base model predicts YES on 91% of items on an 86%-YES test set, whereas balanced training trades majority accuracy for NO recall.
- MMLU drops slightly (0.8567 -> 0.85); GSM8K is unchanged (0.95 -> 0.95).
- The test split has 38 NO items (3 NO in cancellations), so balanced accuracy carries wide uncertainty.
- The model sees only proceeding type, marks, and goods/services and misses the evidentiary record; image-only marks and mixed outcomes are excluded.
- Not tested: GPU types other than H200, thinking mode on. This is a research model and not legal advice.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kevintheo-ai, 2026-12-05
