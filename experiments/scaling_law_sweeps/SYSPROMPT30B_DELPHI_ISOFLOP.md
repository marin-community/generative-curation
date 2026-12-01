# System-prompt pretraining: delphi isoFLOP scaling laws

A full delphi-style isoFLOP sweep for the three main training conditions. At each of seven
compute budgets from 3e18 to 3e20 FLOPs, every model size the delphi AdamH heuristic allows was
trained under the same simulated data-repetition regime, and scaling laws were fit to the minima.

**Result.** Over 100x of compute, the 50% mix tracks the no-prompt control to within 0.0015
bits per byte at every budget, and fully prompted training trails it by 0.023 to 0.040. Mix50 and
the control want the same compute-optimal token count; sysprompt shifts toward bigger models
trained on fewer tokens. All numbers come from delphi's own `fit_scaling_laws`, and all evaluation
here is prompt-free.

## Conditions

| condition | training data |
|---|---|
| doc-matched | the documents with no prompts (control) |
| mix50 | a generated prompt on a fixed, document-id-hashed half of the documents |
| sysprompt | a generated prompt on every document |

Prompt wrapper: `<|start_header_id|>system<|end_header_id|>\n\n{prompt}<|eot_id|>{document}`.

## Setup

- **Data.** Every DCLM-30B document that has a generated system prompt: 12,982,795 documents,
  16.16B tokens for doc-matched, 16.30B for mix50 and 16.44B for sysprompt
  (`tokenized/sysprompt30b_full_labeled_{C,D,A}-v1`). All three conditions use the same documents.
- **Grid.** Delphi's seven budgets (3e18, 9e18, 1.8e19, 3e19, 9e19, 1.8e20, 3e20) with every
  candidate from the delphi `completed_adamh` heuristic: 5, 10, 15, 9, 14, 13 and 12 model sizes,
  from 0.16B to 11.8B parameters, 78 per condition and 234 in total. Optimizer settings are the
  heuristic's for each cell; nothing was tuned.
- **Simulated epoching.** Delphi Experiment B with T_target = 20T tokens: the run being simulated
  trains 20T tokens on DCLM-Baseline 1.0 (~4T tokens), i.e. about 5 passes. Each training run
  uses Levanter's built-in slicing: a fixed random subset of the pool sized T_exp / 5, repeated in
  the same order each pass. All three conditions use the same scale factor, so each run keeps
  the same fraction of documents in every condition; the prompted conditions' extra prompt tokens
  show up as slightly fewer passes (doc-matched 5.00, mix50 4.96, sysprompt 4.92). 20T is the
  smallest round target at which every delphi candidate's slice fits the labeled pool: the
  largest slice, for the 0.67B model at 3e20, uses 96.4% of it.
- **Hardware.** us-central1, each run on the smallest v5p slice that fits its memory (57 v5p-8,
  19 v5p-16, 2 v5p-32 per condition), batch priority. About 10,700 v5p-8-hours in total.
- **Verification.** All 234 runs have a completion marker, a final-step HuggingFace export, and a
  trained-token count equal to the plan.

## Results

All fits are delphi's `marin.scaling_laws.fit_scaling_laws`, run once over the three conditions:
a robust quadratic in log10(tokens) per (condition, budget) gives the loss at the optimum and the
optimal token count D*, and D* = A · C^α is fit per condition. Delphi has no loss-versus-compute
law, so nothing below extrapolates loss.

**Headline (eval/bpb, the standard held-out mix).** Fitted minimum bits per byte, with the optimal
token count in parentheses. Lower is better.

| budget | doc-matched | mix50 | sysprompt | mix50 − C | sysprompt − C |
|---|---|---|---|---|---|
| 3e18 | 1.2138 (2.6B tok) | 1.2153 (2.7B tok) | 1.2372 (2.5B tok) | +0.0015 | +0.0234 |
| 9e18 | 1.1266 (4.8B tok) | 1.1262 (4.8B tok) | 1.1518 (4.5B tok) | −0.0004 | +0.0252 |
| 1.8e19 | 1.0755 (7.1B tok) | 1.0755 (7.2B tok) | 1.1048 (6.7B tok) | −0.0001 | +0.0293 |
| 3e19 | 1.0407 (9.2B tok) | 1.0409 (9.2B tok) | 1.0682 (8.9B tok) | +0.0001 | +0.0275 |
| 9e19 | 0.9707 (16.8B tok) | 0.9719 (16.8B tok) | 0.9954 (16.2B tok) | +0.0012 | +0.0247 |
| 1.8e20 | 0.9415 (24.4B tok) | 0.9423 (24.5B tok) | 0.9817 (21.5B tok) | +0.0007 | +0.0402 |
| 3e20 | 0.9189 (31.7B tok) | 0.9200 (31.6B tok) | 0.9476 (27.0B tok) | +0.0011 | +0.0287 |

**Gap to the control on each evaluation set (min to max across the seven budgets):**

| eval set | mix50 − C | sysprompt − C |
|---|---|---|
| eval/bpb | −0.0004 to +0.0015 | +0.023 to +0.040 |
| paloma | −0.0002 to +0.0015 | +0.024 to +0.043 |
| uncheatable | −0.0026 to +0.0011 | +0.015 to +0.024 |
| lima | −0.0012 to +0.0010 | +0.015 to +0.023 |

**Compute-optimal tokens, D* = A · C^α:**

| eval set | doc-matched | mix50 | sysprompt |
|---|---|---|---|
| eval/bpb | 0.540 | 0.534 | 0.520 |
| paloma | 0.529 | 0.523 | 0.503 |
| uncheatable | 0.513 | 0.498 | 0.493 |
| lima | 0.547 | 0.542 | 0.541 |

Extending the headline law to 2e21 FLOPs gives D* of 89B tokens for doc-matched, 88B for mix50
and 76B for sysprompt, which under C ≈ 6ND is roughly 3.7B, 3.8B and 4.4B parameters. These are
the sizes delphi's `predict_optimal_config` would pick for a 2e21 check run.

The full fit, every minimum for all four evaluation sets, is in
`gs://marin-us-central1/metadata/sysprompt30b_isoflop_delphi_fit_20T.json` (also written locally by the plotting script).

**Supplementary, not delphi.** `fit_sysprompt30b_isoflop.py` fits loss against log(parameters)
instead of tokens and adds a loss law L* = E + B · (C/1e18)^−β. Its per-budget gaps match delphi's
to within 0.0005; its parameter exponents (0.41 to 0.43) are flatter than delphi's implied 0.46 to
0.50 because total parameters include embeddings that add little compute. Its loss law has three
parameters fit to seven points per condition and is not used for any claim here
(`gs://marin-us-central1/metadata/sysprompt30b_isoflop_fit_20T.json`).

## Plots

`experiments/scaling_law_sweeps/plot_sysprompt30b_isoflop.py` refits with delphi's
`fit_scaling_laws` and draws the comparison figures, one color, marker and direct label per
condition (`plots/sysprompt30b_isoflop_20T/figures/`):

- `gap_to_control.png`: per-budget gap to the control on all four evaluation sets, with the
  control's 998M three-seed spread shaded as the noise band. The main figure.
- `isoflop_curves.png`: every run at each budget with delphi's quadratic fits, conditions overlaid.
- `frontier.png`: delphi's fitted minimum loss at each budget (no extrapolation).
- `optimal_tokens.png`: delphi's D* per budget and its power law, dotted to 2e21.
- `frontier_forecast.png` and `frontier_forecast_all_evals.png`: the curation sweeps' loss forecast,
  L = A · C^−β fit through each condition's delphi minima and projected to 1e27 FLOPs, the same fit as
  the wrapper's `compare_frontier_*` (β = 0.0608 doc-matched, 0.0606 mix50, 0.0573 sysprompt on the
  headline mix). It has no loss floor, so absolute values far out are optimistic; the comparison
  between conditions is the useful part.

Delphi's own interactive plots, one condition per file, come from the curation wrapper, run once
per metric so the folders do not collide:

```
uv run python experiments/scaling_law_sweeps/plot_curation_isoflop.py \
    --methods sysprompt30b_iso_C sysprompt30b_iso_D sysprompt30b_iso_A --experiments expB_T20T \
    --metrics eval/bpb --output-dir plots/sysprompt30b_isoflop_20T/headline
```

Use only the per-condition `isoflop_*.html` and `scaling_*.html` from that run. Its `_comparison/`
plots are not delphi's: their colors come from a table of curation-method names, so all three
conditions render the same gray, and `compare_frontier_*` extends a pure power law in loss, with no
floor, to 1e27 FLOPs.

## What it shows

- **Mix50 is the control, at every scale tested.** Its gap stays inside ±0.0015 on the headline
  metric and changes sign across budgets and evaluation sets, with no trend in compute. It also
  chooses the same optimal size as the control at every budget.
- **Fully prompted training pays a persistent cost.** Sysprompt trails by 0.024 to 0.029 through
  9e19 and by 0.040 and 0.029 at the two largest budgets. The cost is smaller on uncheatable and
  lima (0.015 to 0.024) than on the paloma-heavy headline mix.
- **Sysprompt wants larger models trained on fewer tokens.** Its optimal token count is 3 to 15%
  below the control's at every budget, and its token exponent is lower (0.520 against 0.540), so
  the gap widens with compute. One reading is that the model needs extra capacity to absorb the
  prompt-conditioned distribution.
- **Token exponents are near Chinchilla's 0.5** (0.49 to 0.55 across conditions and evaluation sets)
  even under 5 simulated epochs, and doc-matched and mix50 share them. Prompting changes where the
  optimum sits only when every document is prompted.

## Caveats

- **Bare evaluation only.** These numbers measure prompt-free document modeling. The prompted
  conditions' benefit when a prompt is supplied, and the paired steering evaluations, need the
  project's own scoring pipeline.
- **One seed per cell.** At 998M the doc-matched control varied by 0.003 bpb across three seeds
  (`SYSPROMPT30B_EPOCHS_AND_1B.md`), so mix50's ±0.0015 is within training noise; sysprompt's
  0.023 to 0.040 is not.
- **The 2e21 sizes are extrapolations.** They extend delphi's D* law one order of magnitude past the
  largest budget; a 2e21 run is the test, not a result.
- **Native slicing samples 4096-token windows independently per condition,** so at small budgets
  the three conditions train on different random subsets of the same documents. This adds sample
  noise but no bias.
- **Simulated repetition.** Each run sees its slice about five times, as the 20T-on-4T target
  implies; results at a different T_target would differ.

## Where things are

- Runs: `gs://marin-us-central1/checkpoints/isoflop-curation/curation-sysprompt30b_iso_{A,C,D}-expB_T20T-<budget>-d<width>-L<layers>-B<batch>/`
- Result JSONs: `gs://marin-us-central1/metadata/data_curation_isoflop_results/curation-sysprompt30b_iso_*.json`
- Fit: `fit_sysprompt30b_isoflop.py` → `gs://marin-us-central1/metadata/sysprompt30b_isoflop_fit_20T.json`
- Launch: `launch_curation_sweep.py --methods sysprompt30b_iso_A sysprompt30b_iso_C sysprompt30b_iso_D --experiments B --t-targets 20e12 --v5p-memory-sized --wave-size 24`
  (W&B group `sysprompt30b-isoflop-20T`).
