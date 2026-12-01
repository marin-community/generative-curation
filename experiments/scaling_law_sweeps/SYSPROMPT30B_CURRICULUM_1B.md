# System-prompt pretraining: data order at 1B

Does it matter *when* in training the prompted documents appear? At a fixed 50% prompted
fraction, this compares three curricula against the existing random interleaving (mix50) at the
1B data-efficient cell.

**Status (2026-11-29):** complete. All 10 runs finished between 10:24 and 19:34 UTC on
2026-11-29 under coordinator `/michaelryan/sp30b-998m-4p8e19-sched-coord` (cancelled after the
last child finished). Preemptible v5p-8 churn in us-central1 stretched the runs from ~15 hours
to 23-32 hours; every run resumed from its rolling 15-minute checkpoint.

## Arms

All four 50% arms train on exactly the same documents with exactly the same prompts: arm D's
doc-id-hashed half is prompted, the other half is not. Only the order differs. Each document is
seen once.

| arm | order |
|---|---|
| SB | D's prompted half, then its bare half |
| BS | D's bare half, then its prompted half |
| BSB | a quarter bare, D's prompted half, a quarter bare |
| D mix50 (existing) | both halves shuffled together |

References from `SYSPROMPT30B_EPOCHS_AND_1B.md`, three seeds each: C doc-matched 1.0047,
D mix50 1.0052, A sysprompt 1.0337 (`eval/bpb`, mean).

## Setup

- **Cell.** Same as the 1B data-efficient run: 998.0M parameters (hidden 1536, 16 layers),
  batch 32, delphi cell 4.8e19 (lr 3.15e-3, adam_lr 2.60e-4, beta2 0.9999, epsilon 4.67e-8),
  10% warmup, linear decay over the final 20%, one v5p-8 per run in us-central1.
- **Data.** `build_sysprompt30b_dataset.py schedule-split --tag 998m_4p8e19` splits the 6,202,688
  ab documents into P (D's prompted half, `conditioned_text`) and the bare half, which is cut into
  U1/U2 by a second doc-id hash (`sysprompt30b-sched-v1`). Caches
  `tokenized/sysprompt30b_998m_4p8e19_{P,U1,U2}-v1`. The split asserts that every document's text
  equals its `mixed_text`, so the staged arms see D's token stream.

  | cache | documents | tokens |
  |---|---:|---:|
  | P | 3,104,794 | 3,951,771,555 |
  | U1 | 1,548,587 | 1,943,280,724 |
  | U2 | 1,549,307 | 1,945,781,859 |
  | sum = rebuilt D = October D | 6,202,688 | 7,840,834,138 |
- **Schedule.** `StagedCurationMethod` trains its caches back to back through Levanter's
  step-scheduled mixture. SB = P, U1, U2; BS = U1, U2, P; BSB = U1, P, U2. Each stage before the
  last ends on a 2,048-sequence mixture-block boundary, so each drops at most one block (~0.1% of
  the run). As in every single-cache run, the final partial block may repeat up to one block.
  Steps: SB and BSB 59,773, BS 59,717, D 59,820 (sequence length 4,096). Each arm's warmup and
  decay scale with its own step count.
- **Seeds.** 0, 1 and 2 per arm (9 runs). The seed sets initialization and the shuffle key.
- **Drift check.** D re-run at seed 0 as `..._D-...-rerun1`, on a rebuilt cache, after the
  upstream merges since October. If it lands within ~0.001 of the original 1.0062, the October
  C/D/A numbers stay comparable.

## Reading the results

Prompt-free bpb rewards ending on bare data: the last phase overlaps the learning-rate decay,
which has an outsized effect on the final model. SB and BSB should look closest to the control on
this metric by construction. Whether a model *uses* system prompts needs the prompted evaluation
(blank, matched and random prompts) in the project's scoring pipeline on SC.

## Results

**Ending on prompted data costs 0.0177 bpb on prompt-free evaluation; the three orders that end
on bare data match the control and each other.** Prompted half last (BS) lands 61% of the way from
the control to all-prompted (A). Among the orders that end on bare data (SB, BSB, random mix D),
no difference clears seed noise at three seeds.

Three-seed mean ± standard deviation of final-step `eval/bpb` and components. C, D and A are the
October runs from `SYSPROMPT30B_EPOCHS_AND_1B.md`.

| arm | order | eval/bpb | paloma | uncheatable | lima |
|---|---|---:|---:|---:|---:|
| C | doc-matched control, no prompts | 1.00473 ± 0.00180 | 1.01099 | 0.96363 | 0.86618 |
| D | 50% prompted, random interleave | 1.00520 ± 0.00102 | 1.01141 | 0.96456 | 0.86668 |
| BSB | bare, prompted, bare | 1.00389 ± 0.00075 | 1.01029 | 0.96125 | 0.86695 |
| SB | prompted, bare | 1.00572 ± 0.00092 | 1.01218 | 0.96260 | 0.86843 |
| BS | bare, prompted | **1.02238 ± 0.00196** | 1.02937 | 0.97590 | 0.87764 |
| A | 100% prompted | 1.03369 ± 0.00516 | 1.04160 | 0.97931 | 0.88754 |

Welch t-tests on `eval/bpb` (three seeds each):

| comparison | difference | p |
|---|---:|---:|
| BS - C | +0.01765 | <0.001 |
| BS - D | +0.01719 | 0.001 |
| SB - C | +0.00099 | 0.46 |
| BSB - C | -0.00084 | 0.52 |
| BSB - D | -0.00131 | 0.15 |
| BSB - SB | -0.00183 | 0.06 |
| D - C | +0.00046 | 0.72 |

Per-seed `eval/bpb` (s0 / s1 / s2): SB 1.00470 / 1.00600 / 1.00647; BSB 1.00400 / 1.00458 /
1.00309; BS 1.02207 / 1.02060 / 1.02449.

**Drift check.** The D seed-0 rerun on the rebuilt cache scored 1.00548 against October's 1.00623
(-0.00075), inside D's seed range (1.00420-1.00623). The October C, D and A numbers remain
comparable.

**Interpretation.** BS's prompted phase spans the whole learning-rate decay, so the final model is
tuned to documents that open with a system-prompt header, and prompt-free documents read as off
distribution. This measurement cannot say whether BS uses prompts better; that needs the prompted
evaluation. On prompt-free bpb alone, random interleaving (D) is as good as any curriculum and needs
no schedule. BSB is nominally best, but its edge over D (p = 0.15) and SB (p = 0.06) is not
established at three seeds.

## Commands

```bash
# prep (CPU, us-central1)
python -m experiments.scaling_law_sweeps.build_sysprompt30b_dataset schedule-split --tag 998m_4p8e19 --workers 6
python -m experiments.scaling_law_sweeps.tokenize_sysprompt30b --tag 998m_4p8e19 --arms P,U1,U2 --cache-tag v1

# training (inside one keep-alive coordinator)
python experiments/scaling_law_sweeps/launch_sysprompt30b_ablation.py --tag 998m_4p8e19 --budget 4.8e19 \
    --hidden-dim 1536 --arms SB,BS,BSB --seed {0,1,2} --memory-gb 128 --priority batch
python experiments/scaling_law_sweeps/launch_sysprompt30b_ablation.py --tag 998m_4p8e19 --budget 4.8e19 \
    --hidden-dim 1536 --arms D --run-suffix rerun1 --memory-gb 128 --priority batch
```

Results land in `gs://marin-us-central1/metadata/sysprompt30b_998m_4p8e19_results/`; W&B group
`sysprompt30b-998m_4p8e19`.
