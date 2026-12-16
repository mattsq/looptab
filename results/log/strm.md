# STRM single-state Sudoku mixer

## Coverage of the revised design

The four original phases and all three controls from [§9](../../docs/designs/single_state_mixer.md)
are complete. At 64 steps, noise-trained TRM solved a similar share of whole grids
to plain STRM. The tied STRM advantage persisted with rate averaging disabled.
Carrying state helped even with rate jitter disabled. See the
[jitter-free carry results](#jitter-free-carry) and [matched comparisons](#revised-controls-on-phase-1-seeds).

The sampling sweep gives a separate paired 64-step comparison on seeds 1–8.
At 30 and 26 clues, deterministic whole-grid exact match was 0.5210 and 0.27775
for noise-trained TRM versus 0.5135 and 0.24575 for plain STRM.

## Validation pilot

The four rate settings trained on the RTX 2070 with PyTorch 2.2.2+cu121, fp16 AMP, and
the 100-epoch recipe in `strm_a_pilot.yaml`. The pilot used outer seed 0 and sample
seeds 11 and 12. The held-out sweep uses sample seeds derived from bases 1 and 2.

| Maximum timescale | 30-clue accuracy | 26-clue accuracy | Mean validation accuracy |
| ---: | ---: | ---: | ---: |
| 4 | 0.876667 | 0.792198 | 0.834432 |
| 8 | 0.887160 | 0.771802 | 0.829481 |
| **16** | 0.880938 | 0.792568 | **0.836753** |
| 32 | 0.877481 | 0.796000 | 0.836741 |

The selection rule chose 16 by one cell out of 81,000. Treat the two leading settings as
effectively tied in this one-seed validation pilot. The result fixes the hyperparameter
for the held-out run.

The pilot took about 26 minutes. Runner revision `8a2e5df` is recorded in
`strm_a_pilot_20261212T121809.json`. See the [validation curve](../strm_a_pilot_20261212T121809_curve.csv)
and [paired deltas](../strm_a_pilot_20261212T121809_deltas.csv).

## Held-out comparison

The nine-arm sweep retains the four M38a controls, runs eight seeds at each clue count,
and uses the same fp16 training recipe across arms. It records accuracy and exact match
at the trained depth and through 64 steps. The epoch curves cover seeds 0–3, and the
fast and slow band probes fit ridge readouts on training cells and score held-out cells.

The sweep took 5 h 17 min on the RTX 2070. All arms are within 0.75% of the flat TRM
parameter budget. The run record `strm_b_sudoku9_20261212T173628.json` identifies
revision `557f0d1`. Deltas below are means ± sample standard deviations paired by seed.

| Clues | STRM accuracy at 8 steps | TRM accuracy at 8 steps | Accuracy Δ | Whole-grid EM Δ |
| ---: | ---: | ---: | ---: | ---: |
| 30 | 0.88055 ± 0.00911 | 0.84808 ± 0.00821 | +0.03248 ± 0.01061 | +0.08350 ± 0.04027 |
| 26 | 0.80111 ± 0.00648 | 0.76694 ± 0.00830 | +0.03417 ± 0.00866 | +0.00925 ± 0.00868 |

**H1 passed.** Accuracy wins are 8/0 at both clue counts (paired sign `p = .0078`
with and without the near-tie guard). Whole-grid EM is 8/0 at 30 clues and 7/1 at 26
clues (`p = .0703` at 26). Mean wrong cells per grid fell from 12.31 to 9.68 at 30
clues and from 18.88 to 16.11 at 26 clues. STRM training accuracy exceeded 0.998.

**H2 showed no consistent gain from multi-rate averaging.** Full STRM minus the
replacement-update STRM has accuracy Δ −0.00017 ± 0.01029 at 30 clues and +0.00153 ±
0.01081 at 26 clues (3/5 both). The replacement-update STRM beats TRM by
+0.03265 ± 0.00664 and +0.03264 ± 0.01025 (8/0 both). This contrast tests the
single-state reformulation as a bundle. The individual contributions of additive
input injection, removal of answer feedback, and the revised readout remain unresolved.
The single-rate and all-channel-readout comparisons are inconclusive at eight steps.
Training jitter raises accuracy by +0.00847 ± 0.00554 at 26 clues (8/0, `p = .0078`)
and +0.00475 ± 0.00699 at 30 clues (5/3).

**Extra loops and late training.** At 64 steps, STRM reaches 0.5125 and 0.2555 EM
(30 and 26 clues), against 0.2375 and 0.0920 for TRM. The paired EM deltas are
+0.2750 ± 0.0945 and +0.1635 ± 0.0375 (8/0 both). Replacement-update STRM also
reaches 0.5040 and 0.2485 EM (full STRM comparison 4/4 both). Removing rate jitter
during training reduces deterministic 64-step EM by 0.3775 ± 0.1850 at 30 clues
(7/0 with one tie) and 0.2088 ± 0.0713 at 26 clues (8/0). Over ten-epoch checkpoints
on seeds 0–3, the mean best-minus-final eight-step accuracy gaps were 0.0052 and
0.0102 for STRM and 0.0282 and 0.0347 for TRM. This is a descriptive four-seed check.

**State probes.** Fast and slow readouts recover similar held-out cell accuracy
(0.8799 and 0.8789 at 30 clues, 0.7998 and 0.8006 at 26). Slow channels move less.
At steps 1 and 8, their mean absolute change is 0.195 and 0.071 at 30 clues, against
0.618 and 0.137 for the fast channels. At 26 clues the corresponding values are
0.191 and 0.078, against 0.638 and 0.178.

[Curve](../strm_b_sudoku9_20261212T173628_curve.csv) ·
[Paired deltas](../strm_b_sudoku9_20261212T173628_deltas.csv) ·
[Per-step curves](../strm_b_sudoku9_20261212T173628_extrapolation.csv) ·
[Per-step paired deltas](../strm_b_sudoku9_20261212T173628_extrapolation_deltas.csv) ·
[Parameter audit](../strm_b_sudoku9_20261212T173628_params.csv)

The accuracy result triggers the matched untied STRM and noise-trained TRM controls.
The tied STRM comparison uses the saved Phase 1 scores on the same puzzles and seeds.

## Carry ablation at 26 clues

Both training arms received four supervised segments per puzzle. Carry passes the
detached state between segments and restart resets the state. Each contrast is paired
across eight seeds and compares the same inference depth.

| Architecture | Inference steps | Cell accuracy Δ, carry − restart | Whole-grid EM Δ |
| --- | ---: | ---: | ---: |
| STRM | 8 | +0.03133 ± 0.00409 | +0.02300 ± 0.00956 |
| TRM | 8 | +0.04170 ± 0.01147 | +0.01450 ± 0.01073 |
| STRM | 32 | +0.08051 ± 0.01889 | +0.29925 ± 0.03961 |
| TRM | 32 | +0.07073 ± 0.02888 | +0.21950 ± 0.13658 |

All accuracy contrasts and the two 32-step EM contrasts are 8/0 (paired sign
`p = .0078`). At eight steps, the EM split is 8/0 for STRM and 7/1 for TRM.
Carry helps TRM. Both STRM arms used `rate_jitter: 1.5`. Carry held one exponent
across all four segments while restart drew a fresh exponent each time. The STRM
delta therefore combines state carry with a change in training noise. The run
record was produced at `557f0d1`.
[Carry curves](../strm_c_carry_20261213T121408_curve.csv) ·
[Paired carry deltas by depth](../strm_c_carry_20261213T121408_extrapolation_deltas.csv)

### Jitter-free carry

The rerun at `81e0746` fixed `rate_jitter: 1.0` in both STRM arms. Each arm used
324,862 parameters and four supervised eight-step segments per puzzle at 26 clues.
Only the carry arm retained the detached state between segments. All eight seeds
contributed to each paired mean and sample standard deviation.

| Steps | Cell accuracy Δ | Whole-grid EM, carry | Whole-grid EM, restart | Whole-grid EM Δ |
| ---: | ---: | ---: | ---: | ---: |
| 8 | +0.03592 ± 0.00858 | 0.04350 | 0.01550 | +0.02800 ± 0.01101 |
| 16 | +0.19681 ± 0.05721 | 0.25900 | 0.00950 | +0.24950 ± 0.05824 |
| 24 | +0.30521 ± 0.04501 | 0.35725 | 0.00075 | +0.35650 ± 0.06731 |
| 32 | +0.31549 ± 0.03064 | 0.40125 | 0.00000 | +0.40125 ± 0.07713 |

Carry won both metrics on every seed at every measured depth (8/0, two-sided
sign test `p = .0078` per comparison). The eight-step gain survives removal of
jitter. At 32 steps the gap widens as restart accuracy falls to 0.53060 and
carry accuracy rises to 0.84609. Only carry exposed the model to a continuous
32-step state trajectory in training. This result concerns the training protocol
and leaves the role of multiple timescales unresolved.

[Depth curves](../strm_g_carry_nojitter_20261215T085206_extrapolation.csv) ·
[Paired results by seed](../strm_g_carry_nojitter_20261215T085206_paired.csv)

## Matched untied and training-noise controls

The follow-up paired new control runs at `45ac753` against the saved Phase 1 STRM scores
at eight steps. The two runs share the training recipe, puzzle split seeds, and eight
outer seeds. The untied STRM uses one independently trained block per step and a
narrower state to match the parameter budget.

| STRM minus control | 30-clue cell accuracy Δ | 26-clue cell accuracy Δ |
| --- | ---: | ---: |
| Matched untied STRM | +0.05857 ± 0.01050 (8/0) | +0.06539 ± 0.00817 (8/0) |
| Gaussian noise-trained TRM | +0.00175 ± 0.00885 (5/3) | +0.00443 ± 0.00600 (6/2) |

The tied arm beat the matched untied arm at both clue counts (paired sign
`p = .0078`). The noise-trained TRM comparison falls short of the plan's criterion
at both clue counts, so the default-architecture promotion criterion is unmet.
[Control curves](../strm_e_positive_controls_20261213T132725_curve.csv) ·
[Parameter audit](../strm_e_positive_controls_20261213T132725_params.csv)

### Revised controls on Phase 1 seeds

The run at `d79ca52` paired the two new controls with the saved Phase 1 scores
by clue count and seed (0–7). All eight-step cell accuracies and whole-grid
exact matches for noise-trained TRM reproduced the earlier control exactly.
The table gives paired mean differences ± sample standard deviations.

| Comparison | Metric | 30 clues | 26 clues |
| --- | --- | ---: | ---: |
| STRM − noise-trained TRM | 64-step EM | −0.00575 ± 0.06079 | −0.02475 ± 0.04495 |
| Noise-trained TRM − clean TRM | 64-step EM | +0.28075 ± 0.06691 | +0.18825 ± 0.04436 |
| Tied − untied STRM, no averaging | 8-step accuracy | +0.06411 ± 0.00799 | +0.06813 ± 0.00976 |
| Tied − untied STRM, no averaging | 8-step EM | +0.14950 ± 0.02800 | +0.02275 ± 0.00991 |

At 64 steps, STRM solved 0.51250 and 0.25550 of grids versus 0.51825 and
0.28025 for noise-trained TRM. STRM recorded 3 wins, 4 losses and 1 tie at
30 clues (`p = 1`) and 3 wins and 5 losses at 26 clues (`p = .7266`). These
data give no evidence of a whole-grid advantage over noise-trained TRM.
Gaussian training noise alone substantially improved TRM at both difficulties.

The other three rows were 8/0 at each clue count (`p = .0078` per comparison).
With `rate_profile: none`, the tied model has 324,862 parameters and the
untied model has 326,312. The narrower untied blocks keep the budgets within
0.45%, so the comparison measures tying at a fixed parameter budget.

[Phase 1 paired results by seed](../strm_f_revised_controls_20261213T201239_paired.csv) ·
[Depth curves](../strm_f_revised_controls_20261213T201239_extrapolation.csv)

## Test-time sampling

Each clue count used eight seeds (1–8) at `45ac753`. The table shows mean whole-grid
exact match. Sampling uses 32 attempts at 16 steps each with confidence selection and
Gaussian noise of 0.4. Deterministic inference uses 512 steps, the same total number
of steps within each arm.

| Clues | Arm | Deterministic at 512 steps | Gaussian sampling |
| ---: | --- | ---: | ---: |
| 30 | STRM | 0.52600 | 0.79625 |
| 30 | Gaussian noise-trained STRM | 0.59450 | 0.76300 |
| 30 | Gaussian noise-trained TRM | 0.52225 | 0.72975 |
| 26 | STRM | 0.25925 | 0.47550 |
| 26 | Gaussian noise-trained STRM | 0.36675 | 0.53725 |
| 26 | Gaussian noise-trained TRM | 0.28025 | 0.53100 |

With Gaussian training noise on both arms, STRM's deterministic EM advantage is
+0.07225 ± 0.04334 at 30 clues (7/1) and +0.08650 ± 0.03356 at 26 (8/0).
With confidence-selected Gaussian sampling, the corresponding deltas are
+0.03325 ± 0.03500 and +0.00625 ± 0.06245 (6/2 both, `p = .2891`).
For plain STRM at 30 clues, the sampling gain over noise-trained TRM is
+0.06650 ± 0.05104 (6/1 with one tie, `p = .125`).

Sampling with Gaussian noise beats sampling the STRM update rates for confidence
selection in all eight seeds at both difficulties, with and without Gaussian
training noise (`p = .0078` for each contrast). The optional nested-convergence
probe is reported separately below. [30-clue sampling summary](../strm_ttc_g30_g30_20261213T151010_summary.csv) ·
[26-clue sampling summary](../strm_ttc_g26_g26_20261213T165921_summary.csv)

## Nested convergence

The optional sweep used eight seeds at each ring width, 4,000 training rows, a
block width of 8, inner rule 13 and outer rule 79. It ran at `ff09428`, with 100
epochs and eight steps per recurrent arm. All models were within 4.4% of the tied
TRM mixer parameter budget.

| Ring width | STRM whole-row EM | TRM whole-row EM | Matched untied mixer EM | Matched MLP EM |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 0.85587 | 0.79087 | 0.80925 | 0.71500 |
| 32 | 0.77638 | 0.70250 | 0.66450 | 0.56688 |

STRM minus tied TRM is **+0.06500 ± 0.03245 EM** at width 24 and **+0.07388 ±
0.03235** at width 32. Cell accuracy rises by +0.02162 ± 0.01150 and +0.02097 ±
0.00870. STRM also gains +0.04662 ± 0.01612 and +0.11188 ± 0.04231 EM over the
untied mixer, and +0.14088 ± 0.03055 and +0.20950 ± 0.04042 EM over the MLP.
Every accuracy and EM contrast is 8/0 at both widths (paired sign `p = .0078`
with the near-tie guard).

Training cell accuracy was similar for STRM and tied TRM (0.9937 versus 0.9931
at width 24, and 0.9907 versus 0.9909 at width 32). The sweep tests the full
single-state reformulation at the 4,000-row budget. It leaves the individual
effects of rate averaging, jitter, and the other architecture changes unresolved.
The earlier evidence that more data solves the task still governs the H/L build
gate. [Nested-convergence curves](../strm_d_nested_20261213T184652_curve.csv) ·
[Paired deltas](../strm_d_nested_20261213T184652_deltas.csv) ·
[Parameter audit](../strm_d_nested_20261213T184652_params.csv)

## STRM follow-ups

The [PR #44 design](../../docs/designs/strm_followups.md) specifies the contrasts and
decision rules. Tables give paired mean differences ± sample standard deviations
across seeds 0–7. Counts are wins/losses/ties and p-values use two-sided paired
sign tests. The linked CSVs include each seed's difference and the near-tie check.

### E1. Nested attribution

At revision `28325aa`, the three repeated arms reproduced every PR #40 seed's
cell accuracy and whole-row exact match (EM) at both widths. The table shows EM
at eight steps with 4,000 training rows.

| First arm minus second arm | Width 24 | Width 32 |
| --- | --- | --- |
| STRM − replacement (E1a) | −0.000875 ± 0.019759, 4/4/0, p=1 | +0.003875 ± 0.028084, 5/3/0, p=.7266 |
| STRM − single rate (E1d) | +0.002500 ± 0.019734, 6/2/0, p=.2891 | +0.014125 ± 0.022956, 7/1/0, p=.0703 |
| STRM − no jitter (E1b) | +0.002875 ± 0.012856, 5/2/1, p=.4531 | +0.025125 ± 0.033043, 7/1/0, p=.0703 |
| STRM − noise-trained TRM (E1c) | +0.067500 ± 0.029799, 8/0/0, p=.0078 | +0.073125 ± 0.048188, 8/0/0, p=.0078 |
| Replacement − TRM | +0.065875 ± 0.021748, 8/0/0, p=.0078 | +0.070000 ± 0.030594, 8/0/0, p=.0078 |

Replacement retains the gain on both widths. Only E1c meets the 8/0 criterion
among E1a–d. The evidence supports the shared reformulation and leaves the
specific component on this task unresolved. The timescale criterion failed,
so we skipped the conditional 16,000-row run. The §9.3 H/L decision stands.

[All paired contrasts](../strm2_a_nested_attribution_20261215T111532_paired.csv) ·
[Arm means](../strm2_a_nested_attribution_20261215T111532_curve.csv) ·
[Parameter audit](../strm2_a_nested_attribution_20261215T111532_params.csv)

### E2. Sudoku reformulation

Revision `c9d9dd6` reproduced every PR #40 eight-step accuracy and exact-match
score for the replacement and TRM baselines. All seven arms were within 1.21%
of the 324,313-parameter flat TRM. Each single reversal kept width 372.
The bridge combined all four reversals at width 370 to match TRM. With raw
concatenated cells and per-step positions, we added the learned position to
the normalized latent slice before concatenation.

| Eight-step cell accuracy difference | 30 clues | 26 clues |
| --- | --- | --- |
| Replacement − TRM | +0.032645 ± 0.006643, 8/0/0, p=.0078 | +0.032636 ± 0.010253, 8/0/0, p=.0078 |
| Concatenation − replacement | −0.030648 ± 0.009887, 0/8/0, p=.0078 | −0.035037 ± 0.009052, 0/8/0, p=.0078 |
| Feedback − replacement | +0.009627 ± 0.008249, 6/2/0, p=.2891 | +0.009377 ± 0.012897, 6/2/0, p=.2891 |
| Initial positions − replacement | −0.013472 ± 0.008387, 0/8/0, p=.0078 | −0.028568 ± 0.010571, 0/8/0, p=.0078 |
| Full readout − replacement | −0.003472 ± 0.013656, 4/4/0, p=1 | +0.004926 ± 0.011630, 5/3/0, p=.7266 |
| Bridge − TRM | +0.004679 ± 0.009606, 5/3/0, p=.7266 | −0.005173 ± 0.009582, 3/5/0, p=.7266 |
| Bridge − replacement | −0.027966 ± 0.009909, 0/8/0, p=.0078 | −0.037809 ± 0.013391, 0/8/0, p=.0078 |
| Sum of single reversals | −0.037966 ± 0.026983, 1/7/0, p=.0703 | −0.049302 ± 0.035339, 1/7/0, p=.0703 |
| Bridge change − sum | +0.010000 ± 0.023811, 4/4/0, p=1 | +0.011494 ± 0.025497, 6/2/0, p=.2891 |

**Additive puzzle injection** alone met the decision rule. Switching to
concatenation removed at least half of the mean gain at both clue counts
and lost on every seed. Per-step positions also helped consistently, but the
30-clue effect fell below half the gap. The bridge came within 0.52 percentage
points of TRM at both difficulties. Summing the individual changes predicted
a larger drop than the bridge showed, with mixed signs across seeds.
The width change also limits interpretation of this residual.

We propose testing an opt-in `injection: add` on `trm_mixer` against
the unchanged default on the same eight seeds and both clue counts. Add projected
cells to the latent and keep the answer feedback, initial position, norms and
readout unchanged. The Sudoku result alone cannot identify the cause of E1.

[All paired contrasts](../strm2_b_reformulation_20261215T171522_paired.csv) ·
[Depth curves](../strm2_b_reformulation_20261215T171522_extrapolation.csv) ·
[Parameter audit](../strm2_b_reformulation_20261215T171522_params.csv)

### E3. Carry on the default mixer

Revision `1e47b23` used 325,762 parameters in every arm. The eight saved 30-clue
checkpoints and eight new 26-clue checkpoints match the final record. At 26 clues
both segmented arms reproduced every PR #40 seed's accuracy and EM at eight steps.

Each model received 32 supervised readouts per puzzle. Carry and restart took four
optimizer steps per batch of 256 puzzles. The 32-step unroll backpropagated through
the entire trajectory and took one optimizer step using two microbatches of 128.
The table compares predictions at **the same inference depth** in every arm.
The runner's training-depth summary evaluates the unrolled arm at 32 steps and
the others at eight, so the comparisons below use the depth curves.

| Clues | Inference metric | Carry | Restart | Full unroll |
| ---: | --- | ---: | ---: | ---: |
| 30 | 8-step cell accuracy | 0.873386 | 0.835765 | 0.775543 |
| 26 | 8-step cell accuracy | 0.792309 | 0.750611 | 0.702846 |
| 30 | 32-step whole-grid EM | 0.439250 | 0.183500 | 0.552250 |
| 26 | 32-step whole-grid EM | 0.263000 | 0.043500 | 0.376250 |

| Paired difference | 30 clues | 26 clues |
| --- | --- | --- |
| Carry − restart, 8-step accuracy | +0.037620 ± 0.013533, 8/0/0, p=.0078 | +0.041698 ± 0.011468, 8/0/0, p=.0078 |
| Carry − full unroll, 8-step accuracy | +0.097843 ± 0.159686, 8/0/0, p=.0078 | +0.089463 ± 0.131852, 7/1/0, p=.0703 |
| Carry − restart, 32-step EM | +0.255750 ± 0.134068, 8/0/0, p=.0078 | +0.219500 ± 0.136582, 8/0/0, p=.0078 |
| Carry − full unroll, 32-step EM | −0.113000 ± 0.446368, 2/6/0, p=.2891 | −0.113250 ± 0.363178, 3/5/0, p=.7266 |

**E3a replicated.** Carry beat compute-matched restart on both metrics for
every seed at each clue count. The earlier M29 finding applies to tasks the
mixer already solves.

**E3b was mixed.** Carry usually improved early accuracy. Full unrolling gave
higher mean 32-step EM at both clue counts, with substantial variation. It solved
zero grids on seeds 3 and 4 at 30 clues and seeds 0 and 2 at 26 clues. We retained
all runs. Neither 32-step comparison established a reliable advantage. These
results are consistent with a benefit from training on long trajectories.
The optimizer schedule and gradient horizon also changed, so the comparison
cannot separate their contributions.

A [timing check](../../experiments/strm2/time_carry.py) at `89270b9` on the RTX 2070
used seed 0 with 4,000 training puzzles at 26 clues. After a warm-up batch per arm,
three single-epoch repeats with rotating order averaged 4.94 s for carry, 4.97 s
for restart and 5.21 s for full unrolling. These exclude puzzle generation and
evaluation. Carry used about 5% less training time than full unrolling here.
We prefer carry for an eight-step inference budget and retain full unrolling
as a 32-step control. E3b does not justify a global recipe change.

[Paired results at all depths](../strm2_c_carry_controls_20261216T125811_paired.csv) ·
[Depth curves](../strm2_c_carry_controls_20261216T125811_extrapolation.csv) ·
[Parameter audit](../strm2_c_carry_controls_20261216T125811_params.csv) ·
[Timing measurements](../strm2_c_timing_20261216T130154.csv)

## Additive injection

[PR #45 design](../../docs/designs/mixer_additive_injection.md). We kept the default
TRM mixer's answer feedback, RMSNorm and readout. The additive arm projects each
cell once per forward call and adds it to the latent at every update. The position
arm also adds the existing learned initial state at each update. Concatenation
remains the code default.

**Original decision.** Additive input passed the eight-step Sudoku test. The nested
comparison missed the required 8/0 at width 32 by one test row on one seed.
The cross-task recommendation criterion therefore failed. We keep the current
recipe and leave the conditional M38b sampling follow-up unscheduled. Reusing
the position at every step gave no consistent benefit. Both non-inferiority
tests against replacement STRM were inconclusive.

**Follow-up.** Additive input won all 24 fresh seeds in the
[width-32 replication](#width-32-replication), supporting a repeatable nested gain.

All comparisons pair seeds 0–7. Differences below are means ± sample standard
deviations with wins/losses/ties and two-sided sign-test p-values. For I1d
and I2c the one-sided 95% lower bound is the paired mean minus
`1.894579 × SD / √8` (7 degrees of freedom). Both conditions must clear
the negative margin, with no 0/8 result at either condition.

### I1. Sudoku

Revision `63255f4` trained seven arms on 4,000 puzzles for 100 epochs with fp16
AMP. Each additive TRM has 326,132 parameters versus 325,762 for the default.
All arms were within 0.54% of the default. The two additive arms in I1a and I1b
use the same number of parameters.

| Difference | 30 clues | 26 clues |
| --- | --- | --- |
| I1a. Add − default, 8-step cell accuracy | +0.025633 ± 0.009979, 8/0/0, p=.0078 | +0.021784 ± 0.008411, 8/0/0, p=.0078 |
| I1b. Add with position − add, 8-step cell accuracy | −0.003988 ± 0.010375, 1/7/0, p=.0703 | −0.001904 ± 0.004956, 2/6/0, p=.2891 |
| I1c. Add − default, both noise-trained, 64-step EM | +0.115000 ± 0.032426, 8/0/0, p=.0078 | +0.111000 ± 0.029646, 8/0/0, p=.0078 |
| I1d. Add − replacement STRM, 8-step cell accuracy | −0.007012 ± 0.009961, 1/7/0, p=.0703 | −0.010852 ± 0.010883, 1/7/0, p=.0703 |

I1a exceeded +0.016 at both difficulties and I1c improved every seed.
For I1d, the lower bounds were −0.013685 and −0.018142. Only 30 clues cleared
the −0.016 margin. The data support an improvement over default TRM while
leaving the size of the remaining gap to STRM uncertain.

**Depth matters.** With Gaussian training noise (σ = 0.3), additive input gave
the best mean 64-step whole-grid exact match (EM) at both clue counts. Without
noise at 30 clues, additive TRM solved 59.4% and 52.8% of grids on seeds 0 and 1
and zero on seeds 2–7. The 64-step EM difference versus clean default TRM was
−0.097250 ± 0.278071 (2/6/0, p=.2891). At 26 clues it was +0.108250 ± 0.070876
(7/1/0, p=.0703). These clean-arm depth comparisons are descriptive. I1c
specifically compares the two noise-trained arms.

Mean cell accuracy / whole-grid EM by inference depth follows. Untied predictions
are capped at eight steps and repeated in later columns.

| Clues | Arm | 8 | 16 | 32 | 64 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 30 | `trm_mixer` | 0.84808 / 0.06075 | 0.85339 / 0.18000 | 0.85020 / 0.22200 | 0.84828 / 0.23750 |
| 30 | `trm_add` | 0.87371 / 0.12400 | 0.67104 / 0.11600 | 0.71868 / 0.13650 | 0.71779 / 0.14025 |
| 30 | `trm_add_pos` | 0.86972 / 0.11725 | 0.74697 / 0.15750 | 0.76042 / 0.17725 | 0.75854 / 0.18450 |
| 30 | `trm_training_noise` | 0.87881 / 0.12325 | 0.89610 / 0.44650 | 0.89096 / 0.51075 | 0.88906 / 0.51825 |
| 30 | `trm_add_noise` | 0.89951 / 0.22325 | 0.91740 / 0.56625 | 0.91657 / 0.62275 | 0.91601 / 0.63325 |
| 30 | `strm_norates` | 0.88072 / 0.16175 | 0.89263 / 0.39950 | 0.89506 / 0.48200 | 0.89549 / 0.50400 |
| 30 | `untied_mixer_matched` | 0.81034 / 0.00950 | 0.81034 / 0.00950 | 0.81034 / 0.00950 | 0.81034 / 0.00950 |
| 26 | `trm_mixer` | 0.76694 / 0.00875 | 0.76781 / 0.05400 | 0.76072 / 0.08200 | 0.75731 / 0.09200 |
| 26 | `trm_add` | 0.78873 / 0.01375 | 0.79329 / 0.11200 | 0.79204 / 0.17275 | 0.79239 / 0.20025 |
| 26 | `trm_add_pos` | 0.78682 / 0.01425 | 0.78674 / 0.08975 | 0.78643 / 0.13625 | 0.78559 / 0.15225 |
| 26 | `trm_training_noise` | 0.79668 / 0.01350 | 0.81196 / 0.21075 | 0.80215 / 0.27300 | 0.79856 / 0.28025 |
| 26 | `trm_add_noise` | 0.82375 / 0.04650 | 0.84448 / 0.30525 | 0.84188 / 0.37850 | 0.84033 / 0.39125 |
| 26 | `strm_norates` | 0.79958 / 0.02300 | 0.81177 / 0.16475 | 0.81219 / 0.23275 | 0.81106 / 0.24850 |
| 26 | `untied_mixer_matched` | 0.71886 / 0.00000 | 0.71886 / 0.00000 | 0.71886 / 0.00000 | 0.71886 / 0.00000 |

[Depth curves](../inj_a_sudoku_20261216T175822_extrapolation.csv) ·
[All paired results](../inj_a_sudoku_20261216T175822_paired.csv) ·
[Parameter audit](../inj_a_sudoku_20261216T175822_params.csv)

### I2. Nested convergence

Revision `e7b8b88` used 4,000 training rows, 1,000 test rows and eight steps.
All arms were within 3% of the default. Additive input introduced 32 parameters
at each width. The primary metric is whole-row EM.

| Arm | Width 24 EM | Width 32 EM |
| --- | ---: | ---: |
| Default TRM | 0.790875 | 0.702500 |
| Add | 0.858750 | 0.760250 |
| Add with position | 0.857625 | 0.754000 |
| Replacement STRM | 0.856750 | 0.772500 |
| Matched untied mixer | 0.809250 | 0.664500 |

| Difference | Width 24 | Width 32 |
| --- | --- | --- |
| I2a. Add − default | +0.067875 ± 0.023546, 8/0/0, p=.0078 | +0.057750 ± 0.047611, 7/1/0, p=.0703 |
| I2b. Add with position − add | −0.001125 ± 0.009280, 2/6/0, p=.2891 | −0.006250 ± 0.013895, 3/5/0, p=.7266 |
| I2c. Add − replacement STRM | +0.002000 ± 0.018655, 4/4/0, p=1 | −0.012250 ± 0.043690, 4/4/0, p=1 |

At width 32, seed 7 scored 678/1,000 for add and 679/1,000 for default.
In the original eight seeds, I2a and I2b both miss the
pre-registered criterion. For I2c, the lower bounds were −0.010496 and
−0.041515. Only width 24 cleared the −0.033 margin.

[Arm means](../inj_b_nested_20261216T184641_curve.csv) ·
[All paired results](../inj_b_nested_20261216T184641_paired.csv) ·
[Parameter audit](../inj_b_nested_20261216T184641_params.csv)

### Reproduction checks

The trained-depth accuracy and EM matched exactly for every repeated arm on
every seed. I1 matched M38a's default and untied mixers, PR #44 E2's default
and replacement STRM, and the noise-trained default from both PR #40 control
runs. The M38a raw record has a dirty SHA, so we also checked its two arms
against the clean PR #40 Phase 1 record at `557f0d1`. I2 matched the PR #44
E1 default, replacement STRM and untied mixer. The [analysis script](../../experiments/injection/summarize.py)
generates the paired CSVs for the original I1 and I2 sweeps.

### Width-32 replication

The [replication plan](../../configs/experiments/inj_c_nested32_replication.yaml)
at `87b2c66` fixed seeds 8–31 before training. We retained the original width-32
task, 4,000 training rows, 1,000 test rows, 100 epochs and eight steps. We ran
additive TRM, default TRM and the matched untied mixer. The primary comparison
was additive minus default whole-row exact match (EM) on the fresh seeds,
requiring a positive mean and a two-sided exact paired sign test with p < .05.
The pooled result is descriptive because the original result prompted this test.

| Seeds | EM difference ± sample SD | Wins/losses/ties | Sign p |
| --- | ---: | ---: | ---: |
| Original 0–7 | +0.057750 ± 0.047611 | 7/1/0 | .0703 |
| Fresh 8–31 | +0.063917 ± 0.035095 | 24/0/0 | 1.19 × 10⁻⁷ |
| Combined 0–31 | +0.062375 ± 0.037855 | 31/1/0 | 1.54 × 10⁻⁸ |

The advantage replicated. On the fresh seeds additive TRM averaged 76.69% EM
against 70.30% for default TRM. The gain ranged from 7 to 133 more correct
rows per 1,000 test rows. The paired 95% t interval for the mean gain was
+4.91 to +7.87 percentage points (23 degrees of freedom). The only loss across
all 32 seeds remains the one-row deficit on seed 7.

On the fresh seeds, cell accuracy improved by +0.018319 ± 0.010104
(23/1/0, p=2.98 × 10⁻⁶). Against the matched untied mixer, EM improved by
+0.098208 ± 0.031251 and cell accuracy by +0.037805 ± 0.010150
(both 24/0/0, p=1.19 × 10⁻⁷). These are secondary comparisons.
The replication strengthens the evidence for additive input at width 32.
It leaves the original 8/0 decision rule intact and does not reassess
position or non-inferiority against STRM.

[Per-seed scores](../inj_c_nested32_replication_20261216T194110_seeds.csv) ·
[Paired comparisons](../inj_c_nested32_replication_20261216T194110_paired.csv) ·
[Fresh arm means](../inj_c_nested32_replication_20261216T194110_curve.csv) ·
[Parameter audit](../inj_c_nested32_replication_20261216T194110_params.csv)
