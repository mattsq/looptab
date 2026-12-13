# STRM single-state Sudoku mixer

## Coverage of the revised design

The four original phases are complete. [Section 9 of the design](../../docs/designs/single_state_mixer.md)
added three comparisons that remain open. The STRM carry runs used jitter 1.5, the
matched untied run used only the log rate profile, and the noise-trained TRM control
on Phase 1 seeds 0–7 measured eight steps only. The jitter-free STRM pair, untied
`rate_profile: none` arm and 64-step noise control on seeds 0–7 remain unrun.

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
