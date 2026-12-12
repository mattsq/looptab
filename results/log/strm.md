# STRM single-state Sudoku mixer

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
