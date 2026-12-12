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
