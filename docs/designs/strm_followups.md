# Design: STRM follow-up experiments

E1–E3 completed on the RTX 2070 on 2026-12-16. The E1 results did not trigger the
conditional 16,000-row run. See the [paired results and decisions](../../results/log/strm.md#strm-follow-ups).
This plan was written on 2026-12-15 after PR #40 merged. It builds on the
[STRM design](single_state_mixer.md) and its results in CLAUDE.md §11.2 #26.
The original decision rules and estimates follow.

## 1. What PR 40 settled and what it left open

Settled on 9×9 Sudoku (8 seeds, both clue counts):

- `strm_mixer` beats `trm_mixer` by +0.033 cell accuracy at 8 steps (8/0), and the version with
  every rate equal to 1 (`strm_norates`) keeps the whole gain. The moving average is not the
  active ingredient; something else in the single-state reformulation is.
- The 64-step exact-match gain is training noise: `trm_mixer` trained with Gaussian step noise
  (σ = 0.3) matches STRM at 64 steps (3/4/1 and 3/5 seeds).
- Tying matters: tied `strm_norates` beats a budget-matched untied version by +0.064 and +0.068.
- Carrying the state between supervised segments helps both architectures against a
  compute-matched restart (+0.042 for `trm_mixer` and +0.036 for jitter-free STRM at 8 steps,
  26 clues, 8/0).

Open, and addressed here:

1. **Nested gain (E1).** On `nested_converge` at 4,000 rows, STRM beats the tied mixer by +0.065
   and +0.074 exact match and beats the untied mixer and the feedforward control (8/0). Only the
   full STRM was run, so the gain could come from the moving average (a timescale effect, relevant
   to the §9.3 Task C gate), from jitter acting as training noise (as on Sudoku), or from the
   reformulation (as on Sudoku at 8 steps).
2. **Which part of the reformulation helps (E2).** `strm_norates` differs from `trm_mixer` in four
   ways at once. The 8-step Sudoku gain belongs to one or more of them.
3. **Carry on the default mixer (E3).** The carry result conflicts with CLAUDE.md §11.2 #5 and the
   M29 entry in §11.4, which say the detached carry adds nothing beyond more optimisation. M29
   only tested tasks the mixer already solved. The carry gain at 32 steps (exact match 0.40
   against 0.00 for restart) may also come from training on a 32-step trajectory, which only the
   carry arm sees. One clue count has been tested.

## 2. E1: attribute the nested gain (priority 1, no code changes)

Config: [`configs/experiments/strm2_a_nested_attribution.yaml`](../../configs/experiments/strm2_a_nested_attribution.yaml)
(written and validated against `ExperimentConfig`). Task, widths, recipe and seeds are those of
`strm_d_nested.yaml`, so three arms should reproduce that run.

| Label | Arm | Role |
|---|---|---|
| `strm_mixer` | log rates, jitter 1.5 | reproduces strm_d |
| `strm_norates` | `rate_profile: none` | removes the moving average |
| `strm_single_rate` | `rate_profile: single` | one leaky rate for every channel, `a = sqrt(1/tau_max)`; tests the spread of rates against a plain leaky integrator |
| `strm_nojitter` | `rate_jitter: 1.0` | keeps the moving average, removes jitter |
| `trm_mixer` | current default | reference |
| `trm_training_noise` | `trm_mixer`, `step_noise_sigma: 0.3` | the control that explained Sudoku at 64 steps |
| `untied_mixer_matched` | budget-matched untied mixer | tying reference, as in M28b |

Grid: `n_blocks` ∈ {3, 4} (widths 24 and 32), 8 seeds, budget reference `trm_mixer` within ±5%.
Metric: whole-row exact match (primary) and cell accuracy, at the trained depth.

Pre-registered readings (each "holds" means 8/0 at both widths, paired sign test p = .0078):

- **E1a, moving average:** `Δ(strm_mixer − strm_norates)`.
- **E1d, rate spread:** `Δ(strm_mixer − strm_single_rate)`. E1a alone shows only that some
  moving average helps; a timescale reading needs E1d as well, because a single leaky rate could
  produce the same E1a result.
- **E1b, jitter:** `Δ(strm_mixer − strm_nojitter)`.
- **E1c, beyond noise:** `Δ(strm_mixer − trm_training_noise)`.

Decision rules:

| Outcome | Reading | Next step |
|---|---|---|
| E1a fails, `strm_norates` still beats `trm_mixer` 8/0 | the nested gain is the reformulation, as on Sudoku | no timescale claim; E2 names the component |
| E1a and E1d hold, E1b fails, E1c holds | the spread of rates matters on the two-timescale task but not on Sudoku | first timescale-specific signal: run E1-follow-up below before any §9.3 claim |
| E1a holds, E1d fails | a moving average helps, but one leaky rate does as well as many | record as a moving-average benefit only; no timescale claim, no E1-follow-up |
| E1b holds and E1c fails | the nested gain is training noise, as at 64 steps on Sudoku | record; no architecture claim |
| mixed or 6/2-type results | suggestive only | report; do not run E1-follow-up |

**E1-follow-up (conditional, about 1 GPU-hour):** the §9.3 re-gate also requires that more data
does not close the gap. Rerun `strm_mixer`, `strm_norates`, `strm_single_rate`, `trm_mixer` and
`untied_mixer_matched` at `n_train: 16000` (copy E1 and change only `n_train`). At 16,000 rows
the tied mixer already reaches exact match 0.93 at width 24 (M28b), so a gap that survives there
is meaningful; a gap that vanishes is the M18j sample wall again. Even then, a multi-rate
single-state model winning is evidence for multiple timescales inside one state, not a mandate
to build the separate H/L modules of M19; say so in the write-up.

## 3. E2: break down the reformulation on Sudoku (priority 2, needs code)

Starting from `strm_norates` (rates all 1, so the moving average and jitter are inactive), flip
one difference back to the `trm_mixer` form per arm.

### 3.1 New `STRMMixer` knobs

All default to the current behaviour, so every committed STRM result stays bit-identical (test
this: construct with defaults and compare outputs on a fixed input to the current class, and
compare `state_dict` keys).

| Knob | Values (default first) | Behaviour of the non-default value |
|---|---|---|
| `injection` | `add`, `concat` | `concat`: no `input_embed`; each step's per-cell input is `cat[x_cell, norm_in(state)]` (width `cell_dim + D`); the token mix acts on that width, and the channel MLP's first layer is `Linear(cell_dim + D, H)`. This is the `trm_mixer` layout. |
| `answer_feedback` | `false`, `true` | the previous step's logits `a` (zeros at step 1) enter each step: appended as `num_classes` extra channels under `concat`, as in `trm_mixer`; added through `Linear(num_classes, D, bias=False)` under `add`. |
| `position` | `input`, `initial` | `initial`: the learned per-cell position is used only as the initial state (it replaces the fixed random `s0`), as `trm_mixer`'s `z0` is, and is not added to every step's input. |
| `readout_band` | (exists) | `all`: readout over every channel. |

Implementation notes for Codex:

- Extend `_strm_params` with the three new knobs and keep it exact against `count_params()` for
  the tied and untied classes (extend the existing test).
- Pass the knobs through `ModelConfig` and `_build_model` only for the `strm_mixer` family, as the
  existing STRM knobs are.
- With `injection: concat` and `answer_feedback: true`, the token-mix and channel input width is
  `cell_dim + D + num_classes`, exactly `trm_mixer`'s `in_dim` with `latent_dim = D`.
- Under `position: initial` with `rate_profile: none`, the initial state only affects step 1, as
  in `trm_mixer`; this is intended.
- `step_out` stays the hook point.

### 3.2 Arms

All on 9×9 Sudoku with the M38a recipe (4,000 puzzles, 100 epochs, AMP, batch 256, n_givens ∈
{30, 26}, 8 seeds), widths re-solved so each arm is within ±5% of `trm_flat`'s budget as in
`strm_b_sudoku9.yaml` (D = 372 for the default STRM; the new knobs change the count by under
1%, so D should stay 370–372; the runner's budget audit is the check).

| Label | Changes from `strm_norates` |
|---|---|
| `strm_norates` | none (reference) |
| `e2_concat` | `injection: concat` |
| `e2_feedback` | `answer_feedback: true` |
| `e2_pos_initial` | `position: initial` |
| `e2_readout_all` | `readout_band: all` |
| `e2_bridge` | all four flipped (closest STRM-built equivalent of `trm_mixer`) |
| `trm_mixer` | the current default, M38a widths |

Per-step decoding at R' ∈ {1, 2, 4, 8, 16, 32, 64} as in Phase 1.

### 3.3 Readings and decision rules

- For each knob, `Δ(e2_<knob> − strm_norates)`; a negative value means that STRM change was
  helping. The full gap to explain is `Δ(strm_norates − trm_mixer)` ≈ +0.033.
- Closure check: `Δ(e2_bridge − trm_mixer)` should be close to zero. If it is not, the remaining
  differences (the extra RMSNorm on the state input and the readout RMSNorm) carry part of the
  gain; report that rather than forcing the attribution.
- Additivity check: compare the sum of the four single-knob deltas with `Δ(e2_bridge −
  strm_norates)`; a large difference means the components interact.
- **Decision:** a knob whose reversal removes at least half of the +0.033 gain at both clue counts
  (8/0) is named the active component. Then propose to Matt a single opt-in flag on `trm_mixer`
  that applies only that change, and a confirmation run of `trm_mixer` with and without it. Do not
  change the default architecture without his decision.

## 4. E3: carry on the default mixer (priority 3, no code changes)

Config: [`configs/experiments/strm2_c_carry_controls.yaml`](../../configs/experiments/strm2_c_carry_controls.yaml)
(written and validated). `trm_mixer` only, both clue counts, 8 seeds, M38a widths and recipe.

| Label | Training | What it controls |
|---|---|---|
| `trm_carry` | 4 segments of 8 steps, detached state carried | the mechanism |
| `trm_restart` | 4 segments of 8 steps, state reset | same passes and optimizer steps (the M18 control) |
| `trm_unroll32` | one 32-step pass, full gradient, per-step supervision on all 32 readouts | the same trajectory length and number of supervised readouts, without segments |

`trm_unroll32` sets `microbatch_size: 128` (exact gradient accumulation, same effective batch)
so its 32-step activations fit on the 8 GB card. It takes one optimizer step per batch where the
segmented arms take four; that is the price of matching trajectory length and is stated in the
write-up.

Pre-registered readings, at R' = 8 (cell accuracy, primary) and R' = 32 (exact match):

- **E3a, replication:** `Δ(trm_carry − trm_restart)` at 30 clues, 8/0. At 26 clues this repeats
  strm_c and should reproduce +0.042.
- **E3b, beyond trajectory exposure:** `Δ(trm_carry − trm_unroll32)` at both clue counts.

Decision rules:

- E3a holds at both clue counts: narrow CLAUDE.md §11.2 #5 and the M29 entry in §11.4 to "on tasks
  the mixer already solves"; add that on 9×9 Sudoku the carry helps against a compute-matched
  restart.
- E3b holds as well: carry is a training lever for the default mixer on this task; propose to
  Matt making `n_sup: 4` with carry the standard Sudoku recipe for later milestones (M38c on).
- E3b fails (`trm_unroll32` matches carry): the gain is training on long trajectories; record
  that, and prefer whichever is cheaper per GPU-hour as the recipe.

## 5. Commands

On the GPU machine, after `uv sync`, from the repository root, with the E2 code committed before
any run so that recorded SHAs are clean:

```bash
uv run pytest tests/test_strm.py -q

# E1 (priority 1)
uv run python -m looptab.run --config configs/experiments/strm2_a_nested_attribution.yaml

# E2 (priority 2)
uv run python -m looptab.run --config configs/experiments/strm2_b_reformulation.yaml

# E3 (priority 3)
uv run python -m looptab.run --config configs/experiments/strm2_c_carry_controls.yaml

# E3 training cost on one fixed 26-clue fold
uv run python experiments/strm2/time_carry.py
```

The three sweeps used `--resume` on clean commits. This option keys complete seed
checkpoints by revision, PyTorch version, configuration, task parameters and seed.
Use the depth curves for E3 comparisons because the arms have different training depths.

## 6. GPU-hour estimates (RTX 2070)

Observed wall time was about 1 h 16 min for E1, 5 h 59 min for E2 and 7 h 20 min
for the completed E3 groups. The total was about 14 h 35 min, excluding downtime,
the interrupted partial seed and the separate timing check. The table below records
the original estimates.

Scaled from PR 40: Phase 1 took 5 h 17 min for 144 Sudoku trainings with per-step decoding
(about 2.2 minutes each); segmented training costs about four times a single pass.

| Experiment | Trainings | Estimate |
|---|---|---|
| E1 nested attribution | 7 arms × 2 widths × 8 seeds = 112, small models | 1.2 h |
| E1 follow-up (conditional) | 5 × 2 × 8 = 80 at 16,000 rows | 1.2 h |
| E2 reformulation breakdown | 7 × 2 × 8 = 112 | 4 h |
| E3 carry controls | 3 × 2 × 8 = 48, each about 4× a single pass | 3.5 h |
| Total | | about 10 h (8.7 h without the conditional run) |

## 7. Reporting

Add an "STRM follow-ups" section to `results/log/strm.md` with one subsection per experiment,
update the STRM row in `results/LOG.md`, and update CLAUDE.md §11.2 #26 (and #5 and §11.4 if E3
triggers its rule). Report every delta as mean ± sample standard deviation with the paired sign
test, as in PR 40.
