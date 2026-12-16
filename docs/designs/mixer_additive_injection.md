# Design: additive input injection in the default mixer

Both sweeps completed on the RTX 2070 on 2026-12-16. See the
[paired results and decision](../../results/log/strm.md#additive-injection).
The Sudoku criterion passed. The nested comparison missed 8/0 at width 32,
so the default and the recommendations for new runs are unchanged.
A [separate width-32 replication](../../results/log/strm.md#width-32-replication)
then confirmed the gain on 24 fresh seeds. Its fixed seed list and primary test
are in [the replication config](../../configs/experiments/inj_c_nested32_replication.yaml).
The original plan below follows the [STRM follow-ups](strm_followups.md)
and [PR #44 results](../../results/log/strm.md#strm-follow-ups) (CLAUDE.md §11.2 #26).

## 1. Why this experiment

PR #44 E2 broke STRM's eight-step Sudoku advantage over `trm_mixer` (+0.033 cell accuracy, 8/0 at
both clue counts) into its four differences. One difference met the pre-registered threshold:
STRM adds the projected puzzle cells to its state (`norm(state) + E(x)`), while `trm_mixer`
concatenates the raw cells to its latent (`cat[x_cell, z, a]`). Switching STRM to concatenation
cost 0.031 and 0.035 accuracy (0/8 at each clue count). Adding the position at every step also
helped STRM on every seed, but its 30-clue effect was below half the gap.

That is a contrast inside STRM. It does not yet show that the same change helps the default mixer,
because STRM also differs in its update (replacement of a normalised state) and has no answer
feedback. PR #44 E1 also found that replacement STRM beats `trm_mixer` on `nested_converge`
(+0.066 and +0.070 whole-row exact match, 8/0), and left the component unresolved.

The question here is narrow: **does additive injection, added to `trm_mixer` with everything else
unchanged, give the gain STRM showed, on Sudoku and on `nested_converge`?**

## 2. Code changes (for Codex)

### 2.1 New `TRMMixer` knobs

Both default to the current behaviour, so every committed `trm_mixer` result stays bit-identical.

| Knob | Values (default first) | Behaviour of the non-default value |
|---|---|---|
| `injection` | `concat`, `add` | `add`: build `input_embed = nn.Linear(cell_dim, latent_dim)`. Compute `e = input_embed(x_cells)` once per forward call. Each step's per-cell input is `cat[z + e, a]`, so `in_dim = latent_dim + num_classes` and the channel MLP's first layer is `Linear(latent_dim + num_classes, hidden_dim)`. |
| `step_position` | `false`, `true` | Requires `injection: add`. Use `e = input_embed(x_cells) + z0`, so the existing per-cell `z0` is also added at every step. No new parameters. |

Notes:

- Keep everything else as it is: `z0` remains the initial latent, the answer logits `a` are still
  fed back, `self.norm` (RMSNorm) still follows the channel MLP, and the readout is unchanged.
- `z` is already the output of `self.norm` after the first step; at step 1 it is `z0`. Do not add
  an extra norm before the sum. This keeps the change to one axis.
- Create `input_embed` at the end of `__init__`, after every existing module, so the default
  construction order is untouched.
- Parameter count under `add`: the channel's first layer loses `cell_dim * hidden_dim` and
  `input_embed` adds `(cell_dim + 1) * latent_dim`. With `hidden_dim == latent_dim` the arm is
  `latent_dim` parameters larger (+370 on Sudoku, about 0.1%). Make `count_params()` and any
  analytic count used by the runner agree.
- With `init_state` (the detached carry), `e` is recomputed from `X` on each call. That is correct.
- Raise a clear `ValueError` for `injection: add` together with `state_bottleneck != "none"` or
  `use_fused_kernel=True` (the fused kernel assumes the concatenated layout), and for
  `step_position: true` without `injection: add`.
- `disable_token_mix`, `shared_readout=False` and `distinct_cell_weights=True` derive their widths
  from `in_dim` and should work unchanged; one shape test each is enough.
- The untied mixer stacks are out of scope. `untied_mixer_matched` stays concatenated and is the
  section 4 control.
- The training-noise hook (`step_noise_sigma`) attaches to `model.norm` and needs no change.

### 2.2 Config plumbing

`ModelConfig` already has an `injection` field for STRM whose default is `add`, so it cannot be
reused for `trm_mixer` without changing that arm's default. Add two new fields:

```python
mixer_injection: Literal["concat", "add"] = "concat"
mixer_step_position: bool = False
```

In `_build_model`, pass them as `injection=` and `step_position=` only when they differ from the
defaults, and only for `trm_mixer` (raise for any other arm name). This mirrors how
`state_bottleneck` is passed.

**Important:** `ModelConfig` ignores unknown keys. The two configs below already validate, but
until these fields exist they would silently run every `trm_add*` arm as the default mixer. Add a
test that loads `inj_a_sudoku.yaml`, builds each arm for the 30-clue task, and checks that
`trm_add` and `trm_add_pos` have exactly `latent_dim` more parameters than `trm_mixer`.

### 2.3 Tests (`tests/test_mixer.py` or a new `tests/test_mixer_injection.py`)

1. Default bit-identity: with a fixed seed, `TRMMixer(...)` and `TRMMixer(..., injection="concat",
   step_position=False)` have identical `state_dict` keys, values and forward outputs, and both
   match the class as it was before this change (compare against a stored output hash from the
   current `main`).
2. `add` shapes and parameter count for the Sudoku and nested shapes, against `count_params()`.
3. `step_position` adds exactly `z0`: with `input_embed` zeroed, the step input under
   `step_position=True` equals the step input with `e = z0`.
4. The three `ValueError` cases above.
5. Detached carry works under `add` (`return_state` then `init_state` round trip).
6. The config test from 2.2.

Run `uv run pytest tests/ -q` before the sweeps.

## 3. Experiment I1: Sudoku (priority 1)

Config: [`configs/experiments/inj_a_sudoku.yaml`](../../configs/experiments/inj_a_sudoku.yaml).
Task, widths, recipe and seeds are those of `m38a_sudoku9_baseline.yaml` and
`strm2_b_reformulation.yaml`: 9×9, 30 and 26 clues, 4,000 training puzzles, 100 epochs, AMP,
8 seeds, budget reference `trm_mixer` within ±5%.

| Label | Arm | Role |
|---|---|---|
| `trm_mixer` | default | reference; should reproduce M38a and E2 per seed |
| `trm_add` | `mixer_injection: add` | the single-knob test |
| `trm_add_pos` | add, `mixer_step_position: true` | the second E2 component, on top |
| `trm_training_noise` | default, `step_noise_sigma: 0.3` | reproduces `strm_e`; the 64-step reference |
| `trm_add_noise` | add, `step_noise_sigma: 0.3` | does the change stack with noise? |
| `strm_norates` | replacement STRM | the PR #44 anchor; reproduces E2 |
| `untied_mixer_matched` | untied mixer | section 4 tying control |

Depth curves at R ∈ {1, 2, 4, 8, 16, 32, 64}.

Pre-registered readings. "Holds" means 8/0 at both clue counts (paired sign test p = .0078).

- **I1a, additive injection:** `Δ(trm_add − trm_mixer)` in eight-step cell accuracy holds **and**
  its mean is at least +0.016 at both clue counts (half of the STRM gap).
- **I1b, per-step position:** `Δ(trm_add_pos − trm_add)` in eight-step cell accuracy holds.
- **I1c, long runs:** `Δ(trm_add_noise − trm_training_noise)` in 64-step whole-grid exact match.
  Report it either way; a 0/8 result at either clue count counts as harm.
- **I1d, gap closed (non-inferiority):** `Δ(trm_add − strm_norates)` in eight-step cell accuracy,
  with a margin of 0.016 (half the STRM gap). At each clue count, compute the one-sided 95% lower
  confidence bound of the paired mean difference (t distribution, 7 degrees of freedom). The gap
  counts as closed only if that bound is above −0.016 at both clue counts. If the difference is
  0/8 at either clue count, the gap is not closed. Anything else is inconclusive, not recovery.

Report cell accuracy and exact match at 8, 16, 32 and 64 steps for every arm.

## 4. Experiment I2: nested convergence (priority 2)

Config: [`configs/experiments/inj_b_nested.yaml`](../../configs/experiments/inj_b_nested.yaml).
Same task, widths, recipe and seeds as `strm2_a_nested_attribution.yaml`. Arms: `trm_mixer`,
`trm_add`, `trm_add_pos`, `strm_norates` and `untied_mixer_matched`. The primary metric is
whole-row exact match at the trained depth.

- **I2a:** `Δ(trm_add − trm_mixer)` holds at both widths.
- **I2b:** `Δ(trm_add_pos − trm_add)` holds at both widths.
- **I2c:** `Δ(trm_add − strm_norates)` in exact match, judged as I1d with a margin of 0.033 (half
  of the E1 gap of about 0.066): closed if the one-sided 95% lower bound is above −0.033 at both
  widths, not closed if 0/8 at either width, otherwise inconclusive.

## 5. Decision rules

| Outcome | Reading | Action |
|---|---|---|
| I1a and I2a hold, and I1c is not harm | additive injection is a better mixer input on both tasks | recommend `mixer_injection: add` for new mixer experiments in CLAUDE.md §4 and §10; keep the code default `concat` so past results stay reproducible |
| I1a holds, I2a fails | Sudoku-specific | record in §11.2 #26; no recommendation |
| I1a fails and I1d is not closed | the E2 effect depends on STRM's replacement update | record; the E2 attribution is STRM-internal only |
| I1a holds but I1c is harm | trade-off between eight-step accuracy and long-run exact match | record both; no recommendation |
| I1b holds as well as I1a | per-step position adds to injection | recommend both knobs together under the first row's conditions |
| 6/2-type or mixed results | suggestive only | report; no recommendation |

If the first row applies, also rerun the M38b K-sample headline with the recommended arm as a
low-priority follow-up (not part of this PR).

## 6. Commands

```bash
uv run pytest tests/ -q

# I1 (priority 1)
uv run python -m looptab.run --config configs/experiments/inj_a_sudoku.yaml --resume

# I2 (priority 2)
uv run python -m looptab.run --config configs/experiments/inj_b_nested.yaml --resume

# Rebuild paired tables and one-sided bounds from the local run records
uv run python experiments/injection/summarize.py results/inj_a_sudoku_20261216T175822.json results/inj_b_nested_20261216T184641.json
```

Run both on a clean commit so the run records carry a clean SHA, and use `--resume` if a run is
interrupted, as in PR #44.

## 7. GPU-hour estimates (RTX 2070)

The measured wall times were 4 h 28 min for I1 and 48 min for I2, about
5 h 15 min combined. The original estimates follow.

Scaled from PR #44, where E2 (7 Sudoku arms × 2 clue counts × 8 seeds, depth curves to 64) took
about 6 hours and E1 (7 nested arms × 2 widths × 8 seeds) took about 1 h 16 min.

| Experiment | Trainings | Estimate |
|---|---|---|
| I1 Sudoku | 7 × 2 × 8 = 112 | 6 h |
| I2 nested | 5 × 2 × 8 = 80 | 1 h |
| Total | | about 7 h |

## 8. Reporting

Add an "Additive injection" section to `results/log/strm.md` (it continues that line of work),
update the STRM row in `results/LOG.md`, and update CLAUDE.md §11.2 #26. If the first decision row
applies, also add the recommendation to §4 and §10. Report every delta as mean ± sample standard
deviation with the paired sign test, and confirm the reproduced arms match their earlier runs per
seed, as in PR #44.
