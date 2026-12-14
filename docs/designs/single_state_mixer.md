# Design: a single-state mixer update after Simpler TRM

The implementation and all four original experiment phases are complete. The CUDA pilot selected
`tau_max = 16` before the held-out comparison. The [experiment record](../../results/log/strm.md)
reports all three revised controls from §9. The proposed component decomposition
remains a separate follow-up.
Written 2026-12-11 for item 5 of the December 2026 literature review.
Milestone number: to be assigned when it runs (parallel design threads may claim M39 to M41), so
files here use the prefix `strm_`.

## 1. Summary

Simpler Tiny Recursive Models (STRM; Glass, Zhang and Swoboda, [arXiv 2611.23677](https://arxiv.org/abs/2611.23677))
replaces TRM's two states and nested loops with one state per token and one update rule:

```
s ← (1 − ã) ⊙ s + ã ⊙ f(RMSNorm(s) + x)
```

Each channel `d` of the state has its own fixed update rate `a_d`, log-spaced from 1 (fast) to
`a_min` (slow). During training the rates are jittered per puzzle. The answer is read out only
from the slow channels. On Sudoku-Extreme, at equal parameters and network calls, STRM reports
91.2% against TRM's 77.3% final (88.3% best) accuracy, and its own ablation attributes most of the
gain to the moving-average update: with every rate set to 1 it falls to 55.0%.

This design ports that update into the repository's cross-cell mixer as a new, separately
registered arm, `strm_mixer`, and tests it on 9×9 Sudoku against the M38a recipe and controls.
The question is the repository's usual one: does this change to the update rule help over the
matched controls, across seeds, and which part of it is responsible?

The cost is small. The whole plan is about 9 GPU-hours on the RTX 2070 used for M38, and the
decisive first experiment (Phase 1) is about 3.5 GPU-hours.

## 2. What the current mixer does, and what changes

The current `trm_mixer` (`src/looptab/models/mixer.py`) already has a single latent per cell, not
TRM's two. Each step it concatenates `[x_cell, z, a]`, applies token mixing across cells and a
per-cell channel MLP, normalises the result, and **replaces** `z` with it. The answer `a` is the
readout of `z` and is fed back into the next step. So the repository's mixer is already close to
STRM in structure. The differences are in the update rule:

| Aspect | `trm_mixer` today | `strm_mixer` (proposed) |
|---|---|---|
| State | latent `z` per cell, width `latent_dim`, plus the fed-back answer `a` | state `s` per cell, width `D`; no answer feedback |
| Input injection | concatenated with `z` and `a` every step | embedded to width `D` and added to `RMSNorm(s)` every step |
| Update | full replacement, `z ← norm(f(...))` | per-channel moving average, `s ← (1 − ã) ⊙ s + ã ⊙ cand` |
| Rates | none (equivalent to every rate equal to 1) | log-spaced from 1 to `1/tau_max`, jittered per puzzle in training |
| Readout | all latent channels, shared `Linear(latent, classes)` | slow channels only, `Linear(RMSNorm(s[S]))`, shared across cells |
| Initial state | learned per-cell `z0` (doubles as a position embedding) | one fixed random vector shared by all cells; position enters through the input embedding |
| Body | one token-mix MLP and one channel MLP per step | the same token-mix MLP and channel MLP |

The body is deliberately kept identical to `trm_mixer`, so that the comparison isolates the update
rule rather than a change of block. STRM's own body (two post-norm SwiGLU blocks at width 512) is
not adopted; that would be a second change.

Why this is worth one experiment, given §9.4's warning against an architecture zoo:

- It removes a component (the answer feedback and the answer slot) instead of adding one.
- It targets the measured limit of the M38 track. On 9×9 Sudoku the mixer fits the training set
  perfectly (train accuracy 1.000) and loses on generalisation (test accuracy 0.848 and 0.767 at
  30 and 26 clues). STRM's claim is better generalisation and no late-training collapse.
- It speaks to test-time compute. M38b found the deterministic loop's exact match plateaus by
  R' ≈ 64. STRM reports accuracy that keeps rising with test-time segments (85.1% at 8, 96.7% at
  64). A slow state that integrates over many steps is a plausible reason.
- A per-channel spectrum of rates is a continuous version of the two-timescale (H/L) split that
  §9.3 has refused to build. If slow channels matter on `nested_converge`, that is evidence about
  timescales without building M19 (Phase 4, optional).

## 3. Architecture specification

Per cell `i` (81 cells for 9×9 Sudoku; `cell_dim` = 10, the one-hot of blank or digit; 9 classes):

```
e_i       = W_in x_i + p_i                       # W_in: Linear(cell_dim, D); p_i: learned per-cell position, init N(0, 0.02²)
u         = RMSNorm_in(s) + e                    # (B, n_cells, D)
h         = u + TokenMix(u)                      # TokenMix: Linear(n_cells, token_hidden) → GELU → Linear(token_hidden, n_cells), over the cell axis, as in trm_mixer
cand      = RMSNorm_out(Channel(h))              # Channel: Linear(D, H) → GELU → Linear(H, D), shared across cells
s         ← (1 − ã) ⊙ s + ã ⊙ cand               # per-channel rates, broadcast over batch and cells
logits_i  = W_out RMSNorm_ro(s_i[S]) + b_out     # readout from the slow band S only, shared across cells
```

Rates and readout band:

- `a_d = (1/tau_max)^((d − 1)/(D − 1))` for `d = 1..D`, so `a_1 = 1` and `a_D = 1/tau_max`. Rates
  are a non-trainable fp32 buffer.
- Jitter (training only): one draw per puzzle, `u ~ U[−1, 1]`, `c = J^u`, `ã_d = a_d^c`. At
  evaluation `c = 1`. The paper uses `J = 1.5`. Because the same puzzle keeps the same `c` across
  carried segments in the paper, `c` is stored with the state (see §6.1).
- Slow band `S = {d : a_d ≤ sqrt(1/tau_max)}`, computed from the un-jittered log profile, which is
  the slower half of the channels. `S` is fixed by index so that ablations which change the rate
  profile keep the same readout width.
- Initial state: a fixed random buffer `s0 ~ N(0, 1)` of width `D`, the same for every cell,
  created from a dedicated `torch.Generator` seeded with 0 so that construction does not consume
  the global RNG stream differently from other arms.

Choice of `tau_max`. The paper uses `tau_max = 49` with 21 network calls per segment and up to 16
carried segments. The M38a recipe runs 8 steps and one segment (`n_sup = 1`). A channel with rate
`1/tau` moves a fraction `1 − (1 − 1/tau)^8` of the way in 8 steps: 66% at `tau = 8`, 40% at
`tau = 16`, 15% at `tau = 49`. So `tau_max` must be re-chosen for this step count. The pilot in
Phase 1 picks it from {4, 8, 16, 32} on a validation split (§5.1). The ratio the paper used (about
2.3 times the calls per segment) suggests 16 to 19; the pilot decides.

Width and parameter budget. With the M38a widths (`trm_mixer` at hidden = latent = 370, token
hidden 64, total 325,762 parameters), the `strm_mixer` count at width `D = H` is

```
params(D) = 2D² + 2D  (channel MLP)
          + 11D        (input embedding)
          + 81D        (cell positions)
          + 2D + D/2   (RMSNorm_in, RMSNorm_out, RMSNorm_ro gains)
          + 4.5D + 9   (readout over D/2 slow channels, 9 classes)
          + 10,513     (token mix, 81 → 64 → 81)
```

which meets the `trm_flat` budget (the M38a reference, within ±5%) at `D ≈ 372`. The arm is
therefore almost exactly as wide as `trm_mixer`, and the cost per step is the same, which makes
the comparison compute-matched as well as parameter-matched. The existing `budget_audit` in the
runner checks this per cell; an analytic helper `_strm_params` (§6.1) lets a config writer pick
`D` without building the model.

## 4. Arms, ablations and controls

All arms use the M38a recipe: 4,000 training puzzles, 500 test puzzles, n_givens ∈ {30, 26}, 8
steps, 100 epochs, AdamW at lr 1e-3 and weight decay 1e-4, batch 256, AMP on every arm, budget
reference `trm_flat` within ±5%.

### 4.1 Phase 1 arms

| Label | Arm | What it isolates |
|---|---|---|
| `strm_mixer` | full STRM update | the proposal |
| `strm_norates` | every rate equal to 1 (pure replacement; jitter then has no effect) | the moving average itself, the paper's largest effect (91.2 → 55.0) |
| `strm_single_rate` | one rate for every channel, `a = sqrt(1/tau_max)`; readout band unchanged | the spread of rates against a plain leaky integrator |
| `strm_readout_all` | readout over all `D` channels | reading from the slow band only |
| `strm_nojitter` | `J = 1` | rate jitter, which is also a source of training noise |
| `trm_mixer` | the current default (M38a widths) | the comparison the proposal must beat |
| `untied_mixer_matched` | budget-matched untied mixer, `unroll_untied: true` | §4b tying control, as in M38a |
| `trm_flat` | flat loop | the lean triple (§4 default) |
| `ff_matched` | parameter-matched feedforward | §4a control |

Each `strm_*` ablation changes exactly one knob from `strm_mixer` (§5 invariant 6). Each is
re-solved to the same budget; only `strm_readout_all` changes the parameter count (by 4.5D), which
is well inside the tolerance at the same `D`.

`Δ(strm_mixer − trm_mixer)` is not a single-knob contrast: it bundles additive injection, removal
of the answer feedback, and the moving-average update. The single-knob attribution lives inside
the `strm_*` ladder. In particular, `strm_norates` is the "same signature as STRM, but with the
replacement update of `trm_mixer`" arm, so `Δ(strm_norates − trm_mixer)` measures the
reformulation alone and `Δ(strm_mixer − strm_norates)` measures the moving average alone. Report
both, labelled as such.

### 4.2 Controls added only if Phase 1 is positive

- `untied_strm_matched`: the same block with untied weights per step and the same moving-average
  state, budget-matched by shrinking width as `UntiedMixerStackMatched` does. Needed before any
  claim that the gain is a property of the weight-tied loop rather than of the state update.
- `trm_mixer` with training noise σ = 0.3 (the M38b arm). Jitter injects training stochasticity,
  and M38b found that plain training noise already adds +0.03 test accuracy to the mixer. An STRM
  win that does not exceed this arm may be a regulariser and not the update rule.

### 4.3 Phases

1. **Phase 1 (decisive): the M38a recipe.** Pilot to choose `tau_max`, then all nine arms, 8 seeds,
   both difficulties, with per-step decoding at R' ∈ {1, 2, 4, 6, 8, 12, 16, 32, 64}.
2. **Phase 2: carried segments.** `n_sup = 4`, carry on and off, for `strm_mixer` and `trm_mixer`,
   n_givens = 26 only. M29 found the detached carry inert on the mixer, and M18 found its benefit
   on the flat loop matched by more epochs. STRM's slow channels are a mechanism by which carry
   could matter, because they hold information across segments. `Δ(carry − no carry)` per arm is
   the measurement; the no-carry arm is the compute-matched control from M18. Both STRM arms
   in this phase run with jitter disabled (`rate_jitter: 1.0`). With carry off,
   `train_deep_supervision` resets the state each pass, so a jittered no-carry arm would draw a
   new exponent per pass while the carry arm keeps one, and the delta would mix carry with a change
   in training noise.
3. **Phase 3: test-time compute.** The M38b protocol (deterministic over-unrolling to R' = 512, and
   K = 32 noisy samples at R = 16 with confidence and violation selection) on `strm_mixer` and
   `trm_mixer`, each with and without training noise. One added sampling source specific to STRM:
   **rate-jitter sampling**, drawing `c` per sample at test time instead of adding Gaussian noise,
   which uses the stochasticity the model was trained with.
4. **Phase 4 (optional): `nested_converge`.** The M28b configuration (inner rule 13, outer rule 79,
   block width 8, n_blocks ∈ {3, 4}, 4,000 training rows), `strm_mixer` against `trm_mixer`,
   `untied_mixer_matched` and `ff_matched`. At 4,000 rows the mixer plateaus at exact match 0.79
   and 0.70, and the untied mixer shares that ceiling (M28b). A gain for `strm_mixer` that the
   untied mixer and `ff` do not share would be the first timescale-specific signal on this task.
   It would not by itself satisfy the §9.3 re-gate for building M19, because the data sweep
   already closes the gap; read it as evidence about multi-rate state, not as a mandate for H/L.

## 5. Metrics, statistics and decision rules

### 5.1 Pilot and selection, without touching the test split

The `tau_max` pilot uses different puzzle seeds (`train_sample_seed: 11`, `test_sample_seed: 12`)
so that the chosen value never sees the reported test puzzles. One seed (seed 0), `strm_mixer`
only, `tau_max` ∈ {4, 8, 16, 32}, both difficulties. Choose the `tau_max` with the highest mean
validation accuracy across the two difficulties, and write it into the Phase 1 config before Phase
1 runs. The same pilot reports whether the full STRM arm trains stably under AMP.

### 5.2 Metrics

Primary (pre-registered before Phase 1 runs):

- **H1:** `Δ(strm_mixer − trm_mixer)` in test cell accuracy at R' = 8, at both difficulties.
  Supported if positive at 8/0 seeds (p = .0078) at both. M38a's seed std for the mixer is 0.008,
  so a real effect of +0.02 or more should be clearly visible.
- **H2:** `Δ(strm_mixer − strm_norates)` in test cell accuracy. This is the paper's main
  mechanism; if H1 holds and H2 does not, the gain is the reformulation, not the moving average.

Secondary:

- Whole-grid exact match at R' = 8, and wrong cells per grid.
- Train accuracy and the train-test gap (the generalisation question).
- Per-step decoding: accuracy and exact match at each R' from 1 to 64. Compare the shape with
  M38a, where accuracy rose over all 8 trained steps and exact match kept rising past them.
- The other `strm_*` ladder deltas (rate spread, slow readout, jitter).
- Late-training stability, which is the paper's other claim (TRM fell from 88.3% best to 77.3%
  final). Evaluate test accuracy every 10 epochs on seeds 0 to 3 for `strm_mixer` and `trm_mixer`
  and report the best-minus-final gap. M38a's mixer showed rising train accuracy with slightly
  falling test accuracy over longer training, so this matters here.
- Phase 2: `Δ(carry − no carry)` per arm, test accuracy and exact match.
- Phase 3: deterministic exact-match plateau at R' = 512, and K = 32 confidence-selected exact
  match (the verifier-free number), against the same quantities for `trm_mixer`.
- A mechanistic check for the write-up: a linear probe from the fast half and from the slow half
  of the final state to the solution, and the mean per-band state change per step. It shows
  whether the slow band carries the answer, which the architecture assumes.

Statistics follow §5: 8 seeds, mean ± std, paired two-sided sign test through `delta_report`, with
the near-tie guard. Exact match is near zero at 26 clues for every arm (0.009 for the mixer in
M38a), so exact-match deltas at 26 clues at R' = 8 are expected to be floor-limited; read them at
the over-unrolled R' instead.

### 5.3 Decision rules

- **H1 holds (8/0 at both difficulties):** run the §4.2 controls. If the gain survives both the
  untied STRM control and the noise-trained mixer, propose to Matt that `strm_mixer` replace
  `trm_mixer` as the default recurrent arm for constraint-coupled tasks, and record it in §11.2.
  A change of default is Matt's decision, not this experiment's.
- **H1 holds at one difficulty only, or at 6/2 or 7/1:** report as suggestive and run Phase 3,
  where STRM's claimed advantage (test-time loops) is largest.
- **H1 fails (Δ ≤ 0 or no sign consistency):** record a clean null in `results/log/` and add the
  STRM update to §11.4 (closed levers). Still run Phase 3 only if per-step decoding shows a
  different over-unrolling shape from `trm_mixer`, since that is a separate claim.

## 6. Code changes

All changes are opt-in. No existing arm's construction or forward path changes, so every
committed result stays bit-identical; a test asserts this for `trm_mixer`.

### 6.1 New model: `src/looptab/models/strm.py`

`class STRMMixer(nn.Module)` with constructor arguments:

```
in_features, num_classes, hidden_dim, latent_dim (= D), n_steps, deep_supervision,
out_features, token_hidden=None,
rate_profile: "log" | "single" | "none" = "log",
tau_max: float = 16.0,
rate_jitter: float = 1.5,          # J; 1.0 disables jitter
readout_band: "slow" | "all" = "slow",
```

and the same forward API as `TRMMixer`:
`forward(X, n_steps=None, init_state=None, return_state=False) -> (logits, all_logits[, state])`.
This lets the existing runner, per-step decoding (`n_steps=R'`), and `train_deep_supervision`
(`init_state`, `return_state`) work unchanged.

The state tuple is `(s_aug, a)`, where `s_aug` has shape `(B, n_cells, D + 1)` and the last slot
holds `log c`, the per-puzzle jitter exponent. Storing it in the state means it is detached and
carried across segments by the existing routine with no change there, so a puzzle keeps one `c`
for all its segments, as in the paper. `a` is the last logits, kept only for API compatibility;
the update never reads it.

Implementation notes:

- Draw `u` with `torch.rand(B, device=...)` from the global generator, only when
  `self.training and rate_jitter != 1.0 and init_state is None`. With `rate_jitter = 1.0` the arm
  draws no random numbers.
- Keep the rate buffer and the state in fp32 under AMP; the moving average of a slow channel adds
  increments of about `1/tau_max` of the state and should not be rounded to fp16.
- Expose a `nn.Identity` module named `step_out` applied to `cand`. The M38b noise hooks attach
  after RMSNorm, and `STRMMixer` has three RMSNorm modules, so hooks would fire in the wrong
  places. `step_out` gives the Phase 3 script one stable place per step to inject noise.
- Analytic helper `_strm_params(n_cells, cell_dim, num_classes, D, H, token_hidden, readout_band)`
  matching `count_params()` exactly, tested.

### 6.2 Configuration and registry

- `src/looptab/config.py`, `ModelConfig`: add `rate_profile`, `tau_max`, `rate_jitter`,
  `readout_band` with the defaults above. Other arms ignore them.
- `src/looptab/registry.py`: register `"strm_mixer": STRMMixer`.
- `src/looptab/run.py`, `_build_model`: pass `deep_supervision`, `token_hidden` and the four new
  knobs only when `arm.name == "strm_mixer"`; add `"strm_mixer"` to the arm-name list accepted by
  the `n_sup > 1` branch (it currently allows `trm`, `trm_decoupled`, `trm_mixer`).
- If Phase 1 is positive: `untied_strm_matched` in the same file, following
  `UntiedMixerStackMatched`.

### 6.3 Tests: `tests/test_strm.py`

1. Output shapes match `TRMMixer` for the same task; per-step logits have length `n_steps`.
2. Rate profile: `a_1 = 1`, `a_D = 1/tau_max`, monotone non-increasing; `single` and `none` give
   the specified constants; the slow band is the same index set under all three profiles.
3. `rate_profile="none"` reduces the update to pure replacement (`s == cand` after one step).
4. Evaluation is deterministic: two forwards in eval mode are bit-identical, and draw nothing from
   the global RNG (compare the RNG state before and after).
5. Composition: in eval mode, `n + m` steps equal `n` steps with `return_state` followed by `m`
   steps from that state, bit-identically (the property `train_deep_supervision` relies on).
6. The jitter exponent is carried: in training mode, resuming from a state keeps the same `log c`.
7. `readout_band="slow"`: the readout gradient with respect to the fast channels of `s` is zero.
8. `_strm_params` equals `count_params()` for several shapes.
9. `trm_mixer` construction and its forward output on a fixed input are unchanged (guards §6's
   bit-identity promise).
10. GPU only, skipped on CPU: the arm trains for a few steps under `amp: true` without overflow,
    and under `cuda_graph: true` the loss decreases (the custom-kernel lesson in §11.2 #17 shows a
    graph can train plausibly and still be wrong).

### 6.4 Experiment files

- `configs/experiments/strm_a_pilot.yaml`: the §5.1 pilot (four `strm_mixer` arms differing only
  in `tau_max` and label; validation seeds; seed 0).
- `configs/experiments/strm_b_sudoku9.yaml`: Phase 1, copied from
  `m38a_sudoku9_baseline.yaml` with the five `strm_*` arms added, R' values extended to 64, and the
  deltas listed in §4.1.
- `configs/experiments/strm_c_carry.yaml`: Phase 2 (four arms, n_givens = 26).
- `configs/experiments/strm_d_nested.yaml`: Phase 4, copied from `m28b_nested_converge_mixer.yaml`
  plus `untied_mixer_matched` and the `strm_mixer` arm, widths re-solved to the M28b budget.
- `experiments/m38_ttc/noise_k_select.py`: add `--config` (default the M38a config) and
  `--jitter-sampling` (draw `c` per sample at test time), and attach noise hooks to `step_out`
  when the model has one. Phase 3 then runs from the same script that produced M38b.
- An epoch-curve option for the stability metric: a small `train.eval_every` hook is the cleanest
  route, but to keep the runner untouched it can live in a script that trains with the runner's
  `run_point` and saves checkpoints every 10 epochs.

The ablation arms are `strm_mixer` with one knob changed in YAML, so they need no subclasses.

## 7. Runnable commands

From the repository root on the GPU machine, after `uv sync`:

```bash
# 0. Tests (the GPU-only tests run when CUDA is available)
uv run pytest tests/test_strm.py tests/test_run.py -q

# 1a. Pilot: choose tau_max on validation puzzles (seed 0 only)
uv run python -m looptab.run --config configs/experiments/strm_a_pilot.yaml
#     the recorded pilot selected 16, now locked in the follow-up configs

# 1b. Phase 1: nine arms, two difficulties, 8 seeds, per-step decoding
uv run python -m looptab.run --config configs/experiments/strm_b_sudoku9.yaml --resume

# 2. Original Phase 2 (26 clues, jitter 1.5). The jitter-free rerun is below.
uv run python -m looptab.run --config configs/experiments/strm_c_carry.yaml --resume

# H1 follow-ups. Pair the new controls with Phase 1 STRM at the same clue counts and seeds.
uv run python -m looptab.run --config configs/experiments/strm_e_positive_controls.yaml --resume

# §9. Pair the noise and untied controls with Phase 1 by seed and clue count.
uv run python -m looptab.run --config configs/experiments/strm_f_revised_controls.yaml --resume
# Repeat the STRM carry comparison with rate_jitter set to 1.0 in both arms.
uv run python -m looptab.run --config configs/experiments/strm_g_carry_nojitter.yaml --resume

# 3. Phase 3: test-time compute (seed 0 already used by the pilot; report seeds 1-8)
for g in 30 26; do
  uv run python experiments/m38_ttc/noise_k_select.py \
      --config configs/experiments/strm_b_sudoku9.yaml \
      --n-givens $g --seeds 1 2 3 4 5 6 7 8 \
      --arms trm_mixer strm_mixer \
      --noise-arms trm_mixer strm_mixer --train-sigma 0.3 \
      --eval-sigma 0.4 --sample-R 16 --jitter-sampling \
      --resume \
      --tag strm_ttc_g$g
done

# 4. Phase 4 (optional): nested_converge
uv run python -m looptab.run --config configs/experiments/strm_d_nested.yaml
```

The runner pins `num_threads = 1`, which the 3-D matrix multiplications in the mixer family need
for bit-reproducibility, and writes `{config, metrics, seed, git SHA}` records to `results/`.
Commit the code before running so that the recorded SHA has no `-dirty` suffix (§11.2 #20).
The long sweeps use `--resume` to persist complete seeds. Relaunching with the same revision,
config, and PyTorch version reuses those seed records and prints the original paired summary.

## 8. GPU-hour estimates

Estimates are scaled from M38 on an RTX 2070 (8 GB): M38a, four arms × two difficulties × eight
seeds, took 82 minutes, mostly puzzle generation; M38b, six trained arms with the K-sample
evaluation, took about 3.5 hours. One 100-epoch training of a mixer arm at this width is roughly
1,600 optimizer steps, about a minute including evaluation. `strm_mixer` has the same per-step cost
as `trm_mixer`. A current data-centre or recent consumer GPU should take roughly a third to a half
of these times.

| Phase | Trainings | Estimate (RTX 2070) |
|---|---|---|
| Tests and a smoke run | — | 0.2 h |
| 1a. Pilot | 4 settings × 2 difficulties × 1 seed | 0.3 h (most of it puzzle generation) |
| 1b. Phase 1 | 9 arms × 2 × 8 = 144 | 3.5 h (about 2.5 h training, 1 h generation and per-step evaluation) |
| 2. Carried segments | 4 arms × 1 × 8 = 32, each 4× the steps | 2.0 h |
| 3. Test-time compute | 4 arms × 2 × 8 = 64, plus K-sample evaluation | 2.5 h |
| 4. `nested_converge` (optional) | 4 arms × 2 widths × 8 = 64, small models | 0.5 h |
| Total | | about 9 h; 4 h for the decisive part (tests, pilot, Phase 1) |

If Phase 1 is positive, the §4.2 controls add about 1 hour.

## 9. Interim results and changes to the remaining runs

The following is the interim plan from December 12. See the [final results](../../results/log/strm.md)
for the completed controls and sampling runs.

Reported by Matt on 2026-12-12 from a run of this design on his GPU machine. The numbers below are
as reported; the run record and `results/log/strm.md` are on that machine and have not been
checked here.

| Clues | Δ cell accuracy at R' = 8, `strm_mixer` − `trm_mixer` | Exact match at R' = 64, `strm_mixer` / `trm_mixer` |
|---|---|---|
| 30 | +0.0325 (8/0) | 0.513 / 0.238 |
| 26 | +0.0342 (8/0) | 0.256 / 0.092 |

Read against the pre-registered hypotheses:

- **H1 holds.** The decision rule in §5.3 applies: run the §4.2 controls before any claim.
- **H2 fails.** `strm_norates` keeps nearly all of the gain, so the moving average is not the
  active ingredient at R' = 8. This differs from the paper (91.2 against 55.0). The gain sits in
  the bundled reformulation that `strm_norates` shares with `strm_mixer`: additive input
  injection, no answer feedback, a fixed initial state with positions in the input embedding, and
  a readout over half the channels. The result should not be described as "the STRM update helps".
- **Jitter matters at R' = 64.** `strm_nojitter` loses much of the over-unrolled gain. With every
  rate equal to 1, jitter has no effect, so the over-unrolled gain and the R' = 8 gain may have
  different causes. Check whether `strm_norates` also reaches the high R' = 64 exact match; the
  Phase 1 per-step records already contain this.
- **The STRM numbers match M38b's noise-trained mixer.** In M38b, `trm_mixer` trained with noise
  σ = 0.3 gained +0.03 cell accuracy at R' = 8 and reached exact match 0.521 (30 clues) and 0.278
  (26 clues) at R' = 64. STRM's +0.033, 0.513 and 0.256 are almost the same. The `trm_mixer`
  baseline at R' = 64 also reproduces M38b (0.238 against 0.228), so the runs are comparable.
  This is a cross-run comparison, but it makes the noise-trained mixer the decisive control for
  the over-unrolling claim.

Changes to the remaining runs:

1. **Noise-trained `trm_mixer` control: run it first**, on the same seeds as Phase 1, with
   per-step decoding to R' = 64. If it matches `strm_mixer` at R' = 64, the over-unrolling gain is
   training stochasticity, which STRM supplies through jitter, and not the update rule.
2. **Untied control: build it with the `rate_profile` knob** and run it at `rate_profile: none`
   as well as `log`. Since the averaging does not carry the R' = 8 gain, the tying question
   applies to the reformulated body, and the `none` version answers it more cheaply.
3. **Carry ablation: check whether the three finished STRM seeds ran with jitter on.** If they
   did, the STRM carry delta is confounded (above, Phase 2) and the STRM pair must be re-run with
   `rate_jitter: 1.0`; the `trm_mixer` pair is unaffected and can resume at seed 3. On three
   seeds carry helps both arms by similar amounts (+0.034 and +0.038), so there is no sign yet
   that carry helps STRM more. A carry gain for `trm_mixer` on Sudoku would be new: M29 found the
   carry inert on the mixer, but on `converge` and `nested_converge`, where the mixer had no
   headroom.
4. **Sampling runs: unchanged**, with the noise-trained `trm_mixer` included as in §7.
5. **New follow-up, proposed, not yet scheduled: decompose the reformulation.** Starting from
   `strm_norates`, one knob each: add the answer feedback back; switch additive injection to
   concatenation; read out from all channels. About 1.5 GPU-hours on the RTX 2070 at both
   difficulties and 8 seeds. This names the component that carries the R' = 8 gain.

## 10. Risks and what is deliberately not ported

- **Step count.** STRM uses 21 calls per segment and 16 segments, with gradients through only the
  last 7 calls. This design keeps the M38a 8-step, full-gradient recipe so that the comparison with
  the existing baseline is clean. A null here is therefore a null for STRM's update at the
  repository's recipe, not a failure to reproduce the paper. Phase 2 moves part of the way towards
  the paper's regime.
- **Not ported:** the SwiGLU post-norm body, stable-max cross-entropy, ACT halting with
  exploration, 16 register tokens, the paper's learning-rate schedule and weight decay of 0.7, and
  its data augmentation (1,000 copies per puzzle). Each would be a separate knob.
- **Answer feedback.** Removing it is part of the STRM signature, and the repository has never
  ablated it on the mixer. If `strm_norates` is clearly worse than `trm_mixer`, the answer feedback
  was doing work, and a follow-up should add it back to `strm_mixer` as one knob.
- **Jitter and RNG.** Jitter draws from the global RNG in training, which shifts the random stream
  relative to arms that draw nothing. This is the same situation as M38b's training noise and does
  not affect paired comparisons across seeds.
- **AMP.** Slow channels change by small increments; the state is kept in fp32 (§6.1), and the
  pilot checks for overflow and stability before Phase 1.

## 11. Sources

- Glass, Zhang, Swoboda. Simpler Tiny Recursive Models. [arXiv 2611.23677](https://arxiv.org/abs/2611.23677),
  November 2026. Update rule, rate profile, jitter, slow readout, and the Table 5 ablations
  (Sudoku: reference 91.2; all rates 1: 55.0; single rate 1/7: 81.9; readout from all channels:
  86.9; no jitter: 90.7; a_min = 1/13: 87.1) are taken from the HTML version.
- Repository evidence: `results/log/m38.md` (M38a baseline, M38b test-time compute),
  `results/log/m28.md` (M28b nested ceiling), `results/log/m29.md` (deep-supervision carry on the
  mixer), `src/looptab/models/mixer.py` (current update).
