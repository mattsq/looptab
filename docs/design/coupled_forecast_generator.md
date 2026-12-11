# Design: a synthetic coupled-forecasting generator for the channel-count question

Status: design only. Nothing here has been built or run. The runs are meant for the RTX 2070
GPU machine. The milestone number is left open because several design threads are being written
in parallel; assign the next free number (M39 or later) when the work lands.

Source of the idea: item 4 of the December 2026 literature review
(https://claude.ai/artifact/4Pi3wbzuEPX7vRYu84sZyC), which proposes a synthetic generator in the
style of "When Time Series Foundation Models Fail Under Cross-Channel Dependence" (November 2026),
plus a channel-permutation check after CPiRi (ICLR 2026).

---

## 1. The question, and why the real datasets cannot answer it

M31 to M33 found that on real forecasting with 7 to 21 channels (`etth1`, `weather`, and later
`etth2`, `ettm1`, `ettm2`), the mixer's cross-channel token-mixing step does not help and is often
harmful. The win over the feedforward control comes from channel independence and the shared
readout (CLAUDE.md §11.2 #13 and #14). M34 then ran `electricity` (321 channels) and `traffic`
(862 channels) and found the opposite sign: mixing helped, 4 of 4 seeds on both.

The question this milestone answers is:

> **Does the benefit of cross-channel mixing depend on the number of channels, once everything
> else is held fixed? And if so, through which kind of coupling?**

Four review passes of M34 (see `results/log/m34.md`) established that the real-data experiments
cannot isolate channel count. Every comparison changed several things at once:

1. **Dataset identity.** Comparing `etth2` with `electricity` changes the domain, the sampling
   frequency and the correlation structure as well as the channel count.
2. **Channel composition.** The within-dataset subsampling probe drew each channel subset
   independently, so the 7-channel set was not a subset of the 64-channel set (only 3 of 7
   channels overlapped).
3. **Model capacity.** Budget-matching to `trm_flat` made the mixer's width grow about 100 times
   with channel count (hidden width 224 at 7 channels, 1,760 at 862 channels).
4. **Training recipe and mechanics.** The high-channel runs used 15 epochs, mixed precision and
   gradient accumulation; the low-channel runs used 25 epochs in full precision.
5. **Which test data was seen.** Seeds 0 to 3 select the first four of ten chronological test
   blocks, not a random sample.
6. **Too few seeds.** Four or five seeds cannot reach significance in a two-sided sign test.

A synthetic generator removes all six. The function is known, channel subsets can be exactly
nested, the coupling can be switched on and off independently of channel count, rows are
independent draws (so seeds are independent), and the training recipe and model width can be
held fixed across every channel count.

## 2. Design principles

- **One knob per comparison** (§5.6). Channel count M is swept with coupling type, coupling
  strength, model width, training recipe and data size held fixed. Coupling strength is swept
  with M held fixed.
- **Nested channels.** The system at M channels is exactly the first M channels of the system at
  any larger M: the same parameters and the same row values, byte for byte. Growing M only adds
  channels.
- **Closed subsystems.** No channel at a small M depends on a channel that is only present at a
  larger M. Otherwise small M would mean "more hidden drivers", which is a different confound.
- **Fixed per-channel statistics.** Every channel has unit variance and the same mix of own
  signal, coupled signal and noise at every M. The mean squared error (MSE) averaged over channels
  is therefore on the same scale at every M and in every regime.
- **Two coupling mechanisms with opposite predictions,** so that the experiment can say *why*
  mixing helps, not only *whether* it does (Section 3.3).
- **A linear-Gaussian generator by default,** so that closed-form linear predictors give a
  reference for how much cross-channel information exists in each cell (Section 5.3).

## 3. The generator

### 3.1 Components

Each channel i observes the sum of three parts plus noise:

```
x_i(t) = sqrt(1 - s_ll - s_f) * u_i(t)        own signal
       + sqrt(s_ll)           * v_i^ll(t)     lead-lag coupling inside a cluster
       + sqrt(s_f)            * v_i^f(t)      shared latent factors
       + sigma_obs            * e_i(t)        observation noise, e ~ N(0, 1)
```

with `s_ll >= 0`, `s_f >= 0` and `s_ll + s_f <= 1`. Every one of `u_i`, `v_i^ll` and `v_i^f` has
unit stationary variance by construction, so the coupling shares are exact variance fractions of
the noise-free signal.

**Own signal `u_i`.** A stationary damped oscillator, written as an AR(2) process:

```
u_i(t) = 2 r_i cos(w_i) u_i(t-1) - r_i^2 u_i(t-2) + c_i * eta_i(t),   eta ~ N(0, 1)
```

with damping `r_i ~ U[0.90, 0.98]` and period `2 pi / w_i ~ U[6, 48]` steps. The innovation
scale `c_i` is set from the closed-form AR(2) variance so that `Var(u_i) = 1`. For
`phi1 = 2 r cos w` and `phi2 = -r^2`:

```
gamma0 = (1 - phi2) / ((1 + phi2) * ((1 - phi2)^2 - phi1^2))     # variance for unit innovations
c_i    = 1 / sqrt(gamma0)
```

The first two values are drawn from the exact stationary distribution (variance `gamma0`, lag-1
covariance `phi1 * gamma0 / (1 - phi2)`, after scaling), so no burn-in is needed and every row is
an exact draw from the stationary process. This part gives each channel its own forecastable
signal, which is what a channel-independent model can learn. It mirrors the real datasets, where
channel-independent models do well.

**Lead-lag coupling `v_i^ll` (local, sparse, fixed in-degree).** Channels are grouped into
consecutive clusters of `cluster_size = 8`. Each channel i has `in_degree = 2` parents j, drawn
from the other channels of its own cluster, each with a delay `d_ij ~ U{1, ..., max_delay}` and a
weight `w_ij` with random sign:

```
v_i^ll(t) = sum_j w_ij * u_j(t - d_ij),     with sum_j w_ij^2 = 1
```

Because the parents' own signals are independent unit-variance processes, `Var(v_i^ll) = 1`
exactly. There is no feedback, so the system stays stationary at any strength. The future of
`v_i^ll` up to `d_ij` steps ahead is already present in the parent's lookback window, which is the
textbook case where a channel-dependent model should win and a channel-independent model cannot.
With `max_delay = 48` and horizon 24, part of the coupled signal is visible in the lookback for
every horizon step and part is not, so the task is neither trivial nor hopeless.

**Shared latent factors `v_i^f` (global, dense).** `n_factors = 2` latent processes `f_k(t)`,
each an AR(2) oscillator from the same family as `u_i`, unobserved. Each channel has a loading
vector `lambda_i ~ N(0, I)`, normalised to unit length:

```
v_i^f(t) = lambda_i . f(t) / ||lambda_i||
```

so `Var(v_i^f) = 1`. Every channel is a noisy witness of the same two hidden signals. With more
channels, an estimate of the factors pooled across channels becomes less noisy.

### 3.2 Nesting and seed discipline

- **`task_seed` fixes the function**: every channel's `r_i`, `w_i`, loading `lambda_i`, parents,
  delays and weights, and the factors' parameters. Channel i's parameters are drawn from its own
  generator, `np.random.default_rng([task_seed, i])`, so they do not depend on M. Parents are
  always inside the channel's own cluster, and M is required to be a multiple of `cluster_size`,
  so every prefix of whole clusters is a closed subsystem.
- **`sample_seed` fixes the rows**: channel i's noise streams come from
  `np.random.default_rng([sample_seed, i])`, and the factor noise from
  `np.random.default_rng([sample_seed, 2**31 - 1])` (a slot no channel index can reach). The rows
  for M channels are therefore byte-identical to the first M channels of the rows for any larger
  M. A test asserts this.
- **Each row is an independent trajectory window** of length `lookback + horizon`, simulated from
  the exact stationary start with `max_delay` extra steps of history for the lead-lag delays.
  Rows are independent, so the runner's ordinary synthetic seed handling applies: each outer seed
  gets a fresh function (`task_seed + seed`) and fresh rows, and the per-seed deltas are
  independent. The forecasting tasks' chronological-block caveat (nested training sets, indicative
  p-values) does not apply here.
- **Train and test share `task_seed`** and differ in `sample_seed`, per §3.
- **No standardisation is needed.** Every channel has variance `1 + sigma_obs^2` by construction.
  Skipping per-split standardisation also removes a source of train and test drift.

### 3.3 What each mechanism predicts

| Mechanism | What more channels give a channel-dependent model | Prediction for Δ(mixer − nomix) MSE as M grows |
|---|---|---|
| None (`s_ll = s_f = 0`) | Nothing. Channels are independent. | Zero or positive at every M (the cost of mixing). If it grows positive with M, the dense token-mixing layer is overfitting to noise. |
| Lead-lag inside clusters | Nothing per channel. Each channel still has exactly 2 informative parents, but they must be found among M − 1 candidates. | Negative at small M. Flat or shrinking toward zero as M grows if the dense token-mixing layer finds sparse parents harder to locate among more channels. |
| Shared factors | More witnesses of the same hidden signal, so a better pooled estimate. | Negative, and more negative as M grows (the pooling story). |

The real-data result (mixing helpful at 321 and 862 channels, harmful at 7 to 21) is what the
shared-factor mechanism predicts and the opposite of what the lead-lag mechanism predicts. If the
factor regime reproduces the real-data pattern and the lead-lag regime does not, that is direct
evidence for a pooling explanation of M34. If neither regime shows a growing benefit at fixed
width and recipe, the M34 reversal is more likely a recipe, capacity or dataset artefact.

### 3.4 Reference implementation sketch

This follows the §3 style: the code is the specification. The real generator goes in
`src/looptab/data/generators.py` and must match these semantics.

```python
def _ar2_params(rng):
    r = rng.uniform(0.90, 0.98)
    period = rng.uniform(6.0, 48.0)
    phi1, phi2 = 2 * r * np.cos(2 * np.pi / period), -r * r
    gamma0 = (1 - phi2) / ((1 + phi2) * ((1 - phi2) ** 2 - phi1**2))
    gamma1 = phi1 * gamma0 / (1 - phi2)
    return phi1, phi2, gamma0, gamma1


def _simulate_ar2(n, T, params, rng):
    """(n, T) unit-variance stationary AR(2) paths, exact stationary start, no burn-in."""
    phi1, phi2, g0, g1 = params
    cov = np.array([[g0, g1], [g1, g0]])
    u = np.empty((n, T))
    u[:, :2] = rng.multivariate_normal(np.zeros(2), cov, size=n)
    eta = rng.standard_normal((n, T))
    for t in range(2, T):
        u[:, t] = phi1 * u[:, t - 1] + phi2 * u[:, t - 2] + eta[:, t]
    return u / np.sqrt(g0)  # unit variance


def make_coupled_forecast(n, n_channels, task_seed, sample_seed, lookback=48, horizon=24,
                          s_leadlag=0.0, s_factor=0.0, cluster_size=8, in_degree=2,
                          max_delay=48, n_factors=2, obs_noise=0.3):
    M = n_channels
    assert M % cluster_size == 0 and s_leadlag + s_factor <= 1.0
    W = lookback + horizon                    # one row = one window
    T = W + max_delay                         # extra history for the delays
    fn = [np.random.default_rng([task_seed, i]) for i in range(M)]
    own = [_ar2_params(g) for g in fn]        # per channel, independent of M
    # Parents: in_degree others from the same cluster, delays, unit-norm signed weights.
    parents, delays, weights = [], [], []
    for i, g in enumerate(fn):
        c0 = (i // cluster_size) * cluster_size
        others = [j for j in range(c0, c0 + cluster_size) if j != i]
        p = g.choice(others, size=in_degree, replace=False)
        w = g.standard_normal(in_degree)
        parents.append(p); delays.append(g.integers(1, max_delay + 1, size=in_degree))
        weights.append(w / np.linalg.norm(w))
    loadings = np.stack([g.standard_normal(n_factors) for g in fn])
    loadings /= np.linalg.norm(loadings, axis=1, keepdims=True)
    fac_rng = np.random.default_rng([task_seed, 2**31 - 1])
    fac_params = [_ar2_params(fac_rng) for _ in range(n_factors)]

    rows = [np.random.default_rng([sample_seed, i]) for i in range(M)]
    u = np.stack([_simulate_ar2(n, T, own[i], rows[i]) for i in range(M)], axis=1)  # (n, M, T)
    frng = np.random.default_rng([sample_seed, 2**31 - 1])
    f = np.stack([_simulate_ar2(n, T, p, frng) for p in fac_params], axis=1)        # (n, K, T)

    t = np.arange(max_delay, T)                                   # the W kept time steps
    v_ll = np.zeros((n, M, W))
    for i in range(M):
        for j, d, w in zip(parents[i], delays[i], weights[i]):
            v_ll[:, i] += w * u[:, j, t - d]
    v_f = np.einsum("mk,nkt->nmt", loadings, f[:, :, t])
    noise = np.stack([rows[i].standard_normal((n, W)) for i in range(M)], axis=1)
    x = (np.sqrt(1 - s_leadlag - s_factor) * u[:, :, t]
         + np.sqrt(s_leadlag) * v_ll + np.sqrt(s_factor) * v_f + obs_noise * noise)
    X = x[:, :, :lookback].reshape(n, M * lookback)               # cell i = channel i's history
    y = x[:, :, lookback:]                                        # (n, M, horizon)
    return X.astype(np.float32), y.astype(np.float32)
```

Sanity check already done on the sketch (numpy only, 2,000 rows, `s_leadlag = s_factor = 0.25`): the 16-channel rows equal the first 16 channels of the 64-channel rows byte for byte; per-channel variance is 1.07 to 1.12 against the designed 1.09; and with no coupling the largest cross-channel correlation is 0.065, consistent with sampling noise at that row count.

Note on byte-identical nesting: the noise for channel i must be drawn from `rows[i]` in a fixed
order (AR(2) start, innovations, then observation noise) that does not depend on M. The sketch
does this; the implementation must keep it, and the nesting test in Section 6 guards it.

## 4. Models and arms

### 4.1 Fixed width across channel count

The M34 capacity confound came from budget-matching every arm to `trm_flat`, whose input layer
grows with M times the lookback. Here the two decisive arms are held at **one fixed width at
every M**:

| Arm | Role | Width |
|---|---|---|
| `trm_mixer` | Cross-channel token mixing on (the treatment) | hidden 256, latent 256, token_hidden 8, n_steps 8, RMSNorm, deep supervision |
| `trm_mixer_nomix` | Same model with token mixing removed (channel-independent) | identical |
| `ff_matched` | §4a anchor: param-matched shallow joint MLP | budget-matched to `trm_mixer` at each M (see 4.3) |
| `persistence` | Naive floor (already computed by the runner) | none |
| `own_ref`, `struct_ll`, `struct_f`, `ridge_cd` | Linear references (Section 5.3) | none |

In `TRMMixer` the channel MLP and the readout are shared across cells, so their size does not
depend on M. Only two parameter groups grow with M: the per-cell initial latent `z0`
(`M * latent_dim`, present in both arms) and the token-mixing layer (`2 * M * token_hidden + M +
token_hidden`, present only in `trm_mixer`). Per-cell compute and the per-cell capacity of the
shared MLPs are therefore identical at every M, and the two decisive arms differ only by the
token-mixing layer.

Approximate parameter counts at lookback 48, horizon 24, width 256, computed by hand from the
`TRMMixer` constructor (the per-cell input is
48 + 256 + 24 = 328 wide):

| M | shared MLPs and readout | z0 | token mix (mixer only) | `trm_mixer` total | mixer / nomix |
|---|---|---|---|---|---|
| 8 | about 156k | 2k | 0.1k | about 159k | 1.001 |
| 32 | about 156k | 8k | 0.6k | about 165k | 1.003 |
| 128 | about 156k | 33k | 2.2k | about 191k | 1.012 |
| 512 | about 156k | 131k | 8.7k | about 296k | 1.030 |
| 1024 | about 156k | 262k | 17.4k | about 436k | 1.041 |

So mixer and nomix stay within the repository's 5% budget tolerance at every M, with the mixer
slightly larger. Set `budget_reference: trm_mixer` and `budget_tol: 0.05` so the runner audits
this.

### 4.2 Why `trm_flat` and the other M32 arms are not in the main grid

- `trm_flat` and the unshared-readout arms have an input or readout that scales with M times the
  lookback or horizon, so holding them at a fixed width is impossible without changing their
  capacity per channel. They were also the source of the M34 width confound. They answer a
  different question (what makes `nomix` beat `ff`), which M32 and M33 already settled.
- The untied mixer is not needed: the question is mixing versus no mixing, not tying.
  M24e and M30 already established that the forecasting mixer's effect is architecture rather than
  recurrence.
- Keeping two decisive arms plus one anchor keeps the grid affordable at ten seeds.

### 4.3 The §4a anchor

`ff_matched` is budget-matched to `trm_mixer` at each M, as the control contract requires. Its
input layer has `M * 48` inputs, so at M = 512 a matched MLP is only about 8 units wide. That
width starvation is expected and is the same pathology M32 (e) documented. The anchor is reported,
but the headline is the mixer versus nomix contrast, and the analysis should not read the
`ff_matched` trend across M as an architecture result. The widths per M come from the budget probe
script in Section 7.

**Exception at M = 1024 (Phase B).** `FFMatched` has `in * w + w + w * w + w + w * out + out`
parameters. At M = 1024 (49,152 inputs, 24,576 outputs) widths 5 and 6 give 393,251 and 466,992
parameters against the mixer's 436,000, which is 9.8% under and 7.1% over. No integer width is
within the 5% tolerance. At M = 512 (width 8, 3.7% over) and below, the tolerance holds. For
Phase B only, `ff_matched` is run at the closer width (6), its measured budget ratio is recorded in
the log, and it is left out of that phase's budget audit (the Phase B configs list it under the
existing `budget_ceiling` key, which exempts an arm from the check). This is acceptable because the anchor is already width-starved there and
is not used for the trend across M. The mixer and nomix pair stays inside the tolerance at
M = 1024 (ratio 1.041).

### 4.4 Held training recipe

Every arm, every M, every regime uses the same recipe:

```yaml
train:
  epochs: 30
  lr: 1e-3
  weight_decay: 1e-4
  batch_size: 128
  microbatch_size: 64     # applied everywhere, not only where memory needs it
  device: cuda
  amp: false              # full precision everywhere: avoids the fp16 near-tie issue M35 saw
  cuda_graph: false
  speed: manual
```

Gradient accumulation with `microbatch_size: 64` is mathematically the same effective batch of
128. It is set at every M, including the small ones that do not need it, so that the optimisation
mechanics are literally identical across the sweep (the M34 confound 4). Full precision avoids
the per-cell precision differences and near-tie flips documented in §11.3.

Data size: `n_train: 6000`, `n_test: 2000` rows at every M. Ten seeds (0 to 9), so a two-sided
sign test can reach p = 0.021 at 9 of 10 (§5.2).

## 5. Experiment grid, metrics and analysis

### 5.1 Grid

**Phase A (main grid): channel count by coupling regime.**

| Regime | `s_leadlag` | `s_factor` |
|---|---|---|
| `indep` (null) | 0 | 0 |
| `ll25` | 0.25 | 0 |
| `ll50` | 0.50 | 0 |
| `f25` | 0 | 0.25 |
| `f50` | 0 | 0.50 |

crossed with `M in {8, 32, 128, 512}`. That is 20 cells, 10 seeds each, 3 trained arms per cell.
Fixed across all cells: `lookback 48`, `horizon 24`, `cluster_size 8`, `in_degree 2`,
`max_delay 48`, `n_factors 2`, `obs_noise 0.3`.

**Phase B (stretch): M = 1024** for `indep` and `f50` only, to check whether a trend seen in
Phase A continues. Same recipe.

**Phase C (held-out confirmation).** One cell that nobody looks at until Phases A and B are
written up: `s_leadlag = 0.25`, `s_factor = 0.25` (both mechanisms at once) at `M in {16, 256}`.
The Phase A analysis yields a prediction for the sign and rough size of the mixing contrast and
of its change from 16 to 256 channels; Phase C tests that prediction. This honours §8's rule
against tuning on the held-out config.

**Phase D (cheap, eval only): channel permutation.** For every Phase A cell, evaluate each trained
model a second time on the test set with the channel order shuffled by one fixed permutation per
seed (input cells and target cells permuted together). This needs no extra training.

### 5.2 Metrics

- **Primary:** test MSE averaged over channels and horizon steps (lower is better), plus MAE.
- **Decisive contrast per cell:** `Δ_mix = MSE(trm_mixer) − MSE(trm_mixer_nomix)`, paired by
  seed, reported with mean, standard deviation, median and sign count, using the existing
  `delta_report` and `sign_test_robust`. Negative means mixing helps.
- **Primary endpoint for the channel-count question,** per regime: for each seed s, the slope
  `b_s` of `Δ_mix(M)` against `log2 M` over the four Phase A values of M. Seeds share the same
  function across M (same `task_seed`, nested channels), so this is a within-function contrast,
  which is exactly what the M34 fourth review asked for. Report the ten slopes, their mean, and
  the two-sided sign test. Also report the paired endpoint contrast
  `Δ_mix(512) − Δ_mix(8)` per seed. A regime "shows a channel-count effect" only if the slope sign
  test reaches p < 0.05 (9 or 10 of 10 seeds agree).
- **Coupling-strength contrast** at fixed M: `Δ_mix(ll50) − Δ_mix(ll25)` and
  `Δ_mix(f50) − Δ_mix(f25)`, paired by seed. These are separate runs with independent functions
  per regime, so they are unpaired at the function level; report them descriptively.
- **Permutation sensitivity (Phase D):** `P = MSE(permuted) − MSE(original)` for each arm. Both
  arms carry a per-cell `z0`, so both can be hurt by a shuffle. The mixing-specific part is the
  difference `P(trm_mixer) − P(trm_mixer_nomix)`. This tells whether the mixer's gain depends on
  the token-mixing layer having memorised channel positions, which is the CPiRi failure mode.
- **Fit check:** train MSE for every arm, so an under-trained arm is visible (the M34 `traffic`
  lesson).

### 5.3 Linear references (generator validation and information headroom)

Because the generator is linear and Gaussian, linear predictors that are told the true structure
measure how much cross-channel information each cell contains, without the estimation error of a
dense model. Each is a small ridge regression with few features, so 6,000 rows estimate it well
and its estimation error does not change with M.

- `own_ref`: one ridge regression per channel from its own 48-step lookback to its 24 future
  steps (48 features). The best linear channel-independent forecaster.
- `struct_ll`: per channel, its own lookback plus the lookbacks of its two **true** parents
  (144 features). It measures the lead-lag information that exists, independent of whether a model
  could find the parents.
- `struct_f`: per channel, its own lookback plus the **true** factor history over the lookback
  window (48 + 2 × 48 = 144 features, privileged). It bounds what pooling across channels could
  ever recover about the shared factors.
- `ridge_cd`: one multi-output ridge regression from all channels' lookbacks (`M * 48` features)
  to all targets, solved in the dual form (an `n_train` by `n_train` system) so it stays cheap at
  M = 1024. This is the finite-sample dense linear forecaster. Its error mixes information content
  with estimation error, and that mix changes with M, so it is **reported only as a descriptive
  reference** and is not used in the validation gate.

Ridge penalties are tuned on a validation split carved from the training rows (never on the test
rows). The information headroom of a cell is
`H = MSE(own_ref) − min(MSE(struct_ll), MSE(struct_f))`. Report the neural contrast also as the
fraction of that headroom the mixer recovers, `(MSE(nomix) − MSE(mixer)) / H`, where `H` is clearly
above zero.

**Validation gate before any GPU time is spent.** Compute `own_ref`, `struct_ll`, `struct_f` and
`persistence` on CPU for the Phase A grid (two seeds). The generator is fit for purpose only if:

1. In `indep`, both structure-aware predictors match `own_ref` (headroom within sampling error of
   zero at every M), because the true parents and factors carry no information there.
2. In `ll25` and `ll50`, `struct_ll` beats `own_ref` clearly, by more at 0.50 than at 0.25, and
   the headroom is the same at every M within sampling error. Because the true parents are always
   inside the channel's cluster, this must hold by construction; a failure means the nesting or
   the lead-lag implementation is wrong.
3. In `f25` and `f50`, `struct_f` beats `own_ref` clearly, by more at 0.50 than at 0.25, and the
   headroom is the same at every M within sampling error.
4. `persistence` is clearly worse than `own_ref` everywhere (the own signal is forecastable).

If a check fails, fix the implementation or adjust the generator constants (for example
`obs_noise` or the period range) and re-run the gate. Do not adjust them after looking at neural
results. `ridge_cd` is computed in the same pass and recorded, but it never triggers a change.

### 5.4 How to read the outcomes

| Observation | Reading |
|---|---|
| `f50` slope negative (significant), `ll50` slope flat or positive | Mixing gains with channel count come from pooling over a shared latent signal. This is a candidate explanation of the M34 reversal, testable on real data by checking how much of `electricity` and `traffic` variance is shared low-rank structure. |
| `ll` regimes negative at every M but flat in M | Mixing can exploit sparse lead-lag coupling and does not lose it as M grows. Channel count alone does not change the sign. |
| `ll` regimes negative at small M, shrinking toward zero with M | The dense token-mixing layer struggles to find sparse parents among many channels. A sparse or attention-style mixing operator would be the next question, but it is out of scope (§9.4, no architecture zoo). |
| `indep` positive and growing with M | Mixing has a real cost that grows with channel count. This makes the M34 high-channel benefit more surprising, and points back to dataset-specific structure. |
| No regime shows a significant slope | At fixed width and recipe, channel count alone does not move the mixing contrast. The M34 reversal is then most likely a recipe, capacity or dataset effect. Report the null and close the item in §11.4. |
| Large permutation penalty specific to the mixer | The mixer's gain relies on fixed channel positions. Any real-data claim should then be read as conditional on a fixed channel order. |

## 6. Code changes

All changes are additive and off by default, so existing configs and committed results stay
byte-identical.

1. **`src/looptab/data/generators.py`:** add `make_coupled_forecast` (Section 3.4) with a
   docstring that states the seed discipline and the nesting property. Return
   `X (n, M * lookback)` float32 and `y (n, M, horizon)` float32, the same layout as
   `make_forecast_splits`, so every existing regression path works unchanged. Add an optional
   `return_structure=True` that also returns the parents and the factor history for the
   structure-aware references in Section 5.3.
2. **`src/looptab/data/dataset.py`:** add a `coupled_forecast` branch inside `_build` that calls
   the generator with the per-split `sample_seed`. It is synthetic, so it must **not** be added to
   `_REAL_DATA_TASKS` or `_FORECAST_TASKS` in `run.py`.
3. **`src/looptab/registry.py`:** register the task name if the registry lists tasks.
4. **`src/looptab/run.py`:** no change for training. The existing `objective: regression` path
   already sets `num_classes = horizon`, `out_features = M`, and computes the persistence
   baseline from `task_params["lookback"]`. Two small opt-in additions:
   - `eval.channel_permutation: true` evaluates each trained arm a second time on a test loader
     whose cells are permuted by `np.random.default_rng([seed, 7]).permutation(M)` (inputs reshaped
     to `(N, M, lookback)`, permuted on axis 1, flattened; targets permuted on axis 1), and records
     `mse_perm` and `mae_perm` per arm.
   - `eval.linear_references: true` computes `own_ref`, `struct_ll`, `struct_f` and `ridge_cd`,
     and records them next to the persistence baseline.
5. **`src/looptab/eval/linear_refs.py` (new):** the four linear references, with the ridge
   penalty chosen from `{1e-3, 1e-2, ..., 1e3}` on the last 20% of the training rows. `ridge_cd`
   uses the dual (kernel) form. `struct_ll` and `struct_f` need the true parents and the factor
   history, so the generator gains `return_structure=True`, which also returns the parent indices
   and the factor paths over the lookback window. Plain numpy or torch, no new dependency.
6. **`tests/test_coupled_forecast.py` (new):**
   - Determinism: same `(task_seed, sample_seed)` gives identical bytes (§5.8).
   - Nesting: the rows at M = 16 equal the first 16 channels of the rows at M = 64, byte for byte;
     the same for the function (parents, delays, loadings).
   - Train and test share the function: with the same `task_seed` and different `sample_seed`,
     the drawn parameters match and the rows differ.
   - Variance: on a large sample, each channel's empirical variance is within 5% of
     `1 + obs_noise^2` for several `(s_leadlag, s_factor)` settings.
   - Independence: with `s_leadlag = s_factor = 0`, cross-channel correlations are near zero.
   - Lead-lag correctness: with `s_leadlag = 1` and `obs_noise = 0`, channel i equals the
     weighted, delayed sum of its parents' own signals.
   - Closed clusters: every parent index lies in the same cluster as its child.
   - Input validation: M not a multiple of `cluster_size`, or `s_leadlag + s_factor > 1`, raises.
   - Runner smoke: a two-arm, one-epoch CPU run on a tiny `coupled_forecast` config completes and
     writes MSE, the persistence baseline and (when enabled) `mse_perm`.
7. **`experiments/coupled_forecast/` (new):**
   - `make_configs.py` writes one YAML per (phase, regime, M) into
     `configs/experiments/cf_<regime>_M<M>.yaml`, filling in the `ff_matched` width from a budget
     search against `trm_mixer` at that M (the same approach as `scratchpad/m34/probe_budget.py`,
     promoted to a tracked script).
   - `validate_generator.py` runs the Section 5.3 validation gate on CPU and prints the headroom table.
   - `analyze.py` reads the run records and produces the per-seed slope table, the endpoint
     contrasts, the permutation table and one figure of `Δ_mix` against `log2 M` per regime.
   - `run_grid.ps1` and `run_grid.sh` run every Phase A config in sequence, then Phase B, then
     stop (Phase C is launched by hand after the write-up).
8. **After the runs:** `results/log/<milestone>.md`, one row in `results/LOG.md`, and an update to
   CLAUDE.md §11.2 and §11.3 (the forecasting frontier item), per §10.7.

## 7. Runnable commands (GPU machine)

The machine is the RTX 2070 (8 GB) used for M34 to M38. Commands are shown for PowerShell; the
same `uv run` lines work in bash.

```powershell
# 0. Environment and tests (the new tests are CPU-only and fast)
uv sync --extra gpu
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
uv run pytest -q tests/test_coupled_forecast.py
uv run pytest -q

# 1. Generator validation gate (CPU, no GPU needed; about 10 to 20 minutes)
uv run python experiments/coupled_forecast/validate_generator.py --seeds 0 1

# 2. Write the configs (fills in ff_matched widths per M)
uv run python experiments/coupled_forecast/make_configs.py

# 3. Timing pilot: one seed at the largest Phase A size, to calibrate the estimates below
uv run python -m looptab.run --config configs/experiments/cf_f50_M512.yaml --seed 0

# 4. Phase A and Phase B, all configs in sequence (about 10 to 16 hours, see Section 8)
powershell -ExecutionPolicy Bypass -File experiments/coupled_forecast/run_grid.ps1

#    or one cell at a time, all ten seeds from the config:
uv run python -m looptab.run --config configs/experiments/cf_ll50_M128.yaml

# 5. Analysis
uv run python experiments/coupled_forecast/analyze.py --results results

# 6. Phase C, only after the Phase A write-up records its prediction
uv run python -m looptab.run --config configs/experiments/cf_heldout_M16.yaml
uv run python -m looptab.run --config configs/experiments/cf_heldout_M256.yaml
```

Example config (`configs/experiments/cf_f50_M512.yaml`, as `make_configs.py` would write it):

```yaml
task:
  name: coupled_forecast
  objective: regression
  params:
    n_channels: 512
    lookback: 48
    horizon: 24
    s_leadlag: 0.0
    s_factor: 0.5
    cluster_size: 8
    in_degree: 2
    max_delay: 48
    n_factors: 2
    obs_noise: 0.3
  n_train: 6000
  n_test: 2000
  task_seed: 0

arms:
  - name: trm_mixer
    label: trm_mixer
    hidden_dim: 256
    latent_dim: 256
    token_hidden: 8
    n_steps: 8
    n_latent: 1
    use_rmsnorm: true
    deep_supervision: true
  - name: trm_mixer_nomix
    label: trm_mixer_nomix
    hidden_dim: 256
    latent_dim: 256
    token_hidden: 8
    n_steps: 8
    n_latent: 1
    use_rmsnorm: true
    deep_supervision: true
  - name: ff_matched
    label: ff_matched
    hidden_dim: 8            # filled in by make_configs.py from the budget search
    latent_dim: 8
    n_steps: 8

deltas:
  - [trm_mixer, trm_mixer_nomix]
  - [trm_mixer, ff_matched]
  - [trm_mixer_nomix, ff_matched]

budget_reference: trm_mixer
budget_tol: 0.05

eval:
  channel_permutation: true
  linear_references: true

train:
  epochs: 30
  lr: 1e-3
  weight_decay: 1e-4
  batch_size: 128
  microbatch_size: 64
  device: cuda
  amp: false
  cuda_graph: false
  speed: manual

seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
parallel_workers: 1
results_dir: results
```

The exact key names under `eval:` should follow whatever the implementation adds to the config
model; the ones above are proposals.

## 8. GPU-hour estimates

These are estimates, not measurements. The pilot in step 3 of Section 7 replaces them with a real
number before the full grid starts.

**Basis.** Per cell, per inner step, the mixer does about 161k multiply-adds (the channel MLP from
328 to 256 to 256, the token mix, and the readout). With 8 steps, a backward pass costing about
twice the forward pass, and 6,000 training rows, one epoch is about `4.6e10 * M` floating-point
operations. At a realistic 3 to 4 TFLOP/s in full precision on the RTX 2070, one arm at M = 512
takes about 6 to 8 seconds per epoch, or 3 to 4 minutes for 30 epochs. Cross-check against M34:
the `electricity` mixer (321 channels, width 1,110, about 17 times more work per cell than width
256) took about 6 minutes for 15 epochs with mixed precision; scaling that to this design gives
about 3 minutes at M = 512, which agrees. Small M is dominated by fixed overhead, so assume
about 30 seconds per arm at M = 8 and 32.

| Phase | Work | Estimate |
|---|---|---|
| Generator gate (CPU) | structure-aware references, 2 seeds | 10 to 20 minutes, no GPU |
| Timing pilot | 1 config, 1 seed | about 10 minutes |
| Phase A | 5 regimes × 10 seeds × (M = 8, 32, 128, 512), mixer and nomix about 5.5 minutes per seed per regime summed over M for each arm, plus `ff_matched`, linear references and permutation evaluation | about 9 to 12 hours |
| Phase B | 2 regimes × 10 seeds at M = 1024, about 7 minutes per arm | about 3 to 4 hours |
| Phase C | 1 regime × 10 seeds at M = 16 and 256 | about 1 hour |
| **Total** | | **about 13 to 17 GPU-hours**, or 10 to 13 without Phase B |

Memory: the largest cell (M = 1024) has about 1.2 GB of training inputs, which stays on the CPU
under the existing 256 MiB device-residency cap, and the activations at a microbatch of 64 in full
precision are about 3 to 4 GB, inside 8 GB. If the pilot shows the 8 GB card is tight at
M = 1024, lower `microbatch_size` for Phase B only and say so in the log (it does not change the
effective batch).

If the budget needs to shrink, cut in this order: drop Phase B; then drop `ll25` and `f25` (keep
the null and the two strong regimes); then drop to eight seeds (8 of 8 still reaches p = 0.0078).

## 9. Risks and limits, stated in advance

- **Synthetic is not real.** A clean answer says what mechanism *can* produce a channel-count
  effect for this mixer. It does not prove that `electricity` and `traffic` have that mechanism.
  The natural follow-up is to measure low-rank shared structure in those datasets.
- **The mixer is dense and order-dependent.** `Linear(M, token_hidden)` treats every channel
  position as distinct. The results speak about this operator only, not about attention or
  graph-based mixing. The permutation evaluation makes this dependence visible.
- **`z0` grows with M.** Both decisive arms have it, so the mixing contrast is matched, but total
  parameters are not constant across M. Per-cell capacity and the shared MLPs are constant, which
  is the property the channel-count question needs.
- **`ff_matched` is width-starved at large M.** It satisfies the control contract but is not
  informative about trends across M.
- **The linear generator may favour ridge.** Neural arms may lose to `ridge_cd` in some cells. That
  is fine: the question is the mixer versus nomix contrast, and the ridge numbers say how much
  cross-channel information was available.
- **Recurrence is not separated.** The question is about mixing, not about the loop, so this
  design does not add a recurrence control. Read the mixer's recurrence as inert per M24e and M30.
- **A later nonlinear variant** (for example `tanh` applied to the coupled component) is a
  reasonable extension once the linear results are in. It is not part of this grid.
