# Design: masked-cell imputation on real tables

**Status:** design only, not yet run. Written 2026-12-11 for execution on the RTX 2070 GPU machine.
The milestone number is assigned when the work starts, so this document calls it "the imputation
milestone" and uses the config prefix `imp`.

**Source:** proposal 2 of the December 2026 literature review
(https://claude.ai/artifact/4Pi3wbzuEPX7vRYu84sZyC).

## 1. The question and why this task

The question is whether the weight-tied cross-cell mixer (`trm_mixer`) fills in masked cells of
real numeric tables better than its matched non-recurrent controls, with the loop's contribution
separated from the mixing architecture's.

The repository's sharpest rule (CLAUDE.md §11.2 #8) is that the mixer helps only when outputs are
cross-cell coupled **and** there is a shared input and output cell topology. Real multi-label
classification failed the second condition (M25), because features and labels are different
things. Imputation satisfies both conditions by construction:

- Cell `i` of the input is feature `i` (its value if observed, plus an observed flag).
- Cell `i` of the output is the same feature, filled in.
- A masked cell has no information of its own, so any accuracy above the column mean must come
  from other cells. The coupling is therefore required by the task, not hoped for.

Classical iterative imputation (MICE, missForest) is itself a refinement loop: each round
re-predicts every missing column from the current estimates of the others. That makes the
recurrence question natural here, and it also hands us the right control for it (Section 4.3).

This is a different kind of coupling from the synthetic wins. On `converge`, `hopfield` and
Sudoku the coupling is a hard constraint. Here it is statistical (column correlations, possibly
nonlinear). Forecasting at 7 to 21 channels was the last real regression task with a shared
topology, and there mixing was net harmful (§11.2 #13 and #14). The important difference is that
a forecasting cell carries its own history, so a channel-independent model has something to work
with. A masked imputation cell carries nothing, so the channel-independent arm should collapse to
mean imputation. That is a built-in plumbing check (Section 4.2).

## 2. Datasets

All datasets are numeric only and have no native missing values, so the ground truth of every
masked cell is known. Version 1 is numeric only on purpose. Categorical cells need a mixed
regression and classification readout, which is a separate change (Section 10).

The cell counts span 8 to 294, which gives the cell-count axis that the forecasting work never
isolated cleanly.

| Dataset | Source | Rows | Cells (features) | Held-out target, used only for utility |
|---|---|---|---|---|
| `houses` | OpenML 44138 | 20,640 | 8 | `medianhousevalue` |
| `wine_quality` | OpenML 44136 | 6,497 | 11 | `quality` |
| `elevators` | OpenML 44134 | 16,599 | 16 | `Goal` |
| `cpu_act` | OpenML 44132 | 8,192 | 21 | `usr` |
| `ailerons` | OpenML 44137 | 13,750 | 33 | `goal` |
| `superconduct` | OpenML 44148 | 21,263 | 79 | `criticaltemp` |
| `yeast` | vendored (`datasets/yeast.npz`) | 2,417 | 103 | the 14 labels (micro-F1) |
| `scene` | vendored (`datasets/scene.npz`) | 2,407 | 294 | the 6 labels (micro-F1) |

The OpenML numbers were checked against the OpenML API on 2026-12-11. All six OpenML tables are
from the Grinsztajn et al. tabular benchmark suite, have only numeric features, and report zero
missing values. `emotions` (593 rows) is left out because a 10-fold test fold would hold about 60
rows. `pol` is left out because its features are close to discrete.

**Fetching follows §9.4.** A one-time out-of-band script, `scratchpad/fetch_impute.py`, downloads
the six OpenML tables and writes `datasets/impute_<name>.npz` with arrays `X` (features, float32)
and `t` (the held-out target, float32). Each cache gets a content SHA-256 in
`_IMPUTE_SHA256` in `src/looptab/data/real.py`, checked on every load, exactly as the multi-label
and forecasting caches are. The task path stays network-free. `yeast` and `scene` reuse the
existing caches (`X` becomes the cells and `Y` becomes the utility target).

**Coupling screen, run before any neural model.** A dataset enters the headline only if
missForest lowers test NRMSE by at least 10 percent relative to mean imputation at MCAR 0.3
(computed by the classical-baseline script in Phase 0). A table whose columns are close to
independent cannot reward any cross-cell model, and including it would dilute the headline toward
a tie for reasons unrelated to the loop. Datasets that fail the screen are still run and reported,
but are labelled as screened out. The screen uses only classical methods, so it cannot be tuned
toward the neural result.

## 3. Task definition (`task: impute`)

### 3.1 Splits and standardisation

- **Rows:** 10-fold cross-validation over rows with a fixed `cv_seed`, as in M20. Seed `k` uses
  fold `k` as test, so the 10 test folds are disjoint (the same condition `cv_sign_test_status`
  already enforces for `multilabel`). The training sets still overlap, which Section 5 accounts for.
- **Train cap:** `n_train: 8000` (a deterministic subset of the train fold). This bounds compute
  and keeps the training set size comparable across datasets. Tables smaller than the cap use
  their whole train fold.
- **Standardisation:** each column is z-scored with the mean and standard deviation of its
  **observed train-fold cells only**, because that is all a real user would have. Test values use
  the train statistics. All errors are therefore in units of the train standard deviation.

### 3.2 Missingness mechanisms

Missingness is injected into **both** folds. The ground truth of a train-fold cell that was made
missing is never used (Section 3.3). This is the realistic protocol: the model learns from a table
that already has holes.

Seed discipline (§3) adapted to this task. Structural choices (which columns form a block, which
columns drive MAR) are keyed on a fixed `pattern_seed` in the task params, so the pattern family
is the same in all 10 folds. The actual masks are keyed on the per-run sample seeds
(`train_sample_seed + 100·seed` for the train fold, `test_sample_seed + 100·seed` for the test
fold). The data for a run is therefore a pure function of `(config, seed)`.

| Condition name | Mechanism | Definition |
|---|---|---|
| `mcar30`, `mcar60` | Missing completely at random | Each cell is missing independently with probability 0.3 or 0.6. |
| `mnar30` | Self-masking, missing not at random | Column `j` is missing with probability `sigmoid(2·z_ij + b_j)`, so high values go missing more often. Each `b_j` is found by bisection on the **train fold** so the train-fold rate is 0.3, then applied unchanged to the test fold. |
| `block30` | Structured block | `pattern_seed` picks a group `G` of `max(2, round(d/4))` columns. In 30 percent of rows every column in `G` is missing together. All other cells are MCAR at 0.1. |
| `mar30` (Phase 3 only) | Logistic MAR | `pattern_seed` picks 30 percent of columns that are always observed. Each other column is missing with probability `sigmoid(w_j · z_drivers + b_j)`, with `w_j` drawn from `pattern_seed` and `b_j` calibrated on the train fold to a 0.3 rate. |

The `condition` task param selects one of these presets, so a config sweeps conditions with the
existing `sweep:` block (`param: condition`). Two optional params, `test_condition` and
`test_rate`, change only the test-fold mechanism for the out-of-distribution runs in Phase 3.

**Safety rule:** a row whose cells are all missing gets one cell, chosen with the sample seed,
put back. The number of such rows is written to the run record. At the planned rates this should
be essentially zero except on `houses` at `mcar60` (8 cells, about 1.7 percent of rows).

### 3.3 Input and target encoding

- **Input:** each cell is two numbers, `(value, observed_flag)`. A missing cell is `(0, 0)`, and 0
  is the train mean after standardisation. So `in_features = 2d` and `out_features = d`, and the
  mixer's `in_features % out_features == 0` requirement holds for every table without padding.
  The flat arms see the same `2d` vector.
- **Target:** `y` has shape `(N, d, 2)`. Channel 0 is the true standardised value (0 where it is
  unknown). Channel 1 is the loss weight: 1 for a cell the model should be scored on, 0 otherwise.
  Packing the weight into `y` means the existing loaders, the microbatch path and the CUDA graph
  path carry it unchanged, because they treat `y` as an opaque tensor.
- **Readout:** one value per cell (`num_classes = 1`, no softmax).

### 3.4 Training with re-masking

The loss is only defined on cells with a known truth that the model could not see. Training
therefore hides some extra **observed** cells in each batch and scores the model on those, as
ReMasker does (Du, Melis and Wang, ICLR 2024, https://arxiv.org/abs/2309.13793).

- Per batch and per row, a re-mask rate `r` is drawn from `U(remask_min, remask_max)`, defaults
  0.1 and 0.6. Each observed cell is hidden with probability `r`.
- Hidden cells become `(0, 0)` in the input and get loss weight 1. Cells that were already
  missing keep loss weight 0, because their truth is not available to a real user.
- The model cannot tell a re-masked cell from an originally missing one, since both are `(0, 0)`.
- The re-mask draws come from a CPU `torch.Generator` seeded from the run seed, so the masks are
  identical on CPU and GPU. The cost is a boolean tensor of at most 8,000 by 294 per epoch, which
  is small next to training.
- At test time there is no re-masking. The loss weight marks the injected missing cells of the
  test fold, and every metric is computed on those cells only.

## 4. Arms and controls

All neural arms use one recipe: `n_steps: 8`, RMSNorm, deep supervision on, AdamW, 100 epochs,
batch 256, EMA off. The reference budget is the flat `trm` at hidden 64 and latent 64, and every
matched arm must be within ±2 percent of it per dataset (`budget_tol: 0.02`, checked by the
existing `budget_audit`). Because `d` changes the flat arm's input and output layers, the widths
are found per dataset by a small helper, `experiments/impute/match_widths.py`, which writes them
into the configs before anything runs.

### 4.1 Main arms (every dataset and condition)

| Arm | Role | What its Δ against `trm_mixer` isolates |
|---|---|---|
| `trm_mixer` | Headline recurrent arm (CLAUDE.md §4 default) | n/a |
| `untied_mixer_matched` | §4b clean tying control | Weight-tied recurrence, beyond the mixing architecture |
| `trm` (flat) | Operator control | The cross-cell token-mixing operator, beyond a flat loop |
| `ff_matched` | §4a parameter-matched MLP | Refinement plus mixing, beyond raw capacity. This arm is a standard MLP denoising imputer and should be taken seriously. |
| `ff_rollout` | Iterated one-step imputer (the §11.2 #23 rule) | Whether the loop adds anything beyond "predict, write the predictions back in, predict again" |
| `trm_mixer_nomix` | Channel-independent plumbing check | Should equal mean imputation (Section 4.2) |

### 4.2 The channel-independent check

With token mixing removed, a masked cell sees only `(0, 0)` and its own learned initial latent, so
the best it can do is a per-column constant. Its NRMSE on masked cells should therefore match mean
imputation to within noise. If it is materially better, something leaks (for example the loss
weight or the truth reaching the input), and the run must be stopped and debugged before any other
number is read. This replaces the forecasting role of this arm, where channel independence was a
genuine competitor.

### 4.3 The rollout control (`ff_rollout`)

CLAUDE.md §11.2 #23 says every extrapolation or iteration claim needs the best one-step predictor
from the same labels, iterated on its own outputs. For imputation that is iterative imputation by a
one-pass model, which is what MICE does with linear models.

`ff_rollout` is `ff_matched` with one new opt-in model knob, `impute_warm_start: true`:

- **Training:** in each batch, with probability 0.5, a no-gradient first pass predicts the hidden
  cells, and those predictions are written into the value channel of the hidden cells (the flag
  stays 0) before the gradient pass. The model therefore learns to refine both from blanks and from
  its own earlier estimates, so iterated inputs are in distribution at test time.
- **Test:** `R'` rounds of predict-and-write-back on the hidden cells, with
  `R' ∈ {1, 2, 4, 8, 16}`. The headline uses `R' = 8`, matching `trm_mixer`'s `n_steps`, so the
  two have the same number of sequential refinements. The full curve is reported.

If `trm_mixer` beats `untied_mixer_matched` but ties `ff_rollout`, the honest reading is that
iteration helps but does not need a weight-tied latent loop, the same lesson as M37.

### 4.4 Ablations (Phase 3, on the screened-in datasets only)

- `trm_mixer` with `deep_supervision: false`, to attribute deep supervision separately from the
  loop (§4, §8).
- `untied_mixer` at full width as the labelled capacity ceiling, on two datasets
  (`cpu_act` and `superconduct`).
- Test-time over-unrolling of `trm_mixer` to `R' ∈ {8, 16, 32, 64}` with the existing
  `extrapolation:` block (`param: null`, the per-step decoding path M38 added). M38 found that
  extra loops raised Sudoku exact match. Here the question is whether they lower NRMSE, and whether
  the gain is larger at `mcar60` than at `mcar30` (more holes should need more propagation).
- Distribution shift: train at `mcar30`, test at `mcar60` and at `mnar30`
  (`test_condition`). A tied loop that has learned a reusable propagation step might degrade less
  than the one-pass arms. This is a hypothesis, not an expectation.

### 4.5 Classical baselines (CPU, separate script)

`experiments/impute/classical_baselines.py` builds exactly the same folds and masks by calling
`make_impute_splits`, fits each imputer on the masked train fold, transforms the masked test fold,
and writes a run record in the same JSON shape as the runner, with per-seed metrics, the config and
the git SHA (§5.7).

| Baseline | Implementation | Settings |
|---|---|---|
| Mean | numpy | Column mean of observed train cells. Also computed inside the runner as a reference row. |
| kNN | `sklearn.impute.KNNImputer` | `n_neighbors=5`, distance weighting |
| MICE | `sklearn.impute.IterativeImputer` | `BayesianRidge`, `max_iter=10`, `sample_posterior=False` |
| missForest | `IterativeImputer` with `ExtraTreesRegressor` | 50 trees, `max_iter=5`, `n_jobs=-1` |

These are context, not the gate. The repository's question is loop versus matched control, but a
neural imputer that loses to missForest everywhere should be reported plainly, because that is
what a reader of a tabular result will ask first. HyperImpute, ReMasker and TabImpute
(https://arxiv.org/abs/2510.02625, revised August 2026) are optional external references only and
are not part of this milestone. TabImpute's MissBench (42 OpenML tables, 11 missingness patterns)
is the natural place to take a positive result later.

Adding scikit-learn needs a reason under §7. The reason is that these four imputers are the field's
standard reference points, and reimplementing missForest would be slower and less trustworthy. It
goes in a new optional extra, `impute = ["scikit-learn>=1.4,<1.6"]` (the 1.5 series still supports
the repository's `numpy<2` pin), so the core install does not change.

## 5. Metrics

All metrics are computed on the **injected missing cells of the test fold only**.

- **Primary: NRMSE.** Root mean squared error in train-standard-deviation units, pooled over all
  masked test cells. Lower is better, so a negative Δ favours the first arm, as in forecasting.
- **Per-column NRMSE.** The mean over columns of each column's NRMSE, reported alongside so one
  hard column cannot dominate the pooled number.
- **MAE** on the same cells.
- **Row tolerance rate.** The fraction of test rows whose masked cells are all within 0.25
  standard deviations of the truth. This is the whole-row analogue of exact match, and it matters
  most on `block30`, where a coupled group must be reconstructed together. The 0.25 threshold is
  fixed here, before any run.
- **Utility (secondary).** A fixed downstream model is trained on the imputed train fold and
  evaluated on the imputed test fold: `Ridge(alpha=1.0)` predicting the held-out target for the
  OpenML tables (test R²), and one-vs-rest `LogisticRegression(C=1.0)` predicting the labels for
  `yeast` and `scene` (micro-F1). This lives in the comparison script, not the runner, because it
  needs scikit-learn and the imputed train fold.

**Statistics.** Each Δ is paired by fold. The runner reports mean ± std and the exact two-sided
sign test over the 10 folds, with the existing near-tie guard (`sign_test_robust`). The test folds
are disjoint, but the training sets overlap heavily (any two training sets share 8 of their 9
folds), so the per-fold Δs are not independent and the binomial p is anti-conservative.
The runner already labels it "indicative" for this reason (`cv_sign_test_status`, citing Dietterich
1998), and this design keeps that label.

The confirmatory test is therefore the **corrected resampled t-test** of Nadeau and Bengio (2003),
which inflates the variance of the mean Δ by the factor `1/k + n_test/n_train` to account for the
overlap (with k = 10 folds, the correction is about 1/10 + 1/9). It is computed in
`experiments/impute/compare.py` from the per-fold Δs the run record already stores, so the runner
does not change. Both numbers are reported: the corrected t-test p and the sign-test count.

**Pre-registered headline.** The headline cell is `mcar30`. A Δ counts as positive on a dataset only
if the corrected resampled t-test gives p < 0.05 **and** the Δ has the same sign on at least 8 of the
10 folds. The milestone reports a positive result only if that holds on at least half of the
screened-in datasets and the opposite direction meets the same bar on none. Everything else is
reported per dataset, without pooling.

## 6. What each outcome means

| Result at the headline | Reading |
|---|---|
| `trm_mixer` beats `ff_matched`, `untied_mixer_matched` and `ff_rollout` | The first loop-specific result on real tabular data. It would be the strongest finding the repository has outside synthetic tasks. Check it against missForest before writing it up. |
| `trm_mixer` beats `ff_matched`, but ties `untied_mixer_matched` | The mixing architecture helps and recurrence does not, consistent with M24e and M26. |
| `trm_mixer` beats `untied_mixer_matched` but ties `ff_rollout` | Iteration helps, but a one-pass imputer iterated on its own outputs gets the same benefit. Same lesson as M37. |
| `trm_mixer` ties `ff_matched` | A plain MLP imputer already exploits the coupling. The cell-topology rule (§11.2 #8) then needs a third condition (constraint coupling, not just statistical correlation), which would be a useful sharpening. |
| `trm_mixer` beats `trm` (flat) but `trm` ties `ff_matched` | Confirms §11.2 #7 on a new real task: the flat loop is close to a feedforward network, and the operator is what matters. |
| `trm_mixer_nomix` beats mean imputation | Leakage. Stop and debug. |

## 7. Code changes

All changes are additive and off by default, so every existing config stays bit-identical. That is
checked by re-running `m0_smoke_linear`, `m26_etth1_smoke` and `m20_multilabel_emotions_smoke`
before and after and diffing the numeric fields of the run records, as M35 did.

| File | Change |
|---|---|
| `scratchpad/fetch_impute.py` | New one-time fetch script for the six OpenML tables. Prints each content hash. |
| `src/looptab/data/real.py` | `_IMPUTE_SHA256`, `load_impute_table(name)`, `inject_missingness(...)` (the five conditions, with train-only calibration), and `make_impute_splits(task_cfg, split_seed, n_train, n_test, fold)`. |
| `src/looptab/data/dataset.py` | `make_splits` dispatches `task == "impute"`. New `RemaskingLoader` that wraps the in-memory train loader and applies Section 3.4 per batch from a seeded CPU generator. |
| `src/looptab/config.py` | `TaskConfig.name` gains `"impute"`. `objective` gains `"imputation"`. `ModelConfig` gains `impute_warm_start: bool = False`. `TrainConfig` gains `remask_min: float = 0.1` and `remask_max: float = 0.6` (read only by the imputation objective). |
| `src/looptab/train/loop.py` | `_loss_fn` gains `loss_type="masked_mse"`: squared error on channel 0, weighted by channel 1, divided by the weight sum (clamped to at least 1). The deep-supervision term uses the same loss. `train()` gains the warm-start pass for `impute_warm_start`. |
| `src/looptab/eval/metrics.py` | `evaluate_imputation(model, loader, device, n_rounds=None)` returning NRMSE, per-column NRMSE, MAE, row tolerance rate and the masked-cell count. `n_rounds` drives the `ff_rollout` write-back loop. |
| `src/looptab/run.py` | An imputation branch next to the regression branch: `num_classes = 1`, `out_features = d`, wrap the train loader in `RemaskingLoader`, mean-imputation reference row, lower-is-better Δ sign, `impute` added to `_REAL_DATA_TASKS` and to `cv_sign_test_status`, new metric keys in the aggregate and CSV writers. Confirm that the `extrapolation` path with `param: null` calls `evaluate_imputation` for this objective. |
| `experiments/impute/match_widths.py` | Searches hidden and latent widths per arm so each matched arm is within ±2 percent of the flat `trm` budget for a given `d`, and prints YAML snippets. |
| `experiments/impute/classical_baselines.py` | Section 4.5. |
| `experiments/impute/compare.py` | Reads a neural run record and a classical run record for the same config, computes paired Δs by fold, the corrected resampled t-test (Section 5), and utility. Writes a CSV and a Markdown table to `results/`. |
| `configs/experiments/imp*.yaml` | The configs in Section 8. |
| `pyproject.toml` | Optional extra `impute`. |
| `tests/test_impute.py` | See below. |

**Tests** (§5.8 requires a determinism test for every new generator):

1. Same `(config, seed)` gives identical bytes for `X`, `y` and the mask, for every condition.
2. Different seeds give disjoint test folds that cover every row exactly once.
3. Standardisation and MNAR calibration use train-fold observed cells only. Changing test-fold
   values must not change train-fold arrays.
4. No row is fully missing, and the realised rate is within 0.02 of the target on a large table.
5. The loss weight is 0 on every train cell that was originally missing, in every batch the
   `RemaskingLoader` produces, and the input never contains the true value of a weighted cell.
6. `masked_mse` equals a hand computation, and returns 0 rather than NaN on a batch with no
   weighted cells.
7. `RemaskingLoader` produces identical batches on two runs with the same seed.
8. Existing configs are unchanged (the bit-identity check above).

Estimated implementation effort: three to four days on a CPU machine, including tests. Nothing in
the implementation needs a GPU.

## 8. Run plan, commands and GPU-hour estimates

### 8.1 How the estimates were made

No imputation run exists yet, so these are estimates, and Phase 0 replaces them with measurements.
The anchor is M26 ETTh1 forecasting: 6 arms by 3 seeds took 165 seconds eager on the RTX 2070, about
8 milliseconds per training step at 7 cells. An imputation run is 32 steps per epoch (8,000 rows at
batch 256) for 100 epochs, so 3,200 steps. Assuming 8 to 12 milliseconds per step for 8 to 33 cells
and 20 to 40 milliseconds for 79 to 294 cells, a loop arm takes 30 seconds to 2 minutes per seed, and
`ff_matched` much less. The planning figure is **50 seconds per arm per seed**, averaged over arms and
datasets.

Two speed knobs may help and must be measured, not assumed (§11.2 #16 and #18). `cuda_graph` gave
4.7x on small-cell forecasting and could cut the small tables sharply. `amp` was slower on small
GEMMs. Phase 0 times both on one small and one large table and pins one mode for all arms before
any published run.

### 8.2 Phases

| Phase | What | Runs (datasets × conditions × folds × arms) | GPU hours | Gate to continue |
|---|---|---|---|---|
| 0. Smoke and calibration | All arms on `wine_quality` and `superconduct`, 2 folds, eager versus `cuda_graph`; classical baselines on all 8 tables at `mcar30` (CPU) for the coupling screen | 2 × 1 × 2 × 6, twice | about 0.5 | `nomix` matches mean imputation; budget audit is clean; train loss has flattened by epoch 100 |
| 1. Pilot | `wine_quality`, `cpu_act`, `superconduct`, `yeast` at `mcar30` | 4 × 1 × 10 × 6 = 240 | about 3.5 | Pipeline is sound. The sign of the result does not gate Phase 2, because a null is a result. |
| 2. Main grid | All screened-in datasets at `mcar30`, `mcar60`, `mnar30`, `block30` (the pilot cells are reused) | up to 8 × 4 × 10 × 6 = 1,920, minus 240 | 8 to 23, depending on whether `cuda_graph` pays | None |
| 3. Ablations | Deep supervision off, `untied_mixer` ceiling, over-unroll curve, distribution shift, `mar30` | about 400 | about 5 | None |
| **Total** | | | **about 17 to 32** | |

The classical baselines run on CPU and can overlap with the GPU phases. missForest dominates them:
an estimated 6 to 10 CPU hours for the full grid on an 8-core machine, mostly `superconduct` and
`scene`.

If the budget is tight, the order to cut is: drop `houses` and `elevators` (they duplicate the
small-cell end of the ladder), then drop `mcar60`. That keeps the cell-count ladder and the MNAR and
block conditions and roughly halves Phase 2.

### 8.3 Commands (PowerShell on the GPU machine)

```powershell
# Setup, once
git fetch origin
git checkout <implementation branch>
uv sync --extra gpu --extra impute --extra dev
uv run python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
uv run python scratchpad/fetch_impute.py          # the only network step; prints hashes
uv run pytest -q tests/test_impute.py
uv run pytest -q                                  # the full suite must still pass

# Phase 0: width matching, coupling screen, smoke and timing
uv run python experiments/impute/match_widths.py --datasets all --reference trm --tol 0.02
uv run python experiments/impute/classical_baselines.py --config configs/experiments/imp0_screen.yaml
uv run python -m looptab.run --config configs/experiments/imp0_smoke_wine.yaml
uv run python -m looptab.run --config configs/experiments/imp0_smoke_superconduct.yaml
uv run python -m looptab.run --config configs/experiments/imp0_smoke_superconduct_graph.yaml

# Phase 1: pilot (about 3.5 GPU hours)
foreach ($d in "wine_quality","cpu_act","superconduct","yeast") {
  uv run python -m looptab.run --config "configs/experiments/imp1_pilot_$d.yaml"
}

# Phase 2: main grid, one config per dataset, sweeping `condition`
foreach ($d in "houses","wine_quality","elevators","cpu_act","ailerons","superconduct","yeast","scene") {
  uv run python -m looptab.run --config "configs/experiments/imp2_main_$d.yaml"
  uv run python experiments/impute/classical_baselines.py --config "configs/experiments/imp2_main_$d.yaml"
  uv run python experiments/impute/compare.py --config "configs/experiments/imp2_main_$d.yaml"
}

# Phase 3: ablations
uv run python -m looptab.run --config configs/experiments/imp3_ds_ablation.yaml
uv run python -m looptab.run --config configs/experiments/imp3_ceiling.yaml
uv run python -m looptab.run --config configs/experiments/imp3_overunroll.yaml
uv run python -m looptab.run --config configs/experiments/imp3_shift.yaml
uv run python -m looptab.run --config configs/experiments/imp3_mar.yaml
```

Every config sets `train.device: cuda`, `parallel_workers: 3` (§11.1 measured 1.14x with
persistent workers), and `train.num_threads: 1` (the default, required for the mixer's 3-D matmuls to be
reproducible). Commit the code before running so run records do not carry a `-dirty` SHA
(§11.2 #20).

### 8.4 Shape of a main config

```yaml
# imp2_main_cpu_act.yaml (widths are placeholders until match_widths.py fills them)
task:
  name: impute
  objective: imputation
  params:
    dataset: cpu_act
    n_folds: 10
    cv_seed: 0
    pattern_seed: 0
    condition: mcar30
  n_train: 8000
  n_test: 100000          # no cap: use the whole test fold
sweep:
  param: condition
  values: [mcar30, mcar60, mnar30, block30]
seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
parallel_workers: 3
deltas:
  - [trm_mixer, ff_matched]            # headline: refinement plus mixing beyond capacity
  - [trm_mixer, untied_mixer_matched]  # weight-tied recurrence beyond the architecture
  - [trm_mixer, ff_rollout]            # beyond an iterated one-pass imputer
  - [trm_mixer, trm_flat]              # the mixing operator beyond a flat loop
  - [trm_flat, ff_matched]             # is the flat loop close to a feedforward network here too
  - [trm_mixer_nomix, ff_matched]      # plumbing: the channel-independent arm should lose badly
budget_reference: trm_flat
budget_tol: 0.02
train:
  epochs: 100
  batch_size: 256
  device: cuda
  num_threads: 1
  remask_min: 0.1
  remask_max: 0.6
arms:
  - {name: trm_mixer, label: trm_mixer, n_steps: 8, use_rmsnorm: true, deep_supervision: true,
     hidden_dim: TBD, latent_dim: TBD, token_hidden: TBD}
  - {name: untied_mixer_matched, label: untied_mixer_matched, n_steps: 8, use_rmsnorm: true,
     deep_supervision: true, hidden_dim: TBD, latent_dim: TBD, token_hidden: TBD}
  - {name: trm, label: trm_flat, n_steps: 8, use_rmsnorm: true, deep_supervision: true,
     hidden_dim: 64, latent_dim: 64}
  - {name: ff_matched, label: ff_matched, hidden_dim: TBD, latent_dim: 64, n_steps: 8}
  - {name: ff_matched, label: ff_rollout, impute_warm_start: true, hidden_dim: TBD,
     latent_dim: 64, n_steps: 8}
  - {name: trm_mixer_nomix, label: trm_mixer_nomix, n_steps: 8, use_rmsnorm: true,
     deep_supervision: true, hidden_dim: TBD, latent_dim: TBD}
```

The keys `seeds`, `parallel_workers`, `deltas`, `budget_reference`, `budget_tol` and
`train.num_threads` exist today in `src/looptab/config.py`. The keys `remask_min`, `remask_max`,
`impute_warm_start` and the `imputation` objective are the additions from Section 7.

## 9. Risks and how the design handles them

| Risk | Handling |
|---|---|
| Columns are nearly independent, so every model ties mean imputation | The classical coupling screen in Section 2, decided before any neural run. |
| Leakage of the truth through the input or loss weight | The `nomix` equals mean check (Section 4.2) and tests 3 and 5. |
| MSE trains toward the conditional mean and blurs multimodal cells | Accepted for version 1, since every arm shares the loss. The row tolerance rate shows whether whole-row reconstruction suffers. |
| The flat arms' input and output layers grow with `d`, so budget matching starves their width on `scene` | The same issue M31 found with the M×H readout. The budget audit is reported per dataset, and `scene` results are read with that caveat. If the flat arm's matched width falls below 32, `scene` is reported as exploratory. |
| Undertraining at 100 epochs, especially with re-masking | Phase 0 checks that the train loss has flattened. If it has not, raise epochs for every arm together, never for one arm. |
| Speed knobs change one arm's numerics | One mode is pinned for all arms before publishing, and `speed_modes` in the record must have length one (§11.1). |

## 10. Out of scope for this milestone

- Categorical columns. These need a per-cell readout that is a regression head for numeric cells
  and a classification head for categorical ones. This is the natural follow-up if the numeric
  result is positive.
- Native missingness from real data collection, where the truth is unknown and only utility can be
  measured.
- The H/L hierarchy (M19 remains unearned, §9.3).
- Running TabImpute, HyperImpute or ReMasker inside the repository.
