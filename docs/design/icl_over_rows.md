# Design: a tiny looped in-context learner over rows (the ICL track)

Status: design only, nothing built. Written 2026-12-11. The milestone number is left open on
purpose, because other proposed items (finishing M38, masked-cell imputation) may land first; the
phases below are named ICL-0 to ICL-4 and get an M-number when ICL-0 starts.

## 1. Why this, and what question it answers

Every Looptab model so far learns one function per training run: a seed fixes the function, the
model sees thousands of rows of it, and the loop refines the cells of one row. The 2026 looped
tabular foundation models loop over a different axis. They are in-context learners in the TabPFN
and TabICL family: a single forward pass receives a whole table (training rows with labels, plus
query rows without labels), and the query rows attend to the training rows to produce
predictions. The model is pretrained once on millions of synthetic tables drawn from a prior, and
then it "learns" a new table without any gradient steps.

Two recent preprints loop the in-context stage of such a model and make claims that sit squarely
on Looptab's §4b question (does weight-tied recurrence help beyond depth and capacity?):

- **Tab-Loop** (arXiv 2610.14998, October 2026) loops 4 shared blocks for k loops in the
  in-context stage of TabICLv2, with the input added back before every block application after
  the first. A 4-block, 3-loop model (10.4M parameters) matches a 12-block untied model (27.6M
  parameters) and beats a 4-block untied model (10.4M parameters). Its depth study reports
  (4 blocks × 12 loops) at 0.4476 loss against 48 untied blocks at 0.4470, at 10.4M against
  104.8M parameters. More test-time loops help up to a plateau, and do not decline. The authors
  name the conclusion "depth matters more than unique parameters". They also note their own
  confounds: the shallow control saw 32% more tables at equal compute; the deeper untied models
  needed a gentler training recipe to remain stable; and the best results need 2.7 times the
  in-context compute of the baseline.
- **LoopICL** (arXiv 2609.36108, September 2026) loops a single block (about 2.7M of 3.25M
  parameters) with a cell stream and a row stream, re-injects the training labels at every step,
  and samples the loop count during pretraining (mean about 5.3, clipped to 1 to 8). With the
  residual update scaled by 1/L it extrapolates to roughly twice the trained loop count; with an
  unscaled residual it is best inside the trained range and degrades beyond it. Loss is applied
  at the final loop only. A learned exit gate is trained afterwards on a frozen backbone. Its
  fixed-depth comparison is a 6-block untied model matched in compute, not in parameters.

All numbers above are the authors' own, read from the arXiv HTML pages, not reproduced.

What neither paper has is the control Looptab treats as the clean tying test: an untied model
with **the same depth and the same parameter count** as the loop (Looptab's `untied_matched`,
§11.2 #1). Tab-Loop's two controls each change two things at once relative to the loop. The
12-block baseline matches depth but has 2.65 times the parameters; the 4-block control matches
parameters but has a third of the depth. So "depth matters more than unique parameters" is
consistent with two different stories that the paper cannot separate:

1. Depth is what matters, and tying is free at fixed depth (the loop equals an untied model of the
   same depth and the same parameters). This is Looptab's prior from §11.2 #7: tying buys
   parameter efficiency and nothing else.
2. Tying itself helps at fixed depth and fixed parameters (the loop beats the same-depth,
   same-parameter untied model), which would be a third scoped exception to #7, after M36c and
   M38a.

This track measures that distinction at tiny scale, under Looptab's rules (matched controls,
at least 8 seeds, paired sign tests, a held-out meta-test, deep supervision ablated separately),
on synthetic priors whose difficulty is a known dial. It also tests the test-time loop claims
against a non-loop way of spending the same extra compute, which is the lesson of M37 and M38b
(§11.2 #23 and #25).

### Pre-registered questions

- **Q1 (tying at fixed depth and parameters).** Is Δ(loop − untied_matched) on held-out query
  accuracy different from zero?
- **Q2 (depth at fixed parameters, Tab-Loop's headline).** Is Δ(loop − untied_shallow) positive?
- **Q3 (cost of tying at fixed depth).** Is Δ(loop − untied_deep) close to zero, as Tab-Loop
  reports?
- **Q4 (test-time loops).** Does running more loops at test time than were trained improve
  held-out accuracy, and does it beat the best equal-compute alternative that does not loop
  (an ensemble over row and feature permutations, which is how TabPFN-style models normally
  spend extra inference compute)?
- **Q5 (adaptive depth).** On a prior whose difficulty dial is the number of iterations a known
  algorithm needs (the condition number of a linear problem), does the best test-time loop
  count grow with difficulty?

Predictions, written before any run so that they can be wrong: Q2 yes (depth helps, as in M4
on parity); Q1 a tie within noise; Q3 a small negative or a tie; Q4 more loops help only with the
1/L residual scaling or a contraction-like update, and the permutation ensemble is competitive;
Q5 a weak yes on the linear prior only.

## 2. Architecture

The model has three stages, and only the middle one is looped, as in Tab-Loop. Keeping the
encoder and the readout outside the loop means every arm shares them exactly, so all differences
between arms sit in the in-context stage.

### 2.1 Input

A batch element is one table: `n_ctx` context rows `(x, y)` and `n_qry` query rows `x`. Features
are padded to `D_max` with a feature mask, classes to `C_max`. Initial scale: `D_max = 16`,
`C_max = 4`, `n_ctx ∈ [32, 256]` sampled per batch, `n_qry = 64`.

### 2.2 Row encoder (not looped, shared by all arms)

Each feature value is standardised within the table using context-row statistics only (never
query statistics, so no information leaks from queries). Each row becomes a token through a
small MLP applied to the masked feature vector, with a learned per-feature-slot embedding. Feature
order is randomly permuted per table during pretraining, so the encoder cannot memorise which
slot is informative. Context-row tokens add a label embedding; query-row tokens add a learned
"unknown label" embedding. A two-axis encoder with attention across columns (as in TabICL and
LoopICL) is deferred to ICL-4, because it adds a second mixing axis and the first question is
about the row axis alone.

### 2.3 In-context stage (the looped part)

A block is a pre-norm transformer block (RMSNorm, multi-head attention, RMSNorm, MLP with
expansion 4). The attention mask is fixed:

- context rows attend to all context rows;
- query rows attend to all context rows and to themselves, never to other query rows.

This makes each query's prediction independent of the other queries, which is what lets the
evaluation treat queries as independent test rows, and it is checked by a test (§6.4).

The looped arm runs `B` blocks `k` times. Before every pass after the first, it adds the encoder
output `h0` back to the residual stream (input injection, as in Tab-Loop's Equation 1 and
Looptab's TRM input path). Each block application is written as a residual increment,
`h ← h + α · Δ(h)`, where `Δ(h)` is the sum of the attention-branch and MLP-branch outputs only
(the identity path is not part of `Δ`, so it is never added twice). `α ∈ {1, 1/L}`, where `L` is
the number of passes, is LoopICL's extrapolation knob; `α = 1` is the ordinary pre-norm block.

### 2.4 Readout (not looped, shared)

A linear head on the query tokens gives class logits. Because the head is applied after every
pass, the model produces one prediction per pass, which supports both deep supervision and
per-step decoding (as in M38a).

### 2.5 Sizes

| symbol | meaning | ICL-0 | ICL-1 onward |
|---|---|---|---|
| `d` | model width of the loop | 64 | 128 |
| heads | attention heads, head width 16 or 32 | 4 | 4 |
| `B` | unique blocks in the loop | 2 | 2 |
| `k` | loops in training | 4 | 4 (or sampled, ICL-2) |
| depth | `B × k` block applications | 8 | 8 |

At `d = 128` one block has roughly 200,000 parameters, so the loop holds about 0.4M parameters in
its in-context stage and the encoder and head add well under 0.1M. That is about 25 times smaller
than Tab-Loop's 10.4M, which is the point: a regime where Looptab can afford 8 seeds per arm.

## 3. Arms and controls

Every arm uses the same encoder, the same readout, the same prior stream, the same number of
optimiser steps and the same tables, unless the arm is explicitly a compute-matched variant.

| arm | in-context stage | params vs loop | depth vs loop | role |
|---|---|---|---|---|
| `icl_loop` | 2 blocks × 4 loops, tied, input injection | 1× | 1× | recurrent arm |
| `icl_untied_matched` | 8 unique blocks, width shrunk to match the loop's total parameters | 1× (±5%) | 1× | **clean tying control** (§4b, Q1); the arm the papers lack |
| `icl_untied_shallow` | 2 unique blocks, no loop | 1× | ¼ | Tab-Loop's "control" (Q2) |
| `icl_untied_deep` | 8 unique blocks at full width | ~4× | 1× | Tab-Loop's "baseline", a labelled ceiling like `untied_stack` (Q3) |
| `icl_untied_shallow_cm` | as `icl_untied_shallow`, trained for 4× the steps so it matches the loop's training FLOPs | 1× | ¼ | the compute-matched version of Tab-Loop's control, which sees more tables |

Notes on matching:

- `icl_untied_matched` shrinks the width from 128 to about 64 (block parameters scale with the
  square of the width, and there are 4 times as many blocks). It keeps 4 heads, so head width
  halves. The runner's existing budget audit (`budget_reference`, `budget_tol: 0.05`) applies
  unchanged, with `icl_loop` as the reference.
- Data matching is the default, because it holds everything except the architecture fixed.
  The compute-matched shallow control exists because Tab-Loop's own comparison was compute
  matched and its authors flag the 32% extra tables as a confound; running both lets us say which
  way that confound pushes.
- Deep supervision is a separate one-knob ablation (§5, ICL-3), not bundled into the loop arm.
  The default is the Tab-Loop and LoopICL choice: loss on the final pass only. A
  `icl_loop_ds` arm adds the mean loss over every pass.

### 3.1 The operator ablation (the "mixer versus flat" question on this axis)

CLAUDE.md §4 says to start from an update operator that matches the task's coupling structure and
to keep a control that removes the coupling. Here the coupling axis is query-to-context
attention, so the operator ablation is `icl_loop_pool`: the same loop, but each query sees the
context only through a mean-pooled summary of context tokens (a DeepSets-style learner) instead of
attention. If the loop's advantage survives in `icl_loop_pool`, it is not about attention over
rows. This runs in ICL-3 only.

### 3.2 Non-neural and per-table floors

These are evaluated on the same held-out tables, with no pretraining:

- majority class of the context rows;
- k-nearest neighbours on the standardised context (k = 5);
- L2-regularised logistic regression fitted to the context rows (closed-form Newton steps in
  torch, so no new dependency);
- a per-table MLP fitted to the context rows for a fixed number of steps.

On the linear prior the logistic floor is close to Bayes-optimal, and on the parity prior
the Bayes-optimal learner (majority vote over all parities consistent with the context) is
computable exactly for `d ≤ 12`; those give an absolute reference so that "the loop wins" can be
read against "how close is anyone to optimal".

## 4. Priors (the synthetic table generators)

Every table is a pure function of `(prior, prior_params, task_seed, sample_seed)`, following §3:
`task_seed` fixes the function (weights, informative bits, network), `sample_seed` fixes the rows,
and context and query rows of one table share the task seed and use disjoint row draws.
Pretraining draws task seeds from one integer range; evaluation uses a fixed suite of 2,048 tables
whose task seeds come from a disjoint range. That fixed suite is the config-level meta-test §8
asks for, and nothing is tuned on it; a separate 512-table validation suite from a third range is
used for any tuning.

| prior | function | difficulty dial | why |
|---|---|---|---|
| `icl_linear` | `y = 1[x·w + ε > 0]`, `x ~ N(0, Σ)` with Σ's eigenvalues spread over condition number κ | κ ∈ {1, 10, 100, 1000}; label noise | the mechanistic test: an iterative solver needs more steps as κ grows, and looped transformers are known to implement gradient-descent-like steps in context (Yang et al. 2023, arXiv 2311.12424) |
| `icl_parity` | `make_parity` with the table's task seed, k-sparse over d bits | k ∈ {1, 2, 3}, d = 8 | Looptab's Task A, the M4 depth result; known to be hard to learn in context (Bhattamishra et al. 2023, arXiv 2310.03016), so it is a stress test, not a headline |
| `icl_mlp` | a random 2-layer MLP with random activations, thresholded to `C` classes at its quantiles | width, number of informative features, classes | a generic smooth prior, the TabPFN default |
| `icl_tree` | a random axis-aligned decision tree of depth 2 to 6 | tree depth | irregular, axis-aligned targets with uninformative features, the Grinsztajn failure modes |

The pretraining mixture is equal parts `icl_linear`, `icl_mlp` and `icl_tree` with dials sampled
uniformly; `icl_parity` is pretrained only in a separate ICL-3 run because, if it does not learn,
it would only add noise to the main comparison. Held-out evaluation reports every prior and every
dial value separately, plus an out-of-range bin (for example κ = 10,000, tree depth 8) for the
difficulty-extrapolation question.

Rows are generated on the CPU in numpy with `np.random.default_rng`, in a background worker, a
batch ahead of the GPU. At the planned sizes (64 tables of at most 320 rows and 16 features) this
is well under a millisecond per batch, so the GPU is not starved.

## 5. Phases, configs and stopping rules

Each phase has a stopping rule, so the track can end cleanly with a null.

### ICL-0: feasibility (1 seed, about 1 GPU-hour, can run on CPU)

`icl_loop`, `icl_untied_matched`, `icl_untied_shallow` at `d = 64`, 5,000 steps, linear and MLP
priors only. Also measures seconds per step for each arm on the GPU, which replaces the estimates
in §7.

Stop if the loop does not beat the k-nearest-neighbour floor on `icl_linear` at κ = 1 by at least
5 accuracy points, or does not reach within 5 points of the logistic floor there; that would mean
the model or training recipe is broken, and fixing it comes before any comparison.

### ICL-1: the tying and depth comparison (Q1 to Q3)

All five arms of §3, 8 seeds, the mixed prior, 30,000 steps. Deltas reported:
`[icl_loop, icl_untied_matched]`, `[icl_loop, icl_untied_shallow]`,
`[icl_loop, icl_untied_shallow_cm]`, `[icl_loop, icl_untied_deep]`. Primary metric: mean query
accuracy over the held-out suite; also negative log-likelihood, and both per prior and per dial
value. A seed sets model initialisation and the pretraining table stream; the held-out suite is
the same for every seed, so the paired sign test is over seeds as everywhere else in the repo.

Stop the track (report and close) if Q2 is null, because then there is no depth effect for the
loop to be an efficient form of, and every later phase presupposes one.

### ICL-2: test-time loops (Q4)

Train loop variants with the loop count sampled per batch from U{2, ..., 6} (Tab-Loop's stage-2
style), 8 seeds each:

- `icl_loop_var` (α = 1, input injection);
- `icl_loop_var_alpha` (α = 1/L, LoopICL's extrapolation setting);
- `icl_loop_var_noinj` (α = 1, no input injection).

Evaluate each at test loop counts `k' ∈ {1, 2, 4, 6, 8, 12, 16, 24}`, which reaches 4 times the
trained maximum. The equal-compute non-loop alternative is the `icl_untied_matched` model from
ICL-1 evaluated as an ensemble over `m` random row orders and feature permutations, with `m`
chosen so that its inference FLOPs equal the loop's at each `k'`. The claim "more loops help" is
accepted only if the loop at `k'` beats that ensemble at equal compute (the §11.2 #23 rule
carried over: always include the best non-loop way to spend the same compute).

### ICL-3: mechanism and ablations (Q5 and §8)

- Per-pass decoding on `icl_linear`, binned by κ: the pass at which accuracy peaks, per κ. Q5 is
  supported if the peak pass grows with κ and the in-range κ trend continues to κ = 10,000.
- Optional probe: compare the loop's pass-t prediction with logistic regression after t steps of
  gradient descent on the same context (agreement rate), which asks whether the loop's passes look
  like solver iterations.
- Deep supervision ablation: `icl_loop_ds` against `icl_loop`, one knob.
- Operator ablation: `icl_loop_pool` against `icl_loop` (§3.1).
- Parity: a separate pretraining run on `icl_parity` with `icl_loop`, `icl_untied_matched` and
  `icl_untied_shallow`, to connect to M4. If no arm beats chance at k = 2, report that and drop it.

### ICL-4: optional extensions (only if ICL-1 or ICL-2 is positive)

- A two-axis block (attention across columns inside the loop, LoopICL style), which adds the
  cell axis the mixer already uses to the row axis.
- Transfer to vendored real tables: single binary label columns of `yeast` and `scene` as
  in-context tasks, context sampled from the training fold. This stays network-free under §9.4.
- A learned exit gate as in LoopICL, but only after Q4 shows extra loops help at all; M23 found
  that halting is adaptive but buys nothing when the loop has no headroom.

## 6. Code changes

The existing runner trains one model per task instance with epochs over a fixed row dataset.
In-context pretraining is step-based over a stream of tables, so it gets its own small entry point
that reuses the repo's records, statistics and budget audit instead of being forced into
`run_point`. Nothing in the existing training or model code changes, so every committed result
stays bit-identical.

### 6.1 New files

| path | contents |
|---|---|
| `src/looptab/data/icl_priors.py` | `sample_table(prior, params, task_seed, sample_seed, n_ctx, n_qry)` for the four priors; `TableStream` (a seeded iterator of padded batches, with a background worker); `make_eval_suite(cfg)` for the fixed held-out and validation suites |
| `src/looptab/models/icl.py` | `RowEncoder`, `ICLBlock`, `ICLLoop` (`n_blocks`, `n_loops`, `inject`, `alpha`, `deep_supervision`, `context_op ∈ {"attn", "pool"}`), `ICLUntied` (`depth`, `width`), `ICLUntiedMatched` (width solved to the loop's budget with the same nearest-match search as `UntiedStackMatched`), and `count_params` helpers |
| `src/looptab/train/icl_train.py` | step-based meta-training: AdamW with cosine decay, optional AMP (uniform across arms, as §11.3 requires), loop-count schedule (`fixed` or `uniform{lo,hi}`), final-pass or all-pass loss, checkpoint every 2,000 steps with resume |
| `src/looptab/eval/icl_eval.py` | evaluation on a fixed suite with per-pass decoding, the test-loop grid, the permutation-ensemble control, and the floors of §3.2 |
| `src/looptab/icl_run.py` | entry point: `python -m looptab.icl_run --config <yaml> [--seed N] [--resume]`; writes the same record shape as `run.py` (`config`, `metrics`, `seed`, `git_sha` with the `-dirty` marker) and calls the existing `delta_report` and budget audit |
| `configs/experiments/icl0_feasibility.yaml`, `icl1_tying.yaml`, `icl2_test_loops.yaml`, `icl3_mechanism.yaml`, `icl3_parity.yaml` | one file per phase |
| `tests/test_icl_priors.py`, `tests/test_icl_models.py`, `tests/test_icl_train.py` | see §6.4 |

### 6.2 Changes to existing files

- `src/looptab/config.py`: an `ICLExperimentConfig` model (prior mixture, table sizes, steps,
  loop schedule, eval suite sizes, arms, deltas, `budget_reference`, `budget_tol`,
  `budget_ceiling`, seeds), with the same meaning for the budget fields as in `ExperimentConfig`. Kept separate from `ExperimentConfig` so
  the existing schema and its validators are untouched.
- `src/looptab/registry.py`: register the `icl_*` arm names in a separate `ICL_MODEL_REGISTRY`, so
  the row-wise runner cannot accidentally load them.
- `src/looptab/run.py`: no behavioural change. `_git_sha` and the budget audit are imported from
  it, or moved to a small shared module if the import is awkward.
- `CLAUDE.md` §11 and `results/LOG.md`: updated when ICL-0 lands, as §10.7 asks.

### 6.3 Config sketch (ICL-1)

```yaml
# ICL-1: tying versus depth in a tiny in-context learner over rows (Q1 to Q3).
prior:
  mixture: {icl_linear: 1.0, icl_mlp: 1.0, icl_tree: 1.0}
  icl_linear: {kappa: [1, 10, 100, 1000], label_noise: [0.0, 0.1]}
  icl_mlp: {hidden: [8, 32], n_informative: [2, 16], n_classes: [2, 4]}
  icl_tree: {depth: [2, 6], n_classes: [2, 4]}
table: {d_max: 16, c_max: 4, n_ctx: [32, 256], n_qry: 64}
train:
  steps: 30000
  batch_tables: 64
  lr: 3.0e-4
  weight_decay: 1.0e-4
  warmup_steps: 1000
  device: cuda
  amp: true            # uniform across arms; time it in ICL-0 first (§11.3)
  checkpoint_every: 2000
eval:
  suite_task_seed_start: 1000000   # disjoint from the pretraining range
  suite_tables: 2048
  val_task_seed_start: 2000000
  val_tables: 512
  extra_bins: {icl_linear: {kappa: [10000]}, icl_tree: {depth: [8]}}
arms:
  - {name: icl_loop, width: 128, heads: 4, n_blocks: 2, n_loops: 4, inject: true}
  - {name: icl_untied_matched, heads: 4, depth: 8}            # width solved to the loop's budget
  - {name: icl_untied_shallow, width: 128, heads: 4, depth: 2}
  - {name: icl_untied_shallow, label: icl_untied_shallow_cm, width: 128, heads: 4, depth: 2,
     steps_multiplier: 4}
  - {name: icl_untied_deep, width: 128, heads: 4, depth: 8}
deltas:
  - [icl_loop, icl_untied_matched]
  - [icl_loop, icl_untied_shallow]
  - [icl_loop, icl_untied_shallow_cm]
  - [icl_loop, icl_untied_deep]
budget_reference: icl_loop
budget_tol: 0.05
budget_ceiling: [icl_untied_deep]   # deliberately ~4x the loop's parameters; exempt from the audit
seeds: [0, 1, 2, 3, 4, 5, 6, 7]
parallel_workers: 2
results_dir: results
```

### 6.4 Tests (written before the first GPU run)

1. **Prior determinism** (§5.8): the same `(prior, params, task_seed, sample_seed)` gives
   identical bytes; context and query rows of one table share the function; train and eval task
   seed ranges never overlap.
2. **No query leakage:** changing one query row's features or the hidden query labels leaves
   every other query's logits unchanged, and the model never receives query labels.
3. **No standardisation leakage:** context statistics are computed from context rows only.
4. **Tying sanity:** an `ICLLoop` with `B` blocks and `k` loops gives the same output as an
   `ICLUntied` of depth `B × k` whose blocks are copies of the loop's blocks in order (with
   injection switched off on both, or replicated in the untied model).
5. **Budget:** `ICLUntiedMatched` lands within ±5% of `ICLLoop`'s parameter count for every width
   in the configs.
6. **Per-pass readout shape and the loop schedule:** sampled loop counts stay in range and are
   seeded.
7. **Resume:** a run stopped at a checkpoint and resumed produces the same final weights on CPU as
   an uninterrupted run.
8. **Tiny end-to-end on CPU:** 50 steps of `icl0_feasibility.yaml` at `d = 16` runs and writes a
   record, so the GPU machine never discovers a plumbing bug.

## 7. Compute estimates

These are estimates from a FLOP count, not measurements. ICL-0 measures the real seconds per step
on the GPU machine, and the table should be redone with those numbers before ICL-1 is launched.

Cost model at the ICL-1 size: 64 tables of up to 320 tokens (mean about 210 with `n_ctx` sampled),
`d = 128`, depth 8. Dense layers are about 24·d² FLOPs per token per block, attention about
4·n_ctx·d per token per block, and backward is about twice forward. That is roughly 1.5e11 FLOPs per
training step. On the repo's RTX 2070 (8 GB) with AMP, at a realistic 3 to 5 TFLOP/s effective for
models this small, that is 0.03 to 0.05 seconds per step, and 30,000 steps take roughly 15 to 25
minutes per arm and seed. Two runs fit on the card at once (`parallel_workers: 2`), which the
estimates below do not count, so they are conservative.

| phase | runs | GPU-hours on an RTX 2070 (estimate) |
|---|---|---|
| ICL-0 feasibility | 3 arms × 1 seed, 5,000 steps at d = 64, plus timing | about 1 |
| ICL-1 tying and depth | 5 arms × 8 seeds (the shallow arm and the narrow matched arm cost a quarter to a half of the loop; the compute-matched arm costs the same as the loop) | 10 to 15 |
| ICL-2 test-time loops | 3 loop variants × 8 seeds, plus the evaluation grid and the permutation ensembles | 10 to 14 |
| ICL-3 mechanism | deep supervision and pool ablations (16 runs), parity pretraining (3 arms × 8 seeds) | 12 to 18 |
| ICL-4 (optional) | two-axis block and real-table transfer | 10 to 20 |
| **total for ICL-0 to ICL-3** | | **about 35 to 50** |

A newer card (an RTX 4090 or an A100) should be roughly 3 to 4 times faster on this workload.

## 8. Runnable commands for the GPU machine

These will work once the code in §6 exists; until then they define the interface the
implementation must meet.

```bash
# one-time setup on the GPU machine
uv sync --extra gpu --extra dev
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
uv run pytest -q tests/test_icl_priors.py tests/test_icl_models.py tests/test_icl_train.py

# ICL-0: feasibility and timing (one seed)
uv run python -m looptab.icl_run --config configs/experiments/icl0_feasibility.yaml --seed 0

# ICL-1: all arms, all seeds (resumable; rerun the same command after an interruption)
uv run python -m looptab.icl_run --config configs/experiments/icl1_tying.yaml --resume

# ICL-2 and ICL-3
uv run python -m looptab.icl_run --config configs/experiments/icl2_test_loops.yaml --resume
uv run python -m looptab.icl_run --config configs/experiments/icl3_mechanism.yaml --resume
uv run python -m looptab.icl_run --config configs/experiments/icl3_parity.yaml --resume
```

On Windows, the same commands run from PowerShell; `run.py` already forces UTF-8 output, and
`icl_run.py` must do the same (§11.3, the encoding bug that silently dropped Δ lines).

## 9. How each outcome would be read

| result | reading |
|---|---|
| Q1 tie, Q2 positive, Q3 tie | Tab-Loop's claim reproduces at tiny scale, and the mechanism is depth at a fixed parameter count; tying is parameter efficiency, consistent with §11.2 #7. A clean, useful confirmation. |
| Q1 positive | Tying helps beyond depth and capacity in in-context learning: a third scoped exception to §11.2 #7, and the first on a non-synthetic-structure axis. Check it against the compute-matched shallow arm and the deep-supervision ablation before believing it. |
| Q1 negative, Q3 negative | Tying costs accuracy at fixed depth; the loop is only a cheaper approximation. Report plainly. |
| Q2 null | No depth effect at this scale: the tiny regime cannot test the papers' claim. Stop and report; scale is the confound, not the loop. |
| Q4: more loops help but the permutation ensemble matches them | Test-time loops are one way among several to spend inference compute, as with the rollout control in M37. |
| Q4: more loops beat the ensemble, and Q5 shows the best loop count growing with κ | The strongest possible outcome: adaptive, algorithm-like depth in a tabular in-context learner, with controls the papers lack. |

## 10. Risks

- **The tiny model may not learn in context at all within 30,000 steps.** ICL-0 exists to find out
  for about one GPU-hour.
- **Width-shrunk untied controls train differently.** Tab-Loop needed a gentler recipe for its
  deeper untied models. Use the same recipe for every arm by default, and if an arm diverges, rerun
  every arm with the gentler recipe rather than only the failing one, so the recipe never differs
  between arms.
- **Parity may be unlearnable in context** at any size we can afford; it is quarantined in its own
  run for that reason.
- **Results at 0.4M parameters may not transfer to 10M.** The track tests the mechanism the papers
  claim, not their benchmark numbers, and should be described that way.

## 11. References

- Tab-Loop: Recurrent In-Context Learning for Tabular Foundation Models, arXiv 2610.14998.
- LoopICL: Looping a single transformer block to solve tabular tasks, arXiv 2609.36108.
- TabICLv2, arXiv 2602.11139 (the base Tab-Loop loops).
- Yang, Lee, Nowak and Papailiopoulos, Looped Transformers are Better at Learning Learning
  Algorithms, ICLR 2024, arXiv 2311.12424.
- Bhattamishra, Patel, Blunsom and Kanade, Understanding In-Context Learning in Transformers and
  LLMs by Learning to Learn Discrete Functions, ICLR 2024, arXiv 2310.03016.
- The project literature review of December 2026 (a Claude Doc linked from the project, not in the
  repository), item 3.
