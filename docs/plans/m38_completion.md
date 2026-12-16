# M38 completion plan: answer-state resampling, a learned selection head, and one data-scaling point

Status: DESIGN ONLY. Nothing in this document has been run. It is written so that a session on a
machine with a CUDA GPU can implement and run it without other context. Read `CLAUDE.md` and
`results/log/m38.md` first.

## 1. Where M38 stands and what is left

M38 is the test-time compute track on 9×9 Sudoku. Two parts are done (`results/log/m38.md`,
`CLAUDE.md` §11.2 #24 and #25):

- **M38a** established the baseline. The tied `trm_mixer` reaches cell accuracy 0.848 and exact
  match (EM) 0.061 at 30 clues, and 0.767 / 0.009 at 26 clues, with train accuracy 1.000. The
  limit is generalisation, not fitting.
- **M38b** showed that the way to spend test-time compute is K noisy samples with whole-grid
  selection, not more deterministic loops. With training noise (sigma 0.3), K = 32 samples at
  R = 16 loops and sampling sigma 0.4 reach EM 0.809 / 0.605 with an exact Sudoku verifier and
  0.730 / 0.531 with confidence selection (no rules), against 0.522 / 0.280 for the deterministic
  loop at the same number of loop steps (R' = 512). All 8/0.

`CLAUDE.md` §11.3 listed four open items: learned memory tokens, a learned selection head
(Q-head), a second training-noise level, and one data-scaling point. The December 2026 literature
review added a fifth that is more directly relevant than memory tokens: **answer-state resampling**
(Illouz, "Resample the Answer: Where to Spend Test-Time Compute in Recursive Reasoning",
arXiv 2610.16427). This plan finishes M38 with three experiments:

| Part | Question | Depends on |
|---|---|---|
| M38c | Does restarting from a resampled answer state beat M38b's per-step latent noise at equal compute? | checkpoints (§4) |
| M38d | Does a learned selection head beat confidence selection without a verifier? | checkpoints, calibration split |
| M38e | How much of the remaining error does 4× more training data remove, and does the test-time gain survive it? | separate training run |

Learned memory tokens (previously named M38c in `CLAUDE.md` §11.3) are deferred to a later
milestone and renamed M38f, so that the three parts above can use consecutive letters. The second
training-noise level is folded into M38e as a cheap secondary arm (§7.3).

## 2. What the answer-state resampling paper does, and how it maps onto this repo

### 2.1 The paper (GAR, "gated answer resampling")

TRM keeps two latent states per cell: an answer state y, which is decoded into the output, and a
reasoning state z, which is never decoded. The paper argues that a failed trajectory carries its
failure in y, so test-time compute should go into new answer states rather than into perturbing z.
The procedure, applied to existing TRM checkpoints with no training:

1. Run the normal pass (one block of 16 supervision steps).
2. Read the model's halting logit q̂. If q̂ ≥ 0, commit the decoded grid.
3. Otherwise restart: reset z (and the given cells of y) to their initial vectors and, for every
   fillable cell i, set `y_i = ||y_init|| * eps_i / ||eps_i||` with `eps_i ~ N(0, I_d)`. Run one
   more block and gate again. Stop at the first retry with q̂ ≥ 0, or after R retries (default 16,
   also 64), and fall back to the retry with the highest q̂.
4. Compute is counted in blocks per puzzle, charging only puzzles that are not yet committed.

Reported results: Sudoku-Extreme 85.9% → 99.4% (R = 64, 2.03 blocks per puzzle), and on the
paper's ablation table, resampling y beats resampling z (98.27 vs 96.97 at 16 retries) and beats
Probabilistic TRM, which perturbs z at every step (96.93), at much lower compute. A "continue"
variant (keep z, resample y) is about equal to restarting. The halting head is a linear head trained
at every step with binary cross-entropy against "is the decoded grid exactly right", with weight
0.5 next to the task loss.

### 2.2 The mapping onto `TRMMixer`, and the differences that matter

`TRMMixer.forward` (`src/looptab/models/mixer.py`) carries a per-cell latent `z` of size
`latent_dim` (370 here) and a per-cell answer `a`, which is the 9-class logit vector from the
shared readout, `a = readout(z)`. Each step sees `[x_cell, z, a]`. `forward(..., init_state=(z, a))`
already lets a caller start from any state, so resampling needs no change to the model.

Three differences from TRM decide how the experiment must be built and why it could give a null:

1. **Our answer state is 9 logits, not a d-dimensional embedding.** In TRM, y has its own update
   network and can hold information that z does not. In our mixer, `a` is a fixed function of the
   previous `z`, so "the failure lives in the answer state" cannot be separated from "the failure
   lives in z" in the same way. A restart with `z = z0` and a random `a` on blank cells is still a
   valid and diverse initial condition, and it is the closest analogue. A null result here would
   be informative about that architectural difference, not only about the method.
2. **Our initial answer state is all zeros**, so the paper's `||y_init||` scale is zero. The scale
   `c` of the resampled `a` must be chosen. This plan sets it relative to the trained model's own
   answer logits (§5.2) and fixes it on the pilot seed before the main seeds run.
3. **We have no halting head.** `trm_mixer` has never had one; ACT (`use_act`, M23) exists only on
   the flat `trm`. The gate needs a learned head, which is M38d. M38c therefore reports an
   ungated version (K restarts plus whole-grid selection, directly comparable to M38b) as its
   headline, and the gated sequential version as a secondary result once M38d has produced a head.

## 3. Shared conventions for all three parts

- **Task.** `sudoku`, size 9, `n_givens` ∈ {30, 26}, `n_test` 500, the M38a data seeds
  (`task_seed = 42 + seed`, train sample seed `1 + 100*seed`, test sample seed `2 + 100*seed`,
  exactly as `noise_k_select.py` reconstructs them).
- **Seeds.** Seed 0 is the pilot for every new hyperparameter (as in M38b). Seeds 1–8 are the
  reported seeds. With 8 seeds, 8/0 gives the two-sided exact sign test p = .0078 (`CLAUDE.md` §5).
- **Recipe.** Unchanged from M38a/M38b: 100 epochs, lr 1e-3, weight decay 1e-4, batch 256, AMP on
  every arm, `deep_supervision: true`, R = 8 trained steps, widths from
  `configs/experiments/m38a_sudoku9_baseline.yaml`, budget within ±5% of `ff_matched` as in M38b.
  AMP is not bit-identical, so set it uniformly across arms and do not switch on `speed: auto`.
- **Metric.** Whole-grid exact match is the headline; cell accuracy is always reported next to it.
  Every result is a paired Δ against a named control with the sign count and p value. No lone
  numbers.
- **Verifier and verifier-free numbers are reported separately.** On this task a zero-violation
  grid that keeps the givens is the unique solution, so violation selection equals pass@K. Any
  method that uses the violation count is a "with verifier" result. The verifier-free numbers
  (confidence, Q-head) are the ones that would transfer to tasks without a checker.
- **Compute unit.** One block = one run of R = 16 loop steps over a puzzle. M38b's headline cell
  (K = 32 samples at R = 16) costs 32 blocks per puzzle; its deterministic control (R' = 512) also
  costs 32 blocks.

## 4. Train once, save checkpoints, evaluate many times

M38b trained and evaluated inside one script and kept no weights. Every part of this plan needs
the same trained models evaluated in several ways, so the first step is a training script that
saves checkpoints. This separates the expensive GPU step from cheap, repeatable evaluation and
lets later analyses reuse the models without retraining.

**New file `experiments/m38_ttc/common.py`.** Move the reusable parts of `noise_k_select.py` into
it without changing their behaviour: the noise hooks, `_patch_runner`, `_units`, `violations`,
`sample`, `strategies`, `git_sha`, and the split reconstruction. `noise_k_select.py` then imports
them. Rerunning M38b's seed-0 pilot command afterwards must reproduce the committed pilot summary
CSV to rounding, which is the check that the refactor changed nothing.

**New file `experiments/m38_ttc/train_ckpt.py`.** Trains the arms for one `(n_givens, n_train,
seed)` through `runner.run_point` (same patches as M38b), then saves to
`results/.m38_ckpt/<tag>/g<n_givens>_n<n_train>_s<seed>/`:

- `<arm>.pt`: the `state_dict` plus the resolved `ModelConfig` and the training sigma;
- `main.json`: the runner's main evaluation per arm (accuracy, EM, train accuracy, parameter count);
- the git SHA from `common.git_sha()`, which marks a dirty tree.

Arms trained at `n_train = 4000` for every seed 0–8 and both difficulties:

| Arm label | Base arm | Training noise | Used by |
|---|---|---|---|
| `trm_mixer` | `trm_mixer` | 0 | M38c, M38d |
| `trm_mixer_noise0.3` | `trm_mixer` | 0.3 | M38c, M38d (headline arm) |
| `untied_mixer_matched_noise0.3` | `untied_mixer_matched` | 0.3 | tying control for M38c |
| `ff_matched` | `ff_matched` | 0 | main-evaluation control |

`.gitignore` gains `results/.m38_ckpt/` and `results/.m38_cache/`. A mixer checkpoint is about
1.3 MB, so the full set is well under 1 GB.

Because the data seeds and recipe match M38b, `trm_mixer` and `trm_mixer_noise0.3` at seeds 1–8
should reproduce M38b's main-evaluation rows to within AMP rounding (for example, noise-trained
mixer accuracy 0.878 at 30 clues). That comparison is the first sanity check after training.

## 5. M38c: answer-state resampling

### 5.1 Question

At equal compute, does diversity from a **resampled initial answer state with a deterministic
loop** beat M38b's diversity from **per-step latent noise**? And does resampling the answer beat
resampling the latent, as the paper reports for TRM?

### 5.2 Test-time strategies

All strategies run on the same checkpoint, at R = 16 steps per block, with a seeded
`torch.Generator` so that draw k is identical whatever the total budget (the paper's "the first r
retries of a run are the R = r run" property, which makes the K curve nested).

| Name | Initial state | Within-run noise | Notes |
|---|---|---|---|
| `det` | `z0`, `a = 0` | none | M38b deterministic control; R' up to 16·64 = 1024 |
| `step_noise` | `z0`, `a = 0` | sigma 0.4 after each RMSNorm | M38b's recipe, re-run on these checkpoints |
| `gar_a` | `z0`; `a_i = c_a * eps_i/||eps_i||` on blank cells, `a = 0` on givens | none | the paper's method, mapped (§2.2) |
| `gar_z` | `z_i = c_z * eps_i/||eps_i||` on blank cells, `z0` on givens; `a = 0` | none | the paper's "resample z" ablation |
| `gar_a_cont` | keep the final `z` of the base pass; resample `a` on blanks as in `gar_a` | none | the paper's "continue" variant |
| `gar_a_step_noise` | as `gar_a` | sigma 0.4 | do the two sources of diversity add? |

Scales. `c_a_ref` is the median per-cell L2 norm of the final-step answer logits on blank cells,
and `c_z_ref` the median per-cell norm of the final-step `z`, both measured on the calibration
split (§6.3) for each checkpoint. The pilot (seed 0, 30 clues, noise-trained mixer) tries
`c = {0.5, 1, 2} × ref` for `gar_a` and `gar_z` and picks one multiplier for each by verifier EM at
K = 32. A second pilot-only variant replaces the Gaussian direction in `a` with a scaled one-hot of
a random digit (`c_a * onehot(u)`, `u` uniform over 1..9); keep it only if it beats the Gaussian
version on the pilot. The chosen settings are written into the analysis script before seeds 1–8
are evaluated.

Selection over K draws uses M38b's `strategies()` unchanged: `violation` (verifier), `confidence`
(mean log max-probability), `vote`, and `oracle`. M38d adds `qhead`.

### 5.3 Controls

- **Compute-matched deterministic loop** (`det` at R' = 16·K): does any diversity help beyond
  running longer?
- **`step_noise` at the same K and R** on the same checkpoint: the decisive comparison, because it
  is the recipe M38c must beat.
- **Untied mixer, same strategies at R = 8** (it cannot run past its 8 blocks): is the gain a
  property of the tied loop? `UntiedMixer.forward` has no `init_state` argument today; add one,
  off by default, applied as the input state of block 0, and test that the default path is
  unchanged.
- **`ff_matched`** has no state to resample and gets EM 0 under sampling (M38b), so it appears
  only in the main-evaluation table. Say so in the write-up rather than leaving it out silently.

### 5.4 Pre-registered headline and secondary results

- **Headline H1.** Noise-trained mixer, 30 clues, R = 16, K = 32, confidence selection:
  `Δ = EM(gar_a) − EM(step_noise)`, paired over seeds 1–8, two-sided sign test. Confidence
  selection is the headline because the verifier-free number is the one that transfers; the
  verifier version of the same Δ is reported directly beside it.
- **H1b.** Same cell: `Δ = EM(gar_a) − EM(gar_z)` (answer versus latent, the paper's ablation).
- **Secondary.** The 26-clue replication of H1 and H1b; both K curves (K = 1, 2, 4, …, 64) for all
  strategies; `gar_a_cont` and `gar_a_step_noise`; the plain (not noise-trained) mixer, which tests
  whether resampling can replace training noise; the untied control.
- **Gated sequential version (after M38d).** Base pass, then up to 64 `gar_a` retries, committing
  at the first retry the gate accepts and falling back to the highest gate score. Gates: the M38d
  Q-head (threshold fixed on the calibration split), a confidence threshold calibrated the same
  way, and the verifier (zero violations) as the with-verifier version. Report EM against mean
  blocks per puzzle, the share of correct base-pass grids that the gate wrongly reopens, and the
  share of wrong grids it wrongly commits.

### 5.5 What each outcome would mean

- `gar_a` ≥ `step_noise`: the paper's finding transfers even though our answer state is only the
  logits, and the cheaper recipe (no noise inside the run) should become the default for the
  remaining Sudoku work.
- `gar_a` < `step_noise` but > `det`: initial-state diversity helps but per-step noise is the
  better source on this architecture. This would be consistent with difference 1 in §2.2.
- `gar_a` ≈ `det`: the deterministic loop washes out its initial answer (the logits are recomputed
  from `z` after one step). This is a plausible null for our architecture and should be reported
  plainly.

## 6. M38d: a learned selection head (Q-head)

### 6.1 Question

Can a learned head that predicts "this sampled grid is exactly right" select better than the
model's own confidence, without access to the Sudoku rules?

### 6.2 Why the head must be trained on held-out puzzles

The mixer reaches train accuracy 1.000 (M38a), so on the training puzzles the final grid is almost
always exactly right. A head trained jointly on the training set, as in TRM, would see almost only
positive labels at the final step and would learn "late step means correct" rather than "this grid
is correct". The primary head is therefore trained **post hoc on a separate calibration split**,
with the backbone frozen. A TRM-faithful joint head is kept as an optional secondary arm (§6.6)
precisely to test whether this concern is real.

### 6.3 The calibration split

For each seed and difficulty, generate `n_cal = 2000` new puzzles with sample seed `3 + 100*seed`.
This seed family does not collide with the train (`1 + 100*seed`) or test (`2 + 100*seed`) families
for seeds 0–8. The analysis script must also assert that no calibration puzzle appears in the train
or test split (exact row match on the puzzle encoding). Generation cost is small: about 2.3 seconds
per 200 puzzles at 26 clues on a cloud container CPU, so about 25 seconds per split.

On the calibration split, draw K = 32 samples per puzzle with the M38b headline recipe (R = 16,
sigma 0.4) and, separately, with the chosen `gar_a` recipe. Each sample is one training example for
the head, labelled 1 if its decoded grid equals the solution. That gives 64,000 examples per recipe
per checkpoint, with positive rates near the K = 1 EM of 0.38 (30 clues) and 0.15 (26 clues), so
both classes are well populated.

### 6.4 Head architecture and features

The head sees only what the model produced, never the rules:

- **Latent features:** the final-step `z` pooled over the 81 cells by mean and by max
  (2 × 370 values), and the same pooling over blank cells only (another 2 × 370).
- **Confidence features:** mean and minimum over cells of the log max-probability, and the mean
  per-cell entropy (3 values).

Model: a two-layer MLP (hidden 128, GELU, dropout 0.1) giving one logit, trained with binary
cross-entropy and AdamW (lr 1e-3, weight decay 1e-4) for at most 50 epochs, with early stopping on
a 20% split of the calibration **puzzles** (split by puzzle, not by sample, so that the K samples of
one puzzle never sit on both sides). Training takes seconds per checkpoint.

New file `experiments/m38_ttc/qhead.py`: collect features and labels on the calibration split, fit
the head, save it next to the checkpoint as `qhead_<recipe>.pt`, and expose
`score(model, head, X, samples) -> (K, N)` for the selection code.

### 6.5 Controls and metrics

- **Confidence selection** (no training): the number to beat.
- **Calibrated confidence:** a logistic regression on the three confidence features only, fitted
  on the same calibration data. This separates "the head learned something from the latent" from
  "the head merely recalibrated the confidence scalars". If the full head does not beat this
  control, the latent features add nothing.
- **Verifier and oracle** as upper references.
- **Extra-data fairness control.** The head uses 2,000 extra labelled puzzles. A noise-trained
  mixer trained on 6,000 puzzles (4,000 + 2,000) uses the same labels to train the backbone
  instead. This arm is trained in M38e (§7.3) and evaluated with confidence selection. If it
  matches the Q-head, the honest reading is "labels are worth the same either way".

Metrics: selected EM and cell accuracy at K ∈ {1, …, 32}; the AUROC of each score against
per-sample exact match on the test split (how well it ranks right versus wrong grids); and, for the
gate, the false-commit rate and the reopen rate at the chosen threshold. The threshold for the
gated use in §5.4 is the smallest value whose precision on the held-out calibration puzzles is at
least 0.99.

### 6.6 Optional: a jointly trained head (TRM-faithful)

Add an opt-in `q_head: bool = False` to `TRMMixer` (a `Linear(latent_dim, 1)` on the cell-mean of
`z`, built only when the flag is on, so the default parameter order and forward are byte-identical)
and an opt-in `ModelConfig.q_loss_weight` (default 0). When the weight is positive, the standard
eager training path adds `q_loss_weight * BCE(q_t, 1[decoded grid at step t is exact])`, averaged
over the deep-supervision steps, with the label computed under `no_grad`. Support only the standard
eager path and AMP. Raise loudly for `cuda_graph`, microbatching, and the DS/ACT routines, following
the existing guard pattern in `run.py`. Train one extra arm per seed, `trm_mixer_noise0.3_q`, with
weight 0.5 as in the paper, and compare its selection and gating against the post-hoc head. Tests:
the flag off reproduces the default model bit-for-bit; the label is exactly the exact-match
indicator; the guards raise.

This arm is secondary and can be skipped if GPU time is short. Its expected result, given §6.2, is
that the joint head is poorly calibrated on test puzzles.

### 6.7 Pre-registered headline

- **Headline H2.** Noise-trained mixer, 30 clues, `step_noise` recipe (R = 16, sigma 0.4), K = 32:
  `Δ = EM(qhead) − EM(confidence)`, paired over seeds 1–8.
- **H2b.** Same cell: `Δ = EM(qhead) − EM(calibrated confidence)`.
- **Secondary.** 26 clues; the `gar_a` recipe; the AUROC table; the gated sequential results in
  §5.4; the joint head.

## 7. M38e: one data-scaling point

### 7.1 Question

M38a found that the mixer fits 4,000 training puzzles perfectly and still makes 12 to 19 cell
errors per test grid, so the limit is generalisation. With 4× more puzzles, how much does the
deterministic model improve, and how much of the test-time gain from M38b to M38d remains? If more
data closes most of the gap, test-time compute is a substitute for data here; if the gains add, it
is a complement.

### 7.2 Design

`n_train = 16000` (4×), everything else unchanged, including 100 epochs. Holding epochs fixed means
the 16k arm also takes 4× more optimizer steps. This is the standard data-scaling comparison and is
stated as a caveat; an update-matched version (25 epochs at 16k) is a cheap secondary arm if time
allows, and the two together separate "more data" from "more steps".

### 7.3 Arms (seeds 1–8, both difficulties; no pilot is needed because nothing is tuned)

| Arm | n_train | Notes |
|---|---|---|
| `trm_mixer_noise0.3` | 16000 | headline |
| `untied_mixer_matched_noise0.3` | 16000 | tying control at scale |
| `ff_matched` | 16000 | main-evaluation control |
| `trm_mixer_noise0.3` | 6000 | the M38d fairness control (§6.5) |
| `trm_mixer_noise0.1` | 4000 | optional: the second training-noise level from §11.3 |

The 4,000-puzzle arms come from the §4 checkpoints, trained on the same seeds, so every comparison
is paired by seed. Note that a larger training split drawn with the same sample seed shares its
first 4,000 puzzles with the smaller one only if the generator draws puzzles sequentially from one
stream. Check this in `make_sudoku` before relying on it; it is a property worth reporting, but the
design does not depend on it.

Evaluation reuses the M38c/M38d tooling on the new checkpoints: main evaluation at R' = 8, the
deterministic over-unrolling curve, the M38b headline cell (`step_noise`, K = 32, R = 16) with
violation, confidence and Q-head selection, and the `gar_a` cell if M38c found it useful. The
Q-head for a 16k checkpoint is fitted on that checkpoint's own calibration split.

### 7.4 Pre-registered headline

- **Headline H3.** Noise-trained mixer, both difficulties, main evaluation at R' = 8:
  `Δ = metric(n=16000) − metric(n=4000)` for cell accuracy and EM, paired over seeds 1–8.
- **H3b.** The interaction: `[EM(best verifier-free selection) − EM(det, R'=512)]` at 16k minus the
  same quantity at 4k. A negative value means more data shrinks the test-time gain.
- **Secondary.** The fairness control (6k with confidence versus 4k with the Q-head); tying at
  scale; the update-matched arm; the second noise level.

## 8. Implementation plan

Order matters: the refactor must be proven to change nothing before anything new is trained.

1. **Refactor.** Create `experiments/m38_ttc/common.py` and make `noise_k_select.py` import from
   it. Rerun the M38b pilot at seed 0 and diff the summary CSV against
   `results/m38b_pilot_g30_20261024T175917_summary.csv`.
2. **Untied `init_state`.** Add the off-by-default argument to the untied mixer's forward, with a
   unit test that the default output is unchanged.
3. **Checkpoint training.** `experiments/m38_ttc/train_ckpt.py` (§4) and the `.gitignore` lines.
4. **Resampling.** `experiments/m38_ttc/resample.py` with the strategies in §5.2, the scale
   measurement, a nested seeded draw per sample index, and the compute accounting. Unit tests in
   `tests/test_m38_resample.py`: given cells are never perturbed; the resampled per-cell norm
   equals `c`; draw k is identical for budgets K and 2K; `gar_a` with `c = 0` reproduces `det`
   exactly; `violations` returns 0 on a known solution and counts a single swapped pair correctly.
5. **Q-head.** `experiments/m38_ttc/qhead.py` (§6.4), with the calibration-split generator and the
   disjointness assertion, plus tests for the puzzle-level train/validation split.
6. **Evaluation driver.** `experiments/m38_ttc/evaluate_ckpt.py` loads a checkpoint directory and
   runs any subset of {det, step_noise, gar_*, qhead fitting, gated} and writes a JSON record
   (gitignored) and a tracked summary CSV with per-seed values, in the same column layout as
   M38b's summaries, so that `analyse.py` keeps working.
7. **Analysis.** Extend `experiments/m38_ttc/analyse.py` with the H1, H1b, H2, H2b, H3 and H3b
   tables and sign tests (reuse `looptab.eval` `delta_report` / `sign_test_robust` where the data
   shapes allow).
8. **Optional joint head** (§6.6), only after steps 1–7 work.
9. **Write-up.** Append M38c, M38d and M38e sections to `results/log/m38.md`, update the M38 row in
   `results/LOG.md`, and update `CLAUDE.md` §11.2 and §11.3. Commit code together with the results
   it produced, so run records do not carry `-dirty` SHAs (§11.2 #20).

Run `ruff check` and the relevant tests with `pytest -q tests/test_m38_resample.py` after each
step; run the full suite once at the end.

## 9. Commands for the GPU machine

Set up the environment as the repository expects (`uv sync`; Python 3.11 or 3.12, since the pinned
torch 2.2.2 has no 3.13 wheels). Confirm the GPU with
`python -c "import torch; print(torch.cuda.get_device_name())"`.

```bash
# 0. Refactor check (CPU or GPU; minutes)
python experiments/m38_ttc/noise_k_select.py --n-givens 30 --seeds 0 --train-sigma 0.1 \
    --tag m38b_pilot_recheck

# 1. Train the 4k checkpoints: pilot seed plus 8 seeds, both difficulties
for g in 30 26; do
  python experiments/m38_ttc/train_ckpt.py --n-givens $g --n-train 4000 --seeds 0 1 2 3 4 5 6 7 8 \
      --arms trm_mixer trm_mixer_noise0.3 untied_mixer_matched_noise0.3 ff_matched \
      --tag m38_ckpt_n4000
done

# 2. Pilot (seed 0, 30 clues): choose the gar_a / gar_z scales; then fix them in resample.py
python experiments/m38_ttc/evaluate_ckpt.py --ckpt-tag m38_ckpt_n4000 --n-givens 30 --seeds 0 \
    --pilot-scales 0.5 1 2 --tag m38c_pilot

# 3. M38d: fit the Q-heads on the calibration splits (all checkpoints)
python experiments/m38_ttc/evaluate_ckpt.py --ckpt-tag m38_ckpt_n4000 --n-givens 30 26 \
    --seeds 1 2 3 4 5 6 7 8 --fit-qhead --recipes step_noise gar_a --n-cal 2000

# 4. M38c + M38d evaluation on seeds 1-8
python experiments/m38_ttc/evaluate_ckpt.py --ckpt-tag m38_ckpt_n4000 --n-givens 30 26 \
    --seeds 1 2 3 4 5 6 7 8 --strategies det step_noise gar_a gar_z gar_a_cont gar_a_step_noise \
    --select violation confidence vote oracle qhead calconf --K 64 --R 16 --gated \
    --tag m38cd

# 5. M38e: train the 16k and 6k arms, then evaluate them the same way
python experiments/m38_ttc/train_ckpt.py --n-givens 30 26 --n-train 16000 --seeds 1 2 3 4 5 6 7 8 \
    --arms trm_mixer_noise0.3 untied_mixer_matched_noise0.3 ff_matched --tag m38_ckpt_n16000
python experiments/m38_ttc/train_ckpt.py --n-givens 30 26 --n-train 6000 --seeds 1 2 3 4 5 6 7 8 \
    --arms trm_mixer_noise0.3 --tag m38_ckpt_n6000
python experiments/m38_ttc/evaluate_ckpt.py --ckpt-tag m38_ckpt_n16000 m38_ckpt_n6000 \
    --n-givens 30 26 --seeds 1 2 3 4 5 6 7 8 --fit-qhead --strategies det step_noise gar_a \
    --select violation confidence qhead --K 32 --R 16 --tag m38e

# 6. Analysis
python experiments/m38_ttc/analyse.py --tags m38cd m38e
```

The flag names above are the intended interface for the new scripts; adjust them if the
implementation settles on different names, and update this section to match.

## 10. Compute estimate

Reference timings are from the RTX 2070 used for M38a/M38b. M38a took 82 minutes for 4 arms × 8
seeds × 2 difficulties, much of it puzzle generation, and M38b took about 3.5 hours for 6 arms × 8
seeds × 2 difficulties including heavy sampling. From those, one 100-epoch mixer arm at 4,000
puzzles is roughly 2 minutes, and training time scales about linearly with `n_train` at fixed
epochs. These are estimates; the first command in §9 step 1 should be timed for seed 0 and this
table rescaled before launching the rest.

| Step | Work | RTX 2070 estimate |
|---|---|---|
| Refactor check | one M38b pilot seed | 0.3 h |
| 4k checkpoints | 9 seeds × 2 difficulties × (3 mixer arms + ff) | 2.0 h |
| Pilot evaluation | scales and variants on one checkpoint | 0.3 h |
| Calibration sampling and Q-heads | 2,000 puzzles × 32 samples × 2 recipes per checkpoint | 0.7 h |
| M38c/M38d evaluation | all strategies, K = 64, gated runs, det to R' = 1024 | 1.0 h |
| 16k checkpoints | 8 seeds × 2 difficulties × (2 mixer arms × ~8 min + ff) | 4.8 h |
| 6k checkpoints | 8 seeds × 2 difficulties × ~3 min | 0.8 h |
| M38e evaluation | as above on 32 new checkpoints | 0.7 h |
| Optional joint Q-head arm | 9 seeds × 2 difficulties × ~2 min | 0.6 h |
| Optional update-matched 16k and noise 0.1 arms | | 1.2 h |
| **Total** | required / with optional arms | **about 11 h / 13 h** |

Puzzle generation is CPU work: about 3 minutes per 16,000 puzzles at 26 clues, cached by
`common._patch_runner` under `results/.m38_cache/`. A newer GPU (RTX 4090 or A100) should run the
training steps two to three times faster; the evaluation steps are short either way. The training
steps for different difficulties are independent and can run as two parallel processes if the GPU
has more than 8 GB of memory, as M38a did with `parallel_workers: 2`.

## 11. Risks and decisions to watch

- **Seed reuse.** Seeds 1–8 are the same seeds M38b reported. This is deliberate, so that the
  retrained models can be checked against M38b, and nothing in M38b was tuned on seeds 1–8. The
  new hyperparameters (resampling scale, Q-head threshold) are fixed on seed 0 and on the
  calibration split, never on the test split.
- **Multiple comparisons.** Six headline contrasts are pre-registered (H1, H1b, H2, H2b, H3, H3b).
  Everything else is secondary and should be described as such, as M38b did for its sigma × R grid.
- **AMP and reproducibility.** Retrained checkpoints will differ from M38b's in the last digits.
  The sanity check is agreement of means within seed noise, not equality.
- **The answer-state mapping may not transfer** (§2.2). This is a real possibility, not a failure
  of the experiment, and the outcomes in §5.5 say how to read each case.
- **The Q-head may only recalibrate confidence.** The calibrated-confidence control (§6.5) is there
  to detect exactly that.
- **Memory tokens remain open** as M38f. Nothing in this plan depends on them.
