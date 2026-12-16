# Design: K-sample test-time compute with the additive-input mixer

Status: design for Codex to run on the RTX 2070. Written 2026-12-16, after PR #45 merged. Files
use the prefix `inj_`; this extends M38b (`results/log/m38.md`) and PR #45
(`results/log/strm.md#additive-injection`). Estimate about 4 GPU-hours. No model code changes.

## 1. Why this experiment

PR #45 made additive input with training noise the recipe for new mixer experiments (CLAUDE.md §10
item 4). With noise on both arms, additive input raised deterministic 64-step exact match by
+0.115 and +0.111 at 30 and 26 clues (8/0 each).

The best Sudoku numbers in the repo do not come from a deterministic loop, though. They come from
M38b's headline: the noise-trained mixer, K = 32 noisy samples at R = 16 loops with sampling noise
0.4, and whole-grid selection. That reached 0.730 and 0.531 exact match with confidence selection
(no rules) and 0.809 and 0.605 with the verifier. A better deterministic loop does not guarantee a
better sampler: sampling needs diverse samples, and a model that converges more reliably could
also produce less diverse ones.

The question: **does the new recipe also improve the M38b sampling headline?** The answer decides
which mixer the rest of the M38 plan (PR #39: answer-state resampling, a learned selection head,
a data-scaling point) should use.

## 2. What to run

Use the existing script `experiments/m38_ttc/noise_k_select.py` with the new base config
[`configs/experiments/inj_d_sudoku_sampling.yaml`](../../configs/experiments/inj_d_sudoku_sampling.yaml).
The config has two base arms, `trm_mixer` (concatenated input) and `trm_add`
(`mixer_injection: add`), with M38a/M38b widths and recipe. The script trains a noise-trained copy
of each (`--train-sigma 0.3`, labels `trm_mixer_noise0.3` and `trm_add_noise0.3`), so there are
four tied arms. The script's training-noise hook attaches after every RMSNorm, which in
`TRMMixer` is the single per-step norm, so it is the same placement as `step_noise_sigma`.

Seeds 1–8 at both clue counts, exactly as M38b, so the two `trm_mixer` arms should reproduce the
M38b per-seed results. The sampling grid is M38b's: R ∈ {8, 16, 32}, sampling sigma ∈
{0.2, 0.4, 0.8}, K up to 32, and the deterministic loop for R' ∈ {8, …, 512}.

```bash
uv run pytest tests/ -q

uv run python experiments/m38_ttc/noise_k_select.py \
  --config configs/experiments/inj_d_sudoku_sampling.yaml \
  --arms trm_mixer trm_add --noise-arms trm_mixer trm_add \
  --train-sigma 0.3 --eval-sigma 0.2 0.4 0.8 --sample-R 8 16 32 \
  --n-givens 30 --seeds 1 2 3 4 5 6 7 8 --tag inj_d_sampling --resume

# then the same with --n-givens 26
```

Run on a clean commit (the script refuses `--resume` otherwise).

### 2.1 Small script change (for Codex)

The script's paired contrasts (`_strm_deltas`) only compare STRM with TRM. Generalise it to take a
list of arm pairs, or add a `--compare A B` option, and produce the readings in section 3 from the
JSON record. Keep the existing STRM behaviour unchanged when the new option is not given. Also
check that `trm_add` and `trm_add_noise0.3` are built with `mixer_injection: add` (their parameter
count is 326,132 against 325,762 for `trm_mixer`); the config loader ignores unknown keys, so this
guards against a silent default build.

## 3. Pre-registered readings

The headline cell stays M38b's: R = 16, sampling sigma 0.4, K = 32. "Holds" means 8/0 at both clue
counts (paired sign test, p = .0078).

- **S1, primary (no verifier):** `Δ(trm_add_noise0.3 − trm_mixer_noise0.3)`, exact match with
  confidence selection at the headline cell.
- **S2, with the verifier:** the same difference with violation selection.
- **S3, sampling still beats loops:** for `trm_add_noise0.3`, confidence-selected exact match at the
  headline cell minus its deterministic exact match at R' = 512 (equal loop steps).
- **S4, reproduction:** `trm_mixer` and `trm_mixer_noise0.3` match the M38b summaries
  (`results/m38b_noise_k_select_g30_20261024T211129_summary.csv`,
  `results/m38b_noise_k_select_g26_20261024T211754_summary.csv`) per seed at the headline cell
  and at R' = 512. Report any mismatch with its size before interpreting S1 to S3.

Secondary, descriptive only: the full R × sigma grid for both noise-trained arms (does the best
confidence setting move?), the K curve at the headline cell, per-cell voting, and the clean arms.
Expect the clean `trm_add` arm to be poor past eight steps, as in PR #45; report it, but it is not
part of any decision.

## 4. Decision rules

| Outcome | Reading | Action |
|---|---|---|
| S1 holds | the new recipe improves verifier-free sampling | use `trm_add_noise0.3` as the reference arm for the rest of M38 (PR #39), and update CLAUDE.md §11.2 #25 and #26 |
| S1 fails, S2 holds | the gain needs the verifier | record; use the new recipe for verifier-based work only and say so in §11.2 #25 |
| S1 is 0/8 at either clue count | additive input hurts sampling diversity | keep the concatenated mixer for M38 sampling work; note the exception next to the §10 item 4 recipe |
| mixed or 6/2-type results | suggestive only | report; keep M38b's arm as the M38 reference |

S3 failing would mean the deterministic loop has caught up with sampling for the new recipe;
report it in any case, because it changes how M38 should spend test-time compute.

## 5. Estimate (RTX 2070)

M38b trained six arms (two tied) per seed and sampled the full grid in about 3.5 hours for both
clue counts. Here all four arms are tied and get the full grid, so sampling costs roughly twice
M38b's tied share while training costs about the same. Estimate about 4 hours for both clue counts.

## 6. Reporting

Add an "M38b with additive input" section to `results/log/m38.md` with the S1 to S4 table (means
± sample standard deviation, wins/losses/ties, sign-test p), the secondary grid, and links to the
two summary CSVs. Update the M38 row in `results/LOG.md` and CLAUDE.md §11.2 #25 (and §10 item 4 if
the third decision row applies).
