"""M38b: test-time compute on 9x9 Sudoku — per-step noise, K samples, and selection.

Question (lit-review item 1, Probabilistic TRM arXiv 2605.19943): does sampling K noisy runs of
the loop and SELECTING one buy whole-grid exact match that (a) more deterministic loops at the
same compute, (b) the same sampling on a feedforward control, and (c) the untied mixer do not?

Arms are trained by the runner's own `run_point` (same data seeds, budgets, recipe and AMP as
M38a), from `configs/experiments/m38a_sudoku9_baseline.yaml` plus one extra arm: `trm_mixer`
trained with per-step latent noise. `trm_flat` is dropped (it cannot fit the training set, M38a).
Noise is injected with forward hooks, so no model code changes: after every RMSNorm in the mixers
(once per loop step) and after every GELU in `ff_matched`, out += sigma * rms(out) * N(0, 1), so
sigma is relative to the activation scale in every architecture. sigma = 0 adds nothing and draws
no random numbers, so the noise-free arms train exactly as in M38a.

Test-time strategies, per arm, loop count R and noise level sigma, from K nested samples:
  - `violation`: the sample with the fewest Sudoku rule violations (duplicates in rows, columns
    and boxes, plus changed givens), ties broken by confidence. A violation-free grid that keeps
    the givens IS the unique solution, so this is a verifier, not a learned selector.
  - `confidence`: the sample with the highest mean log max-probability (verifier-free).
  - `vote`: per-cell majority over the K samples (no selection).
  - `oracle`: any of the K samples fully correct (upper bound).
Compute-matched control: the deterministic loop at R' = K * R (tied mixers only).

Writes a run record (JSON, gitignored) and a tracked CSV summary to results/.
Usage: python experiments/m38_ttc/noise_k_select.py --n-givens 30 --seeds 1 2 ... 8
Seed 0 was the pilot used to choose the noise levels; report seeds 1-8 (fresh puzzles).
"""

import argparse
import copy
import csv
import hashlib
import json
import pickle
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

import looptab.run as runner
from looptab.config import ExperimentConfig
from looptab.eval.metrics import delta_report
from looptab.models.noise import relative_gaussian_noise
from looptab.models.trm import RMSNorm

BASE_CONFIG = "configs/experiments/m38a_sudoku9_baseline.yaml"
K_VALUES = [1, 2, 4, 8, 16, 32]
DET_R = [8, 16, 32, 64, 128, 256, 512]

# Noise state read by the hooks: training noise per arm label, and the eval noise level.
_TRAIN_SIGMA: dict[int, float] = {}  # id(model) -> sigma during training
_EVAL = {"sigma": 0.0, "gen": None}


def _noise_hook(model_id):
    def hook(module, inputs, out):
        sigma = _TRAIN_SIGMA.get(model_id, 0.0) if module.training else _EVAL["sigma"]
        if sigma == 0.0:
            return None
        gen = None if module.training else _EVAL["gen"]
        return relative_gaussian_noise(out, sigma, gen)
    return hook


def _attach_hooks(model: nn.Module):
    if hasattr(model, "step_out"):
        model.step_out.register_forward_hook(_noise_hook(id(model)))
        return
    kinds = (RMSNorm,) if any(isinstance(m, RMSNorm) for m in model.modules()) else (nn.GELU,)
    for mod in model.modules():
        if isinstance(mod, kinds):
            mod.register_forward_hook(_noise_hook(id(model)))


def _patch_runner(noisy_train: dict[str, float], cache_dir: Path):
    build = runner._build_model

    def build_with_hooks(arm, *args, **kwargs):
        m = build(arm, *args, **kwargs)
        _attach_hooks(m)
        _TRAIN_SIGMA[id(m)] = noisy_train.get(arm.resolved_label(), 0.0)
        return m

    split = runner.make_splits

    def cached_splits(**kw):
        key = hashlib.sha1(json.dumps(kw, sort_keys=True, default=str).encode()).hexdigest()[:16]
        path = cache_dir / f"splits_{key}.pkl"
        if path.exists():
            return pickle.loads(path.read_bytes())
        out = split(**kw)
        path.write_bytes(pickle.dumps(out))
        return out

    runner._build_model = build_with_hooks
    runner.make_splits = cached_splits


def _units(size=9, box=3):
    idx = np.arange(size * size).reshape(size, size)
    units = [idx[r] for r in range(size)] + [idx[:, c] for c in range(size)]
    for br in range(0, size, box):
        for bc in range(0, size, box):
            units.append(idx[br:br + box, bc:bc + box].ravel())
    return torch.as_tensor(np.stack(units))  # (27, 9)


def violations(pred, givens, units):
    """Duplicates in every row/column/box plus changed givens; 0 <=> the unique solution."""
    counts = torch.nn.functional.one_hot(pred[:, units], 9).sum(2)  # (N, 27, 9)
    dup = (counts - 1).clamp(min=0).sum((1, 2))
    changed = ((givens >= 0) & (pred != givens)).sum(1)
    return dup + changed


@torch.no_grad()
def sample(model, X, R, sigma, K, seed, device, *, rate_jitter=False):
    """K runs of R loops at noise sigma -> preds (K, N, 81), mean log max-prob (K, N)."""
    _EVAL["sigma"] = sigma
    generator = torch.Generator(device=device).manual_seed(10_000 + seed)
    _EVAL["gen"] = generator
    preds, confs = [], []
    try:
        for _ in range(K):
            kwargs = {"init_state": model.sample_initial_state(X, generator)} if rate_jitter else {}
            logits, _ = model(X, n_steps=R, **kwargs)
            logp = torch.log_softmax(logits.float(), -1).view(X.shape[0], 81, 9)
            mx, arg = logp.max(-1)
            preds.append(arg)
            confs.append(mx.mean(-1))
    finally:
        _EVAL.update(sigma=0.0, gen=None)
    return torch.stack(preds), torch.stack(confs)


def strategies(preds, confs, y, givens, units):
    """Metrics for every K in K_VALUES (nested: the first K samples)."""
    viol = torch.stack([violations(p, givens, units) for p in preds])  # (K, N)
    rows = np.arange(y.shape[0])
    out = {}
    for K in K_VALUES:
        if K > preds.shape[0]:
            break
        p, c, v = preds[:K], confs[:K], viol[:K]
        correct = p == y.unsqueeze(0)  # (K, N, 81)
        picks = {
            "violation": torch.argmin(v.double() * 1e3 - c.double(), 0),
            "confidence": torch.argmax(c, 0),
        }
        res = {}
        for name, k in picks.items():
            chosen = correct[k.cpu().numpy(), rows]
            res[name] = (chosen.float().mean().item(), chosen.all(-1).float().mean().item())
        vote = torch.nn.functional.one_hot(p, 9).sum(0).argmax(-1)
        vc = vote == y
        res["vote"] = (vc.float().mean().item(), vc.all(-1).float().mean().item())
        res["oracle"] = (float("nan"), correct.all(-1).any(0).float().mean().item())
        out[K] = res
    return out


def git_sha():
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=BASE_CONFIG)
    ap.add_argument("--arms", nargs="+", help="base arm labels to train from the config")
    ap.add_argument("--resume", action="store_true", help="reuse complete seed evaluations")
    ap.add_argument("--jitter-sampling", action="store_true",
                    help="also sample STRM rates with Gaussian evaluation noise disabled")
    ap.add_argument("--n-givens", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--train-sigma", type=float, nargs="+", default=[0.1])
    ap.add_argument("--eval-sigma", type=float, nargs="+", default=[0.2, 0.4, 0.8])
    ap.add_argument("--noise-arms", nargs="+",
                    default=["trm_mixer", "untied_mixer_matched", "ff_matched"])
    ap.add_argument("--sample-R", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--cache-dir", default="results/.m38_cache")
    ap.add_argument("--tag", default="m38b_noise_k_select")
    args = ap.parse_args()

    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    raw["arms"] = [a for a in raw["arms"] if a.get("label", a["name"]) != "trm_flat"]
    if args.arms is not None:
        available = {a.get("label", a["name"]) for a in raw["arms"]}
        if missing := set(args.arms) - available:
            ap.error(f"unknown base arm labels: {sorted(missing)}")
        raw["arms"] = [a for a in raw["arms"] if a.get("label", a["name"]) in args.arms]
    for arm in raw["arms"]:
        arm.setdefault("label", arm["name"])
        arm.pop("eval_every", None)
        arm.pop("eval_seeds", None)
        arm.pop("strm_probe", None)
    # Training noise is its own ingredient (it may just regularise), so every base arm named in
    # --noise-arms also gets a noise-trained copy: the controls see the same training noise.
    noisy = {}
    for s in args.train_sigma:
        for base in args.noise_arms:
            base_arm = next((a for a in raw["arms"] if a["label"] == base), None)
            if base_arm is None:
                ap.error(f"--noise-arms label {base!r} is unavailable in the selected arms")
            arm = copy.deepcopy(base_arm)
            arm["label"] = f"{base}_noise{s:g}"
            raw["arms"].append(arm)
            noisy[arm["label"]] = s
    base_labels = {a["label"] for a in raw["arms"]}
    raw["budget_reference"] = "ff_matched" if "ff_matched" in base_labels else raw["arms"][0]["label"]
    raw["deltas"] = [
        pair for pair in raw["deltas"] if set(pair) <= base_labels
    ]
    raw.pop("sweep", None)
    raw.pop("extrapolation", None)
    raw["task"]["params"]["n_givens"] = args.n_givens
    raw["seeds"] = args.seeds
    if args.epochs is not None:
        raw["train"]["epochs"] = args.epochs
    cfg = ExperimentConfig(**raw)
    _patch_runner(noisy, cache)
    torch.set_num_threads(cfg.train.num_threads)
    device = cfg.train.device
    units = _units().to(device)

    source = git_sha()
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    if args.resume and (not source or source.endswith("-dirty")):
        ap.error("--resume requires committed experiment code")
    digest = hashlib.sha256(json.dumps(
        [source, torch.__version__, cfg.model_dump(), vars(args)], sort_keys=True
    ).encode()).hexdigest()[:24]
    per_seed = []
    for seed in args.seeds:
        checkpoint = out_dir / f"strm_sampling_checkpoint_{digest}_{seed}.json"
        if args.resume and checkpoint.exists():
            rec = json.loads(checkpoint.read_text(encoding="utf-8"))
            rec["sampled"] = {
                key: {int(k): values for k, values in by_k.items()}
                for key, by_k in rec["sampled"].items()
            }
            per_seed.append(rec)
            print(f"seed {seed} restored from {checkpoint.name}", flush=True)
            continue
        t0 = time.time()
        r, models, _, _ = runner.run_point(cfg, cfg.task.params, seed)
        _, test = runner.make_splits(
            task=cfg.task.name, task_cfg=cfg.task.params, task_seed=cfg.task.task_seed + seed,
            train_sample_seed=cfg.task.train_sample_seed + seed * 100,
            test_sample_seed=cfg.task.test_sample_seed + seed * 100,
            n_train=cfg.task.n_train, n_test=cfg.task.n_test, seed=seed,
        )
        X = torch.as_tensor(test.X).to(device)
        y = torch.as_tensor(test.y).to(device)
        oh = X.view(-1, 81, 10)
        givens = torch.where(oh[..., 0] > 0.5, -1, oh[..., 1:].argmax(-1))
        rec = {"seed": seed, "main": {k: {m: v[m] for m in ("accuracy", "exact_match",
                                                          "train_accuracy")}
                                      for k, v in r.items() if isinstance(v, dict)
                                      and "accuracy" in v},
               "det": {}, "sampled": {}}
        for lbl, m in models.items():
            m.eval()
            tied = not lbl.startswith(("untied", "ff"))
            if tied:
                for R in DET_R:
                    p, c = sample(m, X, R, 0.0, 1, seed, device)
                    ok = p[0] == y
                    v = violations(p[0], givens, units)
                    rec["det"][f"{lbl}|{R}"] = (ok.float().mean().item(),
                                                ok.all(-1).float().mean().item(),
                                                v.float().mean().item())
            for R in (args.sample_R if tied else [8]):
                for sigma in args.eval_sigma:
                    p, c = sample(m, X, R, sigma, max(K_VALUES), seed, device)
                    rec["sampled"][f"{lbl}|{R}|{sigma:g}"] = strategies(p, c, y, givens, units)
                if args.jitter_sampling and hasattr(m, "sample_initial_state"):
                    p, c = sample(m, X, R, 0.0, max(K_VALUES), seed, device, rate_jitter=True)
                    rec["sampled"][f"{lbl}|{R}|jitter"] = strategies(p, c, y, givens, units)
        per_seed.append(rec)
        if args.resume:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=out_dir, suffix=".json", delete=False
            ) as stream:
                json.dump(rec, stream)
                temporary = Path(stream.name)
            temporary.replace(checkpoint)
        best = max(rec["sampled"].items(), key=lambda kv: kv[1][32]["violation"][1])
        print(f"seed {seed} ({time.time() - t0:.0f}s) main EM "
              + " ".join(f"{k}={v['exact_match']:.3f}" for k, v in rec["main"].items())
              + f" | best sampled EM@32 {best[0]} = {best[1][32]['violation'][1]:.3f}",
              flush=True)

    stamp = time.strftime("%Y%m%dT%H%M%S")
    tag = f"{args.tag}_g{args.n_givens}_{stamp}"
    record = {"config": cfg.model_dump(), "script_args": vars(args), "git_sha": source,
              "timestamp": stamp, "seeds": args.seeds, "per_seed": per_seed,
              "strm_deltas": _strm_deltas(per_seed, args.train_sigma)}
    with open(f"results/{tag}.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1, default=str)

    # Tracked summary: one row per (arm, mode, R, sigma, strategy, K) with per-seed EM kept so
    # the write-up can run paired sign tests.
    rows = []
    for key in per_seed[0]["det"]:
        vals = np.array([s["det"][key] for s in per_seed])
        lbl, R = key.split("|")
        rows.append([args.n_givens, lbl, "deterministic", R, 0, "-", 1, *_ms(vals[:, 0]),
                     *_ms(vals[:, 1]), ";".join(f"{x:.4f}" for x in vals[:, 1])])
    for key in per_seed[0]["sampled"]:
        lbl, R, sigma = key.split("|")
        mode = "rate_jitter" if sigma == "jitter" else "sampled"
        gaussian_sigma = 0 if sigma == "jitter" else sigma
        for K in K_VALUES:
            for strat in ("violation", "confidence", "vote", "oracle"):
                vals = np.array([s["sampled"][key][K][strat] for s in per_seed])
                rows.append([args.n_givens, lbl, mode, R, gaussian_sigma, strat, K,
                             *_ms(vals[:, 0]), *_ms(vals[:, 1]),
                             ";".join(f"{x:.4f}" for x in vals[:, 1])])
    with open(f"results/{tag}_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n_givens", "arm", "mode", "R", "sigma", "strategy", "K", "acc_mean",
                    "acc_std", "em_mean", "em_std", "em_per_seed"])
        w.writerows(rows)
    print("record:", f"results/{tag}.json")


def _ms(v):
    finite = v[np.isfinite(v)]
    if len(finite) == 0:
        return float("nan"), float("nan")
    return float(finite.mean()), float(finite.std())


def _strm_deltas(per_seed, train_sigmas):
    """Paired Phase 3 contrasts at 32×16 steps, with both selection rules."""
    comparisons = {}
    for suffix in ["", *(f"_noise{s:g}" for s in train_sigmas)]:
        strm, trm = f"strm_mixer{suffix}", f"trm_mixer{suffix}"
        strm_det, trm_det = f"{strm}|512", f"{trm}|512"
        if strm_det not in per_seed[0]["det"] or trm_det not in per_seed[0]["det"]:
            continue
        comparisons[f"{strm}-{trm}|deterministic"] = delta_report(
            [row["det"][strm_det][1] for row in per_seed],
            [row["det"][trm_det][1] for row in per_seed],
            label="exact_match",
        )
        for key in per_seed[0]["sampled"]:
            arm, loops, sigma = key.split("|")
            if arm != strm or loops != "16":
                continue
            # Compare the same noise source across architectures when available.
            # For rate jitter, use the pre-registered M38b Gaussian control (sigma .4).
            reference = f"{trm}|16|{'0.4' if sigma == 'jitter' else sigma}"
            if reference not in per_seed[0]["sampled"]:
                continue
            for strategy in ("confidence", "violation"):
                scores = [row["sampled"][key][32][strategy][1] for row in per_seed]
                comparisons[f"{strm}-{trm}|{sigma}|{strategy}"] = delta_report(
                    scores,
                    [row["sampled"][reference][32][strategy][1] for row in per_seed],
                    label="exact_match",
                )
                comparisons[f"{strm}|{sigma}-det512|{strategy}"] = delta_report(
                    scores, [row["det"][strm_det][1] for row in per_seed], label="exact_match",
                )
                gaussian = f"{strm}|16|0.4"
                if sigma == "jitter" and gaussian in per_seed[0]["sampled"]:
                    comparisons[f"{strm}|jitter-gaussian|{strategy}"] = delta_report(
                        scores,
                        [row["sampled"][gaussian][32][strategy][1] for row in per_seed],
                        label="exact_match",
                    )
    return comparisons


if __name__ == "__main__":
    main()
