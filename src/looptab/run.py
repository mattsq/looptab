"""Single entry point: python -m looptab.run --config <yaml> [--seed <int>]

Trains every `arm` (recurrent variants + matched control) on the task, optionally
swept over one task parameter, across all seeds, and reports Δ between named arms
with variance bands. No lone-recurrent number is ever emitted (CLAUDE.md prime
directive); the deep-supervision ablation is its own arm so the loop and deep
supervision stay unconfounded (§4/§8).
"""

import argparse
import copy
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml

from .config import ExperimentConfig, ModelConfig
from .data.dataset import make_loaders, make_splits, make_trajectory_dataset
from .eval.introspection import run_introspection
from .eval.metrics import (
    accuracy,
    delta_report,
    evaluate,
    evaluate_act,
    evaluate_regression,
    majority_baseline,
    persistence_baseline_mse,
    subset_accuracy_baseline,
)
from .eval.strm_probe import probe_strm_bands
from .models.noise import relative_gaussian_noise
from .registry import get_model
from .train.loop import (
    benchmark_train_steps,
    train,
    train_act,
    train_curriculum,
    train_deep_supervision,
    train_progressive,
    train_stable,
)

_FORECAST_TASKS = ("etth1", "weather", "etth2", "ettm1", "ettm2", "electricity", "traffic")
# Real-data loaders normalise BOTH splits with statistics of the train split, so the test inputs
# depend on n_train; synthetic generators draw the splits independently.
_REAL_DATA_TASKS = ("multilabel", *_FORECAST_TASKS)


def _git_sha() -> str:
    """The commit a run's code came from, with a ``-dirty`` suffix if the working tree has
    uncommitted changes relative to that commit (or ``-status-unknown`` if that check itself
    could not be performed — see below).

    §5.7 requires every run record to write ``git_sha`` so a result can be reproduced from that
    exact commit. A bare ``rev-parse HEAD`` silently lies whenever the tree is dirty (the common
    case mid-development): the recorded SHA names a commit that does NOT contain whatever changes
    produced this run. The ``-dirty`` marker doesn't recover the exact diff, but it stops a
    dirty-tree run from being mistaken for one reproducible via `git checkout <sha>`. Fails
    CONSERVATIVELY: if the dirty-check itself errors, this reports ``-status-unknown`` rather than
    silently defaulting to "clean" — a swallowed failure there would recreate the exact false-clean
    state this function exists to prevent.
    """
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"
    try:
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"]).decode().strip())
    except Exception:
        # git present for rev-parse but status failed: fail CONSERVATIVELY. Silently reporting the
        # bare sha here would recreate exactly the false-clean state this function exists to
        # prevent (external review caught this: a swallowed status failure looked identical to a
        # genuinely clean tree). Mark it as unknown rather than guess clean.
        return f"{sha}-status-unknown"
    return f"{sha}-dirty" if dirty else sha


def _build_model(
    arm: ModelConfig,
    in_features: int,
    num_classes: int,
    out_features: Optional[int] = None,
    n_steps: Optional[int] = None,
):
    # `n_steps` overrides the arm's static depth when the experiment couples depth to a
    # swept task param (M3a `couple_n_steps_to_param`); otherwise the per-arm value stands.
    kwargs = dict(
        in_features=in_features,
        num_classes=num_classes,
        hidden_dim=arm.hidden_dim,
        latent_dim=arm.latent_dim,
        n_steps=arm.n_steps if n_steps is None else n_steps,
        out_features=out_features,
    )
    # The M31 shared-readout control + the M32 ingredient-decomposition controls are all TRMMixer
    # variants that take the SAME knobs (rmsnorm/n_latent/token_hidden) and stay byte-identical to
    # `trm_mixer` at their default flags — only their hardwired flag (readout/weight-share) differs.
    mixer_family = (
        "trm_mixer", "trm_mixer_fused", "trm_mixer_nomix",
        "trm_mixer_unsharedro", "trm_mixer_nomix_unsharedro", "trm_mixer_nomix_distinctw",
    )
    # The TRM loop and both untied-stack controls (§4b) emit per-step readouts, so deep
    # supervision can be ablated on the same axis for each.
    if arm.name in (
        "trm", "trm_decoupled", *mixer_family, "untied_stack", "untied_matched",
        "untied_mixer", "untied_mixer_matched", "strm_mixer", "untied_strm_matched",
    ):
        kwargs["deep_supervision"] = arm.deep_supervision
    # M18 ingredients 3 & 4 live in the recurrent core (TRM); pass them only to arms that
    # accept them so controls keep their byte-identical construction. Off by default.
    if arm.name == "trm":
        kwargs["use_rmsnorm"] = arm.use_rmsnorm
        kwargs["n_latent"] = arm.n_latent
        kwargs["use_act"] = arm.use_act  # M23: build the halt head when ACT is enabled (TRM only)
    # M23 re-test: cell-mixing loop shares the rmsnorm/n_latent knobs. M31 `trm_mixer_nomix`
    # (shared-readout control) takes the SAME knobs so it stays identical to `trm_mixer` bar the
    # removed token-mix (token_hidden is accepted + ignored by the no-mix subclass).
    if arm.name in mixer_family:
        kwargs["use_rmsnorm"] = arm.use_rmsnorm
        kwargs["n_latent"] = arm.n_latent
        kwargs["token_hidden"] = arm.token_hidden
    if arm.state_bottleneck != "none":  # M37, opt-in; omitted at default ⇒ construction unchanged
        if arm.name != "trm_mixer":
            raise ValueError("state_bottleneck is only implemented for trm_mixer")
        kwargs["state_bottleneck"] = arm.state_bottleneck
    if arm.mixer_injection != "concat" or arm.mixer_step_position:
        if arm.name != "trm_mixer":
            raise ValueError("mixer_injection and mixer_step_position require trm_mixer")
        if arm.mixer_injection != "concat":
            kwargs["injection"] = arm.mixer_injection
        if arm.mixer_step_position:
            kwargs["step_position"] = True
    if arm.name in ("untied_mixer", "untied_mixer_matched"):  # M24e: mixing-matched §4b controls
        kwargs["use_rmsnorm"] = arm.use_rmsnorm
        kwargs["token_hidden"] = arm.token_hidden
    if arm.name in ("strm_mixer", "untied_strm_matched"):
        kwargs.update(
            token_hidden=arm.token_hidden,
            rate_profile=arm.rate_profile,
            tau_max=arm.tau_max,
            rate_jitter=arm.rate_jitter,
            readout_band=arm.readout_band,
            injection=arm.injection,
            answer_feedback=arm.answer_feedback,
            position=arm.position,
        )
    model = get_model(arm.name, **kwargs)
    if arm.step_noise_sigma:
        if arm.name == "strm_mixer":
            step_out = model.step_out
        elif arm.name == "trm_mixer" and arm.use_rmsnorm:
            step_out = model.norm
        else:
            raise ValueError("step_noise_sigma requires strm_mixer or a trm_mixer with RMSNorm.")

        def train_noise(module, _inputs, out):
            return relative_gaussian_noise(out, arm.step_noise_sigma) if module.training else None

        step_out.register_forward_hook(train_noise)
    return model


def _compile_model(m):
    """`torch.compile` an arm, failing loudly with actionable guidance if the toolchain can't.

    Inductor's CUDA backend generates Triton kernels, so this needs (a) a torch new enough for
    the running interpreter — torch 2.2 + Python 3.12 raises "Dynamo is not supported" — and
    (b) Triton, which publishes no Windows wheels (the community `triton-windows` package fills
    that gap). Both failures are environment problems with concrete fixes, so say so rather than
    surfacing a bare RuntimeError from deep inside dynamo.
    """
    try:
        return torch.compile(m)
    except Exception as e:  # noqa: BLE001 - re-raised immediately with guidance attached
        raise RuntimeError(
            f"train.compile=true but torch.compile is unavailable here ({type(e).__name__}: {e}). "
            f"Needs a torch supporting Dynamo on this interpreter (torch {torch.__version__} on "
            "Python 3.12 does not if <2.4) plus Triton (on Windows: pip install triton-windows). "
            "Set compile: false to run without it."
        ) from e


def _autotune_speed_mode(
    build_model,
    train_loader,
    *,
    candidates: list[tuple[bool, bool]],
    device: str,
    lr: float,
    weight_decay: float,
    deep_supervision_weight: float,
    loss_type: str,
    probe_steps: int,
    ema_decay: float | None = None,
    amp_static_loss_scale: float = 8192.0,
) -> tuple[tuple[bool, bool], dict[str, float]]:
    """Time each ``(amp, cuda_graph)`` candidate on real steps; return the fastest and the timings.

    This is `train.speed: auto` (see `TrainConfig.speed`). The repo's hardest-won infrastructure
    lesson is that every speed knob here flips sign with the config's shape — CUDA graphs are
    ~5x on small-cell launch-bound shapes (§11.2 #16) and ~3x SLOWER at high channel counts
    (#18); AMP is 1.18x on sudoku's 256x36 GEMMs and 0.74x on ETTh1's 128x7 ones (§11.3). Rather
    than asking every future agent to re-derive that per config, measure it: a few real steps per
    candidate cost seconds, against runs that cost minutes to hours.

    Fidelity choices that make the measurement trustworthy:
      - each candidate gets a FRESH model (``build_model()``) and a fresh optimizer, so probing
        never touches the weights the real run will train; CPU/CUDA RNG state is restored before
        each candidate so they see identical initialization and loader shuffles;
      - the timed steps execute the standard training step on batches from the real loader, so
        model shape, activation pressure and launch counts are in scope;
      - two real optimizer steps warm up the same optimizer/graph instance that is then timed;
        one-time capture/allocator costs are excluded, while a warmup OOM/capture failure still
        disqualifies the candidate;
      - ``probe_steps`` counts actual full-size loader batches, independent of dataset length;
      - CUDA timing is synchronized before and after (``torch.cuda.synchronize``), otherwise the
        launch-bound candidates would look artificially fast by measuring queue time only.
    """
    timings: dict[str, float] = {}
    best, best_time = None, float("inf")
    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_states = (
        torch.cuda.get_rng_state_all() if torch.device(device).type == "cuda" else None
    )
    for amp, graph in candidates:
        label = _speed_mode_label(amp, graph)
        probe = None  # bound before the try so the finally-clause cleanup is always safe
        try:
            # Identical initialization and loader-shuffle stream for every candidate. Timing
            # should vary only the speed mode, not the weights or batches it happens to see.
            torch.random.set_rng_state(cpu_rng_state)
            if cuda_rng_states is not None:
                torch.cuda.set_rng_state_all(cuda_rng_states)
            probe = build_model().to(device)
            elapsed = benchmark_train_steps(
                probe,
                train_loader,
                warmup_steps=2,
                probe_steps=probe_steps,
                lr=lr,
                weight_decay=weight_decay,
                deep_supervision_weight=deep_supervision_weight, loss_type=loss_type,
                ema_decay=ema_decay,
                device=device,
                amp=amp,
                cuda_graph=graph,
                amp_static_loss_scale=amp_static_loss_scale,
            )
        except (RuntimeError, torch.cuda.OutOfMemoryError) as e:  # noqa: PERF203
            # A candidate that cannot run here (OOM under a graph's private pool, a capture
            # failure, fp16 overflow) is disqualified, not fatal — that IS the measurement.
            timings[label] = float("inf")
            print(f"      [speed:auto] {label}: unavailable ({type(e).__name__}: {e})")
            continue
        finally:
            # Free the throwaway model before timing the next candidate, so a graph's private
            # pool from mode N does not distort mode N+1's memory picture (§11.2 #18 is exactly
            # a memory-competition effect, so leaking probes between candidates would bias the
            # measurement toward whichever mode ran first).
            probe = None
            _empty_cuda_cache(device)
        timings[label] = elapsed
        if elapsed < best_time:
            best, best_time = (amp, graph), elapsed
    if best is None:
        raise RuntimeError(
            "train.speed=auto: every candidate mode failed on this config. Re-run with "
            "speed: manual and explicit flags to see the underlying error."
        )
    return best, timings


def _speed_mode_label(amp: bool, graph: bool) -> str:
    if amp and graph:
        return "amp+cuda_graph"
    if amp:
        return "amp"
    if graph:
        return "cuda_graph"
    return "eager"


def _baselines(loader, *, want_exact_match: bool) -> dict[str, float]:
    out = {"accuracy": majority_baseline(loader)}
    if want_exact_match:
        out["exact_match"] = subset_accuracy_baseline(loader)
    return out


def _regression_baselines(loader, *, lookback: int, n_vars: int) -> dict[str, float]:
    """Persistence (naive-forecast) baseline for M26: predict the last observed value for every
    horizon step. `accuracy`=−mse mirrors the classification baseline so the runner's gap plumbing
    stays uniform; the meaningful figures are mse/mae/r2."""
    b = persistence_baseline_mse(loader, lookback=lookback, n_vars=n_vars)
    return {"accuracy": -b["mse"], "mse": b["mse"], "mae": b["mae"], "r2": b["r2"]}


def _empty_cuda_cache(device: str) -> None:
    """Release dead training/evaluation workspaces before a differently shaped phase.

    This is deliberately a runner-level phase boundary, not a per-batch operation.  On
    memory-tight Windows/WDDM GPUs, cached AMP training buffers can otherwise coexist with
    a larger fp32 evaluation batch and push the allocator into system-memory spill.  Live
    tensors (model parameters and datasets) are unaffected by ``empty_cache``.
    """
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def run_point(cfg: ExperimentConfig, task_params: dict, seed: int) -> tuple[dict, dict, dict]:
    """Train every arm for one (sweep-value, seed) point. Returns (results, models)."""
    task_cfg = cfg.task

    # I1: vary the *function* across outer seeds (new task_seed per seed) so the
    # variance band reflects function-level variation, not just init+rows. Train and
    # test still share this task_seed within the seed, per §3.
    this_task_seed = task_cfg.task_seed + seed
    train_ds, test_ds = make_splits(
        task=task_cfg.name,
        task_cfg=task_params,
        task_seed=this_task_seed,
        train_sample_seed=task_cfg.train_sample_seed + seed * 100,
        test_sample_seed=task_cfg.test_sample_seed + seed * 100,
        n_train=task_cfg.n_train,
        n_test=task_cfg.n_test,
        seed=seed,
    )
    train_loader, test_loader = make_loaders(
        train_ds, test_ds, cfg.train.batch_size, device=cfg.train.device
    )

    X_sample, _ = train_ds[0]
    in_features = int(X_sample.shape[0])

    # M26 forecasting REGRESSION: targets are (N, M, H) float — M variable-cells each predicting an
    # H-step horizon. The readout width per cell = the horizon (num_classes=H, no softmax), cells =
    # M variables. Detected by objective so every classification task stays byte-identical.
    regression = getattr(task_cfg, "objective", "classification") == "regression"
    if regression:
        num_classes = int(train_ds.y.shape[-1])       # horizon H = readout width per cell
        out_features = int(train_ds.y.shape[-2])      # M variables = cells
        multi_output = True
    else:
        # The binary suite (M0–M22) is 2-class per cell; Sudoku (M23) is `size`-class. Infer the
        # class count from the training targets (max label + 1), clamped to ≥2. Every binary task
        # has both classes present in every column, so this is exactly 2 there → model construction
        # and all committed results stay bit-identical; multi-class tasks (sudoku) get their `size`.
        num_classes = max(2, int(train_ds.y.max()) + 1)
        # Exact-match is only a distinct metric for multi-output targets (§3). For single-output
        # tasks it equals accuracy, so we don't report it (avoids a redundant CSV row that reads
        # like an independent signal).
        multi_output = train_ds.y.ndim > 1
        out_features = int(train_ds.y.shape[-1]) if multi_output else None

    # M3a: optionally couple every arm's unroll depth to a swept task param (e.g. T), so
    # one config sweeps depth with the loop's n_steps tracking the CA step count.
    coupled_steps = None
    if cfg.couple_n_steps_to_param is not None:
        coupled_steps = int(task_params[cfg.couple_n_steps_to_param])

    # M3b: a curriculum trains across a range of CA depths instead of one fixed T. Build the
    # trajectory training set once at T_max; every arm is unrolled to a per-batch depth and
    # (for the loop) supervised step-aligned against the intermediate states. Models are built
    # at depth T_max — the deepest unroll they need and the reference eval depth.
    curriculum = cfg.curriculum
    traj_loader = None
    if curriculum is not None:
        coupled_steps = curriculum.T_max
        traj_ds = make_trajectory_dataset(
            task=task_cfg.name,
            task_cfg=task_params,
            task_seed=this_task_seed,
            sample_seed=task_cfg.train_sample_seed + seed * 100,
            n=task_cfg.n_train,
            T_max=curriculum.T_max,
        )
        traj_loader, _ = make_loaders(
            traj_ds, traj_ds, cfg.train.batch_size, device=cfg.train.device
        )

    device = cfg.train.device
    results = {}
    models = {}
    for arm in cfg.arms:
        # C3: reseed immediately before each arm so model init and the dataloader
        # shuffle stream are identical across arms and independent of arm order.
        torch.manual_seed(seed)
        m = _build_model(arm, in_features, num_classes, out_features, n_steps=coupled_steps)
        # `count_params` is read off the ORIGINAL module: torch.compile returns a wrapper, and
        # the budget-parity check must measure the real parameter set either way.
        m_orig = m
        microbatch_size = (
            arm.microbatch_size
            if arm.microbatch_size is not None
            else cfg.train.microbatch_size
        )
        if cfg.train.compile:
            m = _compile_model(m)
        stable = arm.jac_reg_weight > 0 or arm.fixed_point_weight > 0
        if regression and (curriculum is not None or arm.use_act or arm.n_sup > 1 or stable):
            # M26 regression uses the standard MSE train path only; the curriculum/ACT/N_sup/stable
            # routines are CA-trajectory / classification mechanisms (they build CE losses and
            # exact-match halt targets). Fail loudly rather than silently train on the wrong loss.
            raise ValueError(
                f"arm '{arm.resolved_label()}': regression (objective=regression) supports only "
                "standard train path — curriculum / use_act / n_sup>1 / contraction-reg are "
                "classification routines."
            )
        if cfg.train.amp and curriculum is not None:
            # AMP now covers the standard path AND the DS family (train_deep_supervision /
            # train_act / train_stable — each autocasts its own forward/loss; train_stable keeps
            # its Jacobian probe in fp32 deliberately). The trajectory CURRICULUM routines still
            # raise: they resample the unroll depth per batch, so the readout count varies and
            # they serve closed levers (M3b/M7) rather than the regime these knobs target. Fail
            # loudly rather than silently training some arms in fp16 and others in fp32.
            raise ValueError(
                f"arm '{arm.resolved_label()}': train.amp=true is not supported on the "
                "trajectory curriculum / progressive routines (per-batch depth resampling). "
                "Set amp: false for this experiment."
            )
        if microbatch_size is not None and (
            curriculum is not None or arm.use_act or arm.n_sup > 1 or stable
        ):
            raise ValueError(
                f"arm '{arm.resolved_label()}': train.microbatch_size is supported on the "
                "standard train path only — curriculum / use_act / n_sup>1 / contraction-reg "
                "arms have their own training routines. Set microbatch_size: null for this "
                "experiment."
            )
        if cfg.train.amp and arm.name == "trm_mixer_fused":
            # The fused kernel's extension hardcodes fp32 (TORCH_CHECK requires it) and has no
            # autocast registration, so under amp it would train in fp32 while every OTHER arm's
            # nn.Linear ops autocast to fp16 — a per-arm precision difference smuggled into the
            # reported Δ, defeating the whole point of the "amp must be uniform" contract (PR #35
            # review). Fail loudly rather than silently comparing kernel-vs-eager confounded with
            # fp32-vs-fp16.
            raise ValueError(
                f"arm '{arm.resolved_label()}': train.amp=true is not supported with "
                "trm_mixer_fused — the fused kernel is fp32-only, so it would train at a "
                "different precision than autocast arms. Use 'trm_mixer' under amp, or set "
                "amp: false for this experiment."
            )
        cuda_graph_conflict = curriculum is not None or stable
        if cfg.train.cuda_graph and cuda_graph_conflict:
            # cuda_graph now also covers the DS family: ACT/N_sup run a FIXED number of
            # identically-shaped passes per batch, so the PASS is capturable (fresh-init +
            # carried-state graphs, see _CapturedPassStep). What remains uncapturable is genuinely
            # shape-variable: the curriculum's per-batch depth sampling, and train_stable's
            # torch.func.jvp probe (a fresh graph structure per batch). Fail loudly for those
            # rather than silently falling back.
            raise ValueError(
                f"arm '{arm.resolved_label()}': train.cuda_graph=true is not supported on the "
                "trajectory curriculum / contraction-reg routines (per-batch depth resampling / "
                "a per-batch Jacobian probe have no fixed capturable shape). Set cuda_graph: "
                "false for this experiment."
            )
        if cfg.train.cuda_graph and microbatch_size is not None:
            raise ValueError(
                f"arm '{arm.resolved_label()}': train.cuda_graph and train.microbatch_size "
                "cannot be combined yet. Set one of them off for this experiment."
            )
        if curriculum is not None and stable:
            # The M27 contraction penalty is a standard-train mechanism; combining it with the
            # trajectory curriculum would conflate two schemes (§5.6, one knob per ablation).
            raise ValueError(
                f"arm '{arm.resolved_label()}' sets jac_reg_weight/fixed_point_weight, which is "
                "incompatible with a curriculum run (train_stable is for the standard-train path)."
            )
        if stable and (arm.use_act or arm.n_sup > 1):
            # The ACT / N_sup branches are dispatched BEFORE the stable branch below, so an arm
            # setting both would silently drop the contraction penalty. Fail loudly (§5.6, one
            # knob): train_stable, train_act and train_deep_supervision are distinct routines.
            raise ValueError(
                f"arm '{arm.resolved_label()}' sets jac_reg_weight/fixed_point_weight together "
                "with use_act/n_sup>1; these are mutually exclusive routines (one knob per arm)."
            )
        if curriculum is not None and arm.n_sup > 1:
            # The N_sup detached-carry routine is a standard-train mechanism; combining it with
            # the trajectory curriculum would conflate two different supervision schemes. Fail
            # loudly rather than silently picking one (CLAUDE.md §5.6, one knob per ablation).
            raise ValueError(
                f"arm '{arm.resolved_label()}' sets n_sup>1, which is incompatible with a "
                "curriculum run (train_deep_supervision is for the standard-train path)."
            )
        # --- Speed-mode resolution (train.speed). "manual" keeps the explicit flags; "auto" times
        # the candidate modes this arm admits and picks the fastest (see _autotune_speed_mode).
        arm_amp, arm_cuda_graph = cfg.train.amp, cfg.train.cuda_graph
        speed_mode_used = _speed_mode_label(arm_amp, arm_cuda_graph)
        speed_timings: dict[str, float] | None = None
        standard_path = curriculum is None and not arm.use_act and arm.n_sup <= 1 and not stable
        eval_every = arm.eval_every if arm.eval_seeds is None or seed in arm.eval_seeds else None
        if eval_every is not None and (
            not standard_path or regression or arm.ema_decay is not None
        ):
            raise ValueError("eval_every requires standard classification training without EMA.")
        epoch_accuracy = {}

        def record_epoch(epoch: int) -> None:
            if eval_every is not None and epoch % eval_every == 0:
                # Even an unshuffled test loader consumes CPU RNG on iterator creation.
                # Keep the evaluation out of the training batches' RNG stream.
                with torch.random.fork_rng(devices=[]):
                    epoch_accuracy[epoch] = accuracy(m, test_loader, device)
        if cfg.train.speed == "auto":
            if torch.device(device).type != "cuda":
                # Both knobs are inert on CPU, so there is nothing to choose between; say so
                # rather than burning probe time measuring four identical eager runs.
                speed_mode_used = "eager (cpu: knobs inert)"
            elif not standard_path or microbatch_size is not None:
                # The autotuner probes through `train`, so it can only speak for the standard
                # path. Rather than silently mis-measuring, fall back to the configured flags.
                speed_mode_used = f"{_speed_mode_label(arm_amp, arm_cuda_graph)} (auto n/a here)"
            else:
                candidates = [(False, False), (True, False), (False, True), (True, True)]
                (arm_amp, arm_cuda_graph), speed_timings = _autotune_speed_mode(
                    lambda: _build_model(
                        arm, in_features, num_classes, out_features, n_steps=coupled_steps
                    ),
                    train_loader,
                    candidates=candidates,
                    device=device,
                    lr=cfg.train.lr,
                    weight_decay=cfg.train.weight_decay,
                    deep_supervision_weight=arm.deep_supervision_weight,
                    ema_decay=arm.ema_decay,
                    loss_type="mse" if regression else "ce",
                    probe_steps=cfg.train.speed_probe_steps,
                    amp_static_loss_scale=cfg.train.amp_static_loss_scale,
                )
                speed_mode_used = _speed_mode_label(arm_amp, arm_cuda_graph)
                best_s = speed_timings[speed_mode_used]
                print(
                    f"      [speed:auto] {arm.resolved_label()}: chose {speed_mode_used} "
                    + " | ".join(
                        f"{k}={v:.3f}s" if v != float("inf") else f"{k}=n/a"
                        for k, v in speed_timings.items()
                    )
                    + f"  (best {best_s:.3f}s)"
                )
                # Probing built and trained throwaway models; re-seed so the real arm's init and
                # loader shuffle stream are exactly what they would have been without autotuning.
                torch.manual_seed(seed)
                m = _build_model(
                    arm, in_features, num_classes, out_features, n_steps=coupled_steps
                )
                m_orig = m
                if cfg.train.compile:
                    m = _compile_model(m)

        if curriculum is not None and arm.ds_mode in ("progressive_final", "progressive_step"):
            # M7: Deep Thinking progressive loss (TRM loop arms only; controls take the
            # standard curriculum path below via their "final" ds_mode).
            train_progressive(
                m,
                traj_loader,
                T_min=curriculum.T_min,
                T_max=curriculum.T_max,
                ds_mode=arm.ds_mode,
                alpha=arm.progressive_alpha,
                epochs=cfg.train.epochs,
                lr=cfg.train.lr,
                weight_decay=cfg.train.weight_decay,
                device=device,
                seed=seed,
            )
        elif curriculum is not None:
            train_curriculum(
                m,
                traj_loader,
                T_min=curriculum.T_min,
                T_max=curriculum.T_max,
                ds_mode=arm.ds_mode,
                deep_supervision_weight=arm.deep_supervision_weight,
                ds_stride=arm.ds_stride,
                epochs=cfg.train.epochs,
                lr=cfg.train.lr,
                weight_decay=cfg.train.weight_decay,
                device=device,
                seed=seed,
            )
        elif arm.use_act:
            # M23: ACT adaptive-computation deep supervision (the §4 unbuilt TRM ingredient).
            # n_sup is the max segment count; the halt head enables adaptive test-time compute.
            if arm.name != "trm":
                raise ValueError(
                    f"arm '{arm.resolved_label()}' sets use_act=True, but only 'trm' has a "
                    "halt head."
                )
            train_act(
                m,
                train_loader,
                max_segments=arm.n_sup,
                n_steps=coupled_steps,
                epochs=cfg.train.epochs,
                lr=cfg.train.lr,
                weight_decay=cfg.train.weight_decay,
                deep_supervision_weight=arm.deep_supervision_weight,
                halt_weight=arm.halt_weight,
                ema_decay=arm.ema_decay,
                device=device,
                amp=arm_amp,
                cuda_graph=arm_cuda_graph,
                cuda_graph_tail=cfg.train.cuda_graph_tail,
                amp_static_loss_scale=cfg.train.amp_static_loss_scale,
            )
        elif arm.n_sup > 1:
            # M18 ingredient 1: canonical TRM deep supervision (N_sup detached-carry passes).
            # Coupled depth (if any) flows in as n_steps so each pass unrolls to the task T.
            if arm.name not in ("trm", "trm_decoupled", "trm_mixer", "strm_mixer"):
                # train_deep_supervision needs the init_state/return_state/n_steps forward API;
                # TRM, TRMDecoupled AND TRMMixer all expose it (the mixer carries a per-cell (z,a)
                # state that detaches element-wise exactly like the flat loop's — M29 re-test of the
                # DS mechanism on the cross-cell architecture). The feedforward/untied controls lack
                # the API and would crash on those kwargs — fail loudly with a clear message rather
                # than an opaque TypeError (review fix S3).
                raise ValueError(
                    f"arm '{arm.resolved_label()}' (name '{arm.name}') sets n_sup>1, but only "
                    "'trm'/'trm_decoupled'/'trm_mixer'/'strm_mixer' support the detached-carry "
                    "routine (init_state/return_state)."
                )
            train_deep_supervision(
                m,
                train_loader,
                n_sup=arm.n_sup,
                carry=arm.n_sup_carry,
                n_steps=coupled_steps,
                epochs=cfg.train.epochs,
                lr=cfg.train.lr,
                weight_decay=cfg.train.weight_decay,
                deep_supervision_weight=arm.deep_supervision_weight,
                ema_decay=arm.ema_decay,
                device=device,
                amp=arm_amp,
                cuda_graph=arm_cuda_graph,
                cuda_graph_tail=cfg.train.cuda_graph_tail,
                amp_static_loss_scale=cfg.train.amp_static_loss_scale,
            )
        elif stable:
            # M27: contraction-regularized loop (`trm_stable` / `trm_mixer` — the mixer re-test).
            # Standard train + a Jacobian / fixed-point penalty on the one-step latent map. Needs a
            # `readout` + the init_state/return_state API; `trm` (flat z) and `trm_mixer` (per-cell
            # z) both have it, decoupled/ff/untied do not — fail loudly rather than crash inside
            # torch.func.jvp. (_stable_step_map is shape-agnostic: just readout + one step.)
            if arm.name not in ("trm", "trm_mixer"):
                raise ValueError(
                    f"arm '{arm.resolved_label()}' (name '{arm.name}') sets a contraction-reg "
                    "weight, but only 'trm'/'trm_mixer' have the map train_stable regularizes."
                )
            train_stable(
                m,
                train_loader,
                jac_reg_weight=arm.jac_reg_weight,
                fixed_point_weight=arm.fixed_point_weight,
                n_reg_steps=arm.n_reg_steps,
                epochs=cfg.train.epochs,
                lr=cfg.train.lr,
                weight_decay=cfg.train.weight_decay,
                deep_supervision_weight=arm.deep_supervision_weight,
                ema_decay=arm.ema_decay,
                reg_seed=seed,
                device=device,
                amp=arm_amp,
            )
        else:
            train(
                m,
                train_loader,
                epochs=cfg.train.epochs,
                lr=cfg.train.lr,
                weight_decay=cfg.train.weight_decay,
                deep_supervision_weight=arm.deep_supervision_weight,
                ema_decay=arm.ema_decay,
                loss_type="mse" if regression else "ce",
                device=device,
                amp=arm_amp,
                cuda_graph=arm_cuda_graph,
                cuda_graph_tail=cfg.train.cuda_graph_tail,
                amp_static_loss_scale=cfg.train.amp_static_loss_scale,
                microbatch_size=microbatch_size,
                on_epoch_end=record_epoch if eval_every is not None else None,
            )
        # Training and evaluation have substantially different allocation shapes in the
        # high-channel forecasting runs (AMP microbatches vs fp32 eval batches).  Free only
        # inactive cached blocks at this phase boundary so the eval allocation does not spill
        # into WDDM shared memory on 8GB cards.
        _empty_cuda_cache(device)
        # M26 forecasting: MSE/MAE/R² from the raw regression readout (no argmax). `accuracy`
        # mirrors −mse so the generic curve/baseline plumbing stays meaningful; the reported
        # headline metrics are mse/mae/r2. Train "accuracy" here is −train-MSE (same diagnostic
        # role: a big train/test MSE gap = overfit).
        if regression:
            want_f1 = False
            test_metrics = evaluate_regression(m, test_loader, device)
            _empty_cuda_cache(device)
            train_acc = evaluate_regression(m, train_loader, device)["accuracy"]
            _empty_cuda_cache(device)
            metrics = {
                "accuracy": test_metrics["accuracy"],
                "train_accuracy": train_acc,
                "n_params": m_orig.count_params(),
                "mse": test_metrics["mse"],
                "mae": test_metrics["mae"],
                "r2": test_metrics["r2"],
                "speed_mode": speed_mode_used,
            }
            if speed_timings is not None:
                metrics["speed_timings_s"] = speed_timings
            results[arm.resolved_label()] = metrics
            models[arm.resolved_label()] = m
            continue
        # One forward pass over the test set yields both accuracy and (for multi-output
        # Task B) exact-match; train accuracy is a separate pass. F1 is multilabel-only
        # (M20) so synthetic-task evals stay byte-identical.
        if arm.use_act:
            # M23: ACT arms are evaluated ADAPTIVELY (each example halts when the head says it is
            # solved). Train acc uses the same adaptive prediction for an honest like-for-like.
            want_f1 = False
            test_metrics = evaluate_act(
                m, test_loader, max_segments=arm.n_sup, device=device,
                want_exact_match=multi_output, n_steps=coupled_steps,
            )
            _empty_cuda_cache(device)
            train_acc = evaluate_act(
                m, train_loader, max_segments=arm.n_sup, device=device,
                want_exact_match=False, n_steps=coupled_steps,
            )["accuracy"]
        else:
            want_f1 = task_cfg.name == "multilabel"
            test_metrics = evaluate(
                m, test_loader, device, want_exact_match=multi_output, want_f1=want_f1
            )
            _empty_cuda_cache(device)
            train_acc = accuracy(m, train_loader, device)
        _empty_cuda_cache(device)
        metrics = {
            "accuracy": test_metrics["accuracy"],
            # Train accuracy is the M3a optimization-vs-capacity diagnostic: a loop that
            # fails at high T with *low train acc too* is an optimization failure (Phase 2's
            # step-aligned DS may help), not a capacity verdict against the loop.
            "train_accuracy": train_acc,
            "n_params": m_orig.count_params(),
            # Which speed path actually produced this number. Under `speed: auto` different arms
            # can land on different modes, so a run record that did not say so would hide a
            # per-arm precision difference inside a reported Δ (§11.3's "set knobs uniformly"
            # contract). Recorded always, so manual runs are equally self-describing.
            "speed_mode": speed_mode_used,
        }
        if speed_timings is not None:
            metrics["speed_timings_s"] = speed_timings
        if arm.use_act and "avg_segments" in test_metrics:
            metrics["avg_segments"] = test_metrics["avg_segments"]  # adaptive-compute diagnostic
        if epoch_accuracy:
            metrics["test_accuracy_by_epoch"] = epoch_accuracy
        if multi_output:
            metrics["exact_match"] = test_metrics["exact_match"]
            # M9 coherence diagnostic (whole-row coherence vs raw token-acc); see eval.metrics.
            metrics["coherence_excess"] = test_metrics["coherence_excess"]
            metrics["mean_wrong_per_row"] = test_metrics["mean_wrong_per_row"]
        if arm.strm_probe:
            if arm.name != "strm_mixer":
                raise ValueError("strm_probe requires the strm_mixer arm.")
            metrics["strm_bands"] = probe_strm_bands(m_orig, train_loader, test_loader, device)
        if want_f1:
            # M20: micro/macro-F1 — the honest co-headline to EM on imbalanced multi-label.
            metrics["micro_f1"] = test_metrics["micro_f1"]
            metrics["macro_f1"] = test_metrics["macro_f1"]
        results[arm.resolved_label()] = metrics
        models[arm.resolved_label()] = m

    # M21: optional measurement-only introspection pass. Runs AFTER training on each trained
    # model over a single fixed batch (the first test batch), so it cannot perturb any metric
    # above; when `diagnostics` is unset the whole block is skipped → byte-identical to before.
    diagnostics = {}
    if cfg.diagnostics is not None and cfg.diagnostics.enabled:
        Xb, yb = next(iter(test_loader))
        Xb = Xb.to(device)
        for arm in cfg.arms:
            lbl = arm.resolved_label()
            diagnostics[lbl] = run_introspection(
                models[lbl],
                (Xb, yb),
                overunroll_factor=cfg.diagnostics.overunroll_factor,
                n_random_inits=cfg.diagnostics.n_random_inits,
                power_iter_steps=cfg.diagnostics.power_iter_steps,
                jac_n_examples=cfg.diagnostics.jac_n_examples,
                seed=seed,
            )

    if regression:
        baselines = _regression_baselines(
            test_loader, lookback=int(task_params.get("lookback", 96)), n_vars=out_features
        )
    else:
        baselines = _baselines(test_loader, want_exact_match=multi_output)
    return results, models, baselines, diagnostics


def _std(xs: list[float]) -> float:
    """Sample std (ddof=1); falls back to 0 for a single seed."""
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0


def _aggregate(per_seed: list[dict], labels: list[str]) -> dict:
    """Mean/std (and per-seed) of each metric for each arm across seeds."""
    out = {}
    for lbl in labels:
        accs = [s[lbl]["accuracy"] for s in per_seed]
        stats = {
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": _std(accs),
            "accuracy_per_seed": accs,
            "n_params": per_seed[0][lbl]["n_params"],
        }
        if "train_accuracy" in per_seed[0][lbl]:
            tr = [s[lbl]["train_accuracy"] for s in per_seed]
            stats["train_accuracy_mean"] = float(np.mean(tr))
            stats["train_accuracy_std"] = _std(tr)
        if "exact_match" in per_seed[0][lbl]:
            ems = [s[lbl]["exact_match"] for s in per_seed]
            stats["exact_match_mean"] = float(np.mean(ems))
            stats["exact_match_std"] = _std(ems)
            stats["exact_match_per_seed"] = ems  # M29c audit-gap fix: EM sign-counts re-derivable
        if "coherence_excess" in per_seed[0][lbl]:
            ces = [s[lbl]["coherence_excess"] for s in per_seed]
            stats["coherence_excess_mean"] = float(np.mean(ces))
            stats["coherence_excess_std"] = _std(ces)
            stats["coherence_excess_per_seed"] = ces
            mwr = [s[lbl]["mean_wrong_per_row"] for s in per_seed]
            stats["mean_wrong_per_row_mean"] = float(np.mean(mwr))
            stats["mean_wrong_per_row_std"] = _std(mwr)
        for f1k in ("micro_f1", "macro_f1"):  # M20 multilabel F1 (present only for that task)
            if f1k in per_seed[0][lbl]:
                vals = [s[lbl][f1k] for s in per_seed]
                stats[f"{f1k}_mean"] = float(np.mean(vals))
                stats[f"{f1k}_std"] = _std(vals)
        for rk in ("mse", "mae", "r2"):  # M26 forecasting-regression metrics
            if rk in per_seed[0][lbl]:
                vals = [s[lbl][rk] for s in per_seed]
                stats[f"{rk}_mean"] = float(np.mean(vals))
                stats[f"{rk}_std"] = _std(vals)
        if "avg_segments" in per_seed[0][lbl]:  # M23 ACT adaptive-compute diagnostic
            segs = [s[lbl]["avg_segments"] for s in per_seed]
            stats["avg_segments_mean"] = float(np.mean(segs))
            stats["avg_segments_std"] = _std(segs)
        if "speed_mode" in per_seed[0][lbl]:
            # Carry the speed path into the aggregate so a run record states how its numbers were
            # produced. Deduplicated across seeds and reported as a SORTED LIST rather than a
            # single value: under `speed: auto` the autotuner can pick different modes on
            # different seeds (timings vary run to run), and collapsing that to one label would
            # hide a precision difference inside the reported Δ. A list of length > 1 is the
            # signal to distrust the Δ and pin the mode manually.
            stats["speed_modes"] = sorted({s[lbl]["speed_mode"] for s in per_seed})
        out[lbl] = stats

    if "baseline" in per_seed[0]:
        baselines = [s["baseline"] for s in per_seed]
        out["baseline"] = {
            "mean": float(np.mean(baselines)),
            "std": _std(baselines),
            "per_seed": baselines,
        }
    if "baselines" in per_seed[0]:
        out["baselines"] = {}
        for metric in per_seed[0]["baselines"]:
            vals = [s["baselines"][metric] for s in per_seed]
            out["baselines"][metric] = {
                "mean": float(np.mean(vals)),
                "std": _std(vals),
                "per_seed": vals,
            }
    return out


def _aggregate_diagnostics(per_seed: list[dict], labels: list[str]) -> dict:
    """Mean/std (+ per-seed) of every *scalar* introspection metric, per arm across seeds (M21).

    List-valued trajectories (e.g. the residual curve) are kept per-seed in the JSON record but
    not reduced here — the CSV/summary report the scalar descriptors. Returns ``{}`` when the
    seeds carry no diagnostics (the off path), so callers can treat it as 'no diagnostics ran'.
    """
    if not per_seed or "diagnostics" not in per_seed[0]:
        return {}
    out: dict = {}
    for lbl in labels:
        metrics = {}
        # Union of scalar keys across seeds (recurrent arms carry Some keys controls don't).
        keys = [
            k
            for k, v in per_seed[0]["diagnostics"].get(lbl, {}).items()
            if isinstance(v, (int, float))
        ]
        for k in keys:
            vals = [
                s["diagnostics"][lbl][k]
                for s in per_seed
                if lbl in s.get("diagnostics", {}) and k in s["diagnostics"][lbl]
            ]
            if vals:
                metrics[k] = {"mean": float(np.mean(vals)), "std": _std(vals), "per_seed": vals}
        out[lbl] = metrics
    return out


def run_extrapolation_point(
    cfg: ExperimentConfig,
    task_params: dict,
    seed: int,
    models: dict,
    T_test: int,
    R_test_values: list[int],
    device: str,
) -> tuple[dict, dict]:
    """Evaluate trained models on a task with CA step length T_test, varying R_test."""
    task_cfg = cfg.task
    this_task_seed = task_cfg.task_seed + seed

    # Generate test split with T_test. M38: extrapolation.param=None keeps the task unchanged (the
    # normal test split, per-step decoding only); its train split is unused here, so for synthetic
    # tasks build it at n=1 instead of regenerating it (their splits are independent draws, so the
    # test split is identical either way). Real-data tasks keep the full n_train: their test inputs
    # are normalised with train-split statistics.
    param = cfg.extrapolation.param if cfg.extrapolation is not None else "T"
    test_params = copy.deepcopy(task_params)
    if param is not None:
        test_params[param] = T_test
    shrink_train = param is None and task_cfg.name not in _REAL_DATA_TASKS

    _, test_ds = make_splits(
        task=task_cfg.name,
        task_cfg=test_params,
        task_seed=this_task_seed,
        train_sample_seed=task_cfg.train_sample_seed + seed * 100,
        test_sample_seed=task_cfg.test_sample_seed + seed * 100,
        n_train=1 if shrink_train else task_cfg.n_train,
        n_test=task_cfg.n_test,
        seed=seed,
    )
    _, test_loader = make_loaders(
        test_ds, test_ds, cfg.train.batch_size, device=cfg.train.device
    )
    multi_output = test_ds.y.ndim > 1

    point_results = {}
    for arm in cfg.arms:
        lbl = arm.resolved_label()
        m = models[lbl]

        # recurrent arms (TRM, the decoupled variant, and the M27 mixer) can be unrolled to R'
        # M36c: with ``unroll_untied`` the untied stacks are evaluated at min(R', depth) too.
        unrollable = ("trm", "trm_decoupled", "trm_mixer", "strm_mixer")
        if cfg.extrapolation is not None and cfg.extrapolation.unroll_untied:
            unrollable += (
                "untied_stack", "untied_matched", "untied_mixer", "untied_mixer_matched",
                "untied_strm_matched",
            )
        if arm.name in unrollable:
            for R in R_test_values:
                point_results[(lbl, R)] = evaluate(
                    m, test_loader, device, want_exact_match=multi_output, n_steps=R
                )
        else:
            # Control arm (feedforward) is not recurrent, so R' doesn't apply to it.
            # We evaluate it once, and copy results for all R' to make plotting/CSV easier.
            metrics = evaluate(m, test_loader, device, want_exact_match=multi_output)
            for R in R_test_values:
                point_results[(lbl, R)] = metrics

    return point_results, _baselines(test_loader, want_exact_match=multi_output)


def _compute_seed(
    cfg: ExperimentConfig, task_params: dict, seed: int
) -> tuple[dict, Optional[dict]]:
    """All per-seed work for one axis point: the arm sweep plus, if configured, the depth
    extrapolation for that seed. Returns ``(r_rec, seed_extrap)`` — both fully serializable
    (no models), so this is the unit dispatched to worker processes. It is a pure function of
    ``(cfg, task_params, seed)``: ``run_point`` self-reseeds every arm, so parallel execution
    is bit-identical to serial (CLAUDE.md §5.3).
    """
    r, models, baselines, diagnostics = run_point(cfg, task_params, seed)
    r_rec = {"seed": seed, "baseline": baselines["accuracy"], "baselines": baselines, **r}
    if diagnostics:
        r_rec["diagnostics"] = diagnostics
    seed_extrap = None
    if cfg.extrapolation is not None:
        seed_extrap = {}
        for T_test in cfg.extrapolation.T_values:
            seed_extrap[T_test] = run_extrapolation_point(
                cfg,
                task_params,
                seed,
                models,
                T_test,
                cfg.extrapolation.R_values,
                cfg.train.device,
            )
    return r_rec, seed_extrap


def _init_worker(num_threads: Optional[int]) -> None:
    """Pool initializer: pin each worker to ``num_threads`` so workers × intra-op threads
    don't oversubscribe the CPU (the tiny models are fastest at 1 thread; see TrainConfig)."""
    if num_threads is not None:
        torch.set_num_threads(num_threads)


def _compute_seeds(
    cfg: ExperimentConfig, task_params: dict, seeds: list[int]
) -> list[tuple[dict, Optional[dict]]]:
    """Run ``_compute_seed`` for every seed, serially or across a process pool, preserving
    seed order. Parallelism is opt-in (``parallel_workers``) and bit-identical to serial."""
    workers = min(cfg.parallel_workers, len(seeds))
    if workers <= 1 or len(seeds) <= 1:
        return [_compute_seed(cfg, task_params, s) for s in seeds]
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(cfg.train.num_threads,),
    ) as ex:
        # map preserves input order, so per-seed records stay aligned with `seeds`.
        return list(ex.map(_compute_seed, [cfg] * len(seeds), [task_params] * len(seeds), seeds))


def _checkpoint_seed(
    cfg: ExperimentConfig, task_params: dict, seed: int, source: str,
) -> tuple[dict, Optional[dict]]:
    """Resume long serial sweeps from complete seed records at the same revision."""
    key = json.dumps(
        [source, torch.__version__, cfg.model_dump(mode="json"), task_params, seed], sort_keys=True
    )
    digest = hashlib.sha256(key.encode()).hexdigest()[:24]
    directory = Path(cfg.results_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"seed_checkpoint_{digest}.json"
    if path.exists():
        record, encoded = json.loads(path.read_text(encoding="utf-8"))
        extrap = None if encoded is None else {
            int(depth): ({tuple(k): v for k, v in measures}, baseline)
            for depth, (measures, baseline) in encoded.items()
        }
        return record, extrap

    record, extrap = _compute_seed(cfg, task_params, seed)
    encoded = None if extrap is None else {
        depth: [list(measures.items()), baseline]
        for depth, (measures, baseline) in extrap.items()
    }
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=directory, suffix=".json", delete=False
    ) as stream:
        json.dump([record, encoded], stream)
        temporary = Path(stream.name)
    temporary.replace(path)
    return record, extrap


def _aggregate_extrapolation(
    all_seed_extrap: list[tuple[dict, dict]],
    labels: list[str],
    T_values: list[int],
    R_values: list[int],
    delta_pairs: Optional[list[list[str]]] = None,
) -> dict:
    agg = {}
    for T in T_values:
        agg[T] = {}
        baseline_maps = [seed_data[T][1] for seed_data in all_seed_extrap]
        baselines = [b["accuracy"] for b in baseline_maps]
        agg[T]["baseline_mean"] = float(np.mean(baselines))
        agg[T]["baseline_std"] = _std(baselines)
        agg[T]["baselines"] = {
            metric: {
                "mean": float(np.mean([b[metric] for b in baseline_maps])),
                "std": _std([b[metric] for b in baseline_maps]),
            }
            for metric in baseline_maps[0]
        }
        for R in R_values:
            agg[T][R] = {}
            per_seed_acc = {}  # lbl -> per-seed accuracies, kept so cells can be paired-tested
            for lbl in labels:
                accs = [seed_data[T][0][(lbl, R)]["accuracy"] for seed_data in all_seed_extrap]
                per_seed_acc[lbl] = accs
                stats = {
                    "accuracy_mean": float(np.mean(accs)),
                    "accuracy_std": _std(accs),
                    "accuracy_per_seed": accs,
                }
                if "exact_match" in all_seed_extrap[0][T][0][(lbl, R)]:
                    ems = [
                        seed_data[T][0][(lbl, R)]["exact_match"] for seed_data in all_seed_extrap
                    ]
                    stats["exact_match_mean"] = float(np.mean(ems))
                    stats["exact_match_std"] = _std(ems)
                    stats["exact_match_per_seed"] = ems
                agg[T][R][lbl] = stats
            # Paired Δ + sign test per (T, R') cell, so the extrapolation diagonal (R'=T) —
            # which carries the milestone headline (e.g. the M3b short-horizon stepDS win) —
            # gets the SAME paired significance every other Δ in the run gets, not eyeballed
            # bands. (Review fix M2: per-seed extrapolation data is retained for this.)
            if delta_pairs:
                cell_deltas = {}
                for a, b in delta_pairs:
                    if a in per_seed_acc and b in per_seed_acc:
                        cell_deltas[f"{a}-{b}"] = delta_report(
                            per_seed_acc[a], per_seed_acc[b], label="accuracy"
                        )
                agg[T][R]["_deltas"] = cell_deltas
    return agg


def budget_audit(points: list[dict], labels: list[str], cfg: ExperimentConfig) -> dict:
    """Verify every param-matched arm stays within `budget_tol` of the reference, per cell.

    The M3a confound guard (LOG.md / CLAUDE.md §11): a depth sweep only attributes its Δ to
    *depth* if the parameter budget is held fixed across every arm AND every T. The reference
    arm (the loop) defines the budget; arms listed in `budget_ceiling` (e.g. the ~n_steps×
    `untied_stack`) are deliberately non-matched and exempt. Returns per-cell rows plus a
    `breaches` list — arms that broke tolerance without being a declared ceiling. A breach on
    the loop/ff_matched (the depth-attribution arms) is a blocker; a breach on `untied_matched`
    is the expected width-quantization finding (narrow blocks at high T), surfaced not hidden.
    """
    ref = cfg.budget_reference
    tol = cfg.budget_tol
    ceiling = set(cfg.budget_ceiling)
    rows = []
    breaches = []
    for p in points:
        ref_params = p["agg"][ref]["n_params"]
        for lbl in labels:
            n = p["agg"][lbl]["n_params"]
            ratio = n / ref_params if ref_params else float("nan")
            if lbl == ref:
                role = "reference"
            elif lbl in ceiling:
                role = "ceiling"
            else:
                role = "matched"
            within = role == "ceiling" or abs(ratio - 1.0) <= tol
            rows.append(
                {
                    "config": p["label"],
                    "arm": lbl,
                    "n_params": n,
                    "ref_params": ref_params,
                    "ratio": ratio,
                    "role": role,
                    "within_tol": within,
                }
            )
            if role == "matched" and not within:
                breaches.append((p["label"], lbl, ratio))
    return {"rows": rows, "breaches": breaches, "tol": tol, "reference": ref}


def cv_sign_test_status(task_name: str, task_params: dict, seeds: list[int]) -> tuple[bool, str]:
    """Whether the paired sign test is valid for ONE axis point, plus a human-readable reason.

    Synthetic tasks always qualify: each seed draws a fresh function + rows, so the per-seed Δs are
    independent. Real ``multilabel`` qualifies ONLY under K-fold CV — i.e. ``n_folds`` is set AND
    the selected seeds map to **distinct** folds (``fold = seed % n_folds``, the mapping `run_point`
    → `make_multilabel_splits(fold=seed)` uses), so every per-seed Δ is on a DISJOINT, independent
    test fold. It is suppressed when:
      - there is no ``n_folds`` (legacy random-split mode — successive test sets overlap ~0.30), or
      - two selected seeds share a fold (``seed % n_folds`` collides, e.g. ``n_folds < len(seeds)``)
        then those per-seed Δs are on the SAME/overlapping test data, so a binomial p-value would be
        anti-conservative (the exact non-independence CV was meant to remove; M20 review).
    Computed from the **per-point** ``task_params`` (not the base config) so a sweep/grid that
    overrides ``n_folds`` is honoured.
    """
    if task_name not in _REAL_DATA_TASKS:
        return True, "independent (fresh function + rows per seed)"
    # M26/M34 forecasting: the expanding-window backtest maps seed → a DISJOINT chronological test
    # block (fold = seed % n_folds), same validity condition as multilabel K-fold — and stronger,
    # since each block's train set is its own past prefix (more independent than K-fold's shared
    # train). NOTE: this branch previously special-cased only "etth1" (missing "weather" and the
    # other forecast tasks) — a latent gap that happened not to matter for any committed result,
    # since every forecasting config to date used exactly n_folds=10 distinct seeds (0..9), so the
    # collision check below would have passed either way.
    n_folds = task_params.get("n_folds", 10 if task_name in _FORECAST_TASKS else None)
    if not n_folds:
        return False, "random real-data splits overlap and are not independent"
    folds = [s % int(n_folds) for s in seeds]
    if len(set(folds)) != len(folds):
        return (
            False,
            f"selected seeds map to {len(set(folds))} distinct fold(s) of {len(folds)} seeds "
            f"(seed % n_folds collides; need n_folds ≥ #seeds with distinct residues)",
        )
    kind = (
        "expanding-window backtest blocks"
        if task_name in _FORECAST_TASKS
        else "K-fold test sets"
    )
    return (
        True,
        f"DISJOINT {kind} (treat p as indicative, cf. Dietterich 1998)",
    )


def main():
    # Windows console encoding is ambient, environment-dependent state (chcp / codepage), not a
    # property of this script — stdout can silently be non-UTF-8 even under an otherwise-identical
    # invocation. Report lines use Δ/±/− (outside cp1252), so an unlucky codepage raises
    # UnicodeEncodeError mid-sweep and silently drops every Δ line printed after the crash. Force
    # UTF-8 so output doesn't depend on how the shell happened to be started.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None, help="override: run a single seed")
    parser.add_argument("--resume", action="store_true",
                        help="run seeds serially and reuse completed checkpoints at this revision")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = ExperimentConfig(**raw)
    checkpoint_source = _git_sha() if args.resume else None
    if checkpoint_source is not None and (
        not checkpoint_source or any(c not in "0123456789abcdef" for c in checkpoint_source)
    ):
        raise ValueError("--resume requires a clean Git revision for its seed checkpoints.")

    # Pin CPU threads before any tensor work. For the tiny models here, torch's default
    # (= core count) oversubscribes and is much slower than 1 thread, especially on
    # many-core cloud machines (see TrainConfig.num_threads). Bit-identical to the default.
    if cfg.train.num_threads is not None:
        torch.set_num_threads(cfg.train.num_threads)

    seeds = [args.seed] if args.seed is not None else cfg.seeds
    labels = [a.resolved_label() for a in cfg.arms]

    # Outer axis: a single point, a 1-D `sweep` curve, or an N-D `grid` of configs.
    # Each entry is (human label, task-param overrides) — see ExperimentConfig.axis_points.
    axis_points = cfg.axis_points()

    points = []  # one entry per axis point
    extrap_results = None
    # (point label, extrapolation aggregate) for EVERY axis point. M38: the record used to keep
    # only the last point's aggregate (`extrap_results` is overwritten at each point).
    extrap_by_point: list[tuple[str, dict]] = []

    for point_label, overrides in axis_points:
        task_params = copy.deepcopy(cfg.task.params)
        task_params.update(overrides)
        # Gate the paired sign test PER POINT, from the actual (possibly grid-overridden) params and
        # the selected seeds: only emit binomial p-values when every seed lands on a distinct,
        # disjoint test fold (see cv_sign_test_status). Otherwise report Δ ± std without a p-value.
        paired_sign_tests, sign_reason = cv_sign_test_status(cfg.task.name, task_params, seeds)
        print(f"\n=== {point_label} ===")

        per_seed = []
        all_seed_extrap = []
        # Seeds are independent (each self-reseeds), so they run serially or across a process
        # pool per `parallel_workers` — same results either way. Printing stays in seed order.
        seed_outputs = (
            (_checkpoint_seed(cfg, task_params, seed, checkpoint_source) for seed in seeds)
            if checkpoint_source is not None else _compute_seeds(cfg, task_params, seeds)
        )
        for seed, (r_rec, seed_extrap) in zip(seeds, seed_outputs):
            per_seed.append(r_rec)
            summary = "  ".join(f"{lbl}={r_rec[lbl]['accuracy']:.3f}" for lbl in labels)
            print(f"  [seed={seed}] {summary} (baseline={r_rec['baseline']:.3f})")
            if seed_extrap is not None:
                all_seed_extrap.append(seed_extrap)

        agg = _aggregate(per_seed, labels)
        print(
            f"  {'majority_baseline':>16}: "
            f"acc {agg['baseline']['mean']:.4f} ± {agg['baseline']['std']:.4f}"
        )
        if "exact_match" in agg.get("baselines", {}):
            b = agg["baselines"]["exact_match"]
            print(f"  {'subset_baseline':>16}: EM  {b['mean']:.4f} ± {b['std']:.4f}")
        if cfg.task.name == "multilabel":
            print(f"  sign tests {'over' if paired_sign_tests else 'skipped:'} {sign_reason}")
        for lbl in labels:
            a = agg[lbl]
            print(f"  {lbl:>16}: acc {a['accuracy_mean']:.4f} ± {a['accuracy_std']:.4f}")

        # Exact-match is a distinct, meaningful signal on multi-output tasks (Task B),
        # so we report its paired Δ *with variance* too — not just a point estimate.
        multi_output = "exact_match" in per_seed[0][labels[0]]

        deltas = {}
        for a, b in cfg.resolved_deltas():
            rep = delta_report(
                [s[a]["accuracy"] for s in per_seed],
                [s[b]["accuracy"] for s in per_seed],
                label="accuracy",
                paired_sign_test=paired_sign_tests,
            )
            deltas[f"{a}-{b}"] = {"accuracy": rep}
            line = f"  Δ({a} − {b}) = {rep['delta_mean']:+.4f} ± {rep['delta_std']:.4f}"
            if multi_output:
                em_rep = delta_report(
                    [s[a]["exact_match"] for s in per_seed],
                    [s[b]["exact_match"] for s in per_seed],
                    label="exact_match",
                    paired_sign_test=paired_sign_tests,
                )
                deltas[f"{a}-{b}"]["exact_match"] = em_rep
                line += f"  [EM {em_rep['delta_mean']:+.4f} ± {em_rep['delta_std']:.4f}]"
                # M20: F1 is the honest co-headline on imbalanced multi-label (EM over-rewards
                # modal label-combos). Δ on micro/macro-F1 reported with the same paired stats.
                for f1k, tag in (("micro_f1", "miF1"), ("macro_f1", "maF1")):
                    if f1k in per_seed[0][a]:
                        f1_rep = delta_report(
                            [s[a][f1k] for s in per_seed],
                            [s[b][f1k] for s in per_seed],
                            label=f1k,
                            paired_sign_test=paired_sign_tests,
                        )
                        deltas[f"{a}-{b}"][f1k] = f1_rep
                        line += f"  [{tag} {f1_rep['delta_mean']:+.4f} ± {f1_rep['delta_std']:.4f}]"
                if "coherence_excess" in per_seed[0][a]:
                    ce_rep = delta_report(
                        [s[a]["coherence_excess"] for s in per_seed],
                        [s[b]["coherence_excess"] for s in per_seed],
                        label="coherence_excess",
                        paired_sign_test=paired_sign_tests,
                    )
                    deltas[f"{a}-{b}"]["coherence_excess"] = ce_rep
                    line += f"  [coh {ce_rep['delta_mean']:+.4f} ± {ce_rep['delta_std']:.4f}]"
            # M26: forecasting-regression Δs (lower MSE/MAE is better, so a NEGATIVE Δ favours the
            # first arm — the opposite sign convention to accuracy; the writeup states this).
            for rk, tag in (("mse", "MSE"), ("mae", "MAE"), ("r2", "R2")):
                if rk in per_seed[0][a]:
                    r_rep = delta_report(
                        [s[a][rk] for s in per_seed],
                        [s[b][rk] for s in per_seed],
                        label=rk,
                        paired_sign_test=paired_sign_tests,
                    )
                    deltas[f"{a}-{b}"][rk] = r_rep
                    line += f"  [{tag} {r_rep['delta_mean']:+.4f} ± {r_rep['delta_std']:.4f}]"
            # M29c ceiling-tie guard: flag any metric whose SIGNIFICANT raw sign test (p<.05)
            # collapses under the near-tie-robust test — a warning that the sign count is riding
            # near-saturation ties (read sign_p_robust in the deltas CSV before claiming the win).
            for m_rep in deltas[f"{a}-{b}"].values():
                st, st_rob = m_rep.get("sign_test"), m_rep.get("sign_test_robust")
                if st and st_rob and st["p_value"] < 0.05 <= st_rob["p_value"]:
                    line += (
                        f"  ⚠ {m_rep['label']}: {m_rep['n_near_tie']}/{m_rep['n_seeds']} near-ties"
                        f" ⇒ robust p={st_rob['p_value']:.3f} (raw p={st['p_value']:.3f})"
                    )
            print(line)

        # Aggregate extrapolation results across seeds
        if cfg.extrapolation is not None:
            extrap_results = _aggregate_extrapolation(
                all_seed_extrap,
                labels,
                cfg.extrapolation.T_values,
                cfg.extrapolation.R_values,
                delta_pairs=cfg.resolved_deltas(),
            )
            extrap_by_point.append((point_label, extrap_results))
            print("\n=== Depth Extrapolation Summary ===")
            for T in cfg.extrapolation.T_values:
                base_mean = extrap_results[T]["baseline_mean"]
                base_std = extrap_results[T]["baseline_std"]
                print(f"  Task T={T} (baseline: {base_mean:.3f}±{base_std:.3f}):")
                for R in cfg.extrapolation.R_values:
                    arm_summaries = []
                    for lbl in labels:
                        acc_mean = extrap_results[T][R][lbl]["accuracy_mean"]
                        acc_std = extrap_results[T][R][lbl]["accuracy_std"]
                        summary_str = f"{lbl}(R'={R})={acc_mean:.3f}±{acc_std:.3f}"
                        if "exact_match_mean" in extrap_results[T][R][lbl]:
                            em_mean = extrap_results[T][R][lbl]["exact_match_mean"]
                            em_std = extrap_results[T][R][lbl]["exact_match_std"]
                            summary_str += f" [EM:{em_mean:.3f}±{em_std:.3f}]"
                        arm_summaries.append(summary_str)
                    print(f"    Unroll R'={R:2d}:  " + "  ".join(arm_summaries))

        # M21: aggregate the introspection descriptors (no-op when diagnostics are off).
        diag_agg = _aggregate_diagnostics(per_seed, labels)
        if diag_agg:
            print("  --- diagnostics (mean over seeds) ---")
            for lbl in labels:
                dm = diag_agg.get(lbl, {})
                bits = []
                for k in ("spectral_radius_mean", "operator_norm_mean", "za_alignment",
                          "acc_overunroll_drop", "effective_rank", "lipschitz_product"):
                    if k in dm:
                        bits.append(f"{k}={dm[k]['mean']:.3f}")
                if bits:
                    print(f"  {lbl:>16}: " + "  ".join(bits))

        points.append(
            {
                "label": point_label,
                "overrides": overrides,
                "multi_output": multi_output,
                "agg": agg,
                "deltas": deltas,
                "diagnostics": diag_agg,
                "seeds": per_seed,
                **({"extrapolation": extrap_results} if cfg.extrapolation is not None else {}),
            }
        )

    # --- write run record + the curve artifacts ---
    out_dir = Path(cfg.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    tag = Path(args.config).stem

    record = {
        "config": cfg.model_dump(),
        "git_sha": _git_sha(),
        "timestamp": stamp,
        "seeds": seeds,
        "points": points,
    }
    if extrap_results is not None:
        record["extrapolation"] = extrap_results
    # Compute the budget audit BEFORE the JSON dump so the confound-guard table is embedded in
    # the canonical run record (§5.7), not only the side-car CSV (review fix m1).
    audit = budget_audit(points, labels, cfg) if cfg.budget_reference is not None else None
    if audit is not None:
        record["budget_audit"] = audit

    json_path = out_dir / f"{tag}_{stamp}.json"
    with open(json_path, "w") as f:
        json.dump(record, f, indent=2)

    # Per-arm curve CSV. `config` holds the axis-point label ("single", "k=4",
    # "rule=30, w=9", ...) so the same writer serves a single run, a 1-D sweep and an
    # N-D grid alike.
    csv_path = out_dir / f"{tag}_{stamp}_curve.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "arm", "metric", "mean", "std", "n_params"])
        for p in points:
            w.writerow(
                [
                    p["label"],
                    "baseline",
                    "accuracy",
                    p["agg"]["baseline"]["mean"],
                    p["agg"]["baseline"]["std"],
                    0,
                ]
            )
            if "exact_match" in p["agg"].get("baselines", {}):
                b = p["agg"]["baselines"]["exact_match"]
                w.writerow([p["label"], "baseline", "exact_match", b["mean"], b["std"], 0])
            for rk in ("mse", "mae", "r2"):  # M26 persistence-forecast baseline
                if rk in p["agg"].get("baselines", {}):
                    b = p["agg"]["baselines"][rk]
                    w.writerow([p["label"], "baseline", rk, b["mean"], b["std"], 0])
            for lbl in labels:
                a = p["agg"][lbl]
                w.writerow(
                    [
                        p["label"],
                        lbl,
                        "accuracy",
                        a["accuracy_mean"],
                        a["accuracy_std"],
                        a["n_params"],
                    ]
                )
                if "train_accuracy_mean" in a:
                    w.writerow(
                        [
                            p["label"],
                            lbl,
                            "train_accuracy",
                            a["train_accuracy_mean"],
                            a["train_accuracy_std"],
                            a["n_params"],
                        ]
                    )
                if "exact_match_mean" in a:
                    w.writerow(
                        [
                            p["label"],
                            lbl,
                            "exact_match",
                            a["exact_match_mean"],
                            a["exact_match_std"],
                            a["n_params"],
                        ]
                    )
                for f1k in ("micro_f1", "macro_f1"):  # M20 multilabel F1 co-headline
                    if f"{f1k}_mean" in a:
                        w.writerow(
                            [
                                p["label"],
                                lbl,
                                f1k,
                                a[f"{f1k}_mean"],
                                a[f"{f1k}_std"],
                                a["n_params"],
                            ]
                        )
                for rk in ("mse", "mae", "r2"):  # M26 forecasting-regression metrics
                    if f"{rk}_mean" in a:
                        w.writerow(
                            [p["label"], lbl, rk, a[f"{rk}_mean"], a[f"{rk}_std"], a["n_params"]]
                        )
                if "avg_segments_mean" in a:  # M23 ACT adaptive-compute diagnostic
                    w.writerow(
                        [
                            p["label"],
                            lbl,
                            "avg_segments",
                            a["avg_segments_mean"],
                            a["avg_segments_std"],
                            a["n_params"],
                        ]
                    )
                if "coherence_excess_mean" in a:
                    w.writerow(
                        [
                            p["label"],
                            lbl,
                            "coherence_excess",
                            a["coherence_excess_mean"],
                            a["coherence_excess_std"],
                            a["n_params"],
                        ]
                    )
                    w.writerow(
                        [
                            p["label"],
                            lbl,
                            "mean_wrong_per_row",
                            a["mean_wrong_per_row_mean"],
                            a["mean_wrong_per_row_std"],
                            a["n_params"],
                        ]
                    )

    # Per-config Δ table — THE deliverable (CLAUDE.md §2: a result is a Δ, never a lone
    # arm number). One row per (config, delta-pair, metric) with paired mean ± std.
    deltas_csv_path = out_dir / f"{tag}_{stamp}_deltas.csv"
    with open(deltas_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "config",
                "delta",
                "metric",
                "delta_mean",
                "delta_std",
                "n_seeds",
                "sign_pos",
                "sign_neg",
                "sign_p",
                "n_near_tie",  # M29c: seeds within near_tie_eps of a tie (ceiling-tie guard)
                "sign_p_robust",  # sign p with near-ties dropped — read WITH sign_p, not instead
            ]
        )
        for p in points:
            for pair, reps in p["deltas"].items():
                for metric, rep in reps.items():
                    st = rep.get("sign_test") or {}
                    st_rob = rep.get("sign_test_robust") or {}
                    w.writerow(
                        [
                            p["label"],
                            pair,
                            metric,
                            rep["delta_mean"],
                            rep["delta_std"],
                            rep["n_seeds"],
                            st.get("n_pos", ""),
                            st.get("n_neg", ""),
                            st.get("p_value", ""),
                            rep.get("n_near_tie", ""),
                            st_rob.get("p_value", ""),
                        ]
                    )

    print(f"\nResults : {json_path}")
    print(f"Curve   : {csv_path}")
    print(f"Deltas  : {deltas_csv_path}")

    # M21: side-car introspection table — one row per (config, arm, diagnostic) with mean ± std
    # across seeds. Written only when diagnostics ran (the off path skips it entirely).
    if any(p.get("diagnostics") for p in points):
        diag_csv_path = out_dir / f"{tag}_{stamp}_diagnostics.csv"
        with open(diag_csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["config", "arm", "metric", "mean", "std", "n_seeds"])
            for p in points:
                for lbl in labels:
                    for metric, st in p.get("diagnostics", {}).get(lbl, {}).items():
                        w.writerow(
                            [p["label"], lbl, metric, st["mean"], st["std"], len(st["per_seed"])]
                        )
        print(f"Diag    : {diag_csv_path}")

    # Budget-parity audit (M3a confound guard): write the realized-param table and flag any
    # matched arm that drifted out of tolerance. `audit` was computed above for the run record.
    if audit is not None:
        params_csv_path = out_dir / f"{tag}_{stamp}_params.csv"
        with open(params_csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["config", "arm", "n_params", "ref_params", "ratio", "role", "within_tol"])
            for r in audit["rows"]:
                w.writerow(
                    [
                        r["config"],
                        r["arm"],
                        r["n_params"],
                        r["ref_params"],
                        f"{r['ratio']:.4f}",
                        r["role"],
                        r["within_tol"],
                    ]
                )
        record["budget_audit"] = audit
        print(f"Params  : {params_csv_path}")
        tol_pct = audit["tol"] * 100
        if audit["breaches"]:
            print(
                f"  ⚠ BUDGET PARITY: {len(audit['breaches'])} matched-arm cell(s) "
                f"exceeded ±{tol_pct:.0f}% vs '{audit['reference']}':"
            )
            for cell, lbl, ratio in audit["breaches"]:
                print(f"      [{cell}] {lbl}: ratio {ratio:.4f}")
            print(
                "    NOTE: a breach on the loop/ff_matched is a depth-attribution blocker; "
                "a breach on untied_matched is the expected high-T width-quantization "
                "finding (narrow blocks) — see LOG.md."
            )
        else:
            print(f"  ✓ BUDGET PARITY: all matched arms within ±{tol_pct:.0f}% per cell.")
    # The line-plot only makes sense for a 1-D numeric sweep; a grid is summarised by
    # the CSVs above.
    if cfg.sweep is not None:
        _maybe_plot(points, labels, cfg.sweep.param, out_dir / f"{tag}_{stamp}_curve.png")

    # M3a: when depth is coupled to a swept param, draw accuracy-vs-depth and Δ-vs-depth
    # curves faceted by the remaining grid axes (rule, w) — the depth-budget deliverable.
    if cfg.couple_n_steps_to_param is not None:
        _maybe_plot_depth_budget(
            points,
            labels,
            cfg.couple_n_steps_to_param,
            cfg.resolved_deltas(),
            out_dir / f"{tag}_{stamp}_depth_curve.png",
            out_dir / f"{tag}_{stamp}_depth_deltas.png",
        )

    if extrap_results is not None:
        extrap_csv_path = out_dir / f"{tag}_{stamp}_extrapolation.csv"
        with open(extrap_csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["config", "T_test", "R_test", "arm", "metric", "mean", "std"])
            for cfg_label, ex in extrap_by_point:
                for T in cfg.extrapolation.T_values:
                    # Write baseline row for this T_test
                    w.writerow(
                        [
                            cfg_label,
                            T,
                            0,
                            "baseline",
                            "accuracy",
                            ex[T]["baseline_mean"],
                            ex[T]["baseline_std"],
                        ]
                    )
                    if "exact_match" in ex[T].get("baselines", {}):
                        b = ex[T]["baselines"]["exact_match"]
                        w.writerow(
                            [cfg_label, T, 0, "baseline", "exact_match", b["mean"], b["std"]]
                        )
                    for R in cfg.extrapolation.R_values:
                        for lbl in labels:
                            stats = ex[T][R][lbl]
                            w.writerow(
                                [
                                    cfg_label,
                                    T,
                                    R,
                                    lbl,
                                    "accuracy",
                                    stats["accuracy_mean"],
                                    stats["accuracy_std"],
                                ]
                            )
                            if "exact_match_mean" in stats:
                                w.writerow(
                                    [
                                        cfg_label,
                                        T,
                                        R,
                                        lbl,
                                        "exact_match",
                                        stats["exact_match_mean"],
                                        stats["exact_match_std"],
                                    ]
                                )
        print(f"Extrap  : {extrap_csv_path}")

        # Paired Δ + sign test per (T_test, R') cell — so the extrapolation diagonal carries
        # the same significance call as every other Δ in the run (review fix M2).
        extrap_deltas_path = out_dir / f"{tag}_{stamp}_extrapolation_deltas.csv"
        with open(extrap_deltas_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["config", "T_test", "R_test", "delta", "delta_mean", "delta_std",
                 "sign_pos", "sign_neg", "sign_p"]
            )
            for cfg_label, ex in extrap_by_point:
                for T in cfg.extrapolation.T_values:
                    for R in cfg.extrapolation.R_values:
                        for pair, rep in ex[T][R].get("_deltas", {}).items():
                            st = rep.get("sign_test") or {}
                            w.writerow(
                                [
                                    cfg_label,
                                    T,
                                    R,
                                    pair,
                                    rep["delta_mean"],
                                    rep["delta_std"],
                                    st.get("n_pos", ""),
                                    st.get("n_neg", ""),
                                    st.get("p_value", ""),
                                ]
                            )
        print(f"ExtrapΔ : {extrap_deltas_path}")

        _maybe_plot_extrapolation(
            extrap_results,
            labels,
            cfg.extrapolation.R_values,
            cfg.extrapolation.T_values,
            out_dir / f"{tag}_{stamp}_extrapolation.png",
        )


def _maybe_plot(points, labels, sweep_param, out_path):
    """Render the curve with variance bands if matplotlib is available; else skip."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("Plot    : skipped (matplotlib not installed; CSV holds the curve)")
        return
    xs = [p["overrides"][sweep_param] for p in points]
    fig, ax = plt.subplots()
    for lbl in labels:
        means = np.array([p["agg"][lbl]["accuracy_mean"] for p in points])
        stds = np.array([p["agg"][lbl]["accuracy_std"] for p in points])
        ax.plot(xs, means, marker="o", label=lbl)
        ax.fill_between(xs, means - stds, means + stds, alpha=0.2)
    # Draw the majority-class baseline so a degenerate sweep point is obvious at a
    # glance (parity with the extrapolation plot, which already shows it).
    if "baseline" in points[0]["agg"]:
        base = np.array([p["agg"]["baseline"]["mean"] for p in points])
        ax.plot(xs, base, color="gray", linestyle="--", label="majority baseline")
    ax.set_xlabel(sweep_param)
    ax.set_ylabel("test accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Plot    : {out_path}")


def _group_by_other_axes(points, coupled_param):
    """Group axis points by every grid key except the coupled one (e.g. by (rule, w)).

    Returns an ordered dict {group_label: [(coupled_value, point), ...] sorted by value}.
    Used by the M3a depth-budget plot: one facet per (rule, w), the coupled param (T) on x.
    """
    groups: dict = {}
    for p in points:
        ov = p["overrides"]
        if coupled_param not in ov:
            continue
        other = {k: v for k, v in ov.items() if k != coupled_param}
        glabel = ", ".join(f"{k}={other[k]}" for k in sorted(other)) or "all"
        groups.setdefault(glabel, []).append((ov[coupled_param], p))
    for g in groups.values():
        g.sort(key=lambda t: t[0])
    return groups


def _maybe_plot_depth_budget(points, labels, coupled_param, delta_pairs, out_curve, out_deltas):
    """M3a deliverable: accuracy-vs-T and Δ-vs-T curves, one facet per (rule, w) group."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("Depth Plot: skipped (matplotlib not installed; CSVs hold the curves)")
        return

    groups = _group_by_other_axes(points, coupled_param)
    if not groups:
        return
    glabels = list(groups.keys())

    # --- Figure 1: per-arm test accuracy vs the coupled param (T), faceted by group. ---
    fig, axes = plt.subplots(1, len(glabels), figsize=(5 * len(glabels), 4.2), squeeze=False)
    for j, gl in enumerate(glabels):
        ax = axes[0][j]
        xs = [v for v, _ in groups[gl]]
        for lbl in labels:
            means = np.array([p["agg"][lbl]["accuracy_mean"] for _, p in groups[gl]])
            stds = np.array([p["agg"][lbl]["accuracy_std"] for _, p in groups[gl]])
            ax.plot(xs, means, marker="o", label=lbl)
            ax.fill_between(xs, means - stds, means + stds, alpha=0.2)
        base = np.array([p["agg"]["baseline"]["mean"] for _, p in groups[gl]])
        ax.plot(xs, base, color="gray", linestyle="--", label="majority baseline")
        ax.set_title(gl)
        ax.set_xlabel(coupled_param)
        ax.set_ylabel("test accuracy")
        ax.set_xticks(xs)
        ax.legend(fontsize=8)
    fig.suptitle("M3a: test accuracy vs depth at fixed budget")
    fig.tight_layout()
    fig.savefig(out_curve, dpi=120)
    plt.close(fig)
    print(f"Depth Plot: {out_curve}")

    # --- Figure 2: headline Δ(recurrent − control) vs the coupled param, faceted by group. ---
    fig, axes = plt.subplots(1, len(glabels), figsize=(5 * len(glabels), 4.2), squeeze=False)
    for j, gl in enumerate(glabels):
        ax = axes[0][j]
        xs = [v for v, _ in groups[gl]]
        for a, b in delta_pairs:
            key = f"{a}-{b}"
            means, stds = [], []
            for _, p in groups[gl]:
                rep = p["deltas"].get(key, {}).get("accuracy")
                means.append(rep["delta_mean"] if rep else np.nan)
                stds.append(rep["delta_std"] if rep else 0.0)
            means = np.array(means)
            stds = np.array(stds)
            ax.plot(xs, means, marker="o", label=f"Δ({a}−{b})")
            ax.fill_between(xs, means - stds, means + stds, alpha=0.2)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title(gl)
        ax.set_xlabel(coupled_param)
        ax.set_ylabel("Δ test accuracy (loop − control)")
        ax.set_xticks(xs)
        ax.legend(fontsize=8)
    fig.suptitle("M3a: Δ(loop − control) vs depth at fixed budget")
    fig.tight_layout()
    fig.savefig(out_deltas, dpi=120)
    plt.close(fig)
    print(f"Δ Plot   : {out_deltas}")


def _maybe_plot_extrapolation(extrap_results, labels, R_values, T_values, out_path):
    """Render extrapolation plots if matplotlib is available; else skip."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("Extrap Plot: skipped (matplotlib not installed; CSV holds the curve)")
        return

    fig, axes = plt.subplots(len(T_values), 1, figsize=(8, 4 * len(T_values)), sharex=False)
    if len(T_values) == 1:
        axes = [axes]

    for idx, T in enumerate(T_values):
        ax = axes[idx]
        for lbl in labels:
            means = []
            stds = []
            for R in R_values:
                stats = extrap_results[T][R][lbl]
                means.append(stats["accuracy_mean"])
                stds.append(stats["accuracy_std"])
            means = np.array(means)
            stds = np.array(stds)
            ax.plot(R_values, means, marker="o", label=lbl)
            ax.fill_between(R_values, means - stds, means + stds, alpha=0.2)

        # Plot majority baseline as a horizontal line
        ax.axhline(
            extrap_results[T]["baseline_mean"],
            color="gray",
            linestyle="--",
            label="majority baseline",
        )
        ax.set_title(f"Evaluation on T={T} steps of CA")
        ax.set_ylabel("Accuracy")
        ax.set_xlabel("Test Unroll Steps (R')")
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Extrap Plot: {out_path}")


if __name__ == "__main__":
    main()
