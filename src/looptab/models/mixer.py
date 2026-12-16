"""TRM variant with a cross-cell MIXING operator (M23 adversarial-review re-test).

The flat `TRM` (models/trm.py) concatenates the whole grid into ONE vector and refines it with a
structureless MLP — no per-cell / positional structure, no operator that lets cells communicate,
so it cannot express constraint propagation (the M23 review's decisive finding). This variant keeps
the grid as PER-CELL TOKENS ``(B, n_cells, cell_dim)`` and, each refinement step, applies a
**token-mixing MLP across the cell axis** (every cell sees every other cell — the propagation
operator) followed by a per-cell **channel MLP** — the MLP-mixer the TRM paper credits for its
Sudoku win (74.7%→87.4% vs a flat block). Weight-tied across steps, per-step readouts for deep
supervision, same ``(B, out_features, num_classes)`` output as the flat TRM so it is a drop-in for
the training/eval/control machinery.

``n_cells`` and ``cell_dim`` are derived from ``out_features`` (= #cells) and ``in_features`` (=
n_cells·cell_dim); appended distractor columns break that factorization and are unsupported here.
Like `trm_decoupled`, the 3-D batched matmuls are BLAS-order sensitive, so it is bit-reproducible
only at a fixed ``num_threads`` (committed runs pin 1).
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._fused_token_mix_ext import SUPPORTED_SHAPES as _FUSED_KERNEL_SHAPES
from ._fused_token_mix_ext import FusedTokenMix
from .trm import RMSNorm


def _init_per_cell_linear(n_cells: int, fan_in: int, fan_out: int):
    """A per-cell (block-diagonal) linear as raw ``(n_cells, fan_in, fan_out)`` weight + bias.

    Init matches ``nn.Linear``'s effective spread — U(-1/√fan_in, 1/√fan_in) for both weight and
    bias (kaiming_uniform with a=√5 reduces to that bound) — but applied slice-wise so each cell
    gets its OWN independent weights. Used by the M32 shared-readout / weight-sharing controls,
    whose per-cell parameters cannot be expressed as a single ``nn.Linear``.
    """
    bound = 1.0 / math.sqrt(fan_in)
    w = nn.Parameter(torch.empty(n_cells, fan_in, fan_out).uniform_(-bound, bound))
    b = nn.Parameter(torch.empty(n_cells, fan_out).uniform_(-bound, bound))
    return w, b


class TRMMixer(nn.Module):
    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dim: int = 64,
        latent_dim: int = 64,
        n_steps: int = 4,
        deep_supervision: bool = True,
        out_features: Optional[int] = None,
        use_rmsnorm: bool = False,
        n_latent: int = 1,
        token_hidden: Optional[int] = None,
        disable_token_mix: bool = False,
        shared_readout: bool = True,
        distinct_cell_weights: bool = False,
        use_fused_kernel: bool = False,
        state_bottleneck: str = "none",
        injection: str = "concat",
        step_position: bool = False,
    ):
        super().__init__()
        if out_features is None:
            raise ValueError("TRMMixer is multi-output only (out_features = number of cells).")
        if injection not in ("concat", "add"):
            raise ValueError(f"Unknown TRMMixer injection {injection!r}")
        if step_position and injection != "add":
            raise ValueError("step_position requires injection='add'")
        if injection == "add" and state_bottleneck != "none":
            raise ValueError("injection='add' is incompatible with state_bottleneck")
        if injection == "add" and use_fused_kernel:
            raise ValueError("injection='add' is incompatible with use_fused_kernel")
        self.injection = injection
        self.step_position = step_position
        # M37 answer-only state bottleneck (off by default ⇒ forward unchanged). See
        # ModelConfig.state_bottleneck: the step becomes a Markov map on the decoded state.
        if state_bottleneck not in ("none", "soft", "hard"):
            raise ValueError(f"state_bottleneck must be none/soft/hard, got {state_bottleneck!r}")
        if state_bottleneck != "none" and (in_features != out_features or num_classes != 2):
            raise ValueError(
                "state_bottleneck needs one binary input feature per cell (cell_dim == 1, "
                f"num_classes == 2); got in_features={in_features}, out_features={out_features}, "
                f"num_classes={num_classes}."
            )
        if state_bottleneck != "none" and (
            use_fused_kernel or distinct_cell_weights or not shared_readout
        ):
            raise ValueError("state_bottleneck supports only the default mixer body/readout.")
        self.state_bottleneck = state_bottleneck
        if in_features % out_features != 0:
            raise ValueError(
                f"in_features ({in_features}) must be divisible by out_features ({out_features}) = "
                "n_cells; appended distractors are unsupported by the cell-mixing model."
            )
        if n_latent < 1:
            raise ValueError(f"n_latent must be >= 1, got {n_latent}")
        self.n_cells = out_features
        self.cell_dim = in_features // out_features
        self.num_classes = num_classes
        self.out_features = out_features
        self.n_steps = n_steps
        self.deep_supervision = deep_supervision
        self.n_latent = n_latent
        self.latent_dim = latent_dim

        in_dim = latent_dim + num_classes + (self.cell_dim if injection == "concat" else 0)
        token_hidden = token_hidden if token_hidden is not None else self.n_cells
        # `use_fused_kernel` (opt-in, off by default ⇒ bit-identical): dispatch the token-mixing
        # step to a hand-written CUDA kernel (models/csrc/fused_token_mix.cu) instead of the
        # eager Sequential + transpose. Numerically exact, not an approximation (unlike AMP) — but
        # the kernel is compiled for a CLOSED set of (n_cells, token_hidden) shapes (register-
        # resident unrolling needs them at compile time), so an unsupported shape fails loudly at
        # construction rather than silently falling back to eager or failing deep into training.
        self.use_fused_kernel = use_fused_kernel
        if use_fused_kernel:
            if disable_token_mix:
                raise ValueError(
                    "use_fused_kernel=True has nothing to fuse when disable_token_mix=True."
                )
            shape = (self.n_cells, token_hidden)
            if shape not in _FUSED_KERNEL_SHAPES:
                raise ValueError(
                    f"use_fused_kernel=True but (n_cells={self.n_cells}, token_hidden="
                    f"{token_hidden}) is not a compiled kernel shape. Supported shapes: "
                    f"{sorted(_FUSED_KERNEL_SHAPES)}. Add an entry to "
                    "models/csrc/fused_token_mix.cu (FOR_EACH_SUPPORTED_SHAPE) and "
                    "models/_fused_token_mix_ext.py (SUPPORTED_SHAPES) to support a new shape, "
                    "and re-validate gradients (tests/test_fused_mixer.py) before trusting it."
                )
        # `disable_token_mix` (M31 shared-readout control): OFF by default ⇒ the token-mix block is
        # built exactly as before (parameter order + forward path bit-identical to the committed
        # mixer). When ON, the cross-cell propagation operator is REMOVED (no token_mix params,
        # forward skips it) so each cell sees only its OWN input/state — a channel-independent loop
        # that KEEPS the mixer's shared per-cell readout. It exists to separate the mixer's two
        # advantages over the flat/ff arms (token-mixing vs shared-readout parameter-efficiency),
        # which M30 flagged as an unseparated confound: Δ(trm_mixer − this) isolates token-mixing at
        # a held shared readout. Registered as `trm_mixer_nomix` via the `TRMMixerNoMix` subclass.
        self.disable_token_mix = disable_token_mix
        # `shared_readout` / `distinct_cell_weights` (M32 ingredient-decomposition controls): both
        # OFF by default ⇒ the channel MLP + readout are built EXACTLY as before (parameter order +
        # forward path bit-identical to the committed mixer, unit-guarded). Each flag turns ONE of
        # the three things `trm_mixer_nomix` has and `ff` lacks — the shared readout, channel-
        # independence (=`disable_token_mix`), per-variable weight-sharing — from a bundle into a
        # single-flag flip, so M31's Δ(nomix − ff) "shared-readout / channel-independent
        # parameterization" can be split into readout vs channel-independence vs weight-sharing
        # (registered as the `*_unsharedro` / `*_distinctw` subclasses). Both alternate paths stay
        # channel-INDEPENDENT (each cell's output depends only on its own latent), so they vary
        # ONLY the named axis.
        self.shared_readout = shared_readout
        self.distinct_cell_weights = distinct_cell_weights
        # Token-mixing MLP over the CELL axis (applied per feature channel) — the cross-cell
        # propagation operator the flat TRM lacks. Residual, so it preserves the per-cell in_dim.
        self.token_mix = (
            None
            if disable_token_mix
            else nn.Sequential(
                nn.Linear(self.n_cells, token_hidden),
                nn.GELU(),
                nn.Linear(token_hidden, self.n_cells),
            )
        )
        # Channel MLP: per-cell [x_cell, z, a] -> new latent. Default = ONE MLP shared across cells;
        # `distinct_cell_weights` gives each cell its OWN weights (isolates per-variable sharing).
        if distinct_cell_weights:
            self.channel = None
            self.cw1, self.cb1 = _init_per_cell_linear(self.n_cells, in_dim, hidden_dim)
            self.cw2, self.cb2 = _init_per_cell_linear(self.n_cells, hidden_dim, latent_dim)
        else:
            self.channel = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, latent_dim),
            )
        # Readout: default = ONE Linear(latent, num_classes) shared across cells; `shared_readout`
        # =False gives each cell its own block-diagonal readout (unshared, but still channel-
        # independent — cell i's output uses only z_i), isolating the shared readout.
        if shared_readout:
            self.readout = nn.Linear(latent_dim, num_classes)  # shared across cells
        else:
            self.readout = None
            self.rw, self.rb = _init_per_cell_linear(self.n_cells, latent_dim, num_classes)
        self.norm = RMSNorm(latent_dim) if use_rmsnorm else nn.Identity()
        # Per-cell learned initial latent (doubles as a positional embedding — the structure the
        # flat TRM's single shared z0 lacks). Small init to break cell symmetry from step 0.
        self.z0 = nn.Parameter(torch.zeros(self.n_cells, latent_dim))
        nn.init.normal_(self.z0, std=0.02)
        if injection == "add":
            self.input_embed = nn.Linear(self.cell_dim, latent_dim)

    def forward(
        self,
        X: torch.Tensor,
        n_steps: Optional[int] = None,
        init_state: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        return_state: bool = False,
    ):
        if self.state_bottleneck != "none":
            return self._forward_bottleneck(X, n_steps, init_state, return_state)
        B = X.shape[0]
        steps = n_steps if n_steps is not None else self.n_steps
        x_cells = X.view(B, self.n_cells, self.cell_dim)  # un-flatten the grid into tokens
        # Project once per call, including when resuming a detached state.
        embedded = None
        if self.injection == "add":
            embedded = self.input_embed(x_cells)
            if self.step_position:
                embedded = embedded + self.z0

        if init_state is None:
            z = self.z0.unsqueeze(0).expand(B, -1, -1)  # (B, n_cells, latent)
            a = torch.zeros(B, self.n_cells, self.num_classes, device=X.device)
        else:
            z, a = init_state

        all_logits = [] if self.deep_supervision else None
        for _ in range(steps):
            for _ in range(self.n_latent):
                if embedded is None:
                    inp = torch.cat([x_cells, z, a], dim=-1)
                else:
                    inp = torch.cat([z + embedded, a], dim=-1)
                # Token mixing across cells (residual, preserves in_dim), then channel MLP → latent.
                # `disable_token_mix` drops the cross-cell step (cells never communicate) — the M31
                # shared-readout control — while everything else stays identical. `use_fused_kernel`
                # computes the identical residual+MLP in one CUDA kernel instead of transpose+
                # Sequential+transpose (validated as a closed shape set at construction, §above).
                if self.token_mix is None:
                    mixed = inp
                elif self.use_fused_kernel:
                    mixed = FusedTokenMix.apply(
                        inp, self.token_mix[0].weight, self.token_mix[0].bias,
                        self.token_mix[2].weight, self.token_mix[2].bias,
                    )
                else:
                    mixed = inp + self.token_mix(inp.transpose(1, 2)).transpose(1, 2)
                # Channel MLP → latent. `distinct_cell_weights` applies a per-cell weight set via
                # batched (block-diagonal) matmul instead of one shared nn.Sequential.
                if self.channel is None:
                    h = F.gelu(torch.einsum("bmi,mij->bmj", mixed, self.cw1) + self.cb1)
                    z = torch.einsum("bmj,mjl->bml", h, self.cw2) + self.cb2
                else:
                    z = self.channel(mixed)
                z = self.norm(z)
            # Readout → per-cell answer. `shared_readout=False` uses a per-cell block-diagonal
            # readout (still channel-independent: a_i depends only on z_i).
            if self.readout is None:
                a = torch.einsum("bml,mlh->bmh", z, self.rw) + self.rb  # (B, n_cells, num_classes)
            else:
                a = self.readout(z)  # (B, n_cells, num_classes)
            if self.deep_supervision:
                all_logits.append(a)

        if return_state:
            return a, all_logits, (z, a)
        return a, all_logits

    def _decode_state(self, a: torch.Tensor) -> torch.Tensor:
        """M37: per-cell logits (B, n_cells, 2) -> next state (B, n_cells, 1) in the input slot."""
        p = torch.softmax(a, dim=-1)[..., 1:2]  # P(cell = 1), same scale as the {0,1} input
        if self.state_bottleneck == "hard":
            return (p > 0.5).to(p.dtype) + p - p.detach()  # 0/1 forward, straight-through grad
        return p

    def _forward_bottleneck(self, X, n_steps, init_state, return_state):
        """M37 answer-only loop: step t sees only (s_t, z0, 0); no input recall, no latent carry.

        Same parameters and the same per-step computation as the default forward (token mix ->
        channel MLP -> norm -> readout); only what enters each step changes. ``init_state`` resumes
        from the decoded answer of the given ``(z, a)``, so progressive / carried training restarts
        from the observable state too.
        """
        B = X.shape[0]
        steps = n_steps if n_steps is not None else self.n_steps
        s = X.view(B, self.n_cells, 1) if init_state is None else self._decode_state(init_state[1])
        z_init = self.z0.unsqueeze(0).expand(B, -1, -1)
        a_slot = torch.zeros(B, self.n_cells, self.num_classes, device=X.device, dtype=X.dtype)
        all_logits = [] if self.deep_supervision else None
        z, a = z_init, a_slot
        for _ in range(steps):
            z = z_init
            for _ in range(self.n_latent):
                inp = torch.cat([s, z, a_slot], dim=-1)
                if self.token_mix is None:
                    mixed = inp
                else:
                    mixed = inp + self.token_mix(inp.transpose(1, 2)).transpose(1, 2)
                z = self.norm(self.channel(mixed))
            a = self.readout(z)
            s = self._decode_state(a)
            if self.deep_supervision:
                all_logits.append(a)
        if return_state:
            return a, all_logits, (z, a)
        return a, all_logits

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TRMMixerNoMix(TRMMixer):
    """`trm_mixer` with the cross-cell token-mixing REMOVED — the M31 shared-readout control.

    Identical to ``TRMMixer`` in EVERY axis (per-cell tokens, per-cell channel MLP, the **shared**
    per-cell readout ``Linear(latent, num_classes)``, the weight-tied loop, RMSNorm, deep
    supervision, ``n_latent``) except that no cell ever sees another cell — the token-mix step is a
    no-op. So it is a channel-INDEPENDENT looped MLP that still carries the mixer's shared readout.

    Why it exists (M30 confound, promoted from §11.3): both mixer arms beat ``trm_flat``/``ff`` on
    forecasting with TWO advantages at once — (i) cross-cell token-mixing and (ii) a shared
    ``Linear(latent, H)`` readout (vs the flat arms' unshared ``M×H`` readout that horizon
    inflates). No M30 arm separated them. This one holds the shared readout fixed and removes ONLY
    mixing, so ``Δ(trm_mixer − trm_mixer_nomix)`` is the token-mixing operator's contribution at a
    held readout, and ``Δ(trm_mixer_nomix − ff_matched)`` is what the shared-readout /
    channel-independent parameterization buys on its own. Budget-matched to ``trm_flat`` exactly as
    ``trm_mixer`` is (the channel width is re-widened per config to re-hit the budget the removed
    token-mix params freed). ``token_hidden`` is accepted for interface parity with ``trm_mixer``
    and ignored (no token-mix). 3-D matmul ⇒ pin ``num_threads=1``.
    """

    def __init__(self, *args, disable_token_mix: bool = True, **kwargs):
        # Force the mixing off regardless of what the caller passes; everything else is inherited.
        super().__init__(*args, disable_token_mix=True, **kwargs)


class TRMMixerUnsharedRO(TRMMixer):
    """`trm_mixer` (token-mixing ON) but the SHARED readout is replaced by a per-cell UNSHARED one.

    The M32 readout-isolation control on the channel-DEPENDENT body: identical to ``TRMMixer`` in
    every axis except the readout is per-cell block-diagonal (unshared). Paired with ``TRMMixer``,
    ``Δ(trm_mixer − this)`` isolates the shared readout's contribution at a HELD mixing body — the
    channel-dependent cross-check for the CI estimate ``Δ(nomix − nomix_unsharedro)``.
    """

    def __init__(self, *args, shared_readout: bool = False, **kwargs):
        super().__init__(*args, shared_readout=False, **kwargs)


class TRMMixerNoMixUnsharedRO(TRMMixer):
    """`trm_mixer_nomix` (channel-independent) but with an UNSHARED per-cell readout.

    The M32 readout-isolation control on the channel-INDEPENDENT body: identical to
    ``TRMMixerNoMix`` (no token-mix, shared channel weights) except the readout is per-cell
    block-diagonal (unshared). ``Δ(trm_mixer_nomix − this)`` isolates the shared readout's
    contribution at a held CI body — the clean single-flag flip that M31's Δ(nomix − ff) confounded
    with channel-independence and weight-sharing. Budget re-solved per config (the unshared M×H
    readout forces a narrower body — that IS the mechanism M31 posits).
    """

    def __init__(self, *args, disable_token_mix: bool = True, shared_readout: bool = False,
                 **kwargs):
        super().__init__(*args, disable_token_mix=True, shared_readout=False, **kwargs)


class TRMMixerNoMixDistinctW(TRMMixer):
    """`trm_mixer_nomix` (channel-independent, shared readout) but per-cell DISTINCT channel MLPs.

    The M32 weight-sharing-isolation control: identical to ``TRMMixerNoMix`` except each cell's
    channel MLP has its OWN weights (no per-variable weight-sharing). ``Δ(trm_mixer_nomix − this)``
    isolates per-variable weight-sharing at a held CI body + shared readout — the third ingredient
    M31 bundled into "channel-independent parameterization." Budget re-solved per config (distinct
    weights cost M× the channel MLP, forcing a narrower body — the mechanism under test).
    """

    def __init__(self, *args, disable_token_mix: bool = True, distinct_cell_weights: bool = True,
                 **kwargs):
        super().__init__(*args, disable_token_mix=True, distinct_cell_weights=True, **kwargs)


class TRMMixerFused(TRMMixer):
    """`trm_mixer` with the token-mixing step dispatched to the fused CUDA kernel.

    Identical to ``TRMMixer`` in every axis (same forward, same params, same init) except HOW the
    token-mixing computation runs — a hand-written CUDA kernel (models/csrc/fused_token_mix.cu)
    instead of transpose + Sequential + transpose. Numerically exact on its supported shapes
    (gradcheck-verified, tests/test_fused_mixer.py), not a precision tradeoff like AMP — the only
    reason this is a separate arm rather than a `trm_mixer` flag is that the kernel only covers a
    closed set of (n_cells, token_hidden) shapes (`_fused_token_mix_ext.SUPPORTED_SHAPES`):
    construction raises loudly outside that set rather than silently falling back to eager.
    CUDA-only — there is no CPU kernel, so running this arm on a CPU device raises at the first
    forward call (a CUDA-extension-build error, or the kernel's own CUDA-tensor check); use
    `trm_mixer` on CPU instead. Incompatible with `train.amp` (the kernel's extension hardcodes
    fp32 and has no autocast registration, so it would train at a different precision than the
    other arms' autocast `nn.Linear` ops) — `run.py` rejects that combination loudly.
    """

    def __init__(self, *args, use_fused_kernel: bool = True, **kwargs):
        super().__init__(*args, use_fused_kernel=True, **kwargs)


class _MixerBlock(nn.Module):
    """One untied mixer step: token-mix (cross-cell) + channel MLP + readout.

    Byte-for-byte the same computation as one ``TRMMixer`` step at ``n_latent=1`` — a
    standalone module so an UNTIED stack can reuse it without refactoring (and thus
    perturbing) the committed tied ``TRMMixer``.
    """

    def __init__(self, n_cells, cell_dim, num_classes, hidden_dim, latent_dim,
                 token_hidden, use_rmsnorm):
        super().__init__()
        in_dim = cell_dim + latent_dim + num_classes
        self.token_mix = nn.Sequential(
            nn.Linear(n_cells, token_hidden),
            nn.GELU(),
            nn.Linear(token_hidden, n_cells),
        )
        self.channel = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.readout = nn.Linear(latent_dim, num_classes)
        self.norm = RMSNorm(latent_dim) if use_rmsnorm else nn.Identity()

    def forward(self, x_cells, z, a):
        inp = torch.cat([x_cells, z, a], dim=-1)  # (B, n_cells, in_dim)
        mixed = inp + self.token_mix(inp.transpose(1, 2)).transpose(1, 2)
        z = self.norm(self.channel(mixed))
        a = self.readout(z)
        return z, a


class UntiedMixerStack(nn.Module):
    """Depth/compute-matched UNTIED mixer stack — the §4b control for ``trm_mixer``.

    The ``TRMMixer`` block stacked ``n_steps`` times *without* weight tying: each step its
    own ``_MixerBlock`` (own token-mix / channel / readout / norm), carrying ``(z, a)`` across
    steps exactly as the tied loop does. The ONLY axis that differs from ``trm_mixer`` is the
    weight tying, so Δ(trm_mixer − untied_mixer) isolates whether weight-tied recurrence of the
    MIXING operator helps beyond an untied stack of mixer blocks (B1: "does the LOOP contribute,
    or is it the mixer ARCHITECTURE?"). Like ``UntiedStack`` this is NOT param-matched (~n_steps×
    the block params) — a labelled ceiling; the param-matched control is
    ``UntiedMixerStackMatched``. ``n_latent`` is fixed to 1 (the M24 setting). 3-D matmul ⇒ pin
    ``num_threads=1``.
    """

    def __init__(self, in_features, num_classes, hidden_dim=64, latent_dim=64, n_steps=4,
                 deep_supervision=True, out_features=None, use_rmsnorm=False, token_hidden=None):
        super().__init__()
        if out_features is None:
            raise ValueError("UntiedMixerStack is multi-output only (out_features = n cells).")
        if in_features % out_features != 0:
            raise ValueError(
                f"in_features ({in_features}) must be divisible by out_features ({out_features})."
            )
        self.n_cells = out_features
        self.cell_dim = in_features // out_features
        self.num_classes = num_classes
        self.out_features = out_features
        self.n_steps = n_steps
        self.deep_supervision = deep_supervision
        self.latent_dim = latent_dim
        token_hidden = token_hidden if token_hidden is not None else self.n_cells
        self.blocks = nn.ModuleList(
            _MixerBlock(self.n_cells, self.cell_dim, num_classes, hidden_dim, latent_dim,
                        token_hidden, use_rmsnorm)
            for _ in range(n_steps)
        )
        self.z0 = nn.Parameter(torch.zeros(self.n_cells, latent_dim))
        nn.init.normal_(self.z0, std=0.02)

    def forward(self, X, n_steps=None):
        # An untied stack has a fixed depth (one weight set per block); clamp like UntiedStack.
        B = X.shape[0]
        steps = self.n_steps if n_steps is None else min(n_steps, self.n_steps)
        x_cells = X.view(B, self.n_cells, self.cell_dim)
        z = self.z0.unsqueeze(0).expand(B, -1, -1)
        a = torch.zeros(B, self.n_cells, self.num_classes, device=X.device)
        all_logits = [] if self.deep_supervision else None
        for i in range(steps):
            z, a = self.blocks[i](x_cells, z, a)
            if self.deep_supervision:
                all_logits.append(a)
        return a, all_logits

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _mixer_block_params(n_cells, cell_dim, num_classes, hidden, latent, token_hidden, use_rmsnorm):
    """Analytic param count of ONE mixer block (token-mix + channel + readout + norm)."""
    in_dim = cell_dim + latent + num_classes
    token = (n_cells * token_hidden + token_hidden) + (token_hidden * n_cells + n_cells)
    channel = (in_dim * hidden + hidden) + (hidden * latent + latent)
    readout = latent * num_classes + num_classes
    norm = latent if use_rmsnorm else 0
    return token + channel + readout + norm


def _tied_mixer_params(n_cells, cell_dim, num_classes, hidden, latent, token_hidden, use_rmsnorm,
                       injection="concat"):
    """One tied block, per-cell z0 and an optional shared input projection."""
    raw_width = 0 if injection == "add" else cell_dim
    projection = (cell_dim + 1) * latent if injection == "add" else 0
    block = _mixer_block_params(n_cells, raw_width, num_classes, hidden, latent, token_hidden,
                                use_rmsnorm)
    return block + n_cells * latent + projection


def _mixer_stack_params(n_cells, cell_dim, num_classes, w, use_rmsnorm, n_steps):
    """Param count of an ``UntiedMixerStack`` at hidden=latent=token_hidden=w (blocks + z0).

    ``token_hidden`` shrinks WITH the channel width in the matched control: the untied stack's 8
    token-mix layers dominate the budget, so matching by shrinking only the channel is infeasible
    (stays >budget at channel-width 1). Shrinking token_hidden=w too is the standard §4b tradeoff
    (untying forces narrower blocks — as ``UntiedStackMatched`` does), reported alongside the
    full-width ``untied_mixer`` ceiling so the capacity-constrained and unconstrained reads ship
    together.
    """
    block = _mixer_block_params(n_cells, cell_dim, num_classes, w, w, w, use_rmsnorm)
    return n_steps * block + n_cells * w


class UntiedMixerStackMatched(nn.Module):
    """Param-matched UNTIED mixer stack — the CLEAN weight-tying control for ``trm_mixer`` (§4b/§8).

    ``UntiedMixerStack`` is depth-matched but ~n_steps× over budget, so its Δ co-varies tying with
    capacity. This width-shrinks every block (hidden = latent = token_hidden = w) so the stack's
    TOTAL params match the tied mixer's budget (the nearest-match search the flat
    ``UntiedStackMatched`` uses), holding capacity AND depth fixed and varying ONLY weight tying.
    Note the token-mix width shrinks WITH the channel width (=w) -- see ``_mixer_stack_params``: the
    untied stack's ``n_steps`` token-mix layers dominate the budget, so a fair match must narrow
    them too (the untied control ends up with a NARROWER mixer than the tied loop, which if anything
    strengthens "architecture, not tying"). Budget ref = a ``TRMMixer`` at the passed
    hidden/latent/token_hidden.
    """

    def __init__(self, in_features, num_classes, hidden_dim=64, latent_dim=64, n_steps=4,
                 deep_supervision=True, out_features=None, use_rmsnorm=False, token_hidden=None):
        super().__init__()
        if out_features is None:
            raise ValueError("UntiedMixerStackMatched is multi-output only.")
        if in_features % out_features != 0:
            raise ValueError(
                f"in_features ({in_features}) must be divisible by out_features ({out_features})."
            )
        n_cells = out_features
        cell_dim = in_features // out_features
        th = token_hidden if token_hidden is not None else n_cells
        # Budget target = a tied TRMMixer at the given width (analytic, RNG-free).
        target = _tied_mixer_params(n_cells, cell_dim, num_classes, hidden_dim, latent_dim, th,
                                    use_rmsnorm)

        def stack_params(w):
            return _mixer_stack_params(n_cells, cell_dim, num_classes, w, use_rmsnorm, n_steps)

        w = 1
        while stack_params(w) < target:
            w += 1
        if abs(stack_params(w - 1) - target) < abs(stack_params(w) - target):
            w = max(1, w - 1)
        self.matched_width = w
        # token_hidden shrinks with the channel width (=w) so the untied stack fits the tied budget.
        self.inner = UntiedMixerStack(
            in_features, num_classes, hidden_dim=w, latent_dim=w, n_steps=n_steps,
            deep_supervision=deep_supervision, out_features=out_features,
            use_rmsnorm=use_rmsnorm, token_hidden=w,
        )

    def forward(self, X, n_steps=None):
        return self.inner(X, n_steps=n_steps)

    def count_params(self) -> int:
        return self.inner.count_params()
