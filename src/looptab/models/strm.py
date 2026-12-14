"""Single-state, multi-rate refinement over a shared cell topology."""

import math
from typing import Literal

import torch
from torch import nn

from .trm import RMSNorm

RateProfile = Literal["log", "single", "none"]
ReadoutBand = Literal["slow", "all"]
Injection = Literal["add", "concat"]
Position = Literal["input", "initial"]
State = tuple[torch.Tensor, torch.Tensor]


def _input_width(
    latent_dim: int, cell_dim: int, num_classes: int, injection: Injection, answer_feedback: bool,
) -> int:
    if injection == "add":
        return latent_dim
    return cell_dim + latent_dim + (num_classes if answer_feedback else 0)


def _strm_params(
    n_cells: int,
    cell_dim: int,
    num_classes: int,
    latent_dim: int,
    hidden_dim: int,
    token_hidden: int,
    readout_band: ReadoutBand,
    injection: Injection = "add",
    answer_feedback: bool = False,
    position: Position = "input",
    *,
    blocks: int = 1,
) -> int:
    """Count trainable parameters without constructing a model or consuming RNG."""
    readout_dim = latent_dim - latent_dim // 2 if readout_band == "slow" else latent_dim
    # Both position modes learn one vector per cell. Embeddings are shared across steps.
    shared = n_cells * latent_dim
    if injection == "add":
        shared += (cell_dim + 1 + (num_classes if answer_feedback else 0)) * latent_dim
    in_dim = _input_width(latent_dim, cell_dim, num_classes, injection, answer_feedback)
    token = (2 * n_cells + 1) * token_hidden + n_cells
    channel = (in_dim + latent_dim) * hidden_dim + hidden_dim + latent_dim
    norms = 2 * latent_dim + readout_dim
    readout = (readout_dim + 1) * num_classes
    return shared + blocks * (token + channel + norms + readout)


def _install_step(
    module: nn.Module, n_cells: int, latent_dim: int, hidden_dim: int, token_hidden: int,
    readout_dim: int, num_classes: int, in_dim: int,
) -> None:
    """Install the same update and readout layers on a tied or untied step."""
    module.norm_in = RMSNorm(latent_dim)
    module.token_mix = nn.Sequential(
        nn.Linear(n_cells, token_hidden), nn.GELU(), nn.Linear(token_hidden, n_cells)
    )
    module.channel = nn.Sequential(
        nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, latent_dim)
    )
    module.norm_out = RMSNorm(latent_dim)
    module.step_out = nn.Identity()
    module.norm_readout = RMSNorm(readout_dim)
    module.readout = nn.Linear(readout_dim, num_classes)


class STRMMixer(nn.Module):
    """Refine one per-cell latent with fixed per-channel rates and optional logit feedback."""

    untied = False

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dim: int = 64,
        latent_dim: int = 64,
        n_steps: int = 4,
        deep_supervision: bool = True,
        out_features: int | None = None,
        token_hidden: int | None = None,
        rate_profile: RateProfile = "log",
        tau_max: float = 16.0,
        rate_jitter: float = 1.5,
        readout_band: ReadoutBand = "slow",
        injection: Injection = "add",
        answer_feedback: bool = False,
        position: Position = "input",
    ) -> None:
        super().__init__()
        if not out_features or in_features % out_features:
            raise ValueError("STRMMixer requires a whole number of input features per output cell.")
        if latent_dim < 2 or n_steps < 1:
            raise ValueError("STRMMixer requires latent_dim >= 2 and n_steps >= 1.")
        if rate_profile not in ("log", "single", "none"):
            raise ValueError(f"Unknown STRMMixer rate profile {rate_profile!r}.")
        if readout_band not in ("slow", "all"):
            raise ValueError(f"Unknown STRMMixer readout band {readout_band!r}.")
        if injection not in ("add", "concat") or position not in ("input", "initial"):
            raise ValueError(f"Invalid STRMMixer {injection=} or {position=}.")
        if not math.isfinite(tau_max) or tau_max < 1:
            raise ValueError("tau_max must be finite and >= 1.")
        if not math.isfinite(rate_jitter) or rate_jitter < 1:
            raise ValueError("rate_jitter must be finite and >= 1.")

        self.n_cells = out_features
        self.cell_dim = in_features // out_features
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.n_steps = n_steps
        self.deep_supervision = deep_supervision
        self.rate_jitter = rate_jitter
        self.slow_start = latent_dim // 2
        self.readout_start = self.slow_start if readout_band == "slow" else 0
        readout_dim = latent_dim - self.readout_start
        token_hidden = self.n_cells if token_hidden is None else token_hidden

        self.injection = injection
        self.answer_feedback = answer_feedback
        self.in_dim = _input_width(
            latent_dim, self.cell_dim, num_classes, injection, answer_feedback,
        )
        if injection == "add":
            self.input_embed = nn.Linear(self.cell_dim, latent_dim)
            if answer_feedback:
                self.answer_embed = nn.Linear(num_classes, latent_dim, bias=False)
        if position == "input":
            self.position = nn.Parameter(torch.empty(self.n_cells, latent_dim))
            nn.init.normal_(self.position, std=0.02)
        else:
            self.position = None
            self.s0 = nn.Parameter(torch.empty(self.n_cells, latent_dim))
            nn.init.normal_(self.s0, std=0.02)
        _install_step(
            self, self.n_cells, latent_dim, hidden_dim, token_hidden, readout_dim, num_classes,
            self.in_dim,
        )

        exponent = torch.linspace(0, 1, latent_dim, dtype=torch.float32)
        if rate_profile == "single":
            exponent.fill_(0.5)
        elif rate_profile == "none":
            exponent.zero_()
        self.register_buffer("rates", tau_max ** -exponent)
        if position == "input":
            generator = torch.Generator().manual_seed(0)
            s0 = torch.randn(latent_dim, dtype=torch.float32, generator=generator)
            self.register_buffer("s0", s0)

    def _initial_state(
        self, X: torch.Tensor, *, jitter: bool, generator: torch.Generator | None = None,
    ) -> State:
        batch_size = X.shape[0]
        log_c = self.s0.new_zeros(batch_size, 1, 1)
        if jitter and self.rate_jitter != 1.0:
            log_c.uniform_(-math.log(self.rate_jitter), math.log(self.rate_jitter),
                           generator=generator)
        state = self.s0.expand(batch_size, self.n_cells, -1)
        return (
            torch.cat((state, log_c.expand(-1, self.n_cells, -1)), dim=-1),
            self.s0.new_zeros(batch_size, self.n_cells, self.num_classes),
        )

    def sample_initial_state(self, X: torch.Tensor, generator: torch.Generator) -> State:
        """Draw one rate exponent per puzzle for an explicit test-time sample."""
        return self._initial_state(X, jitter=True, generator=generator)

    def _step_at(self, index: int) -> nn.Module:
        return self

    def forward(
        self,
        X: torch.Tensor,
        n_steps: int | None = None,
        init_state: State | None = None,
        return_state: bool = False,
    ):
        steps = self.n_steps if n_steps is None else n_steps
        if steps < 1:
            raise ValueError("STRMMixer requires at least one step.")
        if self.untied:
            if init_state is not None:
                raise ValueError("An untied STRM stack starts at its first block.")
            steps = min(steps, self.n_steps)
        if init_state is None:
            init_state = self._initial_state(X, jitter=self.training)

        state_aug, logits = init_state
        state = state_aug[..., :self.latent_dim]
        log_c = state_aug[:, :1, self.latent_dim:]
        rates = self.rates ** log_c.exp()
        cells = X.reshape(-1, self.n_cells, self.cell_dim)
        if self.injection == "add":
            embedded = self.input_embed(cells)
            if self.position is not None:
                embedded = embedded + self.position
        all_logits = [] if self.deep_supervision else None

        for index in range(steps):
            block = self._step_at(index)
            normalized = block.norm_in(state)
            if self.injection == "add":
                inputs = normalized + embedded
                if self.answer_feedback:
                    inputs = inputs + self.answer_embed(logits)
            else:
                # Keep the per-step position on the D-wide slice when cells are raw.
                if self.position is not None:
                    normalized = normalized + self.position
                parts = (cells, normalized, logits) if self.answer_feedback else (cells, normalized)
                inputs = torch.cat(parts, dim=-1)
            mixed = inputs + block.token_mix(inputs.transpose(1, 2)).transpose(1, 2)
            # Keep the normalization and slow state update in fp32 under CUDA autocast.
            candidate = block.step_out(block.norm_out(block.channel(mixed).float()))
            state = torch.lerp(state, candidate, rates)
            logits = block.readout(block.norm_readout(state[..., self.readout_start:]))
            if all_logits is not None:
                all_logits.append(logits)

        if return_state:
            carried = torch.cat((state, log_c.expand(-1, self.n_cells, -1)), dim=-1)
            return logits, all_logits, (carried, logits)
        return logits, all_logits

    def count_params(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


class UntiedSTRMMixerMatched(STRMMixer):
    """Match the tied STRM parameter budget with one independently trained block per step."""

    untied = True

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dim: int = 64,
        latent_dim: int = 64,
        n_steps: int = 4,
        deep_supervision: bool = True,
        out_features: int | None = None,
        token_hidden: int | None = None,
        rate_profile: RateProfile = "log",
        tau_max: float = 16.0,
        rate_jitter: float = 1.5,
        readout_band: ReadoutBand = "slow",
        injection: Injection = "add",
        answer_feedback: bool = False,
        position: Position = "input",
    ) -> None:
        if not out_features or in_features % out_features:
            raise ValueError("STRM requires a whole number of input features per output cell.")
        cell_dim = in_features // out_features
        token_hidden = out_features if token_hidden is None else token_hidden
        target = _strm_params(
            out_features, cell_dim, num_classes, latent_dim, hidden_dim, token_hidden, readout_band,
            injection, answer_feedback, position,
        )

        def stack_params(width: int) -> int:
            return _strm_params(
                out_features, cell_dim, num_classes, width, width,
                min(token_hidden, width), readout_band, injection, answer_feedback, position,
                blocks=n_steps,
            )

        if n_steps < 1:
            raise ValueError("An untied STRM stack requires at least one step.")
        width = 2
        while stack_params(width) < target:
            width += 1
        if width > 2 and abs(stack_params(width - 1) - target) < abs(stack_params(width) - target):
            width -= 1
        token_width = min(token_hidden, width)
        super().__init__(
            in_features, num_classes, width, width, n_steps, deep_supervision, out_features,
            token_width, rate_profile, tau_max, rate_jitter, readout_band,
            injection, answer_feedback, position,
        )
        self.extra_steps = nn.ModuleList(nn.Module() for _ in range(n_steps - 1))
        for block in self.extra_steps:
            _install_step(
                block, self.n_cells, width, width, token_width, self.readout.in_features,
                num_classes, self.in_dim,
            )

    def _step_at(self, index: int) -> nn.Module:
        return self if index == 0 else self.extra_steps[index - 1]
