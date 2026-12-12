"""Single-state, multi-rate refinement over a shared cell topology."""

import math
from typing import Literal

import torch
from torch import nn

from .trm import RMSNorm

RateProfile = Literal["log", "single", "none"]
ReadoutBand = Literal["slow", "all"]
State = tuple[torch.Tensor, torch.Tensor]


def _strm_params(
    n_cells: int,
    cell_dim: int,
    num_classes: int,
    latent_dim: int,
    hidden_dim: int,
    token_hidden: int,
    readout_band: ReadoutBand,
) -> int:
    """Count trainable parameters without constructing a model or consuming RNG."""
    readout_dim = latent_dim - latent_dim // 2 if readout_band == "slow" else latent_dim
    embedding = (cell_dim + 1 + n_cells) * latent_dim
    token = (2 * n_cells + 1) * token_hidden + n_cells
    channel = 2 * latent_dim * hidden_dim + hidden_dim + latent_dim
    norms = 2 * latent_dim + readout_dim
    readout = (readout_dim + 1) * num_classes
    return embedding + token + channel + norms + readout


class STRMMixer(nn.Module):
    """Refine one per-cell latent with fixed per-channel rates and no answer feedback."""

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

        self.input_embed = nn.Linear(self.cell_dim, latent_dim)
        self.position = nn.Parameter(torch.empty(self.n_cells, latent_dim))
        nn.init.normal_(self.position, std=0.02)
        self.norm_in = RMSNorm(latent_dim)
        self.token_mix = nn.Sequential(
            nn.Linear(self.n_cells, token_hidden), nn.GELU(), nn.Linear(token_hidden, self.n_cells)
        )
        self.channel = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, latent_dim)
        )
        self.norm_out = RMSNorm(latent_dim)
        self.step_out = nn.Identity()
        self.norm_readout = RMSNorm(readout_dim)
        self.readout = nn.Linear(readout_dim, num_classes)

        position = torch.linspace(0, 1, latent_dim, dtype=torch.float32)
        if rate_profile == "single":
            position.fill_(0.5)
        elif rate_profile == "none":
            position.zero_()
        self.register_buffer("rates", tau_max ** -position)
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
        if init_state is None:
            init_state = self._initial_state(X, jitter=self.training)

        state_aug, _ = init_state
        state = state_aug[..., :self.latent_dim]
        log_c = state_aug[:, :1, self.latent_dim:]
        rates = self.rates ** log_c.exp()
        embedded = self.input_embed(X.reshape(-1, self.n_cells, self.cell_dim)) + self.position
        all_logits = [] if self.deep_supervision else None

        for _ in range(steps):
            inputs = self.norm_in(state) + embedded
            mixed = inputs + self.token_mix(inputs.transpose(1, 2)).transpose(1, 2)
            # Keep the normalization and slow state update in fp32 under CUDA autocast.
            candidate = self.step_out(self.norm_out(self.channel(mixed).float()))
            state = torch.lerp(state, candidate, rates)
            logits = self.readout(self.norm_readout(state[..., self.readout_start:]))
            if all_logits is not None:
                all_logits.append(logits)

        if return_state:
            carried = torch.cat((state, log_c.expand(-1, self.n_cells, -1)), dim=-1)
            return logits, all_logits, (carried, logits)
        return logits, all_logits

    def count_params(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
