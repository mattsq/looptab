"""Frozen-state linear probes for the fast and slow channels of the STRM mixer."""

import torch
from torch.nn import functional as F

from ..models.strm import STRMMixer


@torch.inference_mode()
def probe_strm_bands(model: STRMMixer, train_loader, test_loader, device: str) -> dict:
    """Fit one shared ridge readout per band on train cells and score on held-out cells.

    The two readouts use the same ridge strength and see the same cells. A constant column
    lets both fit a bias. Average absolute state change is measured on test cells by step.
    """
    model.eval()
    bands = (slice(0, model.slow_start), slice(model.slow_start, model.latent_dim))
    widths = (model.slow_start, model.latent_dim - model.slow_start)
    gram = [torch.zeros((w + 1, w + 1), device=device) for w in widths]
    rhs = [torch.zeros((w + 1, model.num_classes), device=device) for w in widths]

    def features(state: torch.Tensor, band: slice, width: int) -> torch.Tensor:
        values = state[..., band].reshape(-1, width)
        return F.pad(values, (0, 1), value=1.0)

    train_cells = 0
    for X, y in train_loader:
        _, _, (state, _) = model(X.to(device), return_state=True)
        targets = F.one_hot(y.to(device).reshape(-1), model.num_classes).float()
        for i, (band, width) in enumerate(zip(bands, widths, strict=True)):
            x = features(state, band, width)
            gram[i].addmm_(x.T, x)
            rhs[i].addmm_(x.T, targets)
        train_cells += targets.shape[0]
    weights = []
    for cov, targets in zip(gram, rhs, strict=True):
        cov.diagonal()[:-1].add_(train_cells * 1e-3)
        weights.append(torch.linalg.solve(cov, targets))

    correct = torch.zeros(2, device=device)
    changes = torch.zeros((2, model.n_steps), device=device)
    test_cells = 0
    for X, y in test_loader:
        X, y = X.to(device), y.to(device).reshape(-1)
        carry = None
        prev = model.s0
        for step in range(model.n_steps):
            _, _, carry = model(X, n_steps=1, init_state=carry, return_state=True)
            state = carry[0]
            distances = (state[..., :model.latent_dim] - prev).abs()
            for i, band in enumerate(bands):
                changes[i, step] += distances[..., band].mean(-1).sum()
            prev = state[..., :model.latent_dim]
        for i, (band, width) in enumerate(zip(bands, widths, strict=True)):
            prediction = (features(state, band, width) @ weights[i]).argmax(dim=-1)
            correct[i] += (prediction == y).sum()
        test_cells += y.numel()

    return {
        name: {"probe_accuracy": acc, "mean_absolute_change_by_step": change}
        for name, acc, change in zip(
            ("fast", "slow"), (correct / test_cells).tolist(), (changes / test_cells).tolist(),
            strict=True,
        )
    }
