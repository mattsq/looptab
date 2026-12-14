"""Activation-scale Gaussian noise shared by training controls and sampling."""

import torch


def relative_gaussian_noise(
    out: torch.Tensor, sigma: float, generator: torch.Generator | None = None,
) -> torch.Tensor:
    values = out.float()
    rms = values.pow(2).mean(-1, keepdim=True).sqrt()
    epsilon = torch.randn(out.shape, device=out.device, generator=generator)
    return (values + sigma * rms * epsilon).to(out.dtype)
