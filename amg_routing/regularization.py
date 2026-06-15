"""Regularization helpers shared by paper experiment models."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


REGULARIZATION_MODES = ("none", "normalized_l2", "raw_l2")


def normalize_regularization_mode(mode: str) -> str:
    normalized = str(mode).strip().lower().replace("-", "_")
    aliases = {
        "off": "none",
        "false": "none",
        "no": "none",
        "l2_normalized": "normalized_l2",
        "l2_raw": "raw_l2",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in REGULARIZATION_MODES:
        choices = ", ".join(REGULARIZATION_MODES)
        raise ValueError(f"Unknown regularization mode {mode!r}; expected one of: {choices}")
    return normalized


def explicit_regularization_loss(module: "torch.nn.Module", mode: str, coef: float) -> "torch.Tensor":
    """Return the explicit regularization term for a module.

    ``raw_l2`` uses the unnormalized ``0.5 * sum(p^2)`` formulation.
    ``normalized_l2`` divides that same penalty by the number of trainable
    parameters, so models with different capacities receive comparable scale.
    """
    normalized_mode = normalize_regularization_mode(mode)
    coef = float(coef)

    first_param = None
    l2_sum = None
    num_params = 0
    for param in module.parameters():
        if not param.requires_grad:
            continue
        if first_param is None:
            first_param = param
            l2_sum = param.pow(2.0).sum()
        else:
            l2_sum = l2_sum + param.pow(2.0).sum()
        num_params += param.numel()

    if first_param is None:
        import torch

        return torch.zeros((), dtype=torch.float32)

    if normalized_mode == "none" or coef == 0.0:
        return first_param.new_zeros(())

    penalty = 0.5 * l2_sum
    if normalized_mode == "normalized_l2":
        penalty = penalty / max(num_params, 1)
    return coef * penalty
