"""Initialization helpers shared by paper experiment models."""

from __future__ import annotations


OUTPUT_INIT_MODES = ("default", "small")


def normalize_output_init_mode(mode: str) -> str:
    normalized = str(mode).strip().lower().replace("-", "_")
    aliases = {
        "pytorch": "default",
        "torch": "default",
        "small_output": "small",
        "small_final": "small",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in OUTPUT_INIT_MODES:
        choices = ", ".join(OUTPUT_INIT_MODES)
        raise ValueError(f"Unknown output initialization mode {mode!r}; expected one of: {choices}")
    return normalized


def init_output_linear(layer: "torch.nn.Linear", mode: str, std: float) -> None:
    """Initialize a final Q-value linear layer.

    ``default`` leaves PyTorch's module initialization unchanged.
    ``small`` sets weights to N(0, std) and bias to zero.
    """
    normalized_mode = normalize_output_init_mode(mode)
    if normalized_mode == "default":
        return

    std = float(std)
    if std <= 0.0:
        raise ValueError(f"output_init_std must be positive for small output init, got {std}")

    import torch.nn as nn

    nn.init.normal_(layer.weight, mean=0.0, std=std)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
