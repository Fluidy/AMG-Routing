"""Small PyTorch runtime helpers."""

from __future__ import annotations

from typing import Optional

import torch


_INTEROP_THREADS_CONFIGURED = False


def configure_torch_threads(num_threads: Optional[int] = None, interop_threads: Optional[int] = 1) -> None:
    """Configure PyTorch worker threads without re-setting inter-op threads."""
    global _INTEROP_THREADS_CONFIGURED

    if num_threads is not None:
        torch.set_num_threads(int(num_threads))

    if interop_threads is None or _INTEROP_THREADS_CONFIGURED:
        return

    _INTEROP_THREADS_CONFIGURED = True
    try:
        torch.set_num_interop_threads(int(interop_threads))
    except RuntimeError:
        # PyTorch raises after parallel work has started; keep the existing setting.
        pass


def soft_update_parameters(target_network, source_network, tau) -> None:
    """Soft-update target network parameters from a source network."""
    tau = float(tau)
    for target_param, param in zip(target_network.parameters(), source_network.parameters()):
        target_param.data.copy_(tau * param + (1.0 - tau) * target_param)
