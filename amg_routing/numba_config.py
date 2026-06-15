"""Numba runtime configuration for portable experiment runs."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def ensure_numba_cache_dir():
    """Use an ASCII temp directory for Numba's on-disk cache.

    Some Windows paths containing spaces or non-ASCII characters can make
    ``@njit(cache=True)`` imports extremely slow.  Setting an explicit cache
    directory keeps imports predictable without changing the compiled kernels.
    """
    cache_dir = os.environ.get("NUMBA_CACHE_DIR")
    if not cache_dir:
        cache_dir = str(Path(tempfile.gettempdir()) / "amg_routing_numba_cache")
        os.environ["NUMBA_CACHE_DIR"] = cache_dir
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    return cache_dir
