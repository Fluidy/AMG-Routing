"""Runtime environment helpers for paper experiment entry points."""

from __future__ import annotations

import os
from typing import Mapping, MutableMapping

from amg_routing.env_constants import DEFAULT_G2G_FADING


THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)

TRUE_VALUES = {"1", "true", "yes", "on"}
FALSE_VALUES = {"0", "false", "no", "off"}


def env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean environment flag with conservative fallback behavior."""
    value = os.getenv(name)
    if value is None:
        return bool(default)
    text = value.strip().lower()
    if text in TRUE_VALUES:
        return True
    if text in FALSE_VALUES:
        return False
    return bool(default)


def resolve_g2g_fading(enable_flag: bool = False, disable_flag: bool = False) -> bool:
    """Resolve paired --g2g-fading / --no-g2g-fading flags."""
    if disable_flag:
        return False
    if enable_flag:
        return True
    return bool(DEFAULT_G2G_FADING)


def set_thread_env_defaults(num_threads: int | str) -> None:
    """Set BLAS/OpenMP thread defaults without overriding explicit user values."""
    threads = str(num_threads)
    for name in THREAD_ENV_VARS:
        os.environ.setdefault(name, threads)


def set_runtime_env_defaults(num_threads: int | str, *, kmp_duplicate_lib_ok: bool = True) -> None:
    """Apply safe import-time runtime defaults used by CPU-heavy experiment scripts."""
    if kmp_duplicate_lib_ok:
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    set_thread_env_defaults(num_threads)


def apply_runtime_env(*, force_cpu: bool = False, num_threads: int | str | None = None) -> None:
    """Apply runtime overrides for the current process."""
    if force_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if num_threads is not None:
        threads = str(num_threads)
        for name in THREAD_ENV_VARS:
            os.environ[name] = threads


def prepend_pythonpath(env: MutableMapping[str, str], path: object) -> MutableMapping[str, str]:
    """Prepend a path to PYTHONPATH if it is not already present."""
    path_text = str(path)
    current = env.get("PYTHONPATH", "")
    parts = [p for p in current.split(os.pathsep) if p]
    if path_text not in parts:
        env["PYTHONPATH"] = path_text + (os.pathsep + current if current else "")
    return env


def build_child_env(
    base: Mapping[str, str] | None = None,
    *,
    force_cpu: bool = False,
    num_threads: int | str | None = None,
    unbuffered: bool = True,
    encoding: str | None = "utf-8",
    kmp_duplicate_lib_ok: bool = True,
    extra: Mapping[str, object] | None = None,
) -> dict[str, str]:
    """Build a subprocess environment with consistent CPU/thread settings."""
    env = dict(os.environ if base is None else base)
    if force_cpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    if num_threads is not None:
        threads = str(num_threads)
        for name in THREAD_ENV_VARS:
            env[name] = threads
    if kmp_duplicate_lib_ok:
        env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    if unbuffered:
        env["PYTHONUNBUFFERED"] = "1"
    if encoding is not None:
        env["PYTHONIOENCODING"] = encoding
    if extra:
        for key, value in extra.items():
            env[str(key)] = str(value)
    return env
