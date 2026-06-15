"""Small helpers for the public experiment command-line entry points."""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path
from typing import Iterable, Mapping

from amg_routing.runtime import prepend_pythonpath


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE_ROOT
DEFAULT_RESULTS_ROOT = "results"


def bootstrap() -> None:
    """Run public scripts from the project root."""
    os.chdir(PROJECT_ROOT)
    prepend_pythonpath(os.environ, PACKAGE_ROOT)


def has_option(args: Iterable[object], *names: str) -> bool:
    names = tuple(names)
    for item in args:
        text = str(item)
        if text in names:
            return True
        if any(text.startswith(name + "=") for name in names):
            return True
    return False


def append_if_missing(args: list[str], option: str, *values: object) -> None:
    if not has_option(args, option):
        args.extend([option] + [str(v) for v in values])


def append_default_options(args: list[str], *defaults: tuple[object, ...]) -> None:
    """Append option defaults, each shaped as (option, *values), when absent."""
    for default in defaults:
        if not default:
            continue
        option, *values = default
        append_if_missing(args, str(option), *values)


def option_value(args: Iterable[object], option: str, default: str) -> str:
    """Return the value of an option in either ``--name value`` or ``--name=value`` form."""
    args = [str(item) for item in args]
    for idx, item in enumerate(args):
        if item == option and idx + 1 < len(args):
            return args[idx + 1]
        if item.startswith(option + "="):
            return item.split("=", 1)[1]
    return default


def plot_command_message(plot_command: str, results_dir: str, *, completion: str = "Simulation completed") -> str:
    return (
        f"\n[OK] {completion}. Plot separately with:\n"
        f"  python scripts/plot.py {plot_command} --results-dir {results_dir}"
    )


def print_plot_command(plot_command: str, results_dir: str, *, completion: str = "Simulation completed") -> None:
    print(plot_command_message(plot_command, results_dir, completion=completion), flush=True)


def normalize_main_file_path() -> None:
    """Keep runpy-launched wrappers from exposing a relative `__main__.__file__`."""
    main_module = sys.modules.get("__main__")
    if main_module is not None and getattr(main_module, "__file__", None):
        main_module.__file__ = str(Path(main_module.__file__).resolve())


def run_module(module: str, args: Iterable[object] = (), env: Mapping[str, object] | None = None) -> None:
    bootstrap()
    saved_argv = sys.argv[:]
    saved_env = {}
    try:
        if env:
            for key, value in env.items():
                key = str(key)
                saved_env[key] = os.environ.get(key)
                os.environ[key] = str(value)
        sys.argv = [module] + [str(x) for x in args]
        runpy.run_module(module, run_name="__main__")
    finally:
        sys.argv = saved_argv
        for key, saved_value in saved_env.items():
            if saved_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = saved_value


def run_module_with_defaults(
    module: str,
    args: Iterable[object] = (),
    *defaults: tuple[object, ...],
    env: Mapping[str, object] | None = None,
) -> None:
    module_args = [str(x) for x in args]
    append_default_options(module_args, *defaults)
    run_module(module, module_args, env=env)


def scale_results_dir(kind: str, scale: int) -> str:
    return f"{DEFAULT_RESULTS_ROOT}/{kind}/scale_{int(scale)}x"


