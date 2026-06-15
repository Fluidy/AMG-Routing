"""Console entry points for the paper experiment scripts."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"


def _run_script(name: str) -> None:
    script_path = SCRIPTS_DIR / f"{name}.py"
    saved_argv0 = sys.argv[0]
    try:
        sys.argv[0] = str(script_path)
        runpy.run_path(str(script_path), run_name="__main__")
    finally:
        sys.argv[0] = saved_argv0


def generate() -> None:
    _run_script("generate")


def train() -> None:
    _run_script("train")


def validate() -> None:
    _run_script("validate")


def test() -> None:
    _run_script("test")


def plot() -> None:
    _run_script("plot")


def benchmark() -> None:
    _run_script("benchmark")


def watch_training() -> None:
    _run_script("watch_training")
