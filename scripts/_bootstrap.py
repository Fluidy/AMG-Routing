"""Import helper for direct script execution before editable installation."""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_amg_routing_importable() -> None:
    """Prefer this checkout for direct ``python scripts/*.py`` execution.

    Merely finding an installed ``amg_routing`` package is insufficient: a
    different editable checkout may be active in the environment.  Direct
    script execution must resolve imports against the repository containing
    the script.
    """
    project_root = Path(__file__).resolve().parents[1]
    project_root_text = str(project_root)
    sys.path[:] = [entry for entry in sys.path if entry != project_root_text]
    sys.path.insert(0, project_root_text)
