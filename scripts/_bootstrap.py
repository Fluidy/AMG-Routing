"""Import helper for direct script execution before editable installation."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def ensure_amg_routing_importable() -> None:
    """Make direct `python scripts/*.py` runs work before package install."""
    if importlib.util.find_spec("amg_routing") is not None:
        return

    project_root = Path(__file__).resolve().parents[1]
    project_root_text = str(project_root)
    if project_root_text not in sys.path:
        sys.path.insert(0, project_root_text)
