"""Helpers for writing validation plan artifacts."""

from __future__ import annotations

from pathlib import Path

from amg_routing.progress import info, ok
from amg_routing.results import write_json


def validation_plan_payload(metadata: dict, plan: list[dict]) -> dict:
    """Build the standard validation plan payload used by scenario selectors."""
    return {"metadata": metadata, "plan": plan}


def write_validation_plan(output_dir, filename: str, metadata: dict, plan: list[dict], *, flush: bool = True):
    """Write a validation plan JSON and print the standard status lines."""
    plan_path = Path(output_dir) / filename
    plan_payload = validation_plan_payload(metadata, plan)
    write_json(plan_path, plan_payload)
    ok(f"Saved validation plan: {plan_path}", flush=flush)
    info(f"Validation episodes in plan: {len(plan)}", flush=flush)
    return plan_path, plan_payload
