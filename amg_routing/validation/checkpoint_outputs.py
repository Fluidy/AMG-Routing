"""Helpers for writing selected-checkpoint convenience outputs."""

from __future__ import annotations

import json
import math
from pathlib import Path

from amg_routing.results import write_csv


DEFAULT_CHECKPOINT_ENV_VARS = {
    "dqn_wo_mac_random_id": "AMG_DQN_WO_MAC_RANDOM_ID_CKPT",
    "gat_nope_wo_mac_random_id": "AMG_GAT_NOPE_WO_MAC_RANDOM_ID_CKPT",
    "amg_random_id": "AMG_RANDOM_ID_CKPT",
    "amg_wo_mac_random_id": "AMG_WO_MAC_RANDOM_ID_CKPT",
    "amg_topology_only_random_id": "AMG_TOPOLOGY_ONLY_RANDOM_ID_CKPT",
    "amg_sync_random_id": "AMG_SYNC_RANDOM_ID_CKPT",
    "gat_nope_random_id": "AMG_GAT_NOPE_RANDOM_ID_CKPT",
}

CHECKPOINT_KEY_ALIASES = {
    "dqn_wo_mac_random_id": (
        "dqn_wo_mac_random_id",
        "DQN_wo_MAC_randomID",
        "dqn_wo_mac_randomid",
        "dqn_no_mac_random_id",
        "dqn_without_mac_random_id",
        "dqn-wo-mac-random-id",
    ),
    "gat_nope_wo_mac_random_id": (
        "gat_nope_wo_mac_random_id",
        "GAT_noPE_wo_MAC_randomID",
        "gat_nope_wo_mac_randomid",
        "gat_nope_no_mac_random_id",
        "gat_no_pe_wo_mac_random_id",
        "gat-wo-mac-random-id",
    ),
    "amg_random_id": ("amg_random_id", "AMG_randomID", "amg_randomid", "amg-random-id"),
    "amg_wo_mac_random_id": (
        "amg_wo_mac_random_id",
        "AMG_wo_MAC_randomID",
        "amg_wo_mac_randomid",
        "amg_without_mac_random_id",
        "amg_no_mac_random_id",
        "wo-mac-random-id",
    ),
    "amg_topology_only_random_id": (
        "amg_topology_only_random_id",
        "AMG_topology_only_randomID",
        "amg_topology_only_randomid",
        "amg_topology_random_id",
        "topology-only-random-id",
    ),
    "amg_sync_random_id": (
        "amg_sync_random_id",
        "AMG_sync_randomID",
        "amg_sync_randomid",
        "sync-random-id",
    ),
    "gat_nope_random_id": (
        "gat_nope_random_id",
        "GAT_noPE_randomID",
        "gat_nope_randomid",
        "gat_no_pe_random_id",
        "gat-random-id",
    ),
}

DEFAULT_SELECTION_RULE_KEY = "status_ok_loss_then_min_delay"
DEFAULT_SELECTION_RULE = (
    "Select rows with status='ok', prefer rows with loss_rate <= max_loss_rate, "
    "then minimize delay, maximize throughput, minimize loss, and finally model_id."
)


def _as_float(value, default=float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _finite(value) -> bool:
    return math.isfinite(_as_float(value))


def _as_int(value, default=10**9) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def selected_checkpoint(selected_checkpoints: dict, key: str) -> str:
    """Return a selected checkpoint path using public-key aliases."""
    aliases = CHECKPOINT_KEY_ALIASES.get(key, (key,))
    for alias in aliases:
        record = selected_checkpoints.get(alias)
        if isinstance(record, dict):
            checkpoint = record.get("checkpoint")
            if checkpoint:
                return str(checkpoint)
        elif record:
            return str(record)
    return ""


def select_checkpoint_by_delay(
    rows,
    *,
    delay_field="delay_mean",
    loss_field="loss_rate_mean",
    throughput_field="throughput_mean",
    max_loss_rate=None,
):
    """Select one checkpoint row using the paper validation policy."""
    status_ok_rows = [row for row in rows if str(row.get("status", "ok")).lower() == "ok"]
    pool = status_ok_rows or list(rows)
    info = {
        "selection_rule_key": DEFAULT_SELECTION_RULE_KEY,
        "fallback_used": not bool(status_ok_rows),
        "fallback_reason": "" if status_ok_rows else "no status='ok' rows",
        "status_ok_count": len(status_ok_rows),
        "loss_ok_count": 0,
        "selected_from_loss_filtered_pool": False,
        "delay_field": delay_field,
        "loss_field": loss_field,
        "throughput_field": throughput_field,
    }

    if max_loss_rate is not None:
        loss_ok_rows = [row for row in pool if _finite(row.get(loss_field)) and _as_float(row.get(loss_field)) <= float(max_loss_rate)]
        info["loss_ok_count"] = len(loss_ok_rows)
        if loss_ok_rows:
            pool = loss_ok_rows
            info["selected_from_loss_filtered_pool"] = True

    if not pool:
        return None, info

    def sort_key(row):
        throughput = _as_float(row.get(throughput_field))
        loss = _as_float(row.get(loss_field))
        return (
            _as_float(row.get(delay_field)),
            -throughput if math.isfinite(throughput) else float("inf"),
            loss if math.isfinite(loss) else float("inf"),
            _as_int(row.get("model_id")),
        )

    best = sorted(pool, key=sort_key)[0]
    info["selected_model_id"] = _as_int(best.get("model_id"), default=-1)
    info["selected_delay"] = _as_float(best.get(delay_field))
    info["selected_loss_rate"] = _as_float(best.get(loss_field))
    info["selected_throughput"] = _as_float(best.get(throughput_field))
    return best, info


def load_selected_checkpoint_payload(path: Path | str) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def selected_checkpoint_paths(
    payload: dict,
    *,
    required=("dqn_wo_mac_random_id", "gat_nope_wo_mac_random_id", "amg_random_id"),
) -> dict[str, str]:
    selected = payload.get("selected_checkpoints", payload)
    paths = {}
    missing = []
    for key in required:
        checkpoint = selected_checkpoint(selected, key)
        if checkpoint:
            paths[key] = checkpoint
        else:
            missing.append(key)
    if missing:
        raise KeyError(f"Missing selected checkpoint(s): {', '.join(missing)}")
    return paths


def selected_checkpoint_payload(
    *,
    plan_metadata: dict,
    checkpoint_dir,
    output_dir,
    selection_rule: str,
    max_loss_rate,
) -> dict:
    return {
        "metadata": {
            **plan_metadata,
            "checkpoint_dir": str(checkpoint_dir).replace("\\", "/"),
            "output_dir": str(output_dir).replace("\\", "/"),
            "selection_rule": selection_rule,
            "selection_policy": {
                "selection_rule_key": DEFAULT_SELECTION_RULE_KEY,
                "selection_rule": DEFAULT_SELECTION_RULE,
                "max_loss_rate": max_loss_rate,
            },
            "max_loss_rate": max_loss_rate,
        },
        "selection_results": {},
        "selected_checkpoints": {},
    }


def selected_metric_checkpoint_record(best: dict, *, selection_info: dict | None = None, **extra_fields) -> dict:
    record = {
        **extra_fields,
        "model_id": int(best["model_id"]),
        "checkpoint": best["checkpoint"],
        "delay_mean": best["delay_mean"],
        "delay_std": best["delay_std"],
        "delay_sem": best["delay_sem"],
        "loss_rate_mean": best["loss_rate_mean"],
        "throughput_mean": best["throughput_mean"],
        "throughput_std": best["throughput_std"],
        "throughput_sem": best["throughput_sem"],
        "num_validation_episodes": best["num_episodes"],
    }
    for key in (
        "delay_p95",
        "delay_p99",
        "delay_cvar95",
        "loss_rate_p95",
        "loss_rate_p99",
        "loss_rate_cvar95",
        "throughput_p01",
        "throughput_p05",
        "throughput_cvar05",
    ):
        if key in best:
            record[key] = best[key]
    if selection_info:
        record.update({
            "selection_rule_key": selection_info.get("selection_rule_key", DEFAULT_SELECTION_RULE_KEY),
            "fallback_used": bool(selection_info.get("fallback_used", False)),
            "fallback_reason": selection_info.get("fallback_reason", ""),
            "status_ok_count": int(selection_info.get("status_ok_count", 0)),
            "loss_ok_count": int(selection_info.get("loss_ok_count", 0)),
            "selected_from_loss_filtered_pool": bool(selection_info.get("selected_from_loss_filtered_pool", False)),
        })
    return record


def selected_checkpoint_csv_rows(selected_checkpoints: dict) -> list[dict]:
    rows = []
    for algorithm_key, record in selected_checkpoints.items():
        row = {"algorithm_key": algorithm_key}
        if isinstance(record, dict):
            row.update(record)
        else:
            row["checkpoint"] = record
        rows.append(row)
    return rows


def write_selected_checkpoints_csv(path: Path | str, selected_checkpoints: dict) -> Path:
    output_path = Path(path)
    write_csv(output_path, selected_checkpoint_csv_rows(selected_checkpoints))
    return output_path


def write_checkpoint_env_bat(
    path: Path | str,
    selected_checkpoints: dict,
    *,
    env_by_key: dict[str, str] | None = None,
    include_empty: bool = True,
    message: str = "Selected checkpoints have been set for this command prompt.",
    header_comment: str | None = None,
) -> Path:
    output_path = Path(path)
    env_map = env_by_key or DEFAULT_CHECKPOINT_ENV_VARS
    lines = ["@echo off\n"]
    if header_comment:
        lines.append(f"REM {header_comment}\n")
    for key, env_var in env_map.items():
        checkpoint = selected_checkpoint(selected_checkpoints, key)
        if checkpoint or include_empty:
            lines.append(f"set {env_var}={checkpoint}\n")
    lines.append(f"echo {message}\n")
    output_path.write_text("".join(lines), encoding="utf-8")
    return output_path


def write_single_checkpoint_env_bat(
    path: Path | str,
    *,
    env_var: str,
    checkpoint: str,
    message: str = "Selected checkpoint has been set for this command prompt.",
) -> Path:
    return write_checkpoint_env_bat(
        path,
        {"selected": {"checkpoint": checkpoint}},
        env_by_key={"selected": env_var},
        include_empty=True,
        message=message,
    )
