"""Shared checkpoint CLI helpers for public main-algorithm evaluations."""

from __future__ import annotations

import os

from amg_routing.names import (
    AMG_RANDOM_ID,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
)
from amg_routing.paper_defaults import (
    PAPER_AMG_RANDOM_ID_CKPT,
    PAPER_DQN_WO_MAC_RANDOM_ID_CKPT,
    PAPER_GAT_NOPE_WO_MAC_RANDOM_ID_CKPT,
)
from amg_routing.validation.checkpoint_outputs import (
    load_selected_checkpoint_payload,
    selected_checkpoint_paths,
)

MAIN_CHECKPOINT_KEYS = {
    DQN_WO_MAC_RANDOM_ID: "dqn_wo_mac_random_id",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "gat_nope_wo_mac_random_id",
    AMG_RANDOM_ID: "amg_random_id",
}

MAIN_CHECKPOINT_ATTRS = {
    DQN_WO_MAC_RANDOM_ID: "dqn_wo_mac_random_id_ckpt",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "gat_nope_wo_mac_random_id_ckpt",
    AMG_RANDOM_ID: "amg_random_id_ckpt",
}

MAIN_CHECKPOINT_DEFAULTS = {
    DQN_WO_MAC_RANDOM_ID: PAPER_DQN_WO_MAC_RANDOM_ID_CKPT,
    GAT_NO_PE_WO_MAC_RANDOM_ID: PAPER_GAT_NOPE_WO_MAC_RANDOM_ID_CKPT,
    AMG_RANDOM_ID: PAPER_AMG_RANDOM_ID_CKPT,
}

MAIN_CHECKPOINT_ENV_VARS = {
    DQN_WO_MAC_RANDOM_ID: "AMG_DQN_WO_MAC_RANDOM_ID_CKPT",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "AMG_GAT_NOPE_WO_MAC_RANDOM_ID_CKPT",
    AMG_RANDOM_ID: "AMG_RANDOM_ID_CKPT",
}

MAIN_CHECKPOINT_CLI_FLAGS = {
    DQN_WO_MAC_RANDOM_ID: "--dqn-wo-mac-random-id-ckpt",
    AMG_RANDOM_ID: "--amg-random-id-ckpt",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "--gat-nope-wo-mac-random-id-ckpt",
}


def add_main_checkpoint_args(parser):
    for algorithm, flag in MAIN_CHECKPOINT_CLI_FLAGS.items():
        parser.add_argument(
            flag,
            default=os.environ.get(
                MAIN_CHECKPOINT_ENV_VARS[algorithm],
                MAIN_CHECKPOINT_DEFAULTS[algorithm],
            ),
        )
    parser.add_argument(
        "--selected-checkpoints",
        default=None,
        help="selected_checkpoints JSON produced by validation; overrides checkpoint paths for requested algorithms.",
    )


def main_checkpoint_cli_args(args):
    cli_args = []
    for algorithm, flag in MAIN_CHECKPOINT_CLI_FLAGS.items():
        cli_args.extend([flag, str(getattr(args, MAIN_CHECKPOINT_ATTRS[algorithm]))])
    return cli_args


def apply_selected_main_checkpoints(args, algorithms):
    if not args.selected_checkpoints:
        return False

    selected_payload = load_selected_checkpoint_payload(args.selected_checkpoints)
    required_keys = [
        MAIN_CHECKPOINT_KEYS[algorithm]
        for algorithm in algorithms
        if algorithm in MAIN_CHECKPOINT_KEYS
    ]
    selected_paths = selected_checkpoint_paths(selected_payload, required=required_keys)
    for algorithm, key in MAIN_CHECKPOINT_KEYS.items():
        if key in selected_paths:
            setattr(args, MAIN_CHECKPOINT_ATTRS[algorithm], selected_paths[key])
    print(f"[INFO] Loaded selected checkpoints from {args.selected_checkpoints}", flush=True)
    return True
