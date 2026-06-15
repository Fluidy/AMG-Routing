"""Canonical paths for the public paper experiment entry points."""

from __future__ import annotations


RESULTS_ROOT = "results"
PAPER_FIGURES_DIR = f"{RESULTS_ROOT}/figures"

PAPER_DEFAULT_TRAIN_DIR = f"{RESULTS_ROOT}/train/default_1x"
PAPER_DEFAULT_CHECKPOINT_DIR = f"{PAPER_DEFAULT_TRAIN_DIR}/checkpoints"

PAPER_DQN_WO_MAC_RANDOM_ID_CKPT = (
    f"{PAPER_DEFAULT_CHECKPOINT_DIR}/model_dqn_wo_mac_random_id001"
)
PAPER_AMG_RANDOM_ID_CKPT = f"{PAPER_DEFAULT_CHECKPOINT_DIR}/model_amg_random_id001"
PAPER_GAT_NOPE_WO_MAC_RANDOM_ID_CKPT = (
    f"{PAPER_DEFAULT_CHECKPOINT_DIR}/model_gat_nope_wo_mac_random_id001"
)

ABLATION_TRAIN_DIR = f"{RESULTS_ROOT}/train/ablation_1x"
ABLATION_CHECKPOINT_DIR = f"{ABLATION_TRAIN_DIR}/checkpoints"

ABLATION_AMG_RANDOM_ID_CKPT = f"{ABLATION_CHECKPOINT_DIR}/model_amg_random_id001"
ABLATION_AMG_WO_MAC_RANDOM_ID_CKPT = (
    f"{ABLATION_CHECKPOINT_DIR}/model_amg_wo_mac_random_id001"
)
ABLATION_AMG_TOPOLOGY_ONLY_RANDOM_ID_CKPT = (
    f"{ABLATION_CHECKPOINT_DIR}/model_amg_topology_only_random_id001"
)
ABLATION_AMG_SYNC_RANDOM_ID_CKPT = (
    f"{ABLATION_CHECKPOINT_DIR}/model_amg_sync_random_id001"
)
ABLATION_GAT_NOPE_RANDOM_ID_CKPT = (
    f"{ABLATION_CHECKPOINT_DIR}/model_gat_nope_random_id001"
)


def scale_train_dir(scale: int) -> str:
    return f"{RESULTS_ROOT}/train/scale_{int(scale)}x"


def scale_checkpoint_dir(scale: int) -> str:
    return f"{scale_train_dir(scale)}/checkpoints"


def scale_dqn_wo_mac_random_id_ckpt(scale: int) -> str:
    return f"{scale_checkpoint_dir(scale)}/model_dqn_wo_mac_random_id001"


def scale_amg_random_id_ckpt(scale: int) -> str:
    return f"{scale_checkpoint_dir(scale)}/model_amg_random_id001"


def scale_gat_nope_wo_mac_random_id_ckpt(scale: int) -> str:
    return f"{scale_checkpoint_dir(scale)}/model_gat_nope_wo_mac_random_id001"
