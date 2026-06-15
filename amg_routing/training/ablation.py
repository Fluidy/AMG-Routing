"""Train public AMG-routing ablation variants on matched episode plans."""

from __future__ import annotations

import argparse
import os
import time

from amg_routing.runtime import apply_runtime_env, env_flag, resolve_g2g_fading, set_runtime_env_defaults

set_runtime_env_defaults(1, kmp_duplicate_lib_ok=False)
FORCE_CPU = env_flag("FORCE_CPU", default=True)
apply_runtime_env(force_cpu=FORCE_CPU)

import numpy as np
import torch

from amg_routing.algorithms.ablations import DEFAULT_SYNC_ABLATION_SLOT_MS, PUBLIC_ABLATION_VARIANTS
from amg_routing.cache import build_env_with_cache
from amg_routing.env import SaginRoutingEnv
from amg_routing.initialization import OUTPUT_INIT_MODES
from amg_routing.model_config import architecture_for, regularization_for
from amg_routing.models.gat_no_pe import GatNoPeQNetwork
from amg_routing.models.graph_sage import GraphSageQNetwork
from amg_routing.names import (
    AMG_RANDOM_ID,
    AMG_SYNC_RANDOM_ID,
    AMG_TOPOLOGY_ONLY_RANDOM_ID,
    AMG_WO_MAC_RANDOM_ID,
    GAT_NO_PE_RANDOM_ID,
)
from amg_routing.parallel_defaults import DEFAULT_PARALLELISM
from amg_routing.regularization import REGULARIZATION_MODES
from amg_routing.seed import set_global_seed
from amg_routing.snapshots import build_node_types, compute_shortest_paths
from amg_routing.torch_utils import configure_torch_threads
from amg_routing.training.config import EpisodeSchedule, epsilon_for_episode_index, is_training_episode
from amg_routing.training.graph_episode import run_graph_training_episode
from amg_routing.training_metrics import Logger
from amg_routing.training.parallel import run_model_id_jobs
from amg_routing.training.plans import (
    iter_episode_plan,
    paired_episode_seed,
    paired_init_seed,
    prepare_reachable_episode_plan,
)
from amg_routing.training.summary import (
    build_model_id_range,
    ensure_training_dirs,
    filter_existing_model_ids,
    save_training_summaries,
)
from amg_routing.traffic import default_initial_packet_counts


VARIANT_CONFIG = {
    "full-random-id": {
        "algorithm": AMG_RANDOM_ID,
        "checkpoint_prefix": "model_amg_random_id",
        "state_dim": 17,
        "default_results_dir": "results/train/ablation_random_id",
        "agent_cls": GraphSageQNetwork,
        "observation_method": "build_amg_random_id_macro_observations",
        "terminal_nodes": "candidate",
    },
    "wo-mac-random-id": {
        "algorithm": AMG_WO_MAC_RANDOM_ID,
        "checkpoint_prefix": "model_amg_wo_mac_random_id",
        "state_dim": 11,
        "default_results_dir": "results/train/ablation_wo_mac_random_id",
        "agent_cls": GraphSageQNetwork,
        "observation_method": "build_amg_wo_mac_random_id_macro_observations",
        "terminal_nodes": "candidate",
    },
    "topology-only-random-id": {
        "algorithm": AMG_TOPOLOGY_ONLY_RANDOM_ID,
        "checkpoint_prefix": "model_amg_topology_only_random_id",
        "state_dim": 9,
        "default_results_dir": "results/train/ablation_topology_only_random_id",
        "agent_cls": GraphSageQNetwork,
        "observation_method": "build_amg_topology_only_random_id_macro_observations",
        "terminal_nodes": "candidate",
    },
    "sync-random-id": {
        "algorithm": AMG_SYNC_RANDOM_ID,
        "checkpoint_prefix": "model_amg_sync_random_id",
        "state_dim": 17,
        "default_results_dir": "results/train/ablation_sync_random_id",
        "agent_cls": GraphSageQNetwork,
        "observation_method": "build_amg_random_id_macro_observations",
        "terminal_nodes": "candidate",
        "sync": True,
    },
    "gat-random-id": {
        "algorithm": GAT_NO_PE_RANDOM_ID,
        "checkpoint_prefix": "model_gat_nope_random_id",
        "state_dim": 7,
        "default_results_dir": "results/train/ablation_gat_random_id",
        "agent_cls": GatNoPeQNetwork,
        "observation_method": "build_gat_random_id_macro_observations",
        "terminal_nodes": "local_graph",
    },
}
DEFAULT_VARIANTS = PUBLIC_ABLATION_VARIANTS


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=PUBLIC_ABLATION_VARIANTS, default=None)
    parser.add_argument("--snapshot-path", default="data/snapshots/sagin_default_1x.npy")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--train-split", type=int, default=4000)
    parser.add_argument("--num-monte-carlo", type=int, default=50)
    parser.add_argument("--parallel-jobs", type=int, default=DEFAULT_PARALLELISM)
    parser.add_argument("--parallel-backend", choices=("serial", "process"), default="process")
    parser.add_argument("--start-model", type=int, default=1)
    parser.add_argument("--end-model", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--pre-train", type=int, default=50)
    parser.add_argument("--anneal", type=int, default=200)
    parser.add_argument("--train", type=int, default=600)
    parser.add_argument("--test", type=int, default=50)
    parser.add_argument("--max-step", type=int, default=300)
    parser.add_argument("--source-pool-size", type=int, default=30)
    parser.add_argument(
        "--sync-slot-ms",
        type=float,
        default=0.0,
        help=f"For sync ablations, 0 means use the default {DEFAULT_SYNC_ABLATION_SLOT_MS:g} ms slot.",
    )
    parser.add_argument("--cache-env", action="store_true")
    parser.add_argument("--cache-link-delay", action="store_true")
    parser.add_argument("--env-cache-dir", default="data/snapshots/env_cache")
    parser.add_argument("--no-g2g-fading", action="store_true")
    parser.add_argument("--g2g-fading", action="store_true")
    parser.add_argument("--batch-forward", dest="batch_forward", action="store_true", default=True)
    parser.add_argument("--no-batch-forward", dest="batch_forward", action="store_false")
    parser.add_argument("--amg-hidden-1", type=int, default=None)
    parser.add_argument("--amg-hidden-2", type=int, default=None)
    parser.add_argument("--gat-hidden-1", type=int, default=None)
    parser.add_argument("--gat-hidden-2", type=int, default=None)
    parser.add_argument("--gat-hidden-middle", type=int, default=None)
    parser.add_argument("--regularization", choices=REGULARIZATION_MODES, default=None)
    parser.add_argument("--regularization-coef", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--amg-regularization", choices=REGULARIZATION_MODES, default=None)
    parser.add_argument("--amg-regularization-coef", type=float, default=None)
    parser.add_argument("--amg-weight-decay", type=float, default=None)
    parser.add_argument("--gat-regularization", choices=REGULARIZATION_MODES, default=None)
    parser.add_argument("--gat-regularization-coef", type=float, default=None)
    parser.add_argument("--gat-weight-decay", type=float, default=None)
    parser.add_argument("--output-init", choices=OUTPUT_INIT_MODES, default="small")
    parser.add_argument("--output-init-std", type=float, default=0.01)
    return parser.parse_args()


ARGS = parse_args()
ARGS.g2g_fading = resolve_g2g_fading(ARGS.g2g_fading, ARGS.no_g2g_fading)
GLOBAL_SEED = set_global_seed()

device = torch.device("cpu" if FORCE_CPU else ("cuda" if torch.cuda.is_available() else "cpu"))
configure_torch_threads(1)

action_dim = 10
learning_rate = 0.001
output_init = ARGS.output_init
output_init_std = float(ARGS.output_init_std)
start_epsilon = 1.0
end_epsilon = 0.1
gamma = 1.0
batch_size = 32
tau = 0.001
save_every_num = 10
episode_schedule = EpisodeSchedule(
    pre_train=int(ARGS.pre_train),
    anneal=int(ARGS.anneal),
    train=int(ARGS.train),
    test=int(ARGS.test),
    max_step=int(ARGS.max_step),
)
num_episodes = episode_schedule.num_episodes


def selected_variant_keys():
    if ARGS.variants:
        return tuple(ARGS.variants)
    return DEFAULT_VARIANTS


def architecture_for_variant(variant_key):
    algorithm = VARIANT_CONFIG[variant_key]["algorithm"]
    if VARIANT_CONFIG[variant_key]["agent_cls"] is GatNoPeQNetwork:
        return architecture_for(
            algorithm,
            ARGS.gat_hidden_1,
            ARGS.gat_hidden_2,
            ARGS.gat_hidden_middle,
        )
    return architecture_for(algorithm, ARGS.amg_hidden_1, ARGS.amg_hidden_2)


def regularization_for_variant(variant_key):
    algorithm = VARIANT_CONFIG[variant_key]["algorithm"]
    if VARIANT_CONFIG[variant_key]["agent_cls"] is GatNoPeQNetwork:
        regularization = ARGS.gat_regularization
        regularization_coef = ARGS.gat_regularization_coef
        weight_decay = ARGS.gat_weight_decay
    else:
        regularization = ARGS.amg_regularization
        regularization_coef = ARGS.amg_regularization_coef
        weight_decay = ARGS.amg_weight_decay
    return regularization_for(
        algorithm,
        global_regularization=ARGS.regularization,
        global_regularization_coef=ARGS.regularization_coef,
        global_weight_decay=ARGS.weight_decay,
        regularization=regularization,
        regularization_coef=regularization_coef,
        weight_decay=weight_decay,
    )


SELECTED_VARIANTS = selected_variant_keys()
SELECTED_ALGORITHMS = tuple(VARIANT_CONFIG[key]["algorithm"] for key in SELECTED_VARIANTS)
CHECKPOINT_PREFIXES = tuple(VARIANT_CONFIG[key]["checkpoint_prefix"] for key in SELECTED_VARIANTS)

if ARGS.results_dir:
    results_dir = ARGS.results_dir
elif len(SELECTED_VARIANTS) == 1:
    results_dir = VARIANT_CONFIG[SELECTED_VARIANTS[0]]["default_results_dir"]
else:
    results_dir = "results/train/ablation_1x"
ensure_training_dirs(results_dir)

MODEL_ARCH = {key: architecture_for_variant(key) for key in SELECTED_VARIANTS}
MODEL_REG = {key: regularization_for_variant(key) for key in SELECTED_VARIANTS}

if not os.path.exists(ARGS.snapshot_path):
    raise FileNotFoundError(
        f"Missing {ARGS.snapshot_path}. Run: python scripts/generate.py default --num-snapshots 5001"
    )

snapshots = np.load(ARGS.snapshot_path, allow_pickle=True)
if ARGS.train_split <= 0 or ARGS.train_split >= len(snapshots):
    raise ValueError(f"--train-split must be in (0, {len(snapshots)}), got {ARGS.train_split}")
train_snapshots, _ = np.split(snapshots, [int(ARGS.train_split)])
CACHE_NAMESPACE = os.path.splitext(os.path.basename(ARGS.snapshot_path))[0]


def epsilon_for_episode(episode_index):
    return epsilon_for_episode_index(
        episode_index,
        episode_schedule,
        start_epsilon=start_epsilon,
        end_epsilon=end_epsilon,
    )


def init_seed(mc_index):
    return paired_init_seed(GLOBAL_SEED, mc_index)


def episode_seed(mc_index, episode_index):
    return paired_episode_seed(GLOBAL_SEED, mc_index, episode_index)


def sync_slot_ms_for_variant(variant_key):
    if not VARIANT_CONFIG[variant_key].get("sync"):
        return None
    if float(ARGS.sync_slot_ms) > 0:
        return float(ARGS.sync_slot_ms)
    return DEFAULT_SYNC_ABLATION_SLOT_MS


def make_training_env(snapshot, node_types, snapshot_index, destination_nodes, variant_key):
    kwargs = {
        "destination_nodes": destination_nodes,
        "sync_slot_ms": sync_slot_ms_for_variant(variant_key),
        "g2g_fading": ARGS.g2g_fading,
        "candidate_order_salt": "train",
    }
    if ARGS.cache_env:
        return build_env_with_cache(
            SaginRoutingEnv,
            snapshot,
            action_dim,
            node_types,
            cache_dir=ARGS.env_cache_dir,
            namespace=CACHE_NAMESPACE,
            scale=1,
            snapshot_index=snapshot_index,
            include_link_delay=ARGS.cache_link_delay,
            **kwargs,
        )
    return SaginRoutingEnv(snapshot, action_dim, node_types, **kwargs)


def create_agent(variant_key):
    config = VARIANT_CONFIG[variant_key]
    arch = MODEL_ARCH[variant_key]
    reg = MODEL_REG[variant_key]
    agent_cls = config["agent_cls"]
    kwargs = dict(
        regularization=reg.regularization,
        regularization_coef=reg.regularization_coef,
        weight_decay=reg.weight_decay,
        output_init=output_init,
        output_init_std=output_init_std,
    )
    if agent_cls is GatNoPeQNetwork:
        kwargs["num_hidden_middle"] = arch.hidden_middle
    return agent_cls(
        config["state_dim"],
        action_dim,
        gamma,
        start_epsilon,
        end_epsilon,
        device,
        batch_size,
        tau,
        learning_rate,
        arch.hidden_1,
        arch.hidden_2,
        **kwargs,
    )


def terminal_shapes(variant_key):
    config = VARIANT_CONFIG[variant_key]
    state_dim = int(config["state_dim"])
    if config["terminal_nodes"] == "local_graph":
        num_nodes = action_dim + 2
        return (num_nodes, state_dim), (num_nodes, num_nodes)
    return (action_dim, state_dim), (action_dim, action_dim)


def train_one_mc(k, train_snapshots_arg):
    mc_index = int(k)
    mc_id = mc_index + 1
    snapshot_indices, source_nodes_plan, destination_nodes_plan, initial_packet_counts = prepare_reachable_episode_plan(
        results_dir,
        mc_id,
        train_snapshots_arg,
        global_seed=GLOBAL_SEED,
        mc_index=mc_index,
        num_episodes=num_episodes,
        action_dim=action_dim,
        source_pool_size=int(ARGS.source_pool_size),
        g2g_fading=ARGS.g2g_fading,
        initial_packet_counts=default_initial_packet_counts(),
    )

    agents = {}
    loggers = {}
    for variant_key in SELECTED_VARIANTS:
        algorithm = VARIANT_CONFIG[variant_key]["algorithm"]
        set_global_seed(init_seed(mc_index))
        agents[variant_key] = create_agent(variant_key)
        loggers[variant_key] = Logger(algorithm, results_dir, save_every_num, int(ARGS.max_step))

    tic = time.time()
    for episode_index, snapshot_idx, source_nodes, destination_nodes, epsilon in iter_episode_plan(
        snapshot_indices,
        source_nodes_plan,
        destination_nodes_plan,
        epsilon_for_episode,
    ):
        snapshot = train_snapshots_arg[snapshot_idx]
        node_types = build_node_types(snapshot)
        should_train = is_training_episode(episode_index, episode_schedule)

        for variant_key in SELECTED_VARIANTS:
            config = VARIANT_CONFIG[variant_key]
            algorithm = config["algorithm"]
            set_global_seed(episode_seed(mc_index, episode_index))
            env = make_training_env(snapshot, node_types, snapshot_idx, destination_nodes, variant_key)
            paths = compute_shortest_paths(env.link_delay, source_nodes, env.destination_nodes)
            if paths is None:
                raise RuntimeError("Episode plan contains an unreachable ablation episode")
            env.reset_backoff_retry_counter()
            terminal_observation_shape, terminal_adjacency_shape = terminal_shapes(variant_key)
            run_graph_training_episode(
                agent=agents[variant_key],
                logger=loggers[variant_key],
                env=env,
                source_nodes=source_nodes,
                initial_packet_counts=initial_packet_counts,
                epsilon=epsilon,
                mc_id=mc_id,
                algorithm=algorithm,
                build_observations=getattr(env, config["observation_method"]),
                terminal_observation_shape=terminal_observation_shape,
                terminal_adjacency_shape=terminal_adjacency_shape,
                max_step=int(ARGS.max_step),
                action_dim=action_dim,
                batch_size=batch_size,
                batch_forward=ARGS.batch_forward,
                should_train=should_train,
            )

        episode = episode_index + 1
        if episode % save_every_num == 0:
            print(
                f"Monte Carlo {mc_id}: public ablation episode {episode}/{num_episodes}, "
                f"variants={','.join(SELECTED_VARIANTS)}, elapsed={time.time() - tic:.2f}s",
                flush=True,
            )
            tic = time.time()

    for variant_key in SELECTED_VARIANTS:
        config = VARIANT_CONFIG[variant_key]
        agents[variant_key].save(os.path.join(results_dir, "checkpoints", f"{config['checkpoint_prefix']}{mc_id:03d}"))
        loggers[variant_key].save_run(mc_id)


def train_one_model_id(model_id):
    train_one_mc(int(model_id) - 1, train_snapshots)


if __name__ == "__main__":
    print(
        f"[CONFIG] public ablation, variants={SELECTED_VARIANTS}, snapshots={ARGS.snapshot_path}, "
        f"train={len(train_snapshots)}, episodes={num_episodes}, cache_env={ARGS.cache_env}, "
        f"cache_link_delay={ARGS.cache_link_delay}, g2g_fading={ARGS.g2g_fading}, "
        f"model_arch={MODEL_ARCH}, model_reg={MODEL_REG}, "
        f"output_init={output_init}, output_init_std={output_init_std}, "
        f"parallel_backend={ARGS.parallel_backend}, batch_forward={ARGS.batch_forward}, results={results_dir}",
        flush=True,
    )
    total_models = int(ARGS.num_monte_carlo)
    model_ids = build_model_id_range(total_models, ARGS.start_model, ARGS.end_model)
    model_ids, skipped_ids = filter_existing_model_ids(
        results_dir,
        model_ids,
        algorithms=SELECTED_ALGORITHMS,
        checkpoint_prefixes=CHECKPOINT_PREFIXES,
        skip_existing=ARGS.skip_existing,
    )
    if skipped_ids:
        print(f"Skipping completed Monte Carlo model ids: {skipped_ids}", flush=True)
    if not model_ids:
        print("No Monte Carlo jobs selected; refreshing training summaries.", flush=True)
        save_training_summaries(results_dir, algorithms=SELECTED_ALGORITHMS)
        raise SystemExit(0)
    run_model_id_jobs(
        model_ids=model_ids,
        total_models=total_models,
        parallel_backend=ARGS.parallel_backend,
        parallel_jobs=int(ARGS.parallel_jobs),
        train_serial_model_id=lambda model_id: train_one_mc(model_id - 1, train_snapshots),
        worker_module="amg_routing.training.ablation",
        worker_function="train_one_model_id",
        after_batch=lambda: save_training_summaries(results_dir, algorithms=SELECTED_ALGORITHMS),
    )
