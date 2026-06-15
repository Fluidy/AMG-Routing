"""Train public scale-generalization models."""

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

from amg_routing.algorithms.registry import PUBLIC_MAIN_ALGORITHMS
from amg_routing.cache import build_env_with_cache
from amg_routing.env import SaginRoutingEnv
from amg_routing.initialization import OUTPUT_INIT_MODES
from amg_routing.model_config import (
    architecture_for,
    checkpoint_prefix_for,
    checkpoint_prefixes_for,
    parse_algorithm_list,
    regularization_for,
)
from amg_routing.names import (
    AMG_RANDOM_ID,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    SHORTEST_PATH,
)
from amg_routing.parallel_defaults import DEFAULT_PARALLELISM
from amg_routing.regularization import REGULARIZATION_MODES
from amg_routing.seed import set_global_seed
from amg_routing.snapshots import (
    build_node_types,
    compute_shortest_paths,
    default_scaled_snapshot_path,
    source_destination_pools,
)
from amg_routing.torch_utils import configure_torch_threads
from amg_routing.traffic import default_initial_packet_counts
from amg_routing.training.agents import create_public_training_agent
from amg_routing.training.config import EpisodeSchedule, epsilon_for_episode_index, is_training_episode
from amg_routing.training.dqn_episode import run_dqn_training_episode
from amg_routing.training.graph_episode import run_graph_training_episode
from amg_routing.training_metrics import Logger
from amg_routing.training.parallel import run_model_id_jobs
from amg_routing.training.shortest_path_episode import run_shortest_path_training_episode
from amg_routing.training.summary import (
    build_model_id_range,
    ensure_training_dirs,
    filter_existing_model_ids,
    save_training_summaries,
)


if FORCE_CPU:
    device = torch.device("cpu")
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

configure_torch_threads(1)


DEFAULT_ALGORITHMS = PUBLIC_MAIN_ALGORITHMS
LEARNED_ALGORITHMS = (
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    AMG_RANDOM_ID,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=int, choices=[2, 3, 4, 5], required=True)
    parser.add_argument("--snapshot-path", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument(
        "--train-split",
        type=int,
        default=None,
        help="Default: min(1200, num_snapshots - 1).",
    )
    parser.add_argument("--num-monte-carlo", type=int, default=50)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--pre-train", type=int, default=50)
    parser.add_argument("--anneal", type=int, default=200)
    parser.add_argument("--train", type=int, default=600)
    parser.add_argument("--test", type=int, default=50)
    parser.add_argument("--max-step", type=int, default=300)
    parser.add_argument("--parallel-jobs", type=int, default=DEFAULT_PARALLELISM)
    parser.add_argument(
        "--parallel-backend",
        choices=("serial", "process"),
        default="process",
        help="Parallel backend for scale training.",
    )
    parser.add_argument("--start-model", type=int, default=1)
    parser.add_argument("--end-model", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--algorithms",
        nargs="*",
        default=None,
        help=f"Algorithms to train. Default: {' '.join(DEFAULT_ALGORITHMS)}.",
    )
    parser.add_argument(
        "--endpoint-mode",
        choices=["corner_block", "extreme"],
        default="extreme",
        help=(
            "Endpoint pool rule. extreme uses first/last-N terrestrial nodes and is the default, "
            "matching default/density 1x when N=30; corner_block keeps scale-dependent corner blocks."
        ),
    )
    parser.add_argument("--corner-block-cells", type=int, default=None)
    parser.add_argument("--endpoint-pool-size", type=int, default=None)
    parser.add_argument("--cache-env", action="store_true")
    parser.add_argument("--env-cache-dir", default="data/snapshots/env_cache")
    parser.add_argument("--cache-link-delay", action="store_true")
    parser.add_argument("--no-g2g-fading", action="store_true")
    parser.add_argument("--g2g-fading", action="store_true")
    parser.add_argument(
        "--skip-shortest-path",
        action="store_true",
        help="Skip the ShortestPath rollout and logging for faster development checks.",
    )
    parser.add_argument("--batch-forward", dest="batch_forward", action="store_true", default=True)
    parser.add_argument("--no-batch-forward", dest="batch_forward", action="store_false")
    parser.add_argument("--dqn-hidden-1", type=int, default=None)
    parser.add_argument("--dqn-hidden-2", type=int, default=None)
    parser.add_argument("--amg-hidden-1", type=int, default=None)
    parser.add_argument("--amg-hidden-2", type=int, default=None)
    parser.add_argument("--gat-hidden-1", type=int, default=None)
    parser.add_argument("--gat-hidden-2", type=int, default=None)
    parser.add_argument("--gat-hidden-middle", type=int, default=None)
    parser.add_argument("--regularization", choices=REGULARIZATION_MODES, default=None)
    parser.add_argument("--regularization-coef", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--dqn-regularization", choices=REGULARIZATION_MODES, default=None)
    parser.add_argument("--dqn-regularization-coef", type=float, default=None)
    parser.add_argument("--dqn-weight-decay", type=float, default=None)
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

selected_algorithms = parse_algorithm_list(ARGS.algorithms, default=DEFAULT_ALGORITHMS)
if ARGS.skip_shortest_path:
    selected_algorithms = tuple(algorithm for algorithm in selected_algorithms if algorithm != SHORTEST_PATH)
unsupported_algorithms = tuple(algorithm for algorithm in selected_algorithms if algorithm not in DEFAULT_ALGORITHMS)
if unsupported_algorithms:
    supported = ", ".join(DEFAULT_ALGORITHMS)
    raise ValueError(
        f"Scale training supports only {supported}; unsupported requested algorithms: {unsupported_algorithms}"
    )

GLOBAL_SEED = set_global_seed(ARGS.seed)

results_dir = ARGS.results_dir or f"results/train/scale_{ARGS.scale}x"
TRAIN_CANDIDATE_ORDER_SALT = os.getenv("AMG_TRAIN_CANDIDATE_ORDER_SALT", "train")

num_monte_carlo = int(ARGS.num_monte_carlo)
learning_rate = 0.001
episode_schedule = EpisodeSchedule(
    pre_train=int(ARGS.pre_train),
    anneal=int(ARGS.anneal),
    train=int(ARGS.train),
    test=int(ARGS.test),
    max_step=int(ARGS.max_step),
)
num_episodes = episode_schedule.num_episodes
max_step = episode_schedule.max_step
action_dim = 10
state_dim_dqn_wo_mac = 4 * (action_dim + 1) + 3
gat_wo_mac_state_dim = 4
state_dim_graph_sage = 17
save_every_num = 10
start_epsilon = 1.0
end_epsilon = 0.1
gamma = 1.0
batch_size = 32
tau = 0.001
output_init = ARGS.output_init
output_init_std = float(ARGS.output_init_std)
VERBOSE_STEPS = env_flag("VERBOSE_STEPS", default=False)

ARCHITECTURES = {
    DQN_WO_MAC_RANDOM_ID: architecture_for(DQN_WO_MAC_RANDOM_ID, ARGS.dqn_hidden_1, ARGS.dqn_hidden_2),
    GAT_NO_PE_WO_MAC_RANDOM_ID: architecture_for(
        GAT_NO_PE_WO_MAC_RANDOM_ID,
        ARGS.gat_hidden_1,
        ARGS.gat_hidden_2,
        ARGS.gat_hidden_middle,
    ),
    AMG_RANDOM_ID: architecture_for(AMG_RANDOM_ID, ARGS.amg_hidden_1, ARGS.amg_hidden_2),
}
REGULARIZATION = {
    DQN_WO_MAC_RANDOM_ID: regularization_for(
        DQN_WO_MAC_RANDOM_ID,
        global_regularization=ARGS.regularization,
        global_regularization_coef=ARGS.regularization_coef,
        global_weight_decay=ARGS.weight_decay,
        regularization=ARGS.dqn_regularization,
        regularization_coef=ARGS.dqn_regularization_coef,
        weight_decay=ARGS.dqn_weight_decay,
    ),
    GAT_NO_PE_WO_MAC_RANDOM_ID: regularization_for(
        GAT_NO_PE_WO_MAC_RANDOM_ID,
        global_regularization=ARGS.regularization,
        global_regularization_coef=ARGS.regularization_coef,
        global_weight_decay=ARGS.weight_decay,
        regularization=ARGS.gat_regularization,
        regularization_coef=ARGS.gat_regularization_coef,
        weight_decay=ARGS.gat_weight_decay,
    ),
    AMG_RANDOM_ID: regularization_for(
        AMG_RANDOM_ID,
        global_regularization=ARGS.regularization,
        global_regularization_coef=ARGS.regularization_coef,
        global_weight_decay=ARGS.weight_decay,
        regularization=ARGS.amg_regularization,
        regularization_coef=ARGS.amg_regularization_coef,
        weight_decay=ARGS.amg_weight_decay,
    ),
}

ensure_training_dirs(results_dir)

snapshot_path = ARGS.snapshot_path or default_scaled_snapshot_path(ARGS.scale)
if not os.path.exists(snapshot_path):
    raise FileNotFoundError(
        f"Missing {snapshot_path}. Run: python scripts/generate.py scale --scales {ARGS.scale}"
    )
CACHE_NAMESPACE = os.path.splitext(os.path.basename(snapshot_path))[0]
snapshots = np.load(snapshot_path, allow_pickle=True)
if ARGS.train_split is None:
    train_split = min(1200, len(snapshots) - 1)
else:
    train_split = int(ARGS.train_split)
if train_split <= 0 or train_split >= len(snapshots):
    raise ValueError(f"--train-split must be in (0, {len(snapshots)}), got {train_split}")
train_snapshots, heldout_snapshots = np.split(snapshots, [train_split])
SOURCE_POOL, DESTINATION_POOL = source_destination_pools(
    ARGS.scale,
    pool_size=ARGS.endpoint_pool_size,
    endpoint_mode=ARGS.endpoint_mode,
    corner_block_cells=ARGS.corner_block_cells,
)
print(
    f"[CONFIG] scale={ARGS.scale}x, algorithms={selected_algorithms}, snapshots={snapshot_path}, "
    f"train={len(train_snapshots)}, heldout={len(heldout_snapshots)}, endpoint={ARGS.endpoint_mode}, "
    f"source_pool={len(SOURCE_POOL)}, destination_pool={len(DESTINATION_POOL)}, "
    f"snapshot_sampler=permutation_without_replacement, "
    f"cache_env={ARGS.cache_env}, cache_link_delay={ARGS.cache_link_delay}, "
    f"architectures={ARCHITECTURES}, regularization={REGULARIZATION}, "
    f"output_init={output_init}, output_init_std={output_init_std}, "
    f"g2g_fading={ARGS.g2g_fading}, "
    f"train_candidate_order_salt={TRAIN_CANDIDATE_ORDER_SALT}, "
    f"batch_forward={ARGS.batch_forward}, cache_dir={ARGS.env_cache_dir}, "
    f"parallel_backend={ARGS.parallel_backend}, skip_shortest_path={ARGS.skip_shortest_path}, "
    f"results={results_dir}",
    flush=True,
)


def log_verbose_steps(algorithm, step_index):
    if VERBOSE_STEPS:
        print(f"[STEPS] {algorithm}: {step_index}", flush=True)


def epsilon_for_episode(episode_index):
    return epsilon_for_episode_index(
        episode_index,
        episode_schedule,
        start_epsilon=start_epsilon,
        end_epsilon=end_epsilon,
    )


def create_agent(algorithm):
    return create_public_training_agent(
        algorithm,
        architectures=ARCHITECTURES,
        regularization=REGULARIZATION,
        output_init=output_init,
        output_init_std=output_init_std,
        state_dim_dqn_wo_mac=state_dim_dqn_wo_mac,
        gat_wo_mac_state_dim=gat_wo_mac_state_dim,
        state_dim_graph_sage=state_dim_graph_sage,
        action_dim=action_dim,
        gamma=gamma,
        start_epsilon=start_epsilon,
        end_epsilon=end_epsilon,
        device=device,
        batch_size=batch_size,
        tau=tau,
        learning_rate=learning_rate,
    )


def create_agents():
    return {
        algorithm: create_agent(algorithm)
        for algorithm in selected_algorithms
        if algorithm in LEARNED_ALGORITHMS
    }


def episode_topology_from_env(env):
    return {
        "distance": env.distance,
        "distance2": env.distance2,
        "adjacent": env.adjacent,
        "link_delay": env.link_delay,
    }


def build_env(snapshot, node_types, destination_nodes, snapshot_index, precomputed_topology=None):
    if precomputed_topology is not None:
        return SaginRoutingEnv(
            snapshot,
            action_dim,
            node_types,
            destination_nodes=destination_nodes,
            precomputed_topology=precomputed_topology,
            g2g_fading=ARGS.g2g_fading,
            candidate_order_salt=TRAIN_CANDIDATE_ORDER_SALT,
        )
    if ARGS.cache_env:
        return build_env_with_cache(
            SaginRoutingEnv,
            snapshot,
            action_dim,
            node_types,
            cache_dir=ARGS.env_cache_dir,
            namespace=CACHE_NAMESPACE,
            scale=ARGS.scale,
            snapshot_index=snapshot_index,
            include_link_delay=ARGS.cache_link_delay,
            g2g_fading=ARGS.g2g_fading,
            destination_nodes=destination_nodes,
            candidate_order_salt=TRAIN_CANDIDATE_ORDER_SALT,
        )
    return SaginRoutingEnv(
        snapshot,
        action_dim,
        node_types,
        destination_nodes=destination_nodes,
        g2g_fading=ARGS.g2g_fading,
        candidate_order_salt=TRAIN_CANDIDATE_ORDER_SALT,
    )


def run_algorithm_training_episode(
    *,
    algorithm,
    agents,
    loggers,
    env,
    path,
    source_nodes,
    initial_packet_counts,
    epsilon,
    mc_id,
    episode_index,
):
    should_train = is_training_episode(episode_index, episode_schedule)
    if algorithm == SHORTEST_PATH:
        run_shortest_path_training_episode(
            logger=loggers[algorithm],
            env=env,
            path=path,
            source_nodes=source_nodes,
            initial_packet_counts=initial_packet_counts,
            epsilon=epsilon,
            mc_id=mc_id,
            max_step=max_step,
            log_verbose_steps=log_verbose_steps,
        )
        return
    if algorithm == DQN_WO_MAC_RANDOM_ID:
        run_dqn_training_episode(
            agent=agents[algorithm],
            logger=loggers[algorithm],
            env=env,
            source_nodes=source_nodes,
            initial_packet_counts=initial_packet_counts,
            epsilon=epsilon,
            mc_id=mc_id,
            max_step=max_step,
            action_dim=action_dim,
            state_dim=state_dim_dqn_wo_mac,
            batch_forward=ARGS.batch_forward,
            should_train=should_train,
            log_verbose_steps=log_verbose_steps,
            algorithm=algorithm,
            build_observations=env.build_dqn_wo_mac_random_id_macro_observations,
        )
        return
    if algorithm == GAT_NO_PE_WO_MAC_RANDOM_ID:
        run_graph_training_episode(
            agent=agents[algorithm],
            logger=loggers[algorithm],
            env=env,
            source_nodes=source_nodes,
            initial_packet_counts=initial_packet_counts,
            epsilon=epsilon,
            mc_id=mc_id,
            algorithm=algorithm,
            build_observations=env.build_gat_wo_mac_random_id_macro_observations,
            terminal_observation_shape=(action_dim + 2, gat_wo_mac_state_dim),
            terminal_adjacency_shape=(action_dim + 2, action_dim + 2),
            max_step=max_step,
            action_dim=action_dim,
            batch_size=batch_size,
            batch_forward=ARGS.batch_forward,
            should_train=should_train,
            log_verbose_steps=log_verbose_steps,
        )
        return
    if algorithm == AMG_RANDOM_ID:
        run_graph_training_episode(
            agent=agents[algorithm],
            logger=loggers[algorithm],
            env=env,
            source_nodes=source_nodes,
            initial_packet_counts=initial_packet_counts,
            epsilon=epsilon,
            mc_id=mc_id,
            algorithm=algorithm,
            build_observations=env.build_amg_random_id_macro_observations,
            terminal_observation_shape=(action_dim, state_dim_graph_sage),
            terminal_adjacency_shape=(action_dim, action_dim),
            max_step=max_step,
            action_dim=action_dim,
            batch_size=batch_size,
            batch_forward=ARGS.batch_forward,
            should_train=should_train,
            log_verbose_steps=log_verbose_steps,
        )
        return
    raise ValueError(f"Unsupported scale training algorithm: {algorithm}")


def train_scale_models_impl(k, train_snapshots_arg):
    set_global_seed(GLOBAL_SEED + int(k))
    mc_id = int(k) + 1
    loggers = {
        algorithm: Logger(algorithm, results_dir, save_every_num, max_step)
        for algorithm in selected_algorithms
    }
    agents = create_agents()

    tic = time.time()
    episode_index = 0
    snapshot_order = np.random.permutation(len(train_snapshots_arg))
    snapshot_cursor = 0
    while episode_index < num_episodes:
        if snapshot_cursor >= len(snapshot_order):
            snapshot_order = np.random.permutation(len(train_snapshots_arg))
            snapshot_cursor = 0
        idx = int(snapshot_order[snapshot_cursor])
        snapshot_cursor += 1
        snapshot = train_snapshots_arg[idx]
        node_types = build_node_types(snapshot)
        source_nodes = np.random.choice(SOURCE_POOL, 6, replace=False).astype(np.int32)
        destination_nodes = np.random.choice(DESTINATION_POOL, 6, replace=False).astype(np.int32)
        initial_packet_counts = default_initial_packet_counts()

        path_env = build_env(snapshot, node_types, destination_nodes, idx)
        path = compute_shortest_paths(path_env.link_delay, source_nodes, path_env.destination_nodes)
        if path is None:
            continue
        episode_topology = episode_topology_from_env(path_env)

        epsilon = epsilon_for_episode(episode_index)
        for algorithm in selected_algorithms:
            env = build_env(snapshot, node_types, destination_nodes, idx, precomputed_topology=episode_topology)
            run_algorithm_training_episode(
                algorithm=algorithm,
                agents=agents,
                loggers=loggers,
                env=env,
                path=path,
                source_nodes=source_nodes,
                initial_packet_counts=initial_packet_counts,
                epsilon=epsilon,
                mc_id=mc_id,
                episode_index=episode_index,
            )

        episode_index += 1
        if episode_index % save_every_num == 0:
            print(
                f"Monte Carlo {mc_id}: scale {ARGS.scale}x episode {episode_index}/{num_episodes}, "
                f"elapsed={time.time() - tic:.2f}s",
                flush=True,
            )
            tic = time.time()

    for algorithm, agent in agents.items():
        agent.save(os.path.join(results_dir, "checkpoints", f"{checkpoint_prefix_for(algorithm)}{mc_id:03d}"))
    for logger in loggers.values():
        logger.save_run(mc_id)


def train_scale_model_id(model_id):
    train_scale_models_impl(int(model_id) - 1, train_snapshots)


def summary_algorithms():
    return tuple(selected_algorithms)


if __name__ == "__main__":
    total_models = int(num_monte_carlo)
    parallel_jobs = int(ARGS.parallel_jobs)
    model_ids = build_model_id_range(total_models, ARGS.start_model, ARGS.end_model)
    model_ids, skipped_ids = filter_existing_model_ids(
        results_dir,
        model_ids,
        algorithms=summary_algorithms(),
        checkpoint_prefixes=checkpoint_prefixes_for(summary_algorithms()),
        skip_existing=ARGS.skip_existing,
    )
    if skipped_ids:
        print(f"Skipping completed Monte Carlo model ids: {skipped_ids}", flush=True)
    if not model_ids:
        print("No Monte Carlo jobs selected; refreshing training summaries.", flush=True)
        save_training_summaries(results_dir, algorithms=summary_algorithms())
        raise SystemExit(0)

    run_model_id_jobs(
        model_ids=model_ids,
        total_models=total_models,
        parallel_backend=ARGS.parallel_backend,
        parallel_jobs=parallel_jobs,
        train_serial_model_id=lambda model_id: train_scale_models_impl(model_id - 1, train_snapshots),
        worker_module="amg_routing.training.scale",
        worker_function="train_scale_model_id",
        after_batch=lambda: save_training_summaries(results_dir, algorithms=summary_algorithms()),
    )
