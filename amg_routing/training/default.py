"""Train the public default 1x models with matched episode plans."""

from __future__ import annotations

import os
import json
import time
from dataclasses import asdict
from pathlib import Path

from amg_routing.runtime import apply_runtime_env, env_flag, set_runtime_env_defaults

set_runtime_env_defaults(2, kmp_duplicate_lib_ok=False)
FORCE_CPU = env_flag("FORCE_CPU", default=True)
apply_runtime_env(force_cpu=FORCE_CPU)

import numpy as np
import torch

from amg_routing.algorithms.registry import PUBLIC_MAIN_ALGORITHMS
from amg_routing.env import SaginRoutingEnv
from amg_routing.env_constants import (
    DEFAULT_G2G_FADING as DEFAULT_G2G_FADING_SETTING,
    DEFAULT_NUM_FLOWS,
)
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
from amg_routing.observation_coordinates import (
    DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
    LEGACY_COORDINATE_PROFILE,
    WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE,
    coordinate_profile_metadata,
    normalize_coordinate_profile,
    wide_area_reference_from_metadata,
)
from amg_routing.paper_defaults import PAPER_DEFAULT_TRAIN_DIR
from amg_routing.results import write_json
from amg_routing.seed import set_global_seed
from amg_routing.snapshots import DEFAULT_BASE_SNAPSHOT, build_node_types, compute_shortest_paths
from amg_routing.torch_utils import configure_torch_threads
from amg_routing.training.agents import create_public_training_agent
from amg_routing.training.config import (
    env_float,
    env_int,
    env_str,
    episode_schedule_from_env,
    epsilon_for_episode_index,
    is_training_episode,
    model_id_run_config_from_env,
    optional_env,
)
from amg_routing.training.dqn_episode import run_dqn_training_episode
from amg_routing.training.graph_episode import run_graph_training_episode
from amg_routing.training_metrics import Logger
from amg_routing.training.parallel import normalize_parallel_backend, run_model_id_jobs
from amg_routing.training.plans import (
    iter_episode_plan,
    paired_episode_seed,
    paired_init_seed,
    prepare_reachable_episode_plan,
    prepare_role_based_reachable_episode_plan,
)
from amg_routing.training.shortest_path_episode import run_shortest_path_training_episode
from amg_routing.training.summary import (
    COMPLETION_AWARE_TRAINING_METRICS,
    DEFAULT_TRAINING_METRICS,
    build_model_id_range,
    ensure_training_dirs,
    filter_existing_model_ids,
    save_training_summaries,
)
from amg_routing.traffic import parse_initial_packet_counts
from amg_routing.wide_area_flows import balanced_flow_pools_from_metadata

if FORCE_CPU:
    device = torch.device("cpu")
    configure_torch_threads(1)
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


DEFAULT_ALGORITHMS = PUBLIC_MAIN_ALGORITHMS

GLOBAL_SEED = set_global_seed()
results_dir = os.getenv("AMG_RESULTS_DIR", PAPER_DEFAULT_TRAIN_DIR)
VERBOSE_STEPS = env_flag("VERBOSE_STEPS", default=False)
BATCH_FORWARD = env_flag("BATCH_FORWARD", default=True)
TRAIN_CANDIDATE_ORDER_SALT = os.getenv("AMG_TRAIN_CANDIDATE_ORDER_SALT", "train")
DEFAULT_G2G_FADING = env_flag("AMG_G2G_FADING", default=DEFAULT_G2G_FADING_SETTING)
WIDE_AREA_MODE = env_flag("AMG_WIDE_AREA_MODE", default=False)
MIN_ELEVATION_DEG = optional_env("AMG_MIN_ELEVATION_DEG", float)
ALLOW_ISL = env_flag("AMG_ALLOW_ISL", default=True)
CANDIDATE_MODE = env_str("AMG_CANDIDATE_MODE", "nearest")
GEOMETRY_NORM_SCALE = env_float("AMG_GEOMETRY_NORM_SCALE", 1.0)
OBSERVATION_COORDINATE_PROFILE = normalize_coordinate_profile(
    env_str("AMG_OBSERVATION_COORDINATE_PROFILE", LEGACY_COORDINATE_PROFILE)
)
OBSERVATION_COORDINATE_SCALE_KM = env_float(
    "AMG_OBSERVATION_COORDINATE_SCALE_KM",
    DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
)
OBSERVATION_COORDINATE_REFERENCE_LONGITUDE_DEG = None
OBSERVATION_COORDINATE_REFERENCE_LATITUDE_DEG = None
PARALLEL_BACKEND = normalize_parallel_backend(os.getenv("PARALLEL_BACKEND", "process"))
SKIP_EXISTING = env_flag("SKIP_EXISTING", default=False)

num_monte_carlo = env_int("AMG_NUM_MONTE_CARLO", 100)
learning_rate = 0.001
output_init = env_str("AMG_OUTPUT_INIT", "small")
output_init_std = env_float("AMG_OUTPUT_INIT_STD", 0.01)
episode_schedule = episode_schedule_from_env()
pre_train = episode_schedule.pre_train
anneal = episode_schedule.anneal
train = episode_schedule.train
test = episode_schedule.test
num_episodes = episode_schedule.num_episodes
max_step = episode_schedule.max_step
action_dim = 10
state_dim_dqn_wo_mac = 4 * (action_dim + 1) + 3
state_dim_graph_sage = 17
gat_wo_mac_state_dim = 4
training_initial_packet_counts = parse_initial_packet_counts(
    os.getenv("AMG_INITIAL_PACKET_COUNTS"),
    DEFAULT_NUM_FLOWS,
)
save_every_num = 10
start_epsilon = 1.0
end_epsilon = 0.1
gamma = 1.0
batch_size = 32
tau = 0.001
TRAINING_METRICS = (
    DEFAULT_TRAINING_METRICS + COMPLETION_AWARE_TRAINING_METRICS
    if WIDE_AREA_MODE
    else DEFAULT_TRAINING_METRICS
)
ensure_training_dirs(results_dir, metrics=TRAINING_METRICS)

selected_algorithms = parse_algorithm_list(os.getenv("ALGORITHMS"), default=DEFAULT_ALGORITHMS)
unsupported_algorithms = [algorithm for algorithm in selected_algorithms if algorithm not in DEFAULT_ALGORITHMS]
if unsupported_algorithms:
    raise ValueError(
        "training.default only implements public main algorithms: "
        + ", ".join(DEFAULT_ALGORITHMS)
        + f". Unsupported: {', '.join(unsupported_algorithms)}"
    )


def first_config_value(*values):
    for value in values:
        if value is not None:
            return value
    return None


global_regularization = optional_env("REGULARIZATION") or optional_env("AMG_REGULARIZATION")
global_regularization_coef = optional_env("REGULARIZATION_COEF", float)
if global_regularization_coef is None:
    global_regularization_coef = optional_env("AMG_REGULARIZATION_COEF", float)
global_weight_decay = optional_env("WEIGHT_DECAY", float)
if global_weight_decay is None:
    global_weight_decay = optional_env("AMG_WEIGHT_DECAY", float)

ARCHITECTURES = {
    DQN_WO_MAC_RANDOM_ID: architecture_for(
        DQN_WO_MAC_RANDOM_ID,
        first_config_value(optional_env("DQN_WO_MAC_RANDOM_ID_HIDDEN_1", int), optional_env("DQN_HIDDEN_1", int)),
        first_config_value(optional_env("DQN_WO_MAC_RANDOM_ID_HIDDEN_2", int), optional_env("DQN_HIDDEN_2", int)),
    ),
    GAT_NO_PE_WO_MAC_RANDOM_ID: architecture_for(
        GAT_NO_PE_WO_MAC_RANDOM_ID,
        first_config_value(optional_env("GAT_WO_MAC_RANDOM_ID_HIDDEN_1", int), optional_env("GAT_HIDDEN_1", int)),
        first_config_value(optional_env("GAT_WO_MAC_RANDOM_ID_HIDDEN_2", int), optional_env("GAT_HIDDEN_2", int)),
        first_config_value(optional_env("GAT_WO_MAC_RANDOM_ID_HIDDEN_MIDDLE", int), optional_env("GAT_HIDDEN_MIDDLE", int)),
    ),
    AMG_RANDOM_ID: architecture_for(
        AMG_RANDOM_ID,
        first_config_value(optional_env("AMG_RANDOM_ID_HIDDEN_1", int), optional_env("AMG_HIDDEN_1", int)),
        first_config_value(optional_env("AMG_RANDOM_ID_HIDDEN_2", int), optional_env("AMG_HIDDEN_2", int)),
    ),
}

REGULARIZATION = {
    DQN_WO_MAC_RANDOM_ID: regularization_for(
        DQN_WO_MAC_RANDOM_ID,
        global_regularization=global_regularization,
        global_regularization_coef=global_regularization_coef,
        global_weight_decay=global_weight_decay,
        regularization=first_config_value(optional_env("DQN_WO_MAC_RANDOM_ID_REGULARIZATION"), optional_env("DQN_REGULARIZATION")),
        regularization_coef=first_config_value(
            optional_env("DQN_WO_MAC_RANDOM_ID_REGULARIZATION_COEF", float),
            optional_env("DQN_REGULARIZATION_COEF", float),
        ),
        weight_decay=first_config_value(optional_env("DQN_WO_MAC_RANDOM_ID_WEIGHT_DECAY", float), optional_env("DQN_WEIGHT_DECAY", float)),
    ),
    GAT_NO_PE_WO_MAC_RANDOM_ID: regularization_for(
        GAT_NO_PE_WO_MAC_RANDOM_ID,
        global_regularization=global_regularization,
        global_regularization_coef=global_regularization_coef,
        global_weight_decay=global_weight_decay,
        regularization=first_config_value(optional_env("GAT_WO_MAC_RANDOM_ID_REGULARIZATION"), optional_env("GAT_REGULARIZATION")),
        regularization_coef=first_config_value(
            optional_env("GAT_WO_MAC_RANDOM_ID_REGULARIZATION_COEF", float),
            optional_env("GAT_REGULARIZATION_COEF", float),
        ),
        weight_decay=first_config_value(optional_env("GAT_WO_MAC_RANDOM_ID_WEIGHT_DECAY", float), optional_env("GAT_WEIGHT_DECAY", float)),
    ),
    AMG_RANDOM_ID: regularization_for(
        AMG_RANDOM_ID,
        global_regularization=global_regularization,
        global_regularization_coef=global_regularization_coef,
        global_weight_decay=global_weight_decay,
        regularization=first_config_value(optional_env("AMG_RANDOM_ID_REGULARIZATION"), optional_env("AMG_MODEL_REGULARIZATION")),
        regularization_coef=first_config_value(
            optional_env("AMG_RANDOM_ID_REGULARIZATION_COEF", float),
            optional_env("AMG_MODEL_REGULARIZATION_COEF", float),
        ),
        weight_decay=first_config_value(optional_env("AMG_RANDOM_ID_WEIGHT_DECAY", float), optional_env("AMG_MODEL_WEIGHT_DECAY", float)),
    ),
}

snapshot_path = env_str("AMG_SNAPSHOT_PATH", DEFAULT_BASE_SNAPSHOT)
if not os.path.exists(snapshot_path):
    raise FileNotFoundError(
        f"Missing {snapshot_path}. Run: python scripts/generate.py default --num-snapshots 5001"
    )
snapshots = np.load(snapshot_path, allow_pickle=True)
train_split = env_int("AMG_TRAIN_SPLIT", 4000)
train_snapshots, _ = np.split(snapshots, [train_split])
snapshot_metadata = {}
flow_pools = None
flow_pools_by_episode_parity = None
balanced_flow = WIDE_AREA_MODE and env_flag("AMG_BALANCED_FLOW", default=False)
if WIDE_AREA_MODE:
    metadata_path = Path(snapshot_path).with_suffix(".json")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing wide-area snapshot metadata: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as stream:
        snapshot_metadata = json.load(stream)
    if (
        OBSERVATION_COORDINATE_PROFILE
        == WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE
    ):
        (
            OBSERVATION_COORDINATE_REFERENCE_LONGITUDE_DEG,
            OBSERVATION_COORDINATE_REFERENCE_LATITUDE_DEG,
        ) = wide_area_reference_from_metadata(snapshot_metadata)
    flow_pools = snapshot_metadata.get("flow_pools")
    if not isinstance(flow_pools, list) or len(flow_pools) != DEFAULT_NUM_FLOWS:
        raise ValueError(
            f"Wide-area metadata must define {DEFAULT_NUM_FLOWS} role-specific flow pools"
        )
    if balanced_flow:
        flow_pools_by_episode_parity = balanced_flow_pools_from_metadata(
            snapshot_metadata
        )
        # The fixed list remains the schema-compatible flow-count reference.
        flow_pools = list(flow_pools_by_episode_parity["odd"])
elif (
    OBSERVATION_COORDINATE_PROFILE
    != LEGACY_COORDINATE_PROFILE
):
    raise ValueError(
        "wide_area_common_enu is restricted to explicit wide-area runs"
    )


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


def log_verbose_steps(algorithm, step_index):
    if VERBOSE_STEPS:
        print(f"[STEPS] {algorithm}: {step_index}", flush=True)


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


def make_env(snapshot, node_types, destination_nodes):
    return SaginRoutingEnv(
        snapshot,
        action_dim,
        list(node_types),
        destination_nodes=destination_nodes,
        geometry_norm_scale=GEOMETRY_NORM_SCALE,
        g2g_fading=DEFAULT_G2G_FADING,
        min_elevation_deg=MIN_ELEVATION_DEG,
        allow_isl=ALLOW_ISL,
        candidate_mode=CANDIDATE_MODE,
        candidate_order_salt=TRAIN_CANDIDATE_ORDER_SALT,
        observation_coordinate_profile=OBSERVATION_COORDINATE_PROFILE,
        observation_coordinate_reference_longitude_deg=(
            OBSERVATION_COORDINATE_REFERENCE_LONGITUDE_DEG
        ),
        observation_coordinate_reference_latitude_deg=(
            OBSERVATION_COORDINATE_REFERENCE_LATITUDE_DEG
        ),
        observation_coordinate_scale_km=OBSERVATION_COORDINATE_SCALE_KM,
    )


def run_shortest_path_episode(logger, env, path, source_nodes, initial_packet_counts, epsilon, mc_id):
    run_shortest_path_training_episode(
        logger=logger,
        env=env,
        path=path,
        source_nodes=source_nodes,
        initial_packet_counts=initial_packet_counts,
        epsilon=epsilon,
        mc_id=mc_id,
        max_step=max_step,
        log_verbose_steps=log_verbose_steps,
    )


def run_public_algorithm(agent, logger, env, source_nodes, initial_packet_counts, epsilon, mc_id, episode_index, algorithm):
    should_train = is_training_episode(episode_index, episode_schedule)
    if algorithm == DQN_WO_MAC_RANDOM_ID:
        run_dqn_training_episode(
            agent=agent,
            logger=logger,
            env=env,
            source_nodes=source_nodes,
            initial_packet_counts=initial_packet_counts,
            epsilon=epsilon,
            mc_id=mc_id,
            max_step=max_step,
            action_dim=action_dim,
            state_dim=state_dim_dqn_wo_mac,
            batch_forward=BATCH_FORWARD,
            should_train=should_train,
            log_verbose_steps=log_verbose_steps,
            algorithm=algorithm,
            build_observations=env.build_dqn_wo_mac_random_id_macro_observations,
        )
        return
    if algorithm == AMG_RANDOM_ID:
        run_graph_training_episode(
            agent=agent,
            logger=logger,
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
            batch_forward=BATCH_FORWARD,
            should_train=should_train,
            log_verbose_steps=log_verbose_steps,
        )
        return
    if algorithm == GAT_NO_PE_WO_MAC_RANDOM_ID:
        run_graph_training_episode(
            agent=agent,
            logger=logger,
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
            batch_forward=BATCH_FORWARD,
            should_train=should_train,
            log_verbose_steps=log_verbose_steps,
        )
        return
    raise ValueError(algorithm)


def train_default_models(mc_index, train_snapshots_arg):
    mc_id = int(mc_index) + 1
    if WIDE_AREA_MODE:
        snapshot_indices, source_nodes_plan, destination_nodes_plan, initial_packet_counts = (
            prepare_role_based_reachable_episode_plan(
                results_dir,
                mc_id,
                train_snapshots_arg,
                flow_pools=flow_pools,
                flow_pools_by_episode_parity=flow_pools_by_episode_parity,
                make_env=make_env,
                global_seed=GLOBAL_SEED,
                mc_index=mc_index,
                num_episodes=num_episodes,
                initial_packet_counts=training_initial_packet_counts,
            )
        )
    else:
        snapshot_indices, source_nodes_plan, destination_nodes_plan, initial_packet_counts = prepare_reachable_episode_plan(
            results_dir,
            mc_id,
            train_snapshots_arg,
            global_seed=GLOBAL_SEED,
            mc_index=mc_index,
            num_episodes=num_episodes,
            action_dim=action_dim,
            g2g_fading=DEFAULT_G2G_FADING,
            initial_packet_counts=training_initial_packet_counts,
        )

    loggers = {
        algorithm: Logger(
            algorithm,
            results_dir,
            save_every_num,
            max_step,
            save_completion_metrics=WIDE_AREA_MODE,
        )
        for algorithm in selected_algorithms
    }
    agents = {}
    for algorithm in selected_algorithms:
        if algorithm == SHORTEST_PATH:
            continue
        set_global_seed(init_seed(mc_index))
        agents[algorithm] = create_agent(algorithm)

    tic = time.time()
    for episode_index, snapshot_idx, source_nodes, destination_nodes, epsilon in iter_episode_plan(
        snapshot_indices,
        source_nodes_plan,
        destination_nodes_plan,
        epsilon_for_episode,
    ):
        snapshot = train_snapshots_arg[snapshot_idx]
        node_types = build_node_types(snapshot)

        if SHORTEST_PATH in selected_algorithms:
            set_global_seed(episode_seed(mc_index, episode_index))
            env = make_env(snapshot, node_types, destination_nodes)
            path = compute_shortest_paths(env.link_delay, source_nodes, env.destination_nodes)
            if path is None:
                raise RuntimeError("Episode plan contains an unreachable shortest-path episode")
            run_shortest_path_episode(loggers[SHORTEST_PATH], env, path, source_nodes, initial_packet_counts, epsilon, mc_id)

        for algorithm in selected_algorithms:
            if algorithm == SHORTEST_PATH:
                continue
            set_global_seed(episode_seed(mc_index, episode_index))
            env = make_env(snapshot, node_types, destination_nodes)
            run_public_algorithm(
                agents[algorithm],
                loggers[algorithm],
                env,
                source_nodes,
                initial_packet_counts,
                epsilon,
                mc_id,
                episode_index,
                algorithm,
            )

        if (episode_index + 1) % save_every_num == 0:
            print(
                f"Monte Carlo {mc_id}: default episode {episode_index + 1}/{num_episodes}, "
                f"elapsed={time.time() - tic:.2f}s",
                flush=True,
            )
            tic = time.time()
    for algorithm, agent in agents.items():
        agent.save(os.path.join(results_dir, "checkpoints", f"{checkpoint_prefix_for(algorithm)}{mc_id:03d}"))
    for logger in loggers.values():
        logger.save_run(mc_id)


def train_default_model_id(model_id):
    train_default_models(int(model_id) - 1, train_snapshots)


def write_config():
    coordinate_metadata = coordinate_profile_metadata(
        OBSERVATION_COORDINATE_PROFILE,
        reference_longitude_deg=(
            OBSERVATION_COORDINATE_REFERENCE_LONGITUDE_DEG
        ),
        reference_latitude_deg=(
            OBSERVATION_COORDINATE_REFERENCE_LATITUDE_DEG
        ),
        scale_km=OBSERVATION_COORDINATE_SCALE_KM,
    )
    config = {
        "experiment": "wide_area" if WIDE_AREA_MODE else "default",
        "protocol": "paired_episode_plan_shared_episode_rng",
        "snapshot_path": snapshot_path,
        "train_split": train_split,
        "num_monte_carlo": num_monte_carlo,
        "pre_train": pre_train,
        "anneal": anneal,
        "train": train,
        "test": test,
        "num_episodes": num_episodes,
        "max_step": max_step,
        "initial_packet_counts": [int(x) for x in training_initial_packet_counts],
        "batch_forward": BATCH_FORWARD,
        "g2g_fading": DEFAULT_G2G_FADING,
        "wide_area_mode": WIDE_AREA_MODE,
        "min_elevation_deg": MIN_ELEVATION_DEG,
        "allow_isl": ALLOW_ISL,
        "candidate_mode": CANDIDATE_MODE,
        "geometry_norm_scale": GEOMETRY_NORM_SCALE,
        "flow_pools": flow_pools,
        "balanced_flow": balanced_flow,
        "flow_pools_by_episode_parity": flow_pools_by_episode_parity,
        "train_candidate_order_salt": TRAIN_CANDIDATE_ORDER_SALT,
        "eval_candidate_order_salt": "eval",
        "parallel_backend": PARALLEL_BACKEND,
        "force_cpu": FORCE_CPU,
        "seed": GLOBAL_SEED,
        "algorithms": list(selected_algorithms),
        "architectures": {algorithm: asdict(ARCHITECTURES[algorithm]) for algorithm in ARCHITECTURES},
        "regularization": {algorithm: asdict(REGULARIZATION[algorithm]) for algorithm in REGULARIZATION},
        "output_init": output_init,
        "output_init_std": output_init_std,
        **coordinate_metadata,
    }
    write_json(Path(results_dir) / "config.json", config)


if __name__ == "__main__":
    run_config = model_id_run_config_from_env(default_total_models=num_monte_carlo)
    write_config()
    print(
        f"[CONFIG] {'wide_area' if WIDE_AREA_MODE else 'default_1x'} public protocol, "
        f"snapshots={snapshot_path}, train={len(train_snapshots)}, "
        f"episodes={num_episodes}, algorithms={selected_algorithms}, "
        f"architectures={ARCHITECTURES}, regularization={REGULARIZATION}, "
        f"output_init={output_init}, output_init_std={output_init_std}, "
        f"initial_packet_counts={training_initial_packet_counts.tolist()}, "
        f"balanced_flow={balanced_flow}, "
        f"g2g_fading={DEFAULT_G2G_FADING}, "
        f"min_elevation_deg={MIN_ELEVATION_DEG}, allow_isl={ALLOW_ISL}, "
        f"candidate_mode={CANDIDATE_MODE}, geometry_norm_scale={GEOMETRY_NORM_SCALE}, "
        f"observation_coordinate_profile={OBSERVATION_COORDINATE_PROFILE}, "
        f"parallel_backend={PARALLEL_BACKEND}, batch_forward={BATCH_FORWARD}, results={results_dir}",
        flush=True,
    )
    model_ids = build_model_id_range(
        run_config.total_models,
        start_model=run_config.start_model,
        end_model=run_config.end_model,
    )
    model_ids, skipped_ids = filter_existing_model_ids(
        results_dir,
        model_ids,
        algorithms=selected_algorithms,
        checkpoint_prefixes=checkpoint_prefixes_for(selected_algorithms),
        skip_existing=SKIP_EXISTING,
    )
    if skipped_ids:
        print(f"Skipping completed Monte Carlo model ids: {skipped_ids}", flush=True)
    if not model_ids:
        print("No Monte Carlo jobs selected; refreshing training summaries.", flush=True)
        save_training_summaries(
            results_dir,
            algorithms=selected_algorithms,
            metrics=TRAINING_METRICS,
        )
        raise SystemExit(0)

    run_model_id_jobs(
        model_ids=model_ids,
        total_models=run_config.total_models,
        parallel_backend=PARALLEL_BACKEND,
        parallel_jobs=run_config.parallel_jobs,
        train_serial_model_id=lambda model_id: train_default_models(model_id - 1, train_snapshots),
        worker_module="amg_routing.training.default",
        worker_function="train_default_model_id",
        after_batch=lambda: save_training_summaries(
            results_dir,
            algorithms=selected_algorithms,
            metrics=TRAINING_METRICS,
        ),
    )
