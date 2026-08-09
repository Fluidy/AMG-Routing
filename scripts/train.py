"""Train AMG-Routing models for paper experiments."""

from __future__ import annotations

import argparse

try:
    from _bootstrap import ensure_amg_routing_importable
except ModuleNotFoundError:
    def ensure_amg_routing_importable() -> None:
        return None

ensure_amg_routing_importable()

from amg_routing.algorithms.ablations import DEFAULT_SYNC_ABLATION_SLOT_MS, PUBLIC_ABLATION_VARIANTS
from amg_routing.cli_utils import (
    DEFAULT_RESULTS_ROOT,
    normalize_main_file_path,
    option_value,
    print_plot_command,
    run_module,
    run_module_with_defaults,
)
from amg_routing.env_constants import DEFAULT_G2G_FADING
from amg_routing.generation.wide_area_snapshots import DEFAULT_WIDE_AREA_SNAPSHOT
from amg_routing.initialization import OUTPUT_INIT_MODES
from amg_routing.model_config import (
    DEFAULT_ARCHITECTURES,
    DEFAULT_REGULARIZATION,
    DEFAULT_TRAINING_ALGORITHMS,
)
from amg_routing.names import AMG_RANDOM_ID, DQN_WO_MAC_RANDOM_ID, GAT_NO_PE_WO_MAC_RANDOM_ID
from amg_routing.observation_coordinates import (
    DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
    LEGACY_COORDINATE_PROFILE,
    OBSERVATION_COORDINATE_PROFILES,
)
from amg_routing.parallel_defaults import DEFAULT_PARALLELISM
from amg_routing.paper_defaults import ABLATION_TRAIN_DIR, PAPER_DEFAULT_TRAIN_DIR, scale_train_dir
from amg_routing.regularization import REGULARIZATION_MODES
from amg_routing.snapshots import DEFAULT_BASE_SNAPSHOT


DEFAULT_ALGORITHMS = DEFAULT_TRAINING_ALGORITHMS
DQN_TRAINING_ALGORITHM = DQN_WO_MAC_RANDOM_ID
AMG_TRAINING_ALGORITHM = AMG_RANDOM_ID
GAT_TRAINING_ALGORITHM = GAT_NO_PE_WO_MAC_RANDOM_ID


def add_batch_forward_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--batch-forward", dest="batch_forward", action="store_true", default=True)
    parser.add_argument("--no-batch-forward", dest="batch_forward", action="store_false")


def add_g2g_fading_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--g2g-fading",
        action="store_true",
        help="Enable random ground-to-ground NLOS fading during training. This is the default.",
    )
    parser.add_argument(
        "--no-g2g-fading",
        action="store_true",
        help="Disable fading and use deterministic ground-to-ground links.",
    )


def add_regularization_args(
    parser: argparse.ArgumentParser,
    *,
    include_dqn: bool = True,
    include_amg: bool = True,
    include_gat: bool = True,
) -> None:
    parser.add_argument("--regularization", choices=REGULARIZATION_MODES, default=None,
                        help="Global regularization override for all neural models.")
    parser.add_argument("--regularization-coef", type=float, default=None,
                        help="Global explicit regularization coefficient override.")
    parser.add_argument("--weight-decay", type=float, default=None,
                        help="Global Adam weight decay override.")
    algorithms = []
    if include_dqn:
        algorithms.append(("dqn", DQN_TRAINING_ALGORITHM))
    if include_amg:
        algorithms.append(("amg", AMG_TRAINING_ALGORITHM))
    if include_gat:
        algorithms.append(("gat", GAT_TRAINING_ALGORITHM))
    for prefix, algorithm in algorithms:
        defaults = DEFAULT_REGULARIZATION[algorithm]
        label = "GAT baselines" if prefix == "gat" else algorithm
        parser.add_argument(f"--{prefix}-regularization", choices=REGULARIZATION_MODES, default=None,
                            help=f"{label} regularization mode. Default: {defaults.regularization}.")
        parser.add_argument(f"--{prefix}-regularization-coef", type=float, default=None,
                            help=f"{label} explicit regularization coefficient. Default: {defaults.regularization_coef}.")
        parser.add_argument(f"--{prefix}-weight-decay", type=float, default=None,
                            help=f"{label} Adam weight decay. Default: {defaults.weight_decay}.")


def add_architecture_args(
    parser: argparse.ArgumentParser,
    *,
    include_dqn: bool = True,
    include_amg: bool = True,
    include_gat: bool = True,
) -> None:
    algorithms = []
    if include_dqn:
        algorithms.append(("dqn", DQN_TRAINING_ALGORITHM))
    if include_amg:
        algorithms.append(("amg", AMG_TRAINING_ALGORITHM))
    if include_gat:
        algorithms.append(("gat", GAT_TRAINING_ALGORITHM))
    for prefix, algorithm in algorithms:
        defaults = DEFAULT_ARCHITECTURES[algorithm]
        label = "GAT baselines" if prefix == "gat" else algorithm
        parser.add_argument(f"--{prefix}-hidden-1", type=int, default=None,
                            help=f"{label} first hidden dimension. Default: {defaults.hidden_1}.")
        parser.add_argument(f"--{prefix}-hidden-2", type=int, default=None,
                            help=f"{label} second hidden/output-embedding dimension. Default: {defaults.hidden_2}.")
        if prefix == "gat":
            parser.add_argument("--gat-hidden-middle", type=int, default=None,
                                help="Optional extra GAT hidden layer before gat-hidden-2.")


def add_output_init_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-init", choices=OUTPUT_INIT_MODES, default="small")
    parser.add_argument("--output-init-std", type=float, default=0.01)


def add_resume_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--start-model", type=int, default=1, help="First 1-based Monte Carlo model id to run.")
    parser.add_argument("--end-model", type=int, default=None, help="Last 1-based Monte Carlo model id to run.")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip model ids whose checkpoints and training metrics already exist.")


def append_resume_args(module_args: list[str], args: argparse.Namespace) -> None:
    module_args.extend(["--start-model", str(args.start_model)])
    if args.end_model is not None:
        module_args.extend(["--end-model", str(args.end_model)])
    if args.skip_existing:
        module_args.append("--skip-existing")


def append_regularization_args(module_args: list[str], args: argparse.Namespace) -> None:
    for name in (
        "regularization",
        "regularization_coef",
        "weight_decay",
        "dqn_regularization",
        "dqn_regularization_coef",
        "dqn_weight_decay",
        "amg_regularization",
        "amg_regularization_coef",
        "amg_weight_decay",
        "gat_regularization",
        "gat_regularization_coef",
        "gat_weight_decay",
    ):
        value = getattr(args, name, None)
        if value is not None:
            module_args.extend([f"--{name.replace('_', '-')}", str(value)])


def append_architecture_args(module_args: list[str], args: argparse.Namespace) -> None:
    for name in (
        "dqn_hidden_1",
        "dqn_hidden_2",
        "amg_hidden_1",
        "amg_hidden_2",
        "gat_hidden_1",
        "gat_hidden_2",
        "gat_hidden_middle",
    ):
        value = getattr(args, name, None)
        if value is not None:
            module_args.extend([f"--{name.replace('_', '-')}", str(value)])


def append_output_init_args(module_args: list[str], args: argparse.Namespace) -> None:
    module_args.extend(
        [
            "--output-init",
            args.output_init,
            "--output-init-std",
            str(args.output_init_std),
        ]
    )


def append_g2g_fading_args(module_args: list[str], args: argparse.Namespace) -> None:
    if args.no_g2g_fading:
        module_args.append("--no-g2g-fading")
    elif args.g2g_fading:
        module_args.append("--g2g-fading")


def append_model_training_args(module_args: list[str], args: argparse.Namespace) -> None:
    append_resume_args(module_args, args)
    append_architecture_args(module_args, args)
    append_regularization_args(module_args, args)
    append_output_init_args(module_args, args)
    append_g2g_fading_args(module_args, args)


def put_if_not_none(env: dict, name: str, value) -> None:
    if value is not None:
        env[name] = value


def g2g_fading_enabled(args: argparse.Namespace) -> bool:
    return (bool(args.g2g_fading) or bool(DEFAULT_G2G_FADING)) and not bool(args.no_g2g_fading)


def common_training_env(args: argparse.Namespace) -> dict:
    return {
        "FORCE_CPU": "1",
        "AMG_RESULTS_DIR": args.results_dir,
        "AMG_SNAPSHOT_PATH": args.snapshot_path,
        "AMG_TRAIN_SPLIT": args.train_split,
        "AMG_NUM_MONTE_CARLO": args.num_monte_carlo,
        "AMG_PRE_TRAIN": args.pre_train,
        "AMG_ANNEAL": args.anneal,
        "AMG_TRAIN": args.train,
        "AMG_TEST": args.test,
        "AMG_MAX_STEP": args.max_step,
        "PARALLEL_JOBS": args.parallel_jobs,
        "PARALLEL_BACKEND": args.parallel_backend,
        "START_MODEL": args.start_model,
        "END_MODEL": "" if args.end_model is None else args.end_model,
        "SKIP_EXISTING": "1" if args.skip_existing else "0",
        "BATCH_FORWARD": "1" if args.batch_forward else "0",
        "AMG_G2G_FADING": "1" if g2g_fading_enabled(args) else "0",
        "AMG_OUTPUT_INIT_STD": args.output_init_std,
        "AMG_SEED": args.seed,
        "AMG_OBSERVATION_COORDINATE_PROFILE": getattr(
            args,
            "observation_coordinate_profile",
            LEGACY_COORDINATE_PROFILE,
        ),
        "AMG_OBSERVATION_COORDINATE_SCALE_KM": getattr(
            args,
            "observation_coordinate_scale_km",
            DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
        ),
    }


def default_training_env(args: argparse.Namespace) -> dict:
    env = common_training_env(args)
    env["AMG_OUTPUT_INIT"] = args.output_init
    env["ALGORITHMS"] = " ".join(args.algorithms or DEFAULT_ALGORITHMS)
    put_if_not_none(env, "AMG_INITIAL_PACKET_COUNTS", args.initial_packet_counts)
    if bool(getattr(args, "balanced_flow", False)):
        env["AMG_BALANCED_FLOW"] = "1"
    for env_name, value in (
        ("REGULARIZATION", args.regularization),
        ("REGULARIZATION_COEF", args.regularization_coef),
        ("WEIGHT_DECAY", args.weight_decay),
        ("DQN_REGULARIZATION", args.dqn_regularization),
        ("DQN_REGULARIZATION_COEF", args.dqn_regularization_coef),
        ("DQN_WEIGHT_DECAY", args.dqn_weight_decay),
        ("AMG_MODEL_REGULARIZATION", args.amg_regularization),
        ("AMG_MODEL_REGULARIZATION_COEF", args.amg_regularization_coef),
        ("AMG_MODEL_WEIGHT_DECAY", args.amg_weight_decay),
        ("GAT_REGULARIZATION", args.gat_regularization),
        ("GAT_REGULARIZATION_COEF", args.gat_regularization_coef),
        ("GAT_WEIGHT_DECAY", args.gat_weight_decay),
        ("DQN_HIDDEN_1", args.dqn_hidden_1),
        ("DQN_HIDDEN_2", args.dqn_hidden_2),
        ("AMG_HIDDEN_1", args.amg_hidden_1),
        ("AMG_HIDDEN_2", args.amg_hidden_2),
        ("GAT_HIDDEN_1", args.gat_hidden_1),
        ("GAT_HIDDEN_2", args.gat_hidden_2),
        ("GAT_HIDDEN_MIDDLE", args.gat_hidden_middle),
    ):
        put_if_not_none(env, env_name, value)
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_default = sub.add_parser(
        "default",
        help="Train the official default 1x models on matched episode plans.",
    )
    p_default.add_argument("--results-dir", default=PAPER_DEFAULT_TRAIN_DIR)
    p_default.add_argument("--snapshot-path", default=DEFAULT_BASE_SNAPSHOT)
    p_default.add_argument("--train-split", type=int, default=4000)
    p_default.add_argument("--num-monte-carlo", type=int, default=50)
    p_default.add_argument("--pre-train", type=int, default=50)
    p_default.add_argument("--anneal", type=int, default=200)
    p_default.add_argument("--train", type=int, default=600)
    p_default.add_argument("--test", type=int, default=50)
    p_default.add_argument("--max-step", type=int, default=300)
    p_default.add_argument("--parallel-jobs", type=int, default=DEFAULT_PARALLELISM)
    p_default.add_argument(
        "--parallel-backend",
        choices=("serial", "process"),
        default="process",
        help="Parallel backend for default training.",
    )
    p_default.add_argument("--seed", type=int, default=1)
    p_default.add_argument(
        "--initial-packet-counts",
        default=None,
        help="Comma/space separated deterministic initial packet counts for default training flows.",
    )
    p_default.add_argument("--algorithms", nargs="*", default=None,
                           help=f"Algorithms to train. Default: {' '.join(DEFAULT_ALGORITHMS)}.")
    add_resume_args(p_default)
    add_batch_forward_args(p_default)
    add_g2g_fading_args(p_default)
    add_architecture_args(p_default)
    add_regularization_args(p_default)
    add_output_init_args(p_default)

    p_wide = sub.add_parser(
        "wide-area",
        help="Train the public models on the three-domain wide-area bent-pipe scenario.",
    )
    p_wide.add_argument("--results-dir", default=f"{DEFAULT_RESULTS_ROOT}/train/wide_area_600km")
    p_wide.add_argument("--snapshot-path", default=DEFAULT_WIDE_AREA_SNAPSHOT)
    p_wide.add_argument("--train-split", type=int, default=4000)
    p_wide.add_argument("--num-monte-carlo", type=int, default=3)
    p_wide.add_argument("--pre-train", type=int, default=50)
    p_wide.add_argument("--anneal", type=int, default=200)
    p_wide.add_argument("--train", type=int, default=600)
    p_wide.add_argument("--test", type=int, default=50)
    p_wide.add_argument("--max-step", type=int, default=300)
    p_wide.add_argument("--parallel-jobs", type=int, default=DEFAULT_PARALLELISM)
    p_wide.add_argument(
        "--parallel-backend",
        choices=("serial", "process"),
        default="process",
        help="Parallel backend for wide-area training.",
    )
    p_wide.add_argument("--seed", type=int, default=1)
    p_wide.add_argument("--min-elevation-deg", type=float, default=5.0)
    p_wide.add_argument("--geometry-norm-scale", type=float, default=67.0)
    p_wide.add_argument(
        "--observation-coordinate-profile",
        choices=OBSERVATION_COORDINATE_PROFILES,
        default=LEGACY_COORDINATE_PROFILE,
        help=(
            "Observation-only coordinate normalization. Existing runs remain "
            "legacy unless wide_area_common_enu is explicitly selected."
        ),
    )
    p_wide.add_argument(
        "--observation-coordinate-scale-km",
        type=float,
        default=DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
    )
    p_wide.add_argument(
        "--initial-packet-counts",
        default=None,
        help="Comma/space separated deterministic initial packet counts for the six flows.",
    )
    p_wide.add_argument(
        "--balanced-flow",
        action="store_true",
        help=(
            "Alternate the six balanced domain-pair roles by one-based episode "
            "parity while preserving the snapshot/TLE protocol."
        ),
    )
    p_wide.add_argument(
        "--algorithms",
        nargs="*",
        default=None,
        help=f"Algorithms to train. Default: {' '.join(DEFAULT_ALGORITHMS)}.",
    )
    add_resume_args(p_wide)
    add_batch_forward_args(p_wide)
    add_g2g_fading_args(p_wide)
    add_architecture_args(p_wide)
    add_regularization_args(p_wide)
    add_output_init_args(p_wide)

    p_ablation = sub.add_parser("ablation", help="Train 1x AMG ablation model(s).")
    p_ablation.add_argument("--variants", nargs="+", choices=PUBLIC_ABLATION_VARIANTS, default=None,
                            help="Ablation variants to train on a shared paired episode plan.")
    p_ablation.add_argument(
        "--parallel-backend",
        choices=("serial", "process"),
        default="process",
        help="Parallel backend for ablation training.",
    )
    p_ablation.add_argument("--parallel-jobs", type=int, default=DEFAULT_PARALLELISM)
    p_ablation.add_argument("--seed", type=int, default=1)
    p_ablation.add_argument(
        "--sync-slot-ms",
        type=float,
        default=0.0,
        help=f"For sync ablations, 0 means use the default {DEFAULT_SYNC_ABLATION_SLOT_MS:g} ms slot.",
    )
    add_resume_args(p_ablation)
    add_batch_forward_args(p_ablation)
    add_g2g_fading_args(p_ablation)
    add_architecture_args(p_ablation, include_dqn=False, include_gat=True)
    add_regularization_args(p_ablation, include_dqn=False, include_gat=True)
    add_output_init_args(p_ablation)

    p_scale = sub.add_parser("scale", help="Train a matched-scale model.")
    p_scale.add_argument("--scale", type=int, choices=[2, 3, 4, 5], required=True)
    p_scale.add_argument("--algorithms", nargs="*", default=None,
                         help=f"Algorithms to train. Default: {' '.join(DEFAULT_ALGORITHMS)}.")
    p_scale.add_argument("--seed", type=int, default=1)
    p_scale.add_argument(
        "--parallel-backend",
        choices=("serial", "process"),
        default="process",
        help="Parallel backend for scale training.",
    )
    p_scale.add_argument("--parallel-jobs", type=int, default=DEFAULT_PARALLELISM)
    add_resume_args(p_scale)
    add_batch_forward_args(p_scale)
    add_g2g_fading_args(p_scale)
    add_architecture_args(p_scale)
    add_regularization_args(p_scale)
    add_output_init_args(p_scale)

    args, extra = parser.parse_known_args()

    if args.command == "default":
        normalize_main_file_path()
        run_module("amg_routing.training.default", env=default_training_env(args))
        print_plot_command("training", args.results_dir, completion="Training completed")
        return

    if args.command == "wide-area":
        normalize_main_file_path()
        env = default_training_env(args)
        env.update(
            {
                "AMG_WIDE_AREA_MODE": "1",
                "AMG_MIN_ELEVATION_DEG": args.min_elevation_deg,
                "AMG_ALLOW_ISL": "0",
                "AMG_CANDIDATE_MODE": "visible_satellites_first",
                "AMG_GEOMETRY_NORM_SCALE": args.geometry_norm_scale,
            }
        )
        run_module("amg_routing.training.default", env=env)
        print_plot_command("training", args.results_dir, completion="Wide-area training completed")
        return

    if args.command == "ablation":
        normalize_main_file_path()
        module_args = list(extra)
        if args.variants:
            module_args.append("--variants")
            module_args.extend(args.variants)
        module_args.extend(["--parallel-backend", args.parallel_backend])
        module_args.extend(["--parallel-jobs", str(args.parallel_jobs)])
        module_args.extend(["--sync-slot-ms", str(args.sync_slot_ms)])
        append_model_training_args(module_args, args)
        if not args.batch_forward:
            module_args.append("--no-batch-forward")
        default_results_dir = ABLATION_TRAIN_DIR
        run_module_with_defaults(
            "amg_routing.training.ablation",
            module_args,
            ("--results-dir", default_results_dir),
            env={"FORCE_CPU": "1", "AMG_SEED": args.seed},
        )
        print_plot_command(
            "training",
            option_value(module_args, "--results-dir", default_results_dir),
            completion="Training completed",
        )
        return

    if args.command == "scale":
        normalize_main_file_path()
        module_args = ["--scale", str(args.scale)] + list(extra)
        if args.algorithms:
            module_args.append("--algorithms")
            module_args.extend(args.algorithms)
        module_args.extend(["--seed", str(args.seed)])
        module_args.extend(["--parallel-backend", args.parallel_backend])
        module_args.extend(["--parallel-jobs", str(args.parallel_jobs)])
        append_model_training_args(module_args, args)
        env = {"FORCE_CPU": "1", "AMG_SEED": args.seed}
        if not args.batch_forward:
            module_args.append("--no-batch-forward")
        default_results_dir = scale_train_dir(args.scale)
        run_module_with_defaults(
            "amg_routing.training.scale",
            module_args,
            ("--results-dir", default_results_dir),
            env=env,
        )
        print_plot_command(
            "training",
            option_value(module_args, "--results-dir", default_results_dir),
            completion="Training completed",
        )
        return


if __name__ == "__main__":
    main()
