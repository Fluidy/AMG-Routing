"""Generic multi-seed runner for paper test commands."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

from amg_routing.cli_utils import print_plot_command
from amg_routing.evaluation.parallel import run_seed_subprocess_jobs
from amg_routing.parallel_defaults import DEFAULT_PARALLELISM
from amg_routing.results import args_metadata, read_csv, write_csv, write_json, write_standard_outputs
from amg_routing.runtime import build_child_env as build_runtime_child_env


TEST_COMMANDS = {
    "default",
    "default-cdf",
    "uav-lissajous",
    "lambda-sweep",
    "hello-jitter",
    "mmpp",
    "ablation",
    "scale-generalization",
    "scale-matched",
    "density",
    "wide-area",
}

BLOCKED_FORWARDED_ARGS = {
    "--seed",
    "--seeds",
    "--results-dir",
    "--base-results-dir",
    "--worker",
    "--plan-path",
    "--part-id",
    "--chunk-start",
    "--chunk-end",
    "--part-output",
}

DIMENSION_COLUMNS = {
    "experiment",
    "scenario",
    "scale",
    "scale_label",
    "sweep_parameter",
    "sweep_value",
    "algorithm",
    "traffic_model",
    "lambda",
    "lambda_rate",
    "hello_jitter_ms",
    "jitter_mode",
    "uav_per_cube",
    "ground_per_grid",
    "sat_count",
    "active_sats",
    "geometry_norm_scale",
    "sync_slot_ms",
}

COUNT_COLUMNS = {"num_episodes", "num_ok", "n", "num_seeds"}
ROW_METADATA_COLUMNS = {"seed_summary_path"}
SKIP_AGGREGATE_SUFFIXES = ("_std", "_sem")


def split_wrapper_and_command(argv):
    for idx, token in enumerate(argv):
        if token in TEST_COMMANDS:
            return argv[:idx], argv[idx:]
    if any(token in ("-h", "--help") for token in argv):
        return argv, []
    raise SystemExit(
        "Missing test command. Example: "
        "python scripts/test.py multiseed --seeds 2026 2027 default-cdf --force-cpu"
    )


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    wrapper_argv, command_args = split_wrapper_and_command(argv)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--results-dir", default="results/test/multiseed")
    parser.add_argument("--script", default="scripts/test.py")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--parallel-seeds", type=int, default=DEFAULT_PARALLELISM)
    parser.add_argument("--reuse-existing", action="store_true",
                        help="Skip seed jobs that already have a readable summary.")
    parser.add_argument("--aggregate-only", action="store_true",
                        help="Only aggregate existing seed_* directories.")
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.add_argument("--seed-dir-prefix", default="seed")
    args = parser.parse_args(wrapper_argv)
    if not command_args:
        parser.error("Missing test command after wrapper options.")

    blocked = [x for x in command_args if x.split("=", 1)[0] in BLOCKED_FORWARDED_ARGS]
    if blocked:
        parser.error(f"These test arguments are managed by the multiseed wrapper: {blocked}")

    args.test_command = command_args[0]
    args.test_args = command_args[1:]
    return args


def seed_dir(args, seed):
    return Path(args.results_dir) / f"{args.seed_dir_prefix}_{int(seed)}"


def candidate_summary_paths(seed_output_dir, command):
    seed_output_dir = Path(seed_output_dir)
    candidates = [seed_output_dir / "summary.csv"]
    if command == "lambda-sweep":
        candidates.append(seed_output_dir / "lambda_sweep_summary" / "summary.csv")
        candidates.append(seed_output_dir / "lambda_sweep_summary" / "lambda_sweep_summary.csv")
    if command == "ablation":
        candidates.append(seed_output_dir / "ablation_1x_multiseed_summary.csv")
    return candidates


def find_summary_path(seed_output_dir, command):
    for path in candidate_summary_paths(seed_output_dir, command):
        if path.exists():
            return path
    return None


def build_seed_command(args, seed):
    out_dir = seed_dir(args, seed)

    if args.test_command == "lambda-sweep":
        test_args = list(args.test_args)
        if "--extra-args" in test_args:
            idx = test_args.index("--extra-args")
            wrapper_args = test_args[:idx]
            remainder_args = test_args[idx:]
        else:
            wrapper_args = test_args
            remainder_args = []
        cmd = [args.python, args.script, args.test_command] + wrapper_args
        cmd += ["--seed", str(int(seed)), "--base-results-dir", str(out_dir)]
        cmd += remainder_args
    elif args.test_command == "ablation":
        cmd = [args.python, args.script, args.test_command] + list(args.test_args)
        cmd += ["--seeds", str(int(seed)), "--results-dir", str(out_dir)]
    else:
        cmd = [args.python, args.script, args.test_command] + list(args.test_args)
        cmd += ["--seed", str(int(seed)), "--results-dir", str(out_dir)]
    return cmd, out_dir


def build_child_env():
    return build_runtime_child_env()


def run_seed_jobs(args):
    root = Path(args.results_dir)
    root.mkdir(parents=True, exist_ok=True)
    env = build_child_env()
    seed_jobs = []

    for seed in args.seeds:
        cmd, out_dir = build_seed_command(args, seed)
        summary = find_summary_path(out_dir, args.test_command)
        if args.reuse_existing and summary is not None:
            print(f"[SKIP] seed={seed}: existing summary {summary}", flush=True)
            continue
        seed_jobs.append({"seed": int(seed), "cmd": cmd, "out_dir": out_dir})

    run_seed_subprocess_jobs(
        seed_jobs=seed_jobs,
        parallel_seeds=args.parallel_seeds,
        stop_on_failure=args.stop_on_failure,
        env=env,
        print_command=True,
    )


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def is_finite_number(value):
    number = as_float(value)
    return math.isfinite(number)


def metric_columns(rows):
    columns = []
    for row in rows:
        for key, value in row.items():
            if key in DIMENSION_COLUMNS or key in COUNT_COLUMNS or key in ("seed", "seeds"):
                continue
            if key in ROW_METADATA_COLUMNS:
                continue
            if key.endswith(SKIP_AGGREGATE_SUFFIXES):
                continue
            if is_finite_number(value) and key not in columns:
                columns.append(key)
    return columns


def group_columns(rows, metrics):
    metric_set = set(metrics)
    columns = []
    for row in rows:
        for key in row:
            if key in metric_set or key in COUNT_COLUMNS or key in ("seed", "seeds"):
                continue
            if key in ROW_METADATA_COLUMNS:
                continue
            if key.endswith(SKIP_AGGREGATE_SUFFIXES):
                continue
            if key in DIMENSION_COLUMNS or not is_finite_number(row.get(key)):
                if key not in columns:
                    columns.append(key)
    return columns


def output_metric_name(seed_metric):
    if seed_metric.endswith("_mean"):
        return seed_metric[:-5]
    return seed_metric


def aggregate_seed_rows(seed_rows):
    if not seed_rows:
        return []

    metrics = metric_columns(seed_rows)
    groups = group_columns(seed_rows, metrics)
    buckets = {}
    for row in seed_rows:
        key = tuple(row.get(col, "") for col in groups)
        buckets.setdefault(key, []).append(row)

    summary = []
    for key, rows in sorted(buckets.items(), key=lambda item: item[0]):
        out = {col: value for col, value in zip(groups, key)}
        seeds = []
        for row in rows:
            if "seed" in row:
                seeds.append(str(row["seed"]))
        seeds = sorted(set(seeds), key=lambda x: int(float(x)) if is_finite_number(x) else x)
        out["num_seeds"] = len(seeds) if seeds else len(rows)
        out["seeds"] = " ".join(seeds)

        for metric in metrics:
            values = np.asarray([as_float(row.get(metric)) for row in rows], dtype=float)
            values = values[np.isfinite(values)]
            base = output_metric_name(metric)
            out[f"{base}_mean"] = float(np.mean(values)) if len(values) else np.nan
            out[f"{base}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            out[f"{base}_sem"] = float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0
        summary.append(out)
    return summary


def aggregate(args):
    root = Path(args.results_dir)
    seed_rows = []
    missing = []

    for seed in args.seeds:
        out_dir = seed_dir(args, seed)
        summary_path = find_summary_path(out_dir, args.test_command)
        if summary_path is None:
            missing.append(int(seed))
            print(f"[WARN] seed={seed}: no summary found under {out_dir}", flush=True)
            continue
        for row in read_csv(summary_path):
            out = dict(row)
            out["seed"] = int(seed)
            out["seed_summary_path"] = str(summary_path).replace("\\", "/")
            seed_rows.append(out)

    aggregate_rows = aggregate_seed_rows(seed_rows)
    seed_summary_csv = root / "seed_summaries.csv"
    multiseed_csv = root / "multiseed_summary.csv"
    write_csv(seed_summary_csv, seed_rows)
    write_csv(multiseed_csv, aggregate_rows)
    write_json(root / "multiseed_summary.json", aggregate_rows)

    plan = {
        "test_command": args.test_command,
        "test_args": args.test_args,
        "seeds": [int(x) for x in args.seeds],
        "missing_seeds": missing,
    }
    write_standard_outputs(
        root,
        raw_rows=seed_rows,
        summary_rows=aggregate_rows,
        plan=plan,
        metadata=args_metadata(
            args,
            experiment="multiseed",
            scenario=args.test_command,
            extra={
                "test_command": args.test_command,
                "test_args": args.test_args,
                "seeds": [int(x) for x in args.seeds],
                "missing_seeds": missing,
            },
        ),
    )

    print(f"[OK] Saved seed summaries: {seed_summary_csv}", flush=True)
    print(f"[OK] Saved multiseed summary: {multiseed_csv}", flush=True)
    print(f"[OK] Saved standard outputs in {root}", flush=True)


def density_kind_from_args(test_args):
    for idx, item in enumerate(test_args):
        text = str(item)
        if text in ("satellite", "uav", "ground"):
            return text
        if text == "--kind" and idx + 1 < len(test_args):
            return str(test_args[idx + 1])
        if text.startswith("--kind="):
            return text.split("=", 1)[1]
    return None


def plot_command_for_test(args):
    command = args.test_command
    if command in ("default", "default-cdf"):
        return "default-cdf"
    if command == "uav-lissajous":
        return "uav-lissajous"
    if command == "lambda-sweep":
        return "lambda-sweep"
    if command in ("hello-jitter", "mmpp", "ablation"):
        return command
    if command in ("scale-generalization", "scale-matched"):
        return "scale"
    if command == "density":
        kind = density_kind_from_args(args.test_args)
        if kind:
            return f"density-{kind}"
    if command == "wide-area":
        return "wide-area-cdf"
    return None


def print_multiseed_plot_command(args):
    plot_command = plot_command_for_test(args)
    if not plot_command:
        return
    print_plot_command(plot_command, args.results_dir, completion="Aggregation completed")


def main(argv=None):
    start = time.time()
    args = parse_args(argv)
    print(f"[INFO] command={args.test_command} args={' '.join(args.test_args)}", flush=True)
    print(f"[INFO] seeds={args.seeds}, parallel_seeds={args.parallel_seeds}", flush=True)

    if not args.aggregate_only:
        run_seed_jobs(args)
    aggregate(args)
    print_multiseed_plot_command(args)
    print(f"[OK] Multiseed wrapper finished in {(time.time() - start) / 60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
