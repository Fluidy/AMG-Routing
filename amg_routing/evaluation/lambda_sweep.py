"""Run and aggregate Poisson-arrival-rate sweeps."""

import argparse
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from amg_routing.cli_utils import plot_command_message
from amg_routing.experiment_defaults import DEFAULT_NUM_TEST
from amg_routing.episode_plan import load_plan_bundle
from amg_routing.names import (
    AMG_RANDOM_ID,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    SHORTEST_PATH,
)
from amg_routing.parallel_defaults import DEFAULT_PARALLELISM, DEFAULT_WORKER_THREADS
from amg_routing.plotting.lambda_sweep import plot_lambda_sweep_from_rows
from amg_routing.results import read_csv, write_csv, write_standard_outputs
from amg_routing.runtime import build_child_env as build_runtime_child_env
from amg_routing.runtime import prepend_pythonpath
from amg_routing.training.parallel import run_imported_callable


ALG_FILES = {
    "ShortestPath": SHORTEST_PATH,
    "DQN_wo_MAC_randomID": DQN_WO_MAC_RANDOM_ID,
    "GAT_noPE_wo_MAC_randomID": GAT_NO_PE_WO_MAC_RANDOM_ID,
    "AMG_randomID": AMG_RANDOM_ID,
}


def _lambda_dir_name(lam: float) -> str:
    if float(lam).is_integer():
        return f"poisson_rate_{int(lam)}"
    return f"poisson_rate_{str(lam).replace('.', 'p')}"


def load_mean(results_dir, metric, alg_file):
    path = Path(results_dir) / f"{metric}_sum_{alg_file}.npy"
    if path.exists():
        arr = np.asarray(np.load(path, allow_pickle=True), dtype=float)
        return float(np.nanmean(arr))

    summary_csv = Path(results_dir) / "summary.csv"
    if not summary_csv.exists():
        raise FileNotFoundError(path)

    metric_column = {
        "return": "delay_mean",
        "throughput": "throughput_mean",
    }[metric]
    for row in read_csv(summary_csv):
        if row.get("algorithm") == alg_file:
            return float(row[metric_column])
    raise KeyError(f"Missing algorithm {alg_file!r} in {summary_csv}")


def summarize(lambda_values, base_results_dir, *, plot=False):
    rows = []
    standard_raw_rows = []
    standard_summary_rows = []
    plan = {
        "sweep_parameter": "lambda_rate",
        "lambda_values": [float(x) for x in lambda_values],
        "result_dirs": {},
        "child_plans": {},
    }
    for lam in lambda_values:
        rdir = Path(base_results_dir) / _lambda_dir_name(lam)
        plan["result_dirs"][str(lam)] = str(rdir)
        child_plan = rdir / "plan.json"
        if child_plan.exists():
            plan["child_plans"][str(lam)] = load_plan_bundle(child_plan)

        raw_csv = rdir / "raw_results.csv"
        if raw_csv.exists():
            for raw_row in read_csv(raw_csv):
                out = dict(raw_row)
                out["sweep_parameter"] = "lambda_rate"
                out["sweep_value"] = float(lam)
                out["lambda_rate"] = float(lam)
                standard_raw_rows.append(out)

        row = {"lambda": lam}

        for alg, file_alg in ALG_FILES.items():
            try:
                d = load_mean(rdir, "return", file_alg)
                t = load_mean(rdir, "throughput", file_alg)
            except (FileNotFoundError, KeyError):
                continue

            row[f"delay_{alg}"] = d
            row[f"throughput_{alg}"] = t
            standard_summary_rows.append({
                "experiment": "lambda_sweep",
                "scenario": "default_1x",
                "sweep_parameter": "lambda_rate",
                "sweep_value": float(lam),
                "lambda_rate": float(lam),
                "algorithm": file_alg,
                "delay_mean": d,
                "throughput_mean": t,
            })

        rows.append(row)

    out_dir = Path(base_results_dir) / "lambda_sweep_summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "lambda_sweep_summary.csv"
    write_csv(csv_path, rows)
    write_standard_outputs(
        out_dir,
        raw_rows=standard_raw_rows,
        summary_rows=standard_summary_rows,
        plan=plan,
        metadata={
            "schema_version": "amg_routing_v1",
            "experiment": "lambda_sweep",
            "scenario": "default_1x",
            "lambda_values": [float(x) for x in lambda_values],
            "base_results_dir": str(base_results_dir),
        },
    )

    print_child_output(f"[OK] Saved {csv_path}\n")
    if plot:
        try:
            plot_lambda_sweep_from_rows(standard_summary_rows, out_dir)
        except KeyboardInterrupt:
            raise
        except BaseException as exc:
            print_child_output(f"[WARN] Failed to plot lambda sweep figures: {exc}\n")
    else:
        print_child_output(plot_command_message("lambda-sweep", str(base_results_dir)) + "\n")


def build_test_command(lam, config):
    results_dir = Path(config["base_results_dir"]) / _lambda_dir_name(lam)
    test_script = resolve_test_script(config["test_script"])

    cmd = [
        config["python"],
        test_script,
        "default",
        "--lambda-rate", str(lam),
        "--results-dir", str(results_dir),
        "--num-test", str(config["num_test"]),
        "--seed", str(config["seed"]),
        "--max-step", str(config["max_step"]),
        "--add-interval-ms", str(config["add_interval_ms"]),
    ]

    if config["force_cpu"]:
        cmd.append("--force-cpu")
    cmd.extend(config["extra_args"])
    return cmd


def resolve_test_script(test_script):
    path = Path(test_script)
    if path.is_absolute():
        return str(path)

    package_root = Path(__file__).resolve().parents[2]
    repo_root = package_root.parent
    candidates = (
        Path.cwd() / path,
        package_root / path,
        repo_root / path,
    )
    for candidate in candidates:
        if candidate.exists():
            return str(candidate.resolve())
    return str((repo_root / path).resolve())


def build_child_env(config):
    env = build_runtime_child_env(
        force_cpu=config["force_cpu"],
        num_threads=config["worker_threads"],
        encoding=None,
        kmp_duplicate_lib_ok=False,
    )
    prepend_pythonpath(env, Path(__file__).resolve().parents[2])
    return env


def print_child_output(text):
    """Print subprocess output without letting Windows console encoding abort a run."""
    try:
        print(text, end="", flush=True)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "utf-8"
        safe_text = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
        print(safe_text, end="", flush=True)


def run_one_lambda_subprocess(lam, config):
    cmd = build_test_command(lam, config)
    env = build_child_env(config)

    prefix = f"[lambda={lam}]"
    print(prefix, "Running:", " ".join(cmd), flush=True)

    start = time.time()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )

    assert proc.stdout is not None
    for line in proc.stdout:
        print_child_output(f"{prefix} {line}")

    return_code = proc.wait()
    elapsed = time.time() - start

    if return_code != 0:
        raise RuntimeError(
            f"lambda={lam} failed with return code {return_code}. "
            f"Command: {' '.join(cmd)}"
        )

    print(f"{prefix} Finished in {elapsed / 60:.2f} min", flush=True)
    return {"lambda": lam, "elapsed_sec": elapsed, "return_code": return_code}


def run_lambdas_parallel(lambda_values, config):
    all_results = []
    max_workers = max(1, int(config["parallel_lambdas"]))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_lambda = {
            executor.submit(
                run_imported_callable,
                "amg_routing.evaluation.lambda_sweep",
                "run_one_lambda_subprocess",
                lam,
                config,
            ): lam
            for lam in lambda_values
        }
        for future in as_completed(future_to_lambda):
            all_results.append(future.result())

    return sorted(all_results, key=lambda x: lambda_values.index(x["lambda"]))


def run_lambdas_sequential(lambda_values, config):
    return [run_one_lambda_subprocess(lam, config) for lam in lambda_values]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lambdas", type=float, nargs="+", default=[50, 100, 150, 200, 250])
    parser.add_argument("--num-test", type=int, default=DEFAULT_NUM_TEST)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--base-results-dir", default="results/test/lambda_sweep")
    parser.add_argument("--test-script", default="scripts/test.py")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--skip-run", action="store_true")

    parser.add_argument("--parallel-lambdas", type=int, default=DEFAULT_PARALLELISM,
                        help="How many different lambda values to run at the same time.")
    parser.add_argument("--worker-threads", type=int, default=DEFAULT_WORKER_THREADS,
                        help="OMP/MKL/OpenBLAS threads per lambda subprocess.")
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--plot", action="store_true",
                        help="Generate lambda-sweep figures after writing CSV outputs.")

    parser.add_argument("--max-step", type=int, default=2000)
    parser.add_argument("--add-interval-ms", type=float, default=30.0)

    parser.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()

    worker_threads = int(args.worker_threads)
    test_script = str(Path(args.test_script).resolve())
    base_results_dir = str(Path(args.base_results_dir).resolve())

    config = {
        "python": args.python,
        "test_script": test_script,
        "base_results_dir": base_results_dir,
        "num_test": args.num_test,
        "seed": args.seed,
        "force_cpu": args.force_cpu,
        "extra_args": args.extra_args,
        "parallel_lambdas": args.parallel_lambdas,
        "worker_threads": worker_threads,
        "max_step": args.max_step,
        "add_interval_ms": args.add_interval_ms,
    }

    if not args.skip_run:
        print("[INFO] Lambda values:", args.lambdas)
        print("[INFO] parallel_lambdas:", args.parallel_lambdas)
        print("[INFO] worker_threads:", worker_threads)

        if args.parallel_lambdas <= 1:
            results = run_lambdas_sequential(args.lambdas, config)
        else:
            results = run_lambdas_parallel(args.lambdas, config)

        print("[OK] Finished all lambda jobs:")
        for r in results:
            print(f"  lambda={r['lambda']}: {r['elapsed_sec'] / 60:.2f} min")

    summarize(args.lambdas, base_results_dir, plot=args.plot)


if __name__ == "__main__":
    main()
