"""Small importable helpers for process-based training workers."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from typing import Callable, Sequence


PARALLEL_BACKEND_ALIASES = {
    "none": "serial",
    "multiprocessing": "process",
    "process_pool": "process",
    "processpool": "process",
}


def normalize_parallel_backend(value: object, *, default: str = "process") -> str:
    """Normalize public training backend names to serial/process."""
    backend = str(default if value is None else value).strip().lower().replace("-", "_")
    backend = PARALLEL_BACKEND_ALIASES.get(backend, backend)
    if backend not in ("serial", "process"):
        raise ValueError("parallel_backend must be one of: serial, process")
    return backend


def run_imported_callable(module_name: str, function_name: str, *args, **kwargs):
    """Import a module in a worker process and call a top-level function."""
    module = import_module(module_name)
    function = getattr(module, function_name)
    return function(*args, **kwargs)


def run_model_id_jobs(
    *,
    model_ids: Sequence[int],
    total_models: int,
    parallel_backend: str,
    parallel_jobs: int,
    train_serial_model_id: Callable[[int], None],
    worker_module: str,
    worker_function: str,
    after_batch: Callable[[], None],
) -> None:
    """Run selected Monte Carlo model ids using the configured training backend."""
    if parallel_backend == "serial":
        print("Running serially.", flush=True)
        for model_id in model_ids:
            print(f"Running Monte Carlo {model_id} to {model_id} / {total_models}", flush=True)
            train_serial_model_id(model_id)
            after_batch()
        return

    if parallel_backend != "process":
        raise ValueError("parallel_backend must be one of: serial, process")

    parallel_jobs = max(1, int(parallel_jobs))
    print(f"Running with ProcessPoolExecutor; parallel_jobs={parallel_jobs}.", flush=True)
    with ProcessPoolExecutor(max_workers=parallel_jobs) as executor:
        for start in range(0, len(model_ids), parallel_jobs):
            batch_ids = model_ids[start:start + parallel_jobs]
            if not batch_ids:
                continue
            print(
                f"Running Monte Carlo {batch_ids[0]} to {batch_ids[-1]} / {total_models} "
                f"({len(batch_ids)} process job(s))",
                flush=True,
            )
            futures = [
                executor.submit(
                    run_imported_callable,
                    worker_module,
                    worker_function,
                    model_id,
                )
                for model_id in batch_ids
            ]
            for future in futures:
                future.result()
            after_batch()
