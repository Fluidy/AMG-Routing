"""Shared checkpoint-worker orchestration helpers for validation commands."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Mapping, MutableMapping, Sequence

from amg_routing.progress import heartbeat
from amg_routing.results import write_json

METRIC_RESULT_NAN_FIELDS = (
    "delay_mean",
    "delay_std",
    "delay_sem",
    "delay_p95",
    "delay_p99",
    "delay_cvar95",
    "loss_rate_mean",
    "loss_rate_std",
    "loss_rate_p95",
    "loss_rate_p99",
    "loss_rate_cvar95",
    "throughput_mean",
    "throughput_std",
    "throughput_sem",
    "throughput_p01",
    "throughput_p05",
    "throughput_cvar05",
)


def prepare_worker_io_dirs(tmp_root) -> tuple[Path, Path]:
    """Create and return standard task/result directories under a worker root."""
    tmp_root = Path(tmp_root)
    task_dir = tmp_root / "tasks"
    result_dir = tmp_root / "results"
    task_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    return task_dir, result_dir


def write_worker_task_item(
    *,
    task_dir,
    result_dir,
    stem: str,
    task: Mapping[str, object],
    task_filename: str | None = None,
    result_filename: str | None = None,
    remove_existing_result: bool = True,
    **fields,
) -> dict[str, object]:
    """Write one worker task JSON and return standard path fields plus metadata."""
    task_path = Path(task_dir) / (task_filename or f"{stem}.json")
    result_path = Path(result_dir) / (result_filename or f"{stem}_result.json")
    write_json(task_path, task)
    if remove_existing_result and result_path.exists():
        result_path.unlink()
    return {**fields, "task_path": task_path, "result_path": result_path}


def read_worker_result_json(result_path) -> dict[str, object]:
    """Load a checkpoint-worker result file after the subprocess exits."""
    with Path(result_path).open("r", encoding="utf-8") as f:
        return json.load(f)


def worker_subprocess_command(
    *,
    script_path,
    task_path,
    result_path,
    worker_mode_flags: Sequence[str] = (),
    worker_task_arg: str = "--worker-task-config",
    worker_result_arg: str = "--worker-result-path",
) -> list[str]:
    """Build the standard JSON task/result worker command line."""
    return [
        sys.executable,
        str(script_path),
        *[str(flag) for flag in worker_mode_flags],
        str(worker_task_arg),
        str(task_path),
        str(worker_result_arg),
        str(result_path),
    ]


def launch_worker_subprocess(
    *,
    script_path,
    task_path,
    result_path,
    child_env: Mapping[str, str] | None,
    worker_mode_flags: Sequence[str] = (),
    worker_task_arg: str = "--worker-task-config",
    worker_result_arg: str = "--worker-result-path",
    detach_stdin: bool = True,
):
    """Launch a JSON task/result worker subprocess."""
    cmd = worker_subprocess_command(
        script_path=script_path,
        task_path=task_path,
        result_path=result_path,
        worker_mode_flags=worker_mode_flags,
        worker_task_arg=worker_task_arg,
        worker_result_arg=worker_result_arg,
    )
    stdin = subprocess.DEVNULL if detach_stdin else None
    return subprocess.Popen(cmd, env=child_env, stdin=stdin)


def annotate_worker_returncode(
    result: MutableMapping[str, object],
    returncode: int,
    *,
    ok_status_error: str,
) -> MutableMapping[str, object]:
    """Attach subprocess return status while preserving worker-generated metrics."""
    result["worker_returncode"] = int(returncode)
    if int(returncode) != 0 and result.get("status") == "ok":
        result["status"] = "failed"
        result["error"] = ok_status_error
    return result


def failed_metric_worker_result(
    *,
    identity_fields: Mapping[str, object],
    error: str,
    elapsed_sec: float = 0.0,
) -> dict[str, object]:
    """Return a standard failed checkpoint-metric row for subprocess failures."""
    # Keep failed workers visible in the output instead of silently dropping
    # them; checkpoint selection and rerun diagnostics both need that evidence.
    return {
        **identity_fields,
        "num_episodes": 0,
        **{field: float("nan") for field in METRIC_RESULT_NAN_FIELDS},
        "elapsed_sec": float(elapsed_sec),
        "status": "failed",
        "error": str(error),
    }


def failed_validation_worker_result(
    *,
    identity_fields: Mapping[str, object],
    error: str,
    returncode: int | None = None,
    elapsed_sec: float = 0.0,
    detail_rows: Sequence[Mapping[str, object]] | None = None,
    summary_rows: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Return a failed worker payload that preserves detail/summary row slots."""
    # Preserve row slots for failed subprocesses so downstream aggregation keeps
    # the attempted checkpoint/scenario visible with an explicit status.
    return {
        **identity_fields,
        "elapsed_sec": float(elapsed_sec),
        "status": "failed",
        "error": str(error),
        "worker_returncode": returncode,
        "detail_rows": list(detail_rows or []),
        "summary_rows": list(summary_rows or []),
    }


def run_worker_jobs(
    *,
    items: Sequence[object],
    max_parallel: int,
    launch_item: Callable[[object], MutableMapping[str, object]],
    finish_job: Callable[[MutableMapping[str, object], int, int], object],
    poll_seconds: float = 1.0,
    heartbeat_seconds: float = 0.0,
) -> list[object]:
    """Run subprocess-backed validation jobs with bounded parallelism."""
    pending = list(items)
    running = []
    results = []
    completed_count = 0
    start_all = time.time()
    last_heartbeat = start_all
    max_parallel = max(1, int(max_parallel))

    while pending or running:
        while pending and len(running) < max_parallel:
            running.append(launch_item(pending.pop(0)))

        finished = []
        for job in running:
            returncode = job["proc"].poll()
            if returncode is None:
                continue
            completed_count += 1
            results.append(finish_job(job, int(returncode), completed_count))
            finished.append(job)

        if finished:
            running = [job for job in running if job not in finished]
            continue

        if running:
            now = time.time()
            if float(heartbeat_seconds) > 0 and now - last_heartbeat >= float(heartbeat_seconds):
                heartbeat(
                    f"completed={completed_count}/{len(items)}, "
                    f"running={len(running)}, pending={len(pending)}, elapsed={(now - start_all) / 60:.1f} min"
                )
                last_heartbeat = now
            time.sleep(float(poll_seconds))

    return results


def run_metric_worker_subprocesses(
    *,
    tasks: Sequence[Mapping[str, object]],
    max_parallel: int,
    worker_tmp_dir,
    script_path,
    child_env: Mapping[str, str],
    item_fields: Callable[[Mapping[str, object], int], Mapping[str, object]],
    stem_for_item: Callable[[Mapping[str, object], Mapping[str, object], int], str],
    launch_message: Callable[[MutableMapping[str, object], int], str],
    failed_result: Callable[[MutableMapping[str, object], int, float], Mapping[str, object]],
    completion_message: Callable[[Mapping[str, object], MutableMapping[str, object], int, int, float, float], str],
    worker_task_arg: str = "--worker-task-config",
    worker_result_arg: str = "--worker-result-path",
    failure_message: Callable[[MutableMapping[str, object], int, float], str] | None = None,
    poll_seconds: float = 1.0,
    heartbeat_seconds: float = 0.0,
) -> list[object]:
    """Run JSON task/result checkpoint workers for metric-style validation."""
    task_dir, result_dir = prepare_worker_io_dirs(worker_tmp_dir)
    worker_items = []
    for idx, task in enumerate(tasks, 1):
        fields = dict(item_fields(task, idx))
        worker_items.append(
            write_worker_task_item(
                task_dir=task_dir,
                result_dir=result_dir,
                stem=stem_for_item(task, fields, idx),
                task=task,
                **fields,
            )
        )

    script_path = Path(script_path)
    start_all = time.time()

    def launch_one(item):
        print(launch_message(item, len(worker_items)), flush=True)
        item["proc"] = launch_worker_subprocess(
            script_path=script_path,
            task_path=item["task_path"],
            result_path=item["result_path"],
            child_env=child_env,
            worker_task_arg=worker_task_arg,
            worker_result_arg=worker_result_arg,
        )
        item["start_time"] = time.time()
        return item

    def finish_one(item, returncode, completed_count):
        elapsed_task = time.time() - item["start_time"]
        if int(returncode) != 0:
            if failure_message is not None:
                print(failure_message(item, int(returncode), elapsed_task), flush=True)
            result = dict(failed_result(item, int(returncode), elapsed_task))
        else:
            if not item["result_path"].exists():
                result = dict(
                    failed_result(
                        item,
                        int(returncode),
                        elapsed_task,
                    )
                )
                result["error"] = f"worker finished but result file is missing: {item['result_path']}"
            else:
                result = read_worker_result_json(item["result_path"])

        elapsed_all = time.time() - start_all
        eta_sec = elapsed_all / max(completed_count, 1) * max(len(worker_items) - completed_count, 0)
        print(
            completion_message(result, item, completed_count, len(worker_items), elapsed_all, eta_sec),
            flush=True,
        )
        return result

    return run_worker_jobs(
        items=worker_items,
        max_parallel=max_parallel,
        launch_item=launch_one,
        finish_job=finish_one,
        poll_seconds=poll_seconds,
        heartbeat_seconds=heartbeat_seconds,
    )
