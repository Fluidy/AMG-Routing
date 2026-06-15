"""Shared subprocess orchestration helpers for evaluation jobs."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Callable, Mapping, Sequence, Tuple

from amg_routing.progress import done, launch, progress, warn
from amg_routing.results import read_csv


Chunk = Tuple[int, int, int]


def read_part_csv_rows(part_files: Sequence[Path]) -> list[dict]:
    """Read and concatenate CSV rows emitted by subprocess part jobs."""
    rows = []
    for path in part_files:
        rows.extend(read_csv(path))
    return rows


def run_subprocess_part_jobs(
    *,
    chunks: Sequence[Chunk],
    parallel_parts: int,
    output_for_part: Callable[[int, int, int], Path],
    build_command: Callable[[int, int, int, Path], Sequence[object]],
    build_env: Callable[[], Mapping[str, str] | None],
    heartbeat_seconds: float,
    record_label: str = "episodes",
    job_label: str = "",
    poll_seconds: float = 5.0,
    include_part_time: bool = False,
) -> list[Path]:
    """Run chunked evaluation parts as subprocesses and return finished outputs."""
    pending = []
    finished = []
    next_idx = 0
    start_all = time.time()
    last_heartbeat = start_all
    max_parallel = max(1, int(parallel_parts))

    while next_idx < len(chunks) or pending:
        while next_idx < len(chunks) and len(pending) < max_parallel:
            part_id, start, end = chunks[next_idx]
            output = output_for_part(part_id, start, end)
            cmd = [str(x) for x in build_command(part_id, start, end, output)]
            part_name = f"{job_label} part {part_id}" if job_label else f"part {part_id}"

            launch(f"{part_name}: {record_label} {start + 1}-{end}, output={output}")
            proc = subprocess.Popen(cmd, env=build_env())
            pending.append({
                "part_id": part_id,
                "part_name": part_name,
                "proc": proc,
                "output": output,
                "start": time.time(),
            })
            next_idx += 1

        still_pending = []
        for item in pending:
            proc = item["proc"]
            if proc.poll() is None:
                still_pending.append(item)
                continue
            if proc.returncode != 0:
                raise RuntimeError(f"{item['part_name']} failed with return code {proc.returncode}.")
            finished.append(item)
            elapsed = time.time() - start_all
            if include_part_time:
                part_elapsed = time.time() - item["start"]
                done(
                    f"{item['part_name']} finished. "
                    f"completed={len(finished)}/{len(chunks)}, "
                    f"part_time={part_elapsed / 60:.1f} min, elapsed={elapsed / 60:.1f} min"
                )
            else:
                done(
                    f"{item['part_name']} finished. "
                    f"completed={len(finished)}/{len(chunks)}, elapsed={elapsed / 60:.1f} min"
                )

        pending = still_pending
        if pending:
            now = time.time()
            if float(heartbeat_seconds) > 0 and now - last_heartbeat >= float(heartbeat_seconds):
                running_ids = [str(item["part_id"]) for item in pending]
                progress(
                    "PARENT",
                    f"completed={len(finished)}/{len(chunks)}, "
                    f"running_parts={','.join(running_ids)}, elapsed={(now - start_all) / 60:.1f} min",
                )
                last_heartbeat = now
            time.sleep(float(poll_seconds))

    return [item["output"] for item in sorted(finished, key=lambda x: x["part_id"])]


def run_seed_subprocess_jobs(
    *,
    seed_jobs: Sequence[dict],
    parallel_seeds: int,
    stop_on_failure: bool,
    env: Mapping[str, str] | None = None,
    print_command: bool = False,
) -> list[tuple[int, int]]:
    """Run seed-level subprocess jobs with bounded parallelism."""
    pending = []
    failed = []
    max_parallel = max(1, int(parallel_seeds))

    def finish_one(proc, seed):
        ret = proc.wait()
        if ret != 0:
            failed.append((seed, ret))
            print(f"[FAIL] seed={seed}: return code {ret}", flush=True)
            if stop_on_failure:
                raise RuntimeError(f"seed={seed} failed with return code {ret}")

    for job in seed_jobs:
        seed = int(job["seed"])
        cmd = [str(x) for x in job["cmd"]]
        out_dir = job["out_dir"]

        while len(pending) >= max_parallel:
            proc, proc_seed = pending.pop(0)
            finish_one(proc, proc_seed)

        launch(f"seed={seed}: {out_dir}")
        if print_command:
            print("[CMD] " + " ".join(cmd), flush=True)
        pending.append((subprocess.Popen(cmd, env=env), seed))

    for proc, seed in pending:
        finish_one(proc, seed)

    if failed:
        warn(f"{len(failed)} seed job(s) failed: {failed}")
    return failed
