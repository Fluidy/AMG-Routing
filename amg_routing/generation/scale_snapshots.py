"""Generate matched-density scale-up SAGIN snapshots."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from amg_routing.snapshots import DEFAULT_BASE_SNAPSHOT, DEFAULT_SNAPSHOT_DIR, generate_scaled_snapshots


def generate_scale_snapshots(
    scales: Iterable[int],
    num_snapshots: int = 5001,
    output_dir: str = DEFAULT_SNAPSHOT_DIR,
    base_snapshot_path: str = DEFAULT_BASE_SNAPSHOT,
    seed: int = 2026,
    overwrite: bool = False,
) -> list[Path]:
    """Generate one snapshot file per requested scale."""
    outputs: list[Path] = []
    for scale in scales:
        scale = int(scale)
        out = Path(output_dir) / f"sagin_scale_{scale}x.npy"
        if out.exists() and not overwrite:
            print(f"[SKIP] {out} already exists. Use --overwrite to regenerate it.", flush=True)
            outputs.append(out)
            continue
        print(f"[GEN] scale={scale}x, num_snapshots={num_snapshots}, output={out}", flush=True)
        outputs.append(
            generate_scaled_snapshots(
                scale=scale,
                num_snapshots=int(num_snapshots),
                output_path=str(out),
                base_snapshot_path=base_snapshot_path,
                seed=int(seed),
            )
        )
        print(f"[OK] saved {outputs[-1]}", flush=True)
    return outputs
