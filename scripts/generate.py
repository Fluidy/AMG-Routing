"""Generate SAGIN snapshots for paper experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from _bootstrap import ensure_amg_routing_importable
except ModuleNotFoundError:
    def ensure_amg_routing_importable() -> None:
        return None

ensure_amg_routing_importable()

from amg_routing.cli_utils import bootstrap
from amg_routing.generation.default_snapshots import generate_default_snapshots, generate_lissajous_snapshots
from amg_routing.generation.scale_snapshots import generate_scale_snapshots
from amg_routing.snapshots import DEFAULT_BASE_SNAPSHOT, DEFAULT_SNAPSHOT_DIR


def output_available(output: Path, overwrite: bool) -> bool:
    if output.exists() and not overwrite:
        print(f"[SKIP] {output} already exists. Use --overwrite to regenerate it.", flush=True)
        return False
    return True


def generate_default(args: argparse.Namespace) -> None:
    out = Path(args.output)
    if not output_available(out, args.overwrite):
        return
    print(f"[GEN] default 1x, num_snapshots={args.num_snapshots}, output={out}", flush=True)
    path = generate_default_snapshots(
        num_snapshots=args.num_snapshots,
        output_path=str(out),
        sat_data_path=args.sat_data_path,
        seed=args.seed,
    )
    print(f"[OK] saved {path}", flush=True)


def generate_lissajous(args: argparse.Namespace) -> None:
    out = Path(args.output)
    if not output_available(out, args.overwrite):
        return
    print(
        f"[GEN] Lissajous UAV 1x, num_snapshots={args.num_snapshots}, output={out}",
        flush=True,
    )
    path = generate_lissajous_snapshots(
        num_snapshots=args.num_snapshots,
        output_path=str(out),
        sat_data_path=args.sat_data_path,
        seed=args.seed,
        uav_amp_lon_fraction=args.uav_amp_lon_fraction,
        uav_amp_lat_fraction=args.uav_amp_lat_fraction,
        uav_frequency_lon=args.uav_frequency_lon,
        uav_frequency_lat=args.uav_frequency_lat,
        uav_angular_speed=args.uav_angular_speed,
        uav_phase_delta=args.uav_phase_delta,
    )
    print(f"[OK] saved {path}", flush=True)


def generate_scale(args: argparse.Namespace) -> None:
    generate_scale_snapshots(
        scales=args.scales,
        num_snapshots=args.num_snapshots,
        output_dir=args.output_dir,
        base_snapshot_path=args.base_snapshot_path,
        seed=args.seed,
        overwrite=args.overwrite,
    )


def main() -> None:
    bootstrap()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_default = sub.add_parser("default", help="Generate the default 1x snapshot file.")
    p_default.add_argument("--num-snapshots", type=int, default=5001)
    p_default.add_argument("--output", default=DEFAULT_BASE_SNAPSHOT)
    p_default.add_argument("--sat-data-path", default="data/sat_snapshots/Iridium-NEXT")
    p_default.add_argument("--seed", type=int, default=2026)
    p_default.add_argument("--overwrite", action="store_true")

    p_lissajous = sub.add_parser("lissajous", help="Generate a 1x snapshot file with Lissajous UAV mobility.")
    p_lissajous.add_argument("--num-snapshots", type=int, default=5001)
    p_lissajous.add_argument("--output", default=f"{DEFAULT_SNAPSHOT_DIR}/sagin_lissajous_1x.npy")
    p_lissajous.add_argument("--sat-data-path", default="data/sat_snapshots/Iridium-NEXT")
    p_lissajous.add_argument("--seed", type=int, default=1)
    p_lissajous.add_argument("--uav-amp-lon-fraction", type=float, default=0.40)
    p_lissajous.add_argument("--uav-amp-lat-fraction", type=float, default=0.40)
    p_lissajous.add_argument("--uav-frequency-lon", type=float, default=3.0)
    p_lissajous.add_argument("--uav-frequency-lat", type=float, default=2.0)
    p_lissajous.add_argument("--uav-angular-speed", type=float, default=0.02)
    p_lissajous.add_argument("--uav-phase-delta", type=float, default=1.5707963267948966)
    p_lissajous.add_argument("--overwrite", action="store_true")

    p_scale = sub.add_parser("scale", help="Generate matched-density scale-up snapshot files.")
    p_scale.add_argument("--scales", nargs="+", type=int, default=[2, 3])
    p_scale.add_argument("--num-snapshots", type=int, default=5001)
    p_scale.add_argument("--output-dir", default=DEFAULT_SNAPSHOT_DIR)
    p_scale.add_argument("--base-snapshot-path", default=DEFAULT_BASE_SNAPSHOT)
    p_scale.add_argument("--seed", type=int, default=2026)
    p_scale.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    if args.command == "default":
        generate_default(args)
        return

    if args.command == "lissajous":
        generate_lissajous(args)
        return

    if args.command == "scale":
        generate_scale(args)


if __name__ == "__main__":
    main()
