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
from amg_routing.generation.wide_area_snapshots import (
    DEFAULT_COMMON_SATELLITES,
    DEFAULT_DOMAIN_SPACING_KM,
    DEFAULT_MIN_ELEVATION_DEG,
    DEFAULT_TLE_EPOCHS,
    DEFAULT_TLE_SPLIT_SEED,
    DEFAULT_TLE_STRATA,
    DEFAULT_TRAIN_TLE_EPOCHS,
    DEFAULT_WIDE_AREA_SNAPSHOT,
    generate_wide_area_snapshots,
)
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


def generate_wide_area(args: argparse.Namespace) -> None:
    out = Path(args.output)
    if not output_available(out, args.overwrite):
        return
    print(
        "[GEN] wide-area three-domain bent-pipe scenario, "
        f"num_snapshots={args.num_snapshots}, tle_epochs={args.num_tle_epochs}, output={out}",
        flush=True,
    )
    path = generate_wide_area_snapshots(
        num_snapshots=args.num_snapshots,
        train_split=args.train_split,
        validation_split=args.validation_split,
        num_tle_epochs=args.num_tle_epochs,
        train_tle_epochs=args.train_tle_epochs,
        validation_tle_epochs=args.validation_tle_epochs,
        tle_split_mode=args.tle_split_mode,
        tle_split_seed=args.tle_split_seed,
        tle_split_strata=args.tle_split_strata,
        output_path=str(out),
        sat_data_path=args.sat_data_path,
        seed=args.seed,
        domain_spacing_km=args.domain_spacing_km,
        min_elevation_deg=args.min_elevation_deg,
        min_common_satellites=args.min_common_satellites,
        tle_start_time=args.tle_start_time,
    )
    print(f"[OK] saved {path}", flush=True)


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

    p_wide = sub.add_parser(
        "wide-area",
        help="Generate the 327-node, three-domain TLE-driven bent-pipe snapshot file.",
    )
    p_wide.add_argument("--num-snapshots", type=int, default=5001)
    p_wide.add_argument("--train-split", type=int, default=4000)
    p_wide.add_argument("--validation-split", type=int, default=4500)
    p_wide.add_argument("--num-tle-epochs", type=int, default=DEFAULT_TLE_EPOCHS)
    p_wide.add_argument("--train-tle-epochs", type=int, default=DEFAULT_TRAIN_TLE_EPOCHS)
    p_wide.add_argument(
        "--validation-tle-epochs",
        type=int,
        default=0,
        help=(
            "Number of validation TLE epochs. Use 10 with "
            "--tle-split-mode geometry_stratified_random."
        ),
    )
    p_wide.add_argument(
        "--tle-split-mode",
        choices=("chronological", "geometry_stratified_random"),
        default="chronological",
    )
    p_wide.add_argument("--tle-split-seed", type=int, default=DEFAULT_TLE_SPLIT_SEED)
    p_wide.add_argument("--tle-split-strata", type=int, default=DEFAULT_TLE_STRATA)
    p_wide.add_argument("--output", default=DEFAULT_WIDE_AREA_SNAPSHOT)
    p_wide.add_argument("--sat-data-path", default="data/sat_snapshots/Iridium-NEXT")
    p_wide.add_argument("--seed", type=int, default=2026)
    p_wide.add_argument("--domain-spacing-km", type=float, default=DEFAULT_DOMAIN_SPACING_KM)
    p_wide.add_argument("--min-elevation-deg", type=float, default=DEFAULT_MIN_ELEVATION_DEG)
    p_wide.add_argument("--min-common-satellites", type=int, default=DEFAULT_COMMON_SATELLITES)
    p_wide.add_argument(
        "--tle-start-time",
        default=None,
        help="Optional exact TLE timestamp; otherwise use the longest visibility-valid window.",
    )
    p_wide.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    if args.command == "default":
        generate_default(args)
        return

    if args.command == "lissajous":
        generate_lissajous(args)
        return

    if args.command == "scale":
        generate_scale(args)
        return

    if args.command == "wide-area":
        generate_wide_area(args)


if __name__ == "__main__":
    main()
