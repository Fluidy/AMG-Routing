"""Audit wide-area TLE geometry, bent-pipe reachability, and candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from amg_routing.env import SaginRoutingEnv
from amg_routing.generation.wide_area_snapshots import DEFAULT_WIDE_AREA_SNAPSHOT
from amg_routing.geometry import (
    elevation_angle_deg,
    free_space_path_loss_db,
    geodetic_to_ecef_km,
)
from amg_routing.results import args_metadata, write_csv, write_json
from amg_routing.snapshots import build_node_types, compute_shortest_paths


GEOMETRY_RESULTS_FILE = "geometry_by_epoch.csv"
CONNECTIVITY_RESULTS_FILE = "connectivity_by_epoch.csv"
SUMMARY_FILE = "geometry_summary.json"


def load_snapshot_metadata(snapshot_path: str) -> dict:
    path = Path(snapshot_path).with_suffix(".json")
    if not path.exists():
        raise FileNotFoundError(f"Missing wide-area snapshot metadata: {path}")
    with path.open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)
    required = {
        "domains",
        "satellite_names",
        "tle_epoch_timestamps",
        "snapshot_tle_epoch_indices",
        "flow_pools",
    }
    missing = required.difference(metadata)
    if missing:
        raise ValueError(f"Wide-area metadata is missing fields: {sorted(missing)}")
    return metadata


def representative_snapshot_indices(metadata: dict) -> list[int]:
    mapping = [int(value) for value in metadata["snapshot_tle_epoch_indices"]]
    first_by_epoch = {}
    for snapshot_index, epoch_index in enumerate(mapping):
        first_by_epoch.setdefault(epoch_index, snapshot_index)
    expected = set(range(len(metadata["tle_epoch_timestamps"])))
    if set(first_by_epoch) != expected:
        raise ValueError(
            "Snapshot-to-TLE mapping does not cover every selected TLE epoch: "
            f"expected={sorted(expected)}, actual={sorted(first_by_epoch)}"
        )
    return [int(first_by_epoch[index]) for index in sorted(first_by_epoch)]


def _slant_range_km(observer: np.ndarray, satellites: np.ndarray) -> np.ndarray:
    observer_ecef = geodetic_to_ecef_km(
        observer[..., 0],
        observer[..., 1],
        observer[..., 2],
    )
    satellite_ecef = geodetic_to_ecef_km(
        satellites[..., 0],
        satellites[..., 1],
        satellites[..., 2],
    )
    return np.linalg.norm(satellite_ecef - observer_ecef, axis=-1)


def _domain_centers(metadata: dict) -> tuple[list[str], np.ndarray]:
    names = []
    centers = []
    for domain in metadata["domains"]:
        names.append(str(domain["name"]))
        center = domain["center"]
        centers.append(
            (
                float(center["longitude_deg"]),
                float(center["latitude_deg"]),
                float(center["altitude_km"]),
            )
        )
    return names, np.asarray(centers, dtype=np.float64)


def _compact_reference_centers(centers: np.ndarray, span_km: float) -> np.ndarray:
    """Compress the wide east-west centres to a reviewer-scale reference span."""
    centers = np.asarray(centers, dtype=np.float64)
    if centers.shape != (3, 3):
        raise ValueError(f"Expected three domain centres, received shape={centers.shape}")
    latitude_deg = float(centers[1, 1])
    longitude_deg = float(centers[1, 0])
    km_per_longitude_degree = 111.32 * np.cos(np.deg2rad(latitude_deg))
    if km_per_longitude_degree <= 0:
        raise ValueError(f"Invalid centre latitude: {latitude_deg}")
    longitude_span_deg = float(span_km) / km_per_longitude_degree
    reference = np.repeat(centers[1:2], 3, axis=0)
    reference[:, 0] = (
        longitude_deg - longitude_span_deg / 2.0,
        longitude_deg,
        longitude_deg + longitude_span_deg / 2.0,
    )
    return reference


def _representative_flow_nodes(metadata: dict) -> tuple[np.ndarray, np.ndarray]:
    sources = []
    destinations = []
    for role in metadata["flow_pools"]:
        source_pool = [int(value) for value in role["source_pool"]]
        destination_pool = [int(value) for value in role["destination_pool"]]
        if not source_pool or not destination_pool:
            raise ValueError(f"Empty source/destination pool for flow {role.get('flow')}")
        sources.append(source_pool[0])
        destinations.append(destination_pool[0])
    return np.asarray(sources, dtype=np.int32), np.asarray(destinations, dtype=np.int32)


def _percentile(values, percentile):
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(np.percentile(array, percentile)) if len(array) else None


def run_preflight(args: argparse.Namespace) -> dict:
    snapshot_path = Path(args.snapshot_path)
    if not snapshot_path.exists():
        raise FileNotFoundError(f"Missing wide-area snapshots: {snapshot_path}")
    metadata = load_snapshot_metadata(str(snapshot_path))
    # Snapshot files use object columns for per-node packet state and therefore
    # cannot be memory-mapped by NumPy.
    snapshots = np.load(snapshot_path, allow_pickle=True)
    representative_indices = representative_snapshot_indices(metadata)
    if args.max_epochs is not None and int(args.max_epochs) > 0:
        representative_indices = representative_indices[: int(args.max_epochs)]

    domain_names, centers = _domain_centers(metadata)
    compact_reference_centers = _compact_reference_centers(
        centers,
        float(args.compact_reference_span_km),
    )
    satellite_names = [str(value) for value in metadata["satellite_names"]]
    satellite_count = len(satellite_names)
    min_elevation_deg = float(args.min_elevation_deg)
    sources, destinations = _representative_flow_nodes(metadata)

    geometry_rows = []
    connectivity_rows = []
    elevation_spreads = []
    path_loss_spreads = []
    compact_reference_elevation_spreads = []
    compact_reference_path_loss_spreads = []
    common_counts = []
    all_reachable = True
    min_direct_alternatives = satellite_count
    min_source_satellite_candidates = satellite_count
    total_isl_edges = 0
    total_interdomain_terrestrial_edges = 0
    theoretical_min_link_delays_ms = []

    for epoch_offset, snapshot_index in enumerate(representative_indices):
        snapshot = np.asarray(snapshots[int(snapshot_index)])
        satellite_coords = np.asarray(snapshot[-satellite_count:, :3], dtype=np.float64)
        elevations = elevation_angle_deg(
            centers[:, None, 0],
            centers[:, None, 1],
            centers[:, None, 2],
            satellite_coords[None, :, 0],
            satellite_coords[None, :, 1],
            satellite_coords[None, :, 2],
        )
        slant_ranges = _slant_range_km(
            centers[:, None, :],
            satellite_coords[None, :, :],
        )
        path_losses = free_space_path_loss_db(slant_ranges)
        compact_reference_elevations = elevation_angle_deg(
            compact_reference_centers[:, None, 0],
            compact_reference_centers[:, None, 1],
            compact_reference_centers[:, None, 2],
            satellite_coords[None, :, 0],
            satellite_coords[None, :, 1],
            satellite_coords[None, :, 2],
        )
        compact_reference_slant_ranges = _slant_range_km(
            compact_reference_centers[:, None, :],
            satellite_coords[None, :, :],
        )
        compact_reference_path_losses = free_space_path_loss_db(
            compact_reference_slant_ranges
        )
        common_visible = np.all(elevations >= min_elevation_deg, axis=0)
        common_count = int(np.count_nonzero(common_visible))
        common_counts.append(common_count)

        timestamp = metadata["tle_epoch_timestamps"][epoch_offset]
        for satellite_index, satellite_name in enumerate(satellite_names):
            elevation_values = elevations[:, satellite_index]
            path_loss_values = path_losses[:, satellite_index]
            spatial_elevation_spread = float(np.max(elevation_values) - np.min(elevation_values))
            spatial_path_loss_spread = float(np.max(path_loss_values) - np.min(path_loss_values))
            if common_visible[satellite_index]:
                elevation_spreads.append(spatial_elevation_spread)
                path_loss_spreads.append(spatial_path_loss_spread)
                compact_elevation_values = compact_reference_elevations[
                    :, satellite_index
                ]
                compact_path_loss_values = compact_reference_path_losses[
                    :, satellite_index
                ]
                compact_reference_elevation_spreads.append(
                    float(
                        np.max(compact_elevation_values)
                        - np.min(compact_elevation_values)
                    )
                )
                compact_reference_path_loss_spreads.append(
                    float(
                        np.max(compact_path_loss_values)
                        - np.min(compact_path_loss_values)
                    )
                )
            row = {
                "tle_epoch_index": epoch_offset,
                "snapshot_index": int(snapshot_index),
                "timestamp": timestamp,
                "satellite_index": satellite_index,
                "satellite_name": satellite_name,
                "common_visible": bool(common_visible[satellite_index]),
                "spatial_elevation_spread_deg": spatial_elevation_spread,
                "spatial_path_loss_spread_db": spatial_path_loss_spread,
            }
            for domain_index, domain_name in enumerate(domain_names):
                row[f"elevation_{domain_name}_deg"] = float(elevations[domain_index, satellite_index])
                row[f"slant_range_{domain_name}_km"] = float(slant_ranges[domain_index, satellite_index])
                row[f"path_loss_{domain_name}_db"] = float(path_losses[domain_index, satellite_index])
            geometry_rows.append(row)

        node_types = build_node_types(snapshot, num_satellites=satellite_count)
        np.random.seed(int(args.seed) + epoch_offset)
        env = SaginRoutingEnv(
            snapshot,
            int(args.action_dim),
            node_types,
            destination_nodes=destinations,
            geometry_norm_scale=float(args.geometry_norm_scale),
            g2g_fading=False,
            min_elevation_deg=min_elevation_deg,
            allow_isl=False,
            candidate_mode="visible_satellites_first",
            candidate_order_salt="wide_area_preflight",
            candidate_order_snapshot_key=epoch_offset,
        )
        paths = compute_shortest_paths(env.link_delay, sources, destinations)
        reachable = paths is not None
        all_reachable = all_reachable and reachable
        flow_link_delays_ms = [None] * len(metadata["flow_pools"])
        if paths is not None:
            for flow_index, path in enumerate(paths):
                path_nodes = np.asarray(path, dtype=np.int32)
                path_delay = float(
                    np.sum(
                        [
                            env.link_delay[int(left), int(right)]
                            for left, right in zip(path_nodes[:-1], path_nodes[1:])
                        ]
                    )
                )
                flow_link_delays_ms[flow_index] = path_delay
                theoretical_min_link_delays_ms.append(path_delay)

        satellite_nodes = np.flatnonzero(np.asarray(node_types, dtype=np.int32) == 2)
        isl_edges = int(
            np.count_nonzero(env.adjacent[np.ix_(satellite_nodes, satellite_nodes)])
            - len(satellite_nodes)
        )
        total_isl_edges += isl_edges

        interdomain_edges = 0
        domain_ranges = [
            np.arange(
                int(domain["node_start_inclusive"]),
                int(domain["node_end_exclusive"]),
                dtype=np.int32,
            )
            for domain in metadata["domains"]
        ]
        for left_index in range(len(domain_ranges)):
            for right_index in range(left_index + 1, len(domain_ranges)):
                interdomain_edges += int(
                    np.count_nonzero(
                        env.adjacent[np.ix_(domain_ranges[left_index], domain_ranges[right_index])]
                    )
                )
        total_interdomain_terrestrial_edges += interdomain_edges

        for flow_index, role in enumerate(metadata["flow_pools"]):
            source = int(sources[flow_index])
            destination = int(destinations[flow_index])
            direct_satellites = [
                int(satellite)
                for satellite in satellite_nodes
                if env.adjacent[source, satellite] and env.adjacent[satellite, destination]
            ]
            source_candidates = env._select_candidates(source, destination)
            source_satellite_candidates = [
                int(node)
                for node in source_candidates
                if int(node_types[int(node)]) == 2
            ]
            if role["source_domain"] != role["destination_domain"]:
                min_direct_alternatives = min(min_direct_alternatives, len(direct_satellites))
                min_source_satellite_candidates = min(
                    min_source_satellite_candidates,
                    len(source_satellite_candidates),
                )
            connectivity_rows.append(
                {
                    "tle_epoch_index": epoch_offset,
                    "snapshot_index": int(snapshot_index),
                    "timestamp": timestamp,
                    "flow": flow_index,
                    "source_domain": role["source_domain"],
                    "destination_domain": role["destination_domain"],
                    "source_node": source,
                    "destination_node": destination,
                    "reachable": bool(reachable),
                    "direct_bent_pipe_alternatives": len(direct_satellites),
                    "source_satellite_candidates": len(source_satellite_candidates),
                    "candidate_count": len(source_candidates),
                    "theoretical_min_link_delay_ms": flow_link_delays_ms[flow_index],
                    "isl_edges": isl_edges,
                    "interdomain_terrestrial_edges": interdomain_edges,
                }
            )

    temporal_elevation_ranges = []
    temporal_path_loss_ranges = []
    for satellite_index in range(satellite_count):
        satellite_rows = [
            row for row in geometry_rows
            if int(row["satellite_index"]) == satellite_index and bool(row["common_visible"])
        ]
        for domain_name in domain_names:
            elevation_values = [row[f"elevation_{domain_name}_deg"] for row in satellite_rows]
            path_loss_values = [row[f"path_loss_{domain_name}_db"] for row in satellite_rows]
            if elevation_values:
                temporal_elevation_ranges.append(float(max(elevation_values) - min(elevation_values)))
                temporal_path_loss_ranges.append(float(max(path_loss_values) - min(path_loss_values)))

    thresholds = {
        "min_common_satellites": int(args.min_common_satellites),
        "min_max_spatial_elevation_spread_deg": float(args.min_spatial_elevation_spread_deg),
        "min_max_spatial_path_loss_spread_db": float(args.min_spatial_path_loss_spread_db),
        "packet_deadline_ms": float(args.packet_deadline_ms),
    }
    checks = {
        "all_epochs_common_visibility": min(common_counts, default=0) >= int(args.min_common_satellites),
        "all_representative_flows_reachable": bool(all_reachable),
        "multiple_direct_bent_pipe_alternatives": min_direct_alternatives >= int(args.min_common_satellites),
        "visible_satellites_in_source_candidates": (
            min_source_satellite_candidates >= int(args.min_common_satellites)
        ),
        "no_isl_edges": total_isl_edges == 0,
        "no_interdomain_terrestrial_edges": total_interdomain_terrestrial_edges == 0,
        "spatial_elevation_change": (
            max(elevation_spreads, default=0.0) >= float(args.min_spatial_elevation_spread_deg)
        ),
        "spatial_path_loss_change": (
            max(path_loss_spreads, default=0.0) >= float(args.min_spatial_path_loss_spread_db)
        ),
        "all_theoretical_link_paths_within_deadline": (
            bool(theoretical_min_link_delays_ms)
            and max(theoretical_min_link_delays_ms) <= float(args.packet_deadline_ms)
        ),
    }
    summary = {
        "scenario": metadata.get("scenario"),
        "snapshot_path": str(snapshot_path),
        "num_audited_tle_epochs": len(representative_indices),
        "min_elevation_deg": min_elevation_deg,
        "common_visible_satellite_count_min": min(common_counts, default=0),
        "common_visible_satellite_count_max": max(common_counts, default=0),
        "spatial_elevation_spread_deg": {
            "median": _percentile(elevation_spreads, 50),
            "p95": _percentile(elevation_spreads, 95),
            "max": max(elevation_spreads, default=None),
        },
        "spatial_path_loss_spread_db": {
            "median": _percentile(path_loss_spreads, 50),
            "p95": _percentile(path_loss_spreads, 95),
            "max": max(path_loss_spreads, default=None),
        },
        "compact_reference": {
            "span_km": float(args.compact_reference_span_km),
            "paired_common_visible_samples": len(
                compact_reference_elevation_spreads
            ),
            "spatial_elevation_spread_deg": {
                "median": _percentile(compact_reference_elevation_spreads, 50),
                "p95": _percentile(compact_reference_elevation_spreads, 95),
                "max": max(compact_reference_elevation_spreads, default=None),
            },
            "spatial_path_loss_spread_db": {
                "median": _percentile(compact_reference_path_loss_spreads, 50),
                "p95": _percentile(compact_reference_path_loss_spreads, 95),
                "max": max(compact_reference_path_loss_spreads, default=None),
            },
            "wide_to_compact_median_ratio": {
                "elevation": (
                    _percentile(elevation_spreads, 50)
                    / _percentile(compact_reference_elevation_spreads, 50)
                ),
                "path_loss": (
                    _percentile(path_loss_spreads, 50)
                    / _percentile(compact_reference_path_loss_spreads, 50)
                ),
            },
        },
        "temporal_elevation_range_deg": {
            "median": _percentile(temporal_elevation_ranges, 50),
            "min": min(temporal_elevation_ranges, default=None),
            "max": max(temporal_elevation_ranges, default=None),
        },
        "temporal_path_loss_range_db": {
            "median": _percentile(temporal_path_loss_ranges, 50),
            "min": min(temporal_path_loss_ranges, default=None),
            "max": max(temporal_path_loss_ranges, default=None),
        },
        "theoretical_min_link_delay_ms": {
            "median": _percentile(theoretical_min_link_delays_ms, 50),
            "p95": _percentile(theoretical_min_link_delays_ms, 95),
            "max": max(theoretical_min_link_delays_ms, default=None),
        },
        "min_direct_bent_pipe_alternatives": int(min_direct_alternatives),
        "min_source_satellite_candidates": int(min_source_satellite_candidates),
        "total_isl_edges": int(total_isl_edges),
        "total_interdomain_terrestrial_edges": int(total_interdomain_terrestrial_edges),
        "thresholds": thresholds,
        "checks": checks,
        "passed": bool(all(checks.values())),
    }

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    write_csv(results_dir / GEOMETRY_RESULTS_FILE, geometry_rows)
    write_csv(results_dir / CONNECTIVITY_RESULTS_FILE, connectivity_rows)
    write_json(results_dir / SUMMARY_FILE, summary)
    write_json(
        results_dir / "metadata.json",
        args_metadata(
            args,
            experiment="wide_area_geometry_preflight",
            scenario=metadata.get("scenario"),
            extra={"snapshot_metadata": metadata},
        ),
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-path", default=DEFAULT_WIDE_AREA_SNAPSHOT)
    parser.add_argument("--results-dir", default="results/wide_area/geometry_preflight")
    parser.add_argument("--action-dim", type=int, default=10)
    parser.add_argument("--geometry-norm-scale", type=float, default=67.0)
    parser.add_argument("--min-elevation-deg", type=float, default=5.0)
    parser.add_argument("--min-common-satellites", type=int, default=2)
    parser.add_argument("--min-spatial-elevation-spread-deg", type=float, default=5.0)
    parser.add_argument("--min-spatial-path-loss-spread-db", type=float, default=1.0)
    parser.add_argument("--packet-deadline-ms", type=float, default=200.0)
    parser.add_argument("--compact-reference-span-km", type=float, default=11.0)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = run_preflight(args)
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
