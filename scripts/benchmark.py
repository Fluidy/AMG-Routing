"""Run lightweight benchmark utilities for paper experiments."""

from __future__ import annotations

import argparse

try:
    from _bootstrap import ensure_amg_routing_importable
except ModuleNotFoundError:
    def ensure_amg_routing_importable() -> None:
        return None

ensure_amg_routing_importable()

from amg_routing.cli_utils import DEFAULT_RESULTS_ROOT, run_module_with_defaults


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("inference-latency", help="Measure per-decision policy inference latency.")

    args, extra = parser.parse_known_args()

    if args.command == "inference-latency":
        run_module_with_defaults(
            "amg_routing.benchmark.inference_latency",
            extra,
            ("--results-dir", f"{DEFAULT_RESULTS_ROOT}/benchmark/inference_latency"),
            ("--force-cpu",),
        )


if __name__ == "__main__":
    main()
