"""Run reproducible analyses over generated paper experiment outputs."""

from __future__ import annotations

import argparse
import sys

try:
    from _bootstrap import ensure_amg_routing_importable
except ModuleNotFoundError:

    def ensure_amg_routing_importable() -> None:
        return None


ensure_amg_routing_importable()

from amg_routing.cli_utils import run_module


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "convergence":
        run_module("amg_routing.analysis.convergence", sys.argv[2:])
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "wide-area-preflight":
        run_module("amg_routing.analysis.wide_area", sys.argv[2:])
        return

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("convergence")
    sub.add_parser("wide-area-preflight")
    args, extra = parser.parse_known_args()

    if args.command == "convergence":
        run_module("amg_routing.analysis.convergence", list(extra))
        return
    if args.command == "wide-area-preflight":
        run_module("amg_routing.analysis.wide_area", list(extra))
        return


if __name__ == "__main__":
    main()
