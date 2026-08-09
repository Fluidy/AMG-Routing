"""Create paper experiment figures from generated CSV/NumPy outputs."""

from __future__ import annotations

import argparse

try:
    from _bootstrap import ensure_amg_routing_importable
except ModuleNotFoundError:
    def ensure_amg_routing_importable() -> None:
        return None

ensure_amg_routing_importable()

from amg_routing.cli_utils import DEFAULT_RESULTS_ROOT, run_module_with_defaults
from amg_routing.paper_defaults import PAPER_DEFAULT_TRAIN_DIR


PLOT_COMMANDS = {
    "default-cdf": (
        "amg_routing.plotting.default_cdf",
        (("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/default_cdf"),),
    ),
    "uav-lissajous": (
        "amg_routing.plotting.default_cdf",
        (("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/uav_lissajous"),),
    ),
    "lambda-sweep": (
        "amg_routing.plotting.lambda_sweep",
        (("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/lambda_sweep"),),
    ),
    "scale": (
        "amg_routing.plotting.scale",
        (("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/scale_generalization"),),
    ),
    "ablation": (
        "amg_routing.plotting.ablation",
        (("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/ablation_1x"),),
    ),
    "hello-jitter": (
        "amg_routing.plotting.hello_jitter",
        (("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/hello_jitter"),),
    ),
    "paper-hello-jitter": (
        "amg_routing.plotting.hello_jitter",
        (("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/hello_jitter"), ("--paper-style",)),
    ),
    "mmpp": (
        "amg_routing.plotting.mmpp",
        (("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/mmpp"),),
    ),
    "paper-mmpp": (
        "amg_routing.plotting.mmpp",
        (("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/mmpp_multiseed"), ("--paper-style",)),
    ),
    "training": (
        "amg_routing.plotting.training",
        (("--results-dir", PAPER_DEFAULT_TRAIN_DIR),),
    ),
    "paper-main": ("amg_routing.plotting.paper_main", ()),
    "topology-generalization": ("amg_routing.plotting.topology_generalization", ()),
    "scale-convergence": ("amg_routing.plotting.scale_convergence", ()),
    "scale-matched-test": ("amg_routing.plotting.scale_matched_test", ()),
    "response-lissajous": ("amg_routing.plotting.response_lissajous", ()),
    "paper-ablation": ("amg_routing.plotting.response_ablation", ()),
    "wide-area-cdf": (
        "amg_routing.plotting.wide_area_cdf",
        (
            (
                "--results-dir",
                f"{DEFAULT_RESULTS_ROOT}/test/wide_area_600km_nonsaturated",
            ),
        ),
    ),
}

DENSITY_PLOT_COMMANDS = {
    "satellite": (
        "amg_routing.plotting.density_satellite",
        (("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/density_satellite"),),
    ),
    "uav": (
        "amg_routing.plotting.density_uav",
        (("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/density_uav"),),
    ),
    "ground": (
        "amg_routing.plotting.density_ground",
        (("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/density_ground"),),
    ),
}

DENSITY_ALIASES = {
    f"density-{kind}": kind
    for kind in DENSITY_PLOT_COMMANDS
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for name in [*PLOT_COMMANDS, *DENSITY_ALIASES]:
        sub.add_parser(name)

    p_density = sub.add_parser("density")
    p_density.add_argument("kind", nargs="?", choices=["satellite", "uav", "ground"])
    p_density.add_argument("--kind", dest="kind_opt", choices=["satellite", "uav", "ground"])

    args, extra = parser.parse_known_args()

    if args.command in PLOT_COMMANDS:
        module, defaults = PLOT_COMMANDS[args.command]
        run_module_with_defaults(module, extra, *defaults)
        return

    if args.command == "density":
        density_kind = args.kind or args.kind_opt
        if density_kind is None:
            parser.error("density requires a kind: satellite, uav, or ground")
    else:
        density_kind = DENSITY_ALIASES[args.command]

    module, defaults = DENSITY_PLOT_COMMANDS[density_kind]
    run_module_with_defaults(module, extra, *defaults)


if __name__ == "__main__":
    main()
