"""Run paper experiment tests."""

from __future__ import annotations

import argparse

try:
    from _bootstrap import ensure_amg_routing_importable
except ModuleNotFoundError:
    def ensure_amg_routing_importable() -> None:
        return None

ensure_amg_routing_importable()

from amg_routing.cli_utils import (
    DEFAULT_RESULTS_ROOT,
    append_default_options,
    normalize_main_file_path,
    option_value,
    print_plot_command,
    run_module,
    run_module_with_defaults,
)
from amg_routing.paper_defaults import (
    scale_amg_random_id_ckpt,
    scale_dqn_wo_mac_random_id_ckpt,
    scale_gat_nope_wo_mac_random_id_ckpt,
)


def split_remainder(args: list[str], marker: str = "--extra-args") -> tuple[list[str], list[str]]:
    """Split wrapper-owned arguments from argparse REMAINDER arguments."""
    if marker not in args:
        return list(args), []
    idx = args.index(marker)
    return list(args[:idx]), list(args[idx:])


def append_selected_checkpoint(args: list[str], selected_checkpoints) -> None:
    if selected_checkpoints:
        args.extend(["--selected-checkpoints", selected_checkpoints])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ["default", "default-cdf", "uav-lissajous"]:
        p_default = sub.add_parser(name)
        p_default.add_argument(
            "--selected-checkpoints",
            default=None,
            help="selected_checkpoints JSON produced by validation; forwarded to default-CDF style evaluation.",
        )

    p_lambda = sub.add_parser("lambda-sweep")
    p_lambda.add_argument(
        "--selected-checkpoints",
        default=None,
        help="selected_checkpoints JSON produced by validation; forwarded to each lambda child run.",
    )
    for name in ["hello-jitter", "mmpp"]:
        p_selected = sub.add_parser(name)
        p_selected.add_argument(
            "--selected-checkpoints",
            default=None,
            help="selected_checkpoints JSON produced by validation; forwarded to the evaluation command.",
        )
    p_ablation = sub.add_parser("ablation")
    p_ablation.add_argument(
        "--selected-checkpoints",
        default=None,
        help="selected_checkpoints JSON produced by validation; forwarded to ablation evaluation.",
    )
    sub.add_parser("multiseed", add_help=False)
    p_wide = sub.add_parser("wide-area")
    p_wide.add_argument(
        "--selected-checkpoints",
        default=None,
        help="selected_checkpoints JSON produced by validation; forwarded to wide-area evaluation.",
    )

    p_scale_gen = sub.add_parser("scale-generalization")
    p_scale_gen.add_argument("--scale", type=int, nargs="+", choices=[1, 2, 3], required=True)

    p_scale_matched = sub.add_parser("scale-matched")
    p_scale_matched.add_argument("--scale", type=int, choices=[2, 3, 4, 5], required=True)

    p_density = sub.add_parser("density")
    p_density.add_argument("kind", nargs="?", choices=["satellite", "uav", "ground"])
    p_density.add_argument("--kind", dest="kind_opt", choices=["satellite", "uav", "ground"])

    args, extra = parser.parse_known_args()

    if args.command == "multiseed":
        run_module_with_defaults("amg_routing.evaluation.multiseed", extra)
        return

    if args.command == "wide-area":
        module_args = list(extra)
        append_selected_checkpoint(module_args, args.selected_checkpoints)
        run_module_with_defaults(
            "amg_routing.evaluation.wide_area",
            module_args,
            ("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/wide_area_600km"),
            ("--lambda-rates", 50, 100, 150, 200),
            ("--force-cpu",),
        )
        return

    if args.command in ("default", "default-cdf"):
        module_args = list(extra)
        append_selected_checkpoint(module_args, args.selected_checkpoints)
        default_results_dir = f"{DEFAULT_RESULTS_ROOT}/test/default_cdf"
        run_module_with_defaults(
            "amg_routing.evaluation.default",
            module_args,
            ("--results-dir", default_results_dir),
            ("--lambda-rate", 100),
            ("--initial-mode", "poisson"),
            ("--seed", 2026),
            ("--force-cpu",),
        )
        print_plot_command("default-cdf", option_value(module_args, "--results-dir", default_results_dir))
        return

    if args.command == "uav-lissajous":
        module_args = list(extra)
        append_selected_checkpoint(module_args, args.selected_checkpoints)
        default_results_dir = f"{DEFAULT_RESULTS_ROOT}/test/uav_lissajous"
        run_module_with_defaults(
            "amg_routing.evaluation.default",
            module_args,
            ("--results-dir", default_results_dir),
            ("--snapshot-path", "data/snapshots/sagin_lissajous_1x.npy"),
            ("--lambda-rate", 100),
            ("--initial-mode", "poisson"),
            ("--seed", 2026),
            ("--force-cpu",),
        )
        print_plot_command("uav-lissajous", option_value(module_args, "--results-dir", default_results_dir))
        return

    if args.command == "lambda-sweep":
        normalize_main_file_path()
        module_args, remainder_args = split_remainder(list(extra))
        forwarded_args = []
        append_selected_checkpoint(forwarded_args, args.selected_checkpoints)
        append_default_options(
            module_args,
            ("--base-results-dir", f"{DEFAULT_RESULTS_ROOT}/test/lambda_sweep"),
            ("--test-script", "scripts/test.py"),
            ("--force-cpu",),
        )
        if remainder_args:
            module_args.extend(remainder_args)
            module_args.extend(forwarded_args)
        elif forwarded_args:
            module_args.extend(["--extra-args", *forwarded_args])
        run_module("amg_routing.evaluation.lambda_sweep", module_args)
        return

    if args.command == "hello-jitter":
        module_args = list(extra)
        append_selected_checkpoint(module_args, args.selected_checkpoints)
        run_module_with_defaults(
            "amg_routing.evaluation.hello_jitter",
            module_args,
            ("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/hello_jitter"),
            ("--lambda-rate", 100),
            ("--initial-mode", "poisson"),
            ("--force-cpu",),
        )
        return

    if args.command == "mmpp":
        module_args = list(extra)
        append_selected_checkpoint(module_args, args.selected_checkpoints)
        run_module_with_defaults(
            "amg_routing.evaluation.mmpp",
            module_args,
            ("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/mmpp"),
            ("--force-cpu",),
        )
        return

    if args.command == "ablation":
        module_args = list(extra)
        append_selected_checkpoint(module_args, args.selected_checkpoints)
        run_module_with_defaults(
            "amg_routing.evaluation.ablation",
            module_args,
            ("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/ablation_1x"),
            ("--lambda-rate", 100),
            ("--initial-mode", "poisson"),
            ("--force-cpu",),
        )
        return

    if args.command == "scale-generalization":
        scales = [int(s) for s in args.scale]
        module_args = ["--scales"] + scales + list(extra)
        if len(scales) == 1:
            default_dir = f"{DEFAULT_RESULTS_ROOT}/test/scale_generalization/scale_{scales[0]}x"
        else:
            default_dir = f"{DEFAULT_RESULTS_ROOT}/test/scale_generalization"
        run_module_with_defaults(
            "amg_routing.evaluation.scale",
            module_args,
            ("--results-dir", default_dir),
            ("--lambda-rate", 100),
            ("--initial-mode", "poisson"),
            ("--geometry-norm-scale", "auto"),
            ("--force-cpu",),
        )
        return

    if args.command == "scale-matched":
        scale = int(args.scale)
        module_args = ["--scales", scale] + list(extra)
        run_module_with_defaults(
            "amg_routing.evaluation.scale",
            module_args,
            ("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/scale_matched_{scale}x"),
            ("--lambda-rate", 100),
            ("--initial-mode", "poisson"),
            ("--geometry-norm-scale", "auto"),
            ("--dqn-wo-mac-random-id-ckpt", scale_dqn_wo_mac_random_id_ckpt(scale)),
            ("--amg-random-id-ckpt", scale_amg_random_id_ckpt(scale)),
            ("--gat-nope-wo-mac-random-id-ckpt", scale_gat_nope_wo_mac_random_id_ckpt(scale)),
            ("--force-cpu",),
        )
        return

    if args.command == "density":
        module_args = list(extra)
        density_kind = args.kind or args.kind_opt
        if density_kind is None:
            parser.error("density requires a kind: satellite, uav, or ground")
        if density_kind == "satellite":
            run_module_with_defaults(
                "amg_routing.evaluation.density_satellite",
                module_args,
                ("--lambda-rate", 100),
                ("--initial-mode", "poisson"),
                ("--force-cpu",),
                ("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/density_satellite"),
                ("--satellite-counts", 1, 2, 3),
            )
        elif density_kind == "uav":
            run_module_with_defaults(
                "amg_routing.evaluation.density_uav",
                module_args,
                ("--lambda-rate", 100),
                ("--initial-mode", "poisson"),
                ("--force-cpu",),
                ("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/density_uav"),
                ("--uav-counts", 2, 4, 8),
            )
        else:
            run_module_with_defaults(
                "amg_routing.evaluation.density_ground",
                module_args,
                ("--lambda-rate", 100),
                ("--initial-mode", "poisson"),
                ("--force-cpu",),
                ("--results-dir", f"{DEFAULT_RESULTS_ROOT}/test/density_ground"),
                ("--ground-counts", 2, 4, 8),
            )


if __name__ == "__main__":
    main()
