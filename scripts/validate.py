"""Validate and select checkpoints for paper experiments."""

from __future__ import annotations

import argparse

try:
    from _bootstrap import ensure_amg_routing_importable
except ModuleNotFoundError:
    def ensure_amg_routing_importable() -> None:
        return None

ensure_amg_routing_importable()

from amg_routing.algorithms.ablations import PUBLIC_ABLATION_VARIANTS
from amg_routing.cli_utils import DEFAULT_RESULTS_ROOT, run_module_with_defaults
from amg_routing.paper_defaults import ABLATION_CHECKPOINT_DIR, PAPER_DEFAULT_CHECKPOINT_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("unified")

    sub.add_parser("scenario")

    p_scale = sub.add_parser("scale")
    p_scale.add_argument("--scale", type=int, choices=[1, 2, 3, 4, 5], required=False)

    p_ablation = sub.add_parser("ablation")
    p_ablation.add_argument("--variants", nargs="+", choices=PUBLIC_ABLATION_VARIANTS, default=None)

    sub.add_parser(
        "wide-area",
        help="Validate and select wide-area checkpoints on held-out TLE epochs.",
    )

    args, extra = parser.parse_known_args()

    if args.command == "unified":
        run_module_with_defaults(
            "amg_routing.validation.unified",
            extra,
            ("--checkpoint-dir", PAPER_DEFAULT_CHECKPOINT_DIR),
            ("--output-dir", f"{DEFAULT_RESULTS_ROOT}/validation/unified"),
            ("--force-cpu",),
        )
        return

    if args.command == "scenario":
        run_module_with_defaults(
            "amg_routing.validation.scenario",
            extra,
            ("--checkpoint-dir", PAPER_DEFAULT_CHECKPOINT_DIR),
            ("--output-dir", f"{DEFAULT_RESULTS_ROOT}/validation/scenario"),
            ("--force-cpu",),
        )
        return

    if args.command == "scale":
        module_args = list(extra)
        if args.scale is not None:
            module_args = ["--scales", args.scale] + module_args
            default_output = f"{DEFAULT_RESULTS_ROOT}/validation/scale_{args.scale}x"
        else:
            default_output = f"{DEFAULT_RESULTS_ROOT}/validation/scale_generalization"
        run_module_with_defaults(
            "amg_routing.validation.scale",
            module_args,
            ("--checkpoint-dir", PAPER_DEFAULT_CHECKPOINT_DIR),
            ("--output-dir", default_output),
            ("--geometry-norm-scale", "auto"),
            ("--force-cpu",),
        )
        return

    if args.command == "ablation":
        if not args.variants:
            parser.error("ablation requires --variants")
        module_args = ["--variants"] + list(args.variants) + list(extra)
        run_module_with_defaults(
            "amg_routing.validation.ablation",
            module_args,
            ("--checkpoint-dir", ABLATION_CHECKPOINT_DIR),
            ("--output-dir", f"{DEFAULT_RESULTS_ROOT}/validation/ablation_1x"),
            ("--force-cpu",),
        )
        return

    if args.command == "wide-area":
        run_module_with_defaults(
            "amg_routing.validation.wide_area",
            extra,
            ("--output-dir", f"{DEFAULT_RESULTS_ROOT}/validation/wide_area_600km_stratified"),
            ("--train-results-dir", f"{DEFAULT_RESULTS_ROOT}/train/wide_area_600km_stratified"),
            ("--snapshot-path", "data/snapshots/sagin_wide_area_600km_stratified.npy"),
        )
        return


if __name__ == "__main__":
    main()
