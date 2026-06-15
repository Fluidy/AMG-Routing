"""Plot Poisson-arrival-rate sweep results."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from amg_routing.algorithms.registry import PUBLIC_MAIN_ALGORITHMS
from amg_routing.names import (
    canonical_algorithm,
)
from amg_routing.plotting.quicklook_style import (
    QUICKLOOK_CDF_FIGSIZE,
    add_quicklook_legend,
    configure_quicklook_matplotlib,
    quicklook_label,
    quicklook_line_kwargs,
    save_quicklook_figure,
    style_quicklook_axes,
)
from amg_routing.results import read_csv


ALG_ORDER = list(PUBLIC_MAIN_ALGORITHMS)


def safe_print(text: str) -> None:
    """Print paths robustly on Windows consoles with non-UTF-8 code pages."""
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "utf-8"
        safe_text = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
        print(safe_text, flush=True)


def find_summary_csv(results_dir: Path) -> Path:
    candidates = (
        results_dir / "summary.csv",
        results_dir / "lambda_sweep_summary" / "summary.csv",
        results_dir / "lambda_sweep_summary.csv",
        results_dir / "lambda_sweep_summary" / "lambda_sweep_summary.csv",
    )
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Cannot find lambda-sweep summary CSV. Checked: "
        + ", ".join(str(path) for path in candidates)
    )


def default_output_dir(results_dir: Path) -> Path:
    summary_dir = results_dir / "lambda_sweep_summary"
    return summary_dir if summary_dir.exists() else results_dir


def lambda_value(row: dict) -> float:
    for key in ("lambda_rate", "sweep_value", "lambda"):
        value = row.get(key)
        if value not in (None, ""):
            return float(value)
    raise KeyError(f"Missing lambda column in row: {row}")


def normalize_rows(rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    if "algorithm" not in rows[0]:
        raise ValueError("Lambda-sweep summary must use the standard long schema with an 'algorithm' column.")
    out = []
    for row in rows:
        normalized = dict(row)
        normalized["algorithm"] = canonical_algorithm(row["algorithm"])
        normalized["lambda_rate"] = lambda_value(row)
        out.append(normalized)
    return out


def metric_table(rows: list[dict], metric: str) -> tuple[list[float], dict[str, list[float]]]:
    lambdas = sorted({lambda_value(row) for row in rows})
    values = {alg: {lam: np.nan for lam in lambdas} for alg in ALG_ORDER}
    for row in rows:
        alg = canonical_algorithm(row.get("algorithm", ""))
        if alg not in values:
            continue
        raw_value = row.get(metric)
        if raw_value in (None, ""):
            continue
        values[alg][lambda_value(row)] = float(raw_value)
    return lambdas, {alg: [values[alg][lam] for lam in lambdas] for alg in ALG_ORDER}


def padded_ylim(series_by_alg: dict[str, list[float]], *, lower: float | None = None) -> tuple[float, float] | None:
    values = np.asarray([value for series in series_by_alg.values() for value in series], dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return None

    y_min = float(np.min(values))
    y_max = float(np.max(values))
    span = max(y_max - y_min, 1.0)
    pad = max(0.08 * span, 0.25)
    lo = y_min - pad if lower is None else min(lower, y_min - pad)
    hi = y_max + pad
    if lower is not None:
        lo = lower
    return lo, hi


def plot_metric(rows: list[dict], metric: str, ylabel: str, out_prefix: Path, *, lower: float | None = None) -> None:
    lambdas, series_by_alg = metric_table(rows, metric)
    if not lambdas:
        raise ValueError("No lambda values found for plotting.")

    fig, ax = plt.subplots(figsize=QUICKLOOK_CDF_FIGSIZE)
    for alg in ALG_ORDER:
        series = np.asarray(series_by_alg[alg], dtype=float)
        if not np.isfinite(series).any():
            continue
        ax.plot(
            lambdas,
            series,
            label=quicklook_label(alg),
            **quicklook_line_kwargs(alg, marker=True),
        )

    ax.set_xlabel("Poisson arrival rate $\\lambda$", labelpad=10)
    ax.set_ylabel(ylabel)
    ax.set_xlim([min(lambdas), max(lambdas)])
    ax.set_xticks(lambdas)

    ylim = padded_ylim(series_by_alg, lower=lower)
    if ylim is not None:
        ax.set_ylim(ylim)

    add_quicklook_legend(ax)
    style_quicklook_axes(ax)

    try:
        save_quicklook_figure(fig, out_prefix)
    except Exception as exc:
        safe_print(f"[WARN] Failed to save {out_prefix}.png: {exc}")
    finally:
        plt.close(fig)


def plot_lambda_sweep_from_rows(rows: list[dict], output_dir: Path) -> None:
    rows = normalize_rows(rows)
    plot_metric(
        rows,
        "delay_mean",
        "Average E2E delay (ms)",
        output_dir / "delay_with_different_lambda_auto",
        lower=0.0,
    )
    plot_metric(
        rows,
        "throughput_mean",
        "Average throughput (Mbps)",
        output_dir / "throughput_with_different_lambda_auto",
    )


def main() -> None:
    configure_quicklook_matplotlib()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results/test/lambda_sweep")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    summary_csv = find_summary_csv(results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir(results_dir)
    plot_lambda_sweep_from_rows(read_csv(summary_csv), output_dir)
    safe_print(f"[OK] Lambda-sweep figures saved in {output_dir}")


if __name__ == "__main__":
    main()
