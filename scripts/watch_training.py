"""Live Streamlit dashboard for partially completed training runs."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from _bootstrap import ensure_amg_routing_importable
except ModuleNotFoundError:
    def ensure_amg_routing_importable() -> None:
        return None

ensure_amg_routing_importable()

from amg_routing.algorithms.ablations import PUBLIC_ABLATION_ALGORITHMS  # noqa: E402
from amg_routing.algorithms.registry import PUBLIC_MAIN_ALGORITHMS  # noqa: E402
from amg_routing.names import (  # noqa: E402
    AMG_RANDOM_ID,
    AMG_SYNC_RANDOM_ID,
    AMG_TOPOLOGY_ONLY_RANDOM_ID,
    AMG_WO_MAC_RANDOM_ID,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    SHORTEST_PATH,
    canonical_algorithm,
    display_name,
)
from amg_routing.paper_defaults import PAPER_DEFAULT_TRAIN_DIR  # noqa: E402


METRICS = {
    "return": "Average E2E delay (ms)",
    "throughput": "Throughput",
    "packet_loss_rate": "Packet loss rate",
    "average_queue_delay": "Queueing delay (ms)",
    "average_back_delay": "Backoff delay (ms)",
    "average_link_delay": "Link delay (ms)",
    "loss": "Training loss",
}

DEFAULT_METRICS = ["return", "throughput", "packet_loss_rate"]
PLOT_ORDER = list(dict.fromkeys([*PUBLIC_MAIN_ALGORITHMS, *PUBLIC_ABLATION_ALGORITHMS]))
STYLE = {
    SHORTEST_PATH: "#d62728",
    DQN_WO_MAC_RANDOM_ID: "#08519c",
    GAT_NO_PE_RANDOM_ID: "#c51b7d",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "#00441b",
    AMG_RANDOM_ID: "#b2182b",
    AMG_WO_MAC_RANDOM_ID: "#00441b",
    AMG_TOPOLOGY_ONLY_RANDOM_ID: "#756bb1",
    AMG_SYNC_RANDOM_ID: "#7a0177",
}
CUSTOM_STYLE_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]

NUMPY_READ_IN_PROGRESS_ERRORS = (
    EOFError,
    FileNotFoundError,
    OSError,
    ValueError,
    pickle.UnpicklingError,
    zipfile.BadZipFile,
)


@dataclass(frozen=True)
class RunSeries:
    algorithm: str
    metric: str
    model_id: int | None
    values: np.ndarray
    path: Path
    modified_at: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=PAPER_DEFAULT_TRAIN_DIR)
    parser.add_argument("--refresh-seconds", type=int, default=30)
    parser.add_argument("--window", type=int, default=1)
    parser.add_argument("--band", choices=["sem", "std", "none"], default="sem")
    parser.add_argument("--max-episode", type=int, default=0)
    parser.add_argument("--metrics", nargs="*", choices=tuple(METRICS), default=None)
    parser.add_argument("--algorithms", nargs="*", default=None)
    args, _ = parser.parse_known_args()
    return args


def safe_load_array(path: Path) -> np.ndarray | None:
    try:
        data = np.load(path, allow_pickle=True)
    except NUMPY_READ_IN_PROGRESS_ERRORS:
        return None

    try:
        arr = np.asarray(data, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None

    if arr.size == 0:
        return None
    return arr


def safe_load_summary(path: Path) -> list[np.ndarray]:
    try:
        data = np.load(path, allow_pickle=True)
    except NUMPY_READ_IN_PROGRESS_ERRORS:
        return []

    runs = []
    try:
        for item in data:
            try:
                arr = np.asarray(item, dtype=float).reshape(-1)
            except (TypeError, ValueError):
                continue
            if arr.size:
                runs.append(arr)
    except (pickle.UnpicklingError, EOFError, OSError):
        return []
    return runs


def safe_modified_time(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def load_run_files(results_dir: Path, metric: str, algorithm: str) -> list[RunSeries]:
    metric_dir = results_dir / metric
    if not metric_dir.exists():
        return []

    pattern = re.compile(rf"^{re.escape(algorithm)}(\d+)\.npy$")
    runs = []
    for path in metric_dir.glob("*.npy"):
        match = pattern.match(path.name)
        if not match:
            continue
        values = safe_load_array(path)
        if values is None:
            continue
        runs.append(
            RunSeries(
                algorithm=algorithm,
                metric=metric,
                model_id=int(match.group(1)),
                values=values,
                path=path,
                modified_at=safe_modified_time(path),
            )
        )
    return sorted(runs, key=lambda item: (item.model_id is None, item.model_id or 0))


def load_summary_runs(results_dir: Path, metric: str, algorithm: str) -> list[RunSeries]:
    path = results_dir / f"{metric}_sum_{algorithm}.npy"
    arrays = safe_load_summary(path)
    if not arrays:
        return []

    modified_at = safe_modified_time(path)
    return [
        RunSeries(
            algorithm=algorithm,
            metric=metric,
            model_id=index,
            values=arr,
            path=path,
            modified_at=modified_at,
        )
        for index, arr in enumerate(arrays, start=1)
    ]


def load_runs(results_dir: Path, metric: str, algorithm: str) -> list[RunSeries]:
    runs = load_run_files(results_dir, metric, algorithm)
    if runs:
        return runs
    return load_summary_runs(results_dir, metric, algorithm)


def add_unique(items: list[str], item: str) -> None:
    if item and item not in items:
        items.append(item)


def algorithm_label(algorithm: str) -> str:
    return display_name(algorithm, short=True)


def algorithm_color(algorithm: str) -> str:
    if algorithm in STYLE:
        return STYLE[algorithm]
    index = sum(ord(char) for char in algorithm) % len(CUSTOM_STYLE_PALETTE)
    return CUSTOM_STYLE_PALETTE[index]


def discover_config_algorithms(results_dir: Path) -> list[str]:
    path = results_dir / "config.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    found = []
    for item in data.get("variants", []):
        if isinstance(item, dict):
            add_unique(found, str(item.get("name", "")))
        else:
            add_unique(found, str(item))
    for item in data.get("algorithms", []):
        add_unique(found, str(item))
    return found


def discover_algorithms(results_dir: Path) -> list[str]:
    found = []
    config_algorithms = discover_config_algorithms(results_dir)
    for algorithm in config_algorithms:
        add_unique(found, algorithm)

    for algorithm in PLOT_ORDER:
        for metric in METRICS:
            if load_runs(results_dir, metric, algorithm):
                add_unique(found, algorithm)
                break

    for metric in METRICS:
        summary_prefix = f"{metric}_sum_"
        for path in sorted(results_dir.glob(f"{summary_prefix}*.npy")):
            add_unique(found, path.stem[len(summary_prefix):])

        metric_dir = results_dir / metric
        if metric_dir.exists():
            for path in sorted(metric_dir.glob("*.npy")):
                matched_known = False
                for algorithm in sorted(found, key=len, reverse=True):
                    if re.match(rf"^{re.escape(algorithm)}\d+\.npy$", path.name):
                        matched_known = True
                        break
                if matched_known:
                    continue
                if config_algorithms:
                    continue
                match = re.match(r"^(.+?)(\d+)\.npy$", path.name)
                if match:
                    add_unique(found, match.group(1))
    return found


def discover_metrics(results_dir: Path, algorithms: list[str]) -> list[str]:
    found = []
    for metric in METRICS:
        if any(load_runs(results_dir, metric, algorithm) for algorithm in algorithms):
            found.append(metric)
    return found


def runs_to_matrix(runs: list[RunSeries], max_episode: int = 0) -> np.ndarray:
    if not runs:
        return np.empty((0, 0), dtype=float)

    length = max(len(run.values) for run in runs)
    if max_episode > 0:
        length = min(length, max_episode)

    matrix = np.full((len(runs), length), np.nan, dtype=float)
    for row, run in enumerate(runs):
        values = run.values[:length]
        matrix[row, : len(values)] = values
    return matrix


def rolling_mean(matrix: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or matrix.size == 0:
        return matrix

    out = np.full_like(matrix, np.nan, dtype=float)
    for row_idx, row in enumerate(matrix):
        valid = np.isfinite(row).astype(float)
        values = np.where(np.isfinite(row), row, 0.0)
        value_cumsum = np.concatenate(([0.0], np.cumsum(values)))
        count_cumsum = np.concatenate(([0.0], np.cumsum(valid)))
        for col in range(row.size):
            start = max(0, col + 1 - window)
            total = value_cumsum[col + 1] - value_cumsum[start]
            count = count_cumsum[col + 1] - count_cumsum[start]
            if count > 0:
                out[row_idx, col] = total / count
    return out


def aggregate(matrix: np.ndarray, band: str) -> dict[str, np.ndarray]:
    if matrix.size == 0:
        empty = np.asarray([], dtype=float)
        return {"mean": empty, "lower": empty, "upper": empty, "count": empty}

    finite = np.isfinite(matrix)
    count = finite.sum(axis=0)
    sums = np.where(finite, matrix, 0.0).sum(axis=0)
    mean = np.divide(sums, count, out=np.full(matrix.shape[1], np.nan), where=count > 0)

    spread = np.zeros_like(mean)
    if band != "none":
        centered = np.where(finite, matrix - mean, 0.0)
        denom = np.maximum(count - 1, 1)
        std = np.sqrt((centered * centered).sum(axis=0) / denom)
        std[count <= 1] = 0.0
        spread = std / np.sqrt(np.maximum(count, 1)) if band == "sem" else std

    return {
        "mean": mean,
        "lower": mean - spread,
        "upper": mean + spread,
        "count": count.astype(float),
    }


def metric_progress_rows(results_dir: Path, algorithms: list[str], metrics: list[str]) -> list[dict[str, object]]:
    rows = []
    for algorithm in algorithms:
        seen_ids = set()
        for metric in metrics:
            for run in load_runs(results_dir, metric, algorithm):
                key = (algorithm, run.model_id)
                if key in seen_ids:
                    continue
                seen_ids.add(key)
                rows.append(
                    {
                        "algorithm": algorithm_label(algorithm),
                        "model_id": run.model_id,
                        "episodes": int(len(run.values)),
                        "latest_metric": metric,
                        "last_modified": time.strftime(
                            "%Y-%m-%d %H:%M:%S",
                            time.localtime(run.modified_at),
                        ),
                        "file": str(run.path).replace("\\", "/"),
                    }
                )
    return sorted(rows, key=lambda row: (str(row["algorithm"]), int(row["model_id"] or 0)))


def set_auto_refresh(st, refresh_seconds: int, enabled: bool) -> None:
    if not enabled or refresh_seconds <= 0:
        return
    st.components.v1.html(
        f"""
        <script>
        window.setTimeout(function() {{
            window.parent.location.reload();
        }}, {int(refresh_seconds) * 1000});
        </script>
        """,
        height=0,
    )


def try_import_plotly():
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None
    return go


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    value = hex_color.lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def draw_plotly_chart(st, go, title: str, ylabel: str, series: dict[str, dict[str, np.ndarray]]) -> None:
    fig = go.Figure()
    for algorithm, data in series.items():
        mean = data["mean"]
        if mean.size == 0:
            continue
        x = np.arange(1, mean.size + 1)
        color = algorithm_color(algorithm)
        visible = np.isfinite(mean)
        if not np.any(visible):
            continue

        lower = data["lower"]
        upper = data["upper"]
        if np.any(np.isfinite(lower)) and np.any(lower != upper):
            band_x = np.concatenate([x[visible], x[visible][::-1]])
            band_y = np.concatenate([upper[visible], lower[visible][::-1]])
            fig.add_trace(
                go.Scatter(
                    x=band_x,
                    y=band_y,
                    fill="toself",
                    fillcolor=hex_to_rgba(color, 0.18),
                    line={"color": "rgba(255,255,255,0)"},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        fig.add_trace(
            go.Scatter(
                x=x[visible],
                y=mean[visible],
                mode="lines",
                name=algorithm_label(algorithm),
                line={"color": color, "width": 2.4},
                customdata=data["count"][visible],
                hovertemplate="Episode %{x}<br>"
                + f"{ylabel}: "
                + "%{y:.6g}<br>"
                + "MC count: %{customdata:.0f}<extra></extra>",
            )
        )

    fig.update_layout(
        title=title,
        height=430,
        margin={"l": 30, "r": 20, "t": 50, "b": 30},
        hovermode="x unified",
        xaxis_title="Episode",
        yaxis_title=ylabel,
        legend_title=None,
    )
    st.plotly_chart(fig, use_container_width=True)


def draw_matplotlib_chart(st, title: str, ylabel: str, series: dict[str, dict[str, np.ndarray]]) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for algorithm, data in series.items():
        mean = data["mean"]
        if mean.size == 0:
            continue
        x = np.arange(1, mean.size + 1)
        color = algorithm_color(algorithm)
        visible = np.isfinite(mean)
        if not np.any(visible):
            continue
        lower = data["lower"]
        upper = data["upper"]
        ax.plot(x[visible], mean[visible], label=algorithm_label(algorithm), color=color, linewidth=2)
        if np.any(np.isfinite(lower)) and np.any(lower != upper):
            ax.fill_between(x[visible], lower[visible], upper[visible], color=color, alpha=0.18)
    ax.set_title(title)
    ax.set_xlabel("Episode")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.35)
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


def draw_sample_count_chart(st, go, series: dict[str, dict[str, np.ndarray]]) -> None:
    if go is None:
        return
    fig = go.Figure()
    for algorithm, data in series.items():
        count = data["count"]
        if count.size == 0:
            continue
        x = np.arange(1, count.size + 1)
        fig.add_trace(
            go.Scatter(
                x=x,
                y=count,
                mode="lines",
                name=algorithm_label(algorithm),
                line={"color": algorithm_color(algorithm), "width": 1.8},
            )
        )
    fig.update_layout(
        title="MC count per episode",
        height=260,
        margin={"l": 30, "r": 20, "t": 45, "b": 30},
        xaxis_title="Episode",
        yaxis_title="MC count",
        legend_title=None,
    )
    st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    args = parse_args()

    import pandas as pd
    import streamlit as st

    go = try_import_plotly()
    st.set_page_config(page_title="Training Watch", layout="wide")

    st.title("Training Watch")
    with st.sidebar:
        results_dir_text = st.text_input("Results directory", value=args.results_dir)
        results_dir = Path(results_dir_text)
        refresh_seconds = st.number_input("Refresh seconds", min_value=0, max_value=3600, value=max(0, args.refresh_seconds))
        auto_refresh = st.checkbox("Auto refresh", value=args.refresh_seconds > 0)
        window = st.number_input("Rolling window", min_value=1, max_value=1000, value=max(1, args.window))
        band = st.selectbox("Band", ["sem", "std", "none"], index=["sem", "std", "none"].index(args.band))
        max_episode = st.number_input("Max episode", min_value=0, max_value=100000, value=max(0, args.max_episode))

    set_auto_refresh(st, int(refresh_seconds), bool(auto_refresh))

    discovered_algorithms = discover_algorithms(results_dir)
    requested_algorithms = (
        [canonical_algorithm(name) for name in args.algorithms]
        if args.algorithms
        else discovered_algorithms
    )
    if not requested_algorithms:
        requested_algorithms = PLOT_ORDER

    algorithm_options = []
    for algorithm in list(requested_algorithms) + discovered_algorithms + PLOT_ORDER:
        add_unique(algorithm_options, algorithm)

    available_metrics = discover_metrics(results_dir, requested_algorithms)
    default_metrics = args.metrics or [metric for metric in DEFAULT_METRICS if metric in available_metrics]
    if not default_metrics:
        default_metrics = available_metrics[:3] or DEFAULT_METRICS

    with st.sidebar:
        selected_algorithms = st.multiselect(
            "Algorithms",
            options=algorithm_options,
            default=[alg for alg in requested_algorithms if alg in algorithm_options],
            format_func=algorithm_label,
        )
        selected_metrics = st.multiselect(
            "Metrics",
            options=list(METRICS),
            default=[metric for metric in default_metrics if metric in METRICS],
            format_func=lambda value: value,
        )

    if not results_dir.exists():
        st.error(f"Results directory does not exist: {results_dir}")
        return

    st.caption(
        "Last refresh: "
        + time.strftime("%Y-%m-%d %H:%M:%S")
        + f" | results: {str(results_dir).replace(chr(92), '/')}"
    )

    if not selected_algorithms or not selected_metrics:
        st.warning("Select at least one algorithm and one metric.")
        return

    tabs = st.tabs([METRICS[metric] for metric in selected_metrics])
    first_metric_series = None
    summary_rows = []

    for metric, tab in zip(selected_metrics, tabs):
        with tab:
            series = {}
            for algorithm in selected_algorithms:
                runs = load_runs(results_dir, metric, algorithm)
                matrix = runs_to_matrix(runs, int(max_episode))
                matrix = rolling_mean(matrix, int(window))
                data = aggregate(matrix, str(band))
                series[algorithm] = data
                if runs:
                    summary_rows.append(
                        {
                            "metric": metric,
                            "algorithm": algorithm_label(algorithm),
                            "runs": len(runs),
                            "max_episode": max(len(run.values) for run in runs),
                            "min_episode": min(len(run.values) for run in runs),
                            "latest_file_time": time.strftime(
                                "%Y-%m-%d %H:%M:%S",
                                time.localtime(max(run.modified_at for run in runs)),
                            ),
                        }
                    )
            if first_metric_series is None:
                first_metric_series = series

            if go is not None:
                draw_plotly_chart(st, go, METRICS[metric], METRICS[metric], series)
            else:
                draw_matplotlib_chart(st, METRICS[metric], METRICS[metric], series)

    st.subheader("Run coverage")
    if first_metric_series:
        draw_sample_count_chart(st, go, first_metric_series)

    left, right = st.columns(2)
    with left:
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
    with right:
        progress_rows = metric_progress_rows(results_dir, selected_algorithms, selected_metrics)
        if progress_rows:
            progress_df = pd.DataFrame(progress_rows)
            st.dataframe(progress_df.drop(columns=["file"]), use_container_width=True, hide_index=True)
        else:
            st.info("No run files found for the selected filters.")

    if selected_metrics and selected_algorithms:
        export_rows = []
        for metric in selected_metrics:
            for algorithm in selected_algorithms:
                runs = load_runs(results_dir, metric, algorithm)
                matrix = rolling_mean(runs_to_matrix(runs, int(max_episode)), int(window))
                data = aggregate(matrix, str(band))
                for episode_idx, mean in enumerate(data["mean"], start=1):
                    if math.isnan(float(mean)):
                        continue
                    export_rows.append(
                        {
                            "metric": metric,
                            "algorithm": algorithm,
                            "episode": episode_idx,
                            "mean": float(mean),
                            "lower": float(data["lower"][episode_idx - 1]),
                            "upper": float(data["upper"][episode_idx - 1]),
                            "mc_count": int(data["count"][episode_idx - 1]),
                        }
                    )
        if export_rows:
            csv_data = pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8")
            st.download_button("Download visible aggregates", csv_data, "training_watch_aggregates.csv", "text/csv")


if __name__ == "__main__":
    main()
