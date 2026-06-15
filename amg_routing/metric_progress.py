"""Small terminal progress helpers for metric loggers."""

from __future__ import annotations


def print_metric_progress(k, episode_start, episode_end, name, epsilon, **metrics) -> None:
    metric_text = ", ".join(f"{key}={value}" for key, value in metrics.items())
    print(
        f"[METRIC] Monte Carlo {k}: Episode {episode_start}-{episode_end}, "
        f"{name}, epsilon={epsilon}, {metric_text}",
        flush=True,
    )
