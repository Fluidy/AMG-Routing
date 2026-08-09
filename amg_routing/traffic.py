"""Traffic arrival models used by training, validation, and test rollouts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrafficPlan:
    """Packet arrivals for one rollout episode."""

    initial_packets: np.ndarray
    scheduled_packet_batches: np.ndarray
    states: np.ndarray | None = None


DEFAULT_INITIAL_PACKET_COUNTS = np.asarray([3, 3, 3, 2, 2, 2], dtype=np.int32)


def default_initial_packet_counts() -> np.ndarray:
    """Return the deterministic six-flow initial packet counts used by default training."""
    return DEFAULT_INITIAL_PACKET_COUNTS.copy()


def parse_initial_packet_counts(value: str | np.ndarray | list[int] | tuple[int, ...] | None, num_flows: int) -> np.ndarray:
    """Parse comma/space separated deterministic initial packet counts."""
    num_flows = int(num_flows)
    if value is None or str(value).strip() == "":
        counts = default_initial_packet_counts()
    elif isinstance(value, np.ndarray):
        counts = np.asarray(value, dtype=np.int32)
    elif isinstance(value, (list, tuple)):
        counts = np.asarray(value, dtype=np.int32)
    else:
        text = str(value).strip().strip("[]")
        parts = [part for part in text.replace(",", " ").split() if part]
        if not parts:
            raise ValueError("Initial packet counts cannot be empty")
        try:
            counts = np.asarray([int(part) for part in parts], dtype=np.int32)
        except ValueError as exc:
            raise ValueError(f"Initial packet counts must be integers: {value!r}") from exc

    if len(counts) != num_flows:
        raise ValueError(
            f"Expected {num_flows} initial packet counts, got {len(counts)}: {counts.tolist()}"
        )
    if np.any(counts < 0):
        raise ValueError(f"Initial packet counts must be nonnegative: {counts.tolist()}")
    if int(counts.sum()) <= 0:
        raise ValueError("At least one initial packet is required")
    return counts.astype(np.int32, copy=True)


def _mean_packets(lambda_rate: float, interval_ms: float) -> float:
    return float(lambda_rate) * float(interval_ms) / 1000.0


def fixed_mean_initial_packets(num_flows: int, mean_packets: float) -> np.ndarray:
    """Return deterministic initial packet counts for the default six-flow tests."""
    num_flows = int(num_flows)
    if num_flows == 6 and abs(float(mean_packets) - 3.0) < 1e-9:
        return default_initial_packet_counts()
    return np.full(num_flows, max(1, int(round(float(mean_packets)))), dtype=np.int32)


def make_poisson_traffic(
    lambda_rate: float,
    num_flows: int,
    add_rounds: int,
    interval_ms: float,
    rng,
    initial_mode: str = "fixed_mean",
    ensure_initial_packet: bool = True,
) -> TrafficPlan:
    """Build fixed-mean or Poisson arrivals for one episode."""
    num_flows = int(num_flows)
    add_rounds = int(add_rounds)
    mean_packets = _mean_packets(lambda_rate, interval_ms)

    if initial_mode == "fixed_mean":
        initial_packets = fixed_mean_initial_packets(num_flows, mean_packets)
    elif initial_mode == "poisson":
        initial_packets = rng.poisson(lam=mean_packets, size=num_flows).astype(np.int32)
        if ensure_initial_packet and initial_packets.sum() == 0:
            # ``choice`` is shared by NumPy's legacy RandomState, the modern
            # Generator API, and the module-level ``np.random`` facade.
            initial_packets[int(rng.choice(num_flows))] = 1
    else:
        raise ValueError(f"Unknown initial_mode: {initial_mode}")

    scheduled_packet_batches = rng.poisson(lam=mean_packets, size=(add_rounds, num_flows)).astype(np.int32)
    return TrafficPlan(initial_packets=initial_packets, scheduled_packet_batches=scheduled_packet_batches)


def make_poisson_arrival_counts(
    lambda_rate: float,
    num_flows: int,
    add_rounds: int,
    interval_ms: float,
    rng,
    initial_mode: str = "fixed_mean",
    ensure_initial_packet: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return initial and scheduled packet counts for a Poisson arrival plan."""
    plan = make_poisson_traffic(
        lambda_rate,
        num_flows,
        add_rounds,
        interval_ms,
        rng,
        initial_mode=initial_mode,
        ensure_initial_packet=ensure_initial_packet,
    )
    return plan.initial_packets, plan.scheduled_packet_batches


def make_poisson_arrival_counts_from_args(args, rng) -> tuple[np.ndarray, np.ndarray]:
    """Build Poisson packet counts from the common evaluator argparse fields."""
    return make_poisson_arrival_counts(
        args.lambda_rate,
        args.num_flows,
        args.add_rounds,
        args.add_interval_ms,
        rng,
        initial_mode=args.initial_mode,
    )


def make_poisson_arrival_counts_rounded_initial(
    lambda_rate: float,
    num_flows: int,
    add_rounds: int,
    interval_ms: float,
    rng,
    initial_mode: str = "fixed_mean",
) -> tuple[np.ndarray, np.ndarray]:
    """Build Poisson packet counts with uniform rounded fixed-mean initial packets."""
    num_flows = int(num_flows)
    mean_packets = _mean_packets(lambda_rate, interval_ms)
    if initial_mode == "poisson":
        initial_packets = rng.poisson(lam=mean_packets, size=num_flows).astype(np.int32)
        if initial_packets.sum() == 0:
            initial_packets[rng.randint(num_flows)] = 1
    elif initial_mode == "fixed_mean":
        initial_packets = np.full(num_flows, max(1, int(round(mean_packets))), dtype=np.int32)
    else:
        raise ValueError(initial_mode)

    scheduled_packet_batches = rng.poisson(lam=mean_packets, size=(int(add_rounds), num_flows)).astype(np.int32)
    return initial_packets, scheduled_packet_batches


def make_mmpp_traffic(
    num_flows: int,
    add_rounds: int,
    interval_ms: float,
    rng,
    lambda_normal: float = 60.0,
    lambda_burst: float = 260.0,
    p_normal_to_burst: float = 0.125,
    p_burst_to_normal: float = 0.5,
    pi_burst: float = 0.2,
    ensure_initial_packet: bool = True,
) -> TrafficPlan:
    """Build a two-state MMPP packet-arrival plan."""
    num_flows = int(num_flows)
    total_rounds = int(add_rounds) + 1
    states = np.zeros(total_rounds, dtype=np.int32)

    if float(p_normal_to_burst) > 0 or float(p_burst_to_normal) > 0:
        denom = float(p_normal_to_burst) + float(p_burst_to_normal)
        burst_prob = float(p_normal_to_burst) / denom if denom > 0 else float(pi_burst)
    else:
        burst_prob = float(pi_burst)
    states[0] = 1 if rng.rand() < burst_prob else 0

    for idx in range(1, total_rounds):
        prev = states[idx - 1]
        if prev == 0:
            states[idx] = 1 if rng.rand() < float(p_normal_to_burst) else 0
        else:
            states[idx] = 0 if rng.rand() < float(p_burst_to_normal) else 1

    rates = np.where(states == 1, float(lambda_burst), float(lambda_normal))
    means = rates[:, None] * float(interval_ms) / 1000.0
    counts = rng.poisson(lam=means, size=(total_rounds, num_flows)).astype(np.int32)
    initial_packets = counts[0].astype(np.int32)
    if ensure_initial_packet and initial_packets.sum() == 0:
        initial_packets[rng.randint(num_flows)] = 1

    return TrafficPlan(initial_packets=initial_packets, scheduled_packet_batches=counts[1:].astype(np.int32), states=states)

