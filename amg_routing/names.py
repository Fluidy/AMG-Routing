"""Canonical algorithm names for the reproduction package."""

from __future__ import annotations

SHORTEST_PATH = "ShortestPath"
DQN_WO_MAC_RANDOM_ID = "DQN_wo_MAC_randomID"
GAT_NO_PE_WO_MAC_RANDOM_ID = "GAT_noPE_wo_MAC_randomID"
AMG_RANDOM_ID = "AMG_randomID"
AMG_WO_MAC_RANDOM_ID = "AMG_wo_MAC_randomID"
AMG_TOPOLOGY_ONLY_RANDOM_ID = "AMG_topology_only_randomID"
AMG_SYNC_RANDOM_ID = "AMG_sync_randomID"
GAT_NO_PE_RANDOM_ID = "GAT_noPE_randomID"

CORE_ALGORITHMS = [
    SHORTEST_PATH,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    AMG_RANDOM_ID,
]

ABLATION_ALGORITHMS = [
    AMG_RANDOM_ID,
    AMG_WO_MAC_RANDOM_ID,
    AMG_TOPOLOGY_ONLY_RANDOM_ID,
    AMG_SYNC_RANDOM_ID,
    GAT_NO_PE_RANDOM_ID,
]

ALIASES = {
    "dijkstra": SHORTEST_PATH,
    "shortestpath": SHORTEST_PATH,
    "shortest_path": SHORTEST_PATH,
    "shortest-path": SHORTEST_PATH,
    "dqn": DQN_WO_MAC_RANDOM_ID,
    "dqn_wo_mac_random_id": DQN_WO_MAC_RANDOM_ID,
    "dqn_wo_mac_randomid": DQN_WO_MAC_RANDOM_ID,
    "dqn_no_mac_random_id": DQN_WO_MAC_RANDOM_ID,
    "dqn_without_mac_random_id": DQN_WO_MAC_RANDOM_ID,
    "dqn-wo-mac-random-id": DQN_WO_MAC_RANDOM_ID,
    "gat": GAT_NO_PE_WO_MAC_RANDOM_ID,
    "gat_wo_mac_random_id": GAT_NO_PE_WO_MAC_RANDOM_ID,
    "gat_no_mac_random_id": GAT_NO_PE_WO_MAC_RANDOM_ID,
    "gat_without_mac_random_id": GAT_NO_PE_WO_MAC_RANDOM_ID,
    "gat_nope_wo_mac_random_id": GAT_NO_PE_WO_MAC_RANDOM_ID,
    "gat_no_pe_wo_mac_random_id": GAT_NO_PE_WO_MAC_RANDOM_ID,
    "gat-wo-mac-random-id": GAT_NO_PE_WO_MAC_RANDOM_ID,
    "amg": AMG_RANDOM_ID,
    "amg_random_id": AMG_RANDOM_ID,
    "amg_randomid": AMG_RANDOM_ID,
    "amg-random-id": AMG_RANDOM_ID,
    "amg_wo_mac_random_id": AMG_WO_MAC_RANDOM_ID,
    "amg_wo_mac_randomid": AMG_WO_MAC_RANDOM_ID,
    "amg_no_mac_random_id": AMG_WO_MAC_RANDOM_ID,
    "amg_without_mac_random_id": AMG_WO_MAC_RANDOM_ID,
    "wo-mac-random-id": AMG_WO_MAC_RANDOM_ID,
    "amg_topology_only_random_id": AMG_TOPOLOGY_ONLY_RANDOM_ID,
    "amg_topology_random_id": AMG_TOPOLOGY_ONLY_RANDOM_ID,
    "topology-only-random-id": AMG_TOPOLOGY_ONLY_RANDOM_ID,
    "amg_sync_random_id": AMG_SYNC_RANDOM_ID,
    "amg_sync_randomid": AMG_SYNC_RANDOM_ID,
    "sync-random-id": AMG_SYNC_RANDOM_ID,
    "gat_random_id": GAT_NO_PE_RANDOM_ID,
    "gat_nope_random_id": GAT_NO_PE_RANDOM_ID,
    "gat_no_pe_random_id": GAT_NO_PE_RANDOM_ID,
    "gat-random-id": GAT_NO_PE_RANDOM_ID,
}

DISPLAY_NAMES = {
    SHORTEST_PATH: "Dijkstra shortest path",
    DQN_WO_MAC_RANDOM_ID: "DQN-routing w/o MAC state and random node ID",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "GAT-routing w/o MAC state and random node ID",
    AMG_RANDOM_ID: "AMG-routing random node ID",
    AMG_WO_MAC_RANDOM_ID: "AMG-routing w/o MAC state and random node ID",
    AMG_TOPOLOGY_ONLY_RANDOM_ID: "AMG-routing topology-only random node ID",
    AMG_SYNC_RANDOM_ID: "Synchronous AMG-routing random node ID",
    GAT_NO_PE_RANDOM_ID: "GAT-routing random node ID",
}

SHORT_DISPLAY_NAMES = {
    SHORTEST_PATH: "Dijkstra",
    DQN_WO_MAC_RANDOM_ID: "DQN w/o MAC/randomID",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "GAT w/o MAC/randomID",
    AMG_RANDOM_ID: "AMG-randomID",
    AMG_WO_MAC_RANDOM_ID: "AMG w/o MAC/randomID",
    AMG_TOPOLOGY_ONLY_RANDOM_ID: "AMG topology-only/randomID",
    AMG_SYNC_RANDOM_ID: "AMG-sync-randomID",
    GAT_NO_PE_RANDOM_ID: "GAT-randomID",
}


def canonical_algorithm(name: str) -> str:
    """Return the canonical key for a public algorithm name."""
    value = str(name)
    return ALIASES.get(value, ALIASES.get(value.lower(), value))


def display_name(name: str, *, short: bool = False) -> str:
    """Return the paper-facing display name for an algorithm key."""
    canonical = canonical_algorithm(name)
    names = SHORT_DISPLAY_NAMES if short else DISPLAY_NAMES
    return names.get(canonical, canonical)


def algorithm_sort_key(name: str) -> int:
    """Stable sort key for algorithm rows in CSVs and figures."""
    canonical = canonical_algorithm(name)
    order = list(dict.fromkeys([*CORE_ALGORITHMS, *ABLATION_ALGORITHMS]))
    return order.index(canonical) if canonical in order else len(order)
