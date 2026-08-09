"""Flow-role schedules for the three-domain wide-area experiment."""

from __future__ import annotations


BALANCED_FLOW_ROLES = {
    "even": (
        ("A", "B"),
        ("B", "C"),
        ("C", "A"),
        ("A", "A"),
        ("B", "B"),
        ("C", "C"),
    ),
    "odd": (
        ("B", "A"),
        ("C", "B"),
        ("A", "C"),
        ("A", "A"),
        ("B", "B"),
        ("C", "C"),
    ),
}


def infer_nodes_per_domain(metadata: dict) -> int:
    """Infer the terrestrial/UAV node count in each equal-size domain."""
    num_domains = int(metadata.get("num_domains", 0))
    num_terrestrial = int(metadata.get("num_terrestrial_uav", 0))
    if num_domains <= 0 or num_terrestrial <= 0:
        raise ValueError(
            "Balanced wide-area flows require positive num_domains and "
            "num_terrestrial_uav metadata fields"
        )
    if num_domains != 3 or num_terrestrial % num_domains != 0:
        raise ValueError(
            "Balanced wide-area flows require three equal-size domains; "
            f"got num_domains={num_domains}, num_terrestrial_uav={num_terrestrial}"
        )
    nodes_per_domain = num_terrestrial // num_domains
    if nodes_per_domain < 108:
        raise ValueError(
            "Balanced wide-area endpoint pools require at least 108 nodes per domain; "
            f"got {nodes_per_domain}"
        )
    return int(nodes_per_domain)


def balanced_flow_pools(nodes_per_domain: int) -> dict[str, list[dict]]:
    """Return the requested even/odd six-flow role-specific endpoint pools."""
    nodes_per_domain = int(nodes_per_domain)
    domain_starts = {
        domain: index * nodes_per_domain
        for index, domain in enumerate(("A", "B", "C"))
    }

    def pool(domain: str, start: int, stop: int) -> list[int]:
        offset = domain_starts[domain]
        return list(range(offset + int(start), offset + int(stop)))

    schedules = {}
    for parity, roles in BALANCED_FLOW_ROLES.items():
        schedules[parity] = [
            {
                "flow": index,
                "source_domain": source_domain,
                "destination_domain": destination_domain,
                "source_pool": pool(source_domain, 0, 30),
                "destination_pool": pool(destination_domain, 78, 108),
            }
            for index, (source_domain, destination_domain) in enumerate(roles)
        ]
    return schedules


def balanced_flow_pools_from_metadata(metadata: dict) -> dict[str, list[dict]]:
    """Build balanced flow pools without changing the snapshot metadata file."""
    return balanced_flow_pools(infer_nodes_per_domain(metadata))


def episode_parity(episode_number: int) -> str:
    """Return one-based episode parity."""
    episode_number = int(episode_number)
    if episode_number <= 0:
        raise ValueError(f"episode_number must be positive, got {episode_number}")
    return "even" if episode_number % 2 == 0 else "odd"


def flow_pools_for_episode(
    default_flow_pools,
    episode_number: int,
    *,
    flow_pools_by_episode_parity=None,
):
    """Resolve fixed or balanced role pools for one one-based episode."""
    if flow_pools_by_episode_parity is None:
        return list(default_flow_pools), "fixed"
    parity = episode_parity(episode_number)
    if parity not in flow_pools_by_episode_parity:
        raise ValueError(f"Missing {parity!r} flow-pool schedule")
    return list(flow_pools_by_episode_parity[parity]), parity


def flow_role_summary(flow_pools) -> list[dict]:
    """Return compact domain-pair records for result metadata."""
    return [
        {
            "flow": int(role.get("flow", index)),
            "source_domain": str(role["source_domain"]),
            "destination_domain": str(role["destination_domain"]),
        }
        for index, role in enumerate(flow_pools)
    ]
