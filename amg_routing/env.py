from __future__ import annotations

import numpy as np
import math

from amg_routing.channel import compute_environment_matrices, compute_link_delay_matrix, compute_topology_matrices
from amg_routing.env_features import (
    candidate_feature_matrix,
    normalize_flat_position_group,
    normalize_matrix_position_group,
    tiled_action_feature_matrix,
)
from amg_routing.geometry import satellite_link_allowed_matrix
from amg_routing.observation_coordinates import (
    DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
    LEGACY_COORDINATE_PROFILE,
    WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE,
    normalize_common_enu_flat_position_group,
    normalize_common_enu_matrix_position_group,
    normalize_coordinate_profile,
)
from amg_routing.env_constants import (
    AMG_CANDIDATE_LOCAL_FEATURE_OFFSET,
    AMG_CURRENT_LOCAL_FEATURE_OFFSET,
    AMG_DESTINATION_POSITION_FEATURE_OFFSET,
    AMG_TOPOLOGY_ONLY_CANDIDATE_POSITION_OFFSET,
    AMG_TOPOLOGY_ONLY_CURRENT_POSITION_OFFSET,
    AMG_TOPOLOGY_ONLY_DESTINATION_POSITION_OFFSET,
    AMG_WO_MAC_CANDIDATE_POSITION_PACKET_COUNT_OFFSET,
    AMG_WO_MAC_CURRENT_POSITION_PACKET_COUNT_OFFSET,
    AMG_WO_MAC_DESTINATION_POSITION_OFFSET,
    BACKOFF_DELAY_SCALE,
    DEFAULT_G2G_FADING,
    DEFAULT_NUM_FLOWS,
    EMPTY_QUEUE_VALUE,
    GEOMETRY_LAT_SPAN,
    GEOMETRY_LON_SPAN,
    INITIAL_BACKOFF_STAGE,
    MAX_BACKOFF_STAGE,
    MAX_NODE_QUEUE_LENGTH,
    MAX_PACKET_E2E_DELAY,
    NODE_ALT_COL,
    NODE_BACKOFF_STAGE_COL,
    NODE_LAT_COL,
    NODE_LOCAL_FEATURE_COLS,
    NODE_LON_COL,
    NODE_PACKET_COUNT_COL,
    NODE_PACKET_DESTINATIONS_COL,
    NODE_PACKET_E2E_DELAYS_COL,
    NODE_PACKET_QUEUE_DELAYS_COL,
    NODE_PACKET_SOURCES_COL,
    NODE_POSITION_PACKET_COUNT_COLS,
    NODE_POSITION_COLS,
    NODE_PREVIOUS_HOPS_COL,
    NODE_SILENCE_COL,
    NODE_TRANSMISSION_STATE_COL,
    NO_MACRO_ACTION,
    NO_NEXT_HOP,
    NO_PREVIOUS_HOP,
    PACKET_SIZE_KB,
    POSITION_PACKET_COUNT_FEATURE_WIDTH,
    QUEUE_HEAD_IDX,
    QUEUE_TAIL_IDX,
    SILENCE_DISABLED,
    SILENCE_ENABLED,
    TRANSMISSION_ACTIVE,
    TRANSMISSION_IDLE,
    TRANSMISSION_RECEIVING,
)
from amg_routing.snapshots import normalize_snapshot_satellite_altitudes_km

class SaginRoutingEnv(object):
    def __init__(
            self,
            snapshot,
            action_dim,
            node_types,
            destination_nodes=None,
            precomputed_topology=None,
            geometry_norm_scale=1.0,
            sync_slot_ms=None,
            g2g_fading=DEFAULT_G2G_FADING,
            min_elevation_deg=None,
            allow_isl=True,
            candidate_mode="nearest",
            candidate_order_salt="eval",
            candidate_order_snapshot_key=None,
            observation_coordinate_profile=LEGACY_COORDINATE_PROFILE,
            observation_coordinate_reference_longitude_deg=None,
            observation_coordinate_reference_latitude_deg=None,
            observation_coordinate_scale_km=DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
    ):
        self.node_table = np.copy(snapshot)
        if destination_nodes is None:
            self.destination_nodes = np.random.choice(range(78, 108), DEFAULT_NUM_FLOWS, replace=False)
        else:
            self.destination_nodes = np.asarray(destination_nodes, dtype=np.int32)
        self.num_flows = len(self.destination_nodes)
        self.event_delays = np.zeros(self.num_flows).astype(np.float32)
        self.num_nodes = len(self.node_table)
        self.action_dim = action_dim
        self.backoff_retry_count = 0
        self.packet_size = PACKET_SIZE_KB
        self.node_types = node_types
        self.node_table = normalize_snapshot_satellite_altitudes_km(self.node_table, self.node_types)
        self.geometry_norm_scale = max(float(geometry_norm_scale), 1e-12)
        self.geometry_lon_span = GEOMETRY_LON_SPAN * self.geometry_norm_scale
        self.geometry_lat_span = GEOMETRY_LAT_SPAN * self.geometry_norm_scale
        self.observation_coordinate_profile = normalize_coordinate_profile(
            observation_coordinate_profile
        )
        self.observation_coordinate_reference_longitude_deg = (
            None
            if observation_coordinate_reference_longitude_deg is None
            else float(observation_coordinate_reference_longitude_deg)
        )
        self.observation_coordinate_reference_latitude_deg = (
            None
            if observation_coordinate_reference_latitude_deg is None
            else float(observation_coordinate_reference_latitude_deg)
        )
        self.observation_coordinate_scale_km = float(
            observation_coordinate_scale_km
        )
        if (
            self.observation_coordinate_profile
            == WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE
            and (
                self.observation_coordinate_reference_longitude_deg is None
                or self.observation_coordinate_reference_latitude_deg is None
            )
        ):
            raise ValueError(
                "wide_area_common_enu requires the common reference longitude "
                "and latitude"
            )
        self.sync_slot_ms = None if sync_slot_ms is None or float(sync_slot_ms) <= 0 else float(sync_slot_ms)
        self.g2g_fading = bool(g2g_fading)
        self.min_elevation_deg = None if min_elevation_deg is None else float(min_elevation_deg)
        self.allow_isl = bool(allow_isl)
        self.candidate_mode = str(candidate_mode).strip().lower()
        if self.candidate_mode not in ("nearest", "visible_satellites_first"):
            raise ValueError(
                "candidate_mode must be 'nearest' or 'visible_satellites_first', "
                f"got {candidate_mode!r}"
            )
        self._candidate_order_salt_key = self._stable_string_key(candidate_order_salt)
        self._candidate_order_snapshot_key = (
            self._snapshot_order_key(self.node_table)
            if candidate_order_snapshot_key is None else int(candidate_order_snapshot_key)
        )
        self.node_packet_ids = [
            np.asarray([EMPTY_QUEUE_VALUE], dtype=np.int64)
            for _ in range(self.num_nodes)
        ]
        self._next_packet_id = 0
        self.selected_packet_id = EMPTY_QUEUE_VALUE
        self.reset_completion_metric_state()
        self.reset_routing_event_state()

        lon = self.node_table[:, NODE_LON_COL].astype(np.float64)
        lat = self.node_table[:, NODE_LAT_COL].astype(np.float64)
        alt = self.node_table[:, NODE_ALT_COL].astype(np.float64)

        if precomputed_topology is None:
            self.distance, self.distance2, self.adjacent, self.link_delay = compute_environment_matrices(
                lon,
                lat,
                alt,
                self.node_types,
                self.packet_size,
                g2g_fading=self.g2g_fading,
                min_elevation_deg=self.min_elevation_deg,
                allow_isl=self.allow_isl,
            )
        else:
            self.distance = np.array(precomputed_topology["distance"], dtype=np.float32, copy=True)
            self.distance2 = np.array(precomputed_topology["distance2"], dtype=np.float32, copy=True)
            self.adjacent = np.array(precomputed_topology["adjacent"], dtype=np.int32, copy=True)
            link_delay = precomputed_topology.get("link_delay")
            if link_delay is None:
                self.link_delay = self._compute_link_delay(self.node_types)
            else:
                self.link_delay = np.array(link_delay, dtype=np.float32, copy=True)
        self._refresh_neighbor_cache()
        self.current_nodes = np.zeros(self.num_flows)
        self.next_hops = None
        self.macro_action_indices = None

    @staticmethod
    def _mix_uint64(value):
        mask = (1 << 64) - 1
        value = int(value) & mask
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        return (value ^ (value >> 31)) & mask

    @staticmethod
    def _stable_string_key(value):
        mask = (1 << 64) - 1
        data = str(value).encode("utf-8")
        acc = 0xCBF29CE484222325
        for byte in data:
            acc ^= int(byte)
            acc = (acc * 0x100000001B3) & mask
        return acc

    @classmethod
    def _snapshot_order_key(cls, node_table):
        rounded_positions = np.round(
            np.asarray(node_table[:, NODE_POSITION_COLS], dtype=np.float64),
            decimals=6,
        )
        data = rounded_positions.tobytes()
        acc = 0x84222325CBF29CE4
        mask = (1 << 64) - 1
        for byte in data:
            acc ^= int(byte)
            acc = (acc * 0x100000001B3) & mask
        return cls._mix_uint64(acc + len(rounded_positions))

    def set_candidate_order_context(self, *, salt=None, snapshot_key=None):
        if salt is not None:
            self._candidate_order_salt_key = self._stable_string_key(salt)
        if snapshot_key is not None:
            self._candidate_order_snapshot_key = int(snapshot_key)
        self._candidate_cache = {}

    def _new_packet_ids(self, packet_count):
        packet_count = int(packet_count)
        packet_ids = np.arange(self._next_packet_id, self._next_packet_id + packet_count, dtype=np.int64)
        self._next_packet_id += packet_count
        self.admitted_packet_ids.update(int(packet_id) for packet_id in packet_ids)
        return packet_ids

    def _append_packet_id(self, node_idx, packet_id):
        packet_id = int(packet_id)
        if (
            len(self.node_packet_ids[node_idx]) == 1
            and self.node_packet_ids[node_idx][QUEUE_HEAD_IDX] == EMPTY_QUEUE_VALUE
        ):
            self.node_packet_ids[node_idx][QUEUE_HEAD_IDX] = packet_id
        else:
            self.node_packet_ids[node_idx] = np.append(self.node_packet_ids[node_idx], packet_id)

    def _append_packet_ids(self, node_idx, packet_ids):
        packet_ids = np.asarray(packet_ids, dtype=np.int64)
        if len(packet_ids) == 0:
            return
        if (
            len(self.node_packet_ids[node_idx]) == 1
            and self.node_packet_ids[node_idx][QUEUE_HEAD_IDX] == EMPTY_QUEUE_VALUE
        ):
            self.node_packet_ids[node_idx] = packet_ids.copy()
        else:
            self.node_packet_ids[node_idx] = np.append(self.node_packet_ids[node_idx], packet_ids)

    def _remove_packet_id(self, node_idx, queue_entry_idx):
        if len(self.node_packet_ids[node_idx]) > 1:
            self.node_packet_ids[node_idx] = np.delete(self.node_packet_ids[node_idx], [queue_entry_idx])
        else:
            self.node_packet_ids[node_idx][QUEUE_HEAD_IDX] = EMPTY_QUEUE_VALUE

    def head_packet_id(self, current_node):
        return int(self.node_packet_ids[int(current_node)][QUEUE_HEAD_IDX])

    def head_queue_delay(self, current_node):
        return self._current_head_queue_delay(current_node)

    def _refresh_neighbor_cache(self):
        self.neighbors_by_node = []
        for node in range(self.num_nodes):
            neighbors = np.nonzero(self.adjacent[node])[0].astype(np.int32)
            neighbors = neighbors[neighbors != node]
            self.neighbors_by_node.append(neighbors)
        self._candidate_cache = {}
        self._graph_adjacency_cache = {}

    def _select_candidates(self, current_node, destination_node):
        current_node = int(current_node)
        destination_node = int(destination_node)
        cache_key = (current_node, destination_node)
        cached = self._candidate_cache.get(cache_key)
        if cached is not None:
            return cached.copy()

        candidate_nodes = self.neighbors_by_node[current_node]
        if len(candidate_nodes) == 0:
            result = candidate_nodes.astype(np.int32, copy=True)
            self._candidate_cache[cache_key] = result
            return result.copy()

        distances = self.distance[candidate_nodes, destination_node]
        if (
            self.candidate_mode == "visible_satellites_first"
            and int(self.node_types[current_node]) != 2
        ):
            candidate_types = np.asarray(self.node_types, dtype=np.int32)[candidate_nodes]
            satellite_nodes = candidate_nodes[candidate_types == 2]
            terrestrial_nodes = candidate_nodes[candidate_types != 2]

            if len(satellite_nodes) > self.action_dim:
                satellite_distances = self.distance[satellite_nodes, destination_node]
                satellite_nodes = satellite_nodes[np.argsort(satellite_distances)[: self.action_dim]]
            remaining = self.action_dim - len(satellite_nodes)
            if remaining > 0 and len(terrestrial_nodes) > 0:
                terrestrial_distances = self.distance[terrestrial_nodes, destination_node]
                terrestrial_nodes = terrestrial_nodes[np.argsort(terrestrial_distances)[:remaining]]
            else:
                terrestrial_nodes = np.empty(0, dtype=np.int32)

            selected = np.concatenate((satellite_nodes, terrestrial_nodes)).astype(np.int32, copy=False)
            selected_distances = self.distance[selected, destination_node]
            result = selected[np.argsort(selected_distances)].astype(np.int32, copy=True)
        elif len(candidate_nodes) <= self.action_dim:
            result = candidate_nodes[np.argsort(distances)].astype(np.int32, copy=True)
        else:
            top_candidate_indices = np.argpartition(distances, self.action_dim - 1)[:self.action_dim]
            top_neighbors = candidate_nodes[top_candidate_indices]
            top_distances = self.distance[top_neighbors, destination_node]
            result = top_neighbors[np.argsort(top_distances)].astype(np.int32, copy=True)
        self._candidate_cache[cache_key] = result
        return result.copy()

    def _random_id_candidate_order_key(self, candidate_node):
        """Snapshot-level random node ID used for order-robust ablations."""
        mask = (1 << 64) - 1
        value = (
            int(candidate_node)
            + 0x9E3779B97F4A7C15 * (int(self._candidate_order_snapshot_key) + 1)
            + 0xBF58476D1CE4E5B9 * (int(self._candidate_order_salt_key) + 1)
        ) & mask
        return self._mix_uint64(value)

    def _select_candidates_random_id(self, current_node, destination_node):
        current_node = int(current_node)
        destination_node = int(destination_node)
        cache_key = (
            "random_id",
            int(self._candidate_order_snapshot_key),
            int(self._candidate_order_salt_key),
            current_node,
            destination_node,
        )
        cached = self._candidate_cache.get(cache_key)
        if cached is not None:
            return cached.copy()

        # The top-K candidate set is unchanged; only the slot order follows a
        # deterministic snapshot-level random node ID. Train/eval salts can
        # intentionally test generalization to unseen node-ID assignments.
        candidate_nodes = self._select_candidates(current_node, destination_node)
        if len(candidate_nodes) <= 1:
            result = candidate_nodes.astype(np.int32, copy=True)
        else:
            order = sorted(
                range(len(candidate_nodes)),
                key=lambda idx: (
                    self._random_id_candidate_order_key(candidate_nodes[idx]),
                    int(candidate_nodes[idx]),
                ),
            )
            result = candidate_nodes[np.asarray(order, dtype=np.int64)].astype(np.int32, copy=True)
        self._candidate_cache[cache_key] = result
        return result.copy()

    def _candidate_adjacency(self, candidate_nodes):
        candidate_nodes = np.asarray(candidate_nodes, dtype=np.int32)
        key = ("candidates", tuple(int(node) for node in candidate_nodes))
        cached = self._graph_adjacency_cache.get(key)
        if cached is not None:
            return cached.copy()

        adjacency = np.zeros((self.action_dim, self.action_dim), dtype=np.float32)
        if len(candidate_nodes) > 0:
            subgraph = self.adjacent[np.ix_(candidate_nodes, candidate_nodes)].astype(np.float32, copy=True)
            np.fill_diagonal(subgraph, 0.0)
            adjacency[: len(candidate_nodes), : len(candidate_nodes)] = subgraph
        self._graph_adjacency_cache[key] = adjacency
        return adjacency.copy()

    def _gat_adjacency(self, current_node, destination_node, candidate_nodes):
        candidate_nodes = np.asarray(candidate_nodes, dtype=np.int32)
        key = ("gat_no_pe", int(current_node), int(destination_node), tuple(int(node) for node in candidate_nodes))
        cached = self._graph_adjacency_cache.get(key)
        if cached is not None:
            return cached.copy()

        num_nodes = self.action_dim + 2
        adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float32)
        all_nodes = np.concatenate((
            np.asarray([int(current_node), int(destination_node)], dtype=np.int32),
            candidate_nodes,
        ))
        if len(all_nodes) > 0:
            subgraph = self.adjacent[np.ix_(all_nodes, all_nodes)].astype(np.float32, copy=True)
            np.fill_diagonal(subgraph, 0.0)
            # Match the no-position-encoding GAT baseline: only links touching
            # current/destination rows are exposed, while candidate-candidate
            # edges stay masked so GAT does not receive AMG-style local topology.
            adjacency[:2, : len(all_nodes)] = subgraph[:2, :]
        self._graph_adjacency_cache[key] = adjacency
        return adjacency.copy()

    def _compute_sync_wait(self):
        if self.sync_slot_ms is None:
            return 0.0
        global_time = float(np.sum(self.elapsed_time_history))
        remainder = math.fmod(global_time, self.sync_slot_ms)
        if remainder <= 1e-4 or self.sync_slot_ms - remainder <= 1e-4:
            return 0.0
        return float(self.sync_slot_ms - remainder)

    def _set_transmission_delay(self, packet_idx):
        current_node = int(self.current_nodes[packet_idx])
        next_hop = int(self.next_hops[packet_idx])
        sync_wait = self._compute_sync_wait()
        self.sync_wait_by_node[current_node] = sync_wait
        self.event_delays[packet_idx] = self.link_delay[current_node, next_hop] + sync_wait

    def _can_start_packet_transmission(self, packet_idx):
        current_node = self.current_nodes[packet_idx]
        next_hop = self.next_hops[packet_idx]
        return self._can_start_packet_transmission_to(current_node, next_hop)

    def _can_start_packet_transmission_to(self, current_node, next_hop):
        current_node = int(current_node)
        next_hop = int(next_hop)
        return (
            self.node_table[current_node, NODE_SILENCE_COL] == SILENCE_DISABLED
            and self.node_table[next_hop, NODE_TRANSMISSION_STATE_COL] != TRANSMISSION_ACTIVE
            and self.node_table[current_node, NODE_TRANSMISSION_STATE_COL] == TRANSMISSION_IDLE
        )

    def _start_packet_transmission(self, packet_idx):
        current_node = self.current_nodes[packet_idx]
        next_hop = self.next_hops[packet_idx]
        if self.node_table[next_hop, NODE_TRANSMISSION_STATE_COL] != TRANSMISSION_RECEIVING:
            self.node_table[next_hop, NODE_TRANSMISSION_STATE_COL] = TRANSMISSION_ACTIVE
        self.node_table[current_node, NODE_TRANSMISSION_STATE_COL] = TRANSMISSION_ACTIVE
        self.set_neighbor_silence(current_node, silence_enabled=True)
        self._set_transmission_delay(packet_idx)

    def _backoff_packet_transmission(self, packet_idx):
        current_node = self.current_nodes[packet_idx]
        self.backoff_retry_count += 1
        if self.node_table[current_node, NODE_BACKOFF_STAGE_COL] < MAX_BACKOFF_STAGE:
            self.node_table[current_node, NODE_BACKOFF_STAGE_COL] += 1
        self.node_table[current_node, NODE_TRANSMISSION_STATE_COL] = TRANSMISSION_RECEIVING
        self.node_table[current_node, NODE_SILENCE_COL] = SILENCE_ENABLED
        self.event_delays[packet_idx] = self._compute_backoff_delay(current_node)
        self.backoff_delay_store.append((current_node, self.event_delays[packet_idx]))

    def _schedule_or_backoff_packet(self, packet_idx):
        if self._can_start_packet_transmission(packet_idx):
            self._start_packet_transmission(packet_idx)
        else:
            self._backoff_packet_transmission(packet_idx)

    def _advance_active_packet_delays(self, elapsed_time):
        for current_packet_idx in range(len(self.current_nodes)):
            current_node = self.current_nodes[current_packet_idx]
            self.node_table[current_node, NODE_PACKET_E2E_DELAYS_COL] = (
                self.node_table[current_node, NODE_PACKET_E2E_DELAYS_COL] + elapsed_time
            )
            self.node_table[current_node, NODE_PACKET_QUEUE_DELAYS_COL] = (
                self.node_table[current_node, NODE_PACKET_QUEUE_DELAYS_COL] + elapsed_time
            )
            self.node_table[current_node, NODE_PACKET_QUEUE_DELAYS_COL][QUEUE_HEAD_IDX] = (
                self.node_table[current_node, NODE_PACKET_QUEUE_DELAYS_COL][QUEUE_HEAD_IDX] - elapsed_time
            )
        self.current_queue_delay = (
            self.node_table[self.selected_current_node, NODE_PACKET_QUEUE_DELAYS_COL][QUEUE_HEAD_IDX]
        )

    def _select_next_event(self):
        self.event_order = np.argsort(self.event_delays)
        self.selected_current_node = self.current_nodes[self._selected_packet_index()]
        self.newly_active_current_node = None
        self.selected_next_hop = self.next_hops[self._selected_packet_index()]

    def _selected_packet_index(self):
        return self.event_order[0]

    def _resolve_selected_packet_transmission_state(self):
        waiting_for_successful_transmission = bool(
            self.node_table[self.selected_current_node, NODE_TRANSMISSION_STATE_COL] == TRANSMISSION_RECEIVING
        )
        if self.selected_current_node in self.next_hops:
            incoming_packet_idx = np.where(self.selected_current_node == self.next_hops)[0][0]
            if self.node_table[self.current_nodes[incoming_packet_idx], NODE_TRANSMISSION_STATE_COL] == TRANSMISSION_ACTIVE:
                self.node_table[self.selected_current_node, NODE_TRANSMISSION_STATE_COL] = TRANSMISSION_RECEIVING
            else:
                self.node_table[self.selected_current_node, NODE_TRANSMISSION_STATE_COL] = TRANSMISSION_IDLE
        else:
            self.node_table[self.selected_current_node, NODE_TRANSMISSION_STATE_COL] = TRANSMISSION_IDLE
        self.node_table[self.selected_current_node, NODE_SILENCE_COL] = SILENCE_DISABLED
        return waiting_for_successful_transmission

    def _pop_selected_backoff_delay(self):
        backoff_delay = 0
        pending_backoff_delays = []
        for backoff_current_node, node_backoff_delay in self.backoff_delay_store:
            if backoff_current_node == self.selected_current_node:
                backoff_delay = backoff_delay + node_backoff_delay
            else:
                pending_backoff_delays.append((backoff_current_node, node_backoff_delay))
        self.backoff_delay_store = pending_backoff_delays
        return backoff_delay

    def _collect_selected_event_delay_metrics(self, elapsed_time_steps):
        backoff_delay = self._pop_selected_backoff_delay()
        self.set_neighbor_silence(self.selected_current_node, silence_enabled=False)
        sync_wait_step = self.sync_wait_by_node.pop(int(self.selected_current_node), 0.0)
        transition_delay_cost = (
            backoff_delay
            + self.link_delay[self.selected_current_node, self.selected_next_hop]
            + sync_wait_step
            + self.current_queue_delay
        )
        elapsed_time_step = np.sum(elapsed_time_steps)
        completed_packet_e2e_delay = (
            self.node_table[self.selected_current_node, NODE_PACKET_E2E_DELAYS_COL][QUEUE_HEAD_IDX]
        )
        queue_delay_step = self.current_queue_delay
        back_delay_step = backoff_delay
        # Keep the physical link component separate from synchronized-control
        # waiting so ablation breakdowns can show the sync overhead explicitly.
        link_delay_step = self.link_delay[self.selected_current_node, self.selected_next_hop]
        sync_delay_step = sync_wait_step
        return (
            transition_delay_cost,
            elapsed_time_step,
            completed_packet_e2e_delay,
            queue_delay_step,
            back_delay_step,
            link_delay_step,
            sync_delay_step,
        )

    def _consume_selected_macro_action(self):
        selected_packet_idx = self._selected_packet_index()
        self.next_hops[selected_packet_idx] = NO_NEXT_HOP
        selected_action_idx = self.macro_action_indices[selected_packet_idx]
        self.macro_action_indices[selected_packet_idx] = NO_MACRO_ACTION
        return selected_action_idx

    def _clear_node_packet_state(self, node_idx, clear_queue_length=True):
        if clear_queue_length:
            self.node_table[node_idx, NODE_PACKET_COUNT_COL] = 0
        if hasattr(self, "node_packet_ids"):
            self.node_packet_ids[node_idx] = np.asarray([EMPTY_QUEUE_VALUE], dtype=np.int64)
        self.node_table[node_idx, NODE_SILENCE_COL] = SILENCE_DISABLED
        self.node_table[node_idx, NODE_BACKOFF_STAGE_COL] = INITIAL_BACKOFF_STAGE
        self.node_table[node_idx, NODE_PACKET_DESTINATIONS_COL] = [EMPTY_QUEUE_VALUE]
        self.node_table[node_idx, NODE_PACKET_SOURCES_COL] = [EMPTY_QUEUE_VALUE]
        self.node_table[node_idx, NODE_PACKET_E2E_DELAYS_COL] = [EMPTY_QUEUE_VALUE]
        self.node_table[node_idx, NODE_PACKET_QUEUE_DELAYS_COL] = [EMPTY_QUEUE_VALUE]
        self.node_table[node_idx, NODE_TRANSMISSION_STATE_COL] = TRANSMISSION_IDLE
        self.node_table[node_idx, NODE_PREVIOUS_HOPS_COL] = [NO_PREVIOUS_HOP]

    def _set_source_packet_state(self, source_node, destination_node, packet_count):
        self.node_table[source_node, NODE_PACKET_COUNT_COL] = packet_count
        self.node_table[source_node, NODE_SILENCE_COL] = SILENCE_DISABLED
        self.node_table[source_node, NODE_BACKOFF_STAGE_COL] = INITIAL_BACKOFF_STAGE
        self.node_table[source_node, NODE_PACKET_DESTINATIONS_COL] = np.full(
            packet_count, destination_node, dtype=np.int32
        )
        self.node_table[source_node, NODE_PACKET_SOURCES_COL] = np.full(packet_count, source_node, dtype=np.int32)
        self.node_table[source_node, NODE_PACKET_E2E_DELAYS_COL] = np.zeros(packet_count, dtype=np.int32)
        self.node_table[source_node, NODE_PACKET_QUEUE_DELAYS_COL] = np.zeros(packet_count, dtype=np.int32)
        self.node_packet_ids[source_node] = self._new_packet_ids(packet_count)
        self.node_table[source_node, NODE_TRANSMISSION_STATE_COL] = TRANSMISSION_IDLE
        self.node_table[source_node, NODE_PREVIOUS_HOPS_COL] = np.full(
            packet_count,
            NO_PREVIOUS_HOP,
            dtype=np.int32,
        )

    def _append_source_packets(self, source_node, destination_node, packet_count):
        self.node_table[source_node, NODE_PACKET_COUNT_COL] = (
            self.node_table[source_node, NODE_PACKET_COUNT_COL] + packet_count
        )
        self.node_table[source_node, NODE_PACKET_DESTINATIONS_COL] = np.hstack(
            (
                self.node_table[source_node, NODE_PACKET_DESTINATIONS_COL],
                np.full(packet_count, destination_node, dtype=np.int32),
            )
        )
        self.node_table[source_node, NODE_PACKET_SOURCES_COL] = np.hstack(
            (self.node_table[source_node, NODE_PACKET_SOURCES_COL], np.full(packet_count, source_node, dtype=np.int32))
        )
        self.node_table[source_node, NODE_PACKET_E2E_DELAYS_COL] = np.hstack(
            (self.node_table[source_node, NODE_PACKET_E2E_DELAYS_COL], np.zeros(packet_count, dtype=np.int32))
        )
        self.node_table[source_node, NODE_PACKET_QUEUE_DELAYS_COL] = np.hstack(
            (self.node_table[source_node, NODE_PACKET_QUEUE_DELAYS_COL], np.zeros(packet_count, dtype=np.int32))
        )
        self._append_packet_ids(source_node, self._new_packet_ids(packet_count))
        self.node_table[source_node, NODE_PREVIOUS_HOPS_COL] = np.hstack(
            (
                self.node_table[source_node, NODE_PREVIOUS_HOPS_COL],
                np.full(packet_count, NO_PREVIOUS_HOP, dtype=np.int32),
            )
        )

    def _append_packet_queue_value(self, node_idx, queue_column, queue_value):
        if (
            len(self.node_table[node_idx, queue_column]) == 1
            and self.node_table[node_idx, queue_column][QUEUE_HEAD_IDX] == EMPTY_QUEUE_VALUE
        ):
            self.node_table[node_idx, queue_column][QUEUE_HEAD_IDX] = queue_value
        else:
            self.node_table[node_idx, queue_column] = np.append(
                self.node_table[node_idx, queue_column],
                queue_value,
            )

    def _remove_packet_queue_value(self, node_idx, queue_column, queue_entry_idx):
        if len(self.node_table[node_idx, queue_column]) > 1:
            self.node_table[node_idx, queue_column] = np.delete(
                self.node_table[node_idx, queue_column],
                [queue_entry_idx],
            )
        else:
            self.node_table[node_idx, queue_column][QUEUE_HEAD_IDX] = EMPTY_QUEUE_VALUE

    def _reset_selected_link_transmission_state(self):
        self.node_table[self.selected_current_node, NODE_TRANSMISSION_STATE_COL] = TRANSMISSION_IDLE
        if self.node_table[self.selected_next_hop, NODE_TRANSMISSION_STATE_COL] != TRANSMISSION_RECEIVING:
            self.node_table[self.selected_next_hop, NODE_TRANSMISSION_STATE_COL] = TRANSMISSION_IDLE

    def _forward_selected_packet_to_next_hop(self):
        self.selected_packet_id = self.head_packet_id(self.selected_current_node)
        current_type = int(self.node_types[int(self.selected_current_node)])
        next_type = int(self.node_types[int(self.selected_next_hop)])
        self.successful_transition_count += 1
        if current_type == 2 and next_type == 2:
            self.isl_transition_count += 1
            self.satellite_transition_counts_by_node[int(self.selected_current_node)] += 1
            self.satellite_transition_counts_by_node[int(self.selected_next_hop)] += 1
            self.satellite_packet_ids.add(int(self.selected_packet_id))
        elif current_type == 2:
            self.satellite_downlink_count += 1
            self.satellite_transition_counts_by_node[int(self.selected_current_node)] += 1
            self.satellite_packet_ids.add(int(self.selected_packet_id))
        elif next_type == 2:
            self.satellite_uplink_count += 1
            self.satellite_transition_counts_by_node[int(self.selected_next_hop)] += 1
            self.satellite_packet_ids.add(int(self.selected_packet_id))
        else:
            self.terrestrial_transition_count += 1
        self.node_table[self.selected_next_hop, NODE_PACKET_COUNT_COL] = (
            self.node_table[self.selected_next_hop, NODE_PACKET_COUNT_COL] + 1
        )
        self.node_table[self.selected_current_node, NODE_PACKET_COUNT_COL] = (
            self.node_table[self.selected_current_node, NODE_PACKET_COUNT_COL] - 1
        )
        self._append_packet_queue_value(
            self.selected_next_hop,
            NODE_PACKET_DESTINATIONS_COL,
            self.node_table[self.selected_current_node, NODE_PACKET_DESTINATIONS_COL][QUEUE_HEAD_IDX],
        )
        self._remove_packet_queue_value(self.selected_current_node, NODE_PACKET_DESTINATIONS_COL, QUEUE_HEAD_IDX)
        self._append_packet_queue_value(
            self.selected_next_hop,
            NODE_PACKET_SOURCES_COL,
            self.node_table[self.selected_current_node, NODE_PACKET_SOURCES_COL][QUEUE_HEAD_IDX],
        )
        self._remove_packet_queue_value(self.selected_current_node, NODE_PACKET_SOURCES_COL, QUEUE_HEAD_IDX)
        self.node_table[self.selected_current_node, NODE_BACKOFF_STAGE_COL] = INITIAL_BACKOFF_STAGE
        self.node_table[self.selected_current_node, NODE_SILENCE_COL] = SILENCE_DISABLED
        self.node_table[self.selected_next_hop, NODE_SILENCE_COL] = SILENCE_DISABLED

        self._append_packet_queue_value(
            self.selected_next_hop,
            NODE_PACKET_E2E_DELAYS_COL,
            self.node_table[self.selected_current_node, NODE_PACKET_E2E_DELAYS_COL][QUEUE_HEAD_IDX],
        )
        self._remove_packet_queue_value(self.selected_current_node, NODE_PACKET_E2E_DELAYS_COL, QUEUE_HEAD_IDX)
        self._append_packet_queue_value(self.selected_next_hop, NODE_PACKET_QUEUE_DELAYS_COL, 0)
        self._remove_packet_queue_value(self.selected_current_node, NODE_PACKET_QUEUE_DELAYS_COL, QUEUE_HEAD_IDX)
        self._append_packet_id(self.selected_next_hop, self.selected_packet_id)
        self._remove_packet_id(self.selected_current_node, QUEUE_HEAD_IDX)
        self._reset_selected_link_transmission_state()
        self._append_packet_queue_value(self.selected_next_hop, NODE_PREVIOUS_HOPS_COL, self.selected_current_node)
        self._remove_packet_queue_value(self.selected_current_node, NODE_PREVIOUS_HOPS_COL, QUEUE_HEAD_IDX)

    def _return_dropped_tail_packet_to_source(self, dropped_packet_source):
        dropped_packet_id = int(self.node_packet_ids[self.selected_next_hop][QUEUE_TAIL_IDX])
        self.node_table[dropped_packet_source, NODE_PACKET_COUNT_COL] = (
            self.node_table[dropped_packet_source, NODE_PACKET_COUNT_COL] + 1
        )
        self.node_table[self.selected_next_hop, NODE_PACKET_COUNT_COL] = (
            self.node_table[self.selected_next_hop, NODE_PACKET_COUNT_COL] - 1
        )
        self.node_table[self.selected_current_node, NODE_SILENCE_COL] = SILENCE_DISABLED
        self.node_table[self.selected_next_hop, NODE_SILENCE_COL] = SILENCE_DISABLED
        self._append_packet_queue_value(
            dropped_packet_source,
            NODE_PACKET_DESTINATIONS_COL,
            self.node_table[self.selected_next_hop, NODE_PACKET_DESTINATIONS_COL][QUEUE_TAIL_IDX],
        )
        self._remove_packet_queue_value(self.selected_next_hop, NODE_PACKET_DESTINATIONS_COL, QUEUE_TAIL_IDX)
        self._append_packet_queue_value(
            dropped_packet_source,
            NODE_PACKET_SOURCES_COL,
            self.node_table[self.selected_next_hop, NODE_PACKET_SOURCES_COL][QUEUE_TAIL_IDX],
        )
        self._append_packet_queue_value(dropped_packet_source, NODE_PACKET_E2E_DELAYS_COL, 0)
        self._append_packet_queue_value(dropped_packet_source, NODE_PACKET_QUEUE_DELAYS_COL, 0)
        self._append_packet_id(dropped_packet_source, dropped_packet_id)
        self._remove_packet_queue_value(self.selected_next_hop, NODE_PACKET_SOURCES_COL, QUEUE_TAIL_IDX)
        self._remove_packet_queue_value(self.selected_next_hop, NODE_PACKET_E2E_DELAYS_COL, QUEUE_TAIL_IDX)
        self._remove_packet_queue_value(self.selected_next_hop, NODE_PACKET_QUEUE_DELAYS_COL, QUEUE_TAIL_IDX)
        self._remove_packet_id(self.selected_next_hop, QUEUE_TAIL_IDX)
        self._reset_selected_link_transmission_state()
        self._append_packet_queue_value(dropped_packet_source, NODE_PREVIOUS_HOPS_COL, NO_PREVIOUS_HOP)
        self._remove_packet_queue_value(self.selected_next_hop, NODE_PREVIOUS_HOPS_COL, QUEUE_TAIL_IDX)

    def _complete_tail_packet_at_destination(self):
        self.node_table[self.selected_next_hop, NODE_PACKET_COUNT_COL] = (
            self.node_table[self.selected_next_hop, NODE_PACKET_COUNT_COL] - 1
        )
        self.node_table[self.selected_next_hop, NODE_SILENCE_COL] = SILENCE_DISABLED
        self._remove_packet_queue_value(self.selected_next_hop, NODE_PACKET_DESTINATIONS_COL, QUEUE_TAIL_IDX)
        self._remove_packet_queue_value(self.selected_next_hop, NODE_PACKET_SOURCES_COL, QUEUE_TAIL_IDX)
        self._remove_packet_queue_value(self.selected_next_hop, NODE_PACKET_E2E_DELAYS_COL, QUEUE_TAIL_IDX)
        self._remove_packet_queue_value(self.selected_next_hop, NODE_PACKET_QUEUE_DELAYS_COL, QUEUE_TAIL_IDX)
        self._remove_packet_id(self.selected_next_hop, QUEUE_TAIL_IDX)
        self._reset_selected_link_transmission_state()
        self._remove_packet_queue_value(self.selected_next_hop, NODE_PREVIOUS_HOPS_COL, QUEUE_TAIL_IDX)

    def _reset_step_packet_loss_count(self):
        self.packet_loss_count = 0

    def _record_packet_drop(self):
        self.packet_loss_count = self.packet_loss_count + 1

    def _drop_tail_packet_if_needed(self):
        selected_next_hop_e2e_delay = self.node_table[self.selected_next_hop, NODE_PACKET_E2E_DELAYS_COL][QUEUE_TAIL_IDX]
        selected_next_hop_packet_count = self.node_table[self.selected_next_hop, NODE_PACKET_COUNT_COL]
        if (
            selected_next_hop_e2e_delay > MAX_PACKET_E2E_DELAY
            or selected_next_hop_packet_count > MAX_NODE_QUEUE_LENGTH
        ):
            self._record_packet_drop()
            dropped_packet_source = self.node_table[self.selected_next_hop, NODE_PACKET_SOURCES_COL][QUEUE_TAIL_IDX]
            self._return_dropped_tail_packet_to_source(dropped_packet_source)
            self.selected_next_hop = dropped_packet_source
            return True
        return False

    def _complete_selected_packet_if_delivered(self, tail_packet_dropped):
        selected_next_hop_destination = self.node_table[self.selected_next_hop, NODE_PACKET_DESTINATIONS_COL][QUEUE_TAIL_IDX]
        if self.selected_next_hop == selected_next_hop_destination and not tail_packet_dropped:
            self._complete_tail_packet_at_destination()
            return True
        return False

    def _activate_selected_next_hop_if_needed(self, selected_packet_delivered):
        if self.selected_next_hop not in self.current_nodes and not selected_packet_delivered:
            self.node_table[self.selected_next_hop, NODE_SILENCE_COL] = SILENCE_DISABLED
            self.node_table[self.selected_next_hop, NODE_BACKOFF_STAGE_COL] = INITIAL_BACKOFF_STAGE
            self._append_active_packet_route(self.selected_next_hop)
            self.newly_active_current_node = self.selected_next_hop
        else:
            self.newly_active_current_node = None

    def _remove_selected_current_node_if_empty(self):
        if self.node_table[self.selected_current_node, NODE_PACKET_COUNT_COL] == 0:
            self._clear_node_packet_state(self.selected_current_node, clear_queue_length=False)
            self._remove_active_packet_route(self._selected_packet_index())

    def _reset_active_routing_arrays(self, active_flow_count):
        self.next_hops = np.full(active_flow_count, NO_NEXT_HOP)
        self.macro_action_indices = np.full(active_flow_count, NO_MACRO_ACTION)
        self.event_delays = np.zeros(active_flow_count)

    def reset_routing_event_state(self):
        self.elapsed_time_history = []
        self.event_order = []
        self.backoff_delay_store = []
        self.successful_transition_count = 0
        self.terrestrial_transition_count = 0
        self.satellite_uplink_count = 0
        self.satellite_downlink_count = 0
        self.isl_transition_count = 0
        self.satellite_transition_counts_by_node = np.zeros(self.num_nodes, dtype=np.int64)
        self.satellite_packet_ids = set()
        self.selected_current_node = None
        self.selected_next_hop = None
        self.selected_packet_id = EMPTY_QUEUE_VALUE
        self.newly_active_current_node = None
        self._reset_step_packet_loss_count()
        self.current_queue_delay = 0
        self.sync_wait_by_node = {}

    def reset_completion_metric_state(self):
        """Reset report-only unique-packet accounting for one episode."""
        self._next_packet_id = 0
        self.admitted_packet_ids = set()
        self.delivered_packet_ids = set()
        self.delivered_packet_delay_by_id = {}

    def completion_metrics(self):
        admitted_count = int(len(self.admitted_packet_ids))
        delivered_count = int(len(self.delivered_packet_ids))
        unfinished_count = max(0, admitted_count - delivered_count)
        delivered_delay_sum = float(
            sum(self.delivered_packet_delay_by_id.values())
        )
        completion_rate = (
            float(delivered_count) / float(admitted_count)
            if admitted_count > 0
            else float("nan")
        )
        completed_packet_delay_ms = (
            delivered_delay_sum / float(delivered_count)
            if delivered_count > 0
            else float("nan")
        )
        deadline_capped_delay_ms = (
            (
                delivered_delay_sum
                + float(unfinished_count) * float(MAX_PACKET_E2E_DELAY)
            )
            / float(admitted_count)
            if admitted_count > 0
            else float("nan")
        )
        return {
            "admitted_count": admitted_count,
            "delivered_count": delivered_count,
            "unfinished_count": unfinished_count,
            "completion_rate": completion_rate,
            "completed_packet_delay_ms": completed_packet_delay_ms,
            "deadline_capped_delay_ms": deadline_capped_delay_ms,
        }

    def reset_backoff_retry_counter(self):
        self.backoff_retry_count = 0

    def routing_usage(self):
        """Return non-invasive per-episode link-use counters for evaluation."""
        satellite_transitions = (
            int(self.satellite_uplink_count)
            + int(self.satellite_downlink_count)
            + int(self.isl_transition_count)
        )
        total = int(self.successful_transition_count)
        usage = {
            "successful_transitions": total,
            "terrestrial_transitions": int(self.terrestrial_transition_count),
            "satellite_transitions": satellite_transitions,
            "satellite_uplinks": int(self.satellite_uplink_count),
            "satellite_downlinks": int(self.satellite_downlink_count),
            "isl_transitions": int(self.isl_transition_count),
            "unique_packets_using_satellite": int(len(self.satellite_packet_ids)),
            "satellite_transition_fraction": (
                float(satellite_transitions) / float(total) if total > 0 else 0.0
            ),
        }
        satellite_nodes = np.flatnonzero(np.asarray(self.node_types, dtype=np.int32) == 2)
        satellite_touch_count = int(
            np.sum(self.satellite_transition_counts_by_node[satellite_nodes])
        )
        for satellite_ordinal, satellite_node in enumerate(satellite_nodes):
            count = int(self.satellite_transition_counts_by_node[int(satellite_node)])
            usage[f"satellite_{satellite_ordinal}_transitions"] = count
            usage[f"satellite_{satellite_ordinal}_share"] = (
                float(count) / float(satellite_touch_count)
                if satellite_touch_count > 0
                else 0.0
            )
        return usage

    def reset_nonempty_packet_sources(self, source_nodes, initial_packet_counts):
        source_nodes = np.asarray(source_nodes, dtype=np.int32)
        initial_packet_counts = np.asarray(initial_packet_counts, dtype=np.int32)

        self.reset_completion_metric_state()
        for node_idx in range(self.num_nodes):
            self._clear_node_packet_state(node_idx)

        active_nodes = []
        for flow_idx in range(len(source_nodes)):
            packet_count = int(initial_packet_counts[flow_idx])
            if packet_count <= 0:
                continue
            source_node = int(source_nodes[flow_idx])
            destination_node = int(self.destination_nodes[flow_idx])
            self._set_source_packet_state(source_node, destination_node, packet_count)
            active_nodes.append(source_node)

        self.current_nodes = np.asarray(active_nodes, dtype=np.int32)
        self._reset_active_routing_arrays(len(active_nodes))
        self.reset_routing_event_state()
        return self.current_nodes

    def _append_active_packet_route(self, current_node):
        self.current_nodes = np.append(self.current_nodes, current_node)
        self.event_delays = np.append(self.event_delays, 0)
        self.next_hops = np.append(self.next_hops, NO_NEXT_HOP)
        self.macro_action_indices = np.append(self.macro_action_indices, NO_MACRO_ACTION)

    def _remove_active_packet_route(self, packet_idx):
        self.current_nodes = np.delete(self.current_nodes, [packet_idx])
        self.event_delays = np.delete(self.event_delays, [packet_idx])
        self.next_hops = np.delete(self.next_hops, [packet_idx])
        self.macro_action_indices = np.delete(self.macro_action_indices, [packet_idx])

    def reset(self, source_nodes, initial_packet_counts):
        self.reset_completion_metric_state()
        for node_idx in range(self.num_nodes):
            self._clear_node_packet_state(node_idx)
        for flow_idx in range(len(source_nodes)):
            source_node = int(source_nodes[flow_idx])
            packet_count = int(initial_packet_counts[flow_idx])
            destination_node = int(self.destination_nodes[flow_idx])
            self._set_source_packet_state(source_node, destination_node, packet_count)

        self.current_nodes = source_nodes
        self._reset_active_routing_arrays(len(source_nodes))
        self.reset_routing_event_state()
        return self.current_nodes

    def set_neighbor_silence(self, transmitting_current_node, silence_enabled):
        silence_state = SILENCE_ENABLED if silence_enabled else SILENCE_DISABLED
        for neighbor_node in range(self.num_nodes - 3):
            if self.adjacent[transmitting_current_node][neighbor_node] == 1:
                self.node_table[neighbor_node, NODE_SILENCE_COL] = silence_state

    def _should_schedule_packet_transmission(self, packet_idx):
        current_node = self.current_nodes[packet_idx]
        if self.node_table[current_node, NODE_PACKET_E2E_DELAYS_COL][QUEUE_HEAD_IDX] == 0:
            return True
        if current_node == self.selected_current_node:
            return True
        if current_node == self.newly_active_current_node:
            self.newly_active_current_node = None
            return True
        return False

    def step(self, current_nodes, next_hops, selected_action_indices):
        self._reset_step_packet_loss_count()
        self.current_nodes = current_nodes
        self.macro_action_indices = selected_action_indices
        self.next_hops = next_hops.astype(np.int32)
        elapsed_time_steps = []
        waiting_for_successful_transmission = True
        # Event-driven loop: process backoff completions until a transmission finishes.
        while waiting_for_successful_transmission:
            for packet_idx in range(len(self.current_nodes)):
                if self._should_schedule_packet_transmission(packet_idx):
                    self._schedule_or_backoff_packet(packet_idx)
            self._select_next_event()
            waiting_for_successful_transmission = self._resolve_selected_packet_transmission_state()
            selected_event_delay = self.event_delays[self._selected_packet_index()]
            self.elapsed_time_history.append(selected_event_delay)
            elapsed_time_steps.append(selected_event_delay)
            self.event_delays = self.event_delays - selected_event_delay

            self._advance_active_packet_delays(selected_event_delay)
        (
            transition_delay_cost,
            elapsed_time_step,
            completed_packet_e2e_delay,
            queue_delay_step,
            back_delay_step,
            link_delay_step,
            sync_delay_step,
        ) = self._collect_selected_event_delay_metrics(elapsed_time_steps)
        selected_packet_idx = self._selected_packet_index()
        selected_action_idx = self._consume_selected_macro_action()
        self._forward_selected_packet_to_next_hop()

        tail_packet_dropped = self._drop_tail_packet_if_needed()
        selected_packet_delivered = self._complete_selected_packet_if_delivered(tail_packet_dropped)
        if selected_packet_delivered:
            packet_id = int(self.selected_packet_id)
            self.delivered_packet_ids.add(packet_id)
            self.delivered_packet_delay_by_id[packet_id] = float(
                completed_packet_e2e_delay
            )
        if not selected_packet_delivered:
            completed_packet_e2e_delay = 0

        self._activate_selected_next_hop_if_needed(selected_packet_delivered)
        self._remove_selected_current_node_if_empty()
        return (
            transition_delay_cost.astype(np.float32),
            self.current_nodes,
            selected_packet_idx.astype(np.int32),
            elapsed_time_step.astype(np.float32),
            self.packet_loss_count,
            selected_packet_delivered,
            selected_action_idx,
            self.macro_action_indices,
            completed_packet_e2e_delay,
            queue_delay_step,
            back_delay_step,
            link_delay_step,
            sync_delay_step,
        )

    def _destination_and_candidate_nodes(self, current_node, *, candidate_order="distance"):
        current_node = int(current_node)
        destination_node = int(self.node_table[current_node, NODE_PACKET_DESTINATIONS_COL][QUEUE_HEAD_IDX])
        if candidate_order == "distance":
            candidate_nodes = self._select_candidates(current_node, destination_node)
        elif candidate_order == "random_id":
            candidate_nodes = self._select_candidates_random_id(current_node, destination_node)
        else:
            raise ValueError(f"Unknown candidate_order: {candidate_order}")
        return current_node, destination_node, candidate_nodes

    def _normalize_flat_position_group(self, feature_vector, base_idx):
        if self.observation_coordinate_profile == LEGACY_COORDINATE_PROFILE:
            # Keep this exact call path for bitwise compatibility.
            normalize_flat_position_group(
                feature_vector,
                base_idx,
                self.geometry_lon_span,
                self.geometry_lat_span,
            )
            return
        normalize_common_enu_flat_position_group(
            feature_vector,
            base_idx,
            reference_longitude_deg=(
                self.observation_coordinate_reference_longitude_deg
            ),
            reference_latitude_deg=(
                self.observation_coordinate_reference_latitude_deg
            ),
            scale_km=self.observation_coordinate_scale_km,
        )

    def _normalize_matrix_position_group(self, feature_matrix, base_idx):
        if self.observation_coordinate_profile == LEGACY_COORDINATE_PROFILE:
            # Keep this exact call path for bitwise compatibility.
            normalize_matrix_position_group(
                feature_matrix,
                base_idx,
                self.geometry_lon_span,
                self.geometry_lat_span,
            )
            return
        normalize_common_enu_matrix_position_group(
            feature_matrix,
            base_idx,
            reference_longitude_deg=(
                self.observation_coordinate_reference_longitude_deg
            ),
            reference_latitude_deg=(
                self.observation_coordinate_reference_latitude_deg
            ),
            scale_km=self.observation_coordinate_scale_km,
        )

    def _build_dqn_wo_mac_macro_observation(self, current_node, destination_node, candidate_nodes):
        current_node_features = self.node_table[current_node, NODE_POSITION_PACKET_COUNT_COLS].astype(np.float32)
        destination_features = self.node_table[destination_node, NODE_POSITION_COLS].astype(np.float32)
        candidate_features = candidate_feature_matrix(
            self.node_table,
            candidate_nodes,
            NODE_POSITION_PACKET_COUNT_COLS,
            self.action_dim,
        )
        macro_observation = np.r_[current_node_features, candidate_features.flatten(), destination_features]
        dqn_destination_position_offset = POSITION_PACKET_COUNT_FEATURE_WIDTH * (self.action_dim + 1)
        for feature_offset in range(
            0,
            dqn_destination_position_offset,
            POSITION_PACKET_COUNT_FEATURE_WIDTH,
        ):
            self._normalize_flat_position_group(
                macro_observation,
                feature_offset,
            )
        self._normalize_flat_position_group(
            macro_observation,
            dqn_destination_position_offset,
        )
        return macro_observation

    def _build_gat_macro_observation(self, current_node, destination_node, candidate_nodes):
        current_node_features = self.node_table[current_node, NODE_LOCAL_FEATURE_COLS].astype(np.float32)
        destination_features = self.node_table[destination_node, NODE_LOCAL_FEATURE_COLS].astype(np.float32)
        candidate_features = candidate_feature_matrix(
            self.node_table,
            candidate_nodes,
            NODE_LOCAL_FEATURE_COLS,
            self.action_dim,
        )
        macro_observation = np.vstack((
            current_node_features.reshape(1, -1),
            destination_features.reshape(1, -1),
            candidate_features,
        ))
        self._normalize_matrix_position_group(
            macro_observation,
            NODE_LON_COL,
        )
        return macro_observation

    def _build_gat_wo_mac_macro_observation(self, current_node, destination_node, candidate_nodes):
        current_node_features = self.node_table[current_node, NODE_POSITION_PACKET_COUNT_COLS].astype(np.float32)
        destination_features = self.node_table[destination_node, NODE_POSITION_PACKET_COUNT_COLS].astype(np.float32)
        candidate_features = candidate_feature_matrix(
            self.node_table,
            candidate_nodes,
            NODE_POSITION_PACKET_COUNT_COLS,
            self.action_dim,
        )
        macro_observation = np.vstack((
            current_node_features.reshape(1, -1),
            destination_features.reshape(1, -1),
            candidate_features,
        ))
        self._normalize_matrix_position_group(
            macro_observation,
            NODE_LON_COL,
        )
        return macro_observation

    def _build_amg_macro_observation(self, current_node, destination_node, candidate_nodes):
        current_node_features = self.node_table[current_node, NODE_LOCAL_FEATURE_COLS].astype(np.float32)
        destination_features = self.node_table[destination_node, NODE_POSITION_COLS].astype(np.float32)
        current_destination_features = tiled_action_feature_matrix(
            np.hstack((current_node_features, destination_features)),
            self.action_dim,
            len(candidate_nodes),
        )
        candidate_features = candidate_feature_matrix(
            self.node_table,
            candidate_nodes,
            NODE_LOCAL_FEATURE_COLS,
            self.action_dim,
        )
        macro_observation = np.hstack((candidate_features, current_destination_features))

        for feature_offset in (
            AMG_CANDIDATE_LOCAL_FEATURE_OFFSET,
            AMG_CURRENT_LOCAL_FEATURE_OFFSET,
            AMG_DESTINATION_POSITION_FEATURE_OFFSET,
        ):
            self._normalize_matrix_position_group(
                macro_observation,
                feature_offset,
            )
        return np.array(macro_observation)

    def _build_amg_topology_only_macro_observation(self, current_node, destination_node, candidate_nodes):
        current_node_features = self.node_table[current_node, NODE_POSITION_COLS].astype(np.float32)
        destination_features = self.node_table[destination_node, NODE_POSITION_COLS].astype(np.float32)
        current_destination_features = tiled_action_feature_matrix(
            np.hstack((current_node_features, destination_features)),
            self.action_dim,
            len(candidate_nodes),
        )

        candidate_features = candidate_feature_matrix(
            self.node_table,
            candidate_nodes,
            NODE_POSITION_COLS,
            self.action_dim,
        )
        macro_observation = np.hstack((candidate_features, current_destination_features)).astype(np.float32)

        for feature_offset in (
            AMG_TOPOLOGY_ONLY_CANDIDATE_POSITION_OFFSET,
            AMG_TOPOLOGY_ONLY_CURRENT_POSITION_OFFSET,
            AMG_TOPOLOGY_ONLY_DESTINATION_POSITION_OFFSET,
        ):
            self._normalize_matrix_position_group(
                macro_observation,
                feature_offset,
            )
        return macro_observation

    def _build_amg_wo_mac_macro_observation(self, current_node, destination_node, candidate_nodes):
        current_node_features = self.node_table[current_node, NODE_POSITION_PACKET_COUNT_COLS].astype(np.float32)
        destination_features = self.node_table[destination_node, NODE_POSITION_COLS].astype(np.float32)
        current_destination_features = tiled_action_feature_matrix(
            np.hstack((current_node_features, destination_features)),
            self.action_dim,
            len(candidate_nodes),
        )

        candidate_features = candidate_feature_matrix(
            self.node_table,
            candidate_nodes,
            NODE_POSITION_PACKET_COUNT_COLS,
            self.action_dim,
        )
        macro_observation = np.hstack((candidate_features, current_destination_features)).astype(np.float32)

        for feature_offset in (
            AMG_WO_MAC_CANDIDATE_POSITION_PACKET_COUNT_OFFSET,
            AMG_WO_MAC_CURRENT_POSITION_PACKET_COUNT_OFFSET,
            AMG_WO_MAC_DESTINATION_POSITION_OFFSET,
        ):
            self._normalize_matrix_position_group(
                macro_observation,
                feature_offset,
            )
        return macro_observation

    def _expected_backoff_delay_after_retry(self, current_node):
        stage = int(np.clip(self.node_table[int(current_node), NODE_BACKOFF_STAGE_COL], 0, MAX_BACKOFF_STAGE))
        m = max(1, min(stage + 1, MAX_BACKOFF_STAGE))
        return np.float32((((2.0 ** m - 1.0) / float(m)) + 0.5) * BACKOFF_DELAY_SCALE)

    def _current_head_queue_delay(self, current_node):
        queue_delay = float(self.node_table[int(current_node), NODE_PACKET_QUEUE_DELAYS_COL][QUEUE_HEAD_IDX])
        if not np.isfinite(queue_delay) or queue_delay == EMPTY_QUEUE_VALUE:
            return np.float32(0.0)
        return np.float32(queue_delay)

    def _build_dqn_wo_mac_macro_observations_for_order(self, current_nodes, *, candidate_order):
        candidate_node_sets = []
        macro_observations = []

        for packet_current_node in current_nodes:
            current_node, destination_node, candidate_nodes = self._destination_and_candidate_nodes(
                packet_current_node,
                candidate_order=candidate_order,
            )
            candidate_node_sets.append(candidate_nodes)
            macro_observations.append(
                self._build_dqn_wo_mac_macro_observation(current_node, destination_node, candidate_nodes)
            )
        return candidate_node_sets, macro_observations

    def build_dqn_wo_mac_random_id_macro_observations(self, current_nodes):
        return self._build_dqn_wo_mac_macro_observations_for_order(current_nodes, candidate_order="random_id")

    def _build_gat_macro_observations_for_order(self, current_nodes, *, candidate_order):
        candidate_node_sets = []
        macro_observations = []
        local_adjacencies = []
        for packet_current_node in current_nodes:
            current_node, destination_node, candidate_nodes = self._destination_and_candidate_nodes(
                packet_current_node,
                candidate_order=candidate_order,
            )
            candidate_node_sets.append(candidate_nodes)
            local_adjacencies.append(self._gat_adjacency(current_node, destination_node, candidate_nodes))
            macro_observations.append(
                self._build_gat_macro_observation(current_node, destination_node, candidate_nodes)
            )
        return candidate_node_sets, macro_observations, local_adjacencies

    def build_gat_random_id_macro_observations(self, current_nodes):
        return self._build_gat_macro_observations_for_order(current_nodes, candidate_order="random_id")

    def _build_gat_wo_mac_macro_observations_for_order(self, current_nodes, *, candidate_order):
        candidate_node_sets = []
        macro_observations = []
        local_adjacencies = []
        for packet_current_node in current_nodes:
            current_node, destination_node, candidate_nodes = self._destination_and_candidate_nodes(
                packet_current_node,
                candidate_order=candidate_order,
            )
            candidate_node_sets.append(candidate_nodes)
            local_adjacencies.append(self._gat_adjacency(current_node, destination_node, candidate_nodes))
            macro_observations.append(
                self._build_gat_wo_mac_macro_observation(current_node, destination_node, candidate_nodes)
            )
        return candidate_node_sets, macro_observations, local_adjacencies

    def build_gat_wo_mac_random_id_macro_observations(self, current_nodes):
        return self._build_gat_wo_mac_macro_observations_for_order(current_nodes, candidate_order="random_id")

    def build_amg_random_id_macro_observations(self, current_nodes):
        candidate_node_sets = []
        macro_observations = []
        local_adjacencies = []

        for packet_current_node in current_nodes:
            current_node, destination_node, candidate_nodes = self._destination_and_candidate_nodes(
                packet_current_node,
                candidate_order="random_id",
            )
            candidate_node_sets.append(candidate_nodes)
            local_adjacencies.append(self._candidate_adjacency(candidate_nodes))
            macro_observations.append(
                self._build_amg_macro_observation(current_node, destination_node, candidate_nodes)
            )
        return candidate_node_sets, macro_observations, local_adjacencies

    def _build_amg_topology_only_macro_observations_for_order(self, current_nodes, *, candidate_order):
        candidate_node_sets = []
        macro_observations = []
        local_adjacencies = []

        for packet_current_node in current_nodes:
            current_node, destination_node, candidate_nodes = self._destination_and_candidate_nodes(
                packet_current_node,
                candidate_order=candidate_order,
            )
            candidate_node_sets.append(candidate_nodes)
            local_adjacencies.append(self._candidate_adjacency(candidate_nodes))
            macro_observations.append(
                self._build_amg_topology_only_macro_observation(
                    current_node,
                    destination_node,
                    candidate_nodes,
                )
            )
        return candidate_node_sets, macro_observations, local_adjacencies

    def build_amg_topology_only_random_id_macro_observations(self, current_nodes):
        return self._build_amg_topology_only_macro_observations_for_order(
            current_nodes,
            candidate_order="random_id",
        )

    def _build_amg_wo_mac_macro_observations_for_order(self, current_nodes, *, candidate_order):
        candidate_node_sets = []
        macro_observations = []
        local_adjacencies = []

        for packet_current_node in current_nodes:
            current_node, destination_node, candidate_nodes = self._destination_and_candidate_nodes(
                packet_current_node,
                candidate_order=candidate_order,
            )
            candidate_node_sets.append(candidate_nodes)
            local_adjacencies.append(self._candidate_adjacency(candidate_nodes))
            macro_observations.append(
                self._build_amg_wo_mac_macro_observation(
                    current_node,
                    destination_node,
                    candidate_nodes,
                )
            )
        return candidate_node_sets, macro_observations, local_adjacencies

    def build_amg_wo_mac_random_id_macro_observations(self, current_nodes):
        return self._build_amg_wo_mac_macro_observations_for_order(current_nodes, candidate_order="random_id")

    def pending_next_hops(self):
        return self.next_hops, self.macro_action_indices

    def _compute_backoff_delay(self, current_node):
        backoff_delay = (
            2 ** (np.random.randint(self.node_table[current_node, NODE_BACKOFF_STAGE_COL]))
            + np.random.rand()
        )
        return backoff_delay * BACKOFF_DELAY_SCALE

    def _compute_link_delay(self, node_types):
        lon = self.node_table[:, NODE_LON_COL].astype(np.float64)
        lat = self.node_table[:, NODE_LAT_COL].astype(np.float64)
        alt = self.node_table[:, NODE_ALT_COL].astype(np.float64)
        satellite_link_allowed = satellite_link_allowed_matrix(
            lon,
            lat,
            alt,
            node_types,
            min_elevation_deg=self.min_elevation_deg,
            allow_isl=self.allow_isl,
        )
        link_delay, adjacent = compute_link_delay_matrix(
            self.distance,
            node_types,
            self.packet_size,
            g2g_fading=self.g2g_fading,
            satellite_link_allowed=satellite_link_allowed,
        )
        self.adjacent = adjacent
        self.link_delay = link_delay
        self._refresh_neighbor_cache()
        return link_delay

    def _update_topology_from_snapshot(self, snapshot):
        snapshot = normalize_snapshot_satellite_altitudes_km(snapshot, self.node_types)
        for node_idx in range(self.num_nodes):
            self.node_table[node_idx, NODE_LON_COL] = np.copy(snapshot[node_idx, NODE_LON_COL])
            self.node_table[node_idx, NODE_LAT_COL] = np.copy(snapshot[node_idx, NODE_LAT_COL])
            self.node_table[node_idx, NODE_ALT_COL] = np.copy(snapshot[node_idx, NODE_ALT_COL])
        lon = self.node_table[:, NODE_LON_COL].astype(np.float64)
        lat = self.node_table[:, NODE_LAT_COL].astype(np.float64)
        alt = self.node_table[:, NODE_ALT_COL].astype(np.float64)
        self.distance, self.distance2, self.adjacent = compute_topology_matrices(lon, lat, alt)
        self.link_delay = self._compute_link_delay(self.node_types)
        unreachable_packet_count = 0
        active_route_idx = 0
        while active_route_idx < len(self.current_nodes):
            current_node = self.current_nodes[active_route_idx]
            next_hop = self.next_hops[active_route_idx]
            if self.adjacent[current_node, next_hop] == 0:
                self.set_neighbor_silence(current_node, silence_enabled=False)
                unreachable_packet_count += self.node_table[current_node, NODE_PACKET_COUNT_COL]
                self._remove_unreachable_active_route(current_node, next_hop, active_route_idx)
                active_route_idx = active_route_idx - 1
            active_route_idx = active_route_idx + 1
        return self.current_nodes, unreachable_packet_count

    def _remove_unreachable_active_route(self, current_node, selected_next_hop, packet_idx):
        self._clear_node_packet_state(current_node)
        self.node_table[selected_next_hop, NODE_SILENCE_COL] = SILENCE_DISABLED
        self.node_table[selected_next_hop, NODE_TRANSMISSION_STATE_COL] = TRANSMISSION_IDLE
        self._remove_active_packet_route(packet_idx)

    def add_scheduled_packets(self, source_nodes, *flow_packet_counts):
        if len(flow_packet_counts) != len(source_nodes):
            raise ValueError(
                f"Expected one packet count per source node; got {len(flow_packet_counts)} "
                f"counts for {len(source_nodes)} sources."
            )
        flow_packet_counts = [int(packet_count) for packet_count in flow_packet_counts]
        added_current_nodes = []
        for flow_idx, packet_count in enumerate(flow_packet_counts):
            if packet_count != 0:
                source_node = int(source_nodes[flow_idx])
                destination_node = int(self.destination_nodes[flow_idx])
                if source_node not in self.current_nodes:
                    self._append_active_packet_route(source_node)
                    added_current_nodes.append(source_node)
                if self.node_table[source_node, NODE_PACKET_COUNT_COL] == 0:
                    self._set_source_packet_state(source_node, destination_node, packet_count)
                else:
                    self._append_source_packets(source_node, destination_node, packet_count)
        return self.current_nodes, added_current_nodes

