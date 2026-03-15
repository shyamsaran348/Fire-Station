"""
Dijkstra Engine Module
======================
Computes shortest-path response times from fire stations to demand nodes
using Dijkstra's algorithm on the weighted road network graph.
"""

import networkx as nx
import numpy as np


def compute_response_times(G, station_nodes):
    """
    Compute shortest response time from nearest station to each node.

    Parameters
    ----------
    G : networkx.DiGraph
        Road network graph with 'travel_time_min' edge weights
    station_nodes : list
        List of node IDs that are fire stations

    Returns
    -------
    response_times : dict
        {node_id: response_time_in_minutes}
    nearest_station : dict
        {node_id: nearest_station_node_id}
    """
    if not station_nodes:
        return {n: float('inf') for n in G.nodes()}, {}

    # Use multi-source Dijkstra for efficiency
    # We compute from each station and take the minimum
    response_times = {n: float('inf') for n in G.nodes()}
    nearest_station = {n: None for n in G.nodes()}

    for station in station_nodes:
        if station not in G:
            continue
        try:
            lengths = nx.single_source_dijkstra_path_length(
                G, station, weight='travel_time_min'
            )
            for node, dist in lengths.items():
                if dist < response_times[node]:
                    response_times[node] = dist
                    nearest_station[node] = station
        except nx.NetworkXError:
            continue

    return response_times, nearest_station


def get_covered_nodes(G, station_nodes, threshold_urban=8.0, threshold_rural=15.0):
    """
    Get set of demand nodes covered within response time threshold.

    Parameters
    ----------
    G : networkx.DiGraph
    station_nodes : list
    threshold_urban : float
        Max response time for urban nodes (minutes)
    threshold_rural : float
        Max response time for rural/hill nodes (minutes)

    Returns
    -------
    covered : set
        Set of covered node IDs
    uncovered : set
        Set of uncovered node IDs
    """
    response_times, _ = compute_response_times(G, station_nodes)

    covered = set()
    uncovered = set()

    for node in G.nodes():
        zone = G.nodes[node].get("zone_type", "rural")
        threshold = threshold_urban if zone in ("urban", "peri-urban") else threshold_rural

        # Hazard zone boost: reduce threshold for high-hazard nodes
        hazard_score = G.nodes[node].get("hazard_score", 0)
        if hazard_score > 0.5:
            threshold *= (1 - hazard_score * 0.3)  # Up to 30% reduction

        if response_times[node] <= threshold:
            covered.add(node)
        else:
            uncovered.add(node)

    return covered, uncovered


def get_coverage_zones(G, station_nodes, threshold=15.0):
    """
    Get coverage zones: nodes reachable within threshold from any station.

    Returns dict mapping station_node_id → set of covered nodes.
    """
    zones = {}
    for station in station_nodes:
        if station not in G:
            continue
        try:
            lengths = nx.single_source_dijkstra_path_length(
                G, station, weight='travel_time_min', cutoff=threshold
            )
            zones[station] = set(lengths.keys())
        except nx.NetworkXError:
            zones[station] = set()
    return zones


def get_shortest_paths(G, station_node, target_nodes, n_paths=5):
    """
    Get shortest paths from a station to specific target nodes.
    Useful for visualization.
    """
    paths = {}
    for target in target_nodes[:n_paths]:
        try:
            path = nx.dijkstra_path(G, station_node, target, weight='travel_time_min')
            length = nx.dijkstra_path_length(G, station_node, target, weight='travel_time_min')
            paths[target] = {"path": path, "time": round(length, 2)}
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
    return paths
