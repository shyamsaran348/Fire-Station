"""
Graph Grammar Engine Module
============================
Implements the GGDO (Graph Grammar-Guided Dijkstra Optimisation) framework.
Five production rules (P1–P5) iteratively optimize fire station placement.
"""

import numpy as np
import networkx as nx
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Set, Tuple, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dijkstra_engine import compute_response_times, get_covered_nodes
from coverage_evaluator import evaluate_coverage


@dataclass
class IterationResult:
    """Result of a single GGDO iteration."""
    iteration: int
    rule_applied: str
    rule_description: str
    new_stations: List[int] = field(default_factory=list)
    removed_stations: List[int] = field(default_factory=list)
    coverage_score: float = 0.0
    delta_coverage: float = 0.0
    population_covered: int = 0
    total_population: int = 0
    avg_response_time: float = 0.0
    n_stations: int = 0


class GrammarEngine:
    """
    Graph Grammar-Guided Dijkstra Optimisation (GGDO) Engine.

    Applies five production rules iteratively:
      P1 — Station Seed Rule
      P2 — Redundancy Elimination
      P3 — Hazard Zone Boost
      P4 — Rural Corridor Rule
      P5 — Convergence Rule
    """

    def __init__(self, threshold_urban=8.0, threshold_rural=15.0,
                 max_iterations=20, min_improvement=0.1,
                 population_threshold_percentile=75,
                 redundancy_overlap_threshold=0.8,
                 rural_gap_min_nodes=5,
                 verbose=True):
        """
        Parameters
        ----------
        threshold_urban : float
            Max response time for urban areas (minutes)
        threshold_rural : float
            Max response time for rural areas (minutes)
        max_iterations : int
            Maximum number of optimization iterations
        min_improvement : float
            Minimum coverage improvement (%) to continue iterating
        population_threshold_percentile : int
            Population percentile above which uncovered nodes trigger P1
        redundancy_overlap_threshold : float
            Overlap ratio above which redundant stations are removed (P2)
        rural_gap_min_nodes : int
            Minimum nodes in uncovered rural cluster to trigger P4
        verbose : bool
            Print progress
        """
        self.threshold_urban = threshold_urban
        self.threshold_rural = threshold_rural
        self.max_iterations = max_iterations
        self.min_improvement = min_improvement
        self.pop_threshold_pct = population_threshold_percentile
        self.overlap_threshold = redundancy_overlap_threshold
        self.rural_gap_min = rural_gap_min_nodes
        self.verbose = verbose

    def run(self, G, station_nodes):
        """
        Run the GGDO optimization loop.

        Parameters
        ----------
        G : networkx.DiGraph
            Road network graph
        station_nodes : list
            Initial fire station node IDs

        Returns
        -------
        iterations : list of IterationResult
        final_stations : list of int
        """
        current_stations = list(station_nodes)
        candidate_stations = []  # Newly added stations
        iterations = []

        # Initial coverage evaluation
        rt, ns = compute_response_times(G, current_stations)
        initial_result = evaluate_coverage(G, current_stations, rt, ns,
                                           self.threshold_urban, self.threshold_rural)
        prev_coverage = initial_result.coverage_pct

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"GGDO Optimization Starting")
            print(f"{'='*60}")
            print(f"Initial stations: {len(current_stations)}")
            print(f"Initial coverage: {prev_coverage:.1f}%")

        # Record initial state
        iterations.append(IterationResult(
            iteration=0,
            rule_applied="Initial",
            rule_description="Starting configuration",
            coverage_score=prev_coverage,
            delta_coverage=0,
            population_covered=initial_result.covered_population,
            total_population=initial_result.total_population,
            avg_response_time=initial_result.avg_response_time,
            n_stations=len(current_stations),
        ))

        for i in range(1, self.max_iterations + 1):
            if self.verbose:
                print(f"\n--- Iteration {i} ---")

            # Apply rules in sequence
            changed = False

            # Rule P3: Hazard Zone Boost (applied first as it modifies thresholds)
            p3_result = self._apply_p3_hazard_boost(G, current_stations)
            if p3_result:
                iterations.append(p3_result)
                p3_result.iteration = len(iterations) - 1

            # Rule P1: Station Seed
            new_ids = self._apply_p1_station_seed(G, current_stations)
            if new_ids:
                current_stations.extend(new_ids)
                candidate_stations.extend(new_ids)
                changed = True

                rt, ns = compute_response_times(G, current_stations)
                result = evaluate_coverage(G, current_stations, rt, ns,
                                           self.threshold_urban, self.threshold_rural)
                delta = result.coverage_pct - prev_coverage

                iter_result = IterationResult(
                    iteration=len(iterations),
                    rule_applied="P1",
                    rule_description=f"Station Seed: Added {len(new_ids)} candidate station(s) at high-pop uncovered nodes",
                    new_stations=new_ids,
                    coverage_score=result.coverage_pct,
                    delta_coverage=round(delta, 2),
                    population_covered=result.covered_population,
                    total_population=result.total_population,
                    avg_response_time=result.avg_response_time,
                    n_stations=len(current_stations),
                )
                iterations.append(iter_result)
                prev_coverage = result.coverage_pct

                if self.verbose:
                    print(f"  P1: Added {len(new_ids)} stations → coverage {result.coverage_pct:.1f}% (Δ{delta:+.1f}%)")

            # Rule P4: Rural Corridor
            rural_ids = self._apply_p4_rural_corridor(G, current_stations)
            if rural_ids:
                current_stations.extend(rural_ids)
                candidate_stations.extend(rural_ids)
                changed = True

                rt, ns = compute_response_times(G, current_stations)
                result = evaluate_coverage(G, current_stations, rt, ns,
                                           self.threshold_urban, self.threshold_rural)
                delta = result.coverage_pct - prev_coverage

                iter_result = IterationResult(
                    iteration=len(iterations),
                    rule_applied="P4",
                    rule_description=f"Rural Corridor: Added {len(rural_ids)} relay station(s) in uncovered rural regions",
                    new_stations=rural_ids,
                    coverage_score=result.coverage_pct,
                    delta_coverage=round(delta, 2),
                    population_covered=result.covered_population,
                    total_population=result.total_population,
                    avg_response_time=result.avg_response_time,
                    n_stations=len(current_stations),
                )
                iterations.append(iter_result)
                prev_coverage = result.coverage_pct

                if self.verbose:
                    print(f"  P4: Added {len(rural_ids)} rural relay stations → coverage {result.coverage_pct:.1f}% (Δ{delta:+.1f}%)")

            # Rule P2: Redundancy Elimination
            removed_ids = self._apply_p2_redundancy(G, current_stations, candidate_stations)
            if removed_ids:
                for rid in removed_ids:
                    current_stations.remove(rid)
                    if rid in candidate_stations:
                        candidate_stations.remove(rid)
                changed = True

                rt, ns = compute_response_times(G, current_stations)
                result = evaluate_coverage(G, current_stations, rt, ns,
                                           self.threshold_urban, self.threshold_rural)
                delta = result.coverage_pct - prev_coverage

                iter_result = IterationResult(
                    iteration=len(iterations),
                    rule_applied="P2",
                    rule_description=f"Redundancy Elimination: Removed {len(removed_ids)} redundant candidate station(s)",
                    removed_stations=removed_ids,
                    coverage_score=result.coverage_pct,
                    delta_coverage=round(delta, 2),
                    population_covered=result.covered_population,
                    total_population=result.total_population,
                    avg_response_time=result.avg_response_time,
                    n_stations=len(current_stations),
                )
                iterations.append(iter_result)
                prev_coverage = result.coverage_pct

                if self.verbose:
                    print(f"  P2: Removed {len(removed_ids)} redundant stations → coverage {result.coverage_pct:.1f}%")

            # Rule P5: Convergence Check
            if not changed:
                iter_result = IterationResult(
                    iteration=len(iterations),
                    rule_applied="P5",
                    rule_description="Convergence: No further rules applicable — optimization complete",
                    coverage_score=prev_coverage,
                    delta_coverage=0,
                    n_stations=len(current_stations),
                )
                iterations.append(iter_result)
                if self.verbose:
                    print(f"  P5: Converged — no more rules apply")
                break

            # Check if improvement is too small
            recent_deltas = [it.delta_coverage for it in iterations[-3:] if it.rule_applied in ("P1", "P4")]
            if recent_deltas and max(recent_deltas) < self.min_improvement:
                iter_result = IterationResult(
                    iteration=len(iterations),
                    rule_applied="P5",
                    rule_description=f"Convergence: Improvement below threshold ({self.min_improvement}%)",
                    coverage_score=prev_coverage,
                    delta_coverage=0,
                    n_stations=len(current_stations),
                )
                iterations.append(iter_result)
                if self.verbose:
                    print(f"  P5: Converged — improvement below {self.min_improvement}%")
                break

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"GGDO Optimization Complete")
            print(f"Final stations: {len(current_stations)} (added {len(candidate_stations)})")
            print(f"Final coverage: {prev_coverage:.1f}%")
            print(f"Iterations: {len(iterations)}")
            print(f"{'='*60}")

        return iterations, current_stations

    def _apply_p1_station_seed(self, G, station_nodes, max_new=3):
        """
        Rule P1 — Station Seed Rule:
        Find high-population nodes not covered by any station within threshold.
        Insert candidate station at the highest-population uncovered node.
        """
        covered, uncovered = get_covered_nodes(
            G, station_nodes, self.threshold_urban, self.threshold_rural
        )

        if not uncovered:
            return []

        # Get uncovered nodes sorted by population (descending)
        uncovered_with_pop = [
            (n, G.nodes[n].get("population", 0)) for n in uncovered
        ]
        uncovered_with_pop.sort(key=lambda x: x[1], reverse=True)

        # Population threshold: only seed at high-pop nodes
        populations = [p for _, p in uncovered_with_pop]
        if not populations:
            return []
        pop_threshold = np.percentile(populations, self.pop_threshold_pct)

        new_stations = []
        for node, pop in uncovered_with_pop:
            if pop >= pop_threshold and len(new_stations) < max_new:
                # Mark as candidate station
                G.nodes[node]["is_station"] = True
                G.nodes[node]["station_type"] = "candidate"
                G.nodes[node]["station_name"] = f"Candidate Station (P1) at {G.nodes[node].get('district', 'Unknown')}"
                new_stations.append(node)

        return new_stations

    def _apply_p2_redundancy(self, G, station_nodes, candidate_stations):
        """
        Rule P2 — Redundancy Elimination:
        Remove candidate stations whose coverage overlaps significantly with another station.
        Never removes existing (original) stations.
        """
        if len(candidate_stations) < 2:
            return []

        # Compute coverage zone for each candidate
        coverage_zones = {}
        for s in candidate_stations:
            if s not in G:
                continue
            try:
                zone = G.nodes[s].get("zone_type", "rural")
                threshold = self.threshold_urban if zone in ("urban", "peri-urban") else self.threshold_rural
                lengths = nx.single_source_dijkstra_path_length(
                    G, s, weight='travel_time_min', cutoff=threshold
                )
                coverage_zones[s] = set(lengths.keys())
            except nx.NetworkXError:
                coverage_zones[s] = set()

        removed = []
        candidates_sorted = sorted(
            candidate_stations,
            key=lambda s: G.nodes[s].get("population", 0) if s in G else 0
        )

        for s1 in candidates_sorted:
            if s1 in removed or s1 not in coverage_zones:
                continue
            for s2 in candidate_stations:
                if s2 == s1 or s2 in removed or s2 not in coverage_zones:
                    continue
                # Check overlap
                zone1 = coverage_zones[s1]
                zone2 = coverage_zones[s2]
                if not zone1:
                    removed.append(s1)
                    break
                overlap = len(zone1 & zone2) / len(zone1)
                if overlap > self.overlap_threshold:
                    # Remove the one with less population served
                    pop1 = sum(G.nodes[n].get("population", 0) for n in zone1)
                    pop2 = sum(G.nodes[n].get("population", 0) for n in zone2)
                    if pop1 <= pop2:
                        removed.append(s1)
                        G.nodes[s1]["is_station"] = False
                        G.nodes[s1]["station_type"] = None
                        break

        return removed

    def _apply_p3_hazard_boost(self, G, station_nodes):
        """
        Rule P3 — Hazard Zone Boost:
        Nodes near hazard zones get reduced response time thresholds.
        This is applied by updating node attributes (already handled in evaluator).
        Returns an iteration result for logging purposes.
        """
        boosted = 0
        for node in G.nodes():
            hs = G.nodes[node].get("hazard_score", 0)
            if hs > 0.5:
                boosted += 1

        if boosted > 0:
            return IterationResult(
                iteration=0,  # Will be set by caller
                rule_applied="P3",
                rule_description=f"Hazard Zone Boost: {boosted} nodes have elevated priority (reduced thresholds)",
                coverage_score=0,
                delta_coverage=0,
            )
        return None

    def _apply_p4_rural_corridor(self, G, station_nodes, max_new=2):
        """
        Rule P4 — Rural Corridor Rule:
        Identify large connected regions without station coverage.
        Place relay station at the centroid of the uncovered rural cluster.
        """
        covered, uncovered = get_covered_nodes(
            G, station_nodes, self.threshold_urban, self.threshold_rural
        )

        # Filter to rural/hill uncovered nodes
        rural_uncovered = [
            n for n in uncovered
            if G.nodes[n].get("zone_type", "rural") in ("rural", "hill")
        ]

        if len(rural_uncovered) < self.rural_gap_min:
            return []

        # Find connected components among uncovered rural nodes
        subgraph = G.subgraph(rural_uncovered).to_undirected()
        components = list(nx.connected_components(subgraph))

        # Sort by total population (descending)
        components.sort(
            key=lambda c: sum(G.nodes[n].get("population", 0) for n in c),
            reverse=True
        )

        new_stations = []
        for component in components:
            if len(component) < self.rural_gap_min or len(new_stations) >= max_new:
                continue

            # Find centroid node (node closest to geographic center)
            lats = [G.nodes[n]["lat"] for n in component]
            lons = [G.nodes[n]["lon"] for n in component]
            center_lat = np.mean(lats)
            center_lon = np.mean(lons)

            # Find closest node to centroid
            best_node = min(
                component,
                key=lambda n: (G.nodes[n]["lat"] - center_lat) ** 2 + (G.nodes[n]["lon"] - center_lon) ** 2
            )

            G.nodes[best_node]["is_station"] = True
            G.nodes[best_node]["station_type"] = "candidate"
            G.nodes[best_node]["station_name"] = f"Rural Relay Station (P4) at {G.nodes[best_node].get('district', 'Unknown')}"
            new_stations.append(best_node)

        return new_stations
