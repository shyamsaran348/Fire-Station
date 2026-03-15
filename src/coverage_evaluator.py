"""
Coverage Evaluator Module
=========================
Evaluates population coverage metrics for fire station configurations.
Computes the optimization objective φ(S, G).
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class StationStats:
    """Statistics for a single fire station."""
    station_id: int
    station_name: str
    district: str
    population_served: int
    coverage_radius_min: float  # max response time to covered nodes
    n_covered_nodes: int


@dataclass
class CoverageResult:
    """Complete coverage evaluation result."""
    total_population: int
    covered_population: int
    coverage_pct: float
    avg_response_time: float
    max_response_time: float
    median_response_time: float
    n_total_nodes: int
    n_covered_nodes: int
    n_uncovered_nodes: int
    per_station_stats: List[StationStats] = field(default_factory=list)
    per_district_stats: Dict = field(default_factory=dict)
    response_time_distribution: List[float] = field(default_factory=list)


def evaluate_coverage(G, station_nodes, response_times, nearest_station,
                      threshold_urban=8.0, threshold_rural=15.0):
    """
    Evaluate population coverage for a set of fire stations.

    Implements the objective function:
    φ(S, G) = Σ_{d ∈ D} pop(d) · 𝟙[dist_G(s, d) ≤ τ]

    Parameters
    ----------
    G : networkx.DiGraph
    station_nodes : list
    response_times : dict
    nearest_station : dict
    threshold_urban : float
    threshold_rural : float

    Returns
    -------
    CoverageResult
    """
    total_pop = 0
    covered_pop = 0
    times = []
    covered_nodes = set()
    uncovered_nodes = set()

    # Per-district tracking
    district_stats = {}

    for node in G.nodes():
        pop = G.nodes[node].get("population", 0)
        zone = G.nodes[node].get("zone_type", "rural")
        district = G.nodes[node].get("district", "Unknown")
        hazard_score = G.nodes[node].get("hazard_score", 0)

        threshold = threshold_urban if zone in ("urban", "peri-urban") else threshold_rural
        if hazard_score > 0.5:
            threshold *= (1 - hazard_score * 0.3)

        rt = response_times.get(node, float('inf'))
        total_pop += pop
        times.append(rt)

        # Initialize district stats
        if district not in district_stats:
            district_stats[district] = {
                "total_pop": 0, "covered_pop": 0,
                "n_nodes": 0, "n_covered": 0,
                "response_times": []
            }
        district_stats[district]["total_pop"] += pop
        district_stats[district]["n_nodes"] += 1
        district_stats[district]["response_times"].append(rt)

        if rt <= threshold:
            covered_pop += pop
            covered_nodes.add(node)
            district_stats[district]["covered_pop"] += pop
            district_stats[district]["n_covered"] += 1
        else:
            uncovered_nodes.add(node)

    # Compute per-district summary
    for d in district_stats:
        ds = district_stats[d]
        ds["coverage_pct"] = round(ds["covered_pop"] / max(ds["total_pop"], 1) * 100, 1)
        ds["avg_response_time"] = round(np.mean(ds["response_times"]), 2) if ds["response_times"] else 0
        del ds["response_times"]  # Don't keep raw times

    # Per-station stats
    per_station = []
    for sn in station_nodes:
        if sn not in G:
            continue
        served_nodes = [n for n, s in nearest_station.items() if s == sn]
        pop_served = sum(G.nodes[n].get("population", 0) for n in served_nodes)
        max_rt = max((response_times[n] for n in served_nodes), default=0)
        per_station.append(StationStats(
            station_id=sn,
            station_name=G.nodes[sn].get("station_name", f"Station {sn}"),
            district=G.nodes[sn].get("district", "Unknown"),
            population_served=pop_served,
            coverage_radius_min=round(max_rt, 2),
            n_covered_nodes=len(served_nodes),
        ))

    # Sort stations by population served (descending)
    per_station.sort(key=lambda s: s.population_served, reverse=True)

    finite_times = [t for t in times if t < float('inf')]

    return CoverageResult(
        total_population=total_pop,
        covered_population=covered_pop,
        coverage_pct=round(covered_pop / max(total_pop, 1) * 100, 2),
        avg_response_time=round(np.mean(finite_times), 2) if finite_times else 0,
        max_response_time=round(max(finite_times), 2) if finite_times else 0,
        median_response_time=round(np.median(finite_times), 2) if finite_times else 0,
        n_total_nodes=len(G.nodes()),
        n_covered_nodes=len(covered_nodes),
        n_uncovered_nodes=len(uncovered_nodes),
        per_station_stats=per_station,
        per_district_stats=district_stats,
        response_time_distribution=finite_times,
    )


def compute_coverage_improvement(before: CoverageResult, after: CoverageResult) -> dict:
    """Compute improvement metrics between two coverage evaluations."""
    return {
        "coverage_pct_before": before.coverage_pct,
        "coverage_pct_after": after.coverage_pct,
        "coverage_improvement_pct": round(after.coverage_pct - before.coverage_pct, 2),
        "pop_newly_covered": after.covered_population - before.covered_population,
        "avg_response_improvement": round(before.avg_response_time - after.avg_response_time, 2),
        "stations_before": len(before.per_station_stats),
        "stations_after": len(after.per_station_stats),
        "stations_added": len(after.per_station_stats) - len(before.per_station_stats),
    }


def generate_coverage_report(result: CoverageResult) -> str:
    """Generate a human-readable coverage report."""
    lines = [
        "=" * 60,
        "FIRE STATION COVERAGE REPORT",
        "=" * 60,
        f"Total Population:     {result.total_population:>12,}",
        f"Covered Population:   {result.covered_population:>12,}",
        f"Coverage:             {result.coverage_pct:>11.1f}%",
        "",
        f"Avg Response Time:    {result.avg_response_time:>10.1f} min",
        f"Median Response Time: {result.median_response_time:>10.1f} min",
        f"Max Response Time:    {result.max_response_time:>10.1f} min",
        "",
        f"Total Nodes:          {result.n_total_nodes:>12,}",
        f"Covered Nodes:        {result.n_covered_nodes:>12,}",
        f"Uncovered Nodes:      {result.n_uncovered_nodes:>12,}",
        f"Stations:             {len(result.per_station_stats):>12,}",
        "=" * 60,
    ]

    if result.per_district_stats:
        lines.append("\nPer-District Breakdown:")
        lines.append("-" * 60)
        lines.append(f"{'District':<25} {'Coverage':>8} {'Avg RT':>8} {'Pop':>12}")
        lines.append("-" * 60)
        for dist, stats in sorted(result.per_district_stats.items()):
            lines.append(
                f"{dist:<25} {stats['coverage_pct']:>7.1f}% "
                f"{stats['avg_response_time']:>7.1f}m "
                f"{stats['total_pop']:>11,}"
            )

    return "\n".join(lines)
