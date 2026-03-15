#!/usr/bin/env python3
"""
GGDO Fire Station Optimization — Simulation Runner
====================================================
End-to-end pipeline with REAL Tamil Nadu data:
  - OpenStreetMap road network (via OSMnx)
  - Census 2011 population (projected to 2026)
  - Real fire station locations (OSM + TNFRS)
  - Real hazard zones (TNSDMA / TNPCB / SIPCOT)

Usage:
    python3 run_simulation.py                  # Try OSMnx download (may take 5-10 min first time)
    python3 run_simulation.py --no-osm         # Use Delaunay triangulation (fast, offline)
"""

import sys
import os
import time
import argparse

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import load_all_data, load_population, load_stations, load_hazards
from src.graph_builder import build_graph, get_station_nodes, get_graph_stats
from src.dijkstra_engine import compute_response_times
from src.coverage_evaluator import evaluate_coverage, compute_coverage_improvement, generate_coverage_report
from src.grammar_engine import GrammarEngine
from visualizations.maps import (
    create_station_map, create_coverage_heatmap,
    create_network_graph_figure, create_existing_coverage_figure,
    create_coverage_gap_figure,
)
from visualizations.charts import (
    create_pipeline_diagram, create_rule_visualization,
    create_system_architecture_diagram, create_comparison_chart,
)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="GGDO Fire Station Optimization")
    parser.add_argument("--no-osm", action="store_true",
                        help="Skip OSMnx download, use Delaunay triangulation")
    parser.add_argument("--max-nodes", type=int, default=5000,
                        help="Max nodes for simplified OSM network (default: 5000)")
    args = parser.parse_args()

    print("=" * 70)
    print("🔥 GGDO Fire Station Location Optimization")
    print("   Graph Grammar-Guided Dijkstra Optimisation for Tamil Nadu")
    print("   Using REAL DATA: Census 2011, OpenStreetMap, TNFRS, TNSDMA")
    print("=" * 70)

    start_time = time.time()
    data_dir = os.path.join(PROJECT_ROOT, "data")
    figures_dir = os.path.join(PROJECT_ROOT, "outputs", "figures")
    maps_dir = os.path.join(PROJECT_ROOT, "outputs", "maps")
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(maps_dir, exist_ok=True)

    # ── Stage 1: Data Ingestion ──────────────────────────────────
    print("\n📥 Stage 1: Real Data Ingestion")
    print("-" * 40)

    use_osm = not args.no_osm
    pop_df, stations_df, hazards_gdf, road_graph = load_all_data(
        data_dir, use_osm_network=use_osm, max_nodes=args.max_nodes
    )

    # ── Stage 2: Graph Construction ──────────────────────────────
    print("\n🔗 Stage 2: Graph Construction")
    print("-" * 40)
    G = build_graph(pop_df, stations_df, hazards_gdf, osm_graph=road_graph)
    stats = get_graph_stats(G)
    print(f"  Nodes: {stats['total_nodes']}")
    print(f"  Edges: {stats['total_edges']}")
    print(f"  Stations: {stats['station_count']}")
    print(f"  Pop coverage: {stats['total_population']:,}")
    print(f"  Districts: {stats['districts']}")
    print(f"  Avg degree: {stats['avg_degree']}")

    station_nodes = get_station_nodes(G)

    # ── Stage 3: Baseline Evaluation ─────────────────────────────
    print("\n📊 Stage 3: Baseline Evaluation")
    print("-" * 40)
    rt_baseline, ns_baseline = compute_response_times(G, station_nodes)
    baseline_result = evaluate_coverage(G, station_nodes, rt_baseline, ns_baseline)
    print(generate_coverage_report(baseline_result))

    # ── Stage 4: GGDO Optimization ───────────────────────────────
    print("\n🧠 Stage 4: GGDO Optimization (Grammar Engine)")
    print("-" * 40)
    import copy
    G_opt = copy.deepcopy(G)
    engine = GrammarEngine(
        threshold_urban=8.0,
        threshold_rural=15.0,
        max_iterations=20,
        verbose=True,
    )
    iterations, final_stations = engine.run(G_opt, station_nodes)

    # ── Stage 5: Post-Optimization Evaluation ────────────────────
    print("\n📊 Stage 5: Post-Optimization Evaluation")
    print("-" * 40)
    rt_after, ns_after = compute_response_times(G_opt, final_stations)
    after_result = evaluate_coverage(G_opt, final_stations, rt_after, ns_after)
    print(generate_coverage_report(after_result))

    improvement = compute_coverage_improvement(baseline_result, after_result)
    print(f"\n🚀 Improvement Summary:")
    print(f"  Coverage: {improvement['coverage_pct_before']:.1f}% → {improvement['coverage_pct_after']:.1f}% (+{improvement['coverage_improvement_pct']:.1f}%)")
    print(f"  Population newly covered: {improvement['pop_newly_covered']:,}")
    print(f"  Avg response time improvement: {improvement['avg_response_improvement']:.1f} min")
    print(f"  Stations added: {improvement['stations_added']}")

    # ── Stage 6: Generate Publication Figures ────────────────────
    print("\n🎨 Stage 6: Generating Publication Figures")
    print("-" * 40)

    fig1 = create_network_graph_figure(
        G, save_path=os.path.join(figures_dir, "fig1_road_network.png"))
    plt.close(fig1)

    fig2 = create_existing_coverage_figure(
        G, rt_baseline, save_path=os.path.join(figures_dir, "fig2_existing_coverage.png"))
    plt.close(fig2)

    fig3 = create_coverage_gap_figure(
        G, rt_baseline, save_path=os.path.join(figures_dir, "fig3_coverage_gaps.png"))
    plt.close(fig3)

    candidate_nodes = [s for s in final_stations if s not in station_nodes]
    if candidate_nodes:
        fig4 = create_rule_visualization(
            G_opt, candidate_nodes[0],
            save_path=os.path.join(figures_dir, "fig4_rule_p1_visualization.png"))
        plt.close(fig4)

    fig5 = create_pipeline_diagram(
        save_path=os.path.join(figures_dir, "fig5_pipeline_architecture.png"))
    plt.close(fig5)

    fig6 = create_comparison_chart(
        baseline_result, after_result,
        save_path=os.path.join(figures_dir, "fig6_coverage_comparison.png"))
    plt.close(fig6)

    fig_arch = create_system_architecture_diagram(
        save_path=os.path.join(figures_dir, "system_architecture.png"))
    plt.close(fig_arch)

    # ── Stage 7: Generate Interactive Maps ───────────────────────
    print("\n🗺️ Stage 7: Generating Interactive Maps")
    print("-" * 40)

    m1 = create_station_map(G_opt, station_nodes, candidate_nodes, rt_after, hazards_gdf)
    map1_path = os.path.join(maps_dir, "station_map.html")
    m1.save(map1_path)
    print(f"✓ Saved: {map1_path}")

    m2 = create_coverage_heatmap(G_opt, rt_after)
    map2_path = os.path.join(maps_dir, "coverage_heatmap.html")
    m2.save(map2_path)
    print(f"✓ Saved: {map2_path}")

    # ── Summary ──────────────────────────────────────────────────
    elapsed = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"✅ Simulation Complete!")
    print(f"   Time elapsed: {elapsed:.1f} seconds")
    print(f"   Figures saved: {figures_dir}")
    print(f"   Maps saved: {maps_dir}")
    print(f"{'='*70}")

    # Save metrics to CSV
    import pandas as pd
    metrics_df = pd.DataFrame([{
        "Metric": "Total Population",
        "Before_GGDO": baseline_result.total_population,
        "After_GGDO": after_result.total_population,
    }, {
        "Metric": "Covered Population",
        "Before_GGDO": baseline_result.covered_population,
        "After_GGDO": after_result.covered_population,
    }, {
        "Metric": "Coverage %",
        "Before_GGDO": baseline_result.coverage_pct,
        "After_GGDO": after_result.coverage_pct,
    }, {
        "Metric": "Avg Response Time (min)",
        "Before_GGDO": baseline_result.avg_response_time,
        "After_GGDO": after_result.avg_response_time,
    }, {
        "Metric": "Max Response Time (min)",
        "Before_GGDO": baseline_result.max_response_time,
        "After_GGDO": after_result.max_response_time,
    }, {
        "Metric": "Station Count",
        "Before_GGDO": len(baseline_result.per_station_stats),
        "After_GGDO": len(after_result.per_station_stats),
    }])
    metrics_path = os.path.join(PROJECT_ROOT, "outputs", "coverage_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\n📄 Metrics saved: {metrics_path}")

    print(f"\n💡 Data Sources:")
    print(f"   Population: Census of India 2011 (projected to 2026)")
    print(f"   Road Network: {'OpenStreetMap via OSMnx' if use_osm else 'Delaunay triangulation'}")
    print(f"   Fire Stations: OpenStreetMap + TNFRS records")
    print(f"   Hazard Zones: TNSDMA / TNPCB / SIPCOT")


if __name__ == "__main__":
    main()
