"""
GGDO Fire Station Optimization Dashboard
Updated with Premium Legend UI v3
"""

import sys
import os

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json

from src.data_loader import load_population, load_stations, load_hazards, generate_and_save_data
from src.graph_builder import build_graph, get_station_nodes, get_graph_stats
from src.dijkstra_engine import compute_response_times, get_covered_nodes
from src.coverage_evaluator import evaluate_coverage, compute_coverage_improvement, generate_coverage_report
from src.grammar_engine import GrammarEngine

# Import and reload visualization modules to ensure latest changes are reflected
import visualizations.maps
import importlib
importlib.reload(visualizations.maps)

from visualizations.maps import (
    create_station_map, create_coverage_heatmap,
    create_network_graph_figure, create_existing_coverage_figure,
    create_coverage_gap_figure,
)
from visualizations.charts import (
    create_response_time_histogram, create_coverage_improvement_chart,
    create_district_coverage_chart, create_pipeline_diagram,
    create_system_architecture_diagram, create_comparison_chart,
)


# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="🔥 GGDO Fire Station Optimizer",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;700&display=swap');

    :root {
        --bg-main: #0F172A;
        --bg-card: rgba(30, 41, 59, 0.7);
        --accent-emerald: #10B981;
        --accent-amber: #F59E0B;
        --text-primary: #F8FAFC;
        --text-secondary: #94A3B8;
        --border-color: rgba(51, 65, 85, 0.5);
    }

    .stApp {
        background-color: var(--bg-main);
        font-family: 'Inter', sans-serif;
        color: var(--text-primary);
    }

    /* Professional Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0B1120;
        border-right: 1px solid var(--border-color);
    }
    
    .sidebar-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 2rem;
        display: flex;
        padding: 1rem;
        background: rgba(16, 185, 129, 0.1);
        border-radius: 8px;
        border-left: 4px solid var(--accent-emerald);
        align-items: center;
        gap: 10px;
    }

    /* Glassmorphism Metric Cards */
    .metric-card {
        background: var(--bg-card);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid var(--border-color);
        border-radius: 16px;
        padding: 24px;
        text-align: left;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    
    .metric-card:hover {
        border-color: var(--accent-emerald);
        transform: translateY(-4px);
        box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.2), 0 10px 10px -5px rgba(0, 0, 0, 0.1);
    }

    .metric-label {
        font-size: 0.75rem;
        font-weight: 600;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 8px;
    }

    .metric-value {
        font-size: 2.25rem;
        font-weight: 800;
        font-family: 'JetBrains Mono', monospace;
        color: #FFFFFF;
        line-height: 1;
        margin-bottom: 4px;
    }

    .metric-subtext {
        font-size: 0.8rem;
        color: var(--accent-emerald);
        font-weight: 500;
        display: flex;
        align-items: center;
        gap: 4px;
    }

    /* Section Headers */
    .section-header {
        font-size: 1.5rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 2rem 0 1.5rem 0;
        padding-bottom: 0.75rem;
        border-bottom: 2px solid var(--border-color);
        display: flex;
        align-items: center;
        gap: 12px;
    }

    /* Buttons and Controls */
    .stButton>button {
        background: linear-gradient(135deg, var(--accent-emerald) 0%, #059669 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.6rem;
        transition: all 0.2s;
    }
    
    .stButton>button:hover {
        opacity: 0.95;
        transform: translateY(-1px);
    }

    /* Container Spacing */
    .block-container {
        padding-top: 3rem !important;
        max-width: 1500px !important;
    }

    .stDataFrame {
        border: 1px solid var(--border-color);
        border-radius: 12px;
        overflow: hidden;
    }
    .dataframe {
        font-size: 0.85rem;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-title">🔥 GGDO COMMAND CENTER</div>', unsafe_allow_html=True)
    
    st.markdown("### 📋 Navigation")
    page = st.radio(
        "Select Module",
        ["🏠 Home", "🗺️ Fire Station Map", "📊 Coverage Analysis", 
         "🏆 Station Rankings", "⚙️ Algorithm Visualizer"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### ⚙️ Simulation Parameters")

    threshold_urban = st.slider("Urban Response Limit (min)", 3, 15, 8, help="Response time goal for cities (NFPA 1710)")
    threshold_rural = st.slider("Rural Response Limit (min)", 5, 30, 15, help="Response time goal for secondary coverage")
    max_iterations = st.slider("GGDO Search Depth", 5, 50, 20, help="Maximum iteration steps for the grammar engine")

    st.markdown("---")
    run_optimization = st.button("🚀 EXECUTE GGDO OPTIMIZATION", use_container_width=True, type="primary")

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:#64748B; font-size:0.75rem; font-family:\"JetBrains Mono\", monospace;'>"
        "SYSTEM VERSION 1.0.4<br>"
        "GRAPH GRAMMAR DIJKSTRA ENGINE<br>"
        "© 2026 TAMIL NADU FIRE SERVICES"
        "</div>",
        unsafe_allow_html=True,
    )


# ── Data Loading (cached) ───────────────────────────────────────
@st.cache_data(show_spinner="Loading Tamil Nadu data...")
def load_data():
    data_dir = os.path.join(PROJECT_ROOT, "data")
    pop_df = load_population(data_dir)
    stations_df = load_stations(data_dir)
    hazards_gdf = load_hazards(data_dir)
    return pop_df, stations_df, hazards_gdf


@st.cache_data(show_spinner="Building road network graph...")
def build_cached_graph(_pop_df, _stations_df, _hazards_gdf):
    return build_graph(_pop_df, _stations_df, _hazards_gdf)


@st.cache_data(show_spinner="Computing response times...")
def compute_cached_response(_G_edges, _G_nodes, station_nodes_tuple):
    # Reconstruct graph from hashable inputs
    import networkx as nx
    G = nx.DiGraph()
    for node_id, attrs in _G_nodes:
        G.add_node(node_id, **attrs)
    for u, v, attrs in _G_edges:
        G.add_edge(u, v, **attrs)
    station_nodes = list(station_nodes_tuple)
    rt, ns = compute_response_times(G, station_nodes)
    result = evaluate_coverage(G, station_nodes, rt, ns)
    return rt, ns, result


def get_graph_hashable(G):
    """Convert graph to hashable format for caching."""
    nodes = tuple((n, dict(d)) for n, d in G.nodes(data=True))
    edges = tuple((u, v, dict(d)) for u, v, d in G.edges(data=True))
    return edges, nodes


# Load data and build graph
pop_df, stations_df, hazards_gdf = load_data()
G = build_cached_graph(pop_df, stations_df, hazards_gdf)
station_nodes = get_station_nodes(G)

# Compute baseline
rt_baseline, ns_baseline = compute_response_times(G, station_nodes)
baseline_result = evaluate_coverage(G, station_nodes, rt_baseline, ns_baseline,
                                     threshold_urban, threshold_rural)

# Run optimization if requested
if run_optimization or 'optimization_result' not in st.session_state:
    if run_optimization:
        with st.spinner("🧠 Running GGDO Optimization..."):
            import copy
            G_opt = copy.deepcopy(G)
            engine = GrammarEngine(
                threshold_urban=threshold_urban,
                threshold_rural=threshold_rural,
                max_iterations=max_iterations,
                verbose=False,
            )
            iterations, final_stations = engine.run(G_opt, station_nodes)
            rt_after, ns_after = compute_response_times(G_opt, final_stations)
            after_result = evaluate_coverage(G_opt, final_stations, rt_after, ns_after,
                                              threshold_urban, threshold_rural)
            candidate_nodes = [s for s in final_stations if s not in station_nodes]
            st.session_state['optimization_result'] = {
                'iterations': iterations,
                'final_stations': final_stations,
                'candidate_nodes': candidate_nodes,
                'G_opt': G_opt,
                'rt_after': rt_after,
                'ns_after': ns_after,
                'after_result': after_result,
            }


# ── PAGE: Home ──────────────────────────────────────────────────
if page == "🏠 Home":
    st.markdown("""
    <h1 style='text-align:center; color:#F8FAFC; margin-bottom:5px;'>
        🔥 AI-Based Fire Station Location Optimization
    </h1>
    <p style='text-align:center; color:#94A3B8; font-size:1.1rem; margin-bottom:30px;'>
        Graph Grammar-Guided Dijkstra Optimisation (GGDO) for Tamil Nadu
    </p>
    """, unsafe_allow_html=True)

    # Key metrics
    # Key metrics grid
    stats = get_graph_stats(G)
    
    st.markdown('<div class="section-header">📈 Core Infrastructure Metrics</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Projected Population (2026)</div>
            <div class="metric-value">{stats['total_population']:,}</div>
            <div class="metric-subtext">👤 Census Ground Truth</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Network Topology Nodes</div>
            <div class="metric-value">{stats['total_nodes']:,}</div>
            <div class="metric-subtext">📍 Road Intersections</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Transport Edge Capacity</div>
            <div class="metric-value">{stats['total_edges']:,}</div>
            <div class="metric-subtext">🛣️ Directed Segments</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Active Fire Stations</div>
            <div class="metric-value">{stats['station_count']}</div>
            <div class="metric-subtext">🚒 TNFRS Deployed</div>
        </div>
        """, unsafe_allow_html=True)

    with col5:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Jurisdictional Districts</div>
            <div class="metric-value">{stats['districts']}</div>
            <div class="metric-subtext">🏛️ Admin Boundaries</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Coverage summary
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">📊 Current Coverage Summary</div>', unsafe_allow_html=True)
        st.metric("Coverage", f"{baseline_result.coverage_pct:.1f}%")
        st.metric("Avg Response Time", f"{baseline_result.avg_response_time:.1f} min")
        st.metric("Max Response Time", f"{baseline_result.max_response_time:.1f} min")
        st.metric("Covered Population", f"{baseline_result.covered_population:,}")

        if 'optimization_result' in st.session_state:
            or_ = st.session_state['optimization_result']
            improvement = compute_coverage_improvement(baseline_result, or_['after_result'])
            st.markdown("---")
            st.markdown('<div class="section-header">🚀 After GGDO Optimization</div>', unsafe_allow_html=True)
            st.metric("Coverage", f"{or_['after_result'].coverage_pct:.1f}%",
                       delta=f"+{improvement['coverage_improvement_pct']:.1f}%")
            st.metric("Avg Response Time", f"{or_['after_result'].avg_response_time:.1f} min",
                       delta=f"{-improvement['avg_response_improvement']:.1f} min")
            st.metric("New Stations Added", f"{improvement['stations_added']}")

    with col2:
        st.markdown('<div class="section-header">🏗️ System Architecture</div>', unsafe_allow_html=True)
        fig = create_system_architecture_diagram()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # Pipeline
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">⚡ GGDO Pipeline</div>', unsafe_allow_html=True)
    fig = create_pipeline_diagram()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ── PAGE: Fire Station Map ──────────────────────────────────────
elif page == "🗺️ Fire Station Map":
    st.markdown("""
    <h2 style='color:#F8FAFC;'>🗺️ Fire Station Map</h2>
    <p style='color:#94A3B8;'>Interactive map showing existing and candidate fire stations with coverage zones.</p>
    """, unsafe_allow_html=True)

    candidate_nodes = []
    display_rt = rt_baseline
    if 'optimization_result' in st.session_state:
        or_ = st.session_state['optimization_result']
        candidate_nodes = or_['candidate_nodes']
        display_rt = or_['rt_after']

    with st.spinner("Rendering map..."):
        from streamlit_folium import st_folium
        m = create_station_map(
            G, station_nodes, candidate_nodes,
            display_rt, hazards_gdf,
        )
        st_folium(m, width=None, height=600, returned_objects=[])


# ── PAGE: Coverage Analysis ─────────────────────────────────────
elif page == "📊 Coverage Analysis":
    st.markdown("""
    <h2 style='color:#F8FAFC;'>📊 Coverage Analysis</h2>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["🌡️ Heatmap", "📈 Response Times", "📋 District Breakdown"])

    with tab1:
        rt_display = rt_baseline
        if 'optimization_result' in st.session_state:
            rt_display = st.session_state['optimization_result']['rt_after']

        with st.spinner("Rendering coverage heatmap..."):
            from streamlit_folium import st_folium
            hm = create_coverage_heatmap(G, rt_display)
            st_folium(hm, width=None, height=600, returned_objects=[])

    with tab2:
        rt_display = rt_baseline
        if 'optimization_result' in st.session_state:
            rt_display = st.session_state['optimization_result']['rt_after']
        fig = create_response_time_histogram(rt_display)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        result = baseline_result
        if 'optimization_result' in st.session_state:
            result = st.session_state['optimization_result']['after_result']
        if result.per_district_stats:
            fig = create_district_coverage_chart(result.per_district_stats)
            st.plotly_chart(fig, use_container_width=True)

            # Table
            df = pd.DataFrame([
                {"District": d, **stats}
                for d, stats in result.per_district_stats.items()
            ]).sort_values("coverage_pct", ascending=False)
            st.dataframe(df, use_container_width=True, hide_index=True)


# ── PAGE: Station Rankings ──────────────────────────────────────
elif page == "🏆 Station Rankings":
    st.markdown("""
    <h2 style='color:#F8FAFC;'>🏆 Station Rankings</h2>
    <p style='color:#94A3B8;'>All stations ranked by population served and coverage contribution.</p>
    """, unsafe_allow_html=True)

    result = baseline_result
    if 'optimization_result' in st.session_state:
        result = st.session_state['optimization_result']['after_result']

    if result.per_station_stats:
        df = pd.DataFrame([{
            "Rank": i + 1,
            "Station": s.station_name,
            "District": s.district,
            "Population Served": s.population_served,
            "Coverage Nodes": s.n_covered_nodes,
            "Max Response (min)": s.coverage_radius_min,
        } for i, s in enumerate(result.per_station_stats)])

        # Summary metrics
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Total Stations", len(df))
        with c2:
            st.metric("Total Pop Served", f"{df['Population Served'].sum():,}")
        with c3:
            st.metric("Avg Coverage Nodes", f"{df['Coverage Nodes'].mean():.0f}")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Rank": st.column_config.NumberColumn("🏅 Rank", width="small"),
                "Population Served": st.column_config.NumberColumn("👥 Pop Served", format="%d"),
                "Max Response (min)": st.column_config.NumberColumn("⏱️ Max Response", format="%.1f"),
            }
        )


# ── PAGE: Algorithm Visualizer ──────────────────────────────────
elif page == "⚙️ Algorithm Visualizer":
    st.markdown("""
    <h2 style='color:#F8FAFC;'>⚙️ Algorithm Iteration Visualizer</h2>
    <p style='color:#94A3B8;'>Step through the GGDO optimization process and see how each rule improves coverage.</p>
    """, unsafe_allow_html=True)

    if 'optimization_result' not in st.session_state:
        st.warning("⚡ Run GGDO Optimization first using the sidebar button!")
    else:
        or_ = st.session_state['optimization_result']
        iterations = or_['iterations']

        # Coverage improvement chart
        fig = create_coverage_improvement_chart(iterations)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.markdown('<div class="section-header">📋 Iteration Log</div>', unsafe_allow_html=True)

        for it in iterations:
            rule_icons = {"Initial": "🎯", "P1": "🌱", "P2": "🗑️", "P3": "⚠️", "P4": "🏘️", "P5": "✅"}
            icon = rule_icons.get(it.rule_applied, "📌")

            with st.expander(
                f"{icon} Iteration {it.iteration} — Rule {it.rule_applied} "
                f"| Coverage: {it.coverage_score:.1f}% (Δ{it.delta_coverage:+.1f}%)",
                expanded=(it.iteration == 0 or it.rule_applied == "P5")
            ):
                st.markdown(f"**Description:** {it.rule_description}")
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("Coverage", f"{it.coverage_score:.1f}%",
                              delta=f"{it.delta_coverage:+.1f}%")
                with c2:
                    st.metric("Stations", it.n_stations)
                with c3:
                    st.metric("Avg Response", f"{it.avg_response_time:.1f} min")

                if it.new_stations:
                    st.success(f"✅ Added stations at nodes: {it.new_stations}")
                if it.removed_stations:
                    st.error(f"🗑️ Removed stations at nodes: {it.removed_stations}")

        # Before vs After comparison
        st.markdown("---")
        st.markdown('<div class="section-header">📊 Before vs After Comparison</div>', unsafe_allow_html=True)
        # matplotlib already imported at top
        fig = create_comparison_chart(baseline_result, or_['after_result'])
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


