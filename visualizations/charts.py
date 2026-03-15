"""
Charts Visualization Module
============================
Creates plotly interactive charts and matplotlib publication figures
for GGDO optimization analysis.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os

# Professional Theme
DARK_BG = "#0F172A"
CARD_BG = "#1E293B"
BORDER = "rgba(51, 65, 85, 0.5)"
TEXT = "#F8FAFC"
ACCENT_BLUE = "#3B82F6"
ACCENT_EMERALD = "#10B981"
ACCENT_AMBER = "#F59E0B"
ACCENT_RED = "#EF4444"
ACCENT_INDIGO = "#6366F1"


def create_response_time_histogram(response_times, title="Response Time Distribution"):
    """
    Create interactive histogram of response times. (Dashboard panel 3)
    """
    times = [t for t in response_times.values() if t < float('inf')]

    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=times,
        nbinsx=40,
        marker_color=ACCENT_BLUE,
        marker_line_color=DARK_BG,
        marker_line_width=1,
        opacity=0.85,
        name="Response Time",
    ))

    # Add threshold lines
    fig.add_vline(x=8, line_dash="dash", line_color=ACCENT_GREEN,
                  annotation_text="Urban Threshold (8 min)",
                  annotation_font_color=ACCENT_GREEN)
    fig.add_vline(x=15, line_dash="dash", line_color=ACCENT_AMBER,
                  annotation_text="Rural Threshold (15 min)",
                  annotation_font_color=ACCENT_AMBER)

    fig.update_layout(
        title=dict(
            text=f"<b>{title.upper()}</b>", 
            font=dict(color=TEXT, size=20, family="Inter")
        ),
        xaxis_title="RESPONSE TIME (MINUTES)",
        yaxis_title="FREQUENCY (NODES)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(30, 41, 59, 0.3)",
        font=dict(color=TEXT, family="Inter"),
        showlegend=False,
        height=450,
        margin=dict(l=40, r=40, t=60, b=40),
        bargap=0.1,
    )

    return fig


def create_coverage_improvement_chart(iterations, title="Coverage Improvement Over Iterations"):
    """
    Create chart showing coverage improvement across GGDO iterations. (Figure 6)
    """
    iter_nums = list(range(len(iterations)))
    coverages = [it.coverage_score for it in iterations]
    rules = [it.rule_applied for it in iterations]
    n_stations = [it.n_stations for it in iterations]

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Coverage line
    fig.add_trace(go.Scatter(
        x=iter_nums, y=coverages,
        mode="lines+markers",
        name="Coverage %",
        line=dict(color=ACCENT_GREEN, width=3),
        marker=dict(size=10, symbol="circle"),
        hovertemplate="Iteration %{x}<br>Coverage: %{y:.1f}%<br>Rule: %{text}",
        text=rules,
    ), secondary_y=False)

    # Station count bars
    fig.add_trace(go.Bar(
        x=iter_nums, y=n_stations,
        name="Station Count",
        marker_color=ACCENT_BLUE,
        opacity=0.4,
    ), secondary_y=True)

    # Color markers by rule type
    rule_colors = {"P1": ACCENT_AMBER, "P2": ACCENT_RED, "P3": ACCENT_PURPLE,
                   "P4": "#06B6D4", "P5": "#EC4899", "Initial": ACCENT_BLUE}
    for i, rule in enumerate(rules):
        if rule in rule_colors:
            fig.add_trace(go.Scatter(
                x=[i], y=[coverages[i]],
                mode="markers",
                marker=dict(size=14, color=rule_colors[rule], symbol="diamond",
                            line=dict(width=2, color="white")),
                name=f"Rule {rule}" if rule != "Initial" else "Initial",
                showlegend=(rule not in [r for r in rules[:i]]),
                hovertemplate=f"Rule {rule}<br>Coverage: {coverages[i]:.1f}%",
            ), secondary_y=False)

    fig.update_layout(
        title=dict(text=title, font=dict(color=TEXT, size=18)),
        xaxis_title="Iteration",
        template="plotly_dark",
        paper_bgcolor=DARK_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT),
        height=500,
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.5)",
            bordercolor=BORDER,
            font=dict(color=TEXT, family="Inter", size=11),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
    )
    fig.update_yaxes(title_text="Coverage %", secondary_y=False)
    fig.update_yaxes(title_text="Number of Stations", secondary_y=True)

    return fig


def create_district_coverage_chart(per_district_stats):
    """Create bar chart of per-district coverage."""
    districts = sorted(per_district_stats.keys())
    coverages = [per_district_stats[d]["coverage_pct"] for d in districts]
    pops = [per_district_stats[d]["total_pop"] for d in districts]

    colors = [ACCENT_GREEN if c >= 80 else (ACCENT_AMBER if c >= 50 else ACCENT_RED) for c in coverages]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=districts, y=coverages,
        marker_color=colors,
        text=[f"{c:.0f}%" for c in coverages],
        textposition="outside",
        hovertemplate="%{x}<br>Coverage: %{y:.1f}%<br>Population: %{customdata:,}",
        customdata=pops,
    ))

    fig.update_layout(
        title=dict(
            text=f"<b>DISTRICT COVERAGE MATRICES</b>", 
            font=dict(color=TEXT, size=18, family="Inter")
        ),
        xaxis_title="ADMINISTRATIVE DISTRICT",
        yaxis_title="COVERAGE ADEQUACY (%)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(30, 41, 59, 0.3)",
        font=dict(color=TEXT, size=10, family="Inter"),
        height=500,
        xaxis_tickangle=-45,
        yaxis_range=[0, 110],
        margin=dict(l=40, r=40, t=60, b=100),
    )
    return fig


def create_pipeline_diagram(save_path=None, dpi=150):
    """
    Create GGDO pipeline architecture diagram. (Figure 5)
    """
    fig, ax = plt.subplots(figsize=(16, 6), facecolor=DARK_BG)
    ax.set_facecolor(DARK_BG)
    ax.set_xlim(-0.5, 6.5)
    ax.set_ylim(-1, 2.5)
    ax.axis('off')

    stages = [
        ("Data\nIngestion", "D", "#3B82F6"),
        ("Graph\nConstruction", "G", "#8B5CF6"),
        ("Grammar\nEngine", "AI", "#F59E0B"),
        ("Dijkstra\nEvaluation", "SP", "#10B981"),
        ("Coverage\nEvaluation", "CE", "#EF4444"),
        ("Iteration\nLoop", "IT", "#EC4899"),
    ]

    for i, (label, icon, color) in enumerate(stages):
        # Draw box
        box = FancyBboxPatch(
            (i - 0.35, 0.2), 0.7, 1.4,
            boxstyle="round,pad=0.1",
            facecolor=color + "30",
            edgecolor=color,
            linewidth=2,
        )
        ax.add_patch(box)

        ax.text(i, 1.25, icon, fontsize=20, ha='center', va='center',
                color=color, fontweight='bold', family='sans-serif')
        ax.text(i, 0.65, label, fontsize=10, ha='center', va='center',
                color=TEXT, fontweight='bold', family='sans-serif')

        # Draw arrow
        if i < len(stages) - 1:
            ax.annotate(
                '', xy=(i + 0.5, 0.9), xytext=(i + 0.4, 0.9),
                arrowprops=dict(arrowstyle='->', color=TEXT, lw=2),
            )

    # Feedback loop arrow
    ax.annotate(
        '', xy=(2.0, 0.1), xytext=(5.0, 0.1),
        arrowprops=dict(arrowstyle='->', color='#EC4899', lw=2,
                        connectionstyle="arc3,rad=0.3"),
    )
    ax.text(3.5, -0.35, "Iterate until convergence (Δφ ≤ 0)",
            color='#EC4899', fontsize=10, ha='center', style='italic')

    ax.set_title("GGDO Pipeline Architecture",
                 color=TEXT, fontsize=18, fontweight='bold', pad=20, family='sans-serif')

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f"✓ Saved: {save_path}")
    return fig


def create_rule_visualization(G, new_station_node, save_path=None, dpi=150):
    """
    Visualize Graph Grammar Rule P1 — before and after transformation. (Figure 4)
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor=DARK_BG)

    for ax_idx, (ax, title, show_candidate) in enumerate(zip(
        axes, ["Before P1: Uncovered High-Pop Node", "After P1: Station Seeded"],
        [False, True]
    )):
        ax.set_facecolor(DARK_BG)

        # Get local neighborhood
        if new_station_node in G:
            neighbors = set()
            for u, v in G.edges():
                if u == new_station_node or v == new_station_node:
                    neighbors.add(u)
                    neighbors.add(v)
            # Extend to 2-hop
            neighbors2 = set(neighbors)
            for n in neighbors:
                for u, v in G.edges():
                    if u == n or v == n:
                        neighbors2.add(u)
                        neighbors2.add(v)
            local_nodes = list(neighbors2)[:50]
        else:
            local_nodes = list(G.nodes())[:50]

        # Draw edges
        for u, v in G.edges():
            if u in local_nodes and v in local_nodes:
                ax.plot(
                    [G.nodes[u]["lon"], G.nodes[v]["lon"]],
                    [G.nodes[u]["lat"], G.nodes[v]["lat"]],
                    color="#94A3B8", alpha=0.2, linewidth=0.5
                )

        # Draw nodes
        for n in local_nodes:
            is_sta = G.nodes[n].get("is_station", False) and G.nodes[n].get("station_type") != "candidate"
            pop = G.nodes[n].get("population", 0)

            if n == new_station_node and show_candidate:
                ax.scatter(G.nodes[n]["lon"], G.nodes[n]["lat"],
                           c=ACCENT_AMBER, s=200, marker="*",
                           edgecolors="white", linewidths=1.5, zorder=15)
                ax.annotate("NEW\nSTATION", (G.nodes[n]["lon"], G.nodes[n]["lat"]),
                            textcoords="offset points", xytext=(15, 15),
                            color=ACCENT_AMBER, fontsize=9, fontweight='bold',
                            arrowprops=dict(arrowstyle='->', color=ACCENT_AMBER))
            elif n == new_station_node and not show_candidate:
                # Highlight uncovered node
                ax.scatter(G.nodes[n]["lon"], G.nodes[n]["lat"],
                           c=ACCENT_RED, s=150, marker="o",
                           edgecolors="white", linewidths=1, zorder=15)
                ax.annotate("UNCOVERED\nHIGH-POP", (G.nodes[n]["lon"], G.nodes[n]["lat"]),
                            textcoords="offset points", xytext=(15, 15),
                            color=ACCENT_RED, fontsize=9, fontweight='bold',
                            arrowprops=dict(arrowstyle='->', color=ACCENT_RED))
            elif is_sta:
                ax.scatter(G.nodes[n]["lon"], G.nodes[n]["lat"],
                           c=ACCENT_BLUE, s=80, marker="^",
                           edgecolors="white", linewidths=0.5, zorder=10)
            else:
                ax.scatter(G.nodes[n]["lon"], G.nodes[n]["lat"],
                           c="#64748B", s=max(5, pop / 50000), alpha=0.6, zorder=5)

        ax.set_title(title, color=TEXT, fontsize=13, fontweight='bold')
        ax.tick_params(colors=TEXT)
        for spine in ax.spines.values():
            spine.set_color(BORDER)

    fig.suptitle("Graph Grammar Rule P1 — Station Seed Transformation",
                 color=TEXT, fontsize=16, fontweight='bold', y=1.02)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f"✓ Saved: {save_path}")
    return fig


def create_system_architecture_diagram(save_path=None, dpi=150):
    """
    Create 4-layer system architecture diagram.
    """
    fig, ax = plt.subplots(figsize=(14, 10), facecolor=DARK_BG)
    ax.set_facecolor(DARK_BG)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    layers = [
        ("Layer 1: Data Ingestion", ["OpenStreetMap\nRoad Network", "Census 2011\nPopulation", "TNFRS Fire\nStations", "Hazard Zone\nRegistry"], "#3B82F6", 7.5),
        ("Layer 2: Graph Construction", ["Node Generation\n(V)", "Edge Generation\n(E)", "Weight Assignment\n(w)", "Attribute\nMapping"], "#8B5CF6", 5.5),
        ("Layer 3: Grammar Engine", ["P1: Station\nSeed", "P2: Redundancy\nElimination", "P3: Hazard\nBoost", "P4: Rural\nCorridor"], "#F59E0B", 3.5),
        ("Layer 4: Optimization Engine", ["Dijkstra\nShortest Path", "Coverage\nEvaluation φ", "Convergence\nCheck (P5)", "Result\nExport"], "#10B981", 1.5),
    ]

    for layer_name, items, color, y in layers:
        # Layer background
        layer_box = FancyBboxPatch(
            (0.3, y - 0.6), 9.4, 1.7,
            boxstyle="round,pad=0.1",
            facecolor=color + "15",
            edgecolor=color,
            linewidth=2,
        )
        ax.add_patch(layer_box)
        ax.text(0.6, y + 0.85, layer_name, color=color, fontsize=13,
                fontweight='bold', va='center', family='sans-serif')

        # Items
        for i, item in enumerate(items):
            x = 1.5 + i * 2.2
            item_box = FancyBboxPatch(
                (x - 0.8, y - 0.4), 1.6, 0.9,
                boxstyle="round,pad=0.08",
                facecolor=CARD_BG,
                edgecolor=color + "80",
                linewidth=1.5,
            )
            ax.add_patch(item_box)
            ax.text(x, y, item, color=TEXT, fontsize=8.5,
                    ha='center', va='center', family='sans-serif')

        # Down arrow between layers
        if y > 2:
            ax.annotate('', xy=(5, y - 0.7), xytext=(5, y - 0.6),
                        arrowprops=dict(arrowstyle='->', color=TEXT, lw=2))

    ax.set_title("GGDO System Architecture",
                 color=TEXT, fontsize=18, fontweight='bold', pad=20, family='sans-serif')

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f"✓ Saved: {save_path}")
    return fig


def create_comparison_chart(before_result, after_result, save_path=None, dpi=150):
    """
    Create before/after coverage comparison chart. (Figure 6 - matplotlib version)
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=DARK_BG)

    metrics = [
        ("Coverage %", before_result.coverage_pct, after_result.coverage_pct, "%"),
        ("Avg Response Time", before_result.avg_response_time, after_result.avg_response_time, " min"),
        ("Stations", len(before_result.per_station_stats), len(after_result.per_station_stats), ""),
    ]

    for ax, (label, before, after, unit) in zip(axes, metrics):
        ax.set_facecolor(DARK_BG)
        bars = ax.bar(
            ["Before\nGGDO", "After\nGGDO"],
            [before, after],
            color=[ACCENT_RED + "CC", ACCENT_GREEN + "CC"],
            edgecolor=[ACCENT_RED, ACCENT_GREEN],
            linewidth=2,
            width=0.5,
        )
        ax.set_title(label, color=TEXT, fontsize=14, fontweight='bold')
        ax.tick_params(colors=TEXT)
        for spine in ax.spines.values():
            spine.set_color(BORDER)

        # Value labels
        for bar, val in zip(bars, [before, after]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{val:.1f}{unit}", ha='center', va='bottom',
                    color=TEXT, fontsize=12, fontweight='bold')

    fig.suptitle("Coverage Improvement: Before vs After GGDO",
                 color=TEXT, fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f"✓ Saved: {save_path}")
    return fig
