"""
Maps Visualization Module
=========================
Creates interactive folium maps and publication-quality matplotlib figures
for fire station coverage visualization.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import folium
from folium.plugins import HeatMap
from branca.element import Template, MacroElement
import os


# Color scheme
COLORS = {
    "existing_station": "#2563EB",   # Blue
    "candidate_station": "#F59E0B",  # Amber
    "covered": "#10B981",            # Green
    "uncovered": "#EF4444",          # Red
    "hazard": "#7C3AED",             # Purple
    "road_edge": "#94A3B8",          # Slate
    "background": "#0F172A",         # Dark
}


def create_station_map(G, station_nodes, candidate_nodes=None,
                       response_times=None, hazards_gdf=None,
                       title="Tamil Nadu Fire Station Coverage"):
    """
    Create an interactive folium map showing fire stations and coverage.

    Parameters
    ----------
    G : networkx.DiGraph
    station_nodes : list - existing station node IDs
    candidate_nodes : list - candidate station node IDs
    response_times : dict - node_id → response time
    hazards_gdf : GeoDataFrame - hazard zones

    Returns
    -------
    folium.Map
    """
    # Center on Tamil Nadu
    center_lat = np.mean([G.nodes[n]["lat"] for n in G.nodes()])
    center_lon = np.mean([G.nodes[n]["lon"] for n in G.nodes()])

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=7,
        tiles="CartoDB dark_matter",
    )

    # Add hazard zones
    if hazards_gdf is not None:
        for _, hz in hazards_gdf.iterrows():
            folium.GeoJson(
                hz.geometry.__geo_interface__,
                style_function=lambda x: {
                    "fillColor": COLORS["hazard"],
                    "color": COLORS["hazard"],
                    "weight": 2,
                    "fillOpacity": 0.3,
                },
                tooltip=f"⚠ {hz.get('name', 'Hazard Zone')} (Severity: {hz.get('severity', 0):.1f})",
            ).add_to(m)

    # Add coverage zones as colored markers
    if response_times:
        for node in G.nodes():
            rt = response_times.get(node, float('inf'))
            pop = G.nodes[node].get("population", 0)
            if G.nodes[node].get("is_station", False):
                continue
            zone = G.nodes[node].get("zone_type", "rural")
            threshold = 8.0 if zone in ("urban", "peri-urban") else 15.0

            color = "green" if rt <= threshold else ("orange" if rt <= threshold * 1.5 else "red")
            folium.CircleMarker(
                location=[G.nodes[node]["lat"], G.nodes[node]["lon"]],
                radius=max(2, min(8, pop / 100000)),
                color=color,
                fill=True,
                fillOpacity=0.5,
                tooltip=f"{G.nodes[node].get('district', '')}<br>"
                        f"Pop: {pop:,}<br>"
                        f"Response: {rt:.1f} min<br>"
                        f"Zone: {zone}",
            ).add_to(m)

    # Add existing stations with premium markers
    for sn in station_nodes:
        if sn not in G:
            continue
        folium.Marker(
            location=[G.nodes[sn]["lat"], G.nodes[sn]["lon"]],
            icon=folium.DivIcon(html=f"""
                <div style="background-color: {COLORS['existing_station']}; 
                            width: 14px; height: 14px; border: 2px solid white; 
                            border-radius: 50%; box-shadow: 0 0 10px {COLORS['existing_station']};">
                </div>
            """),
            tooltip=f"<b>🚒 EXISTING: {G.nodes[sn].get('station_name', f'STATION {sn}').upper()}</b><br>"
                    f"District: {G.nodes[sn].get('district', 'N/A')}<br>"
                    f"Network Node ID: {sn}",
        ).add_to(m)

    # Add candidate stations with amber glow
    if candidate_nodes:
        for cn in candidate_nodes:
            if cn not in G:
                continue
            folium.Marker(
                location=[G.nodes[cn]["lat"], G.nodes[cn]["lon"]],
                icon=folium.DivIcon(html=f"""
                    <div style="background-color: {COLORS['candidate_station']}; 
                                width: 18px; height: 18px; border: 2px solid white; 
                                border-radius: 50%; box-shadow: 0 0 15px {COLORS['candidate_station']}; 
                                animation: pulse 2s infinite;">
                    </div>
                """),
                tooltip=f"<b>⭐ GGDO OPTIMIZED: {G.nodes[cn].get('station_name', f'CANDIDATE {cn}').upper()}</b><br>"
                        f"District: {G.nodes[cn].get('district', 'N/A')}<br>"
                        f"Status: Priority Candidate Node",
            ).add_to(m)

    # Add title
    title_html = f'''
    <div style="position: fixed; top: 10px; left: 50%; transform: translateX(-50%);
                z-index: 1000; background: rgba(15,23,42,0.9); color: white;
                padding: 10px 20px; border-radius: 8px; font-family: Arial;
                font-size: 16px; font-weight: bold; border: 1px solid #334155;">
        🔥 {title}
    </div>
    '''
    m.get_root().html.add_child(folium.Element(title_html))

    # Legend with "Control Room" design using MacroElement for robustness
    template = f"""
    {{% macro html(this, kwargs) %}}
    <div id="legend_v5_final" 
         style="position: fixed; bottom: 30px; right: 30px; z-index: 1000;
                background: rgba(15, 23, 42, 0.85); backdrop-filter: blur(12px);
                -webkit-backdrop-filter: blur(12px); color: #F8FAFC; 
                padding: 16px 20px; border-radius: 16px; 
                font-family: 'Inter', sans-serif; font-size: 11px;
                border: 1px solid rgba(255, 255, 255, 0.1); 
                box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.3);">
        
        <div style="margin-bottom: 12px; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 8px;">
            <b style="font-size: 12px; letter-spacing: 0.05em; color: #94A3B8;">STRATEGIC ASSETS</b>
            <div style="display: flex; align-items: center; margin-top: 8px; margin-bottom: 6px;">
                <div style="width: 12px; height: 12px; border-radius: 50%; background: {COLORS['existing_station']}; margin-right: 10px; border: 2px solid white; box-shadow: 0 0 8px {COLORS['existing_station']};"></div> 
                <span style="font-weight: 500;">Existing Facility</span>
            </div>
            <div style="display: flex; align-items: center;">
                <div style="width: 12px; height: 12px; border-radius: 50%; background: {COLORS['candidate_station']}; margin-right: 10px; border: 2px solid white; box-shadow: 0 0 8px {COLORS['candidate_station']};"></div> 
                <span style="font-weight: 500;">GGDO Optimized Node</span>
            </div>
        </div>

        <div>
            <b style="font-size: 12px; letter-spacing: 0.05em; color: #94A3B8;">RESPONSE ANALYSIS</b>
            <div style="display: flex; align-items: center; margin-top: 8px; margin-bottom: 6px;">
                <div style="width: 10px; height: 10px; border-radius: 50%; background: {COLORS['covered']}; margin-right: 12px;"></div> 
                <span>Adequate Coverage</span>
            </div>
            <div style="display: flex; align-items: center; margin-bottom: 6px;">
                <div style="width: 10px; height: 10px; border-radius: 50%; background: #F59E0B; margin-right: 12px;"></div> 
                <span>Extended Service Zone</span>
            </div>
            <div style="display: flex; align-items: center; margin-bottom: 6px;">
                <div style="width: 10px; height: 10px; border-radius: 50%; background: {COLORS['uncovered']}; margin-right: 12px;"></div> 
                <span>Infrastructure Gap</span>
            </div>
            <div style="display: flex; align-items: center;">
                <div style="width: 10px; height: 10px; border-radius: 2px; background: {COLORS['hazard']}; margin-right: 12px; opacity: 0.6;"></div> 
                <span>Active Hazard Zone</span>
            </div>
        </div>
    </div>
    <style>
        @keyframes pulse {{
            0% {{ box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.7); }}
            70% {{ box-shadow: 0 0 0 10px rgba(245, 158, 11, 0); }}
            100% {{ box-shadow: 0 0 0 0 rgba(245, 158, 11, 0); }}
        }}
    </style>
    {{% endmacro %}}
    """
    
    class Legend(MacroElement):
        def __init__(self, template):
            super(Legend, self).__init__()
            self._template = Template(template)

    m.add_child(Legend(template))

    return m


def create_coverage_heatmap(G, response_times, title="Response Time Heatmap"):
    """Create a heatmap of response times."""
    center_lat = np.mean([G.nodes[n]["lat"] for n in G.nodes()])
    center_lon = np.mean([G.nodes[n]["lon"] for n in G.nodes()])

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=7,
        tiles="CartoDB dark_matter",
    )

    # Create heat data: [lat, lon, intensity]
    # Invert: high response time = high heat intensity
    heat_data = []
    for node in G.nodes():
        rt = response_times.get(node, 0)
        if rt < float('inf'):
            pop = G.nodes[node].get("population", 1)
            # Weight by population and response time
            intensity = rt * (pop / 10000)
            heat_data.append([G.nodes[node]["lat"], G.nodes[node]["lon"], intensity])

    HeatMap(
        heat_data,
        min_opacity=0.2,
        radius=25,
        blur=15,
        gradient={
            '0.0': '#10B981',  # Green (fast)
            '0.3': '#F59E0B',  # Amber
            '0.6': '#F97316',  # Orange
            '1.0': '#EF4444',  # Red (slow)
        },
    ).add_to(m)

    title_html = f'''
    <div style="position: fixed; top: 10px; left: 50%; transform: translateX(-50%);
                z-index: 1000; background: rgba(15,23,42,0.9); color: white;
                padding: 10px 20px; border-radius: 8px; font-family: Arial;
                font-size: 16px; font-weight: bold; border: 1px solid #334155;">
        🌡️ {title}
    </div>
    '''
    m.get_root().html.add_child(folium.Element(title_html))

    return m


def create_network_graph_figure(G, save_path=None, dpi=150):
    """
    Create publication-quality figure of the Tamil Nadu road network graph.
    (Figure 1)
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 14), facecolor=COLORS["background"])
    ax.set_facecolor(COLORS["background"])

    # Draw edges
    for u, v, data in G.edges(data=True):
        ax.plot(
            [G.nodes[u]["lon"], G.nodes[v]["lon"]],
            [G.nodes[u]["lat"], G.nodes[v]["lat"]],
            color=COLORS["road_edge"], alpha=0.15, linewidth=0.3
        )

    # Draw nodes colored by population
    pops = [G.nodes[n].get("population", 0) for n in G.nodes()]
    lons = [G.nodes[n]["lon"] for n in G.nodes()]
    lats = [G.nodes[n]["lat"] for n in G.nodes()]

    scatter = ax.scatter(
        lons, lats,
        c=pops, cmap="YlOrRd", s=[max(3, p / 50000) for p in pops],
        alpha=0.7, edgecolors='none', zorder=5
    )

    # Highlight stations
    station_lons = [G.nodes[n]["lon"] for n in G.nodes() if G.nodes[n].get("is_station")]
    station_lats = [G.nodes[n]["lat"] for n in G.nodes() if G.nodes[n].get("is_station")]
    ax.scatter(
        station_lons, station_lats,
        c=COLORS["existing_station"], s=50, marker="^",
        edgecolors="white", linewidths=0.5, zorder=10, label="Fire Stations"
    )

    cbar = plt.colorbar(scatter, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Population", color="white", fontsize=11)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color="white")

    ax.set_title("Tamil Nadu Road Network Graph", color="white", fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Longitude", color="white", fontsize=11)
    ax.set_ylabel("Latitude", color="white", fontsize=11)
    ax.tick_params(colors="white")
    ax.legend(facecolor="#1E293B", edgecolor="#334155", labelcolor="white", fontsize=9)

    for spine in ax.spines.values():
        spine.set_color("#334155")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"✓ Saved: {save_path}")
    return fig


def create_existing_coverage_figure(G, response_times, save_path=None, dpi=150):
    """
    Create figure showing existing fire station coverage.
    (Figure 2)
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 14), facecolor=COLORS["background"])
    ax.set_facecolor(COLORS["background"])

    # Draw edges
    for u, v, data in G.edges(data=True):
        ax.plot(
            [G.nodes[u]["lon"], G.nodes[v]["lon"]],
            [G.nodes[u]["lat"], G.nodes[v]["lat"]],
            color=COLORS["road_edge"], alpha=0.1, linewidth=0.3
        )

    # Color nodes by response time
    for node in G.nodes():
        rt = response_times.get(node, float('inf'))
        zone = G.nodes[node].get("zone_type", "rural")
        threshold = 8.0 if zone in ("urban", "peri-urban") else 15.0

        if rt <= threshold:
            color = COLORS["covered"]
            alpha = 0.7
        elif rt <= threshold * 2:
            color = "#F59E0B"
            alpha = 0.6
        else:
            color = COLORS["uncovered"]
            alpha = 0.8

        pop = G.nodes[node].get("population", 0)
        ax.scatter(
            G.nodes[node]["lon"], G.nodes[node]["lat"],
            c=color, s=max(3, pop / 50000), alpha=alpha,
            edgecolors='none', zorder=5
        )

    # Stations
    for n in G.nodes():
        if G.nodes[n].get("is_station"):
            ax.scatter(
                G.nodes[n]["lon"], G.nodes[n]["lat"],
                c=COLORS["existing_station"], s=60, marker="^",
                edgecolors="white", linewidths=0.5, zorder=10
            )

    # Legend markers
    ax.scatter([], [], c=COLORS["covered"], s=30, label="Covered")
    ax.scatter([], [], c="#F59E0B", s=30, label="Partially Covered")
    ax.scatter([], [], c=COLORS["uncovered"], s=30, label="Uncovered")
    ax.scatter([], [], c=COLORS["existing_station"], s=30, marker="^", label="Fire Station")

    ax.set_title("Existing Fire Station Coverage", color="white", fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Longitude", color="white", fontsize=11)
    ax.set_ylabel("Latitude", color="white", fontsize=11)
    ax.tick_params(colors="white")
    ax.legend(facecolor="#1E293B", edgecolor="#334155", labelcolor="white", fontsize=9)
    for spine in ax.spines.values():
        spine.set_color("#334155")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"✓ Saved: {save_path}")
    return fig


def create_coverage_gap_figure(G, response_times, save_path=None, dpi=150):
    """
    Create coverage gap heatmap figure.
    (Figure 3)
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 14), facecolor=COLORS["background"])
    ax.set_facecolor(COLORS["background"])

    lons = [G.nodes[n]["lon"] for n in G.nodes()]
    lats = [G.nodes[n]["lat"] for n in G.nodes()]
    rts = []
    for n in G.nodes():
        rt = response_times.get(n, float('inf'))
        rts.append(min(rt, 30))  # Cap at 30 for visualization

    # Custom colormap: green → yellow → red
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "coverage", ["#10B981", "#F59E0B", "#EF4444"]
    )

    scatter = ax.scatter(
        lons, lats, c=rts, cmap=cmap,
        s=[max(5, G.nodes[n].get("population", 0) / 30000) for n in G.nodes()],
        alpha=0.8, edgecolors='none', zorder=5
    )

    cbar = plt.colorbar(scatter, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Response Time (minutes)", color="white", fontsize=11)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color="white")

    ax.set_title("Coverage Gap Analysis", color="white", fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Longitude", color="white", fontsize=11)
    ax.set_ylabel("Latitude", color="white", fontsize=11)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#334155")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"✓ Saved: {save_path}")
    return fig
