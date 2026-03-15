"""
Graph Builder Module
====================
Constructs a weighted directed graph from population, station, and hazard data.
Supports two modes:
  1. Real OSMnx road network from OpenStreetMap
  2. Synthetic Delaunay triangulation (fallback)
"""

import numpy as np
import networkx as nx
from scipy.spatial import Delaunay
from shapely.geometry import Point


# Speed limits by zone type (km/h) — NHAI / IRC standards
SPEED_LIMITS = {
    "urban": 40,
    "peri-urban": 50,
    "rural": 60,
    "hill": 30,
}

# Traffic congestion factors by zone type
TRAFFIC_FACTORS = {
    "urban": 1.5,
    "peri-urban": 1.2,
    "rural": 1.0,
    "hill": 1.3,
}


def _haversine_km(lat1, lon1, lat2, lon2):
    """Calculate distance in km between two lat/lon points."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def build_graph(population_df, stations_df, hazards_gdf,
                osm_graph=None, max_edge_km=50, seed=42):
    """
    Build a weighted directed graph G = (V, E, w).

    If osm_graph is provided (from OSMnx), uses the real road network
    and maps population/station data onto nearest OSM nodes.
    Otherwise, builds a synthetic graph using Delaunay triangulation.

    Parameters
    ----------
    population_df : pd.DataFrame
    stations_df : pd.DataFrame
    hazards_gdf : gpd.GeoDataFrame
    osm_graph : networkx.MultiDiGraph or None
        Real OSMnx road graph (if available)
    max_edge_km : float
    seed : int

    Returns
    -------
    G : networkx.DiGraph
    """
    if osm_graph is not None:
        return _build_from_osm(osm_graph, population_df, stations_df, hazards_gdf)
    else:
        return _build_from_delaunay(population_df, stations_df, hazards_gdf,
                                    max_edge_km, seed)


def _build_from_osm(osm_graph, population_df, stations_df, hazards_gdf):
    """
    Build graph from real OpenStreetMap road network.
    Maps population and station data onto nearest OSM nodes.
    """
    # Convert MultiDiGraph to DiGraph
    if isinstance(osm_graph, nx.MultiDiGraph):
        G = nx.DiGraph()
        for node, data in osm_graph.nodes(data=True):
            lat = data.get('y', data.get('lat', 0))
            lon = data.get('x', data.get('lon', 0))
            G.add_node(node, lat=lat, lon=lon,
                       population=0, hazard_score=0.0,
                       is_station=False, station_type=None,
                       district="Unknown", zone_type="rural")
        for u, v, data in osm_graph.edges(data=True):
            length_m = data.get('length', 1000)  # meters
            length_km = length_m / 1000.0

            # Get speed from OSM or estimate
            maxspeed = data.get('maxspeed', None)
            if isinstance(maxspeed, list):
                maxspeed = maxspeed[0]
            if isinstance(maxspeed, str):
                try:
                    speed = float(maxspeed.replace(' km/h', '').replace(' mph', ''))
                except ValueError:
                    speed = 40
            elif maxspeed:
                speed = float(maxspeed)
            else:
                highway = data.get('highway', 'residential')
                if isinstance(highway, list):
                    highway = highway[0]
                speed_map = {
                    'motorway': 80, 'trunk': 65, 'primary': 55,
                    'secondary': 45, 'tertiary': 40, 'residential': 30,
                    'service': 20, 'unclassified': 35,
                }
                speed = speed_map.get(highway, 35)

            travel_time = (length_km / max(speed, 5)) * 60  # minutes

            if not G.has_edge(u, v):
                G.add_edge(u, v,
                           length_km=round(length_km, 3),
                           speed_limit=speed,
                           traffic_factor=1.0,
                           travel_time_min=round(travel_time, 2))
    elif isinstance(osm_graph, nx.DiGraph):
        G = osm_graph.copy()
        # Ensure all nodes have required attributes
        for node in G.nodes():
            G.nodes[node].setdefault('population', 0)
            G.nodes[node].setdefault('hazard_score', 0.0)
            G.nodes[node].setdefault('is_station', False)
            G.nodes[node].setdefault('station_type', None)
            G.nodes[node].setdefault('district', 'Unknown')
            G.nodes[node].setdefault('zone_type', 'rural')
            if 'lat' not in G.nodes[node]:
                G.nodes[node]['lat'] = G.nodes[node].get('y', 0)
                G.nodes[node]['lon'] = G.nodes[node].get('x', 0)
        # Ensure edges have travel_time_min
        for u, v, data in G.edges(data=True):
            if 'travel_time_min' not in data:
                length_km = data.get('length_km', data.get('length', 1000) / 1000)
                speed = data.get('speed_limit', 40)
                data['travel_time_min'] = round((length_km / max(speed, 5)) * 60, 2)
                data['length_km'] = round(length_km, 3)
    else:
        raise ValueError(f"Unsupported graph type: {type(osm_graph)}")

    # Build spatial index of graph nodes for nearest-neighbor matching
    node_list = list(G.nodes())
    node_lats = np.array([G.nodes[n]['lat'] for n in node_list])
    node_lons = np.array([G.nodes[n]['lon'] for n in node_list])

    # --- Map population data onto nearest graph nodes ---
    for _, row in population_df.iterrows():
        dists = np.sqrt((node_lats - row['lat'])**2 + (node_lons - row['lon'])**2)
        nearest_idx = np.argmin(dists)
        nearest_node = node_list[nearest_idx]
        G.nodes[nearest_node]['population'] += int(row['population'])
        G.nodes[nearest_node]['district'] = row['district']
        G.nodes[nearest_node]['zone_type'] = row.get('zone_type', 'rural')

    # --- Compute hazard scores ---
    for node in node_list:
        lat, lon = G.nodes[node]['lat'], G.nodes[node]['lon']
        point = Point(lon, lat)
        hazard_score = 0.0
        for _, hz in hazards_gdf.iterrows():
            if hz.geometry.contains(point):
                hazard_score = max(hazard_score, hz['severity'])
            else:
                dist = hz.geometry.distance(point)
                if dist < 0.1:
                    hazard_score = max(hazard_score, hz['severity'] * (1 - dist / 0.1))
        G.nodes[node]['hazard_score'] = round(hazard_score, 3)

    # --- Map fire stations onto nearest graph nodes ---
    for _, srow in stations_df.iterrows():
        dists = np.sqrt((node_lats - srow['lat'])**2 + (node_lons - srow['lon'])**2)
        nearest_idx = np.argmin(dists)
        nearest_node = node_list[nearest_idx]
        G.nodes[nearest_node]['is_station'] = True
        G.nodes[nearest_node]['station_type'] = srow.get('type', 'existing')
        G.nodes[nearest_node]['station_name'] = srow['name']

    # --- Apply traffic factors based on zone type ---
    for u, v, data in G.edges(data=True):
        zone = G.nodes[u].get('zone_type', 'rural')
        traffic = TRAFFIC_FACTORS.get(zone, 1.0)
        data['traffic_factor'] = traffic
        data['travel_time_min'] = round(data['travel_time_min'] * traffic, 2)

    print(f"  ✓ Built graph from OSM: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"    Stations mapped: {sum(1 for n in G.nodes() if G.nodes[n].get('is_station'))}")
    print(f"    Pop nodes mapped: {sum(1 for n in G.nodes() if G.nodes[n].get('population', 0) > 0)}")

    return G


def _build_from_delaunay(population_df, stations_df, hazards_gdf,
                          max_edge_km=50, seed=42):
    """
    Build synthetic graph using Delaunay triangulation (fallback mode).
    """
    rng = np.random.RandomState(seed)
    G = nx.DiGraph()

    # --- Add population nodes ---
    for _, row in population_df.iterrows():
        nid = int(row["node_id"])
        point = Point(row["lon"], row["lat"])
        hazard_score = 0.0
        for _, hz in hazards_gdf.iterrows():
            if hz.geometry.contains(point):
                hazard_score = max(hazard_score, hz["severity"])
            else:
                dist = hz.geometry.distance(point)
                if dist < 0.1:
                    hazard_score = max(hazard_score, hz["severity"] * (1 - dist / 0.1))

        G.add_node(nid,
                   lat=row["lat"], lon=row["lon"],
                   population=int(row["population"]),
                   district=row["district"],
                   zone_type=row.get("zone_type", "rural"),
                   is_station=False, station_type=None,
                   hazard_score=round(hazard_score, 3))

    # --- Map stations to nearest population nodes ---
    for _, srow in stations_df.iterrows():
        dists = population_df.apply(
            lambda r: _haversine_km(r["lat"], r["lon"], srow["lat"], srow["lon"]), axis=1
        )
        nearest_idx = dists.idxmin()
        nearest_node_id = int(population_df.loc[nearest_idx, "node_id"])
        if nearest_node_id in G:
            G.nodes[nearest_node_id]["is_station"] = True
            G.nodes[nearest_node_id]["station_type"] = srow.get("type", "existing")
            G.nodes[nearest_node_id]["station_name"] = srow["name"]

    # --- Generate edges using Delaunay triangulation ---
    coords = np.array([(G.nodes[n]["lat"], G.nodes[n]["lon"]) for n in G.nodes()])
    node_list = list(G.nodes())

    if len(coords) >= 4:
        tri = Delaunay(coords)
        edges_set = set()
        for simplex in tri.simplices:
            for i in range(3):
                for j in range(i + 1, 3):
                    n1 = node_list[simplex[i]]
                    n2 = node_list[simplex[j]]
                    edges_set.add((min(n1, n2), max(n1, n2)))

        for n1, n2 in edges_set:
            lat1, lon1 = G.nodes[n1]["lat"], G.nodes[n1]["lon"]
            lat2, lon2 = G.nodes[n2]["lat"], G.nodes[n2]["lon"]
            dist_km = _haversine_km(lat1, lon1, lat2, lon2)
            if dist_km > max_edge_km:
                continue

            z1 = G.nodes[n1]["zone_type"]
            z2 = G.nodes[n2]["zone_type"]
            zone = z1 if SPEED_LIMITS.get(z1, 50) <= SPEED_LIMITS.get(z2, 50) else z2
            speed = SPEED_LIMITS.get(zone, 50)
            traffic = TRAFFIC_FACTORS.get(zone, 1.0) * rng.uniform(0.9, 1.3)
            travel_time = (dist_km / speed) * 60 * traffic

            edge_attrs = {
                "length_km": round(dist_km, 2),
                "speed_limit": speed,
                "traffic_factor": round(traffic, 2),
                "travel_time_min": round(travel_time, 2),
            }
            G.add_edge(n1, n2, **edge_attrs)
            G.add_edge(n2, n1, **edge_attrs)

    # --- Add random shortcuts ---
    n_shortcuts = len(node_list) // 10
    for _ in range(n_shortcuts):
        n1, n2 = rng.choice(node_list, size=2, replace=False)
        if not G.has_edge(n1, n2):
            lat1, lon1 = G.nodes[n1]["lat"], G.nodes[n1]["lon"]
            lat2, lon2 = G.nodes[n2]["lat"], G.nodes[n2]["lon"]
            dist_km = _haversine_km(lat1, lon1, lat2, lon2)
            if dist_km < max_edge_km * 1.5:
                zone = G.nodes[n1]["zone_type"]
                speed = SPEED_LIMITS.get(zone, 50) * 1.2
                traffic = rng.uniform(0.8, 1.1)
                travel_time = (dist_km / speed) * 60 * traffic
                edge_attrs = {
                    "length_km": round(dist_km, 2),
                    "speed_limit": round(speed, 0),
                    "traffic_factor": round(traffic, 2),
                    "travel_time_min": round(travel_time, 2),
                }
                G.add_edge(n1, n2, **edge_attrs)
                G.add_edge(n2, n1, **edge_attrs)

    return G


def get_station_nodes(G):
    """Get list of node IDs that are fire stations."""
    return [n for n, d in G.nodes(data=True) if d.get("is_station", False)]


def get_demand_nodes(G):
    """Get list of node IDs that are demand (population) nodes."""
    return [n for n in G.nodes() if G.nodes[n].get("population", 0) > 0]


def get_graph_stats(G):
    """Get summary statistics of the graph."""
    stations = get_station_nodes(G)
    return {
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "station_count": len(stations),
        "total_population": sum(G.nodes[n].get("population", 0) for n in G.nodes()),
        "districts": len(set(G.nodes[n].get("district", "") for n in G.nodes())),
        "avg_degree": round(sum(dict(G.degree()).values()) / max(G.number_of_nodes(), 1), 1),
    }
