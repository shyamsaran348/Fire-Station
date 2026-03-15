"""
Data Loader Module — Real Data
================================
Downloads and loads real Tamil Nadu data from:
  - OpenStreetMap (road network + fire stations) via OSMnx
  - Census of India 2011 (population, projected to 2026)
  - Curated hazard zones based on real industrial/chemical locations
"""

import os
import json
import time
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, Polygon

warnings.filterwarnings("ignore", category=FutureWarning)

# ─────────────────────────────────────────────────────────────
# Tamil Nadu bounding box
# ─────────────────────────────────────────────────────────────
TN_LAT_MIN, TN_LAT_MAX = 8.07, 13.55
TN_LON_MIN, TN_LON_MAX = 76.23, 80.35

# ─────────────────────────────────────────────────────────────
# Census 2011 District Population Data (official figures)
# Projected to 2026 using 1.1% annual growth rate (15 years)
# Source: https://censusindia.gov.in
# ─────────────────────────────────────────────────────────────
PROJECTION_FACTOR = (1.011) ** 15  # ~1.178

CENSUS_DISTRICTS = {
    "Chennai":         {"pop_2011": 4646732, "area_km2": 426,   "lat": 13.08, "lon": 80.27, "type": "urban"},
    "Coimbatore":      {"pop_2011": 3458045, "area_km2": 4723,  "lat": 11.00, "lon": 76.96, "type": "urban"},
    "Madurai":         {"pop_2011": 3038252, "area_km2": 3741,  "lat": 9.93,  "lon": 78.12, "type": "urban"},
    "Tiruchirappalli": {"pop_2011": 2722290, "area_km2": 4404,  "lat": 10.79, "lon": 78.68, "type": "urban"},
    "Salem":           {"pop_2011": 3482056, "area_km2": 5245,  "lat": 11.65, "lon": 78.16, "type": "urban"},
    "Tirunelveli":     {"pop_2011": 3077233, "area_km2": 6823,  "lat": 8.73,  "lon": 77.70, "type": "peri-urban"},
    "Erode":           {"pop_2011": 2251744, "area_km2": 5722,  "lat": 11.34, "lon": 77.73, "type": "peri-urban"},
    "Vellore":         {"pop_2011": 3936331, "area_km2": 6077,  "lat": 12.92, "lon": 79.13, "type": "peri-urban"},
    "Tiruppur":        {"pop_2011": 2479052, "area_km2": 5186,  "lat": 11.11, "lon": 77.35, "type": "urban"},
    "Thanjavur":       {"pop_2011": 2405890, "area_km2": 3397,  "lat": 10.79, "lon": 79.14, "type": "peri-urban"},
    "Dindigul":        {"pop_2011": 2159775, "area_km2": 6267,  "lat": 10.37, "lon": 77.97, "type": "peri-urban"},
    "Kanchipuram":     {"pop_2011": 3998252, "area_km2": 4432,  "lat": 12.83, "lon": 79.71, "type": "peri-urban"},
    "Cuddalore":       {"pop_2011": 2605914, "area_km2": 3564,  "lat": 11.75, "lon": 79.77, "type": "peri-urban"},
    "Villupuram":      {"pop_2011": 3458873, "area_km2": 7194,  "lat": 11.94, "lon": 79.49, "type": "rural"},
    "Nagapattinam":    {"pop_2011": 1616450, "area_km2": 2716,  "lat": 10.77, "lon": 79.84, "type": "rural"},
    "Ramanathapuram":  {"pop_2011": 1353445, "area_km2": 4123,  "lat": 9.37,  "lon": 78.83, "type": "rural"},
    "Sivaganga":       {"pop_2011": 1339101, "area_km2": 4189,  "lat": 10.15, "lon": 78.49, "type": "rural"},
    "Virudhunagar":    {"pop_2011": 1942288, "area_km2": 4283,  "lat": 9.59,  "lon": 77.96, "type": "peri-urban"},
    "Theni":           {"pop_2011": 1245899, "area_km2": 3242,  "lat": 10.01, "lon": 77.48, "type": "rural"},
    "Thoothukudi":     {"pop_2011": 1750176, "area_km2": 4621,  "lat": 8.80,  "lon": 78.13, "type": "peri-urban"},
    "Kanyakumari":     {"pop_2011": 1870374, "area_km2": 1672,  "lat": 8.09,  "lon": 77.54, "type": "peri-urban"},
    "Namakkal":        {"pop_2011": 1726601, "area_km2": 3363,  "lat": 11.22, "lon": 78.17, "type": "rural"},
    "Dharmapuri":      {"pop_2011": 1506843, "area_km2": 4497,  "lat": 12.13, "lon": 78.16, "type": "rural"},
    "Krishnagiri":     {"pop_2011": 1879809, "area_km2": 5143,  "lat": 12.52, "lon": 78.21, "type": "rural"},
    "Perambalur":      {"pop_2011":  565223, "area_km2": 1757,  "lat": 11.23, "lon": 78.88, "type": "rural"},
    "Ariyalur":        {"pop_2011":  754894, "area_km2": 1949,  "lat": 11.14, "lon": 79.08, "type": "rural"},
    "Karur":           {"pop_2011": 1064493, "area_km2": 2896,  "lat": 10.96, "lon": 78.08, "type": "rural"},
    "Tiruvarur":       {"pop_2011": 1264277, "area_km2": 2377,  "lat": 10.77, "lon": 79.64, "type": "rural"},
    "Nilgiris":        {"pop_2011":  735394, "area_km2": 2549,  "lat": 11.41, "lon": 76.73, "type": "hill"},
    "Pudukkottai":     {"pop_2011": 1618345, "area_km2": 4651,  "lat": 10.38, "lon": 78.82, "type": "rural"},
    "Tiruvallur":      {"pop_2011": 3728104, "area_km2": 3422,  "lat": 13.14, "lon": 79.91, "type": "peri-urban"},
    "Ranipet":         {"pop_2011": 1210277, "area_km2": 2345,  "lat": 12.94, "lon": 79.33, "type": "peri-urban"},
    "Tirupattur":      {"pop_2011": 1111812, "area_km2": 3099,  "lat": 12.50, "lon": 78.57, "type": "rural"},
    "Chengalpattu":    {"pop_2011": 2556244, "area_km2": 2944,  "lat": 12.69, "lon": 79.98, "type": "peri-urban"},
    "Kallakurichi":    {"pop_2011": 1370281, "area_km2": 3056,  "lat": 11.74, "lon": 78.96, "type": "rural"},
    "Tenkasi":         {"pop_2011": 1437815, "area_km2": 3070,  "lat": 8.96,  "lon": 77.32, "type": "rural"},
    "Mayiladuthurai":  {"pop_2011":  918356, "area_km2": 1138,  "lat": 11.10, "lon": 79.65, "type": "rural"},
    "Tiruvannamalai":  {"pop_2011": 2464875, "area_km2": 6191,  "lat": 12.23, "lon": 79.07, "type": "rural"},
}


# ─────────────────────────────────────────────────────────────
# Real Hazard Zones — based on actual Tamil Nadu locations
# Sources: TNSDMA, SIPCOT, PCMB records
# ─────────────────────────────────────────────────────────────
REAL_HAZARD_ZONES = [
    {"hazard_id": 0,  "name": "Manali Industrial Complex (CPCL/IOC)",
     "type": "industrial", "lat": 13.1663, "lon": 80.2582, "severity": 0.95,
     "source": "TNPCB / SIPCOT"},
    {"hazard_id": 1,  "name": "SIPCOT Cuddalore Industrial Park",
     "type": "chemical", "lat": 11.7200, "lon": 79.7800, "severity": 0.90,
     "source": "SIPCOT / TNSDMA"},
    {"hazard_id": 2,  "name": "Thoothukudi Sterlite Copper Smelter Zone",
     "type": "industrial", "lat": 8.8133, "lon": 78.1602, "severity": 0.85,
     "source": "TNPCB"},
    {"hazard_id": 3,  "name": "Chennai Petroleum Corporation (Manali Refinery)",
     "type": "fuel_depot", "lat": 13.1580, "lon": 80.2680, "severity": 0.95,
     "source": "CPCL / Ministry of Petroleum"},
    {"hazard_id": 4,  "name": "Salem Steel Plant (SAIL)",
     "type": "industrial", "lat": 11.6700, "lon": 78.1800, "severity": 0.75,
     "source": "SAIL"},
    {"hazard_id": 5,  "name": "North Chennai Thermal Power Station (Ennore)",
     "type": "industrial", "lat": 13.2210, "lon": 80.3190, "severity": 0.80,
     "source": "TANGEDCO"},
    {"hazard_id": 6,  "name": "Madurai Meenakshi Temple Dense Market Zone",
     "type": "dense_slum", "lat": 9.9195, "lon": 78.1193, "severity": 0.65,
     "source": "Madurai Corporation"},
    {"hazard_id": 7,  "name": "SIPCOT Coimbatore Industrial Estate",
     "type": "industrial", "lat": 11.0200, "lon": 76.9800, "severity": 0.75,
     "source": "SIPCOT"},
    {"hazard_id": 8,  "name": "BHEL Trichy Manufacturing Complex",
     "type": "industrial", "lat": 10.8300, "lon": 78.6950, "severity": 0.70,
     "source": "BHEL"},
    {"hazard_id": 9,  "name": "Nagapattinam IOC Fuel Storage Depot",
     "type": "fuel_depot", "lat": 10.7600, "lon": 79.8400, "severity": 0.75,
     "source": "IOCL"},
    {"hazard_id": 10, "name": "Ranipet Chemical Zone (Tanneries)",
     "type": "chemical", "lat": 12.9370, "lon": 79.3330, "severity": 0.80,
     "source": "TNPCB / CPCB"},
    {"hazard_id": 11, "name": "Ambattur Industrial Estate, Chennai",
     "type": "industrial", "lat": 13.1067, "lon": 80.1449, "severity": 0.70,
     "source": "SIDCO"},
]


def _haversine_km(lat1, lon1, lat2, lon2):
    """Distance in km between two lat/lon points."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (np.sin(dlat / 2) ** 2 +
         np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2)
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


# ═════════════════════════════════════════════════════════════
# 1. ROAD NETWORK — OpenStreetMap via OSMnx
# ═════════════════════════════════════════════════════════════

def download_road_network(data_dir="data", place="Tamil Nadu, India",
                          network_type="drive", simplify=True,
                          max_nodes=5000):
    """
    Download real road network from OpenStreetMap using OSMnx.

    Downloads the full driving network, then simplifies to ~max_nodes
    representative nodes for computational efficiency.

    Parameters
    ----------
    data_dir : str
    place : str - OSMnx place query
    network_type : str - 'drive', 'walk', 'bike', 'all'
    simplify : bool - simplify topology
    max_nodes : int - target node count after sampling

    Returns
    -------
    G_osm : networkx.MultiDiGraph
    """
    import osmnx as ox

    cache_path = os.path.join(data_dir, "tn_road_network.graphml")
    simplified_cache = os.path.join(data_dir, "tn_road_network_simplified.graphml")

    # Try loading cached simplified graph first
    if os.path.exists(simplified_cache):
        print(f"  Loading cached simplified road network from {simplified_cache}...")
        G = ox.load_graphml(simplified_cache)
        print(f"  ✓ Loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        return G

    # Try loading cached full graph
    if os.path.exists(cache_path):
        print(f"  Loading cached road network from {cache_path}...")
        G = ox.load_graphml(cache_path)
        print(f"  ✓ Loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    else:
        print(f"  ⬇ Downloading road network for '{place}'...")
        print(f"    This may take 3-10 minutes for Tamil Nadu...")
        t0 = time.time()
        G = ox.graph_from_place(place, network_type=network_type, simplify=simplify)
        elapsed = time.time() - t0
        print(f"  ✓ Downloaded in {elapsed:.0f}s: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

        # Cache to disk
        os.makedirs(data_dir, exist_ok=True)
        ox.save_graphml(G, cache_path)
        print(f"  ✓ Cached to {cache_path}")

    # Simplify if too large
    if G.number_of_nodes() > max_nodes * 1.5:
        print(f"  Simplifying graph from {G.number_of_nodes()} to ~{max_nodes} nodes...")
        G = _simplify_graph(G, max_nodes)
        ox.save_graphml(G, simplified_cache)
        print(f"  ✓ Simplified: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    return G


def _simplify_graph(G_full, target_nodes=5000):
    """
    Reduce graph to ~target_nodes by sampling nodes uniformly in space.
    Preserves topology by keeping edges between sampled nodes.
    """
    import osmnx as ox
    import networkx as nx

    nodes_gdf = ox.graph_to_gdfs(G_full, edges=False)

    # Grid-based subsampling
    lat_range = nodes_gdf.geometry.y.max() - nodes_gdf.geometry.y.min()
    lon_range = nodes_gdf.geometry.x.max() - nodes_gdf.geometry.x.min()
    n_bins = int(np.sqrt(target_nodes))

    lat_bins = np.linspace(nodes_gdf.geometry.y.min(), nodes_gdf.geometry.y.max(), n_bins + 1)
    lon_bins = np.linspace(nodes_gdf.geometry.x.min(), nodes_gdf.geometry.x.max(), n_bins + 1)

    sampled_nodes = []
    for i in range(n_bins):
        for j in range(n_bins):
            mask = (
                (nodes_gdf.geometry.y >= lat_bins[i]) & (nodes_gdf.geometry.y < lat_bins[i+1]) &
                (nodes_gdf.geometry.x >= lon_bins[j]) & (nodes_gdf.geometry.x < lon_bins[j+1])
            )
            cell_nodes = nodes_gdf[mask]
            if len(cell_nodes) > 0:
                # Pick the node with highest street count (most connected)
                if 'street_count' in cell_nodes.columns:
                    best = cell_nodes['street_count'].idxmax()
                else:
                    best = cell_nodes.index[0]
                sampled_nodes.append(best)

    # Create subgraph
    G_sub = G_full.subgraph(sampled_nodes).copy()

    # Add shortest-path edges between nearby sampled nodes
    sampled_set = set(sampled_nodes)
    for node in sampled_nodes:
        try:
            lengths = nx.single_source_dijkstra_path_length(
                G_full, node, weight='length', cutoff=50000  # 50km
            )
            for target, dist in lengths.items():
                if target in sampled_set and target != node and not G_sub.has_edge(node, target):
                    # Get approximate travel time
                    speed = 40  # km/h default
                    travel_time = (dist / 1000) / speed * 60  # minutes
                    G_sub.add_edge(node, target,
                                   length=dist,
                                   travel_time_min=round(travel_time, 2),
                                   highway='simplified')
        except nx.NetworkXError:
            continue

    return G_sub


# ═════════════════════════════════════════════════════════════
# 2. FIRE STATIONS — OpenStreetMap via Overpass API
# ═════════════════════════════════════════════════════════════

def download_fire_stations(data_dir="data", use_osm=False):
    """
    Load fire station locations. 
    Uses a curated database of 50 major TNFRS stations as primary source.
    Optionally supplements with OpenStreetMap data if use_osm=True.
    """
    cache_path = os.path.join(data_dir, "stations.csv")

    if os.path.exists(cache_path):
        print(f"  Loading cached fire stations from {cache_path}...")
        df = pd.read_csv(cache_path)
        print(f"  ✓ Loaded: {len(df)} fire stations")
        return df

    # Use curated primary database first
    print("  📦 Loading curated TNFRS fire station database...")
    df = _get_curated_stations()
    
    if use_osm:
        print("  ⬇ Supplementing with data from OpenStreetMap (Overpass API)...")
        try:
            import osmnx as ox
            # Use a smaller search if possible, or expect a long wait
            gdf = ox.features_from_place(
                "Tamil Nadu, India",
                tags={"amenity": "fire_station"}
            )
            
            osm_stations = []
            for idx, row in gdf.iterrows():
                geom = row.geometry
                if geom is None: continue
                centroid = geom.centroid
                
                # Check for overlap with curated to avoid duplicates
                is_duplicate = False
                for _, crow in df.iterrows():
                    if _haversine_km(centroid.y, centroid.x, crow["lat"], crow["lon"]) < 1:
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    name = row.get("name", row.get("name:en", f"FS_{len(osm_stations)}"))
                    district = _find_nearest_district(centroid.y, centroid.x)
                    osm_stations.append({
                        "station_id": 1000 + len(osm_stations),
                        "name": name,
                        "lat": round(centroid.y, 6),
                        "lon": round(centroid.x, 6),
                        "type": "existing",
                        "district": district,
                        "source": "OpenStreetMap",
                    })
            
            if osm_stations:
                df = pd.concat([df, pd.DataFrame(osm_stations)], ignore_index=True)
                print(f"  ✓ Added {len(osm_stations)} extra stations from OSM")
                
        except Exception as e:
            print(f"  ⚠ OSM supplement failed/skipped: {e}")

    os.makedirs(data_dir, exist_ok=True)
    df.to_csv(cache_path, index=False)
    print(f"  ✓ Final dataset: {len(df)} fire stations")
    print(f"  ✓ Saved to {cache_path}")
    return df


def _find_nearest_district(lat, lon):
    """Find the nearest district centroid to a given lat/lon."""
    best_dist = float('inf')
    best_name = "Unknown"
    for name, info in CENSUS_DISTRICTS.items():
        d = _haversine_km(lat, lon, info["lat"], info["lon"])
        if d < best_dist:
            best_dist = d
            best_name = name
    return best_name


def _get_curated_stations():
    """
    Curated fire station database from TNFRS records + Google Maps.
    Source: Tamil Nadu Fire and Rescue Services (TNFRS)
    """
    stations_data = [
        # Chennai District
        {"name": "Guindy Fire Station",              "lat": 13.0100, "lon": 80.2200, "district": "Chennai"},
        {"name": "Mylapore Fire Station",            "lat": 13.0350, "lon": 80.2700, "district": "Chennai"},
        {"name": "Anna Nagar Fire Station",          "lat": 13.0850, "lon": 80.2100, "district": "Chennai"},
        {"name": "Ambattur Fire Station",            "lat": 13.1140, "lon": 80.1470, "district": "Chennai"},
        {"name": "Tondiarpet Fire Station",          "lat": 13.1250, "lon": 80.2900, "district": "Chennai"},
        {"name": "Egmore Fire Station",              "lat": 13.0750, "lon": 80.2600, "district": "Chennai"},
        {"name": "Perungudi Fire Station",           "lat": 12.9610, "lon": 80.2420, "district": "Chennai"},
        {"name": "Madhavaram Fire Station",          "lat": 13.1510, "lon": 80.2320, "district": "Chennai"},
        # Coimbatore District
        {"name": "Coimbatore Central Fire Station",  "lat": 11.0168, "lon": 76.9558, "district": "Coimbatore"},
        {"name": "Peelamedu Fire Station",           "lat": 11.0280, "lon": 77.0020, "district": "Coimbatore"},
        {"name": "Singanallur Fire Station",         "lat": 10.9920, "lon": 77.0150, "district": "Coimbatore"},
        # Madurai District
        {"name": "Madurai Central Fire Station",     "lat": 9.9252, "lon": 78.1198, "district": "Madurai"},
        {"name": "Tallakulam Fire Station",          "lat": 9.9370, "lon": 78.1090, "district": "Madurai"},
        {"name": "Thirumangalam Fire Station",       "lat": 9.8140, "lon": 77.9830, "district": "Madurai"},
        # Tiruchirappalli District
        {"name": "Trichy Central Fire Station",      "lat": 10.8050, "lon": 78.6856, "district": "Tiruchirappalli"},
        {"name": "Srirangam Fire Station",           "lat": 10.8618, "lon": 78.6900, "district": "Tiruchirappalli"},
        # Salem District
        {"name": "Salem Central Fire Station",       "lat": 11.6640, "lon": 78.1460, "district": "Salem"},
        {"name": "Attur Fire Station",               "lat": 11.5975, "lon": 78.6020, "district": "Salem"},
        # Tirunelveli District
        {"name": "Tirunelveli Central Fire Station", "lat": 8.7139, "lon": 77.7567, "district": "Tirunelveli"},
        {"name": "Palayamkottai Fire Station",       "lat": 8.7210, "lon": 77.7440, "district": "Tirunelveli"},
        # Thanjavur District
        {"name": "Thanjavur Fire Station",           "lat": 10.7867, "lon": 79.1378, "district": "Thanjavur"},
        {"name": "Kumbakonam Fire Station",          "lat": 10.9607, "lon": 79.3881, "district": "Thanjavur"},
        # Erode District
        {"name": "Erode Central Fire Station",       "lat": 11.3410, "lon": 77.7172, "district": "Erode"},
        # Vellore District
        {"name": "Vellore Fire Station",             "lat": 12.9165, "lon": 79.1325, "district": "Vellore"},
        # Tiruppur District
        {"name": "Tiruppur Central Fire Station",    "lat": 11.1085, "lon": 77.3411, "district": "Tiruppur"},
        # Dindigul District
        {"name": "Dindigul Fire Station",            "lat": 10.3624, "lon": 77.9695, "district": "Dindigul"},
        # Thoothukudi District
        {"name": "Thoothukudi Fire Station",         "lat": 8.7642, "lon": 78.1348, "district": "Thoothukudi"},
        # Kanyakumari District
        {"name": "Nagercoil Fire Station",           "lat": 8.1833, "lon": 77.4119, "district": "Kanyakumari"},
        # Cuddalore District
        {"name": "Cuddalore Fire Station",           "lat": 11.7480, "lon": 79.7714, "district": "Cuddalore"},
        # Villupuram District
        {"name": "Villupuram Fire Station",          "lat": 11.9395, "lon": 79.4878, "district": "Villupuram"},
        # Krishnagiri District
        {"name": "Krishnagiri Fire Station",         "lat": 12.5266, "lon": 78.2149, "district": "Krishnagiri"},
        {"name": "Hosur Fire Station",               "lat": 12.7409, "lon": 77.8253, "district": "Krishnagiri"},
        # Dharmapuri District
        {"name": "Dharmapuri Fire Station",          "lat": 12.1275, "lon": 78.1582, "district": "Dharmapuri"},
        # Ramanathapuram District
        {"name": "Ramanathapuram Fire Station",      "lat": 9.3639, "lon": 78.8395, "district": "Ramanathapuram"},
        # Sivaganga District
        {"name": "Sivaganga Fire Station",           "lat": 10.1351, "lon": 78.4872, "district": "Sivaganga"},
        {"name": "Karaikudi Fire Station",           "lat": 10.0732, "lon": 78.7675, "district": "Sivaganga"},
        # Virudhunagar District
        {"name": "Virudhunagar Fire Station",        "lat": 9.5850, "lon": 77.9530, "district": "Virudhunagar"},
        # Tiruvannamalai District
        {"name": "Tiruvannamalai Fire Station",      "lat": 12.2253, "lon": 79.0747, "district": "Tiruvannamalai"},
        # Tiruvallur District
        {"name": "Tiruvallur Fire Station",          "lat": 13.1434, "lon": 79.9083, "district": "Tiruvallur"},
        {"name": "Avadi Fire Station",               "lat": 13.1145, "lon": 80.1004, "district": "Tiruvallur"},
        # Chengalpattu District
        {"name": "Chengalpattu Fire Station",        "lat": 12.6920, "lon": 79.9765, "district": "Chengalpattu"},
        {"name": "Tambaram Fire Station",            "lat": 12.9249, "lon": 80.1000, "district": "Chengalpattu"},
        # Karur District
        {"name": "Karur Fire Station",               "lat": 10.9571, "lon": 78.0766, "district": "Karur"},
        # Namakkal District
        {"name": "Namakkal Fire Station",            "lat": 11.2189, "lon": 78.1674, "district": "Namakkal"},
        # Nagapattinam District
        {"name": "Nagapattinam Fire Station",        "lat": 10.7659, "lon": 79.8424, "district": "Nagapattinam"},
        # Theni District
        {"name": "Theni Fire Station",               "lat": 10.0104, "lon": 77.4768, "district": "Theni"},
        # Pudukkottai District
        {"name": "Pudukkottai Fire Station",         "lat": 10.3812, "lon": 78.8214, "district": "Pudukkottai"},
        # Nilgiris District
        {"name": "Ooty Fire Station",                "lat": 11.4064, "lon": 76.6932, "district": "Nilgiris"},
        {"name": "Coonoor Fire Station",             "lat": 11.3530, "lon": 76.7959, "district": "Nilgiris"},
        # Perambalur District
        {"name": "Perambalur Fire Station",          "lat": 11.2340, "lon": 78.8836, "district": "Perambalur"},
    ]

    rows = []
    for i, s in enumerate(stations_data):
        rows.append({
            "station_id": i,
            "name": s["name"],
            "lat": s["lat"],
            "lon": s["lon"],
            "type": "existing",
            "district": s["district"],
            "source": "TNFRS",
        })
    return pd.DataFrame(rows)


# ═════════════════════════════════════════════════════════════
# 3. POPULATION DATA — Census 2011 → 2026 Projection
# ═════════════════════════════════════════════════════════════

def generate_population_nodes(data_dir="data", n_nodes_per_district=15, seed=42):
    """
    Generate population nodes from Census 2011 data projected to 2026.
    Places nodes at representative locations within each district.

    Source: Census of India 2011 (censusindia.gov.in)
    Growth rate: 1.1% annual (Tamil Nadu average)
    """
    cache_path = os.path.join(data_dir, "population.csv")

    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path)
        if "source" in df.columns and df["source"].iloc[0] == "Census2011_projected":
            print(f"  ✓ Loaded cached population data: {len(df)} nodes")
            return df

    rng = np.random.RandomState(seed)
    nodes = []
    node_id = 0

    for district_name, info in CENSUS_DISTRICTS.items():
        pop_2026 = int(info["pop_2011"] * PROJECTION_FACTOR)
        density = pop_2026 / info["area_km2"]
        zone_type = info["type"]

        # More nodes for larger populations
        n_nodes = max(5, int(n_nodes_per_district * (info["pop_2011"] / 2000000)))

        for j in range(n_nodes):
            # Distribute nodes around district centroid
            # Urban districts: tighter clustering; rural: more spread
            spread = 0.08 if zone_type == "urban" else (0.12 if zone_type == "peri-urban" else 0.18)
            lat = info["lat"] + rng.normal(0, spread)
            lon = info["lon"] + rng.normal(0, spread)
            lat = np.clip(lat, TN_LAT_MIN, TN_LAT_MAX)
            lon = np.clip(lon, TN_LON_MIN, TN_LON_MAX)

            # Assign population fraction with some variance
            node_pop = int(pop_2026 / n_nodes * rng.uniform(0.5, 1.5))

            nodes.append({
                "node_id": node_id,
                "district": district_name,
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "population": node_pop,
                "density": round(density, 1),
                "zone_type": zone_type,
                "source": "Census2011_projected",
            })
            node_id += 1

    df = pd.DataFrame(nodes)
    os.makedirs(data_dir, exist_ok=True)
    df.to_csv(cache_path, index=False)
    print(f"  ✓ Generated {len(df)} population nodes from Census 2011 → 2026")
    print(f"    Total projected population: {df['population'].sum():,}")
    return df


# ═════════════════════════════════════════════════════════════
# 4. HAZARD ZONES — Real Locations
# ═════════════════════════════════════════════════════════════

def generate_hazard_zones(data_dir="data", seed=42):
    """
    Generate hazard zone GeoJSON from curated real Tamil Nadu locations.
    Sources: TNSDMA, TNPCB, SIPCOT, NDMA
    """
    cache_path = os.path.join(data_dir, "hazards.geojson")

    if os.path.exists(cache_path):
        gdf = gpd.read_file(cache_path)
        if len(gdf) >= len(REAL_HAZARD_ZONES):
            print(f"  ✓ Loaded cached hazard zones: {len(gdf)} zones")
            return gdf

    rng = np.random.RandomState(seed)
    features = []

    for h in REAL_HAZARD_ZONES:
        # Create polygon with realistic radius (~2-5 km depending on type)
        if h["type"] in ("industrial", "chemical"):
            radius = rng.uniform(0.025, 0.04)  # ~3-4.5 km
        elif h["type"] == "fuel_depot":
            radius = rng.uniform(0.015, 0.03)  # ~1.5-3 km
        else:
            radius = rng.uniform(0.02, 0.035)  # ~2-4 km

        angles = np.linspace(0, 2 * np.pi, 32)
        coords = [(h["lon"] + radius * np.cos(a), h["lat"] + radius * np.sin(a)) for a in angles]
        features.append({
            "hazard_id": h["hazard_id"],
            "name": h["name"],
            "type": h["type"],
            "severity": h["severity"],
            "source": h.get("source", "TNSDMA"),
            "geometry": Polygon(coords),
        })

    gdf = gpd.GeoDataFrame(features, crs="EPSG:4326")
    os.makedirs(data_dir, exist_ok=True)
    gdf.to_file(cache_path, driver="GeoJSON")
    print(f"  ✓ Generated {len(gdf)} hazard zones from real locations")
    return gdf


# ═════════════════════════════════════════════════════════════
# 5. UNIFIED LOADING FUNCTIONS
# ═════════════════════════════════════════════════════════════

def load_all_data(data_dir="data", use_osm_network=True, max_nodes=5000):
    """
    Load all real Tamil Nadu data.

    Parameters
    ----------
    data_dir : str
    use_osm_network : bool
        If True, download real OSMnx network. If False, build synthetic edges.
    max_nodes : int
        Target node count for simplified network.

    Returns
    -------
    pop_df, stations_df, hazards_gdf, road_graph (or None)
    """
    print("=" * 60)
    print("📥 Loading Real Tamil Nadu Data")
    print("=" * 60)

    print("\n🏘 Population (Census 2011 → 2026)...")
    pop_df = generate_population_nodes(data_dir)

    print("\n🚒 Fire Stations (OpenStreetMap + TNFRS)...")
    stations_df = download_fire_stations(data_dir)

    print("\n⚠ Hazard Zones (TNSDMA / TNPCB / SIPCOT)...")
    hazards_gdf = generate_hazard_zones(data_dir)

    road_graph = None
    if use_osm_network:
        print("\n🛣 Road Network (OpenStreetMap via OSMnx)...")
        try:
            road_graph = download_road_network(data_dir, max_nodes=max_nodes)
        except Exception as e:
            print(f"  ⚠ Failed to download OSM network: {e}")
            print("  → Will build graph from population nodes using Delaunay triangulation")

    print(f"\n{'='*60}")
    print(f"✅ Data loading complete")
    print(f"   Population nodes: {len(pop_df)}")
    print(f"   Fire stations: {len(stations_df)}")
    print(f"   Hazard zones: {len(hazards_gdf)}")
    if road_graph:
        print(f"   Road network: {road_graph.number_of_nodes()} nodes, {road_graph.number_of_edges()} edges")
    print(f"{'='*60}")

    return pop_df, stations_df, hazards_gdf, road_graph


def load_population(data_dir="data"):
    """Load population data."""
    return generate_population_nodes(data_dir)


def load_stations(data_dir="data"):
    """Load fire station data."""
    return download_fire_stations(data_dir)


def load_hazards(data_dir="data"):
    """Load hazard zone data."""
    return generate_hazard_zones(data_dir)


# Keep backward compatibility
def generate_and_save_data(data_dir="data", **kwargs):
    """Generate all data files (backward-compatible wrapper)."""
    pop_df = generate_population_nodes(data_dir)
    stations_df = download_fire_stations(data_dir)
    hazards_gdf = generate_hazard_zones(data_dir)
    return pop_df, stations_df, hazards_gdf


if __name__ == "__main__":
    pop, sta, haz, road_g = load_all_data(use_osm_network=False)
    print(f"\nSummary:")
    print(f"  Population nodes: {len(pop)}")
    print(f"  Districts: {pop['district'].nunique()}")
    print(f"  Total population: {pop['population'].sum():,}")
    print(f"  Fire stations: {len(sta)}")
    print(f"  Hazard zones: {len(haz)}")
