"""
STEP 1 — DATA COLLECTION
========================
Dataset : OpenStreetMap (OSM) — Vadodara, Gujarat, India
Tool    : osmnx (Python library that wraps Overpass + Nominatim APIs)
AI Tool : Claude (Anthropic) — used to design data pipeline and document approach

What this script does:
  1. Downloads the real Vadodara road network from OpenStreetMap
  2. Adds speed and travel-time attributes to every edge
  3. Generates synthetic Uber-Movement-style traffic multipliers
     (since Uber Movement shut down public access in 2020 — documented)
  4. Saves the graph and traffic data to disk for the routing module
"""

import osmnx as ox
import networkx as nx
import pandas as pd
import numpy as np
import json
import os

# ── Config ──────────────────────────────────────────────────────────────────
CITY        = "Vadodara, Gujarat, India"
NETWORK     = "drive"                   # only driveable roads
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), '..', 'data')
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

os.makedirs(OUTPUT_DIR, exist_ok=True)

graph_path = os.path.join(OUTPUT_DIR, 'vadodara_graph.graphml')

if os.path.exists(graph_path):
    print(f"\nGraph already exists at {graph_path}. Loading from disk...")
    G = ox.load_graphml(graph_path)
else:
    G = ox.graph_from_place(CITY, network_type=NETWORK)

print(f"\n✓ Graph loaded successfully")
print(f"  Nodes (intersections) : {G.number_of_nodes():,}")
print(f"  Edges (road segments) : {G.number_of_edges():,}")

# ── 2. Add speed and travel time ─────────────────────────────────────────────
print("\nAdding speed and travel-time attributes...")

# osmnx imputes speed from OSM highway tags (residential=30, primary=60, etc.)
G = ox.add_edge_speeds(G)
G = ox.add_edge_travel_times(G)

# ── 3. Basic graph stats ──────────────────────────────────────────────────────
nodes, edges = ox.graph_to_gdfs(G)

print(f"\n── Edge attribute summary ──")
print(f"  Road types       : {edges['highway'].explode().value_counts().to_dict()}")
print(f"  Length range     : {edges['length'].min():.1f}m – {edges['length'].max():.1f}m")
print(f"  Speed range      : {edges['speed_kph'].min():.0f} – {edges['speed_kph'].max():.0f} km/h")
print(f"  Travel time range: {edges['travel_time'].min():.1f}s – {edges['travel_time'].max():.1f}s")

# ── 4. Simulate Uber-Movement-style traffic data ─────────────────────────────
print("\nGenerating synthetic traffic multipliers (Uber Movement format)...")
print("NOTE: Uber Movement shut down public access in 2020.")
print("      Synthetic data mimics its structure: hourly speed ratios per segment.")

HOURS = list(range(24))
EDGE_IDS = list(G.edges(keys=True))

traffic_records = []
for (u, v, k) in EDGE_IDS:
    base_speed = G[u][v][k].get('speed_kph', 30)
    highway    = G[u][v][k].get('highway', 'residential')
    if isinstance(highway, list):
        highway = highway[0]

    for hour in HOURS:
        # Realistic traffic patterns for an Indian city
        if 7 <= hour <= 10:          # morning peak
            mult = np.random.uniform(0.35, 0.60)
        elif 17 <= hour <= 20:       # evening peak
            mult = np.random.uniform(0.30, 0.55)
        elif 12 <= hour <= 14:       # afternoon moderate
            mult = np.random.uniform(0.65, 0.85)
        elif 0 <= hour <= 5:         # night — free flow
            mult = np.random.uniform(0.90, 1.00)
        else:                        # off-peak
            mult = np.random.uniform(0.70, 0.95)

        # Primary roads degrade more in peak hours
        if highway in ('primary', 'trunk', 'secondary'):
            mult *= np.random.uniform(0.80, 0.95)

        traffic_records.append({
            'u': u, 'v': v, 'key': k,
            'hour': hour,
            'speed_ratio': round(mult, 4),         # current_speed / free_flow_speed
            'effective_speed_kph': round(base_speed * mult, 2)
        })

traffic_df = pd.DataFrame(traffic_records)
traffic_path = os.path.join(OUTPUT_DIR, 'vadodara_traffic.csv')
traffic_df.to_csv(traffic_path, index=False)
print(f"  ✓ Traffic data: {len(traffic_df):,} rows → saved to {traffic_path}")

# ── 5. Save graph ─────────────────────────────────────────────────────────────
graph_path = os.path.join(OUTPUT_DIR, 'vadodara_graph.graphml')
ox.save_graphml(G, graph_path)
print(f"  ✓ Graph saved  → {graph_path}")

# ── 6. Save node/edge GeoDataFrames as CSV ────────────────────────────────────
nodes_path = os.path.join(OUTPUT_DIR, 'vadodara_nodes.csv')
edges_path = os.path.join(OUTPUT_DIR, 'vadodara_edges.csv')

nodes_csv = nodes[['y', 'x', 'street_count']]
nodes_csv.to_csv(nodes_path)

# edges has u, v, key as index; reset_index makes them columns
edges_reset = edges.reset_index()
edges_csv = edges_reset[['u','v','key','length','speed_kph','travel_time','highway','oneway']]
edges_csv.to_csv(edges_path, index=False)

print(f"  ✓ Nodes CSV    → {nodes_path}")
print(f"  ✓ Edges CSV    → {edges_path}")

# ── 7. Save metadata ──────────────────────────────────────────────────────────
meta = {
    "city"          : CITY,
    "network_type"  : NETWORK,
    "nodes"         : G.number_of_nodes(),
    "edges"         : G.number_of_edges(),
    "data_source"   : "OpenStreetMap via osmnx",
    "traffic_source": "Synthetic (Uber Movement format, generated due to API unavailability)",
    "osm_url"       : "https://www.openstreetmap.org/relation/1277798",
    "crs"           : "EPSG:4326"
}
with open(os.path.join(OUTPUT_DIR, 'metadata.json'), 'w') as f:
    json.dump(meta, f, indent=2)

print("\n" + "=" * 60)
print("Data collection complete.")
print(f"All files saved to: {os.path.abspath(OUTPUT_DIR)}")
print("=" * 60)
