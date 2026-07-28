import os
import sys
import json
import time as time_module
from contextlib import asynccontextmanager
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import osmnx as ox
import networkx as nx
import uvicorn

# Add current directory to path for routing_engine
sys.path.append(os.path.dirname(__file__))
from routing_engine import load_graph_and_traffic, astar, dijkstra, DStarLite, edge_cost

# Global Graph Object
G = None
G_raw = None  # Stores original graph reference for traffic reloading

@asynccontextmanager
async def lifespan(app):
    global G, G_raw
    print("Loading graph data...", flush=True)
    current_hour = datetime.now().hour
    print(f"  Starting with hour {current_hour:02d}:00 traffic weights...", flush=True)
    G = load_graph_and_traffic(hour=current_hour)
    G_raw = G
    print("Graph loaded successfully.", flush=True)
    yield

app = FastAPI(title="Vadodara Routing API", lifespan=lifespan)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_class=HTMLResponse)
async def get_index():
    with open(os.path.join(os.path.dirname(__file__), "templates", "index.html"), "r", encoding="utf-8") as f:
        return f.read()

# -- Current hour endpoint ---------------------------------------------------
@app.get("/api/current_hour")
async def get_current_hour():
    """Returns the current server hour so the frontend can sync the slider."""
    return {"hour": datetime.now().hour}

# -- Reload traffic weights for a specific hour ------------------------------
@app.get("/api/reload_traffic")
async def reload_traffic(hour: int = 8):
    """Re-injects traffic weights for a given hour without reloading OSM data."""
    global G
    if G is None:
        raise HTTPException(status_code=503, detail="Graph not loaded")
    try:
        import pandas as pd
        traffic_path = os.path.join(os.path.dirname(__file__), "..", "data", "vadodara_traffic.csv")
        traffic = pd.read_csv(traffic_path, usecols=['u', 'v', 'key', 'hour', 'speed_ratio'])
        hour_traffic = traffic[traffic['hour'] == hour]
        traffic_dict = {}
        for row in hour_traffic.itertuples(index=False):
            traffic_dict[(row.u, row.v, row.key)] = row.speed_ratio
        del traffic, hour_traffic

        # Re-inject traffic_travel_time on every edge
        for u, v, k, data in G.edges(keys=True, data=True):
            ratio = traffic_dict.get((u, v, k))
            base_speed = data.get('speed_kph', 30)
            length = data.get('length', 50)
            if ratio is not None:
                adjusted_speed = base_speed * ratio
                data['traffic_travel_time'] = (length / 1000) / adjusted_speed * 3600
            else:
                data['traffic_travel_time'] = (length / 1000) / base_speed * 3600

        print(f"[OK] Traffic weights updated for {hour:02d}:00", flush=True)
        return {"status": "ok", "hour": hour}
    except Exception as e:
        print(f"Reload traffic error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# -- Travel time helper -- vehicle-aware ------------------------------------
def travel_time_for_vehicle(path, vehicle_type: str = "car"):
    """Calculate travel time for a path based on vehicle type."""
    total_time_s = 0
    total_dist_m = 0
    for u, v in zip(path[:-1], path[1:]):
        edge_data = G[u][v][0]
        dist_m = edge_data.get('length', 0)
        total_dist_m += dist_m
        if vehicle_type == "car":
            total_time_s += edge_data.get('traffic_travel_time', 30)
        elif vehicle_type == "bicycle":
            total_time_s += (dist_m / 1000) / 15 * 3600
        elif vehicle_type == "walk":
            total_time_s += (dist_m / 1000) / 5 * 3600
        else:
            total_time_s += edge_data.get('traffic_travel_time', 30)
    return total_time_s, total_dist_m

# -- Route endpoint ----------------------------------------------------------
@app.get("/api/route")
async def get_route(
    start_lat: float, start_lon: float, end_lat: float, end_lon: float,
    mode: str = "balanced", vehicle_type: str = "car", hour: int = None
):
    global G
    if G is None:
        raise HTTPException(status_code=503, detail="Graph not loaded")

    try:
        source = ox.distance.nearest_nodes(G, X=start_lon, Y=start_lat)
        target = ox.distance.nearest_nodes(G, X=end_lon, Y=end_lat)

        path, cost, explored, ms = astar(G, source, target, mode=mode)

        if not path:
            return {"status": "error", "message": "No path found"}

        coords = [[G.nodes[n]['y'], G.nodes[n]['x']] for n in path]
        time_s, dist_m = travel_time_for_vehicle(path, vehicle_type)

        return {
            "status": "success",
            "path": coords,
            "stats": {
                "time_min": round(time_s / 60, 1),
                "dist_km": round(dist_m / 1000, 2),
                "nodes_explored": explored,
                "compute_ms": round(ms, 1)
            }
        }
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# -- Compare all 4 modes + Dijkstra benchmark --------------------------------
@app.get("/api/compare")
async def compare_routes(
    start_lat: float, start_lon: float, end_lat: float, end_lon: float,
    vehicle_type: str = "car", hour: int = None
):
    global G
    if G is None:
        raise HTTPException(status_code=503, detail="Graph not loaded")

    try:
        source = ox.distance.nearest_nodes(G, X=start_lon, Y=start_lat)
        target = ox.distance.nearest_nodes(G, X=end_lon, Y=end_lat)

        modes = ['balanced', 'time', 'safety', 'distance']
        mode_labels = {
            'balanced': 'Balanced',
            'time': 'Fastest',
            'safety': 'Safest',
            'distance': 'Shortest'
        }

        results = {}
        for mode in modes:
            path, cost, explored, ms = astar(G, source, target, mode=mode)
            if path:
                time_s, dist_m = travel_time_for_vehicle(path, vehicle_type)
                coords = [[G.nodes[n]['y'], G.nodes[n]['x']] for n in path]
                results[mode] = {
                    "label": mode_labels[mode],
                    "path": coords,
                    "time_min": round(time_s / 60, 1),
                    "dist_km": round(dist_m / 1000, 2),
                    "nodes_explored": explored,
                    "compute_ms": round(ms, 1),
                    "hops": len(path)
                }

        # Dijkstra baseline for benchmark
        dij_path, dij_cost, dij_explored, dij_ms = dijkstra(G, source, target, mode='balanced')
        astar_balanced = results.get('balanced', {})

        benchmark = {
            "astar": {
                "nodes_explored": astar_balanced.get("nodes_explored", 0),
                "compute_ms": astar_balanced.get("compute_ms", 0)
            },
            "dijkstra": {
                "nodes_explored": dij_explored,
                "compute_ms": round(dij_ms, 1)
            },
            "speedup_nodes": round(dij_explored / max(astar_balanced.get("nodes_explored", 1), 1), 1),
            "speedup_time": round(dij_ms / max(astar_balanced.get("compute_ms", 0.1), 0.1), 1)
        }

        return {"status": "success", "modes": results, "benchmark": benchmark}
    except Exception as e:
        print(f"Compare error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# -- Nearest node lookup -----------------------------------------------------
@app.get("/api/nearest_node")
async def nearest_node(lat: float, lon: float):
    global G
    if G is None:
        raise HTTPException(status_code=503, detail="Graph not loaded")
    node_id = ox.distance.nearest_nodes(G, X=lon, Y=lat)
    return {"node_id": int(node_id), "lat": G.nodes[node_id]['y'], "lon": G.nodes[node_id]['x']}

# -- D* Lite dynamic reroute with obstacles ----------------------------------
class RerouteRequest(BaseModel):
    start_lat: float
    start_lon: float
    end_lat: float
    end_lon: float
    obstacle_node_ids: List[int]
    mode: str = "balanced"
    vehicle_type: str = "car"

@app.post("/api/reroute")
async def reroute_with_obstacles(req: RerouteRequest):
    global G
    if G is None:
        raise HTTPException(status_code=503, detail="Graph not loaded")

    try:
        source = ox.distance.nearest_nodes(G, X=req.start_lon, Y=req.start_lat)
        target = ox.distance.nearest_nodes(G, X=req.end_lon, Y=req.end_lat)
        obstacles = set(req.obstacle_node_ids)

        # D* Lite incremental approach
        t0 = time_module.perf_counter()
        dstar = DStarLite(G, source, target, mode=req.mode)
        dstar.compute_shortest_path()
        replan_times = []
        for obs in req.obstacle_node_ids:
            ms_replan = dstar.add_obstacle(obs)
            replan_times.append(ms_replan)
        dstar_path = dstar.extract_path()
        dstar_total_ms = (time_module.perf_counter() - t0) * 1000

        # A* from scratch with all obstacles (for comparison)
        astar_path, astar_cost, astar_explored, astar_ms = astar(
            G, source, target, mode=req.mode, obstacles=obstacles
        )

        dstar_coords = [[G.nodes[n]['y'], G.nodes[n]['x']] for n in dstar_path] if dstar_path else []
        astar_coords = [[G.nodes[n]['y'], G.nodes[n]['x']] for n in astar_path] if astar_path else []

        dstar_time_s, dstar_dist = (0, 0)
        if dstar_path:
            dstar_time_s, dstar_dist = travel_time_for_vehicle(dstar_path, req.vehicle_type)

        astar_time_s, astar_dist = (0, 0)
        if astar_path:
            astar_time_s, astar_dist = travel_time_for_vehicle(astar_path, req.vehicle_type)

        return {
            "status": "success",
            "dstar": {
                "path": dstar_coords,
                "time_min": round(dstar_time_s / 60, 1),
                "dist_km": round(dstar_dist / 1000, 2),
                "total_ms": round(dstar_total_ms, 1),
                "avg_replan_ms": round(sum(replan_times) / max(len(replan_times), 1), 1),
                "hops": len(dstar_path)
            },
            "astar_scratch": {
                "path": astar_coords,
                "time_min": round(astar_time_s / 60, 1),
                "dist_km": round(astar_dist / 1000, 2),
                "compute_ms": round(astar_ms, 1),
                "nodes_explored": astar_explored,
                "hops": len(astar_path)
            },
            "speedup": round(astar_ms / max(dstar_total_ms, 0.1), 1),
            "obstacles_count": len(req.obstacle_node_ids)
        }
    except Exception as e:
        print(f"Reroute error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# -- Traffic heatmap data ----------------------------------------------------
@app.get("/api/traffic")
async def get_traffic(hour: int = 8):
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "vadodara_traffic.csv")
    if not os.path.exists(data_path):
        return []

    import pandas as pd
    traffic = pd.read_csv(data_path, usecols=['u', 'v', 'hour', 'speed_ratio'])
    hour_df = traffic[traffic['hour'] == hour].sample(n=min(2000, len(traffic[traffic['hour']==hour])))

    points = []
    for _, row in hour_df.iterrows():
        if row['u'] in G.nodes:
            points.append([G.nodes[row['u']]['y'], G.nodes[row['u']]['x'], 1.0 - row['speed_ratio']])
    return points

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
