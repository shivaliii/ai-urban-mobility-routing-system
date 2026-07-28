"""
STEP 2 — ROUTING ENGINE
========================
Dataset : OSM graph (vadodara_graph.graphml) + traffic CSV
Algorithms: A*, Dijkstra (baseline), D* Lite (dynamic replanning)
AI Tool : Claude (Anthropic) — algorithm design, code generation

Cost function (multi-objective):
  cost(e) = α × travel_time(e) × traffic_mult(e)
           + β × length(e)
           + γ × danger_penalty(e)
  where α + β + γ = 1.0 and user selects mode
"""

import osmnx as ox
import networkx as nx
import numpy as np
import pandas as pd
import heapq
import time
import json
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')

# ── Load data ────────────────────────────────────────────────────────────────
def load_graph_and_traffic(hour: int = 8):
    """Load Vadodara OSM graph and apply traffic multipliers for a given hour."""
    graph_path   = os.path.join(DATA_DIR, 'vadodara_graph.graphml')
    traffic_path = os.path.join(DATA_DIR, 'vadodara_traffic.csv')

    print(f"Loading Vadodara road graph...", flush=True)
    G = ox.load_graphml(graph_path)
    print(f"  Graph loaded: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges", flush=True)

    print(f"Applying traffic data for hour {hour:02d}:00...", flush=True)
    # Read only needed columns to save memory on the 135MB CSV
    traffic = pd.read_csv(traffic_path, usecols=['u', 'v', 'key', 'hour', 'speed_ratio'])
    hour_traffic = traffic[traffic['hour'] == hour]
    # Build a fast dict lookup: (u, v, key) -> speed_ratio
    traffic_dict = {}
    for row in hour_traffic.itertuples(index=False):
        traffic_dict[(row.u, row.v, row.key)] = row.speed_ratio
    del traffic, hour_traffic  # free memory

    print(f"  Traffic dict built: {len(traffic_dict):,} entries", flush=True)

    # Inject traffic-adjusted travel times into graph using dict lookup (fast)
    for u, v, k, data in G.edges(keys=True, data=True):
        ratio = traffic_dict.get((u, v, k))
        if ratio and ratio > 0:
            data['traffic_travel_time'] = data.get('travel_time', 30) / ratio
        else:
            data['traffic_travel_time'] = data.get('travel_time', 30)

    print(f"[OK] Graph ready: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges", flush=True)
    return G


# ── Cost function ─────────────────────────────────────────────────────────────
def edge_cost(G, u, v, k, mode='time', obstacles=None):
    """
    Multi-objective edge cost.
    mode: 'time' | 'distance' | 'safety' | 'balanced'
    """
    data = G[u][v][k]

    if obstacles and (v in obstacles):
        return float('inf')

    travel_time = data.get('traffic_travel_time', data.get('travel_time', 30))
    distance    = data.get('length', 50)

    highway = data.get('highway', 'residential')
    if isinstance(highway, list):
        highway = highway[0]

    # Safety penalty logic
    # - motorway/trunk: fast, higher crash risk in urban settings (+30%)
    # - lit: yes -> safer (-10%)
    # - lanes: >2 -> safer for cars (-5%)
    # - tunnel: slightly higher risk (+5%)
    
    danger_mult = 1.0
    if highway in ('motorway', 'trunk', 'primary'):
        danger_mult += 0.3
    if data.get('lit') == 'yes':
        danger_mult -= 0.1
    if int(data.get('lanes', 1) if not isinstance(data.get('lanes'), list) else data.get('lanes')[0]) > 2:
        danger_mult -= 0.05
    if data.get('tunnel') == 'yes':
        danger_mult += 0.05

    if mode == 'time':
        return travel_time
    elif mode == 'distance':
        return distance
    elif mode == 'safety':
        # Prioritize safety: time is secondary
        return travel_time * (danger_mult ** 2)
    else:  # balanced
        return 0.4 * travel_time + 0.3 * (distance/10) + 0.3 * (travel_time * danger_mult)


# ── Heuristic (A*) ────────────────────────────────────────────────────────────
def heuristic(G, u, goal):
    """
    Euclidean distance heuristic in seconds.
    Admissible because straight-line distance ≤ actual road distance.
    Assumes max speed 60 km/h = 16.67 m/s for Indian urban roads.
    """
    MAX_SPEED_MS = 60 / 3.6
    ux, uy = G.nodes[u]['x'], G.nodes[u]['y']
    gx, gy = G.nodes[goal]['x'], G.nodes[goal]['y']
    # Haversine-approximated distance in meters
    dist_m = ((ux - gx)**2 + (uy - gy)**2)**0.5 * 111_320
    return dist_m / MAX_SPEED_MS


# ── A* ────────────────────────────────────────────────────────────────────────
def astar(G, source, target, mode='time', obstacles=None):
    """
    A* shortest path on OSM graph.
    Returns (path, cost, nodes_explored, time_ms)
    """
    t0 = time.perf_counter()
    obstacles = obstacles or set()

    open_heap = []
    heapq.heappush(open_heap, (0, source))

    g_score = {source: 0.0}
    came_from = {}
    nodes_explored = 0
    closed = set()

    while open_heap:
        f, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        closed.add(current)
        nodes_explored += 1

        if current == target:
            # Reconstruct path
            path = []
            node = target
            while node in came_from:
                path.append(node)
                node = came_from[node]
            path.append(source)
            path.reverse()
            elapsed = (time.perf_counter() - t0) * 1000
            return path, g_score[target], nodes_explored, elapsed

        for _, neighbor, key, data in G.edges(current, keys=True, data=True):
            if neighbor in obstacles:
                continue
            cost = edge_cost(G, current, neighbor, key, mode, obstacles)
            if cost == float('inf'):
                continue
            tentative_g = g_score[current] + cost
            if tentative_g < g_score.get(neighbor, float('inf')):
                g_score[neighbor] = tentative_g
                came_from[neighbor] = current
                f_score = tentative_g + heuristic(G, neighbor, target)
                heapq.heappush(open_heap, (f_score, neighbor))

    elapsed = (time.perf_counter() - t0) * 1000
    return [], float('inf'), nodes_explored, elapsed


# ── Dijkstra ──────────────────────────────────────────────────────────────────
def dijkstra(G, source, target, mode='time', obstacles=None):
    """
    Classic Dijkstra — used as baseline for comparison.
    Same interface as astar().
    """
    t0 = time.perf_counter()
    obstacles = obstacles or set()

    heap = [(0.0, source)]
    dist = {source: 0.0}
    came_from = {}
    nodes_explored = 0
    visited = set()

    while heap:
        d, current = heapq.heappop(heap)
        if current in visited:
            continue
        visited.add(current)
        nodes_explored += 1

        if current == target:
            path = []
            node = target
            while node in came_from:
                path.append(node)
                node = came_from[node]
            path.append(source)
            path.reverse()
            elapsed = (time.perf_counter() - t0) * 1000
            return path, dist[target], nodes_explored, elapsed

        for _, neighbor, key in G.edges(current, keys=True):
            if neighbor in obstacles:
                continue
            cost = edge_cost(G, current, neighbor, key, mode, obstacles)
            if cost == float('inf'):
                continue
            nd = dist[current] + cost
            if nd < dist.get(neighbor, float('inf')):
                dist[neighbor] = nd
                came_from[neighbor] = current
                heapq.heappush(heap, (nd, neighbor))

    elapsed = (time.perf_counter() - t0) * 1000
    return [], float('inf'), nodes_explored, elapsed


# ── D* Lite (simplified incremental replanner) ────────────────────────────────
class DStarLite:
    """
    D* Lite for dynamic replanning on the Vadodara OSM graph.

    Key idea: when an obstacle appears or edge cost changes,
    D* Lite repairs only the affected portion of the search tree
    instead of replanning from scratch. This is 5-20x faster
    on large city graphs with frequent updates.

    Reference: Koenig & Likhachev, AAAI 2002.
    """

    def __init__(self, G, source, target, mode='time'):
        self.G       = G
        self.source  = source
        self.target  = target
        self.mode    = mode
        self.obstacles = set()
        self.changed_edges = []

        self.rhs = {}      # one-step lookahead costs
        self.g   = {}      # current cost estimates
        self.km  = 0       # key modifier (for replanning)
        self.U   = []      # priority queue

        self._init()

    def _h(self, u):
        return heuristic(self.G, u, self.source)

    def _key(self, u):
        g_u   = self.g.get(u, float('inf'))
        rhs_u = self.rhs.get(u, float('inf'))
        mn = min(g_u, rhs_u)
        return (mn + self._h(u) + self.km, mn)

    def _init(self):
        self.rhs[self.target] = 0
        self.g[self.target]   = float('inf')
        heapq.heappush(self.U, (self._key(self.target), self.target))

    def _update_vertex(self, u):
        if u != self.target:
            # rhs(u) = min over successors
            min_cost = float('inf')
            for _, v, k in self.G.edges(u, keys=True):
                c = edge_cost(self.G, u, v, k, self.mode, self.obstacles)
                if c != float('inf'):
                    min_cost = min(min_cost, c + self.g.get(v, float('inf')))
            self.rhs[u] = min_cost

        # Remove u from heap if present (lazy deletion)
        self.U = [(k, n) for k, n in self.U if n != u]
        heapq.heapify(self.U)

        if self.g.get(u, float('inf')) != self.rhs.get(u, float('inf')):
            heapq.heappush(self.U, (self._key(u), u))

    def compute_shortest_path(self):
        iters = 0
        while self.U:
            k_old, u = heapq.heappop(self.U)
            k_new = self._key(u)

            if k_old < k_new:
                heapq.heappush(self.U, (k_new, u))
            elif self.g.get(u, float('inf')) > self.rhs.get(u, float('inf')):
                self.g[u] = self.rhs[u]
                for pred in self.G.predecessors(u):
                    self._update_vertex(pred)
            else:
                self.g[u] = float('inf')
                self._update_vertex(u)
                for pred in self.G.predecessors(u):
                    self._update_vertex(pred)

            if not self.U:
                break
            if self.U[0][0] >= self._key(self.source) and \
               self.rhs.get(self.source, float('inf')) == self.g.get(self.source, float('inf')):
                break
            iters += 1
            if iters > 50000:   # safety cap
                break

    def extract_path(self):
        """Walk greedy from source to target following g-values."""
        path = [self.source]
        current = self.source
        visited = {current}
        for _ in range(10000):
            if current == self.target:
                break
            best_next, best_cost = None, float('inf')
            for _, v, k in self.G.edges(current, keys=True):
                if v in visited:
                    continue
                c = edge_cost(self.G, current, v, k, self.mode, self.obstacles)
                total = c + self.g.get(v, float('inf'))
                if total < best_cost:
                    best_cost = total
                    best_next = v
            if best_next is None:
                return []
            path.append(best_next)
            visited.add(best_next)
            current = best_next
        return path if current == self.target else []

    def add_obstacle(self, node):
        """Add a dynamic obstacle and replan incrementally."""
        t0 = time.perf_counter()
        self.obstacles.add(node)
        self.km += self._h(self.source)
        # Invalidate edges touching this node
        for pred in self.G.predecessors(node):
            self._update_vertex(pred)
        self.compute_shortest_path()
        elapsed = (time.perf_counter() - t0) * 1000
        return elapsed

    def update_edge_cost(self, u, v):
        """React to changed edge cost (e.g. new congestion data)."""
        t0 = time.perf_counter()
        self.km += self._h(self.source)
        self._update_vertex(u)
        self.compute_shortest_path()
        elapsed = (time.perf_counter() - t0) * 1000
        return elapsed


# ── Benchmark ─────────────────────────────────────────────────────────────────
def run_benchmark(G, source, target, n_obstacles=5):
    """
    Compare A*, Dijkstra, and D* Lite under the same conditions.
    Returns a results dict for reporting.
    """
    print("\n" + "=" * 60)
    print("BENCHMARK: A* vs Dijkstra vs D* Lite")
    print(f"Source : OSM node {source}")
    print(f"Target : OSM node {target}")
    print("=" * 60)

    results = {}

    # ── Scenario 1: No obstacles ──────────────────────────────────────────────
    print("\n[Scenario 1] Clear roads")

    path_a, cost_a, exp_a, ms_a = astar(G, source, target, mode='time')
    path_d, cost_d, exp_d, ms_d = dijkstra(G, source, target, mode='time')
    results['clean'] = {
        'astar':    {'nodes_explored': exp_a, 'cost': round(cost_a,2), 'ms': round(ms_a,2), 'hops': len(path_a)},
        'dijkstra': {'nodes_explored': exp_d, 'cost': round(cost_d,2), 'ms': round(ms_d,2), 'hops': len(path_d)},
    }
    print(f"  A*        → {exp_a:5,} nodes explored | {ms_a:7.1f} ms | cost {cost_a:.1f}s")
    print(f"  Dijkstra  → {exp_d:5,} nodes explored | {ms_d:7.1f} ms | cost {cost_d:.1f}s")

    # ── Scenario 2: With obstacles (A* vs D* Lite replanning) ─────────────────
    print(f"\n[Scenario 2] {n_obstacles} obstacles added dynamically")

    # Pick random nearby nodes as obstacles (not source/target)
    all_nodes = [n for n in G.nodes() if n != source and n != target]
    obstacle_nodes = np.random.choice(all_nodes, n_obstacles, replace=False).tolist()

    # A* from scratch each time
    t0 = time.perf_counter()
    total_exp_a = 0
    for obs in obstacle_nodes:
        p, _, e, _ = astar(G, source, target, mode='time', obstacles=set(obstacle_nodes[:obstacle_nodes.index(obs)+1]))
        total_exp_a += e
    ms_a_total = (time.perf_counter() - t0) * 1000

    # D* Lite — incremental
    dstar = DStarLite(G, source, target, mode='time')
    t0_d = time.perf_counter()
    dstar.compute_shortest_path()
    replan_times = []
    for obs in obstacle_nodes:
        ms_replan = dstar.add_obstacle(obs)
        replan_times.append(ms_replan)
    ms_dstar_total = (time.perf_counter() - t0_d) * 1000
    dstar_path = dstar.extract_path()

    results['dynamic'] = {
        'astar_scratch_ms'  : round(ms_a_total, 2),
        'astar_nodes_total' : total_exp_a,
        'dstar_total_ms'    : round(ms_dstar_total, 2),
        'dstar_avg_replan_ms': round(np.mean(replan_times), 2),
        'speedup_factor'    : round(ms_a_total / max(ms_dstar_total, 0.001), 2),
        'dstar_path_length' : len(dstar_path),
    }

    print(f"  A* (from scratch ×{n_obstacles}) → {total_exp_a:,} nodes | {ms_a_total:.1f} ms total")
    print(f"  D* Lite (incremental)       → avg {np.mean(replan_times):.1f} ms/replan | {ms_dstar_total:.1f} ms total")
    print(f"  D* Lite speedup             → {results['dynamic']['speedup_factor']}×")

    # ── Save results ──────────────────────────────────────────────────────────
    out_path = os.path.join(DATA_DIR, '..', 'output', 'benchmark_results.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Benchmark saved → {os.path.abspath(out_path)}")

    return results


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import sys

    G = load_graph_and_traffic(hour=8)   # morning peak

    # Pick source = Vadodara Railway Station area
    # Pick target = Alkapuri / Sayajibaug area
    # (nearest OSM nodes to these coordinates)
    source = ox.distance.nearest_nodes(G, X=73.1812, Y=22.3072)   # Railway Station
    target = ox.distance.nearest_nodes(G, X=73.1941, Y=22.3217)   # Alkapuri

    print(f"\nRouting: Railway Station → Alkapuri")
    print(f"OSM node IDs: {source} → {target}")

    # Quick A* demo
    path, cost, explored, ms = astar(G, source, target, mode='balanced')
    print(f"\nA* (balanced mode):")
    print(f"  Path length  : {len(path)} nodes")
    print(f"  Route cost   : {cost:.1f} seconds")
    print(f"  Nodes explored: {explored:,}")
    print(f"  Compute time : {ms:.1f} ms")

    # Full benchmark
    results = run_benchmark(G, source, target, n_obstacles=5)
    
    # Justify trade-offs explicitly
    print("\n" + "=" * 60)
    print("TRADE-OFF JUSTIFICATION")
    print("=" * 60)
    
    # Get stats for different modes
    modes = ['time', 'distance', 'safety', 'balanced']
    tradeoffs = {}
    for m in modes:
        p, cost, _, _ = astar(G, source, target, mode=m)
        # Calculate real stats for this path
        total_m = sum(G[u][v][k].get('length', 0) for u, v, k in zip(p[:-1], p[1:], [0]*len(p))) # simplified key=0
        total_s = sum(G[u][v][k].get('traffic_travel_time', G[u][v][k].get('travel_time', 30)) for u, v, k in zip(p[:-1], p[1:], [0]*len(p)))
        tradeoffs[m] = {'distance_m': round(total_m), 'time_s': round(total_s)}
        print(f"Mode: {m:8} | Distance: {total_m:6.0f}m | Time: {total_s:5.0f}s")
    
    # Save tradeoffs for visualization
    with open(os.path.join(DATA_DIR, '..', 'output', 'tradeoffs.json'), 'w') as f:
        json.dump(tradeoffs, f, indent=2)
