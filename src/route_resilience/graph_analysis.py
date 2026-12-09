"""Phase IV & V: Collinear DSU-MST skeleton healing, spatial graph assembly, centrality, flood rerouting & ablation."""

import math
from typing import Dict, List, Tuple

import cv2
import networkx as nx
import numpy as np

trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))


class DisjointSetUnion:
    """Union-Find data structure with path compression and union by rank."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, i: int) -> int:
        root = i
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[i] != root:
            nxt = self.parent[i]
            self.parent[i] = root
            i = nxt
        return root

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True

    def connected(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)


def heal_skeleton_dsu_bearing(
    skeleton_bool_hw: np.ndarray,
    max_gap_px: float = 55.0,
    max_angle_deg: float = 55.0,
):
    """Bridge occlusion breaks between collinear dead-end endpoints via Kruskal DSU-MST."""
    h, w = skeleton_bool_hw.shape
    skel_u8 = skeleton_bool_hw.astype(np.uint8)
    num_comps, comp_labels, stats, _ = cv2.connectedComponentsWithStats(skel_u8, connectivity=8)

    pre_lcc_px = int(stats[1:, cv2.CC_STAT_AREA].max()) if num_comps > 1 else 0
    if num_comps <= 2:
        return skeleton_bool_hw.copy(), [], 0.0

    kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=np.uint8)
    neigh = cv2.filter2D(skel_u8, cv2.CV_8U, kernel)
    ey, ex = np.where(neigh == 11)
    endpoints = list(zip(ex.tolist(), ey.tolist()))

    if len(endpoints) < 2:
        return skeleton_bool_hw.copy(), [], 0.0

    bearings = []
    for x0, y0 in endpoints:
        visited = {(x0, y0)}
        cx, cy, trace = x0, y0, [(x0, y0)]
        for _ in range(6):
            moved = False
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    if dx == 0 and dy == 0:
                        continue
                    nx_pt, ny_pt = cx + dx, cy + dy
                    if (
                        0 <= ny_pt < h
                        and 0 <= nx_pt < w
                        and skeleton_bool_hw[ny_pt, nx_pt]
                        and (nx_pt, ny_pt) not in visited
                    ):
                        visited.add((nx_pt, ny_pt))
                        cx, cy = nx_pt, ny_pt
                        trace.append((cx, cy))
                        moved = True
                        break
                if moved:
                    break
            if not moved:
                break
        bx, by = float(x0 - trace[-1][0]), float(y0 - trace[-1][1])
        norm = math.hypot(bx, by)
        bearings.append((bx / norm, by / norm) if norm > 1e-5 else (0.0, 0.0))

    cos_thresh = math.cos(math.radians(max_angle_deg))
    dsu = DisjointSetUnion(num_comps + 1)
    candidates = []

    for i in range(len(endpoints)):
        x1, y1 = endpoints[i]
        c1 = int(comp_labels[y1, x1])
        b1 = bearings[i]
        for j in range(i + 1, len(endpoints)):
            x2, y2 = endpoints[j]
            c2 = int(comp_labels[y2, x2])
            if c1 == c2:
                continue
            dx, dy = float(x2 - x1), float(y2 - y1)
            dist = math.hypot(dx, dy)
            if dist > max_gap_px or dist < 1e-4:
                continue
            gv12, gv21 = (dx / dist, dy / dist), (-dx / dist, -dy / dist)
            ok1 = (b1[0] * gv12[0] + b1[1] * gv12[1] >= cos_thresh) if b1 != (0.0, 0.0) else True
            ok2 = (
                (bearings[j][0] * gv21[0] + bearings[j][1] * gv21[1] >= cos_thresh)
                if bearings[j] != (0.0, 0.0)
                else True
            )
            if ok1 and ok2:
                candidates.append({"dist": dist, "pt1": (x1, y1), "pt2": (x2, y2), "c1": c1, "c2": c2})

    candidates.sort(key=lambda c: c["dist"])
    healed_canvas = skel_u8.copy()
    healed_edges = []

    for cand in candidates:
        if not dsu.connected(cand["c1"], cand["c2"]):
            dsu.union(cand["c1"], cand["c2"])
            healed_edges.append((cand["pt1"], cand["pt2"]))
            cv2.line(healed_canvas, cand["pt1"], cand["pt2"], 1, 1)

    try:
        from skimage.morphology import skeletonize
        healed_bool = skeletonize(healed_canvas > 0).astype(bool)
    except ImportError:
        healed_bool = healed_canvas > 0

    num_after, _, stats_after, _ = cv2.connectedComponentsWithStats(healed_bool.astype(np.uint8), connectivity=8)
    post_lcc_px = int(stats_after[1:, cv2.CC_STAT_AREA].max()) if num_after > 1 else 0
    conn_gain_pct = ((post_lcc_px - pre_lcc_px) / max(pre_lcc_px, 1)) * 100.0
    return healed_bool, healed_edges, float(max(0.0, conn_gain_pct))


def build_spatial_graph(healed_skel: np.ndarray, healed_edges: list, scale_m: float = 5.0) -> nx.Graph:
    G = nx.Graph()
    h, w = healed_skel.shape
    py, px = np.where(healed_skel)
    for r, c in zip(py.tolist(), px.tolist()):
        G.add_node(f"{c}_{r}", x=int(c), y=int(r), degree=0)

    for r, c in zip(py.tolist(), px.tolist()):
        u = f"{c}_{r}"
        for dy in [0, 1]:
            for dx in [-1, 0, 1]:
                if dy == 0 and dx <= 0:
                    continue
                nr, nc = r + dy, c + dx
                if 0 <= nr < h and 0 <= nc < w and healed_skel[nr, nc]:
                    d_m = float(math.hypot(dx, dy) * scale_m)
                    G.add_edge(u, f"{nc}_{nr}", weight=d_m, length=d_m, healed=False)

    for p1, p2 in healed_edges:
        u, v = f"{int(p1[0])}_{int(p1[1])}", f"{int(p2[0])}_{int(p2[1])}"
        for n_id, pt in [(u, p1), (v, p2)]:
            if not G.has_node(n_id):
                G.add_node(n_id, x=int(pt[0]), y=int(pt[1]), degree=0)
        d_m = float(math.hypot(p2[0] - p1[0], p2[1] - p1[1]) * scale_m)
        G.add_edge(u, v, weight=d_m, length=d_m, healed=True)

    for n in G.nodes():
        G.nodes[n]["degree"] = int(G.degree(n))
    return G


def compute_centrality(
    G: nx.Graph,
    k: int = 300,
    img_size: int = 512,
) -> Tuple[Dict[str, float], np.ndarray, List[Tuple[int, int]]]:
    if len(G) == 0:
        return {}, np.zeros((img_size, img_size), dtype=np.float32), []
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    G_sub = G.subgraph(comps[0]).copy()
    bc = nx.betweenness_centrality(G_sub, k=min(k, len(G_sub)), weight="weight", normalized=True)

    heatmap = np.zeros((img_size, img_size), dtype=np.float32)
    for n in G.nodes():
        score = float(bc.get(n, 0.0))
        G.nodes[n]["centrality"] = score
        x, y = G.nodes[n]["x"], G.nodes[n]["y"]
        if 0 <= y < img_size and 0 <= x < img_size:
            heatmap[y, x] = score

    heatmap = cv2.dilate(heatmap, np.ones((5, 5), np.float32), iterations=1)
    heatmap = cv2.GaussianBlur(heatmap, (9, 9), sigmaX=2.0)

    intersections = [n for n in G_sub.nodes() if G_sub.degree(n) >= 3] or list(G_sub.nodes())
    top_nodes = sorted(intersections, key=lambda n: bc.get(n, 0.0), reverse=True)[:5]
    gatekeeper_coords = [(G.nodes[n]["x"], G.nodes[n]["y"]) for n in top_nodes]
    return bc, heatmap, gatekeeper_coords


def simulate_flood_and_reroute(
    G: nx.Graph,
    flood_radius_px: float = 45.0,
    scale_m: float = 5.0,
    speed_ms: float = 8.333,
) -> dict:
    if len(G) < 2:
        return {
            "flood_center": (256, 256),
            "flood_radius_px": flood_radius_px,
            "nodes_total": len(G),
            "nodes_flooded": 0,
            "loss_pct": 0.0,
            "pre_flood_path": [],
            "post_flood_path": [],
            "pre_flood_dist_m": 0.0,
            "post_flood_dist_m": 0.0,
            "travel_time_increase_s": 0.0,
            "detour_factor": 1.0,
        }

    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    G_lcc = G.subgraph(comps[0]).copy()
    lcc_nodes = list(G_lcc.nodes())
    src = min(lcc_nodes, key=lambda n: G_lcc.nodes[n]["x"] + G_lcc.nodes[n]["y"])
    tgt = max(lcc_nodes, key=lambda n: G_lcc.nodes[n]["x"] + G_lcc.nodes[n]["y"])

    try:
        pre_path_nodes = nx.shortest_path(G_lcc, src, tgt, weight="weight")
        pre_dist = float(nx.shortest_path_length(G_lcc, src, tgt, weight="weight"))
    except Exception:
        pre_path_nodes, pre_dist = [], 0.0

    if len(pre_path_nodes) >= 5:
        mid_node = pre_path_nodes[len(pre_path_nodes) // 2]
        flood_center = (G_lcc.nodes[mid_node]["x"], G_lcc.nodes[mid_node]["y"])
    else:
        flood_center = (256, 256)

    cx, cy = flood_center
    flooded_set = {
        n
        for n in G_lcc.nodes()
        if n not in (src, tgt)
        and math.hypot(G_lcc.nodes[n]["x"] - cx, G_lcc.nodes[n]["y"] - cy) <= flood_radius_px
    }

    G_dam = G_lcc.copy()
    G_dam.remove_nodes_from(flooded_set)

    post_path_nodes, post_dist = [], float("inf")
    if G_dam.has_node(src) and G_dam.has_node(tgt) and nx.has_path(G_dam, src, tgt):
        post_path_nodes = nx.shortest_path(G_dam, src, tgt, weight="weight")
        post_dist = float(nx.shortest_path_length(G_dam, src, tgt, weight="weight"))
    else:
        G_slow = G_lcc.copy()
        for u, v, d in G_slow.edges(data=True):
            if u in flooded_set or v in flooded_set:
                d["weight"] = d.get("length", scale_m) * 4.0
        if nx.has_path(G_slow, src, tgt):
            post_path_nodes = nx.shortest_path(G_slow, src, tgt, weight="weight")
            post_dist = float(nx.shortest_path_length(G_slow, src, tgt, weight="weight"))

    detour = post_dist / pre_dist if (pre_dist > 0 and math.isfinite(post_dist)) else 1.0
    time_inc_s = max(0.0, (post_dist - pre_dist) / speed_ms) if math.isfinite(post_dist) else 0.0

    return {
        "flood_center": flood_center,
        "flood_radius_px": flood_radius_px,
        "nodes_total": len(G_lcc),
        "nodes_flooded": len(flooded_set),
        "loss_pct": (len(flooded_set) / max(len(G_lcc), 1)) * 100.0,
        "pre_flood_path": [(G_lcc.nodes[n]["x"], G_lcc.nodes[n]["y"]) for n in pre_path_nodes],
        "post_flood_path": [(G_lcc.nodes[n]["x"], G_lcc.nodes[n]["y"]) for n in post_path_nodes],
        "pre_flood_dist_m": pre_dist,
        "post_flood_dist_m": post_dist,
        "travel_time_increase_s": float(time_inc_s),
        "detour_factor": float(detour),
    }


def run_resilience_ablation(G: nx.Graph, steps: int = 10) -> Tuple[List[dict], float, float]:
    if len(G) == 0:
        return [{"pct": 0.0, "norm_eff": 1.0}], 0.0, 0.0
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    G_sub = G.subgraph(comps[0]).copy()
    tot = len(G_sub)
    if tot <= 1:
        return [{"pct": 0.0, "norm_eff": 1.0}], 0.0, 0.0

    nodes = sorted(G_sub.nodes(), key=lambda n: G_sub.nodes[n].get("centrality", 0.0), reverse=True)

    def calc_eff(g: nx.Graph) -> float:
        n = len(g)
        if n <= 1:
            return 0.0
        sample = list(g.nodes())[: min(n, 150)]
        tot_inv = sum(
            1.0 / d
            for s in sample
            for t, d in nx.single_source_shortest_path_length(g, s).items()
            if t != s and d > 0
        )
        return tot_inv / max(len(sample) * (n - 1), 1)

    e0 = max(calc_eff(G_sub), 1e-6)
    records = [{"pct": 0.0, "norm_eff": 1.0}]
    for st in range(1, steps + 1):
        rem = (st * tot) // (steps * 2)
        G_a = G_sub.copy()
        G_a.remove_nodes_from(nodes[:rem])
        records.append({
            "pct": float(st * 50 / steps),
            "norm_eff": max(0.0, min(1.0, calc_eff(G_a) / e0)),
        })

    y_vals = [r["norm_eff"] for r in records]
    x_vals = [r["pct"] / 50.0 for r in records]
    auc = float(trapz_fn(y_vals, x_vals)) if trapz_fn else float(np.mean(y_vals))
    resilience_index_r = float(records[min(2, len(records) - 1)]["norm_eff"])
    return records, auc, resilience_index_r
