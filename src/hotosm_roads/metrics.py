"""Local evaluation metrics matching the HOTOSM Zindi challenge specification.

Weights:
- Buffered Centreline F1 (micro, 1 m buffer): 50%
- Average Path Length Similarity (APLS): 30%
- TOPO F1: 20%
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import networkx as nx
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from hotosm_roads.wkt_utils import extract_linestrings, parse_wkt_lines, rasterize_centerlines


@dataclass
class EvaluationResult:
    """Aggregated competition scores across an evaluation split."""

    score: float
    buffered_f1: float
    precision: float
    recall: float
    apls: float
    topo_f1: float
    num_tiles: int
    num_apls_tiles: int
    num_topo_tiles: int


def _safe_f1(precision: float, recall: float) -> float:
    denom = precision + recall
    return (2.0 * precision * recall / denom) if denom > 0.0 else 0.0


def _densify_linestring(ln: LineString, spacing_px: float) -> list[tuple[float, float]]:
    """Sample points along a LineString at intervals <= spacing_px."""
    length = ln.length
    if length <= 0:
        return []
    n_steps = max(1, int(math.ceil(length / max(spacing_px, 1e-3))))
    pts: list[tuple[float, float]] = []
    for i in range(n_steps + 1):
        pt = ln.interpolate(i / n_steps, normalized=True)
        pts.append((float(pt.x), float(pt.y)))
    return pts


def _build_spatial_graph(
    wkt_str: str | float | None,
    snap_px: float = 0.5,
    densify_px: float | None = None,
) -> nx.Graph:
    """Build a NetworkX graph with intersection noding and Euclidean edge weights (in pixels)."""
    lines = parse_wkt_lines(wkt_str)
    graph = nx.Graph()
    if not lines:
        return graph

    # unary_union nodes intersecting lines at shared junctions
    noded = unary_union(lines)
    segments = extract_linestrings(noded)

    def quantize(pt: tuple[float, float]) -> tuple[float, float]:
        if snap_px <= 0:
            return (round(pt[0], 3), round(pt[1], 3))
        return (round(pt[0] / snap_px) * snap_px, round(pt[1] / snap_px) * snap_px)

    for seg in segments:
        coords = _densify_linestring(seg, densify_px) if densify_px else [(float(x), float(y)) for x, y, *_ in seg.coords]
        for a_raw, b_raw in zip(coords[:-1], coords[1:]):
            a = quantize(a_raw)
            b = quantize(b_raw)
            if a == b:
                continue
            w = math.hypot(a[0] - b[0], a[1] - b[1])
            if w <= 0:
                continue
            if graph.has_edge(a, b):
                graph[a][b]["weight"] = min(graph[a][b]["weight"], w)
            else:
                graph.add_edge(a, b, weight=w)
    return graph


def _select_control_nodes(graph: nx.Graph, min_dist_px: float) -> list[tuple[float, float]]:
    """Select well-distributed control nodes (prefer junctions/endpoints, then spaced points)."""
    if graph.number_of_nodes() == 0:
        return []
    priority = [n for n, d in graph.degree() if d != 2]
    others = [n for n, d in graph.degree() if d == 2]
    selected: list[tuple[float, float]] = []
    for node in priority + others:
        if all(math.hypot(node[0] - s[0], node[1] - s[1]) >= min_dist_px for s in selected):
            selected.append(node)
    return selected


def _snap_nodes(
    source_nodes: Sequence[tuple[float, float]],
    target_graph: nx.Graph,
    max_snap_px: float,
) -> dict[tuple[float, float], tuple[float, float] | None]:
    """Map each source node to its nearest target_graph node within max_snap_px."""
    if target_graph.number_of_nodes() == 0:
        return {u: None for u in source_nodes}
    target_nodes = list(target_graph.nodes())
    target_arr = np.asarray(target_nodes, dtype=np.float64)
    mapping: dict[tuple[float, float], tuple[float, float] | None] = {}
    for u in source_nodes:
        dists = np.hypot(target_arr[:, 0] - u[0], target_arr[:, 1] - u[1])
        idx = int(np.argmin(dists))
        mapping[u] = target_nodes[idx] if dists[idx] <= max_snap_px else None
    return mapping


def _directed_apls(
    g_ref: nx.Graph,
    g_cmp: nx.Graph,
    control_spacing_px: float,
    max_snap_px: float,
) -> float:
    """Compute one-way APLS from g_ref control nodes to g_cmp."""
    ctrl = _select_control_nodes(g_ref, min_dist_px=control_spacing_px)
    if len(ctrl) < 2:
        # Fall back to all nodes if road is very short
        ctrl = list(g_ref.nodes())
    if len(ctrl) < 2:
        return 1.0 if g_cmp.number_of_nodes() > 0 else 0.0

    snap_map = _snap_nodes(ctrl, g_cmp, max_snap_px=max_snap_px)
    ref_dists = {u: nx.single_source_dijkstra_path_length(g_ref, u, weight="weight") for u in ctrl}
    cmp_cache: dict[tuple[float, float], dict[tuple[float, float], float]] = {}

    diffs: list[float] = []
    for i in range(len(ctrl)):
        u = ctrl[i]
        u_cmp = snap_map[u]
        for j in range(i + 1, len(ctrl)):
            v = ctrl[j]
            if v not in ref_dists[u]:
                continue
            l_ref = ref_dists[u][v]
            if l_ref <= 1e-6:
                continue
            v_cmp = snap_map[v]
            if u_cmp is None or v_cmp is None:
                diffs.append(1.0)
                continue
            if u_cmp not in cmp_cache:
                cmp_cache[u_cmp] = nx.single_source_dijkstra_path_length(g_cmp, u_cmp, weight="weight")
            l_cmp = cmp_cache[u_cmp].get(v_cmp)
            if l_cmp is None:
                diffs.append(1.0)
            else:
                diffs.append(min(1.0, abs(l_ref - l_cmp) / l_ref))

    if not diffs:
        return 1.0 if g_cmp.number_of_nodes() > 0 else 0.0
    return float(1.0 - np.mean(diffs))


def compute_tile_apls(
    gt_wkt: str | float | None,
    pred_wkt: str | float | None,
    metres_per_pixel: float,
    control_spacing_m: float = 15.0,
    max_snap_m: float = 4.0,
) -> float | None:
    """Compute symmetric APLS for a single tile, or None if neither has roads."""
    mpp = max(float(metres_per_pixel), 1e-4)
    densify_px = max(2.0, 5.0 / mpp)
    g_gt = _build_spatial_graph(gt_wkt, snap_px=0.5, densify_px=densify_px)
    g_pred = _build_spatial_graph(pred_wkt, snap_px=0.5, densify_px=densify_px)

    gt_empty = g_gt.number_of_edges() == 0
    pred_empty = g_pred.number_of_edges() == 0
    if gt_empty and pred_empty:
        return None
    if gt_empty or pred_empty:
        return 0.0

    ctrl_px = max(3.0, control_spacing_m / mpp)
    snap_px = max(2.0, max_snap_m / mpp)
    s_gt = _directed_apls(g_gt, g_pred, control_spacing_px=ctrl_px, max_snap_px=snap_px)
    s_pred = _directed_apls(g_pred, g_gt, control_spacing_px=ctrl_px, max_snap_px=snap_px)
    return 0.5 * (s_gt + s_pred)


def _match_hole_sets(
    gt_pts: Sequence[tuple[float, float]],
    pred_pts: Sequence[tuple[float, float]],
    tol_px: float,
) -> int:
    """Bipartite maximum-cardinality matching between two 2D point sets within tol_px."""
    if not gt_pts or not pred_pts:
        return 0
    a = np.asarray(gt_pts, dtype=np.float64)
    b = np.asarray(pred_pts, dtype=np.float64)
    dists = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    large = 1e9
    cost = np.where(dists <= tol_px, dists, large)
    row_ind, col_ind = linear_sum_assignment(cost)
    return int(sum(1 for r, c in zip(row_ind, col_ind) if dists[r, c] <= tol_px))


def compute_tile_topo_f1(
    gt_wkt: str | float | None,
    pred_wkt: str | float | None,
    metres_per_pixel: float,
    marble_spacing_m: float = 5.0,
    seed_spacing_m: float = 25.0,
    subgraph_radius_m: float = 60.0,
    match_tol_m: float = 3.0,
) -> float | None:
    """Compute TOPO F1 comparing local reachable road subgraphs for a single tile."""
    mpp = max(float(metres_per_pixel), 1e-4)
    marble_px = max(2.0, marble_spacing_m / mpp)
    g_gt = _build_spatial_graph(gt_wkt, snap_px=0.5, densify_px=marble_px)
    g_pred = _build_spatial_graph(pred_wkt, snap_px=0.5, densify_px=marble_px)

    gt_empty = g_gt.number_of_edges() == 0
    pred_empty = g_pred.number_of_edges() == 0
    if gt_empty and pred_empty:
        return None
    if gt_empty or pred_empty:
        return 0.0

    gt_seeds = _select_control_nodes(g_gt, min_dist_px=max(4.0, seed_spacing_m / mpp))
    if not gt_seeds:
        gt_seeds = list(g_gt.nodes())[:1]
    pred_seeds = _select_control_nodes(g_pred, min_dist_px=max(4.0, seed_spacing_m / mpp))
    if not pred_seeds:
        pred_seeds = list(g_pred.nodes())[:1]

    snap_px = max(2.0, match_tol_m / mpp)
    radius_px = max(5.0, subgraph_radius_m / mpp)
    gt_to_pred = _snap_nodes(gt_seeds, g_pred, max_snap_px=snap_px)
    pred_to_gt = _snap_nodes(pred_seeds, g_gt, max_snap_px=snap_px)

    matched_rec = 0
    gt_total = 0
    for s_gt in gt_seeds:
        gt_reach = list(nx.single_source_dijkstra_path_length(g_gt, s_gt, cutoff=radius_px, weight="weight").keys())
        gt_total += len(gt_reach)
        s_pred = gt_to_pred[s_gt]
        if s_pred is None:
            continue
        pred_reach = list(nx.single_source_dijkstra_path_length(g_pred, s_pred, cutoff=radius_px, weight="weight").keys())
        matched_rec += _match_hole_sets(gt_reach, pred_reach, tol_px=snap_px)

    matched_prec = 0
    pred_total = 0
    for s_pred in pred_seeds:
        pred_reach = list(nx.single_source_dijkstra_path_length(g_pred, s_pred, cutoff=radius_px, weight="weight").keys())
        pred_total += len(pred_reach)
        s_gt = pred_to_gt[s_pred]
        if s_gt is None:
            continue
        gt_reach = list(nx.single_source_dijkstra_path_length(g_gt, s_gt, cutoff=radius_px, weight="weight").keys())
        matched_prec += _match_hole_sets(pred_reach, gt_reach, tol_px=snap_px)

    precision = (matched_prec / pred_total) if pred_total > 0 else 0.0
    recall = (matched_rec / gt_total) if gt_total > 0 else 0.0
    return _safe_f1(precision, recall)


def evaluate_predictions(
    gt_wkts: Sequence[str],
    pred_wkts: Sequence[str],
    tile_shapes: Sequence[tuple[int, int]],
    metres_per_pixel: Sequence[float],
    buffer_metres: float = 1.0,
) -> EvaluationResult:
    """Evaluate predictions across all tiles using the 50% F1 + 30% APLS + 20% TOPO formula."""
    n = len(gt_wkts)
    if not (len(pred_wkts) == len(tile_shapes) == len(metres_per_pixel) == n):
        raise ValueError("All input sequences must have the same length.")

    tp_prec = 0
    total_pred = 0
    tp_rec = 0
    total_gt = 0
    apls_scores: list[float] = []
    topo_scores: list[float] = []

    for gt_wkt, pred_wkt, (h, w), mpp in zip(gt_wkts, pred_wkts, tile_shapes, metres_per_pixel):
        gt_mask = rasterize_centerlines(gt_wkt, height=h, width=w)
        pred_mask = rasterize_centerlines(pred_wkt, height=h, width=w)

        n_gt = int(gt_mask.sum())
        n_pred = int(pred_mask.sum())
        total_gt += n_gt
        total_pred += n_pred

        if n_pred > 0 and n_gt > 0:
            dist_to_gt_m = ndi.distance_transform_edt(~gt_mask) * float(mpp)
            dist_to_pred_m = ndi.distance_transform_edt(~pred_mask) * float(mpp)
            tp_prec += int(np.sum(pred_mask & (dist_to_gt_m <= buffer_metres)))
            tp_rec += int(np.sum(gt_mask & (dist_to_pred_m <= buffer_metres)))

        apls_val = compute_tile_apls(gt_wkt, pred_wkt, metres_per_pixel=mpp)
        if apls_val is not None:
            apls_scores.append(apls_val)

        topo_val = compute_tile_topo_f1(gt_wkt, pred_wkt, metres_per_pixel=mpp)
        if topo_val is not None:
            topo_scores.append(topo_val)

    if total_pred == 0 and total_gt == 0:
        precision = recall = buffered_f1 = 1.0
    else:
        precision = (tp_prec / total_pred) if total_pred > 0 else 0.0
        recall = (tp_rec / total_gt) if total_gt > 0 else 0.0
        buffered_f1 = _safe_f1(precision, recall)

    apls_mean = float(np.mean(apls_scores)) if apls_scores else 1.0
    topo_mean = float(np.mean(topo_scores)) if topo_scores else 1.0
    total_score = 0.50 * buffered_f1 + 0.30 * apls_mean + 0.20 * topo_mean

    return EvaluationResult(
        score=float(total_score),
        buffered_f1=float(buffered_f1),
        precision=float(precision),
        recall=float(recall),
        apls=apls_mean,
        topo_f1=topo_mean,
        num_tiles=n,
        num_apls_tiles=len(apls_scores),
        num_topo_tiles=len(topo_scores),
    )
