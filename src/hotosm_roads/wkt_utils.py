"""WKT MULTILINESTRING parsing, rasterization, skeleton-graph vectorization, and submission validation."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from shapely import wkt as shapely_wkt
from shapely.geometry import LineString, MultiLineString
from shapely.geometry.base import BaseGeometry
from shapely.ops import linemerge, unary_union
from skimage.draw import line as draw_line
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import closing, disk, remove_small_objects, skeletonize

from hotosm_roads.config import VectorizeConfig

EMPTY_WKT = "MULTILINESTRING EMPTY"


def parse_wkt_lines(wkt_str: str | float | None) -> list[LineString]:
    """Parse a WKT string into non-empty 2D LineStrings."""
    if wkt_str is None or (isinstance(wkt_str, float) and math.isnan(wkt_str)):
        return []
    text = str(wkt_str).strip()
    if not text or text.upper() == EMPTY_WKT:
        return []
    geom = shapely_wkt.loads(text)
    return extract_linestrings(geom)


def extract_linestrings(geom: BaseGeometry) -> list[LineString]:
    """Flatten any Shapely geometry into valid 2D LineStrings with >= 2 distinct points."""
    if geom.is_empty:
        return []
    lines: list[LineString] = []
    if isinstance(geom, LineString):
        coords = [(float(c[0]), float(c[1])) for c in geom.coords]
        if len(coords) >= 2 and LineString(coords).length > 0:
            lines.append(LineString(coords))
    elif hasattr(geom, "geoms"):
        for sub in geom.geoms:
            lines.extend(extract_linestrings(sub))
    return lines


def lines_to_wkt(lines: Sequence[LineString], precision: int = 2) -> str:
    """Serialize LineStrings into canonical MULTILINESTRING WKT."""
    valid = [ln for ln in lines if not ln.is_empty and len(ln.coords) >= 2 and ln.length > 0]
    if not valid:
        return EMPTY_WKT
    formatted_lines = []
    for ln in valid:
        pts = ", ".join(f"{x:.{precision}f} {y:.{precision}f}" for x, y, *_ in ln.coords)
        formatted_lines.append(f"({pts})")
    return f"MULTILINESTRING ({', '.join(formatted_lines)})"


def clip_lines_to_tile(lines: Iterable[LineString], width: int, height: int) -> list[LineString]:
    """Clip coordinates into [0, width] x [0, height] pixel bounds."""
    clipped: list[LineString] = []
    for ln in lines:
        coords = [
            (min(max(float(x), 0.0), float(width)), min(max(float(y), 0.0), float(height)))
            for x, y, *_ in ln.coords
        ]
        if len(coords) >= 2:
            candidate = LineString(coords)
            if candidate.length > 0:
                clipped.append(candidate)
    return clipped


def rasterize_centerlines(
    wkt_str: str | float | None,
    height: int,
    width: int,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> np.ndarray:
    """Rasterize WKT centrelines onto a 1-pixel-wide boolean mask (H, W)."""
    mask = np.zeros((height, width), dtype=bool)
    lines = parse_wkt_lines(wkt_str)
    for ln in lines:
        coords = list(ln.coords)
        for (x0, y0), (x1, y1) in zip(coords[:-1], coords[1:]):
            c0 = int(np.clip(round(x0 * scale_x), 0, width - 1))
            r0 = int(np.clip(round(y0 * scale_y), 0, height - 1))
            c1 = int(np.clip(round(x1 * scale_x), 0, width - 1))
            r1 = int(np.clip(round(y1 * scale_y), 0, height - 1))
            rr, cc = draw_line(r0, c0, r1, c1)
            mask[rr, cc] = True
    return mask


def rasterize_road_target(
    wkt_str: str | float | None,
    height: int,
    width: int,
    metres_per_pixel: float = 0.3,
    half_width_m: float = 1.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> np.ndarray:
    """Create a binary training mask buffered around centrelines by physical width."""
    center = rasterize_centerlines(
        wkt_str,
        height=height,
        width=width,
        scale_x=scale_x,
        scale_y=scale_y,
    )
    if not center.any():
        return np.zeros((height, width), dtype=np.float32)
    eff_mpp = metres_per_pixel / max(0.5 * (scale_x + scale_y), 1e-4)
    if half_width_m <= 0 or eff_mpp <= 0:
        return center.astype(np.float32)
    dist_px = ndi.distance_transform_edt(~center)
    radius_px = max(1.0, half_width_m / eff_mpp)
    return (dist_px <= radius_px).astype(np.float32)


def _neighbors_8(r: int, c: int, height: int, width: int) -> list[tuple[int, int]]:
    out = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width:
                out.append((nr, nc))
    return out


def _skeleton_to_polylines(skel: np.ndarray) -> list[list[tuple[float, float]]]:
    """Trace an 8-connected 1-pixel skeleton into topologically clean polylines."""
    height, width = skel.shape
    pixels = set(zip(*np.nonzero(skel)))
    if not pixels:
        return []

    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for r, c in pixels:
        adj[(r, c)] = [(nr, nc) for nr, nc in _neighbors_8(r, c, height, width) if (nr, nc) in pixels]

    # Key nodes are endpoints (deg != 2); also handle isolated loops (all deg == 2)
    key_nodes = {p for p, nbrs in adj.items() if len(nbrs) != 2}
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    polylines: list[list[tuple[float, float]]] = []

    def edge_key(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (a, b) if a <= b else (b, a)

    def trace_from(start: tuple[int, int], nxt: tuple[int, int]) -> list[tuple[int, int]]:
        chain = [start, nxt]
        visited_edges.add(edge_key(start, nxt))
        prev, curr = start, nxt
        while curr not in key_nodes:
            nbrs = [n for n in adj[curr] if n != prev]
            if not nbrs:
                break
            chosen = None
            for cand in nbrs:
                if edge_key(curr, cand) not in visited_edges:
                    chosen = cand
                    break
            if chosen is None:
                break
            visited_edges.add(edge_key(curr, chosen))
            chain.append(chosen)
            prev, curr = curr, chosen
            if curr == start:
                break
        return chain

    # Trace chains starting from endpoints and junctions
    for node in sorted(key_nodes):
        for nbr in sorted(adj[node]):
            if edge_key(node, nbr) not in visited_edges:
                rc_chain = trace_from(node, nbr)
                if len(rc_chain) >= 2:
                    # Convert (row, col) -> (x, y) pixel coordinates
                    polylines.append([(float(c), float(r)) for r, c in rc_chain])

    # Handle pure cycles with no degree != 2 vertices
    for p in sorted(pixels):
        for nbr in sorted(adj[p]):
            if edge_key(p, nbr) not in visited_edges:
                key_nodes.add(p)
                rc_chain = trace_from(p, nbr)
                if len(rc_chain) >= 2:
                    polylines.append([(float(c), float(r)) for r, c in rc_chain])

    return polylines


def _prune_short_spurs(lines: list[LineString], min_spur_len_px: float) -> list[LineString]:
    """Remove short dead-end branches attached to junctions (reduces skeleton hair artifacts)."""
    if min_spur_len_px <= 0 or not lines:
        return lines

    endpoint_deg: dict[tuple[int, int], int] = {}
    for ln in lines:
        p0 = (round(ln.coords[0][0]), round(ln.coords[0][1]))
        p1 = (round(ln.coords[-1][0]), round(ln.coords[-1][1]))
        endpoint_deg[p0] = endpoint_deg.get(p0, 0) + 1
        endpoint_deg[p1] = endpoint_deg.get(p1, 0) + 1

    kept: list[LineString] = []
    for ln in lines:
        p0 = (round(ln.coords[0][0]), round(ln.coords[0][1]))
        p1 = (round(ln.coords[-1][0]), round(ln.coords[-1][1]))
        d0, d1 = endpoint_deg[p0], endpoint_deg[p1]
        is_junction_spur = (d0 == 1 and d1 >= 3) or (d1 == 1 and d0 >= 3)
        if is_junction_spur and ln.length < min_spur_len_px:
            continue
        kept.append(ln)
    return kept


def _endpoint_tangent(ln: LineString, at_start: bool, lookback_px: float = 6.0) -> tuple[float, float] | None:
    """Unit outward tangent vector leaving a LineString endpoint."""
    if ln.length <= 1e-6:
        return None
    d = min(lookback_px, ln.length)
    if at_start:
        p_end = ln.interpolate(0.0)
        p_inner = ln.interpolate(d)
    else:
        p_end = ln.interpolate(ln.length)
        p_inner = ln.interpolate(max(0.0, ln.length - d))
    dx = float(p_end.x - p_inner.x)
    dy = float(p_end.y - p_inner.y)
    norm = math.hypot(dx, dy)
    if norm <= 1e-6:
        return None
    return (dx / norm, dy / norm)


def _bridge_nearby_endpoints(
    lines: list[LineString],
    max_gap_px: float,
    max_angle_deg: float = 45.0,
) -> list[LineString]:
    """Connect nearby collinear degree-1 endpoints to heal breaks without crossing parallel roads."""
    if max_gap_px <= 0 or len(lines) < 2:
        return lines

    cos_thresh = math.cos(math.radians(max_angle_deg))
    endpoint_counts: dict[tuple[int, int], int] = {}
    endpoints: list[tuple[int, tuple[float, float], tuple[float, float] | None]] = []
    for idx, ln in enumerate(lines):
        for at_start, pt in ((True, ln.coords[0][:2]), (False, ln.coords[-1][:2])):
            key = (round(pt[0]), round(pt[1]))
            endpoint_counts[key] = endpoint_counts.get(key, 0) + 1
            tangent = _endpoint_tangent(ln, at_start=at_start)
            endpoints.append((idx, (float(pt[0]), float(pt[1])), tangent))

    dangling = [
        (idx, pt, tang)
        for idx, pt, tang in endpoints
        if endpoint_counts[(round(pt[0]), round(pt[1]))] == 1
    ]
    if len(dangling) < 2:
        return lines

    used: set[int] = set()
    bridges: list[LineString] = []
    for i in range(len(dangling)):
        if i in used:
            continue
        idx_a, pt_a, tang_a = dangling[i]
        best_j = -1
        best_d = max_gap_px
        for j in range(i + 1, len(dangling)):
            if j in used:
                continue
            idx_b, pt_b, tang_b = dangling[j]
            if idx_a == idx_b:
                continue
            vx = pt_b[0] - pt_a[0]
            vy = pt_b[1] - pt_a[1]
            d = math.hypot(vx, vy)
            if not (0.5 < d <= best_d):
                continue
            ux, uy = vx / d, vy / d
            if tang_a is not None and (tang_a[0] * ux + tang_a[1] * uy) < cos_thresh:
                continue
            if tang_b is not None and (tang_b[0] * (-ux) + tang_b[1] * (-uy)) < cos_thresh:
                continue
            best_d = d
            best_j = j
        if best_j >= 0:
            used.add(i)
            used.add(best_j)
            _, pt_b, _ = dangling[best_j]
            bridges.append(LineString([pt_a, pt_b]))

    return lines + bridges


def mask_to_multilinestring_wkt(
    prob_map: np.ndarray,
    metres_per_pixel: float = 0.3,
    cfg: VectorizeConfig | None = None,
) -> str:
    """Convert a (H, W) probability map into a simplified MULTILINESTRING WKT."""
    cfg = cfg or VectorizeConfig()
    if prob_map.ndim != 2:
        raise ValueError(f"Expected 2D probability map, got shape {prob_map.shape}")

    if cfg.min_max_prob > 0.0 and float(np.max(prob_map)) < cfg.min_max_prob:
        return EMPTY_WKT

    height, width = prob_map.shape
    low = min(cfg.hysteresis_low, cfg.prob_threshold)
    binary = apply_hysteresis_threshold(prob_map, low=low, high=cfg.prob_threshold)
    if not binary.any():
        return EMPTY_WKT

    # Physical closing radius converted to pixels
    mpp = max(float(metres_per_pixel), 1e-4)
    closing_px = int(round(cfg.closing_radius_m / mpp))
    if closing_px >= 1:
        binary = closing(binary, footprint=disk(min(closing_px, 6)))

    if cfg.min_component_area_px > 1:
        try:
            binary = remove_small_objects(binary, max_size=cfg.min_component_area_px - 1)
        except TypeError:  # pragma: no cover - scikit-image < 0.26
            binary = remove_small_objects(binary, min_size=cfg.min_component_area_px)
    if not binary.any():
        return EMPTY_WKT

    skel = skeletonize(binary)
    raw_chains = _skeleton_to_polylines(skel)
    lines = [LineString(ch) for ch in raw_chains if len(ch) >= 2]
    if not lines:
        return EMPTY_WKT

    min_spur_px = cfg.min_spur_length_m / mpp
    lines = _prune_short_spurs(lines, min_spur_len_px=min_spur_px)
    lines = _bridge_nearby_endpoints(
        lines,
        max_gap_px=cfg.bridge_gap_m / mpp,
        max_angle_deg=cfg.bridge_max_angle_deg,
    )

    if not lines:
        return EMPTY_WKT

    # Merge contiguous chains cleanly and simplify (never drop internal junction connectors)
    noded = unary_union(lines)
    if isinstance(noded, LineString):
        merged_lines = [noded]
    elif noded.is_empty:
        merged_lines = []
    else:
        merged = linemerge(noded)
        merged_lines = extract_linestrings(merged)

    endpoint_deg: dict[tuple[int, int], int] = {}
    for ln in merged_lines:
        p0 = (round(ln.coords[0][0]), round(ln.coords[0][1]))
        p1 = (round(ln.coords[-1][0]), round(ln.coords[-1][1]))
        endpoint_deg[p0] = endpoint_deg.get(p0, 0) + 1
        endpoint_deg[p1] = endpoint_deg.get(p1, 0) + 1

    simplified: list[LineString] = []
    for ln in merged_lines:
        p0 = (round(ln.coords[0][0]), round(ln.coords[0][1]))
        p1 = (round(ln.coords[-1][0]), round(ln.coords[-1][1]))
        is_isolated = endpoint_deg[p0] == 1 and endpoint_deg[p1] == 1
        s_ln = ln.simplify(cfg.simplify_tolerance_px, preserve_topology=True)
        for sub in extract_linestrings(s_ln):
            if is_isolated and sub.length < cfg.min_line_length_px:
                continue
            simplified.append(sub)

    simplified = clip_lines_to_tile(simplified, width=width, height=height)
    total_len_m = sum(ln.length for ln in simplified) * mpp
    if cfg.min_total_length_m > 0.0 and total_len_m < cfg.min_total_length_m:
        return EMPTY_WKT
    return lines_to_wkt(simplified)


def validate_submission(
    df: pd.DataFrame,
    expected_ids: Sequence[str] | None = None,
) -> list[str]:
    """Validate Zindi submission DataFrame format and WKT geometries. Returns error messages."""
    errors: list[str] = []
    required_cols = ["ID", "geometry", "metres_per_pixel"]
    if list(df.columns) != required_cols:
        errors.append(f"Columns must be {required_cols} in exact order, got {list(df.columns)}")
        return errors

    if expected_ids is not None:
        if len(df) != len(expected_ids) or list(df["ID"]) != list(expected_ids):
            errors.append("Submission IDs do not match expected test IDs or order.")

    # metres_per_pixel must be left blank
    non_blank = df["metres_per_pixel"].dropna().astype(str).str.strip()
    if (non_blank != "").any():
        errors.append("Column 'metres_per_pixel' must be left blank.")

    for row_id, wkt_val in zip(df["ID"], df["geometry"]):
        if not isinstance(wkt_val, str):
            errors.append(f"{row_id}: geometry must be string, got {type(wkt_val).__name__}")
            continue
        text = wkt_val.strip()
        if text == EMPTY_WKT:
            continue
        if not text.startswith("MULTILINESTRING"):
            errors.append(f"{row_id}: geometry must be MULTILINESTRING or MULTILINESTRING EMPTY")
            continue
        try:
            geom = shapely_wkt.loads(text)
            if not isinstance(geom, MultiLineString):
                errors.append(f"{row_id}: parsed geometry is {type(geom).__name__}, expected MultiLineString")
        except Exception as exc:  # pragma: no cover - defensive
            errors.append(f"{row_id}: invalid WKT ({exc})")

    return errors
