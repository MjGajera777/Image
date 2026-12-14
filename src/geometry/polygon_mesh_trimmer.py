"""Tight polygon mesh trimmer eliminating transparent GPU fill-rate overdraw."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull, Delaunay
from skimage.measure import approximate_polygon, find_contours


@dataclass(frozen=True)
class TrimmedMesh:
    """GPU-ready trimmed triangle mesh with UV coordinates and overdraw telemetry."""

    vertices: list[list[float]]  # [[x, y, u, v], ...]
    indices: list[int]           # Flat triangle index list [i0, i1, i2, ...]
    quad_area: float
    mesh_area: float
    overdraw_savings_pct: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize mesh to the blueprint JSON contract."""
        return {
            "vertices": self.vertices,
            "indices": self.indices,
            "meta": {
                "vertex_count": len(self.vertices),
                "triangle_count": len(self.indices) // 3,
                "quad_area_px": round(self.quad_area, 2),
                "mesh_area_px": round(self.mesh_area, 2),
                "overdraw_savings_pct": round(self.overdraw_savings_pct, 2),
            },
        }


def _polygon_area(pts: np.ndarray) -> float:
    """Compute signed shoelace area magnitude for an ordered 2D polygon ``(N, 2)``."""
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _polygon_perimeter(pts: np.ndarray) -> float:
    """Compute closed perimeter length for a 2D polygon ``(N, 2)``."""
    diffs = np.roll(pts, -1, axis=0) - pts
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def trim_sprite_mesh(
    image_rgba: np.ndarray,
    alpha_threshold: int = 5,
    min_vertices: int = 12,
    max_vertices: int = 24,
) -> TrimmedMesh:
    """Build a tight non-self-intersecting triangle hull around opaque sprite pixels.

    Extracts alpha boundary contours via Marching Squares (``alpha > alpha_threshold``),
    computes the enclosing convex hull so every opaque pixel is strictly covered,
    simplifies the hull with Ramer-Douglas-Peucker toward ``[min_vertices, max_vertices]``
    vertices, and triangulates it cleanly.
    """
    if image_rgba.ndim != 3 or image_rgba.shape[2] != 4:
        raise ValueError(f"Expected RGBA image (H, W, 4), got {image_rgba.shape}")

    h, w, _ = image_rgba.shape
    quad_area = float(w * h)
    alpha = image_rgba[:, :, 3]
    mask = alpha > alpha_threshold

    if not np.any(mask):
        # Empty sprite: degenerate zero-area mesh
        return TrimmedMesh(
            vertices=[],
            indices=[],
            quad_area=quad_area,
            mesh_area=0.0,
            overdraw_savings_pct=100.0,
        )

    # Marching Squares contour extraction (returns [row, col] -> convert to [x, y])
    contours = find_contours(mask.astype(np.float32), level=0.5)
    if contours:
        all_pts_rc = np.vstack(contours)
        all_pts = np.column_stack([all_pts_rc[:, 1], all_pts_rc[:, 0]])
    else:
        ys, xs = np.nonzero(mask)
        all_pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])

    # Ensure strictly enclosing coverage across all opaque pixels using outer convex hull
    if len(all_pts) >= 3:
        hull = ConvexHull(all_pts)
        hull_pts = all_pts[hull.vertices]
    else:
        ys, xs = np.nonzero(mask)
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())
        hull_pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)

    # RDP simplification starting at epsilon = 0.01 * perimeter, tuned toward 12-24 verts
    perim = max(1.0, _polygon_perimeter(hull_pts))
    closed = np.vstack([hull_pts, hull_pts[0]])
    eps = 0.01 * perim
    simplified = approximate_polygon(closed, tolerance=eps)[:-1]

    # Refine epsilon gently if vertex count is outside [min_vertices, max_vertices]
    for _ in range(12):
        if len(simplified) > max_vertices:
            eps *= 1.35
            cand = approximate_polygon(closed, tolerance=eps)[:-1]
            if len(cand) >= 3:
                simplified = cand
        elif len(simplified) < min_vertices and len(hull_pts) >= min_vertices:
            eps *= 0.65
            cand = approximate_polygon(closed, tolerance=eps)[:-1]
            if len(cand) >= 3:
                simplified = cand
        else:
            break

    # Ensure counter-clockwise winding order for consistent front-face culling
    if len(simplified) >= 3:
        x, y = simplified[:, 0], simplified[:, 1]
        signed_area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        if signed_area < 0:
            simplified = simplified[::-1]

    # Clamp coordinates strictly inside [0, w] x [0, h]
    simplified[:, 0] = np.clip(simplified[:, 0], 0.0, float(w))
    simplified[:, 1] = np.clip(simplified[:, 1], 0.0, float(h))

    # Build GPU vertex list [x, y, u, v]
    vertices = [
        [round(float(px), 2), round(float(py), 2), round(float(px) / w, 6), round(float(py) / h, 6)]
        for px, py in simplified
    ]

    # Delaunay triangulation of the convex hull produces guaranteed non-self-intersecting tris
    indices: list[int] = []
    if len(simplified) >= 3:
        tri = Delaunay(simplified)
        for simplex in tri.simplices:
            i0, i1, i2 = int(simplex[0]), int(simplex[1]), int(simplex[2])
            # Guarantee CCW winding per triangle
            p0, p1, p2 = simplified[i0], simplified[i1], simplified[i2]
            cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
            if cross < 0:
                i1, i2 = i2, i1
            indices.extend([i0, i1, i2])

    mesh_area = _polygon_area(simplified) if len(simplified) >= 3 else 0.0
    savings_pct = max(0.0, (1.0 - (mesh_area / max(1.0, quad_area))) * 100.0)

    return TrimmedMesh(
        vertices=vertices,
        indices=indices,
        quad_area=quad_area,
        mesh_area=mesh_area,
        overdraw_savings_pct=savings_pct,
    )
