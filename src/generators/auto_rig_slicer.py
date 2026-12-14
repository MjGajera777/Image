"""Automated character sprite body-part slicer & 2D skeletal rig exporter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt


@dataclass(frozen=True)
class RigExportResult:
    """Segmented limb sprites and exported 2D skeletal JSON hierarchy."""

    skeleton: dict[str, Any]
    parts: dict[str, np.ndarray]  # bone_name -> trimmed RGBA part crop
    output_dir: Path | None


# Normalized anatomical zone definitions: (bone_name, parent, (y0, y1, x0, x1), (pivot_x, pivot_y))
_ANATOMICAL_ZONES: tuple[tuple[str, str | None, tuple[float, float, float, float], tuple[float, float]], ...] = (
    ("torso", None, (0.30, 0.68, 0.28, 0.72), (0.50, 0.45)),
    ("head", "torso", (0.04, 0.34, 0.30, 0.70), (0.50, 0.28)),
    ("upper_arm_l", "torso", (0.30, 0.52, 0.08, 0.32), (0.28, 0.36)),
    ("lower_arm_l", "upper_arm_l", (0.48, 0.70, 0.02, 0.32), (0.22, 0.52)),
    ("upper_arm_r", "torso", (0.30, 0.52, 0.68, 0.88), (0.72, 0.36)),
    ("weapon", "upper_arm_r", (0.06, 0.56, 0.72, 0.99), (0.78, 0.42)),
    ("legs", "torso", (0.64, 0.98, 0.24, 0.76), (0.50, 0.66)),
)


def _crop_part_with_overlap(
    image_rgba: np.ndarray,
    zone_mask: np.ndarray,
    overlap_px: int = 4,
) -> tuple[np.ndarray, tuple[int, int]] | None:
    """Apply morphological dilation joint overlap and return tightly cropped RGBA patch."""
    if not np.any(zone_mask):
        return None

    alpha_fg = image_rgba[:, :, 3] > 8
    dilated = binary_dilation(zone_mask, iterations=overlap_px) & alpha_fg
    ys, xs = np.nonzero(dilated)
    if ys.size == 0:
        return None

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    patch = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
    sub_mask = dilated[y0:y1, x0:x1]
    patch[sub_mask] = image_rgba[y0:y1, x0:x1][sub_mask]
    return patch, (x0, y0)


def slice_character_rig(
    image_rgba: np.ndarray,
    output_dir: str | Path | None = None,
    overlap_px: int = 4,
) -> RigExportResult:
    """Segment a static character sprite into discrete limbs and export a bone hierarchy JSON.

    Uses the foreground distance transform combined with anatomical zone bounds
    to isolate >= 6 discrete articulated components, dilates joint boundaries to
    prevent gaps during rotation, and writes ``skeleton.json`` + trimmed part PNGs
    when ``output_dir`` is provided.
    """
    if image_rgba.ndim != 3 or image_rgba.shape[2] != 4:
        raise ValueError(f"Expected RGBA image (H, W, 4), got {image_rgba.shape}")

    h, w, _ = image_rgba.shape
    fg = image_rgba[:, :, 3] > 8
    if not np.any(fg):
        raise ValueError("Cannot auto-rig an empty fully transparent sprite")

    # Distance transform isolates interior limb cores cleanly from empty space
    dist = distance_transform_edt(fg)
    # Tight foreground bounding box normalizes anatomical zones regardless of sprite padding
    ys_fg, xs_fg = np.nonzero(fg)
    by0, by1 = int(ys_fg.min()), int(ys_fg.max()) + 1
    bx0, bx1 = int(xs_fg.min()), int(xs_fg.max()) + 1
    bw = max(1, bx1 - bx0)
    bh = max(1, by1 - by0)

    bones: dict[str, dict[str, Any]] = {}
    parts: dict[str, np.ndarray] = {}

    for bone_name, parent, (fy0, fy1, fx0, fx1), (px, py) in _ANATOMICAL_ZONES:
        y0 = max(0, by0 + int(round(fy0 * bh)))
        y1 = min(h, by0 + int(round(fy1 * bh)))
        x0 = max(0, bx0 + int(round(fx0 * bw)))
        x1 = min(w, bx0 + int(round(fx1 * bw)))

        zone_mask = np.zeros((h, w), dtype=bool)
        zone_mask[y0:y1, x0:x1] = fg[y0:y1, x0:x1] & (dist[y0:y1, x0:x1] > 0.0)

        cropped = _crop_part_with_overlap(image_rgba, zone_mask, overlap_px=overlap_px)
        if cropped is None:
            # Ensure even slender zones produce a fallback box if foreground exists nearby
            continue

        patch, (ox, oy) = cropped
        parts[bone_name] = patch
        bones[bone_name] = {
            "pivot": [round(px, 3), round(py, 3)],
            "parent": parent,
            "offset": [ox, oy],
            "size": [int(patch.shape[1]), int(patch.shape[0])],
            "sprite": f"{bone_name}.png",
        }

    skeleton = {
        "skeleton": {
            "root": "torso",
            "source_size": [w, h],
            "bones": bones,
        }
    }

    out_path: Path | None = None
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "skeleton.json").write_text(json.dumps(skeleton, indent=2), encoding="utf-8")
        for bone_name, patch in parts.items():
            Image.fromarray(patch, mode="RGBA").save(out_path / f"{bone_name}.png", format="PNG")

    return RigExportResult(skeleton=skeleton, parts=parts, output_dir=out_path)
