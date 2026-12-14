"""Milestone 5 verification tests: mesh trimmer, Palette LUT, and normal map baker."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from main import main as cli_main
from src.geometry import (
    bake_normal_map,
    extract_palette_lut,
    reconstruct_from_lut,
    tint_palette_lut,
    trim_sprite_mesh,
)
from src.pipeline.input_loader import ensure_default_asset, load_sprite

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPRITE = PROJECT_ROOT / "assets" / "torgran.png"


def test_polygon_mesh_trimmer_ccw_and_overdraw_savings() -> None:
    """Trimmed mesh must have CCW triangles, valid UVs, and eliminate transparent area."""
    asset = load_sprite(ensure_default_asset(DEFAULT_SPRITE))
    mesh = trim_sprite_mesh(asset.image_rgba, alpha_threshold=5)

    assert 3 <= len(mesh.vertices) <= 24
    assert len(mesh.indices) >= 3
    assert len(mesh.indices) % 3 == 0
    assert mesh.overdraw_savings_pct > 10.0

    # Check UV bounds and CCW triangle winding
    for vx, vy, u, v in mesh.vertices:
        assert 0.0 <= vx <= asset.width
        assert 0.0 <= vy <= asset.height
        assert 0.0 <= u <= 1.0
        assert 0.0 <= v <= 1.0

    pts = np.array([[vert[0], vert[1]] for vert in mesh.vertices], dtype=np.float64)
    for i in range(0, len(mesh.indices), 3):
        p0, p1, p2 = pts[mesh.indices[i]], pts[mesh.indices[i + 1]], pts[mesh.indices[i + 2]]
        cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        assert cross > 0.0, "Triangle winding must be strictly counter-clockwise"


def test_polygon_mesh_trimmer_empty_sprite() -> None:
    """Fully transparent sprite must produce an empty mesh with 100% savings."""
    empty = np.zeros((64, 64, 4), dtype=np.uint8)
    mesh = trim_sprite_mesh(empty)
    assert mesh.vertices == []
    assert mesh.indices == []
    assert mesh.overdraw_savings_pct == 100.0


def test_palette_lut_extraction_reconstruction_and_swap() -> None:
    """Palette LUT must decompose into (H, W) index + (1, 256, 4) LUT and tint cleanly."""
    asset = load_sprite(ensure_default_asset(DEFAULT_SPRITE))
    res = extract_palette_lut(asset.image_rgba, lut_size=256)

    assert res.index_map.shape == (asset.height, asset.width)
    assert res.index_map.dtype == np.uint8
    assert res.palette_lut.shape == (1, 256, 4)
    assert res.palette_lut.dtype == np.uint8

    rec = reconstruct_from_lut(res.index_map, res.palette_lut, res.alpha_map)
    assert rec.shape == asset.image_rgba.shape
    assert np.array_equal(rec[:, :, 3], asset.image_rgba[:, :, 3])

    swapped = tint_palette_lut(res.palette_lut, (0.5, 1.0, 1.4))
    assert swapped.shape == res.palette_lut.shape
    assert not np.array_equal(swapped, res.palette_lut)


def test_normal_map_flat_surface_is_128_128_255() -> None:
    """Flat uniform surface must decode strictly to OpenGL tangent RGB [128, 128, 255]."""
    flat = np.full((64, 64, 4), (110, 140, 170, 255), dtype=np.uint8)
    normals = bake_normal_map(flat, bump_strength=2.0)

    assert normals.shape == (64, 64, 3)
    assert normals.dtype == np.uint8
    expected = np.array([128, 128, 255], dtype=np.uint8)
    assert np.all(normals == expected)


def test_normal_map_vectors_are_unit_length_on_sprite() -> None:
    """Baked normal map pixels on Torgran must represent unit-length tangent vectors."""
    asset = load_sprite(ensure_default_asset(DEFAULT_SPRITE))
    normals = bake_normal_map(asset.image_rgba, bump_strength=2.0)

    vec = (normals.astype(np.float32) / 255.0) * 2.0 - 1.0
    norms = np.linalg.norm(vec, axis=2)
    # Within quantization tolerance of 8-bit RGB encoding
    assert float(np.mean(np.abs(norms - 1.0))) < 0.02


def test_cli_geometry_flags(tmp_path: Path) -> None:
    """CLI must support blueprint M5 command: --geom-trim --bake-normals --generate-lut."""
    exit_code = cli_main(
        [
            "--input",
            str(ensure_default_asset(DEFAULT_SPRITE)),
            "--geom-trim",
            "--bake-normals",
            "--generate-lut",
            "--output",
            str(tmp_path),
        ]
    )
    assert exit_code == 0
    run_dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    out = run_dirs[0]
    assert (out / "trimmed_mesh.json").exists()
    assert (out / "normal_map.png").exists()
    assert (out / "luminance_index.png").exists()
    assert (out / "palette_lut.png").exists()
