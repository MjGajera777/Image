"""Milestone 7 verification tests: WFC solver, symmetry gear, and auto-rig slicer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from main import main as cli_main
from src.generators import (
    WFCSolver,
    generate_symmetry_gear,
    load_rules_json,
    slice_character_rig,
)
from src.pipeline.input_loader import ensure_default_asset, load_sprite

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPRITE = PROJECT_ROOT / "assets" / "torgran.png"
RULES_JSON = PROJECT_ROOT / "assets" / "tilesets" / "dungeon_rules.json"


def test_wfc_solver_converges_and_respects_adjacency() -> None:
    """WFC solver must converge cleanly with zero invalid neighboring tile pairs."""
    rules = load_rules_json(RULES_JSON)
    solver = WFCSolver(rules=rules, seed=42)
    result = solver.solve(width=16, height=16, tile_px=4)

    assert result.grid.shape == (16, 16)
    assert result.preview_rgba.shape == (64, 64, 4)

    # Verify every neighboring pair obeys directional adjacency rules
    for r in range(16):
        for c in range(16):
            ti = int(result.grid[r, c])
            for d, (dr, dc) in (("N", (-1, 0)), ("S", (1, 0)), ("E", (0, 1)), ("W", (0, -1))):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 16 and 0 <= nc < 16:
                    nj = int(result.grid[nr, nc])
                    assert nj in solver.compat[d][ti], f"Invalid neighbor at ({r},{c})->{d}: {ti}->{nj}"


def test_symmetry_gear_bilateral_and_rotational() -> None:
    """Gear generator must enforce exact bilateral and 4-way rotational symmetry."""
    bi = generate_symmetry_gear(size=64, symmetry="bilateral", seed=7)
    assert bi.shape == (64, 64, 4)
    assert np.array_equal(bi, bi[:, ::-1, :]), "Bilateral gear must be exact left-right mirror"

    rot = generate_symmetry_gear(size=64, symmetry="rotational", seed=7)
    assert rot.shape == (64, 64, 4)
    assert np.array_equal(rot, rot[:, ::-1, :]), "Rotational gear must mirror horizontally"
    assert np.array_equal(rot, rot[::-1, :, :]), "Rotational gear must mirror vertically"


def test_auto_rig_slicer_isolates_6_plus_bones(tmp_path: Path) -> None:
    """Auto-rig slicer must isolate >= 6 discrete limbs and emit valid skeleton JSON."""
    asset = load_sprite(ensure_default_asset(DEFAULT_SPRITE))
    rig = slice_character_rig(asset.image_rgba, output_dir=tmp_path)

    bones = rig.skeleton["skeleton"]["bones"]
    assert rig.skeleton["skeleton"]["root"] == "torso"
    assert len(bones) >= 6, f"Expected >= 6 bones, got {len(bones)}"
    assert (tmp_path / "skeleton.json").exists()

    parsed = json.loads((tmp_path / "skeleton.json").read_text(encoding="utf-8"))
    for name, info in parsed["skeleton"]["bones"].items():
        assert len(info["pivot"]) == 2
        assert (tmp_path / f"{name}.png").exists()


def test_cli_wfc_and_autorig(tmp_path: Path) -> None:
    """CLI must support blueprint M7 commands: --generate-wfc and --auto-rig."""
    rc_wfc = cli_main(
        [
            "--generate-wfc",
            "--rules",
            str(RULES_JSON),
            "--size",
            "12",
            "12",
            "--output",
            str(tmp_path / "wfc"),
        ]
    )
    assert rc_wfc == 0

    rig_out = tmp_path / "torgran_rig"
    rc_rig = cli_main(
        [
            "--auto-rig",
            str(ensure_default_asset(DEFAULT_SPRITE)),
            "--output-rig",
            str(rig_out),
        ]
    )
    assert rc_rig == 0
    assert (rig_out / "skeleton.json").exists()
