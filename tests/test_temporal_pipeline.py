"""Milestone 4 verification tests: dirty-rect cropper, MaxRects packer, and temporal codec."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from main import main as cli_main
from src.codecs.temporal_motion import TemporalMotionCodec
from src.geometry import MaxRectsAtlasPacker, crop_dirty_region, crop_sequence_deltas
from src.pipeline.input_loader import ensure_default_asset, load_sprite

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPRITE = PROJECT_ROOT / "assets" / "torgran.png"
WALK_SEQ_DIR = PROJECT_ROOT / "assets" / "animations" / "warrior_walk_24fps"


def test_dirty_rect_identical_frames_returns_none() -> None:
    """Identical frames must produce zero-pixel delta (None)."""
    frame = np.full((64, 64, 4), 120, dtype=np.uint8)
    assert crop_dirty_region(frame, frame.copy(), frame_id=1, threshold=2) is None

    # Noise within tau=2 must also be ignored
    noisy = frame.copy()
    noisy[10, 10, 0] = 122  # diff == 2, not > 2
    assert crop_dirty_region(noisy, frame, frame_id=2, threshold=2) is None


def test_dirty_rect_isolates_exact_bounding_box() -> None:
    """Dirty-rect cropper must isolate the exact minimal changed sub-rectangle."""
    base = np.zeros((100, 100, 4), dtype=np.uint8)
    curr = base.copy()
    curr[20:35, 40:65, :] = (255, 10, 20, 255)

    dr = crop_dirty_region(curr, base, frame_id=3, threshold=2)
    assert dr is not None
    assert (dr.x, dr.y, dr.w, dr.h) == (40, 20, 25, 15)
    assert dr.image_rgba.shape == (15, 25, 4)


def test_maxrects_packer_no_overlap_and_bleed_padding() -> None:
    """Packed rectangles must not overlap and must include edge-replicated bleed padding."""
    rects = []
    colors = [(255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255), (255, 255, 0, 255)]
    for i, color in enumerate(colors):
        patch = np.full((40 + i * 10, 30 + i * 8, 4), color, dtype=np.uint8)
        from src.geometry.dirty_rect_cropper import DirtyRect

        rects.append(DirtyRect(frame_id=i, x=i * 5, y=i * 3, w=patch.shape[1], h=patch.shape[0], image_rgba=patch))

    packer = MaxRectsAtlasPacker(atlas_size=512, padding=2)
    result = packer.pack(rects)

    assert len(result.atlases) == 1
    assert len(result.entries) == 4
    atlas = result.atlases[0]
    assert atlas.shape == (512, 512, 4)

    # Check non-overlap of padded footprints
    boxes = []
    for e in result.entries:
        bx0 = e.packed_x - 2
        by0 = e.packed_y - 2
        bx1 = e.packed_x + e.orig_w + 2
        by1 = e.packed_y + e.orig_h + 2
        for ox0, oy0, ox1, oy1 in boxes:
            overlap = bx0 < ox1 and bx1 > ox0 and by0 < oy1 and by1 > oy0
            assert not overlap, "Packed rectangles overlapped"
        boxes.append((bx0, by0, bx1, by1))

        # Verify 2-pixel bleed padding copied border color
        border_px = atlas[e.packed_y - 1, e.packed_x]
        inner_px = atlas[e.packed_y, e.packed_x]
        assert np.array_equal(border_px, inner_px)


def test_temporal_motion_codec_achieves_15x_on_walk_sequence() -> None:
    """Temporal codec must achieve >= 15x aggregate VRAM reduction on walk-cycle frames."""
    assert WALK_SEQ_DIR.exists(), "Run assets/generate_walk_sequence.py first"
    frame_paths = sorted(WALK_SEQ_DIR.glob("*.png"))
    assert len(frame_paths) >= 8
    frames = [load_sprite(p).image_rgba for p in frame_paths]
    raw_seq_bytes = sum(int(f.nbytes) for f in frames)

    codec = TemporalMotionCodec(search_radius=16)
    payload = codec.encode_sequence(frames)
    rec_frames = codec.decode_sequence(payload)
    bd = codec.get_memory_breakdown()

    assert len(rec_frames) == len(frames)
    assert rec_frames[0].shape == frames[0].shape
    assert sum(bd["components"].values()) == bd["total_bytes"]

    ratio = raw_seq_bytes / bd["total_bytes"]
    assert ratio >= 15.0, f"Expected >= 15x temporal compression, got {ratio:.2f}x"


def test_cli_sequence_mode(tmp_path: Path) -> None:
    """CLI must support blueprint M4 command: --sequence ... --codec temporal --search-radius 16."""
    exit_code = cli_main(
        [
            "--sequence",
            str(WALK_SEQ_DIR),
            "--codec",
            "temporal",
            "--search-radius",
            "16",
            "--output",
            str(tmp_path),
        ]
    )
    assert exit_code == 0
    run_dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    assert (run_dirs[0] / "temporal_metrics.json").exists()
