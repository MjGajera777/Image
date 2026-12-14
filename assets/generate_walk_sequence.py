"""Generate a synthetic walk-cycle animation sequence from Torgran for M4 testing."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image


def generate_walk_sequence(
    source_sprite: Path,
    output_dir: Path,
    num_frames: int = 12,
) -> list[Path]:
    """Create ``num_frames`` RGBA PNGs with subtle vertical bobbing and weapon sway."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(source_sprite) as src:
        base = np.array(src.convert("RGBA"), dtype=np.uint8)
    h, w, _ = base.shape

    saved: list[Path] = []
    for i in range(num_frames):
        phase = (2.0 * math.pi * i) / num_frames
        # Vertical bob ±6 px and subtle horizontal stride shift ±4 px
        dy = int(round(6.0 * math.sin(phase)))
        dx = int(round(4.0 * math.cos(phase)))

        frame = np.zeros_like(base)
        src_y0 = max(0, -dy)
        src_y1 = min(h, h - dy)
        dst_y0 = max(0, dy)
        dst_y1 = min(h, h + dy)

        src_x0 = max(0, -dx)
        src_x1 = min(w, w - dx)
        dst_x0 = max(0, dx)
        dst_x1 = min(w, w + dx)

        frame[dst_y0:dst_y1, dst_x0:dst_x1, :] = base[src_y0:src_y1, src_x0:src_x1, :]

        out_path = output_dir / f"frame_{i:02d}.png"
        Image.fromarray(frame, mode="RGBA").save(out_path, format="PNG")
        saved.append(out_path)

    return saved


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    src_path = root / "assets" / "torgran.png"
    out_dir = root / "assets" / "animations" / "warrior_walk_24fps"
    if not src_path.exists():
        from assets.generate_placeholder import generate_torgran_sprite

        generate_torgran_sprite(src_path, size=512)
    files = generate_walk_sequence(src_path, out_dir, num_frames=12)
    print(f"Generated {len(files)} walk-cycle frames in: {out_dir}")
