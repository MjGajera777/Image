"""Sprite image loader and metadata extraction for the benchmark pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class SpriteAsset:
    """Loaded sprite image paired with uncompressed VRAM and disk metadata."""

    path: Path
    name: str
    image_rgba: np.ndarray
    width: int
    height: int
    original_mode: str
    bit_depth_per_channel: int
    bits_per_pixel_rgba: int
    raw_vram_bytes: int
    disk_bytes: int
    has_transparency: bool

    def to_metadata_dict(self) -> dict[str, object]:
        """Serialize non-array metadata fields for JSON/Markdown reporting."""
        return {
            "path": str(self.path),
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "original_mode": self.original_mode,
            "bit_depth_per_channel": self.bit_depth_per_channel,
            "bits_per_pixel_rgba": self.bits_per_pixel_rgba,
            "raw_vram_bytes": self.raw_vram_bytes,
            "disk_bytes": self.disk_bytes,
            "has_transparency": self.has_transparency,
        }


def ensure_default_asset(default_path: Path) -> Path:
    """Ensure the default Torgran test sprite exists, generating it if missing."""
    default_path = Path(default_path)
    if default_path.exists():
        return default_path

    # Lazy import to avoid unnecessary dependency when user passes --input
    from assets.generate_placeholder import generate_torgran_sprite

    return generate_torgran_sprite(default_path, size=512)


def _infer_bit_depth(mode: str) -> int:
    """Infer nominal per-channel bit depth from a Pillow image mode string."""
    if "16" in mode:
        return 16
    if mode in ("I", "F"):
        return 32
    if mode == "1":
        return 1
    return 8


def load_sprite(path: str | Path) -> SpriteAsset:
    """Load an image file as 32-bit RGBA and extract baseline VRAM/disk metadata.

    Args:
        path: Filesystem path to the source image (PNG, WebP, TGA, etc.).

    Returns:
        A populated ``SpriteAsset`` instance ready for codec evaluation.
    """
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Input sprite not found: {resolved}")

    disk_bytes = resolved.stat().st_size
    with Image.open(resolved) as img:
        original_mode = img.mode
        bit_depth = _infer_bit_depth(original_mode)
        rgba_img = img.convert("RGBA")
        image_rgba = np.array(rgba_img, dtype=np.uint8)

    height, width, _ = image_rgba.shape
    raw_vram_bytes = int(width * height * 4)
    has_transparency = bool(np.any(image_rgba[:, :, 3] < 255))

    return SpriteAsset(
        path=resolved,
        name=resolved.stem,
        image_rgba=np.ascontiguousarray(image_rgba),
        width=width,
        height=height,
        original_mode=original_mode,
        bit_depth_per_channel=bit_depth,
        bits_per_pixel_rgba=32,
        raw_vram_bytes=raw_vram_bytes,
        disk_bytes=disk_bytes,
        has_transparency=has_transparency,
    )
