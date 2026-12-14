"""Disk/perceptual buffer codec benchmarks (WebP and lossless PNG)."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image

from .base_codec import BaseSpriteCodec


class WebPDiskCodec(BaseSpriteCodec):
    """Perceptual WebP in-memory buffer codec for disk/RAM comparison."""

    name = "WebP (Perceptual)"
    slug = "webp"
    description = (
        "Encodes the RGBA sprite into an in-memory WebP bitstream using Pillow "
        "to benchmark modern perceptual disk/download codecs against GPU-ready "
        "in-memory formats."
    )
    tradeoffs = (
        "Excellent compression ratio and strong visual quality for storage and "
        "network streaming, but requires full CPU/entropy decoding into raw RGBA "
        "before the GPU can sample it as a texture."
    )
    best_for = (
        "Asset distribution, patch downloads, web builds, and cold storage on "
        "disk where decode happens once during level loading."
    )

    def __init__(self, quality: int = 80, lossless: bool = False) -> None:
        self.quality = int(quality)
        self.lossless = bool(lossless)
        label = "lossless" if self.lossless else f"q={self.quality}"
        self.name = f"WebP ({label})"
        self._buffer_bytes: int = 0
        self._shape: tuple[int, int] = (0, 0)

    def encode(self, image_array: np.ndarray) -> bytes:
        """Encode RGBA array to an in-memory WebP byte buffer."""
        rgba = self._validate_rgba(image_array)
        self._shape = rgba.shape[:2]
        img = Image.fromarray(rgba, mode="RGBA")
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=self.quality, lossless=self.lossless, method=4)
        data = buf.getvalue()
        self._buffer_bytes = len(data)
        return data

    def decode(self, compressed_data: bytes) -> np.ndarray:
        """Decode an in-memory WebP byte buffer back to RGBA uint8."""
        buf = io.BytesIO(compressed_data)
        with Image.open(buf) as img:
            return np.array(img.convert("RGBA"), dtype=np.uint8)

    def get_memory_breakdown(self) -> dict[str, Any]:
        """Return exact encoded WebP bitstream buffer size."""
        mode_str = "lossless" if self.lossless else f"q={self.quality}"
        return {
            "total_bytes": self._buffer_bytes,
            "components": {
                f"WebP Bitstream ({mode_str})": self._buffer_bytes,
            },
            "layout_summary": f"Compressed WebP stream ({mode_str})",
            "formula": f"len(webp_bytes[{mode_str}]) = {self._buffer_bytes:,} B",
        }


class PNGDiskCodec(BaseSpriteCodec):
    """Lossless PNG in-memory buffer codec for reference comparison."""

    name = "PNG (Lossless)"
    slug = "png"
    description = (
        "Encodes the RGBA sprite into an optimized lossless PNG byte buffer "
        "(DEFLATE + scanline filtering) as a standard disk-size reference."
    )
    tradeoffs = (
        "Perfect bit-exact reconstruction, but still expands to full 32-bit RGBA "
        "in GPU VRAM once decoded and is typically larger than perceptual WebP."
    )
    best_for = (
        "Source art archives, UI elements requiring bit-exact alpha/color, and "
        "build-pipeline intermediates before GPU texture cooking."
    )

    def __init__(self, compress_level: int = 6) -> None:
        self.compress_level = int(compress_level)
        self._buffer_bytes: int = 0

    def encode(self, image_array: np.ndarray) -> bytes:
        """Encode RGBA array to an in-memory PNG byte buffer."""
        rgba = self._validate_rgba(image_array)
        img = Image.fromarray(rgba, mode="RGBA")
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True, compress_level=self.compress_level)
        data = buf.getvalue()
        self._buffer_bytes = len(data)
        return data

    def decode(self, compressed_data: bytes) -> np.ndarray:
        """Decode an in-memory PNG byte buffer back to RGBA uint8."""
        buf = io.BytesIO(compressed_data)
        with Image.open(buf) as img:
            return np.array(img.convert("RGBA"), dtype=np.uint8)

    def get_memory_breakdown(self) -> dict[str, Any]:
        """Return exact encoded PNG bitstream buffer size."""
        return {
            "total_bytes": self._buffer_bytes,
            "components": {
                "PNG DEFLATE Stream": self._buffer_bytes,
            },
            "layout_summary": f"Lossless PNG stream (lvl={self.compress_level})",
            "formula": f"len(png_bytes[lvl={self.compress_level}]) = {self._buffer_bytes:,} B",
        }
