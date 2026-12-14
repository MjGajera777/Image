"""Uncompressed 32-bit RGBA baseline codec."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base_codec import BaseSpriteCodec


class RawBaselineCodec(BaseSpriteCodec):
    """Stores pixels verbatim as a flat 32-bit RGBA buffer (zero compression)."""

    name = "Raw RGBA Baseline"
    slug = "raw"
    description = (
        "Uncompressed 32-bit RGBA pixel buffer directly mirroring how standard "
        "uncompressed textures reside in GPU VRAM."
    )
    tradeoffs = (
        "Zero quality loss and instantaneous encode/decode, but consumes the "
        "maximum possible VRAM (4 bytes per pixel) with no spatial or palette reuse."
    )
    best_for = (
        "Reference quality ceiling, tiny UI icons (<64x64), or render targets "
        "requiring frequent per-pixel CPU/GPU read-modify-write access."
    )

    def __init__(self) -> None:
        self._last_shape: tuple[int, int] = (0, 0)
        self._total_bytes: int = 0

    def encode(self, image_array: np.ndarray) -> dict[str, Any]:
        """Copy raw RGBA bytes into a contiguous byte buffer."""
        rgba = self._validate_rgba(image_array)
        h, w, _ = rgba.shape
        raw_bytes = rgba.tobytes()
        self._last_shape = (h, w)
        self._total_bytes = len(raw_bytes)
        return {"width": w, "height": h, "data": raw_bytes}

    def decode(self, compressed_data: dict[str, Any]) -> np.ndarray:
        """Restore the RGBA array verbatim from the raw byte buffer."""
        h = int(compressed_data["height"])
        w = int(compressed_data["width"])
        raw_bytes = compressed_data["data"]
        return np.frombuffer(raw_bytes, dtype=np.uint8).reshape((h, w, 4)).copy()

    def get_memory_breakdown(self) -> dict[str, Any]:
        """Return exact uncompressed VRAM footprint."""
        h, w = self._last_shape
        return {
            "total_bytes": self._total_bytes,
            "components": {
                "RGBA Pixel Buffer": self._total_bytes,
            },
            "layout_summary": f"Flat {w}x{h}x4B uint8 RGBA",
            "formula": f"{w} * {h} * 4 = {self._total_bytes:,} B",
        }
