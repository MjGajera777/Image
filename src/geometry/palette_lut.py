"""Grayscale luminance + Palette Look-Up Table (LUT) texture decoupler."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PaletteLUTResult:
    """Decoupled 8-bit luminance index texture and 1D RGBA palette LUT."""

    index_map: np.ndarray     # Shape: (H, W), uint8
    alpha_map: np.ndarray     # Shape: (H, W), uint8
    palette_lut: np.ndarray   # Shape: (1, lut_size, 4), uint8
    lut_size: int

    @property
    def total_bytes(self) -> int:
        """Combined VRAM footprint for index + LUT + alpha textures."""
        return int(self.index_map.nbytes + self.palette_lut.nbytes + self.alpha_map.nbytes)


def extract_palette_lut(
    image_rgba: np.ndarray,
    lut_size: int = 256,
) -> PaletteLUTResult:
    """Decompose an RGBA sprite into a luminance index map and 1D RGBA Palette LUT.

    Computes ``L(x, y) = round(0.299R + 0.587G + 0.114B)``, maps luminance into
    ``lut_size`` buckets (256 or 16), and computes the representative RGBA swatch
    per bucket from opaque foreground texels.
    """
    if image_rgba.ndim != 3 or image_rgba.shape[2] != 4:
        raise ValueError(f"Expected RGBA image (H, W, 4), got {image_rgba.shape}")
    if lut_size not in (16, 256):
        raise ValueError("lut_size must be 16 or 256")

    rgb = image_rgba[:, :, :3].astype(np.float32)
    alpha = image_rgba[:, :, 3]
    luma = np.clip(
        np.rint(0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]),
        0,
        255,
    ).astype(np.uint8)

    if lut_size == 16:
        index_map = (luma >> 4).astype(np.uint8)
    else:
        index_map = luma

    palette = np.zeros((1, lut_size, 4), dtype=np.uint8)
    opaque = alpha > 16

    for bucket in range(lut_size):
        mask = (index_map == bucket) & opaque
        if np.any(mask):
            mean_rgb = np.clip(np.rint(rgb[mask].mean(axis=0)), 0, 255).astype(np.uint8)
            palette[0, bucket, :3] = mean_rgb
            palette[0, bucket, 3] = 255
        else:
            # Sensible grayscale fallback for empty luminance bins
            val = int(round((bucket / max(1, lut_size - 1)) * 255))
            palette[0, bucket, :3] = val
            palette[0, bucket, 3] = 255

    return PaletteLUTResult(
        index_map=np.ascontiguousarray(index_map),
        alpha_map=np.ascontiguousarray(alpha),
        palette_lut=palette,
        lut_size=lut_size,
    )


def reconstruct_from_lut(
    index_map: np.ndarray,
    palette_lut: np.ndarray,
    alpha_map: np.ndarray | None = None,
) -> np.ndarray:
    """Reconstruct RGBA image from an index texture and 1D palette LUT.

    Mirrors the GLSL fragment shader lookup:
    ``vec4 final_color = texture(u_palette_lut, vec2(index, 0.5));``
    """
    row = palette_lut[0]  # (lut_size, 4)
    rgb = row[index_map, :3]
    if alpha_map is None:
        alpha = row[index_map, 3]
    else:
        alpha = alpha_map
    return np.ascontiguousarray(np.dstack([rgb, alpha]).astype(np.uint8))


def tint_palette_lut(palette_lut: np.ndarray, rgb_scale: tuple[float, float, float]) -> np.ndarray:
    """Produce a recolored skin-swap LUT variant without touching the base index texture."""
    out = palette_lut.copy().astype(np.float32)
    out[0, :, 0] *= rgb_scale[0]
    out[0, :, 1] *= rgb_scale[1]
    out[0, :, 2] *= rgb_scale[2]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
