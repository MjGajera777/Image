"""Signed Distance Field (MSDF/SDF) edge-distance compression codec."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from .base_codec import BaseSpriteCodec


class MSDFEdgeCodec(BaseSpriteCodec):
    """Edge-distance compression via a tiny downsampled Signed Distance Field.

    Computes the Euclidean signed distance field of the sprite's alpha silhouette,
    downsamples it alongside a low-resolution RGB color field, and reconstructs
    razor-sharp edges via smoothstep thresholding on the upsampled SDF.
    """

    name = "MSDF Edge Field"
    slug = "msdf"
    description = (
        "Encodes the sprite silhouette as a tiny Euclidean Signed Distance Field "
        "(SDF) stored in int8 paired with a heavily downsampled RGB color field, "
        "then reconstructs crisp edges via smoothstep thresholding."
    )
    tradeoffs = (
        "Extreme memory savings (often 40x-64x smaller) with resolution-independent, "
        "razor-sharp outer silhouettes and UI edges. Heavily blurs or discards fine "
        "interior texture details (armor engravings, face features, brushwork)."
    )
    best_for = (
        "Vector-like UI icons, glyphs, skill badges, crisp logos, hit-mask silhouettes, "
        "and stylized flat-shaded props viewed at variable zoom levels."
    )

    def __init__(
        self,
        downsample_factor: int = 8,
        spread_pixels: float = 16.0,
        edge_softness: float = 0.08,
    ) -> None:
        if downsample_factor < 2:
            raise ValueError("downsample_factor must be >= 2")
        self.downsample_factor = int(downsample_factor)
        self.spread_pixels = float(spread_pixels)
        self.edge_softness = float(edge_softness)
        self.name = f"MSDF Edge (1/{self.downsample_factor}x grid)"

        self._header_bytes: int = 8
        self._sdf_bytes: int = 0
        self._color_bytes: int = 0
        self._grid_shape: tuple[int, int] = (0, 0)

    def encode(self, image_array: np.ndarray) -> dict[str, Any]:
        """Compute, normalize, and downsample the SDF and associated RGB field."""
        rgba = self._validate_rgba(image_array)
        h, w, _ = rgba.shape
        gh = max(2, h // self.downsample_factor)
        gw = max(2, w // self.downsample_factor)

        alpha = rgba[:, :, 3]
        inside = alpha >= 128

        # Exact Euclidean signed distance: positive inside, negative outside
        dist_in = distance_transform_edt(inside)
        dist_out = distance_transform_edt(~inside)
        sdf = (dist_in - dist_out) / self.spread_pixels
        sdf = np.clip(sdf, -1.0, 1.0)

        # Quantize SDF to int8 [-127, 127] and downsample
        sdf_i8 = np.rint(sdf * 127.0).astype(np.int8)
        sdf_u8 = np.clip(sdf_i8.astype(np.int16) + 128, 0, 255).astype(np.uint8)
        sdf_pil = Image.fromarray(sdf_u8, mode="L")
        sdf_small_u8 = np.array(sdf_pil.resize((gw, gh), resample=Image.Resampling.BILINEAR))
        sdf_small_i8 = (sdf_small_u8.astype(np.int16) - 128).clip(-127, 127).astype(np.int8)

        # Low-res RGB color field (pre-fill transparent background with edge colors via weighting)
        rgb_small = np.array(
            Image.fromarray(rgba[:, :, :3], mode="RGB").resize(
                (gw, gh), resample=Image.Resampling.AREA if hasattr(Image.Resampling, "AREA") else Image.Resampling.BOX
            ),
            dtype=np.uint8,
        )

        self._grid_shape = (gh, gw)
        self._sdf_bytes = int(sdf_small_i8.nbytes)
        self._color_bytes = int(rgb_small.nbytes)
        self._header_bytes = 8

        return {
            "width": w,
            "height": h,
            "sdf_grid": sdf_small_i8,
            "rgb_grid": rgb_small,
        }

    def decode(self, compressed_data: dict[str, Any]) -> np.ndarray:
        """Upsample the SDF & RGB grids and apply smoothstep thresholding to alpha."""
        h = int(compressed_data["height"])
        w = int(compressed_data["width"])
        sdf_grid: np.ndarray = compressed_data["sdf_grid"]
        rgb_grid: np.ndarray = compressed_data["rgb_grid"]

        # Upsample SDF smoothly via bicubic interpolation
        sdf_u8 = (sdf_grid.astype(np.int16) + 128).clip(0, 255).astype(np.uint8)
        sdf_up_u8 = np.array(
            Image.fromarray(sdf_u8, mode="L").resize((w, h), resample=Image.Resampling.BICUBIC),
            dtype=np.float32,
        )
        sdf_up = (sdf_up_u8 - 128.0) / 127.0

        # Smoothstep edge reconstruction around the zero-crossing
        e0, e1 = -self.edge_softness, self.edge_softness
        t = np.clip((sdf_up - e0) / max(1e-6, (e1 - e0)), 0.0, 1.0)
        smooth_alpha = t * t * (3.0 - 2.0 * t)
        alpha_out = np.rint(smooth_alpha * 255.0).astype(np.uint8)

        # Upsample low-res RGB color field
        rgb_up = np.array(
            Image.fromarray(rgb_grid, mode="RGB").resize((w, h), resample=Image.Resampling.BICUBIC),
            dtype=np.uint8,
        )

        # Zero RGB strictly outside transparent silhouette for clean comparison
        mask = alpha_out > 0
        rgb_up = np.where(mask[:, :, None], rgb_up, 0).astype(np.uint8)

        return np.dstack([rgb_up, alpha_out])

    def get_memory_breakdown(self) -> dict[str, Any]:
        """Return exact RAM bytes for the SDF grid, RGB color grid, and header."""
        gh, gw = self._grid_shape
        total = self._sdf_bytes + self._color_bytes + self._header_bytes
        return {
            "total_bytes": total,
            "components": {
                "SDF Distance Grid (int8)": self._sdf_bytes,
                "Low-Res RGB Grid": self._color_bytes,
                "Header": self._header_bytes,
            },
            "layout_summary": f"SDF {gw}x{gh}x1B + RGB {gw}x{gh}x3B",
            "formula": (
                f"{gw}*{gh}*1 (SDF) + {gw}*{gh}*3 (RGB) + {self._header_bytes} (hdr) "
                f"= {total:,} B"
            ),
        }
