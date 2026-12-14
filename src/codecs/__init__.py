"""Sprite compression codecs and pluggable codec registry."""

from __future__ import annotations

from typing import Any

from .base_codec import BaseSpriteCodec
from .dct_wavelet import DCTWaveletCodec
from .delta_mux_folder import DeltaMuxFolderCodec
from .ktx2_hardware import KTX2HardwareCodec
from .msdf_edge import MSDFEdgeCodec
from .raw_baseline import RawBaselineCodec
from .vq_codebook import VQCodebookCodec
from .webp_avif_disk import PNGDiskCodec, WebPDiskCodec

AVAILABLE_CODEC_SLUGS: tuple[str, ...] = (
    "raw",
    "vq",
    "delta_mux",
    "msdf",
    "dct",
    "ktx2",
    "webp",
    "png",
)


def build_codec_registry(
    block_size: int = 4,
    vq_clusters: int = 256,
    delta_bits: int = 2,
    msdf_scale: int = 8,
    dct_quality: int = 75,
    ktx2_format: str = "BC7",
    webp_quality: int = 80,
) -> dict[str, BaseSpriteCodec]:
    """Instantiate all registered codecs with the given CLI hyperparameters."""
    return {
        "raw": RawBaselineCodec(),
        "vq": VQCodebookCodec(block_size=block_size, num_centroids=vq_clusters),
        "delta_mux": DeltaMuxFolderCodec(
            block_size=block_size if block_size in (2, 4, 8) else 4,
            delta_bits=delta_bits,
        ),
        "msdf": MSDFEdgeCodec(downsample_factor=msdf_scale),
        "dct": DCTWaveletCodec(quality=dct_quality),
        "ktx2": KTX2HardwareCodec(fmt=ktx2_format),
        "webp": WebPDiskCodec(quality=webp_quality),
        "png": PNGDiskCodec(),
    }


__all__ = [
    "AVAILABLE_CODEC_SLUGS",
    "BaseSpriteCodec",
    "DCTWaveletCodec",
    "DeltaMuxFolderCodec",
    "KTX2HardwareCodec",
    "MSDFEdgeCodec",
    "PNGDiskCodec",
    "RawBaselineCodec",
    "VQCodebookCodec",
    "WebPDiskCodec",
    "build_codec_registry",
]
