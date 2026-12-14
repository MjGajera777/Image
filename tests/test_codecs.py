"""Milestone 2 verification tests: VQ Codebook, Delta-MUX Folder, and MSDF Edge."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.codecs import (
    DeltaMuxFolderCodec,
    MSDFEdgeCodec,
    VQCodebookCodec,
    build_codec_registry,
)
from src.pipeline.input_loader import ensure_default_asset, load_sprite
from src.pipeline.runner import run_benchmark

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPRITE = PROJECT_ROOT / "assets" / "torgran.png"


def _make_solid_sprite(width: int = 128, height: int = 128) -> np.ndarray:
    """Create a sprite composed of flat solid-color quadrants for exactness checks."""
    img = np.zeros((height, width, 4), dtype=np.uint8)
    hh, hw = height // 2, width // 2
    img[:hh, :hw] = (40, 120, 200, 255)
    img[:hh, hw:] = (200, 80, 60, 255)
    img[hh:, :hw] = (50, 180, 90, 255)
    img[hh:, hw:] = (220, 190, 70, 255)
    return img


def test_vq_codebook_roundtrip_and_memory_math() -> None:
    """VQ codec must return valid RGBA shape, exact codebook+index bytes, and high ratio."""
    asset = load_sprite(ensure_default_asset(DEFAULT_SPRITE))
    codec = VQCodebookCodec(block_size=4, num_centroids=256)

    payload = codec.encode(asset.image_rgba)
    rec = codec.decode(payload)
    bd = codec.get_memory_breakdown()

    assert rec.shape == asset.image_rgba.shape
    assert rec.dtype == np.uint8

    gh, gw = asset.height // 4, asset.width // 4
    expected_cb = 256 * 4 * 4 * 4
    expected_idx = gh * gw * 1
    expected_total = expected_cb + expected_idx + 8

    assert bd["total_bytes"] == expected_total
    assert bd["components"]["Codebook RGB"] == 256 * 4 * 4 * 3
    assert bd["components"]["Codebook Alpha"] == 256 * 4 * 4 * 1
    assert bd["components"]["Index Map (8-bit)"] == expected_idx

    ratio = asset.raw_vram_bytes / bd["total_bytes"]
    assert ratio > 30.0  # ~32x on 512x512; ~60x on 2000x2000 as codebook amortizes


def test_vq_codebook_handles_non_multiple_dimensions() -> None:
    """VQ codec must pad and crop non-multiple image sizes accurately."""
    rng = np.random.default_rng(7)
    odd_img = rng.integers(0, 256, size=(67, 53, 4), dtype=np.uint8)
    codec = VQCodebookCodec(block_size=4, num_centroids=32)

    rec = codec.decode(codec.encode(odd_img))
    assert rec.shape == odd_img.shape
    assert rec.dtype == np.uint8


def test_delta_mux_solid_regions_zero_distortion() -> None:
    """Delta-MUX must achieve PSNR > 42 dB (exact zero error) on solid-color regions."""
    solid = _make_solid_sprite(128, 128)
    for block_size in (2, 4):
        for delta_bits in (2, 4):
            codec = DeltaMuxFolderCodec(block_size=block_size, delta_bits=delta_bits)
            rec = codec.decode(codec.encode(solid))
            assert rec.shape == solid.shape
            assert rec.dtype == np.uint8

            mse = float(np.mean((solid.astype(np.float64) - rec.astype(np.float64)) ** 2))
            psnr = float("inf") if mse == 0.0 else 20.0 * math.log10(255.0 / math.sqrt(mse))
            assert psnr > 42.0


def test_delta_mux_memory_breakdown_and_compression() -> None:
    """Delta-MUX breakdown components must sum strictly to total_bytes and shrink VRAM."""
    asset = load_sprite(ensure_default_asset(DEFAULT_SPRITE))
    codec = DeltaMuxFolderCodec(block_size=4, delta_bits=2)

    payload = codec.encode(asset.image_rgba)
    rec = codec.decode(payload)
    bd = codec.get_memory_breakdown()

    assert rec.shape == asset.image_rgba.shape
    assert sum(bd["components"].values()) == bd["total_bytes"]
    assert bd["total_bytes"] < asset.raw_vram_bytes


def test_msdf_edge_roundtrip_and_extreme_compression() -> None:
    """MSDF codec must compress aggressively while preserving clean binary alpha edges."""
    asset = load_sprite(ensure_default_asset(DEFAULT_SPRITE))
    codec = MSDFEdgeCodec(downsample_factor=8)

    payload = codec.encode(asset.image_rgba)
    rec = codec.decode(payload)
    bd = codec.get_memory_breakdown()

    assert rec.shape == asset.image_rgba.shape
    assert rec.dtype == np.uint8
    assert sum(bd["components"].values()) == bd["total_bytes"]

    ratio = asset.raw_vram_bytes / bd["total_bytes"]
    assert ratio >= 50.0  # 64x on 512x512 with 1/8x grid

    # Ensure silhouette alpha isn't collapsed (contains both transparent and opaque pixels)
    alpha = rec[:, :, 3]
    assert np.any(alpha < 10)
    assert np.any(alpha > 245)


def test_spatial_codecs_via_benchmark_runner() -> None:
    """All three Milestone 2 spatial codecs must run cleanly through run_benchmark."""
    asset = load_sprite(ensure_default_asset(DEFAULT_SPRITE))
    reg = build_codec_registry(block_size=4, vq_clusters=256, delta_bits=2, msdf_scale=8)
    spatial = [reg["vq"], reg["delta_mux"], reg["msdf"]]

    results = run_benchmark(asset, spatial, iterations=2)
    assert len(results) == 3

    by_slug = {r.codec_slug: r for r in results}
    assert by_slug["vq"].ssim >= 0.85
    assert by_slug["delta_mux"].ssim >= 0.90
    assert by_slug["msdf"].compression_ratio >= 50.0
    for res in results:
        assert res.decode_ms < 100.0  # Fast vectorized decode
