"""Milestone 3 verification tests: 2D DCT-II and KTX2 hardware block codecs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from main import main as cli_main
from src.codecs.dct_wavelet import DCTWaveletCodec, dct_roundtrip_plane
from src.codecs.ktx2_hardware import (
    KTX2_HEADER_BYTES,
    KTX2_IDENTIFIER,
    SUPPORTED_FORMATS,
    KTX2HardwareCodec,
)
from src.pipeline.input_loader import ensure_default_asset, load_sprite
from src.pipeline.runner import run_benchmark

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPRITE = PROJECT_ROOT / "assets" / "torgran.png"


def test_dct_idct_orthogonality_within_1_lsb() -> None:
    """Unquantized 8x8 DCT-II -> IDCT-II must reconstruct within ±1 LSB per channel."""
    asset = load_sprite(ensure_default_asset(DEFAULT_SPRITE))
    for ch in range(3):
        plane = asset.image_rgba[:, :, ch]
        rec = dct_roundtrip_plane(plane)
        max_err = float(np.max(np.abs(rec - plane.astype(np.float32))))
        assert max_err <= 1.0, f"Channel {ch} exceeded 1 LSB tolerance: max_err={max_err}"


def test_dct_quality_scaling_and_memory_breakdown() -> None:
    """Higher DCT quality must improve PSNR and account strictly for all byte planes."""
    asset = load_sprite(ensure_default_asset(DEFAULT_SPRITE))

    low = DCTWaveletCodec(quality=25)
    high = DCTWaveletCodec(quality=90)
    res_low, res_high = run_benchmark(asset, [low, high], iterations=2)

    assert res_low.reconstructed_rgba.shape == asset.image_rgba.shape
    assert res_high.reconstructed_rgba.shape == asset.image_rgba.shape
    assert sum(res_low.memory_breakdown["components"].values()) == res_low.compressed_bytes
    assert sum(res_high.memory_breakdown["components"].values()) == res_high.compressed_bytes

    assert res_high.psnr_db > res_low.psnr_db
    assert res_high.compressed_bytes >= res_low.compressed_bytes


def test_dct_handles_odd_dimensions() -> None:
    """DCT codec must pad odd dimensions to multiples of 16 and crop cleanly on decode."""
    rng = np.random.default_rng(99)
    odd_img = rng.integers(0, 256, size=(75, 51, 4), dtype=np.uint8)
    codec = DCTWaveletCodec(quality=75)

    rec = codec.decode(codec.encode(odd_img))
    assert rec.shape == odd_img.shape
    assert rec.dtype == np.uint8


@pytest.mark.parametrize("fmt", list(SUPPORTED_FORMATS.keys()))
def test_ktx2_fixed_bitrate_math_and_header(fmt: str) -> None:
    """KTX2 wrapper must emit valid magic header and exact 128-bit block byte count."""
    asset = load_sprite(ensure_default_asset(DEFAULT_SPRITE))
    codec = KTX2HardwareCodec(fmt=fmt)
    bw, bh, _, _ = SUPPORTED_FORMATS[fmt]

    payload = codec.encode(asset.image_rgba)
    rec = codec.decode(payload)
    bd = codec.get_memory_breakdown()

    assert payload["header"].startswith(KTX2_IDENTIFIER)
    assert len(payload["header"]) == KTX2_HEADER_BYTES
    assert rec.shape == asset.image_rgba.shape
    assert rec.dtype == np.uint8

    expected_blocks = math.ceil(asset.height / bh) * math.ceil(asset.width / bw)
    expected_total = expected_blocks * 16 + KTX2_HEADER_BYTES
    assert bd["total_bytes"] == expected_total
    assert sum(bd["components"].values()) == expected_total


def test_ktx2_bc7_quality_target() -> None:
    """KTX2 BC7 mode must achieve PSNR > 38 dB on torgran.png."""
    asset = load_sprite(ensure_default_asset(DEFAULT_SPRITE))
    codec = KTX2HardwareCodec(fmt="BC7")
    res = run_benchmark(asset, [codec], iterations=2)[0]

    assert res.psnr_db > 38.0
    assert res.compression_ratio == pytest.approx(asset.raw_vram_bytes / res.compressed_bytes)


def test_cli_blueprint_flags_dct_and_ktx2(tmp_path: Path) -> None:
    """CLI must support blueprint M3 flags: --codec dct --quality 75 and --codec ktx2 --format BC7."""
    sprite = str(ensure_default_asset(DEFAULT_SPRITE))

    rc_dct = cli_main(
        ["--input", sprite, "--codec", "dct", "--quality", "75", "--iterations", "2", "--output", str(tmp_path / "dct")]
    )
    rc_ktx = cli_main(
        ["--input", sprite, "--codec", "ktx2", "--format", "BC7", "--iterations", "2", "--output", str(tmp_path / "ktx2")]
    )
    assert rc_dct == 0
    assert rc_ktx == 0
