"""Milestone 1 verification tests: I/O loading, raw baseline, and reporting."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from main import main as cli_main
from src.codecs.raw_baseline import RawBaselineCodec
from src.pipeline.input_loader import ensure_default_asset, load_sprite
from src.pipeline.output_reporter import write_all_outputs
from src.pipeline.runner import run_benchmark

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPRITE = PROJECT_ROOT / "assets" / "torgran.png"


def test_load_sprite_exact_vram_and_disk_bytes() -> None:
    """Loaded sprite must report exact W * H * 4 RGBA bytes and disk size."""
    sprite_path = ensure_default_asset(DEFAULT_SPRITE)
    asset = load_sprite(sprite_path)

    assert asset.image_rgba.dtype == np.uint8
    assert asset.image_rgba.shape == (asset.height, asset.width, 4)
    assert asset.raw_vram_bytes == asset.width * asset.height * 4
    assert asset.disk_bytes == sprite_path.stat().st_size
    assert asset.bits_per_pixel_rgba == 32


def test_load_sprite_missing_file_raises() -> None:
    """Loading a non-existent path must raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_sprite(PROJECT_ROOT / "assets" / "does_not_exist_12345.png")


def test_raw_baseline_identity_and_exact_byte_accounting() -> None:
    """RawBaselineCodec must be bit-exact (MSE=0, PSNR=inf, SSIM=1.0) and W*H*4 B."""
    sprite_path = ensure_default_asset(DEFAULT_SPRITE)
    asset = load_sprite(sprite_path)

    codec = RawBaselineCodec()
    results = run_benchmark(asset, [codec], iterations=3)
    assert len(results) == 1

    res = results[0]
    expected_bytes = asset.width * asset.height * 4
    assert res.compressed_bytes == expected_bytes
    assert res.memory_breakdown["total_bytes"] == expected_bytes
    assert res.compression_ratio == pytest.approx(1.0)
    assert res.savings_pct == pytest.approx(0.0)
    assert res.iterations == 3
    assert res.encode_ms >= 0.0
    assert res.decode_ms >= 0.0

    # Numerical identity verification
    mse = float(
        np.mean(
            (asset.image_rgba.astype(np.float64) - res.reconstructed_rgba.astype(np.float64)) ** 2
        )
    )
    assert mse == 0.0
    assert math.isinf(res.psnr_db)
    assert res.ssim == 1.0
    assert np.array_equal(asset.image_rgba, res.reconstructed_rgba)

    # Deterministic SHA-256 checksum parity
    src_sha = hashlib.sha256(asset.image_rgba.tobytes()).hexdigest()
    rec_sha = hashlib.sha256(res.reconstructed_rgba.tobytes()).hexdigest()
    assert src_sha == rec_sha


def test_runner_rejects_invalid_iterations() -> None:
    """run_benchmark must reject iterations < 1."""
    asset = load_sprite(ensure_default_asset(DEFAULT_SPRITE))
    with pytest.raises(ValueError, match="iterations"):
        run_benchmark(asset, [RawBaselineCodec()], iterations=0)


def test_output_reporter_creates_all_artifacts(tmp_path: Path) -> None:
    """Output reporter must produce comparison_grid.png, report.md, and metrics.json."""
    asset = load_sprite(ensure_default_asset(DEFAULT_SPRITE))
    results = run_benchmark(asset, [RawBaselineCodec()], iterations=2)

    out_dir = write_all_outputs(asset, results, tmp_path)
    assert out_dir.exists()

    grid_path = out_dir / "comparison_grid.png"
    md_path = out_dir / "benchmark_report.md"
    json_path = out_dir / "metrics.json"

    assert grid_path.exists() and grid_path.stat().st_size > 0
    assert md_path.exists() and md_path.stat().st_size > 0
    assert json_path.exists() and json_path.stat().st_size > 0

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["asset"]["raw_vram_bytes"] == asset.width * asset.height * 4
    assert len(data["results"]) == 1
    entry = data["results"][0]
    assert entry["codec_slug"] == "raw"
    assert entry["compressed_bytes"] == asset.width * asset.height * 4
    assert entry["psnr_db"] == "inf"
    assert entry["ssim"] == 1.0
    assert entry["iterations"] == 2


def test_cli_blueprint_signature_raw(tmp_path: Path) -> None:
    """CLI must support blueprint flags: --input, --codec raw, --iterations, --output."""
    exit_code = cli_main(
        [
            "--input",
            str(ensure_default_asset(DEFAULT_SPRITE)),
            "--codec",
            "raw",
            "--iterations",
            "2",
            "--output",
            str(tmp_path),
        ]
    )
    assert exit_code == 0
    run_dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    assert (run_dirs[0] / "metrics.json").exists()
