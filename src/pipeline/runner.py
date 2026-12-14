"""Benchmark execution engine: times codecs and computes PSNR/SSIM metrics."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.codecs.base_codec import BaseSpriteCodec
from src.pipeline.input_loader import SpriteAsset


@dataclass
class BenchmarkResult:
    """Complete timing, memory, and visual-quality result for a single codec."""

    codec_name: str
    codec_slug: str
    description: str
    tradeoffs: str
    best_for: str
    raw_vram_bytes: int
    compressed_bytes: int
    compression_ratio: float
    savings_pct: float
    psnr_db: float
    ssim: float
    encode_ms: float
    decode_ms: float
    iterations: int
    memory_breakdown: dict[str, Any]
    reconstructed_rgba: np.ndarray

    def to_metrics_dict(self) -> dict[str, Any]:
        """Serialize scalar benchmark metrics (excluding the pixel array) for JSON."""
        psnr_val: float | str = (
            "inf" if np.isinf(self.psnr_db) else round(float(self.psnr_db), 3)
        )
        return {
            "codec_name": self.codec_name,
            "codec_slug": self.codec_slug,
            "raw_vram_bytes": self.raw_vram_bytes,
            "compressed_bytes": self.compressed_bytes,
            "compression_ratio": round(float(self.compression_ratio), 3),
            "savings_pct": round(float(self.savings_pct), 2),
            "psnr_db": psnr_val,
            "ssim": round(float(self.ssim), 5),
            "encode_ms": round(float(self.encode_ms), 3),
            "decode_ms": round(float(self.decode_ms), 3),
            "iterations": int(self.iterations),
            "memory_breakdown": self.memory_breakdown,
            "tradeoffs": self.tradeoffs,
            "best_for": self.best_for,
        }


def _compute_quality_metrics(
    reference_rgba: np.ndarray,
    reconstructed_rgba: np.ndarray,
) -> tuple[float, float]:
    """Compute PSNR (dB) and SSIM [0.0, 1.0] between two RGBA uint8 arrays."""
    if np.array_equal(reference_rgba, reconstructed_rgba):
        return float("inf"), 1.0

    psnr_val = float(
        peak_signal_noise_ratio(
            reference_rgba,
            reconstructed_rgba,
            data_range=255,
        )
    )
    min_dim = min(reference_rgba.shape[0], reference_rgba.shape[1])
    win_size = min(7, min_dim if min_dim % 2 == 1 else max(3, min_dim - 1))
    ssim_val = float(
        structural_similarity(
            reference_rgba,
            reconstructed_rgba,
            channel_axis=2,
            data_range=255,
            win_size=win_size,
        )
    )
    return psnr_val, float(np.clip(ssim_val, 0.0, 1.0))


def run_benchmark(
    asset: SpriteAsset,
    codecs: Sequence[BaseSpriteCodec],
    iterations: int = 10,
) -> list[BenchmarkResult]:
    """Run every codec on ``asset`` and collect timing, memory, and quality results.

    Performs one untimed warm-up pass per codec, then averages encode/decode
    wall-clock latency across ``iterations`` runs using ``time.perf_counter()``.

    Args:
        asset: Loaded source sprite asset.
        codecs: Ordered sequence of ``BaseSpriteCodec`` instances to evaluate.
        iterations: Number of timed iterations to average (default: 10).

    Returns:
        List of ``BenchmarkResult`` objects in execution order.
    """
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations}")

    results: list[BenchmarkResult] = []
    src = asset.image_rgba
    raw_bytes = asset.raw_vram_bytes

    for codec in codecs:
        # Discard one warm-up run to stabilize CPU caches and allocator state
        encoded = codec.encode(src)
        reconstructed = codec.decode(encoded)

        encode_total_s = 0.0
        decode_total_s = 0.0
        for _ in range(iterations):
            t0 = time.perf_counter()
            encoded = codec.encode(src)
            encode_total_s += time.perf_counter() - t0

            t1 = time.perf_counter()
            reconstructed = codec.decode(encoded)
            decode_total_s += time.perf_counter() - t1

        encode_ms = (encode_total_s / iterations) * 1000.0
        decode_ms = (decode_total_s / iterations) * 1000.0

        if reconstructed.shape != src.shape:
            raise ValueError(
                f"Codec '{codec.slug}' returned shape {reconstructed.shape}, "
                f"expected {src.shape}"
            )

        breakdown = codec.get_memory_breakdown()
        compressed_bytes = int(breakdown["total_bytes"])
        ratio = raw_bytes / max(1, compressed_bytes)
        savings_pct = (1.0 - (compressed_bytes / max(1, raw_bytes))) * 100.0
        psnr_db, ssim = _compute_quality_metrics(src, reconstructed)

        results.append(
            BenchmarkResult(
                codec_name=codec.name,
                codec_slug=codec.slug,
                description=codec.description,
                tradeoffs=codec.tradeoffs,
                best_for=codec.best_for,
                raw_vram_bytes=raw_bytes,
                compressed_bytes=compressed_bytes,
                compression_ratio=ratio,
                savings_pct=savings_pct,
                psnr_db=psnr_db,
                ssim=ssim,
                encode_ms=encode_ms,
                decode_ms=decode_ms,
                iterations=iterations,
                memory_breakdown=breakdown,
                reconstructed_rgba=reconstructed,
            )
        )

    return results
