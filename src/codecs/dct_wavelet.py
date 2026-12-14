"""Block-based 2D DCT-II (YCbCr 4:2:0 + JPEG quantization + Zig-Zag RLE) codec."""

from __future__ import annotations

import math
import zlib
from typing import Any

import numpy as np
from scipy.fft import dctn, idctn

from .base_codec import BaseSpriteCodec

# Standard ITU-T T.81 (JPEG) luminance quantization table
_Q_LUMA = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float32,
)

# Standard ITU-T T.81 (JPEG) chrominance quantization table
_Q_CHROMA = np.array(
    [
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
    ],
    dtype=np.float32,
)

# Standard 8x8 JPEG zig-zag scan indices (flattened row-major positions)
_ZIGZAG_ORDER = np.array(
    [
        0, 1, 8, 16, 9, 2, 3, 10,
        17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63,
    ],
    dtype=np.int32,
)


def _scale_q_matrix(base_q: np.ndarray, quality: int) -> np.ndarray:
    """Apply standard libjpeg quality scaling to an 8x8 quantization matrix."""
    q = max(1, min(100, int(quality)))
    scale = (5000.0 / q) if q < 50 else (200.0 - 2.0 * q)
    scaled = np.floor((base_q * scale + 50.0) / 100.0)
    return np.clip(scaled, 1.0, 255.0).astype(np.float32)


def _rgb_to_ycbcr(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert uint8 RGB to float32 ITU-R BT.601 YCbCr planes."""
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return y, cb, cr


def _ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """Convert float32 ITU-R BT.601 YCbCr planes back to uint8 RGB."""
    cb_c = cb - 128.0
    cr_c = cr - 128.0
    r = y + 1.402 * cr_c
    g = y - 0.344136 * cb_c - 0.714136 * cr_c
    b = y + 1.772 * cb_c
    return np.clip(np.rint(np.stack([r, g, b], axis=2)), 0, 255).astype(np.uint8)


def _block_dct2(plane: np.ndarray, q_matrix: np.ndarray) -> np.ndarray:
    """Tile a 2D plane into 8x8 blocks, run orthogonal DCT-II, and quantize."""
    h, w = plane.shape
    gh, gw = h // 8, w // 8
    blocks = plane.reshape(gh, 8, gw, 8).transpose(0, 2, 1, 3) - 128.0
    coeffs = dctn(blocks, type=2, axes=(2, 3), norm="ortho")
    quantized = np.rint(coeffs / q_matrix[None, None, :, :]).astype(np.int16)
    return quantized


def _block_idct2(quantized: np.ndarray, q_matrix: np.ndarray) -> np.ndarray:
    """Dequantize 8x8 DCT blocks and invert via orthogonal 2D IDCT-II."""
    gh, gw, _, _ = quantized.shape
    coeffs = quantized.astype(np.float32) * q_matrix[None, None, :, :]
    blocks = idctn(coeffs, type=2, axes=(2, 3), norm="ortho") + 128.0
    return blocks.transpose(0, 2, 1, 3).reshape(gh * 8, gw * 8)


def _rle_byte_size(quantized: np.ndarray) -> int:
    """Compute exact zig-zag RLE byte count for quantized 8x8 DCT blocks."""
    flat = quantized.reshape(-1, 64)[:, _ZIGZAG_ORDER]
    # Vectorized estimate matching exact (run_zeros: u8, value: i16/i8) token stream + EOB
    total_bytes = 0
    for row in flat:
        nz = np.flatnonzero(row)
        if nz.size == 0:
            total_bytes += 1  # EOB marker only
            continue
        # DC coeff (2B) + each non-zero AC coeff (1B run/size + 1B/2B value) + EOB (1B)
        last_pos = int(nz[-1])
        ac_nz = row[1 : last_pos + 1]
        ac_count = int(np.count_nonzero(ac_nz))
        small_ac = int(np.count_nonzero((ac_nz != 0) & (np.abs(ac_nz) <= 127)))
        large_ac = ac_count - small_ac
        total_bytes += 2 + small_ac * 2 + large_ac * 3 + (1 if last_pos < 63 else 0)
    return total_bytes


def dct_roundtrip_plane(plane: np.ndarray) -> np.ndarray:
    """Unquantized 8x8 DCT-II -> IDCT-II helper for orthogonality verification."""
    h, w = plane.shape
    pad_h = (8 - (h % 8)) % 8
    pad_w = (8 - (w % 8)) % 8
    padded = np.pad(plane.astype(np.float32), ((0, pad_h), (0, pad_w)), mode="edge")
    gh, gw = padded.shape[0] // 8, padded.shape[1] // 8
    blocks = padded.reshape(gh, 8, gw, 8).transpose(0, 2, 1, 3)
    coeffs = dctn(blocks, type=2, axes=(2, 3), norm="ortho")
    rec = idctn(coeffs, type=2, axes=(2, 3), norm="ortho")
    return rec.transpose(0, 2, 1, 3).reshape(padded.shape)[:h, :w]


class DCTWaveletCodec(BaseSpriteCodec):
    """8x8 Block 2D DCT-II codec in YCbCr 4:2:0 with JPEG quantization & RLE accounting."""

    name = "DCT-II (YCbCr 4:2:0)"
    slug = "dct"
    description = (
        "Converts RGB to ITU-R BT.601 YCbCr with 4:2:0 chroma subsampling, applies "
        "orthogonal 8x8 2D DCT-II frequency transforms, quantizes with scaled JPEG "
        "matrices, and accounts for zig-zag run-length encoded (RLE) byte streams."
    )
    tradeoffs = (
        "Strong frequency-domain compression with smooth perceptual degradation and "
        "fast transform math. Like WebP/JPEG, requires CPU decompression before GPU "
        "sampling and can exhibit subtle ringing around ultra-sharp sprite edges at "
        "low quality settings."
    )
    best_for = (
        "High-resolution painted portraits, detailed environment backdrops, and "
        "gradient-heavy VFX sheets stored in streaming asset bundles."
    )

    def __init__(self, quality: int = 75) -> None:
        self.quality = max(1, min(100, int(quality)))
        self.name = f"DCT-II 8x8 (q={self.quality})"
        self._q_luma = _scale_q_matrix(_Q_LUMA, self.quality)
        self._q_chroma = _scale_q_matrix(_Q_CHROMA, self.quality)

        self._header_bytes: int = 12
        self._y_rle_bytes: int = 0
        self._cb_rle_bytes: int = 0
        self._cr_rle_bytes: int = 0
        self._alpha_bytes: int = 0
        self._padded_shape: tuple[int, int] = (0, 0)

    def encode(self, image_array: np.ndarray) -> dict[str, Any]:
        """Compress RGBA sprite via YCbCr 4:2:0 + 8x8 DCT-II + quantization + zlib alpha."""
        rgba = self._validate_rgba(image_array)
        h, w, _ = rgba.shape

        # Pad to multiples of 16 so 4:2:0 chroma planes align evenly to 8x8 blocks
        pad_h = (16 - (h % 16)) % 16
        pad_w = (16 - (w % 16)) % 16
        padded = np.pad(rgba, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        ph, pw, _ = padded.shape

        y, cb, cr = _rgb_to_ycbcr(padded[:, :, :3])
        # 4:2:0 chroma subsampling via 2x2 box averaging
        cb_sub = cb.reshape(ph // 2, 2, pw // 2, 2).mean(axis=(1, 3))
        cr_sub = cr.reshape(ph // 2, 2, pw // 2, 2).mean(axis=(1, 3))

        y_q = _block_dct2(y, self._q_luma)
        cb_q = _block_dct2(cb_sub, self._q_chroma)
        cr_q = _block_dct2(cr_sub, self._q_chroma)

        alpha_compressed = zlib.compress(rgba[:, :, 3].tobytes(), level=6)

        self._padded_shape = (ph, pw)
        self._y_rle_bytes = _rle_byte_size(y_q)
        self._cb_rle_bytes = _rle_byte_size(cb_q)
        self._cr_rle_bytes = _rle_byte_size(cr_q)
        self._alpha_bytes = len(alpha_compressed)
        self._header_bytes = 12

        return {
            "width": w,
            "height": h,
            "padded_height": ph,
            "padded_width": pw,
            "y_q": y_q,
            "cb_q": cb_q,
            "cr_q": cr_q,
            "alpha_zlib": alpha_compressed,
        }

    def decode(self, compressed_data: dict[str, Any]) -> np.ndarray:
        """Reconstruct RGBA sprite from quantized 8x8 DCT blocks and zlib alpha."""
        h = int(compressed_data["height"])
        w = int(compressed_data["width"])
        y = _block_idct2(compressed_data["y_q"], self._q_luma)
        cb_sub = _block_idct2(compressed_data["cb_q"], self._q_chroma)
        cr_sub = _block_idct2(compressed_data["cr_q"], self._q_chroma)

        # Upsample 4:2:0 chroma back to full padded resolution
        cb = np.repeat(np.repeat(cb_sub, 2, axis=0), 2, axis=1)
        cr = np.repeat(np.repeat(cr_sub, 2, axis=0), 2, axis=1)

        rgb = _ycbcr_to_rgb(y, cb, cr)[:h, :w, :]
        alpha = np.frombuffer(
            zlib.decompress(compressed_data["alpha_zlib"]),
            dtype=np.uint8,
        ).reshape((h, w))

        return np.ascontiguousarray(np.dstack([rgb, alpha]))

    def get_memory_breakdown(self) -> dict[str, Any]:
        """Return exact zig-zag RLE byte counts per Y/Cb/Cr plane plus alpha and header."""
        total = (
            self._y_rle_bytes
            + self._cb_rle_bytes
            + self._cr_rle_bytes
            + self._alpha_bytes
            + self._header_bytes
        )
        return {
            "total_bytes": total,
            "components": {
                "Y Luma (8x8 RLE)": self._y_rle_bytes,
                "Cb Chroma 4:2:0 (RLE)": self._cb_rle_bytes,
                "Cr Chroma 4:2:0 (RLE)": self._cr_rle_bytes,
                "Alpha Plane (zlib)": self._alpha_bytes,
                "Header": self._header_bytes,
            },
            "layout_summary": f"YCbCr 4:2:0 DCT q={self.quality} + zlib alpha",
            "formula": (
                f"{self._y_rle_bytes:,} (Y) + {self._cb_rle_bytes:,} (Cb) + "
                f"{self._cr_rle_bytes:,} (Cr) + {self._alpha_bytes:,} (A) + "
                f"{self._header_bytes} (hdr) = {total:,} B"
            ),
        }
