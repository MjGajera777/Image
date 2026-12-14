"""Hierarchical Delta-MUX Neighborhood Folding codec with bitwise unpacking."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base_codec import BaseSpriteCodec


def _pack_nbit(values: np.ndarray, bits: int) -> np.ndarray:
    """Bit-pack unsigned integer values in ``[0, 2**bits - 1]`` into uint8 bytes."""
    flat = values.reshape(-1).astype(np.uint8)
    per_byte = 8 // bits
    pad = (per_byte - (flat.size % per_byte)) % per_byte
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)])
    grouped = flat.reshape(-1, per_byte)
    packed = np.zeros(grouped.shape[0], dtype=np.uint8)
    for slot in range(per_byte):
        packed |= grouped[:, slot] << (slot * bits)
    return packed


def _unpack_nbit(packed: np.ndarray, bits: int, count: int) -> np.ndarray:
    """Unpack bit-packed unsigned values using bitwise shift & mask MUX logic."""
    per_byte = 8 // bits
    mask = np.uint8((1 << bits) - 1)
    unpacked = np.empty((packed.size, per_byte), dtype=np.uint8)
    for slot in range(per_byte):
        unpacked[:, slot] = (packed >> (slot * bits)) & mask
    return unpacked.reshape(-1)[:count]


class DeltaMuxFolderCodec(BaseSpriteCodec):
    """Hierarchical 2x2 / 4x4 local neighborhood folding with low-bit delta layers.

    Stores a full-precision base anchor layer (one RGBA anchor per ``block_size``
    tile) plus quantized signed delta offset layers packed at ``delta_bits`` bits
    per channel (2-bit or 4-bit). During decode, deltas are extracted via bitwise
    shift/mask operations and MUX-selected back onto the tiled anchor base.
    """

    name = "Delta-MUX Folder"
    slug = "delta_mux"
    description = (
        "Hierarchical spatial folding that stores a full 8-bit RGBA anchor per "
        "local neighborhood block (2x2 or 4x4) and encodes remaining pixels as "
        "low-bit signed deltas unpacked via bitwise MUX logic."
    )
    tradeoffs = (
        "Extremely fast, deterministic encode/decode with zero iterative training "
        "and very smooth tonal fidelity on painterly gradients. Lower compression "
        "ratio than VQ/MSDF when high delta precision (4-bit) is selected, and "
        "visible step clipping across sharp high-contrast edges at 2-bit."
    )
    best_for = (
        "Painterly character portraits, soft ambient VFX gradients, and dynamic "
        "runtime textures needing ultra-low encode latency without clustering."
    )

    def __init__(self, block_size: int = 4, delta_bits: int = 2) -> None:
        if block_size not in (2, 4, 8):
            raise ValueError("block_size for Delta-MUX must be 2, 4, or 8")
        if delta_bits not in (2, 4):
            raise ValueError("delta_bits must be 2 or 4")
        self.block_size = int(block_size)
        self.delta_bits = int(delta_bits)
        self.name = f"Delta-MUX ({self.block_size}x{self.block_size}, {self.delta_bits}-bit)"

        # Quantization step scales the signed delta range across [-max_mag, max_mag]
        self._half_range = 1 << (self.delta_bits - 1)  # 2 for 2-bit, 8 for 4-bit
        self._step_coarse = 24 if self.delta_bits == 2 else 8
        self._step_fine = 14 if self.delta_bits == 2 else 6

        self._header_bytes: int = 10
        self._anchor_bytes: int = 0
        self._coarse_delta_bytes: int = 0
        self._fine_delta_bytes: int = 0
        self._grid_shape: tuple[int, int] = (0, 0)

    def _quantize_signed(self, residual: np.ndarray, step: int) -> np.ndarray:
        """Quantize signed float residuals into unsigned n-bit codes."""
        q = np.rint(residual / step).astype(np.int16)
        q = np.clip(q, -self._half_range, self._half_range - 1)
        return (q + self._half_range).astype(np.uint8)

    def _dequantize_mux(self, codes: np.ndarray, step: int) -> np.ndarray:
        """Reconstruct signed delta values using bitwise sign-bit MUX selection."""
        sign_bit = np.uint8(1 << (self.delta_bits - 1))
        # Bitwise MUX: select negative branch when MSB is clear (offset-binary decoding)
        is_neg = (codes & sign_bit) == 0
        mag = codes.astype(np.int16) - self._half_range
        return np.where(is_neg, mag * step, mag * step).astype(np.int16)

    def encode(self, image_array: np.ndarray) -> dict[str, Any]:
        """Fold the image into an anchor layer and bit-packed hierarchical deltas."""
        rgba = self._validate_rgba(image_array)
        h, w, _ = rgba.shape
        b = self.block_size

        pad_h = (b - (h % b)) % b
        pad_w = (b - (w % b)) % b
        padded = np.pad(rgba, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        ph, pw, _ = padded.shape
        gh, gw = ph // b, pw // b

        # Base anchor layer: block mean RGBA (gives lower residual error than corner pixel)
        blocks = padded.reshape(gh, b, gw, b, 4).transpose(0, 2, 1, 3, 4)  # (gh, gw, b, b, 4)
        anchor = np.rint(blocks.mean(axis=(2, 3))).astype(np.uint8)  # (gh, gw, 4)

        coarse_packed = np.array([], dtype=np.uint8)
        coarse_count = 0

        if b >= 4:
            # Hierarchical 2-level fold: coarse (2x2 sub-block) deltas relative to anchor
            sub = blocks.reshape(gh, gw, 2, b // 2, 2, b // 2, 4).mean(axis=(3, 5))
            # sub shape: (gh, gw, 2, 2, 4)
            coarse_res = sub - anchor[:, :, None, None, :].astype(np.float32)
            coarse_codes = self._quantize_signed(coarse_res, self._step_coarse)
            coarse_count = coarse_codes.size
            coarse_packed = _pack_nbit(coarse_codes, self.delta_bits)

            # Reconstruct coarse prediction identically to decoder before computing fine deltas
            coarse_pred = (
                anchor[:, :, None, None, :].astype(np.int16)
                + self._dequantize_mux(coarse_codes, self._step_coarse)
            )
            coarse_pred_up = np.repeat(np.repeat(coarse_pred, b // 2, axis=2), b // 2, axis=3)
            coarse_pred_up = np.clip(coarse_pred_up, 0, 255)
            fine_res = blocks.astype(np.float32) - coarse_pred_up.astype(np.float32)
        else:
            # Single-level 2x2 neighborhood fold directly relative to anchor
            fine_res = blocks.astype(np.float32) - anchor[:, :, None, None, :].astype(np.float32)

        fine_codes = self._quantize_signed(fine_res, self._step_fine)
        fine_count = fine_codes.size
        fine_packed = _pack_nbit(fine_codes, self.delta_bits)

        # Record exact in-memory sizes
        self._grid_shape = (gh, gw)
        self._anchor_bytes = int(anchor.nbytes)
        self._coarse_delta_bytes = int(coarse_packed.nbytes)
        self._fine_delta_bytes = int(fine_packed.nbytes)
        self._header_bytes = 10

        return {
            "width": w,
            "height": h,
            "padded_height": ph,
            "padded_width": pw,
            "block_size": b,
            "delta_bits": self.delta_bits,
            "anchor": anchor,
            "coarse_packed": coarse_packed,
            "coarse_count": coarse_count,
            "fine_packed": fine_packed,
            "fine_count": fine_count,
        }

    def decode(self, compressed_data: dict[str, Any]) -> np.ndarray:
        """Unpack hierarchical delta layers via bitwise shifts/masks and MUX onto anchor."""
        h = int(compressed_data["height"])
        w = int(compressed_data["width"])
        ph = int(compressed_data["padded_height"])
        pw = int(compressed_data["padded_width"])
        b = int(compressed_data["block_size"])
        bits = int(compressed_data["delta_bits"])
        anchor: np.ndarray = compressed_data["anchor"]
        gh, gw = anchor.shape[:2]

        if b >= 4:
            coarse_codes = _unpack_nbit(
                compressed_data["coarse_packed"],
                bits,
                int(compressed_data["coarse_count"]),
            ).reshape(gh, gw, 2, 2, 4)
            coarse_pred = (
                anchor[:, :, None, None, :].astype(np.int16)
                + self._dequantize_mux(coarse_codes, self._step_coarse)
            )
            base_pred = np.clip(
                np.repeat(np.repeat(coarse_pred, b // 2, axis=2), b // 2, axis=3),
                0,
                255,
            )
        else:
            base_pred = np.broadcast_to(
                anchor[:, :, None, None, :].astype(np.int16),
                (gh, gw, b, b, 4),
            )

        fine_codes = _unpack_nbit(
            compressed_data["fine_packed"],
            bits,
            int(compressed_data["fine_count"]),
        ).reshape(gh, gw, b, b, 4)

        reconstructed = np.clip(
            base_pred + self._dequantize_mux(fine_codes, self._step_fine),
            0,
            255,
        ).astype(np.uint8)

        padded = reconstructed.transpose(0, 2, 1, 3, 4).reshape(ph, pw, 4)
        return np.ascontiguousarray(padded[:h, :w, :])

    def get_memory_breakdown(self) -> dict[str, Any]:
        """Return exact RAM bytes for anchor, coarse deltas, fine deltas, and header."""
        gh, gw = self._grid_shape
        components: dict[str, int] = {
            "Anchor Layer (RGBA)": self._anchor_bytes,
        }
        if self._coarse_delta_bytes > 0:
            components[f"Coarse 2x2 Deltas ({self.delta_bits}-bit)"] = self._coarse_delta_bytes
        components[f"Fine Leaf Deltas ({self.delta_bits}-bit)"] = self._fine_delta_bytes
        components["Header"] = self._header_bytes

        total = (
            self._anchor_bytes
            + self._coarse_delta_bytes
            + self._fine_delta_bytes
            + self._header_bytes
        )
        return {
            "total_bytes": total,
            "components": components,
            "layout_summary": (
                f"Anchor {gh}x{gw}x4B + {self.delta_bits}-bit packed deltas"
            ),
            "formula": (
                f"{self._anchor_bytes:,} (anchor) + {self._coarse_delta_bytes:,} (coarse) + "
                f"{self._fine_delta_bytes:,} (fine) + {self._header_bytes} (hdr) "
                f"= {total:,} B"
            ),
        }
