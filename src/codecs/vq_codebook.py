"""Block Vector Quantization (VQ) codec using MiniBatchKMeans clustering."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from .base_codec import BaseSpriteCodec


class VQCodebookCodec(BaseSpriteCodec):
    """4x4 (configurable) Block Vector Quantization with compact codebook + index map.

    Divides the image into non-overlapping ``block_size x block_size`` tiles,
    clusters them with ``MiniBatchKMeans`` into ``K`` representative tile centroids,
    and replaces every tile in the sprite with a compact 1-byte (``K <= 256``)
    or 2-byte (``K > 256``) codebook index.
    """

    name = "VQ Codebook (K-Means)"
    slug = "vq"
    description = (
        "Divides the sprite into fixed NxN blocks, learns a compact codebook of "
        "representative tile patterns via MiniBatchKMeans, and stores only an "
        "index map referencing those codebook entries."
    )
    tradeoffs = (
        "Achieves very high VRAM compression ratios (often 16x-32x) with O(1) "
        "table-lookup decoding suitable for GPU shaders. Can introduce faint "
        "block seams or palette banding on unique, high-frequency gradients."
    )
    best_for = (
        "Stylized 2D character sprites, tilemaps, cel-shaded artwork, and "
        "texture atlases with repeating color palettes or armor motifs."
    )

    def __init__(self, block_size: int = 4, num_centroids: int = 256) -> None:
        if block_size < 2:
            raise ValueError("block_size must be >= 2")
        if num_centroids < 2:
            raise ValueError("num_centroids must be >= 2")
        self.block_size = int(block_size)
        self.num_centroids = int(num_centroids)
        self.name = f"VQ Codebook ({self.block_size}x{self.block_size}, K={self.num_centroids})"

        self._header_bytes: int = 8  # width(u16), height(u16), block(u8), pad/meta(u8), K(u16)
        self._codebook_rgb_bytes: int = 0
        self._codebook_alpha_bytes: int = 0
        self._index_map_bytes: int = 0
        self._index_dtype_bytes: int = 1 if self.num_centroids <= 256 else 2
        self._actual_k: int = 0
        self._grid_shape: tuple[int, int] = (0, 0)

    def encode(self, image_array: np.ndarray) -> dict[str, Any]:
        """Quantize image blocks into a compact codebook and index map."""
        rgba = self._validate_rgba(image_array)
        h, w, _ = rgba.shape
        b = self.block_size

        pad_h = (b - (h % b)) % b
        pad_w = (b - (w % b)) % b
        padded = np.pad(rgba, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        ph, pw, _ = padded.shape

        gh, gw = ph // b, pw // b
        blocks = (
            padded.reshape(gh, b, gw, b, 4)
            .transpose(0, 2, 1, 3, 4)
            .reshape(gh * gw, b * b * 4)
            .astype(np.float32)
        )

        # Avoid creating more clusters than unique blocks
        actual_k = min(self.num_centroids, blocks.shape[0])
        kmeans = MiniBatchKMeans(
            n_clusters=actual_k,
            batch_size=min(1024, blocks.shape[0]),
            n_init=3,
            random_state=42,
            max_iter=100,
        )
        labels = kmeans.fit_predict(blocks)
        centroids = np.clip(np.rint(kmeans.cluster_centers_), 0, 255).astype(np.uint8)
        codebook = centroids.reshape(actual_k, b, b, 4)

        index_dtype = np.uint8 if actual_k <= 256 else np.uint16
        index_map = labels.astype(index_dtype).reshape(gh, gw)

        # Track exact in-memory structure bytes
        self._actual_k = actual_k
        self._grid_shape = (gh, gw)
        self._index_dtype_bytes = np.dtype(index_dtype).itemsize
        self._codebook_rgb_bytes = actual_k * b * b * 3
        self._codebook_alpha_bytes = actual_k * b * b * 1
        self._index_map_bytes = gh * gw * self._index_dtype_bytes
        self._header_bytes = 8

        return {
            "width": w,
            "height": h,
            "padded_height": ph,
            "padded_width": pw,
            "block_size": b,
            "codebook": codebook,
            "index_map": index_map,
        }

    def decode(self, compressed_data: dict[str, Any]) -> np.ndarray:
        """Reconstruct RGBA image via vectorized codebook table lookup."""
        h = int(compressed_data["height"])
        w = int(compressed_data["width"])
        ph = int(compressed_data["padded_height"])
        pw = int(compressed_data["padded_width"])
        b = int(compressed_data["block_size"])
        codebook: np.ndarray = compressed_data["codebook"]
        index_map: np.ndarray = compressed_data["index_map"]

        gh, gw = index_map.shape
        reconstructed_blocks = codebook[index_map]  # (gh, gw, b, b, 4)
        padded = (
            reconstructed_blocks.transpose(0, 2, 1, 3, 4)
            .reshape(ph, pw, 4)
        )
        return np.ascontiguousarray(padded[:h, :w, :])

    def get_memory_breakdown(self) -> dict[str, Any]:
        """Return exact RAM bytes for codebook (RGB + alpha), index map, and header."""
        b = self.block_size
        k = self._actual_k
        gh, gw = self._grid_shape
        idx_bits = self._index_dtype_bytes * 8
        total = (
            self._header_bytes
            + self._codebook_rgb_bytes
            + self._codebook_alpha_bytes
            + self._index_map_bytes
        )
        return {
            "total_bytes": total,
            "components": {
                "Codebook RGB": self._codebook_rgb_bytes,
                "Codebook Alpha": self._codebook_alpha_bytes,
                f"Index Map ({idx_bits}-bit)": self._index_map_bytes,
                "Header": self._header_bytes,
            },
            "layout_summary": (
                f"CB {k}x({b}x{b} RGBA) + {gh}x{gw}x{self._index_dtype_bytes}B idx"
            ),
            "formula": (
                f"{k}*{b}*{b}*3 (RGB CB) + {k}*{b}*{b}*1 (Alpha CB) + "
                f"{gh}*{gw}*{self._index_dtype_bytes} (idx) + {self._header_bytes} (hdr) "
                f"= {total:,} B"
            ),
        }
