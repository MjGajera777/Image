"""Abstract base class defining the sprite codec contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseSpriteCodec(ABC):
    """Contract for all sprite/image memory-compression codecs.

    New algorithms (e.g., Neural SIREN, DCT/Wavelet coders, BC7 simulators)
    can be integrated into the benchmark pipeline simply by subclassing
    ``BaseSpriteCodec`` and registering them in ``src.codecs.CODEC_REGISTRY``.
    """

    name: str = "Base Codec"
    slug: str = "base"
    description: str = ""
    tradeoffs: str = ""
    best_for: str = ""

    @abstractmethod
    def encode(self, image_array: np.ndarray) -> Any:
        """Compress an RGBA uint8 image array of shape ``(H, W, 4)``.

        Args:
            image_array: Uncompressed image array with dtype ``uint8`` and
                shape ``(height, width, 4)``.

        Returns:
            Compressed bytes or codec-specific structured container.
        """

    @abstractmethod
    def decode(self, compressed_data: Any) -> np.ndarray:
        """Reconstruct an RGBA uint8 image array from compressed data.

        Args:
            compressed_data: Output previously returned by ``encode``.

        Returns:
            Reconstructed image array with dtype ``uint8`` and shape
            ``(height, width, 4)``.
        """

    @abstractmethod
    def get_memory_breakdown(self) -> dict[str, Any]:
        """Return exact in-memory byte accounting for the last encode call.

        Returns:
            Dictionary containing:
                - ``total_bytes`` (int): Exact total bytes held in RAM/VRAM.
                - ``components`` (dict[str, int]): Byte count per structure.
                - ``layout_summary`` (str): Concise one-line memory layout.
                - ``formula`` (str): Human-readable byte-math formula.
        """

    @staticmethod
    def _validate_rgba(image_array: np.ndarray) -> np.ndarray:
        """Validate and normalize input to contiguous RGBA uint8."""
        if image_array.ndim != 3 or image_array.shape[2] != 4:
            raise ValueError(
                f"Expected RGBA image with shape (H, W, 4), got {image_array.shape}"
            )
        if image_array.dtype != np.uint8:
            return np.clip(image_array, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(image_array)
