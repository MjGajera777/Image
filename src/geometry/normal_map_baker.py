"""2D tangent-space normal map baker using 3x3 Sobel surface gradients."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve

_SOBEL_X = np.array(
    [
        [-1.0, 0.0, 1.0],
        [-2.0, 0.0, 2.0],
        [-1.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)

_SOBEL_Y = np.array(
    [
        [-1.0, -2.0, -1.0],
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 1.0],
    ],
    dtype=np.float32,
)


def bake_normal_map(
    image_rgba: np.ndarray,
    bump_strength: float = 2.0,
) -> np.ndarray:
    """Bake an OpenGL tangent-space normal map (RGB uint8) from sprite luminance.

    Computes normalized 3x3 Sobel gradients ``G_x, G_y`` over the luminance surface,
    forms tangent vectors ``N = (-beta * G_x, -beta * G_y, 1.0)``, normalizes to
    unit length, and encodes via ``uint8((N_hat * 0.5 + 0.5) * 255)``.

    Flat surfaces produce ``(0, 0, 1)`` which encodes strictly to RGB ``[128, 128, 255]``.
    """
    if image_rgba.ndim != 3 or image_rgba.shape[2] != 4:
        raise ValueError(f"Expected RGBA image (H, W, 4), got {image_rgba.shape}")

    rgb = image_rgba[:, :, :3].astype(np.float32) / 255.0
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    gx = convolve(luma, _SOBEL_X, mode="nearest")
    gy = convolve(luma, _SOBEL_Y, mode="nearest")

    nx = -float(bump_strength) * gx
    ny = -float(bump_strength) * gy
    nz = np.ones_like(luma, dtype=np.float32)

    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    norm = np.maximum(norm, 1e-6)
    nx /= norm
    ny /= norm
    nz /= norm

    # Use round + 0.5 mapping where flat (0.0, 0.0, 1.0) -> (128, 128, 255)
    # Using ceil(0.5 * 255) = 128 specifically for exact 0.0 avoids banker's rounding to 127
    encoded = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=2)
    encoded_u8 = np.clip(np.floor(encoded * 255.0 + 0.5), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(encoded_u8)
