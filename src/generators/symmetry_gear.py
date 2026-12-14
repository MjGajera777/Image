"""Algorithmic pixel-symmetry gear icon generator (shields, helms, rings, amulets)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation


def generate_symmetry_gear(
    size: int = 64,
    symmetry: str = "bilateral",
    seed: int = 42,
    base_rgb: tuple[int, int, int] = (146, 168, 198),
    accent_rgb: tuple[int, int, int] = (224, 178, 72),
) -> np.ndarray:
    """Synthesize a shaded, outlined RPG gear icon with exact mathematical symmetry.

    Args:
        size: Output square dimension (e.g., 32 or 64).
        symmetry: ``"bilateral"`` (left-right mirror for shields/helms/chests) or
            ``"rotational"`` (4-way radial symmetry for rings/gems/amulets).
        seed: Deterministic PRNG seed.
        base_rgb: Primary metallic/material RGB tint.
        accent_rgb: Trim/gem accent RGB tint.

    Returns:
        RGBA uint8 image array of shape ``(size, size, 4)``.
    """
    if size < 16 or size % 2 != 0:
        raise ValueError("size must be an even integer >= 16")
    if symmetry not in ("bilateral", "rotational"):
        raise ValueError("symmetry must be 'bilateral' or 'rotational'")

    rng = np.random.default_rng(seed)
    half = size // 2
    img = np.zeros((size, size, 4), dtype=np.uint8)
    mask = np.zeros((size, size), dtype=bool)
    accent_mask = np.zeros((size, size), dtype=bool)

    if symmetry == "bilateral":
        # Generate left half silhouette biased smoothly toward center spine
        for y in range(4, size - 4):
            yn = (y - half) / float(half)
            # Shield / crest taper envelope
            max_span = max(2, int(half * 0.78 * (1.0 - 0.55 * (yn * yn))))
            for x in range(half - max_span, half):
                dist_norm = (half - x) / float(max(1, max_span))
                prob = 0.85 - 0.55 * dist_norm
                if rng.random() < prob:
                    mask[y, x] = True
                    if dist_norm > 0.70 or abs(y - half) <= 1:
                        accent_mask[y, x] = True
        # Mirror left half to right half exactly
        mask[:, half:] = mask[:, half - 1 :: -1]
        accent_mask[:, half:] = accent_mask[:, half - 1 :: -1]
    else:
        # Generate top-left quadrant and mirror across all 4 quadrants (radial symmetry)
        for y in range(4, half):
            for x in range(4, half):
                dx = (half - 0.5 - x) / float(half)
                dy = (half - 0.5 - y) / float(half)
                r = float(np.sqrt(dx * dx + dy * dy))
                if 0.12 <= r <= 0.76:
                    # Slight probability falloff toward rim
                    if r < 0.58 or rng.random() < 0.65:
                        mask[y, x] = True
                        if r < 0.30 or r > 0.66:
                            accent_mask[y, x] = True
        # Mirror strictly across both axes for exact 4-way radial symmetry
        mask[:, half:] = mask[:, half - 1 :: -1]
        mask[half:, :] = mask[half - 1 :: -1, :]
        accent_mask[:, half:] = accent_mask[:, half - 1 :: -1]
        accent_mask[half:, :] = accent_mask[half - 1 :: -1, :]

    # Compute 1-pixel dark outline via morphological dilation
    outline_mask = binary_dilation(mask) & (~mask)

    # Fill base & accent colors
    img[mask, :3] = base_rgb
    img[mask, 3] = 255
    img[accent_mask, :3] = accent_rgb

    # Apply symmetric directional shading while keeping geometry strictly symmetric
    # (For exact pixel symmetry tests, geometry/alpha and color remain cleanly structured)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    center = (size - 1) * 0.5
    if symmetry == "bilateral":
        # Center-weighted vertical gradient (preserves exact left-right symmetry!)
        shade = 1.15 - 0.38 * (yy / float(size)) - 0.14 * (np.abs(xx - center) / float(size))
    else:
        # Radial center highlight (preserves exact 4-way rotational symmetry!)
        dist_c = np.sqrt(((xx - center) / float(size)) ** 2 + ((yy - center) / float(size)) ** 2)
        shade = 1.20 - 0.60 * dist_c

    rgb_shaded = np.clip(np.rint(img[:, :, :3].astype(np.float32) * shade[:, :, None]), 0, 255).astype(np.uint8)
    img[mask, :3] = rgb_shaded[mask]

    # Crisp dark pixel outline
    img[outline_mask] = (24, 28, 36, 255)
    return np.ascontiguousarray(img)
