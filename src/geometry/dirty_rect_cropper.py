"""Dirty-rectangle animation cropper for eliminating static inter-frame texels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class DirtyRect:
    """Minimal enclosing bounding box and extracted pixel sub-rectangle."""

    frame_id: int
    x: int
    y: int
    w: int
    h: int
    image_rgba: np.ndarray

    @property
    def area(self) -> int:
        """Total pixel area of the cropped dirty rectangle."""
        return self.w * self.h

    def to_dict(self) -> dict[str, int]:
        """Serialize spatial coordinates (excluding pixel buffer) for JSON metadata."""
        return {
            "frame_id": self.frame_id,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
        }


def crop_dirty_region(
    current_frame: np.ndarray,
    reference_frame: np.ndarray,
    frame_id: int = 1,
    threshold: int = 2,
) -> DirtyRect | None:
    """Isolate the minimal bounding box where ``current_frame`` differs from ``reference_frame``.

    Computes ``D(x, y) = max_c |F_t(x, y, c) - F_{ref}(x, y, c)|`` and applies
    absolute threshold ``threshold`` to ignore minor rasterization noise.

    Args:
        current_frame: Current RGBA uint8 frame of shape ``(H, W, 4)``.
        reference_frame: Previous or keyframe RGBA uint8 frame of shape ``(H, W, 4)``.
        frame_id: Sequence index assigned to the returned ``DirtyRect``.
        threshold: Noise-rejection threshold ``tau`` (default: 2).

    Returns:
        A ``DirtyRect`` covering the altered pixels, or ``None`` when the frames
        contain zero changed pixels above ``threshold``.
    """
    if current_frame.shape != reference_frame.shape:
        raise ValueError(
            f"Frame shape mismatch: {current_frame.shape} vs {reference_frame.shape}"
        )

    diff = np.abs(
        current_frame.astype(np.int16) - reference_frame.astype(np.int16)
    ).max(axis=2)
    mask = diff > threshold

    if not np.any(mask):
        return None

    ys, xs = np.nonzero(mask)
    y_min = int(ys.min())
    y_max = int(ys.max()) + 1
    x_min = int(xs.min())
    x_max = int(xs.max()) + 1

    cropped = np.ascontiguousarray(current_frame[y_min:y_max, x_min:x_max, :])
    return DirtyRect(
        frame_id=frame_id,
        x=x_min,
        y=y_min,
        w=x_max - x_min,
        h=y_max - y_min,
        image_rgba=cropped,
    )


def crop_sequence_deltas(
    frames: Sequence[np.ndarray],
    threshold: int = 2,
    compare_to_keyframe: bool = False,
) -> list[DirtyRect | None]:
    """Compute dirty rectangles across an ordered sequence of RGBA frames.

    Args:
        frames: Ordered sequence of RGBA frames. Entry 0 is treated as the
            initial reference keyframe and returned as a full-frame ``DirtyRect``.
        threshold: Noise-rejection threshold ``tau`` (default: 2).
        compare_to_keyframe: If ``True``, compare every frame against frame 0;
            otherwise compare each frame against its immediate predecessor.

    Returns:
        List matching ``len(frames)`` where entry ``i`` is a ``DirtyRect`` or
        ``None`` (when frame ``i`` is unchanged relative to its reference).
    """
    if not frames:
        return []

    first = np.ascontiguousarray(frames[0])
    h, w, _ = first.shape
    results: list[DirtyRect | None] = [
        DirtyRect(frame_id=0, x=0, y=0, w=w, h=h, image_rgba=first)
    ]

    for idx in range(1, len(frames)):
        ref = frames[0] if compare_to_keyframe else frames[idx - 1]
        results.append(
            crop_dirty_region(frames[idx], ref, frame_id=idx, threshold=threshold)
        )

    return results
