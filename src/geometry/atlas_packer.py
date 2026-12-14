"""MaxRects texture atlas packer with strict 2-pixel bleed padding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .dirty_rect_cropper import DirtyRect


@dataclass(frozen=True)
class AtlasEntry:
    """Metadata lookup entry mapping a cropped frame rect inside a packed atlas."""

    frame_id: int
    atlas_index: int
    u_min: float
    v_min: float
    u_max: float
    v_max: float
    screen_x: int
    screen_y: int
    orig_w: int
    orig_h: int
    packed_x: int
    packed_y: int

    def to_dict(self) -> dict[str, object]:
        """Serialize entry to the blueprint JSON lookup schema."""
        return {
            "frame_id": self.frame_id,
            "atlas_index": self.atlas_index,
            "atlas_coords": {
                "u_min": round(self.u_min, 6),
                "v_min": round(self.v_min, 6),
                "u_max": round(self.u_max, 6),
                "v_max": round(self.v_max, 6),
            },
            "screen_offset": {"x": self.screen_x, "y": self.screen_y},
            "original_dims": {"w": self.orig_w, "h": self.orig_h},
        }


@dataclass(frozen=True)
class AtlasPackResult:
    """Output container holding packed power-of-two atlases and UV entries."""

    atlases: list[np.ndarray]
    entries: list[AtlasEntry]
    padding: int
    total_atlas_bytes: int


def _apply_bleed_padding(patch: np.ndarray, pad: int) -> np.ndarray:
    """Edge-replicate perimeter texels into a ``pad``-pixel bleed border."""
    if pad <= 0:
        return patch
    return np.pad(patch, ((pad, pad), (pad, pad), (0, 0)), mode="edge")


def _rects_overlap(
    ax: int, ay: int, aw: int, ah: int,
    bx: int, by: int, bw: int, bh: int,
) -> bool:
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


def _split_free_rect(
    free: tuple[int, int, int, int],
    placed: tuple[int, int, int, int],
) -> list[tuple[int, int, int, int]]:
    """Split a free rectangle around a newly placed rectangle (MaxRects rule)."""
    fx, fy, fw, fh = free
    px, py, pw, ph = placed
    if not _rects_overlap(fx, fy, fw, fh, px, py, pw, ph):
        return [free]

    result: list[tuple[int, int, int, int]] = []
    if px > fx:
        result.append((fx, fy, px - fx, fh))
    if px + pw < fx + fw:
        result.append((px + pw, fy, (fx + fw) - (px + pw), fh))
    if py > fy:
        result.append((fx, fy, fw, py - fy))
    if py + ph < fy + fh:
        result.append((fx, py + ph, fw, (fy + fh) - (py + ph)))
    return result


def _prune_free_rects(
    free_rects: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Remove free rectangles strictly contained inside another free rectangle."""
    pruned: list[tuple[int, int, int, int]] = []
    for i, (ax, ay, aw, ah) in enumerate(free_rects):
        contained = False
        for j, (bx, by, bw, bh) in enumerate(free_rects):
            if i == j:
                continue
            if ax >= bx and ay >= by and ax + aw <= bx + bw and ay + ah <= by + bh:
                contained = True
                break
        if not contained:
            pruned.append((ax, ay, aw, ah))
    return pruned


class MaxRectsAtlasPacker:
    """Packs variable-size ``DirtyRect`` patches into power-of-two RGBA atlases.

    Enforces a strict ``padding``-pixel (default: 2 px) bleed border around every
    rectangle (``allocated_w = w + 2*pad``, ``allocated_h = h + 2*pad``) using
    edge-replicated texels to prevent bilinear texture bleeding on the GPU.
    """

    def __init__(
        self,
        atlas_size: int = 1024,
        padding: int = 2,
    ) -> None:
        if atlas_size not in (256, 512, 1024, 2048, 4096):
            raise ValueError(
                f"atlas_size must be a power of two in [256..4096], got {atlas_size}"
            )
        if padding < 0:
            raise ValueError("padding must be >= 0")
        self.atlas_size = int(atlas_size)
        self.padding = int(padding)

    def _find_best_position(
        self,
        free_rects: list[tuple[int, int, int, int]],
        w: int,
        h: int,
    ) -> tuple[int, int] | None:
        """Best-Short-Side-Fit (BSSF) placement heuristic."""
        best_short = 1 << 30
        best_long = 1 << 30
        best_pos: tuple[int, int] | None = None

        for fx, fy, fw, fh in free_rects:
            if w <= fw and h <= fh:
                leftover_h = abs(fw - w)
                leftover_v = abs(fh - h)
                short_side = min(leftover_h, leftover_v)
                long_side = max(leftover_h, leftover_v)
                if short_side < best_short or (short_side == best_short and long_side < best_long):
                    best_short = short_side
                    best_long = long_side
                    best_pos = (fx, fy)
        return best_pos

    def pack(self, dirty_rects: Sequence[DirtyRect | None]) -> AtlasPackResult:
        """Pack non-empty ``DirtyRect`` items into one or more power-of-two atlases."""
        items = [dr for dr in dirty_rects if dr is not None]
        # Sort tallest/largest first for higher packing density
        items.sort(key=lambda r: (max(r.w, r.h), r.area), reverse=True)

        size = self.atlas_size
        pad = self.padding

        atlases: list[np.ndarray] = []
        free_lists: list[list[tuple[int, int, int, int]]] = []
        entries: list[AtlasEntry] = []

        def _new_atlas() -> int:
            atlases.append(np.zeros((size, size, 4), dtype=np.uint8))
            free_lists.append([(0, 0, size, size)])
            return len(atlases) - 1

        for dr in items:
            alloc_w = dr.w + 2 * pad
            alloc_h = dr.h + 2 * pad
            if alloc_w > size or alloc_h > size:
                raise ValueError(
                    f"DirtyRect frame_id={dr.frame_id} ({alloc_w}x{alloc_h} with padding) "
                    f"exceeds atlas_size={size}"
                )

            placed_atlas = -1
            placed_pos: tuple[int, int] | None = None
            for idx, free_rects in enumerate(free_lists):
                pos = self._find_best_position(free_rects, alloc_w, alloc_h)
                if pos is not None:
                    placed_atlas = idx
                    placed_pos = pos
                    break

            if placed_pos is None:
                placed_atlas = _new_atlas()
                placed_pos = (0, 0)

            px, py = placed_pos
            padded_patch = _apply_bleed_padding(dr.image_rgba, pad)
            atlases[placed_atlas][py : py + alloc_h, px : px + alloc_w, :] = padded_patch

            # Update MaxRects free list
            new_free: list[tuple[int, int, int, int]] = []
            placed_box = (px, py, alloc_w, alloc_h)
            for fr in free_lists[placed_atlas]:
                new_free.extend(_split_free_rect(fr, placed_box))
            free_lists[placed_atlas] = _prune_free_rects(new_free)

            # UV coordinates refer strictly to the unpadded inner content
            u0 = (px + pad) / float(size)
            v0 = (py + pad) / float(size)
            u1 = (px + pad + dr.w) / float(size)
            v1 = (py + pad + dr.h) / float(size)

            entries.append(
                AtlasEntry(
                    frame_id=dr.frame_id,
                    atlas_index=placed_atlas,
                    u_min=u0,
                    v_min=v0,
                    u_max=u1,
                    v_max=v1,
                    screen_x=dr.x,
                    screen_y=dr.y,
                    orig_w=dr.w,
                    orig_h=dr.h,
                    packed_x=px + pad,
                    packed_y=py + pad,
                )
            )

        entries.sort(key=lambda e: e.frame_id)
        total_bytes = sum(int(a.nbytes) for a in atlases)
        return AtlasPackResult(
            atlases=atlases,
            entries=entries,
            padding=pad,
            total_atlas_bytes=total_bytes,
        )
