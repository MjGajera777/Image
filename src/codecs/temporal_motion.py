"""Multi-frame temporal motion-vector codec (I-Frame + 16x16 P-Frame SAD search)."""

from __future__ import annotations

import zlib
from typing import Any, Sequence

import numpy as np

from .base_codec import BaseSpriteCodec
from .vq_codebook import VQCodebookCodec


class TemporalMotionCodec(BaseSpriteCodec):
    """Inter-frame temporal codec using I-Frame VQ + P-Frame 16x16 macroblock motion vectors.

    Frame 0 is stored as an independent I-Frame (compressed via ``VQCodebookCodec``).
    Subsequent P-Frames partition into 16x16 macroblocks and run Sum of Absolute
    Differences (SAD) block-matching within ``±search_radius`` pixels against the
    previous reconstructed frame:
    - If ``min(SAD) < sad_threshold``: store only ``(dx, dy)`` as 2 signed ``int8`` bytes.
    - Otherwise: mark block as an Intra-Block update and store its raw pixel residual
      compressed with ``zlib``.
    """

    name = "Temporal Motion (I/P-Frames)"
    slug = "temporal"
    description = (
        "Compresses multi-frame sprite animation sequences by encoding Frame 0 as "
        "a compact VQ I-Frame and representing subsequent P-Frames with 16x16 "
        "macroblock (dx, dy) motion vectors (2 bytes/block) plus sparse intra-block "
        "residuals where motion error exceeds the SAD threshold."
    )
    tradeoffs = (
        "Massive aggregate VRAM savings (typically 15x-40x+ across walk/idle cycles) "
        "because static limbs and small translations cost just 2 bytes per 16x16 block. "
        "Fast sequential decode from the preceding frame, though random-access jumping "
        "to an arbitrary frame requires decoding forward from the nearest I-Frame."
    )
    best_for = (
        "Multi-frame 2D character animation sequences (walk, idle, attack cycles) "
        "with substantial inter-frame limb/torso coherence."
    )

    def __init__(
        self,
        block_size: int = 16,
        search_radius: int = 16,
        sad_threshold: int = 12288,
        iframe_clusters: int = 256,
    ) -> None:
        self.block_size = int(block_size)
        self.search_radius = int(search_radius)
        self.sad_threshold = int(sad_threshold)
        self.iframe_clusters = int(iframe_clusters)
        self.name = f"Temporal Motion (R=±{self.search_radius})"

        self._iframe_codec = VQCodebookCodec(block_size=4, num_centroids=self.iframe_clusters)
        self._iframe_bytes: int = 0
        self._mv_bytes: int = 0
        self._intra_bytes: int = 0
        self._flags_bytes: int = 0
        self._header_bytes: int = 12
        self._frame_count: int = 0
        self._intra_block_count: int = 0
        self._mv_block_count: int = 0

    def _encode_pframe(
        self,
        curr: np.ndarray,
        prev_rec: np.ndarray,
    ) -> dict[str, Any]:
        """Encode one P-Frame against ``prev_rec`` using SAD macroblock matching."""
        h, w, _ = curr.shape
        bs = self.block_size
        rad = self.search_radius

        pad_h = (bs - (h % bs)) % bs
        pad_w = (bs - (w % bs)) % bs
        curr_p = np.pad(curr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        prev_p = np.pad(prev_rec, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        ph, pw, _ = curr_p.shape
        gh, gw = ph // bs, pw // bs

        # Search window padding around previous frame for clean zero-branch slicing
        prev_win = np.pad(prev_p, ((rad, rad), (rad, rad), (0, 0)), mode="edge")

        motion_vectors = np.zeros((gh, gw, 2), dtype=np.int8)
        intra_flags = np.zeros((gh, gw), dtype=np.uint8)
        intra_blocks: list[np.ndarray] = []

        curr_i16 = curr_p.astype(np.int16)
        prev_win_i16 = prev_win.astype(np.int16)

        for by in range(gh):
            y0 = by * bs
            for bx in range(gw):
                x0 = bx * bs
                block = curr_i16[y0 : y0 + bs, x0 : x0 + bs, :]

                # Fast path: identical / static block (0, 0)
                ref0 = prev_win_i16[y0 + rad : y0 + rad + bs, x0 + rad : x0 + rad + bs, :]
                best_sad = int(np.abs(block - ref0).sum())
                best_dy, best_dx = 0, 0

                if best_sad >= self.sad_threshold // 8:
                    # Coarse stride-2 search
                    for dy in range(-rad, rad + 1, 2):
                        for dx in range(-rad, rad + 1, 2):
                            if dx == 0 and dy == 0:
                                continue
                            ry = y0 + rad + dy
                            rx = x0 + rad + dx
                            cand = prev_win_i16[ry : ry + bs, rx : rx + bs, :]
                            sad = int(np.abs(block - cand).sum())
                            if sad < best_sad:
                                best_sad = sad
                                best_dy, best_dx = dy, dx
                                if best_sad == 0:
                                    break
                        if best_sad == 0:
                            break
                    # Fine 1-pixel refinement around best coarse offset
                    if best_sad > 0:
                        cy, cx = best_dy, best_dx
                        for dy in range(max(-rad, cy - 1), min(rad, cy + 1) + 1):
                            for dx in range(max(-rad, cx - 1), min(rad, cx + 1) + 1):
                                if dx == cx and dy == cy:
                                    continue
                                ry = y0 + rad + dy
                                rx = x0 + rad + dx
                                cand = prev_win_i16[ry : ry + bs, rx : rx + bs, :]
                                sad = int(np.abs(block - cand).sum())
                                if sad < best_sad:
                                    best_sad = sad
                                    best_dy, best_dx = dy, dx
                                    if best_sad == 0:
                                        break
                            if best_sad == 0:
                                break

                if best_sad < self.sad_threshold:
                    motion_vectors[by, bx, 0] = np.int8(np.clip(best_dx, -128, 127))
                    motion_vectors[by, bx, 1] = np.int8(np.clip(best_dy, -128, 127))
                    self._mv_block_count += 1
                else:
                    intra_flags[by, bx] = 1
                    intra_blocks.append(curr_p[y0 : y0 + bs, x0 : x0 + bs, :])
                    self._intra_block_count += 1

        intra_raw = (
            np.stack(intra_blocks, axis=0).tobytes() if intra_blocks else b""
        )
        intra_zlib = zlib.compress(intra_raw, level=6) if intra_raw else b""
        flags_packed = np.packbits(intra_flags.reshape(-1))

        return {
            "grid_shape": (gh, gw),
            "padded_shape": (ph, pw),
            "motion_vectors": motion_vectors,
            "flags_packed": flags_packed,
            "intra_count": len(intra_blocks),
            "intra_zlib": intra_zlib,
        }

    def _decode_pframe(
        self,
        pframe: dict[str, Any],
        prev_rec: np.ndarray,
        height: int,
        width: int,
    ) -> np.ndarray:
        """Reconstruct one P-Frame from ``prev_rec``, motion vectors, and intra updates."""
        bs = self.block_size
        rad = self.search_radius
        gh, gw = pframe["grid_shape"]
        ph, pw = pframe["padded_shape"]
        mvs: np.ndarray = pframe["motion_vectors"]
        flags = np.unpackbits(pframe["flags_packed"])[: gh * gw].reshape(gh, gw)
        intra_count = int(pframe["intra_count"])

        if intra_count > 0:
            intra_arr = np.frombuffer(
                zlib.decompress(pframe["intra_zlib"]),
                dtype=np.uint8,
            ).reshape(intra_count, bs, bs, 4)
        else:
            intra_arr = np.empty((0, bs, bs, 4), dtype=np.uint8)

        pad_h = ph - height
        pad_w = pw - width
        prev_p = np.pad(prev_rec, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        prev_win = np.pad(prev_p, ((rad, rad), (rad, rad), (0, 0)), mode="edge")

        out = np.empty((ph, pw, 4), dtype=np.uint8)
        intra_ptr = 0
        for by in range(gh):
            y0 = by * bs
            for bx in range(gw):
                x0 = bx * bs
                if flags[by, bx]:
                    out[y0 : y0 + bs, x0 : x0 + bs, :] = intra_arr[intra_ptr]
                    intra_ptr += 1
                else:
                    dx = int(mvs[by, bx, 0])
                    dy = int(mvs[by, bx, 1])
                    ry = y0 + rad + dy
                    rx = x0 + rad + dx
                    out[y0 : y0 + bs, x0 : x0 + bs, :] = prev_win[
                        ry : ry + bs, rx : rx + bs, :
                    ]

        return np.ascontiguousarray(out[:height, :width, :])

    def encode_sequence(self, frames: Sequence[np.ndarray]) -> dict[str, Any]:
        """Encode an ordered list of RGBA frames into 1 I-Frame + N-1 P-Frames."""
        if not frames:
            raise ValueError("Cannot encode empty frame sequence")

        norm_frames = [self._validate_rgba(f) for f in frames]
        h, w, _ = norm_frames[0].shape

        self._mv_block_count = 0
        self._intra_block_count = 0
        self._frame_count = len(norm_frames)

        # Frame 0: I-Frame compressed with VQ
        iframe_payload = self._iframe_codec.encode(norm_frames[0])
        prev_rec = self._iframe_codec.decode(iframe_payload)
        self._iframe_bytes = int(self._iframe_codec.get_memory_breakdown()["total_bytes"])

        pframes: list[dict[str, Any]] = []
        mv_bytes = 0
        flags_bytes = 0
        intra_bytes = 0

        for frame in norm_frames[1:]:
            pf = self._encode_pframe(frame, prev_rec)
            pframes.append(pf)
            # Only motion vectors for non-intra blocks take 2 bytes each
            mv_bytes += (pf["grid_shape"][0] * pf["grid_shape"][1] - pf["intra_count"]) * 2
            flags_bytes += int(pf["flags_packed"].nbytes)
            intra_bytes += len(pf["intra_zlib"])
            prev_rec = self._decode_pframe(pf, prev_rec, h, w)

        self._mv_bytes = mv_bytes
        self._flags_bytes = flags_bytes
        self._intra_bytes = intra_bytes
        self._header_bytes = 12

        return {
            "width": w,
            "height": h,
            "frame_count": len(norm_frames),
            "iframe": iframe_payload,
            "pframes": pframes,
        }

    def decode_sequence(self, compressed_data: dict[str, Any]) -> list[np.ndarray]:
        """Reconstruct all RGBA frames from an encoded temporal payload."""
        h = int(compressed_data["height"])
        w = int(compressed_data["width"])
        iframe_rec = self._iframe_codec.decode(compressed_data["iframe"])
        frames: list[np.ndarray] = [iframe_rec]

        prev = iframe_rec
        for pf in compressed_data["pframes"]:
            rec = self._decode_pframe(pf, prev, h, w)
            frames.append(rec)
            prev = rec
        return frames

    # Single-frame BaseSpriteCodec compatibility (treats image as a 1-frame sequence)
    def encode(self, image_array: np.ndarray) -> dict[str, Any]:
        return self.encode_sequence([image_array])

    def decode(self, compressed_data: dict[str, Any]) -> np.ndarray:
        return self.decode_sequence(compressed_data)[0]

    def get_memory_breakdown(self) -> dict[str, Any]:
        """Return exact byte accounting across I-Frame, motion vectors, flags, and intra blocks."""
        total = (
            self._iframe_bytes
            + self._mv_bytes
            + self._flags_bytes
            + self._intra_bytes
            + self._header_bytes
        )
        return {
            "total_bytes": total,
            "components": {
                "I-Frame (VQ)": self._iframe_bytes,
                f"Motion Vectors ({self._mv_block_count} blks x 2B)": self._mv_bytes,
                "Block Flags (1-bit)": self._flags_bytes,
                f"Intra Updates ({self._intra_block_count} blks, zlib)": self._intra_bytes,
                "Header": self._header_bytes,
            },
            "layout_summary": (
                f"{self._frame_count}f: I-Frame + {self._mv_block_count} MV + "
                f"{self._intra_block_count} intra"
            ),
            "formula": (
                f"{self._iframe_bytes:,} (I) + {self._mv_bytes:,} (MV) + "
                f"{self._flags_bytes:,} (flags) + {self._intra_bytes:,} (intra) + "
                f"{self._header_bytes} (hdr) = {total:,} B"
            ),
        }
