"""Interactive sprite compression viewer with split-screen wipe & live HUD.

Usage:
    python -m viewer.app --asset assets/torgran.png --init-codec vq
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from src.codecs import DeltaMuxFolderCodec, MSDFEdgeCodec, RawBaselineCodec, VQCodebookCodec
from src.geometry import bake_normal_map, extract_palette_lut, reconstruct_from_lut, tint_palette_lut
from src.pipeline.input_loader import ensure_default_asset, load_sprite
from viewer.gl_context import list_shader_files
from viewer.ui_overlay import HUDTelemetry, format_hud_lines

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ASSET = PROJECT_ROOT / "assets" / "torgran.png"

MODE_KEYS: dict[str, tuple[str, str]] = {
    "raw": ("1", "Raw RGBA Baseline"),
    "vq": ("2", "VQ Codebook (4x4, K=256)"),
    "delta_mux": ("3", "Delta-MUX (4x4, 2-bit)"),
    "msdf": ("4", "MSDF Edge Field (1/8x)"),
    "normal": ("5", "Normal-Map Phong Lit"),
    "lut": ("6", "Palette LUT (Frost Swap)"),
}


def _apply_phong_lighting(
    albedo_rgba: np.ndarray,
    normal_rgb: np.ndarray,
    light_dir: tuple[float, float, float],
) -> np.ndarray:
    """CPU-equivalent tangent-space Blinn-Phong lighting matching ``normal_phong.frag``."""
    albedo = albedo_rgba[:, :, :3].astype(np.float32) / 255.0
    normal = (normal_rgb.astype(np.float32) / 255.0) * 2.0 - 1.0
    n_len = np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-6)
    normal /= n_len

    lx, ly, lz = light_dir
    l_norm = max(1e-6, float(np.sqrt(lx * lx + ly * ly + lz * lz)))
    l_vec = np.array([lx / l_norm, ly / l_norm, lz / l_norm], dtype=np.float32)
    h_vec = l_vec + np.array([0.0, 0.0, 1.0], dtype=np.float32)
    h_vec /= max(1e-6, float(np.linalg.norm(h_vec)))

    ndotl = np.clip(np.sum(normal * l_vec[None, None, :], axis=2), 0.0, 1.0)
    ndoth = np.clip(np.sum(normal * h_vec[None, None, :], axis=2), 0.0, 1.0)
    diffuse = ndotl * 0.78
    specular = (ndoth**32) * 0.45

    lit = albedo * (0.25 + diffuse[:, :, None]) + specular[:, :, None]
    out_rgb = np.clip(np.rint(lit * 255.0), 0, 255).astype(np.uint8)
    return np.dstack([out_rgb, albedo_rgba[:, :, 3]])


def _prepare_modes(rgba: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, int], np.ndarray]:
    """Pre-encode all 6 viewer modes and compute their exact VRAM footprints."""
    frames: dict[str, np.ndarray] = {}
    vram: dict[str, int] = {}

    raw_c = RawBaselineCodec()
    frames["raw"] = raw_c.decode(raw_c.encode(rgba))
    vram["raw"] = int(raw_c.get_memory_breakdown()["total_bytes"])

    vq_c = VQCodebookCodec(block_size=4, num_centroids=256)
    frames["vq"] = vq_c.decode(vq_c.encode(rgba))
    vram["vq"] = int(vq_c.get_memory_breakdown()["total_bytes"])

    dm_c = DeltaMuxFolderCodec(block_size=4, delta_bits=2)
    frames["delta_mux"] = dm_c.decode(dm_c.encode(rgba))
    vram["delta_mux"] = int(dm_c.get_memory_breakdown()["total_bytes"])

    msdf_c = MSDFEdgeCodec(downsample_factor=8)
    frames["msdf"] = msdf_c.decode(msdf_c.encode(rgba))
    vram["msdf"] = int(msdf_c.get_memory_breakdown()["total_bytes"])

    normals = bake_normal_map(rgba, bump_strength=2.0)
    frames["normal"] = _apply_phong_lighting(rgba, normals, (0.4, -0.4, 0.85))
    vram["normal"] = int(rgba.nbytes + normals.nbytes)

    lut_res = extract_palette_lut(rgba, lut_size=256)
    frost_lut = tint_palette_lut(lut_res.palette_lut, (0.65, 1.05, 1.35))
    frames["lut"] = reconstruct_from_lut(lut_res.index_map, frost_lut, lut_res.alpha_map)
    vram["lut"] = lut_res.total_bytes

    return frames, vram, normals


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="viewer.app",
        description="Interactive split-screen sprite compression viewer (ModernGL / Pygame).",
    )
    parser.add_argument(
        "--asset",
        type=Path,
        default=None,
        help="Path to input sprite PNG (defaults to assets/torgran.png).",
    )
    parser.add_argument(
        "--init-codec",
        type=str,
        default="vq",
        choices=list(MODE_KEYS.keys()),
        help="Initial active codec mode (default: vq).",
    )
    parser.add_argument(
        "--headless-check",
        action="store_true",
        help="Verify shader files and encode all modes without opening a window.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    asset_path = args.asset if args.asset is not None else ensure_default_asset(DEFAULT_ASSET)
    asset = load_sprite(asset_path)
    frames, vram, normals = _prepare_modes(asset.image_rgba)
    shaders = list_shader_files()

    if args.headless_check:
        print(f"Viewer ready: {asset.path.name} ({asset.width}x{asset.height})")
        print(f"Loaded {len(shaders)} GLSL shaders: {', '.join(shaders.keys())}")
        for slug, (key, label) in MODE_KEYS.items():
            print(f"  [{key}] {label}: {vram[slug]:,} B")
        return 0

    try:
        import pygame
    except ImportError:
        print("Error: pygame (or pygame-ce) is required for the interactive viewer.", file=sys.stderr)
        return 2

    # Check whether ModernGL is available for reporting backend status
    try:
        import moderngl  # type: ignore[import-not-found]  # noqa: F401
        backend = "ModernGL + Pygame"
    except ImportError:
        backend = "Pygame Preview (install moderngl for GLSL)"

    pygame.init()
    win_w = max(860, min(1100, asset.width + 160))
    win_h = max(640, min(860, asset.height + 160))
    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption(f"Ultimate-Sprite-Compressor Viewer — {asset.path.name}")
    font = pygame.font.SysFont("consolas", 15)
    clock = pygame.time.Clock()

    # Fit large sprites cleanly inside the viewport while preserving aspect ratio
    avail_w = win_w - 40
    avail_h = win_h - 120
    fit_scale = min(1.0, avail_w / max(1, asset.width), avail_h / max(1, asset.height))
    disp_w = max(1, int(round(asset.width * fit_scale)))
    disp_h = max(1, int(round(asset.height * fit_scale)))

    # Pre-build Pygame surfaces scaled to viewport for snappy 60+ FPS split-screen wiping
    def _to_surface(arr: np.ndarray) -> pygame.Surface:
        surf = pygame.image.frombuffer(arr.tobytes(), (arr.shape[1], arr.shape[0]), "RGBA").convert_alpha()
        if disp_w != arr.shape[1] or disp_h != arr.shape[0]:
            surf = pygame.transform.smoothscale(surf, (disp_w, disp_h))
        return surf

    surfaces = {slug: _to_surface(arr) for slug, arr in frames.items()}
    raw_surf = surfaces["raw"]

    active = args.init_codec
    split_x = 0.5
    running = True

    while running:
        t_start = time.perf_counter()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_1:
                    active = "raw"
                elif event.key == pygame.K_2:
                    active = "vq"
                elif event.key == pygame.K_3:
                    active = "delta_mux"
                elif event.key == pygame.K_4:
                    active = "msdf"
                elif event.key == pygame.K_5:
                    active = "normal"
                elif event.key == pygame.K_6:
                    active = "lut"
                elif event.key == pygame.K_LEFT:
                    split_x = max(0.0, split_x - 0.05)
                elif event.key == pygame.K_RIGHT:
                    split_x = min(1.0, split_x + 0.05)
            elif event.type == pygame.MOUSEMOTION and pygame.mouse.get_pressed()[0]:
                mx, my = event.pos
                split_x = max(0.0, min(1.0, mx / max(1, win_w)))
                if active == "normal":
                    lx = (mx / max(1, win_w)) * 2.0 - 1.0
                    ly = (my / max(1, win_h)) * 2.0 - 1.0
                    lit = _apply_phong_lighting(asset.image_rgba, normals, (lx, ly, 0.75))
                    surfaces["normal"] = _to_surface(lit)

        screen.fill((20, 24, 32))
        spr_x = (win_w - disp_w) // 2
        spr_y = 20 + (avail_h - disp_h) // 2
        wipe_px = int(round(split_x * disp_w))

        # Left side: Raw baseline; Right side: Active compressed mode
        if wipe_px > 0:
            screen.blit(raw_surf, (spr_x, spr_y), area=pygame.Rect(0, 0, wipe_px, disp_h))
        if wipe_px < disp_w:
            screen.blit(
                surfaces[active],
                (spr_x + wipe_px, spr_y),

                area=pygame.Rect(wipe_px, 0, disp_w - wipe_px, disp_h),
            )
        # Split-screen divider line
        div_x = spr_x + wipe_px
        pygame.draw.line(screen, (72, 212, 255), (div_x, spr_y), (div_x, spr_y + disp_h), 2)

        # Bottom HUD telemetry panel
        fps = clock.get_fps()
        frame_ms = (time.perf_counter() - t_start) * 1000.0
        key_label, codec_label = MODE_KEYS[active]
        telemetry = HUDTelemetry(
            codec_label=codec_label,
            codec_key=key_label,
            vram_bytes=vram[active],
            raw_vram_bytes=asset.raw_vram_bytes,
            fps=fps,
            frame_ms=frame_ms,
            split_x=split_x,
            backend=backend,
        )
        pygame.draw.rect(screen, (28, 34, 46), pygame.Rect(0, win_h - 84, win_w, 84))
        for row, line in enumerate(format_hud_lines(telemetry)):
            txt = font.render(line, True, (226, 236, 248))
            screen.blit(txt, (16, win_h - 74 + row * 24))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
