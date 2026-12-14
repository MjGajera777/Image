"""CLI entry point for the Ultimate-Sprite-Compressor benchmarking pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import json
import time

import numpy as np
from PIL import Image
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.codecs import AVAILABLE_CODEC_SLUGS, build_codec_registry
from src.codecs.temporal_motion import TemporalMotionCodec
from src.geometry import (
    MaxRectsAtlasPacker,
    bake_normal_map,
    crop_sequence_deltas,
    extract_palette_lut,
    reconstruct_from_lut,
    tint_palette_lut,
    trim_sprite_mesh,
)
from src.generators import (
    WFCSolver,
    default_dungeon_rules,
    generate_symmetry_gear,
    load_rules_json,
    slice_character_rig,
)
from src.pipeline.input_loader import ensure_default_asset, load_sprite
from src.pipeline.output_reporter import create_output_dir, write_all_outputs
from src.pipeline.runner import run_benchmark

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_ROOT / "assets" / "torgran.png"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the sprite compressor benchmark."""
    parser = argparse.ArgumentParser(
        prog="Ultimate-Sprite-Compressor",
        description=(
            "End-to-end sprite memory-compression benchmarking pipeline evaluating "
            "VRAM footprint, PSNR/SSIM fidelity, and encode/decode latency."
        ),
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=f"Path to input sprite image (defaults to {DEFAULT_INPUT.relative_to(PROJECT_ROOT)}).",
    )
    parser.add_argument(
        "--codecs",
        "--codec",
        dest="codecs",
        nargs="+",
        default=["all"],
        help=(
            "Space-separated codec slugs to run, or 'all'. "
            f"Available: {', '.join(AVAILABLE_CODEC_SLUGS)}."
        ),
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
        help="Number of timed encode/decode iterations after 1 warm-up run (default: 10).",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=4,
        choices=[2, 4, 8],
        help="Block size for VQ Codebook and Delta-MUX codecs (default: 4).",
    )
    parser.add_argument(
        "--vq-clusters",
        type=int,
        default=256,
        help="Number of K-Means codebook centroids for VQ (default: 256 -> 1-byte index).",
    )
    parser.add_argument(
        "--delta-bits",
        type=int,
        default=2,
        choices=[2, 4],
        help="Bits per signed delta offset in Delta-MUX Folder (default: 2).",
    )
    parser.add_argument(
        "--msdf-scale",
        type=int,
        default=8,
        help="Downsample factor for MSDF Edge Field grid (default: 8).",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=75,
        help="Quality factor (1-100) for DCT-II quantization (default: 75).",
    )
    parser.add_argument(
        "--format",
        dest="ktx2_format",
        type=str,
        default="BC7",
        choices=["BC7", "ASTC_4x4", "ASTC_6x6", "ASTC_8x8", "ASTC_12x12"],
        help="Hardware block compression format for KTX2 wrapper (default: BC7).",
    )
    parser.add_argument(
        "--webp-quality",
        type=int,
        default=80,
        help="Quality factor (1-100) for perceptual WebP comparison (default: 80).",
    )
    parser.add_argument(
        "--sequence",
        type=Path,
        default=None,
        help="Path to directory of sequential animation PNG frames (Milestone 4 temporal pipeline).",
    )
    parser.add_argument(
        "--search-radius",
        type=int,
        default=16,
        help="Motion-vector SAD search radius in pixels for temporal codec (default: 16).",
    )
    parser.add_argument(
        "--atlas-size",
        type=int,
        default=1024,
        choices=[256, 512, 1024, 2048, 4096],
        help="Power-of-two atlas size for MaxRects packing (default: 1024).",
    )
    parser.add_argument(
        "--geom-trim",
        action="store_true",
        help="Generate tight alpha-trimmed polygon mesh JSON (Milestone 5).",
    )
    parser.add_argument(
        "--bake-normals",
        action="store_true",
        help="Bake OpenGL tangent-space normal map PNG from luminance (Milestone 5).",
    )
    parser.add_argument(
        "--generate-lut",
        action="store_true",
        help="Extract 8-bit luminance index map and 256x1 Palette LUT PNGs (Milestone 5).",
    )
    parser.add_argument(
        "--generate-wfc",
        action="store_true",
        help="Generate a procedural dungeon map via Wave Function Collapse (Milestone 7).",
    )
    parser.add_argument(
        "--rules",
        type=Path,
        default=None,
        help="Path to WFC rules JSON file (defaults to built-in dungeon rules).",
    )
    parser.add_argument(
        "--size",
        type=int,
        nargs="+",
        default=[32, 32],
        help="WFC grid dimensions: --size W [H] (default: 32 32).",
    )
    parser.add_argument(
        "--auto-rig",
        type=Path,
        default=None,
        help="Slice a static character sprite into bone parts & skeleton.json (Milestone 7).",
    )
    parser.add_argument(
        "--output-rig",
        type=Path,
        default=None,
        help="Destination folder for auto-rigged skeleton.json and limb PNGs.",
    )
    parser.add_argument(
        "--generate-gear",
        action="store_true",
        help="Generate procedural symmetric RPG gear icon PNG (Milestone 7).",
    )
    parser.add_argument(
        "--gear-size",
        type=int,
        default=64,
        help="Pixel size for symmetry gear icon (default: 64).",
    )
    parser.add_argument(
        "--symmetry",
        type=str,
        default="bilateral",
        choices=["bilateral", "rotational"],
        help="Symmetry mode for procedural gear icon (default: bilateral).",
    )
    parser.add_argument(
        "--output-dir",
        "--output",
        dest="output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Base output directory for timestamped benchmark folders (default: outputs).",
    )
    parser.add_argument(
        "--list-codecs",
        action="store_true",
        help="List all registered codec slugs and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute the full Input -> Compression -> Output & Benchmark pipeline."""
    args = parse_args(argv)

    if args.list_codecs:
        print("Available codecs:")
        for slug in AVAILABLE_CODEC_SLUGS:
            print(f"  - {slug}")
        print("  - temporal (sequence mode via --sequence)")
        return 0

    if args.sequence is not None:
        return _run_sequence_mode(args)

    if args.generate_wfc:
        return _run_wfc_mode(args)

    if args.auto_rig is not None:
        return _run_autorig_mode(args)

    if args.generate_gear:
        return _run_gear_mode(args)

    if args.geom_trim or args.bake_normals or args.generate_lut:
        return _run_geometry_mode(args)

    input_path = args.input if args.input is not None else ensure_default_asset(DEFAULT_INPUT)
    asset = load_sprite(input_path)

    registry = build_codec_registry(
        block_size=args.block_size,
        vq_clusters=args.vq_clusters,
        delta_bits=args.delta_bits,
        msdf_scale=args.msdf_scale,
        dct_quality=args.quality,
        ktx2_format=args.ktx2_format,
        webp_quality=args.webp_quality,
    )

    if "all" in [c.lower() for c in args.codecs]:
        selected = [registry[slug] for slug in AVAILABLE_CODEC_SLUGS]
    else:
        selected = []
        for raw_slug in args.codecs:
            slug = raw_slug.lower()
            if slug not in registry:
                print(
                    f"Error: unknown codec '{raw_slug}'. "
                    f"Choose from: {', '.join(AVAILABLE_CODEC_SLUGS)}",
                    file=sys.stderr,
                )
                return 2
            selected.append(registry[slug])

    results = run_benchmark(asset, selected, iterations=args.iterations)
    write_all_outputs(asset, results, args.output_dir)
    return 0


def _run_sequence_mode(args: argparse.Namespace) -> int:
    """Execute Milestone 4 multi-frame temporal & dirty-rect atlas pipeline."""
    seq_dir = Path(args.sequence).expanduser().resolve()
    if not seq_dir.exists() or not seq_dir.is_dir():
        print(f"Error: sequence directory not found: {seq_dir}", file=sys.stderr)
        return 2

    frame_paths = sorted(seq_dir.glob("*.png"))
    if not frame_paths:
        print(f"Error: no PNG frames found in: {seq_dir}", file=sys.stderr)
        return 2

    frames = [load_sprite(p).image_rgba for p in frame_paths]
    h, w, _ = frames[0].shape
    raw_seq_bytes = int(len(frames) * w * h * 4)

    # 1. Dirty-rect cropping + MaxRects atlas packing stats
    dirty_rects = crop_sequence_deltas(frames, threshold=2)
    dirty_bytes = sum(int(dr.image_rgba.nbytes) for dr in dirty_rects if dr is not None)
    try:
        packer = MaxRectsAtlasPacker(atlas_size=args.atlas_size, padding=2)
        pack_result = packer.pack(dirty_rects)
        atlas_bytes = pack_result.total_atlas_bytes
        atlas_count = len(pack_result.atlases)
    except ValueError:
        atlas_bytes = 0
        atlas_count = 0

    # 2. Temporal I/P-Frame motion-vector compression
    codec = TemporalMotionCodec(search_radius=args.search_radius)
    t0 = time.perf_counter()
    payload = codec.encode_sequence(frames)
    enc_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    _ = codec.decode_sequence(payload)
    dec_ms = (time.perf_counter() - t1) * 1000.0

    bd = codec.get_memory_breakdown()
    comp_bytes = int(bd["total_bytes"])
    ratio = raw_seq_bytes / max(1, comp_bytes)

    out_dir = create_output_dir(args.output_dir, f"{seq_dir.name}_temporal")
    report = {
        "sequence_dir": str(seq_dir),
        "frame_count": len(frames),
        "resolution": [w, h],
        "raw_sequence_vram_bytes": raw_seq_bytes,
        "dirty_rect_total_bytes": dirty_bytes,
        "dirty_rect_ratio": round(raw_seq_bytes / max(1, dirty_bytes), 3),
        "atlas_count": atlas_count,
        "atlas_total_bytes": atlas_bytes,
        "temporal_compressed_bytes": comp_bytes,
        "temporal_ratio": round(ratio, 3),
        "encode_ms": round(enc_ms, 3),
        "decode_ms": round(dec_ms, 3),
        "memory_breakdown": bd,
    }
    (out_dir / "temporal_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    console = Console()
    console.print(
        Panel(
            f"[bold cyan]Sequence:[/bold cyan] {seq_dir.name} ({len(frames)} frames, {w}x{h} RGBA)  "
            f"[bold cyan]Raw VRAM:[/bold cyan] {raw_seq_bytes / (1024 * 1024):.2f} MB",
            title="[bold white]Milestone 4 — Temporal & Atlas Pipeline[/bold white]",
            border_style="bright_cyan",
        )
    )
    tbl = Table(show_header=True, header_style="bold magenta")
    tbl.add_column("Stage")
    tbl.add_column("Memory", justify="right")
    tbl.add_column("Ratio", justify="right", style="cyan")
    tbl.add_column("Details")
    tbl.add_row("Raw Uncompressed Sequence", f"{raw_seq_bytes / (1024 * 1024):.2f} MB", "1.0x", f"{len(frames)} × {w}x{h}x4B")
    tbl.add_row("Dirty-Rect Cropped Sum", f"{dirty_bytes / 1024:.1f} KB", f"{raw_seq_bytes / max(1, dirty_bytes):.1f}x", "Threshold τ=2")
    tbl.add_row(
        f"Temporal Motion (R=±{args.search_radius})",
        f"{comp_bytes / 1024:.1f} KB",
        f"{ratio:.1f}x",
        f"{bd['layout_summary']} | enc {enc_ms:.1f}ms / dec {dec_ms:.1f}ms",
    )
    console.print(tbl)
    return 0


def _run_geometry_mode(args: argparse.Namespace) -> int:
    """Execute Milestone 5 geometry trimming, normal baking, and Palette LUT extraction."""
    input_path = args.input if args.input is not None else ensure_default_asset(DEFAULT_INPUT)
    asset = load_sprite(input_path)
    out_dir = create_output_dir(args.output_dir, f"{asset.name}_geom")

    console = Console()
    tbl = Table(
        title=f"Milestone 5 — Geometry & Shader Artifacts ({asset.path.name})",
        show_header=True,
        header_style="bold magenta",
    )
    tbl.add_column("Artifact")
    tbl.add_column("Summary")
    tbl.add_column("Output File")

    if args.geom_trim:
        mesh = trim_sprite_mesh(asset.image_rgba)
        mesh_path = out_dir / "trimmed_mesh.json"
        mesh_path.write_text(json.dumps(mesh.to_dict(), indent=2), encoding="utf-8")
        tbl.add_row(
            "Polygon Mesh Trim",
            f"{len(mesh.vertices)} verts, {len(mesh.indices) // 3} tris | "
            f"{mesh.overdraw_savings_pct:.1f}% overdraw eliminated",
            mesh_path.name,
        )

    if args.bake_normals:
        normals = bake_normal_map(asset.image_rgba, bump_strength=2.0)
        norm_path = out_dir / "normal_map.png"
        Image.fromarray(normals, mode="RGB").save(norm_path, format="PNG")
        tbl.add_row(
            "Tangent Normal Map",
            f"{normals.shape[1]}x{normals.shape[0]} OpenGL RGB (flat=[128,128,255])",
            norm_path.name,
        )

    if args.generate_lut:
        lut_res = extract_palette_lut(asset.image_rgba, lut_size=256)
        idx_path = out_dir / "luminance_index.png"
        lut_path = out_dir / "palette_lut.png"
        rec_path = out_dir / "lut_reconstructed.png"
        frost_path = out_dir / "lut_frost_variant.png"

        Image.fromarray(lut_res.index_map, mode="L").save(idx_path, format="PNG")
        Image.fromarray(lut_res.palette_lut, mode="RGBA").save(lut_path, format="PNG")
        rec = reconstruct_from_lut(lut_res.index_map, lut_res.palette_lut, lut_res.alpha_map)
        Image.fromarray(rec, mode="RGBA").save(rec_path, format="PNG")
        frost_lut = tint_palette_lut(lut_res.palette_lut, (0.65, 1.05, 1.35))
        frost = reconstruct_from_lut(lut_res.index_map, frost_lut, lut_res.alpha_map)
        Image.fromarray(frost, mode="RGBA").save(frost_path, format="PNG")

        tbl.add_row(
            "Palette LUT (256x1)",
            f"Index {lut_res.index_map.shape[1]}x{lut_res.index_map.shape[0]} + LUT 256x1 RGBA",
            f"{idx_path.name}, {lut_path.name}, {frost_path.name}",
        )

    console.print(tbl)
    return 0


def _run_wfc_mode(args: argparse.Namespace) -> int:
    """Execute Milestone 7 Wave Function Collapse procedural map generator."""
    rules = load_rules_json(args.rules) if args.rules is not None else default_dungeon_rules()
    gw = int(args.size[0])
    gh = int(args.size[1]) if len(args.size) >= 2 else gw

    solver = WFCSolver(rules=rules, seed=42)
    result = solver.solve(width=gw, height=gh, tile_px=12)

    out_dir = create_output_dir(args.output_dir, f"wfc_{gw}x{gh}")
    img_path = out_dir / "wfc_map.png"
    grid_path = out_dir / "wfc_grid.json"
    Image.fromarray(result.preview_rgba, mode="RGBA").save(img_path, format="PNG")
    grid_path.write_text(
        json.dumps(
            {
                "width": gw,
                "height": gh,
                "backtracks": result.backtracks,
                "tile_names": result.tile_names,
                "grid": result.grid.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    Console().print(
        f"[bold green]WFC solved {gw}x{gh} grid[/bold green] "
        f"(backtracks={result.backtracks}) -> [cyan]{img_path}[/cyan]"
    )
    return 0


def _run_autorig_mode(args: argparse.Namespace) -> int:
    """Execute Milestone 7 automated character bone slicer & rig exporter."""
    asset = load_sprite(args.auto_rig)
    out_dir = (
        args.output_rig
        if args.output_rig is not None
        else create_output_dir(args.output_dir, f"{asset.name}_rig")
    )
    rig = slice_character_rig(asset.image_rgba, output_dir=out_dir)
    bones = list(rig.skeleton["skeleton"]["bones"].keys())
    Console().print(
        f"[bold green]Auto-rigged {len(bones)} parts[/bold green] "
        f"({', '.join(bones)}) -> [cyan]{out_dir / 'skeleton.json'}[/cyan]"
    )
    return 0


def _run_gear_mode(args: argparse.Namespace) -> int:
    """Execute Milestone 7 procedural symmetry gear icon generator."""
    gear = generate_symmetry_gear(size=args.gear_size, symmetry=args.symmetry, seed=42)
    out_dir = create_output_dir(args.output_dir, f"gear_{args.symmetry}_{args.gear_size}")
    out_path = out_dir / f"gear_{args.symmetry}.png"
    Image.fromarray(gear, mode="RGBA").save(out_path, format="PNG")
    Console().print(
        f"[bold green]Generated {args.gear_size}x{args.gear_size} {args.symmetry} gear icon[/bold green] "
        f"-> [cyan]{out_path}[/cyan]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
