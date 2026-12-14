"""Output generation: Rich terminal dashboard, comparison grid PNG, and report."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.pipeline.input_loader import SpriteAsset
from src.pipeline.runner import BenchmarkResult


def _fmt_bytes(num_bytes: int) -> str:
    """Format byte counts concisely in KB or MB."""
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    return f"{num_bytes / 1024:.1f} KB"


def _fmt_psnr(psnr_db: float) -> str:
    """Format PSNR dB cleanly, handling lossless infinity."""
    if math.isinf(psnr_db):
        return "∞ dB"
    return f"{psnr_db:.2f} dB"


def create_output_dir(base_dir: Path, image_name: str) -> Path:
    """Create a timestamped run directory ``outputs/<timestamp>_<image_name>/``."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in image_name)
    out_dir = Path(base_dir) / f"{timestamp}_{safe_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def print_terminal_dashboard(
    asset: SpriteAsset,
    results: Sequence[BenchmarkResult],
    output_dir: Path,
) -> None:
    """Render the formatted Rich terminal benchmark dashboard."""
    console = Console()

    info = (
        f"[bold cyan]Asset:[/bold cyan] {asset.path.name}  "
        f"[bold cyan]Dimensions:[/bold cyan] {asset.width}x{asset.height} ({asset.original_mode}, "
        f"{asset.bit_depth_per_channel}-bit/ch)  "
        f"[bold cyan]Raw RGBA VRAM:[/bold cyan] {_fmt_bytes(asset.raw_vram_bytes)} "
        f"({asset.raw_vram_bytes:,} B)  "
        f"[bold cyan]Disk Size:[/bold cyan] {_fmt_bytes(asset.disk_bytes)}"
    )
    console.print(
        Panel(
            info,
            title="[bold white]Ultimate-Sprite-Compressor Benchmark[/bold white]",
            border_style="bright_cyan",
            padding=(0, 2),
        )
    )

    table = Table(
        box=box.ROUNDED,
        show_header=True,
        header_style="bold magenta",
        show_lines=True,
        expand=True,
    )
    table.add_column("Codec", style="bold white", no_wrap=False, ratio=2)
    table.add_column("VRAM (Comp / Raw)", justify="right", ratio=2)
    table.add_column("Ratio", justify="right", style="cyan", ratio=1)
    table.add_column("Memory Layout Breakdown", style="dim white", ratio=3)
    table.add_column("PSNR (dB)", justify="right", ratio=1)
    table.add_column("SSIM", justify="right", ratio=1)
    table.add_column("Enc (ms)", justify="right", ratio=1)
    table.add_column("Dec (ms)", justify="right", ratio=1)

    for res in results:
        if res.ssim >= 0.98:
            ssim_style = "bold green"
        elif res.ssim >= 0.90:
            ssim_style = "yellow"
        else:
            ssim_style = "red"

        ratio_str = f"{res.compression_ratio:.1f}x smaller" if res.compression_ratio > 1.01 else "1.0x (raw)"
        mem_str = f"{_fmt_bytes(res.compressed_bytes)} / {_fmt_bytes(res.raw_vram_bytes)}"
        layout = str(res.memory_breakdown.get("layout_summary", ""))

        table.add_row(
            res.codec_name,
            mem_str,
            ratio_str,
            layout,
            _fmt_psnr(res.psnr_db),
            Text(f"{res.ssim:.4f}", style=ssim_style),
            f"{res.encode_ms:.1f}",
            f"{res.decode_ms:.1f}",
        )

    console.print(table)


def _find_high_detail_crop(image_rgba: np.ndarray, crop_size: int) -> tuple[int, int, int, int]:
    """Locate a high-detail square crop window using RGB gradient energy + alpha."""
    h, w, _ = image_rgba.shape
    cs = min(crop_size, h, w)
    if cs == h and cs == w:
        return (0, 0, w, h)

    rgb = image_rgba[:, :, :3].astype(np.float32)
    alpha = (image_rgba[:, :, 3].astype(np.float32) / 255.0)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    energy = (gx + gy) * (0.25 + 0.75 * alpha)

    # Slight vertical preference toward upper-center (character face / helm / weapon)
    yy = np.linspace(1.25, 0.75, h, dtype=np.float32)[:, None]
    weighted = energy * yy

    # Fast integral-image sliding window sum
    integ = np.pad(weighted, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    win_sums = (
        integ[cs:, cs:]
        - integ[:-cs, cs:]
        - integ[cs:, :-cs]
        + integ[:-cs, :-cs]
    )
    best_idx = int(np.argmax(win_sums))
    best_y, best_x = divmod(best_idx, win_sums.shape[1])
    return (best_x, best_y, best_x + cs, best_y + cs)


def _make_checkerboard(width: int, height: int, tile: int = 12) -> Image.Image:
    """Create a subtle dark-slate checkerboard for transparent sprite previews."""
    yy = np.arange(height)[:, None] // tile
    xx = np.arange(width)[None, :] // tile
    grid = (xx + yy) % 2
    arr = np.empty((height, width, 3), dtype=np.uint8)
    arr[grid == 0] = (36, 41, 50)
    arr[grid == 1] = (48, 55, 66)
    return Image.fromarray(arr, mode="RGB")


def _composite_on_checker(rgba: np.ndarray, tile: int = 12) -> Image.Image:
    """Composite an RGBA numpy array onto a subtle dark checkerboard."""
    h, w, _ = rgba.shape
    bg = _make_checkerboard(w, h, tile=tile).convert("RGBA")
    fg = Image.fromarray(rgba, mode="RGBA")
    return Image.alpha_composite(bg, fg).convert("RGB")


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp TrueType font if available, falling back to Pillow default."""
    candidates = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def generate_comparison_grid(
    asset: SpriteAsset,
    results: Sequence[BenchmarkResult],
    output_path: Path,
) -> Path:
    """Generate side-by-side comparison PNG with 2x zoomed detail crop insets."""
    panels: list[tuple[str, str, str, np.ndarray]] = [
        (
            "Original (Source)",
            f"VRAM: {_fmt_bytes(asset.raw_vram_bytes)} (1.0x)",
            "SSIM: 1.0000 | PSNR: ∞ dB",
            asset.image_rgba,
        )
    ]
    for res in results:
        panels.append(
            (
                res.codec_name,
                f"RAM: {_fmt_bytes(res.compressed_bytes)} ({res.compression_ratio:.1f}x)",
                f"SSIM: {res.ssim:.4f} | PSNR: {_fmt_psnr(res.psnr_db)}",
                res.reconstructed_rgba,
            )
        )

    # Panel geometry scaled neatly around a 360px display width
    display_w = 340
    scale = display_w / max(1, asset.width)
    display_h = max(180, int(round(asset.height * scale)))

    # Choose detail crop roughly 22% of the sprite width, displayed at 2x zoom inside inset
    crop_src_size = max(48, min(asset.width, asset.height, int(round(min(asset.width, asset.height) * 0.24))))
    crop_box = _find_high_detail_crop(asset.image_rgba, crop_src_size)
    cx0, cy0, cx1, cy1 = crop_box

    inset_h = 190
    inset_w = display_w
    banner_h = 74
    gap_y = 14
    pad = 16

    cols = min(len(panels), 4)
    rows = math.ceil(len(panels) / cols)
    panel_w = display_w + pad * 2
    panel_h = banner_h + display_h + gap_y + inset_h + pad * 2

    canvas_w = cols * panel_w + (cols + 1) * 16
    canvas_h = 64 + rows * panel_h + (rows + 1) * 16
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 22, 29))
    draw = ImageDraw.Draw(canvas)

    font_title = _load_font(26)
    font_sub = _load_font(15)
    font_banner_title = _load_font(17)
    font_banner_meta = _load_font(13)
    font_tag = _load_font(12)

    draw.text(
        (20, 18),
        f"Ultimate-Sprite-Compressor  |  {asset.path.name} ({asset.width}x{asset.height} RGBA)",
        fill=(235, 242, 250),
        font=font_title,
    )

    accent_color = (72, 212, 255)
    border_color = (56, 66, 82)
    card_bg = (26, 31, 41)

    for idx, (title, line1, line2, rgba) in enumerate(panels):
        row = idx // cols
        col = idx % cols
        x0 = 16 + col * (panel_w + 16)
        y0 = 64 + 16 + row * (panel_h + 16)

        draw.rounded_rectangle(
            [x0, y0, x0 + panel_w, y0 + panel_h],
            radius=10,
            fill=card_bg,
            outline=border_color,
            width=2,
        )

        # Header banner inside panel
        draw.rounded_rectangle(
            [x0 + 6, y0 + 6, x0 + panel_w - 6, y0 + banner_h],
            radius=6,
            fill=(34, 41, 54),
        )
        draw.text((x0 + 16, y0 + 12), title, fill=(255, 255, 255), font=font_banner_title)
        draw.text((x0 + 16, y0 + 35), line1, fill=accent_color, font=font_banner_meta)
        draw.text((x0 + 16, y0 + 53), line2, fill=(196, 208, 224), font=font_banner_meta)

        # Main sprite preview with detail crop marker
        img_x = x0 + pad
        img_y = y0 + banner_h + 8
        comp = _composite_on_checker(rgba, tile=14).resize(
            (display_w, display_h),
            resample=Image.Resampling.LANCZOS,
        )
        canvas.paste(comp, (img_x, img_y))
        draw.rectangle([img_x, img_y, img_x + display_w, img_y + display_h], outline=border_color, width=1)

        bx0 = img_x + int(round(cx0 * scale))
        by0 = img_y + int(round(cy0 * scale))
        bx1 = img_x + int(round(cx1 * scale))
        by1 = img_y + int(round(cy1 * scale))
        draw.rectangle([bx0, by0, bx1, by1], outline=(255, 198, 66), width=2)

        # 2x+ zoomed-in crop inset (NEAREST so pixels/blockiness stay honest!)
        inset_x = x0 + pad
        inset_y = img_y + display_h + gap_y
        crop_rgba = rgba[cy0:cy1, cx0:cx1, :]
        crop_comp = _composite_on_checker(crop_rgba, tile=8)
        inset_img = crop_comp.resize((inset_w, inset_h), resample=Image.Resampling.NEAREST)
        canvas.paste(inset_img, (inset_x, inset_y))
        draw.rectangle(
            [inset_x, inset_y, inset_x + inset_w, inset_y + inset_h],
            outline=(255, 198, 66),
            width=2,
        )
        # Small corner badge on inset
        draw.rectangle([inset_x + 4, inset_y + 4, inset_x + 168, inset_y + 24], fill=(18, 22, 29))
        draw.text(
            (inset_x + 10, inset_y + 7),
            "2x+ Detail Crop (nearest)",
            fill=(255, 214, 102),
            font=font_tag,
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return output_path


def generate_benchmark_reports(
    asset: SpriteAsset,
    results: Sequence[BenchmarkResult],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write ``benchmark_report.md`` and ``metrics.json`` into ``output_dir``."""
    output_dir = Path(output_dir)
    md_path = output_dir / "benchmark_report.md"
    json_path = output_dir / "metrics.json"

    # 1. Machine-readable metrics.json
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "asset": asset.to_metadata_dict(),
        "results": [r.to_metrics_dict() for r in results],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 2. Human-readable benchmark_report.md
    lines: list[str] = [
        f"# Sprite Compression Benchmark Report: `{asset.path.name}`",
        "",
        "## 1. Source Asset Summary",
        "",
        "| Property | Value |",
        "| :--- | :--- |",
        f"| **File Path** | `{asset.path}` |",
        f"| **Dimensions** | {asset.width} × {asset.height} px |",
        f"| **Original Mode** | `{asset.original_mode}` ({asset.bit_depth_per_channel}-bit/channel) |",
        f"| **Has Transparency** | {'Yes' if asset.has_transparency else 'No'} |",
        f"| **Uncompressed RGBA VRAM** | **{_fmt_bytes(asset.raw_vram_bytes)}** (`{asset.raw_vram_bytes:,}` bytes) |",
        f"| **Source File Size on Disk** | {_fmt_bytes(asset.disk_bytes)} (`{asset.disk_bytes:,}` bytes) |",
        "",
        "## 2. Summary Comparison Table",
        "",
        "| Codec | Compressed Memory | Ratio | Savings | PSNR (dB) | SSIM | Encode (ms) | Decode (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for res in results:
        lines.append(
            f"| **{res.codec_name}** | {_fmt_bytes(res.compressed_bytes)} "
            f"(`{res.compressed_bytes:,}` B) | {res.compression_ratio:.2f}x | "
            f"{res.savings_pct:.1f}% | {_fmt_psnr(res.psnr_db)} | {res.ssim:.4f} | "
            f"{res.encode_ms:.2f} | {res.decode_ms:.2f} |"
        )

    lines.extend(["", "## 3. Per-Codec Technical Deep Dive", ""])

    for res in results:
        bd = res.memory_breakdown
        lines.extend(
            [
                f"### {res.codec_name} (`{res.codec_slug}`)",
                "",
                f"{res.description}",
                "",
                f"- **Exact Byte Math:** `{bd.get('formula', '')}`",
                f"- **Memory Layout:** {bd.get('layout_summary', '')}",
                f"- **Structural Breakdown:**",
            ]
        )
        components: dict[str, int] = bd.get("components", {})
        for comp_name, comp_bytes in components.items():
            pct = (comp_bytes / max(1, res.compressed_bytes)) * 100.0
            lines.append(f"  - {comp_name}: `{comp_bytes:,}` B ({pct:.1f}%)")

        lines.extend(
            [
                f"- **Quality:** PSNR = `{_fmt_psnr(res.psnr_db)}`, SSIM = `{res.ssim:.4f}`",
                f"- **Latency:** Encode = `{res.encode_ms:.2f} ms`, Decode = `{res.decode_ms:.2f} ms`",
                f"- **Trade-offs:** {res.tradeoffs}",
                f"- **Recommended Game Asset Type:** {res.best_for}",
                "",
            ]
        )

    lines.extend(
        [
            "## 4. Visual Inspection",
            "",
            "See `comparison_grid.png` in this directory for a side-by-side comparison "
            "with a 2x+ nearest-neighbor zoomed inset on the automatically selected "
            "high-detail region (face/helm/weapon/edges).",
            "",
        ]
    )

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, json_path


def write_all_outputs(
    asset: SpriteAsset,
    results: Sequence[BenchmarkResult],
    base_output_dir: Path,
) -> Path:
    """Create timestamped run folder and emit all three required benchmark outputs."""
    out_dir = create_output_dir(base_output_dir, asset.name)
    generate_comparison_grid(asset, results, out_dir / "comparison_grid.png")
    generate_benchmark_reports(asset, results, out_dir)
    print_terminal_dashboard(asset, results, out_dir)
    return out_dir
