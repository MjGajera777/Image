"""Procedural high-resolution placeholder sprite generator for Torgran.

Creates a stylized 512x512 RGBA armored warrior character sprite with layered
steel plates, glowing rune accents, crisp weapon silhouettes, painterly shading,
and clean alpha transparency so the benchmark runs out of the box even when
``assets/torgran.png`` is not supplied by the user.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def generate_torgran_sprite(output_path: Path, size: int = 512) -> Path:
    """Generate and save a detailed stylized placeholder sprite at ``output_path``.

    Args:
        output_path: Destination PNG path.
        size: Square canvas dimension in pixels (default: 512).

    Returns:
        The resolved path of the generated PNG file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    s = size
    cx = s // 2
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    # 1. Flowing crimson cape behind the character
    cape_pts = [
        (int(s * 0.30), int(s * 0.33)),
        (int(s * 0.70), int(s * 0.33)),
        (int(s * 0.80), int(s * 0.88)),
        (int(s * 0.66), int(s * 0.83)),
        (int(s * 0.54), int(s * 0.91)),
        (int(s * 0.42), int(s * 0.84)),
        (int(s * 0.24), int(s * 0.89)),
    ]
    draw.polygon(cape_pts, fill=(138, 28, 36, 255), outline=(62, 12, 18, 255))
    # Subtle cape folds
    for offset, shade in [(-0.08, (165, 38, 46, 170)), (0.04, (98, 18, 25, 170)), (0.12, (158, 35, 42, 150))]:
        fold_pts = [
            (int(s * (0.48 + offset * 0.5)), int(s * 0.35)),
            (int(s * (0.52 + offset * 0.5)), int(s * 0.35)),
            (int(s * (0.56 + offset)), int(s * 0.86)),
            (int(s * (0.47 + offset)), int(s * 0.86)),
        ]
        draw.polygon(fold_pts, fill=shade)

    # 2. Battle axe shaft & crisp metallic double-blade (high-detail weapon edge)
    shaft_pts = [
        (int(s * 0.72), int(s * 0.14)),
        (int(s * 0.75), int(s * 0.14)),
        (int(s * 0.84), int(s * 0.86)),
        (int(s * 0.81), int(s * 0.86)),
    ]
    draw.polygon(shaft_pts, fill=(92, 62, 40, 255), outline=(42, 26, 16, 255))
    # Leather grip wraps
    for i in range(6):
        y = int(s * (0.48 + i * 0.045))
        x = int(s * (0.76 + i * 0.006))
        draw.line([(x, y), (x + int(s * 0.036), y - 4)], fill=(54, 34, 22, 255), width=max(2, s // 128))
    # Axe blade
    blade_pts = [
        (int(s * 0.73), int(s * 0.19)),
        (int(s * 0.90), int(s * 0.10)),
        (int(s * 0.95), int(s * 0.24)),
        (int(s * 0.91), int(s * 0.39)),
        (int(s * 0.74), int(s * 0.32)),
    ]
    draw.polygon(blade_pts, fill=(148, 164, 180, 255), outline=(34, 42, 52, 255))
    # Blade gleaming bevel
    bevel_pts = [
        (int(s * 0.84), int(s * 0.135)),
        (int(s * 0.90), int(s * 0.10)),
        (int(s * 0.95), int(s * 0.24)),
        (int(s * 0.91), int(s * 0.39)),
        (int(s * 0.86), int(s * 0.365)),
        (int(s * 0.90), int(s * 0.245)),
    ]
    draw.polygon(bevel_pts, fill=(218, 232, 244, 255))
    # Glowing rune etched on axe head
    draw.line(
        [(int(s * 0.80), int(s * 0.20)), (int(s * 0.84), int(s * 0.26)), (int(s * 0.79), int(s * 0.30))],
        fill=(64, 224, 255, 255),
        width=max(2, s // 170),
    )

    # 3. Boots & Armored Greaves
    for side in (-1, 1):
        gx0 = cx + side * int(s * 0.12) - int(s * 0.075)
        gx1 = cx + side * int(s * 0.12) + int(s * 0.075)
        draw.rounded_rectangle(
            [gx0, int(s * 0.68), gx1, int(s * 0.90)],
            radius=int(s * 0.02),
            fill=(74, 84, 98, 255),
            outline=(26, 32, 40, 255),
            width=max(2, s // 170),
        )
        # Knee guard
        ky = int(s * 0.73)
        draw.ellipse(
            [gx0 - 4, ky - int(s * 0.035), gx1 + 4, ky + int(s * 0.035)],
            fill=(168, 134, 72, 255),
            outline=(68, 48, 20, 255),
            width=max(2, s // 200),
        )
        # Boot toe
        draw.rounded_rectangle(
            [gx0 - 6, int(s * 0.86), gx1 + 6, int(s * 0.93)],
            radius=int(s * 0.022),
            fill=(52, 44, 42, 255),
            outline=(20, 16, 16, 255),
            width=max(2, s // 170),
        )

    # 4. Heavy Torso Cuirass
    torso_pts = [
        (int(s * 0.31), int(s * 0.34)),
        (int(s * 0.69), int(s * 0.34)),
        (int(s * 0.64), int(s * 0.71)),
        (int(s * 0.36), int(s * 0.71)),
    ]
    draw.polygon(torso_pts, fill=(88, 100, 116, 255), outline=(24, 30, 38, 255))
    # Chest plate segments
    chest_hi = [
        (int(s * 0.35), int(s * 0.37)),
        (int(s * 0.65), int(s * 0.37)),
        (int(s * 0.60), int(s * 0.56)),
        (int(s * 0.40), int(s * 0.56)),
    ]
    draw.polygon(chest_hi, fill=(118, 132, 148, 255), outline=(36, 44, 54, 255))
    # Gold trim & glowing chest core rune
    draw.line(
        [(int(s * 0.36), int(s * 0.37)), (int(s * 0.50), int(s * 0.53)), (int(s * 0.64), int(s * 0.37))],
        fill=(212, 170, 78, 255),
        width=max(3, s // 100),
    )
    draw.polygon(
        [
            (cx, int(s * 0.42)),
            (cx + int(s * 0.045), int(s * 0.48)),
            (cx, int(s * 0.54)),
            (cx - int(s * 0.045), int(s * 0.48)),
        ],
        fill=(48, 214, 255, 255),
        outline=(210, 248, 255, 255),
    )
    # Waist belt & buckle
    draw.rectangle(
        [int(s * 0.35), int(s * 0.60), int(s * 0.65), int(s * 0.66)],
        fill=(78, 52, 34, 255),
        outline=(30, 18, 10, 255),
        width=max(2, s // 180),
    )
    draw.rounded_rectangle(
        [cx - int(s * 0.055), int(s * 0.585), cx + int(s * 0.055), int(s * 0.675)],
        radius=6,
        fill=(216, 174, 72, 255),
        outline=(78, 54, 18, 255),
        width=max(2, s // 180),
    )

    # 5. Round Dwarven Shield (left hand)
    sh_cx, sh_cy = int(s * 0.22), int(s * 0.54)
    sh_r = int(s * 0.145)
    draw.ellipse(
        [sh_cx - sh_r, sh_cy - sh_r, sh_cx + sh_r, sh_cy + sh_r],
        fill=(92, 68, 44, 255),
        outline=(198, 158, 72, 255),
        width=max(4, s // 64),
    )
    # Shield wood plank lines
    for dx in (-0.06, 0.0, 0.06):
        lx = sh_cx + int(s * dx)
        dy = int(math.sqrt(max(0, sh_r**2 - (lx - sh_cx) ** 2))) - 6
        draw.line([(lx, sh_cy - dy), (lx, sh_cy + dy)], fill=(58, 40, 24, 200), width=max(1, s // 256))
    # Shield iron boss
    boss_r = int(s * 0.048)
    draw.ellipse(
        [sh_cx - boss_r, sh_cy - boss_r, sh_cx + boss_r, sh_cy + boss_r],
        fill=(182, 194, 208, 255),
        outline=(44, 52, 64, 255),
        width=max(2, s // 160),
    )
    # Shield rivets
    for angle_deg in range(0, 360, 45):
        rad = math.radians(angle_deg)
        rx = sh_cx + int((sh_r - max(8, s // 42)) * math.cos(rad))
        ry = sh_cy + int((sh_r - max(8, s // 42)) * math.sin(rad))
        rr = max(2, s // 110)
        draw.ellipse([rx - rr, ry - rr, rx + rr, ry + rr], fill=(232, 214, 158, 255))

    # 6. Layered Pauldrons (shoulders)
    for side in (-1, 1):
        px = cx + side * int(s * 0.21)
        py = int(s * 0.36)
        prx, pry = int(s * 0.11), int(s * 0.085)
        draw.ellipse(
            [px - prx, py - pry, px + prx, py + pry],
            fill=(102, 114, 130, 255),
            outline=(26, 32, 42, 255),
            width=max(2, s // 160),
        )
        draw.arc(
            [px - prx + 5, py - pry + 5, px + prx - 5, py + pry - 5],
            start=190 if side == -1 else 210,
            end=350 if side == -1 else 330,
            fill=(218, 178, 86, 255),
            width=max(3, s // 128),
        )

    # 7. Horned Helm, Face & Glowing Visor Eyes (prime high-detail crop target)
    # Curved iron horns
    for side in (-1, 1):
        horn_pts = [
            (cx + side * int(s * 0.11), int(s * 0.19)),
            (cx + side * int(s * 0.20), int(s * 0.12)),
            (cx + side * int(s * 0.24), int(s * 0.06)),
            (cx + side * int(s * 0.19), int(s * 0.16)),
            (cx + side * int(s * 0.13), int(s * 0.25)),
        ]
        draw.polygon(horn_pts, fill=(216, 206, 184, 255), outline=(68, 60, 48, 255))

    # Helmet dome
    draw.ellipse(
        [cx - int(s * 0.14), int(s * 0.11), cx + int(s * 0.14), int(s * 0.36)],
        fill=(116, 128, 144, 255),
        outline=(28, 34, 42, 255),
        width=max(2, s // 150),
    )
    # Helm crest
    draw.rounded_rectangle(
        [cx - int(s * 0.025), int(s * 0.08), cx + int(s * 0.025), int(s * 0.24)],
        radius=4,
        fill=(216, 172, 72, 255),
        outline=(72, 50, 18, 255),
        width=max(2, s // 200),
    )
    # Face shadow under visor
    draw.rounded_rectangle(
        [cx - int(s * 0.10), int(s * 0.21), cx + int(s * 0.10), int(s * 0.31)],
        radius=8,
        fill=(32, 34, 42, 255),
    )
    # Glowing cyan visor eyes
    for side in (-1, 1):
        ex = cx + side * int(s * 0.044)
        ey = int(s * 0.255)
        draw.ellipse(
            [ex - int(s * 0.022), ey - int(s * 0.011), ex + int(s * 0.022), ey + int(s * 0.011)],
            fill=(76, 232, 255, 255),
        )
        draw.ellipse(
            [ex - int(s * 0.010), ey - int(s * 0.005), ex + int(s * 0.010), ey + int(s * 0.005)],
            fill=(230, 252, 255, 255),
        )

    # Braided dwarven beard with gold clasps
    beard_pts = [
        (cx - int(s * 0.115), int(s * 0.295)),
        (cx + int(s * 0.115), int(s * 0.295)),
        (cx + int(s * 0.10), int(s * 0.42)),
        (cx + int(s * 0.055), int(s * 0.46)),
        (cx, int(s * 0.50)),
        (cx - int(s * 0.055), int(s * 0.46)),
        (cx - int(s * 0.10), int(s * 0.42)),
    ]
    draw.polygon(beard_pts, fill=(148, 86, 46, 255), outline=(64, 34, 16, 255))
    for bx in (-0.06, -0.02, 0.02, 0.06):
        x = cx + int(s * bx)
        draw.line(
            [(x, int(s * 0.305)), (x + int(s * bx * 0.15), int(s * 0.45))],
            fill=(196, 128, 74, 210),
            width=max(2, s // 180),
        )
    # Beard clasps
    for side in (-1, 1):
        clx = cx + side * int(s * 0.052)
        draw.rectangle(
            [clx - 7, int(s * 0.39), clx + 7, int(s * 0.415)],
            fill=(224, 182, 78, 255),
            outline=(88, 60, 18, 255),
        )

    # 8. Add subtle painterly directional lighting & metallic texture noise
    arr = np.array(img, dtype=np.float32)
    alpha_mask = arr[:, :, 3] > 0

    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32) / s
    # Warm key-light from top-left, cool rim from right
    light = 1.12 - 0.32 * (xx * 0.55 + yy * 0.45)
    rng = np.random.default_rng(seed=42)
    grain = rng.normal(0.0, 4.5, size=(s, s, 1)).astype(np.float32)

    rgb = arr[:, :, :3] * light[:, :, None] + grain
    # Rim highlight near top-right silhouette
    edge_glow = np.array(img.split()[3].filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
    rgb[:, :, 0] += edge_glow * 24.0 * (1.0 - yy)
    rgb[:, :, 1] += edge_glow * 34.0 * (1.0 - yy)
    rgb[:, :, 2] += edge_glow * 46.0 * (1.0 - yy)

    arr[:, :, :3] = np.where(alpha_mask[:, :, None], np.clip(rgb, 0, 255), 0.0)
    final_img = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    final_img.save(output_path, format="PNG")
    return output_path.resolve()


if __name__ == "__main__":
    default_target = Path(__file__).resolve().parent / "torgran.png"
    saved = generate_torgran_sprite(default_target, size=512)
    print(f"Generated placeholder sprite: {saved}")
