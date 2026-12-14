# Sprite Compression Benchmark Report: `torgran.png`

## 1. Source Asset Summary

| Property | Value |
| :--- | :--- |
| **File Path** | `C:\Github Repos\Image\assets\torgran.png` |
| **Dimensions** | 512 × 512 px |
| **Original Mode** | `RGBA` (8-bit/channel) |
| **Has Transparency** | Yes |
| **Uncompressed RGBA VRAM** | **1.00 MB** (`1,048,576` bytes) |
| **Source File Size on Disk** | 210.1 KB (`215,112` bytes) |

## 2. Summary Comparison Table

| Codec | Compressed Memory | Ratio | Savings | PSNR (dB) | SSIM | Encode (ms) | Decode (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw RGBA Baseline** | 1.00 MB (`1,048,576` B) | 1.00x | 0.0% | ∞ dB | 1.0000 | 0.25 | 0.25 |
| **VQ Codebook (4x4, K=256)** | 32.0 KB (`32,776` B) | 31.99x | 96.9% | 25.27 dB | 0.8697 | 298.54 | 0.97 |
| **Delta-MUX (4x4, 2-bit)** | 384.0 KB (`393,226` B) | 2.67x | 62.5% | 28.09 dB | 0.9407 | 26.11 | 10.27 |
| **MSDF Edge (1/8x grid)** | 16.0 KB (`16,392` B) | 63.97x | 98.4% | 23.31 dB | 0.7985 | 29.75 | 8.55 |
| **WebP (q=80)** | 24.2 KB (`24,776` B) | 42.32x | 97.6% | 22.06 dB | 0.8869 | 36.62 | 5.61 |
| **PNG (Lossless)** | 217.6 KB (`222,859` B) | 4.71x | 78.7% | ∞ dB | 1.0000 | 46.79 | 3.22 |

## 3. Per-Codec Technical Deep Dive

### Raw RGBA Baseline (`raw`)

Uncompressed 32-bit RGBA pixel buffer directly mirroring how standard uncompressed textures reside in GPU VRAM.

- **Exact Byte Math:** `512 * 512 * 4 = 1,048,576 B`
- **Memory Layout:** Flat 512x512x4B uint8 RGBA
- **Structural Breakdown:**
  - RGBA Pixel Buffer: `1,048,576` B (100.0%)
- **Quality:** PSNR = `∞ dB`, SSIM = `1.0000`
- **Latency:** Encode = `0.25 ms`, Decode = `0.25 ms`
- **Trade-offs:** Zero quality loss and instantaneous encode/decode, but consumes the maximum possible VRAM (4 bytes per pixel) with no spatial or palette reuse.
- **Recommended Game Asset Type:** Reference quality ceiling, tiny UI icons (<64x64), or render targets requiring frequent per-pixel CPU/GPU read-modify-write access.

### VQ Codebook (4x4, K=256) (`vq`)

Divides the sprite into fixed NxN blocks, learns a compact codebook of representative tile patterns via MiniBatchKMeans, and stores only an index map referencing those codebook entries.

- **Exact Byte Math:** `256*4*4*3 (RGB CB) + 256*4*4*1 (Alpha CB) + 128*128*1 (idx) + 8 (hdr) = 32,776 B`
- **Memory Layout:** CB 256x(4x4 RGBA) + 128x128x1B idx
- **Structural Breakdown:**
  - Codebook RGB: `12,288` B (37.5%)
  - Codebook Alpha: `4,096` B (12.5%)
  - Index Map (8-bit): `16,384` B (50.0%)
  - Header: `8` B (0.0%)
- **Quality:** PSNR = `25.27 dB`, SSIM = `0.8697`
- **Latency:** Encode = `298.54 ms`, Decode = `0.97 ms`
- **Trade-offs:** Achieves very high VRAM compression ratios (often 16x-32x) with O(1) table-lookup decoding suitable for GPU shaders. Can introduce faint block seams or palette banding on unique, high-frequency gradients.
- **Recommended Game Asset Type:** Stylized 2D character sprites, tilemaps, cel-shaded artwork, and texture atlases with repeating color palettes or armor motifs.

### Delta-MUX (4x4, 2-bit) (`delta_mux`)

Hierarchical spatial folding that stores a full 8-bit RGBA anchor per local neighborhood block (2x2 or 4x4) and encodes remaining pixels as low-bit signed deltas unpacked via bitwise MUX logic.

- **Exact Byte Math:** `65,536 (anchor) + 65,536 (coarse) + 262,144 (fine) + 10 (hdr) = 393,226 B`
- **Memory Layout:** Anchor 128x128x4B + 2-bit packed deltas
- **Structural Breakdown:**
  - Anchor Layer (RGBA): `65,536` B (16.7%)
  - Coarse 2x2 Deltas (2-bit): `65,536` B (16.7%)
  - Fine Leaf Deltas (2-bit): `262,144` B (66.7%)
  - Header: `10` B (0.0%)
- **Quality:** PSNR = `28.09 dB`, SSIM = `0.9407`
- **Latency:** Encode = `26.11 ms`, Decode = `10.27 ms`
- **Trade-offs:** Extremely fast, deterministic encode/decode with zero iterative training and very smooth tonal fidelity on painterly gradients. Lower compression ratio than VQ/MSDF when high delta precision (4-bit) is selected, and visible step clipping across sharp high-contrast edges at 2-bit.
- **Recommended Game Asset Type:** Painterly character portraits, soft ambient VFX gradients, and dynamic runtime textures needing ultra-low encode latency without clustering.

### MSDF Edge (1/8x grid) (`msdf`)

Encodes the sprite silhouette as a tiny Euclidean Signed Distance Field (SDF) stored in int8 paired with a heavily downsampled RGB color field, then reconstructs crisp edges via smoothstep thresholding.

- **Exact Byte Math:** `64*64*1 (SDF) + 64*64*3 (RGB) + 8 (hdr) = 16,392 B`
- **Memory Layout:** SDF 64x64x1B + RGB 64x64x3B
- **Structural Breakdown:**
  - SDF Distance Grid (int8): `4,096` B (25.0%)
  - Low-Res RGB Grid: `12,288` B (75.0%)
  - Header: `8` B (0.0%)
- **Quality:** PSNR = `23.31 dB`, SSIM = `0.7985`
- **Latency:** Encode = `29.75 ms`, Decode = `8.55 ms`
- **Trade-offs:** Extreme memory savings (often 40x-64x smaller) with resolution-independent, razor-sharp outer silhouettes and UI edges. Heavily blurs or discards fine interior texture details (armor engravings, face features, brushwork).
- **Recommended Game Asset Type:** Vector-like UI icons, glyphs, skill badges, crisp logos, hit-mask silhouettes, and stylized flat-shaded props viewed at variable zoom levels.

### WebP (q=80) (`webp`)

Encodes the RGBA sprite into an in-memory WebP bitstream using Pillow to benchmark modern perceptual disk/download codecs against GPU-ready in-memory formats.

- **Exact Byte Math:** `len(webp_bytes[q=80]) = 24,776 B`
- **Memory Layout:** Compressed WebP stream (q=80)
- **Structural Breakdown:**
  - WebP Bitstream (q=80): `24,776` B (100.0%)
- **Quality:** PSNR = `22.06 dB`, SSIM = `0.8869`
- **Latency:** Encode = `36.62 ms`, Decode = `5.61 ms`
- **Trade-offs:** Excellent compression ratio and strong visual quality for storage and network streaming, but requires full CPU/entropy decoding into raw RGBA before the GPU can sample it as a texture.
- **Recommended Game Asset Type:** Asset distribution, patch downloads, web builds, and cold storage on disk where decode happens once during level loading.

### PNG (Lossless) (`png`)

Encodes the RGBA sprite into an optimized lossless PNG byte buffer (DEFLATE + scanline filtering) as a standard disk-size reference.

- **Exact Byte Math:** `len(png_bytes[lvl=6]) = 222,859 B`
- **Memory Layout:** Lossless PNG stream (lvl=6)
- **Structural Breakdown:**
  - PNG DEFLATE Stream: `222,859` B (100.0%)
- **Quality:** PSNR = `∞ dB`, SSIM = `1.0000`
- **Latency:** Encode = `46.79 ms`, Decode = `3.22 ms`
- **Trade-offs:** Perfect bit-exact reconstruction, but still expands to full 32-bit RGBA in GPU VRAM once decoded and is typically larger than perceptual WebP.
- **Recommended Game Asset Type:** Source art archives, UI elements requiring bit-exact alpha/color, and build-pipeline intermediates before GPU texture cooking.

## 4. Visual Inspection

See `comparison_grid.png` in this directory for a side-by-side comparison with a 2x+ nearest-neighbor zoomed inset on the automatically selected high-detail region (face/helm/weapon/edges).
