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
| **Raw RGBA Baseline** | 1.00 MB (`1,048,576` B) | 1.00x | 0.0% | ∞ dB | 1.0000 | 0.24 | 0.24 |
| **VQ Codebook (4x4, K=256)** | 32.0 KB (`32,776` B) | 31.99x | 96.9% | 25.27 dB | 0.8697 | 246.98 | 0.93 |
| **Delta-MUX (4x4, 2-bit)** | 384.0 KB (`393,226` B) | 2.67x | 62.5% | 28.09 dB | 0.9407 | 25.42 | 10.00 |
| **MSDF Edge (1/8x grid)** | 16.0 KB (`16,392` B) | 63.97x | 98.4% | 23.31 dB | 0.7985 | 29.85 | 8.53 |
| **DCT-II 8x8 (q=75)** | 86.8 KB (`88,849` B) | 11.80x | 91.5% | 33.68 dB | 0.9206 | 36.52 | 10.83 |
| **KTX2 (BC7)** | 256.1 KB (`262,224` B) | 4.00x | 75.0% | 40.14 dB | 0.9961 | 43.15 | 0.26 |
| **WebP (q=80)** | 24.2 KB (`24,776` B) | 42.32x | 97.6% | 22.06 dB | 0.8869 | 39.04 | 6.14 |
| **PNG (Lossless)** | 217.6 KB (`222,859` B) | 4.71x | 78.7% | ∞ dB | 1.0000 | 51.03 | 3.66 |

## 3. Per-Codec Technical Deep Dive

### Raw RGBA Baseline (`raw`)

Uncompressed 32-bit RGBA pixel buffer directly mirroring how standard uncompressed textures reside in GPU VRAM.

- **Exact Byte Math:** `512 * 512 * 4 = 1,048,576 B`
- **Memory Layout:** Flat 512x512x4B uint8 RGBA
- **Structural Breakdown:**
  - RGBA Pixel Buffer: `1,048,576` B (100.0%)
- **Quality:** PSNR = `∞ dB`, SSIM = `1.0000`
- **Latency:** Encode = `0.24 ms`, Decode = `0.24 ms`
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
- **Latency:** Encode = `246.98 ms`, Decode = `0.93 ms`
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
- **Latency:** Encode = `25.42 ms`, Decode = `10.00 ms`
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
- **Latency:** Encode = `29.85 ms`, Decode = `8.53 ms`
- **Trade-offs:** Extreme memory savings (often 40x-64x smaller) with resolution-independent, razor-sharp outer silhouettes and UI edges. Heavily blurs or discards fine interior texture details (armor engravings, face features, brushwork).
- **Recommended Game Asset Type:** Vector-like UI icons, glyphs, skill badges, crisp logos, hit-mask silhouettes, and stylized flat-shaded props viewed at variable zoom levels.

### DCT-II 8x8 (q=75) (`dct`)

Converts RGB to ITU-R BT.601 YCbCr with 4:2:0 chroma subsampling, applies orthogonal 8x8 2D DCT-II frequency transforms, quantizes with scaled JPEG matrices, and accounts for zig-zag run-length encoded (RLE) byte streams.

- **Exact Byte Math:** `73,533 (Y) + 5,788 (Cb) + 5,804 (Cr) + 3,712 (A) + 12 (hdr) = 88,849 B`
- **Memory Layout:** YCbCr 4:2:0 DCT q=75 + zlib alpha
- **Structural Breakdown:**
  - Y Luma (8x8 RLE): `73,533` B (82.8%)
  - Cb Chroma 4:2:0 (RLE): `5,788` B (6.5%)
  - Cr Chroma 4:2:0 (RLE): `5,804` B (6.5%)
  - Alpha Plane (zlib): `3,712` B (4.2%)
  - Header: `12` B (0.0%)
- **Quality:** PSNR = `33.68 dB`, SSIM = `0.9206`
- **Latency:** Encode = `36.52 ms`, Decode = `10.83 ms`
- **Trade-offs:** Strong frequency-domain compression with smooth perceptual degradation and fast transform math. Like WebP/JPEG, requires CPU decompression before GPU sampling and can exhibit subtle ringing around ultra-sharp sprite edges at low quality settings.
- **Recommended Game Asset Type:** High-resolution painted portraits, detailed environment backdrops, and gradient-heavy VFX sheets stored in streaming asset bundles.

### KTX2 (BC7) (`ktx2`)

Wraps fixed-bitrate GPU-native block texture compression formats (BC7 BPTC and ASTC 4x4/6x6/8x8/12x12) inside a KTX2 container header, reporting exact 128-bit block payload sizes for real-time VRAM residency.

- **Exact Byte Math:** `128*128*16 (BC7 128-bit blocks) + 80 (KTX2 hdr) = 262,224 B`
- **Memory Layout:** BC7 8.00 bpp (simulated)
- **Structural Breakdown:**
  - BC7 Blocks (128x128x16B): `262,144` B (100.0%)
  - KTX2 Container Header: `80` B (0.0%)
- **Quality:** PSNR = `40.14 dB`, SSIM = `0.9961`
- **Latency:** Encode = `43.15 ms`, Decode = `0.26 ms`
- **Trade-offs:** Zero CPU decode overhead on modern GPUs because hardware texture units sample BC7/ASTC blocks directly in silicon. Fixed block footprints mean compression ratio is locked by format (4:1 for BC7/ASTC 4x4 up to 36:1 for ASTC 12x12) regardless of image simplicity.
- **Recommended Game Asset Type:** Production runtime character sprites, UI atlases, PBR textures, and shipped desktop/mobile game builds targeting direct GPU texture sampling.

### WebP (q=80) (`webp`)

Encodes the RGBA sprite into an in-memory WebP bitstream using Pillow to benchmark modern perceptual disk/download codecs against GPU-ready in-memory formats.

- **Exact Byte Math:** `len(webp_bytes[q=80]) = 24,776 B`
- **Memory Layout:** Compressed WebP stream (q=80)
- **Structural Breakdown:**
  - WebP Bitstream (q=80): `24,776` B (100.0%)
- **Quality:** PSNR = `22.06 dB`, SSIM = `0.8869`
- **Latency:** Encode = `39.04 ms`, Decode = `6.14 ms`
- **Trade-offs:** Excellent compression ratio and strong visual quality for storage and network streaming, but requires full CPU/entropy decoding into raw RGBA before the GPU can sample it as a texture.
- **Recommended Game Asset Type:** Asset distribution, patch downloads, web builds, and cold storage on disk where decode happens once during level loading.

### PNG (Lossless) (`png`)

Encodes the RGBA sprite into an optimized lossless PNG byte buffer (DEFLATE + scanline filtering) as a standard disk-size reference.

- **Exact Byte Math:** `len(png_bytes[lvl=6]) = 222,859 B`
- **Memory Layout:** Lossless PNG stream (lvl=6)
- **Structural Breakdown:**
  - PNG DEFLATE Stream: `222,859` B (100.0%)
- **Quality:** PSNR = `∞ dB`, SSIM = `1.0000`
- **Latency:** Encode = `51.03 ms`, Decode = `3.66 ms`
- **Trade-offs:** Perfect bit-exact reconstruction, but still expands to full 32-bit RGBA in GPU VRAM once decoded and is typically larger than perceptual WebP.
- **Recommended Game Asset Type:** Source art archives, UI elements requiring bit-exact alpha/color, and build-pipeline intermediates before GPU texture cooking.

## 4. Visual Inspection

See `comparison_grid.png` in this directory for a side-by-side comparison with a 2x+ nearest-neighbor zoomed inset on the automatically selected high-detail region (face/helm/weapon/edges).
