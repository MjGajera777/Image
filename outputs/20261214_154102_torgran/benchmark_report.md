# Sprite Compression Benchmark Report: `torgran.png`

## 1. Source Asset Summary

| Property | Value |
| :--- | :--- |
| **File Path** | `C:\Github Repos\Image\assets\torgran.png` |
| **Dimensions** | 1728 × 2304 px |
| **Original Mode** | `RGBA` (8-bit/channel) |
| **Has Transparency** | No |
| **Uncompressed RGBA VRAM** | **15.19 MB** (`15,925,248` bytes) |
| **Source File Size on Disk** | 7.38 MB (`7,737,259` bytes) |

## 2. Summary Comparison Table

| Codec | Compressed Memory | Ratio | Savings | PSNR (dB) | SSIM | Encode (ms) | Decode (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw RGBA Baseline** | 15.19 MB (`15,925,248` B) | 1.00x | 0.0% | ∞ dB | 1.0000 | 4.37 | 4.32 |
| **VQ Codebook (4x4, K=256)** | 259.0 KB (`265,224` B) | 60.04x | 98.3% | 32.09 dB | 0.8902 | 2440.80 | 13.32 |
| **Delta-MUX (4x4, 2-bit)** | 5.70 MB (`5,971,978` B) | 2.67x | 62.5% | 36.86 dB | 0.9512 | 395.78 | 163.20 |
| **MSDF Edge (1/8x grid)** | 243.0 KB (`248,840` B) | 64.00x | 98.4% | 27.60 dB | 0.7794 | 398.40 | 136.17 |
| **DCT-II 8x8 (q=75)** | 1.46 MB (`1,527,310` B) | 10.43x | 90.4% | 38.16 dB | 0.9566 | 563.40 | 164.67 |
| **KTX2 (BC7)** | 3.80 MB (`3,981,392` B) | 4.00x | 75.0% | 49.38 dB | 0.9960 | 691.79 | 3.10 |
| **WebP (q=80)** | 337.7 KB (`345,838` B) | 46.05x | 97.8% | 38.82 dB | 0.9574 | 523.16 | 85.49 |
| **PNG (Lossless)** | 5.96 MB (`6,245,637` B) | 2.55x | 60.8% | ∞ dB | 1.0000 | 2169.72 | 82.30 |

## 3. Per-Codec Technical Deep Dive

### Raw RGBA Baseline (`raw`)

Uncompressed 32-bit RGBA pixel buffer directly mirroring how standard uncompressed textures reside in GPU VRAM.

- **Exact Byte Math:** `1728 * 2304 * 4 = 15,925,248 B`
- **Memory Layout:** Flat 1728x2304x4B uint8 RGBA
- **Structural Breakdown:**
  - RGBA Pixel Buffer: `15,925,248` B (100.0%)
- **Quality:** PSNR = `∞ dB`, SSIM = `1.0000`
- **Latency:** Encode = `4.37 ms`, Decode = `4.32 ms`
- **Trade-offs:** Zero quality loss and instantaneous encode/decode, but consumes the maximum possible VRAM (4 bytes per pixel) with no spatial or palette reuse.
- **Recommended Game Asset Type:** Reference quality ceiling, tiny UI icons (<64x64), or render targets requiring frequent per-pixel CPU/GPU read-modify-write access.

### VQ Codebook (4x4, K=256) (`vq`)

Divides the sprite into fixed NxN blocks, learns a compact codebook of representative tile patterns via MiniBatchKMeans, and stores only an index map referencing those codebook entries.

- **Exact Byte Math:** `256*4*4*3 (RGB CB) + 256*4*4*1 (Alpha CB) + 576*432*1 (idx) + 8 (hdr) = 265,224 B`
- **Memory Layout:** CB 256x(4x4 RGBA) + 576x432x1B idx
- **Structural Breakdown:**
  - Codebook RGB: `12,288` B (4.6%)
  - Codebook Alpha: `4,096` B (1.5%)
  - Index Map (8-bit): `248,832` B (93.8%)
  - Header: `8` B (0.0%)
- **Quality:** PSNR = `32.09 dB`, SSIM = `0.8902`
- **Latency:** Encode = `2440.80 ms`, Decode = `13.32 ms`
- **Trade-offs:** Achieves very high VRAM compression ratios (often 16x-32x) with O(1) table-lookup decoding suitable for GPU shaders. Can introduce faint block seams or palette banding on unique, high-frequency gradients.
- **Recommended Game Asset Type:** Stylized 2D character sprites, tilemaps, cel-shaded artwork, and texture atlases with repeating color palettes or armor motifs.

### Delta-MUX (4x4, 2-bit) (`delta_mux`)

Hierarchical spatial folding that stores a full 8-bit RGBA anchor per local neighborhood block (2x2 or 4x4) and encodes remaining pixels as low-bit signed deltas unpacked via bitwise MUX logic.

- **Exact Byte Math:** `995,328 (anchor) + 995,328 (coarse) + 3,981,312 (fine) + 10 (hdr) = 5,971,978 B`
- **Memory Layout:** Anchor 576x432x4B + 2-bit packed deltas
- **Structural Breakdown:**
  - Anchor Layer (RGBA): `995,328` B (16.7%)
  - Coarse 2x2 Deltas (2-bit): `995,328` B (16.7%)
  - Fine Leaf Deltas (2-bit): `3,981,312` B (66.7%)
  - Header: `10` B (0.0%)
- **Quality:** PSNR = `36.86 dB`, SSIM = `0.9512`
- **Latency:** Encode = `395.78 ms`, Decode = `163.20 ms`
- **Trade-offs:** Extremely fast, deterministic encode/decode with zero iterative training and very smooth tonal fidelity on painterly gradients. Lower compression ratio than VQ/MSDF when high delta precision (4-bit) is selected, and visible step clipping across sharp high-contrast edges at 2-bit.
- **Recommended Game Asset Type:** Painterly character portraits, soft ambient VFX gradients, and dynamic runtime textures needing ultra-low encode latency without clustering.

### MSDF Edge (1/8x grid) (`msdf`)

Encodes the sprite silhouette as a tiny Euclidean Signed Distance Field (SDF) stored in int8 paired with a heavily downsampled RGB color field, then reconstructs crisp edges via smoothstep thresholding.

- **Exact Byte Math:** `216*288*1 (SDF) + 216*288*3 (RGB) + 8 (hdr) = 248,840 B`
- **Memory Layout:** SDF 216x288x1B + RGB 216x288x3B
- **Structural Breakdown:**
  - SDF Distance Grid (int8): `62,208` B (25.0%)
  - Low-Res RGB Grid: `186,624` B (75.0%)
  - Header: `8` B (0.0%)
- **Quality:** PSNR = `27.60 dB`, SSIM = `0.7794`
- **Latency:** Encode = `398.40 ms`, Decode = `136.17 ms`
- **Trade-offs:** Extreme memory savings (often 40x-64x smaller) with resolution-independent, razor-sharp outer silhouettes and UI edges. Heavily blurs or discards fine interior texture details (armor engravings, face features, brushwork).
- **Recommended Game Asset Type:** Vector-like UI icons, glyphs, skill badges, crisp logos, hit-mask silhouettes, and stylized flat-shaded props viewed at variable zoom levels.

### DCT-II 8x8 (q=75) (`dct`)

Converts RGB to ITU-R BT.601 YCbCr with 4:2:0 chroma subsampling, applies orthogonal 8x8 2D DCT-II frequency transforms, quantizes with scaled JPEG matrices, and accounts for zig-zag run-length encoded (RLE) byte streams.

- **Exact Byte Math:** `1,345,783 (Y) + 88,692 (Cb) + 88,942 (Cr) + 3,881 (A) + 12 (hdr) = 1,527,310 B`
- **Memory Layout:** YCbCr 4:2:0 DCT q=75 + zlib alpha
- **Structural Breakdown:**
  - Y Luma (8x8 RLE): `1,345,783` B (88.1%)
  - Cb Chroma 4:2:0 (RLE): `88,692` B (5.8%)
  - Cr Chroma 4:2:0 (RLE): `88,942` B (5.8%)
  - Alpha Plane (zlib): `3,881` B (0.3%)
  - Header: `12` B (0.0%)
- **Quality:** PSNR = `38.16 dB`, SSIM = `0.9566`
- **Latency:** Encode = `563.40 ms`, Decode = `164.67 ms`
- **Trade-offs:** Strong frequency-domain compression with smooth perceptual degradation and fast transform math. Like WebP/JPEG, requires CPU decompression before GPU sampling and can exhibit subtle ringing around ultra-sharp sprite edges at low quality settings.
- **Recommended Game Asset Type:** High-resolution painted portraits, detailed environment backdrops, and gradient-heavy VFX sheets stored in streaming asset bundles.

### KTX2 (BC7) (`ktx2`)

Wraps fixed-bitrate GPU-native block texture compression formats (BC7 BPTC and ASTC 4x4/6x6/8x8/12x12) inside a KTX2 container header, reporting exact 128-bit block payload sizes for real-time VRAM residency.

- **Exact Byte Math:** `432*576*16 (BC7 128-bit blocks) + 80 (KTX2 hdr) = 3,981,392 B`
- **Memory Layout:** BC7 8.00 bpp (simulated)
- **Structural Breakdown:**
  - BC7 Blocks (432x576x16B): `3,981,312` B (100.0%)
  - KTX2 Container Header: `80` B (0.0%)
- **Quality:** PSNR = `49.38 dB`, SSIM = `0.9960`
- **Latency:** Encode = `691.79 ms`, Decode = `3.10 ms`
- **Trade-offs:** Zero CPU decode overhead on modern GPUs because hardware texture units sample BC7/ASTC blocks directly in silicon. Fixed block footprints mean compression ratio is locked by format (4:1 for BC7/ASTC 4x4 up to 36:1 for ASTC 12x12) regardless of image simplicity.
- **Recommended Game Asset Type:** Production runtime character sprites, UI atlases, PBR textures, and shipped desktop/mobile game builds targeting direct GPU texture sampling.

### WebP (q=80) (`webp`)

Encodes the RGBA sprite into an in-memory WebP bitstream using Pillow to benchmark modern perceptual disk/download codecs against GPU-ready in-memory formats.

- **Exact Byte Math:** `len(webp_bytes[q=80]) = 345,838 B`
- **Memory Layout:** Compressed WebP stream (q=80)
- **Structural Breakdown:**
  - WebP Bitstream (q=80): `345,838` B (100.0%)
- **Quality:** PSNR = `38.82 dB`, SSIM = `0.9574`
- **Latency:** Encode = `523.16 ms`, Decode = `85.49 ms`
- **Trade-offs:** Excellent compression ratio and strong visual quality for storage and network streaming, but requires full CPU/entropy decoding into raw RGBA before the GPU can sample it as a texture.
- **Recommended Game Asset Type:** Asset distribution, patch downloads, web builds, and cold storage on disk where decode happens once during level loading.

### PNG (Lossless) (`png`)

Encodes the RGBA sprite into an optimized lossless PNG byte buffer (DEFLATE + scanline filtering) as a standard disk-size reference.

- **Exact Byte Math:** `len(png_bytes[lvl=6]) = 6,245,637 B`
- **Memory Layout:** Lossless PNG stream (lvl=6)
- **Structural Breakdown:**
  - PNG DEFLATE Stream: `6,245,637` B (100.0%)
- **Quality:** PSNR = `∞ dB`, SSIM = `1.0000`
- **Latency:** Encode = `2169.72 ms`, Decode = `82.30 ms`
- **Trade-offs:** Perfect bit-exact reconstruction, but still expands to full 32-bit RGBA in GPU VRAM once decoded and is typically larger than perceptual WebP.
- **Recommended Game Asset Type:** Source art archives, UI elements requiring bit-exact alpha/color, and build-pipeline intermediates before GPU texture cooking.

## 4. Visual Inspection

See `comparison_grid.png` in this directory for a side-by-side comparison with a 2x+ nearest-neighbor zoomed inset on the automatically selected high-detail region (face/helm/weapon/edges).
