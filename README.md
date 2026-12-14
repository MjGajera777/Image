# Ultimate-Sprite-Compressor

A modular Python benchmarking and memory-compression pipeline for evaluating
game character sprite codecs in terms of **exact in-memory VRAM footprint**,
**visual fidelity (PSNR & SSIM)**, and **encode/decode latency**.

## Repository Structure

```text
Ultimate-Sprite-Compressor/
├── assets/
│   ├── generate_placeholder.py   # Procedural Torgran sprite generator
│   └── torgran.png               # Default 512x512 RGBA test sprite
├── src/
│   ├── codecs/
│   │   ├── base_codec.py         # Abstract BaseSpriteCodec interface
│   │   ├── raw_baseline.py       # Uncompressed 32-bit RGBA baseline
│   │   ├── vq_codebook.py        # 4x4 Block Vector Quantization (MiniBatchKMeans)
│   │   ├── delta_mux_folder.py   # Hierarchical 2x2/4x4 Delta-MUX folding
│   │   ├── msdf_edge.py          # Downsampled Signed Distance Field + RGB grid
│   │   └── webp_avif_disk.py     # WebP perceptual & PNG lossless buffer benchmarks
│   └── pipeline/
│       ├── input_loader.py       # Loads sprite & computes raw RGBA VRAM metadata
│       ├── runner.py             # Times encode/decode & computes PSNR/SSIM
│       └── output_reporter.py    # Rich dashboard, comparison_grid.png, reports
├── main.py                       # CLI entry point (argparse)
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run on the default Torgran sprite
```bash
python main.py
```

If `assets/torgran.png` is missing, the pipeline automatically generates a
high-resolution procedural 512×512 RGBA placeholder sprite so it runs
immediately out of the box.

### 3. Custom CLI examples
```bash
# Run on a custom sprite
python main.py --input path/to/hero_sprite.png

# Run a subset of codecs with custom hyperparameters
python main.py --codecs raw vq delta_mux msdf --block-size 4 --vq-clusters 256 --delta-bits 4 --msdf-scale 8

# List available codec slugs
python main.py --list-codecs
```

## Outputs

Every run writes a timestamped folder `outputs/<timestamp>_<image_name>/` containing:
1. **Rich Terminal Dashboard** — formatted comparison table with VRAM footprint, compression ratio, RAM layout breakdown, PSNR (dB), SSIM, and encode/decode ms.
2. **`comparison_grid.png`** — side-by-side visual comparison with an automatically detected **2x+ nearest-neighbor zoomed crop inset** on a high-detail region (face/armor/weapon).
3. **`benchmark_report.md` & `metrics.json`** — exact byte-math formulas, component breakdowns, structural trade-offs, and recommended game asset types per codec.

## Adding a New Codec

1. Create a subclass of `BaseSpriteCodec` in `src/codecs/`.
2. Implement `.encode(image_array)`, `.decode(compressed_data)`, and `.get_memory_breakdown()`.
3. Register the codec in `src/codecs/__init__.py` (`AVAILABLE_CODEC_SLUGS` and `build_codec_registry`).
