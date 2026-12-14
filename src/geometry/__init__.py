"""Geometry optimization utilities: dirty-rect cropping, atlases, meshes, LUTs, normals."""

from .atlas_packer import AtlasEntry, AtlasPackResult, MaxRectsAtlasPacker
from .dirty_rect_cropper import DirtyRect, crop_dirty_region, crop_sequence_deltas
from .normal_map_baker import bake_normal_map
from .palette_lut import (
    PaletteLUTResult,
    extract_palette_lut,
    reconstruct_from_lut,
    tint_palette_lut,
)
from .polygon_mesh_trimmer import TrimmedMesh, trim_sprite_mesh

__all__ = [
    "AtlasEntry",
    "AtlasPackResult",
    "DirtyRect",
    "MaxRectsAtlasPacker",
    "PaletteLUTResult",
    "TrimmedMesh",
    "bake_normal_map",
    "crop_dirty_region",
    "crop_sequence_deltas",
    "extract_palette_lut",
    "reconstruct_from_lut",
    "tint_palette_lut",
    "trim_sprite_mesh",
]
