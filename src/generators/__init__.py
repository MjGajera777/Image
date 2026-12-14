"""Procedural synthesis and automated skeletal rigging tools (Milestone 7)."""

from .auto_rig_slicer import RigExportResult, slice_character_rig
from .symmetry_gear import generate_symmetry_gear
from .wfc_procedural import WFCResult, WFCSolver, default_dungeon_rules, load_rules_json

__all__ = [
    "RigExportResult",
    "WFCResult",
    "WFCSolver",
    "default_dungeon_rules",
    "generate_symmetry_gear",
    "load_rules_json",
    "slice_character_rig",
]
