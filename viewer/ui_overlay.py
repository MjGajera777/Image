"""Immediate-mode telemetry HUD formatter for the interactive sprite viewer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HUDTelemetry:
    """Snapshot of live viewer metrics rendered inside the overlay bar."""

    codec_label: str
    codec_key: str
    vram_bytes: int
    raw_vram_bytes: int
    fps: float
    frame_ms: float
    split_x: float
    backend: str

    @property
    def compression_ratio(self) -> float:
        return self.raw_vram_bytes / max(1, self.vram_bytes)


def format_hud_lines(telemetry: HUDTelemetry) -> list[str]:
    """Format concise HUD status lines for terminal or Pygame overlay rendering."""
    vram_kb = telemetry.vram_bytes / 1024.0
    raw_kb = telemetry.raw_vram_bytes / 1024.0
    return [
        f"Backend: {telemetry.backend}  |  Mode [{telemetry.codec_key}]: {telemetry.codec_label}",
        f"VRAM: {vram_kb:.1f} KB / {raw_kb:.1f} KB ({telemetry.compression_ratio:.1f}x)  |  "
        f"FPS: {telemetry.fps:.1f} ({telemetry.frame_ms:.2f} ms)",
        f"Split Wipe: {telemetry.split_x * 100.0:.0f}%  |  "
        "Keys: [1]Raw [2]VQ [3]Delta-MUX [4]MSDF [5]NormalLit [6]PaletteLUT  [<-/->]Wipe  [ESC]Quit",
    ]
