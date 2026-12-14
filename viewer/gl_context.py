"""ModernGL 3.3+ Core context manager with shader loading & VRAM tracking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

SHADERS_DIR = Path(__file__).resolve().parent / "shaders"


def list_shader_files() -> dict[str, Path]:
    """Return mapping of shader filename -> resolved path for verification."""
    if not SHADERS_DIR.exists():
        return {}
    return {p.name: p for p in sorted(SHADERS_DIR.glob("*")) if p.is_file()}


def load_shader_source(filename: str) -> str:
    """Read GLSL source text from ``viewer/shaders/<filename>``."""
    path = SHADERS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Shader file not found: {path}")
    return path.read_text(encoding="utf-8")


class GLContextManager:
    """Thin wrapper around ModernGL managing textures, programs, and GPU VRAM telemetry.

    Supports both windowed OpenGL 3.3+ Core contexts (hosted by Pygame) and
    standalone/offscreen contexts for automated shader compilation checks.
    """

    def __init__(self, standalone: bool = False) -> None:
        try:
            import moderngl  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "moderngl is not installed. Run `pip install moderngl` for native GPU "
                "GLSL shader execution, or use the viewer's built-in Pygame fallback."
            ) from exc

        self._moderngl = moderngl
        self.ctx: Any = (
            moderngl.create_standalone_context(require=330)
            if standalone
            else moderngl.create_context(require=330)
        )
        self._textures: dict[str, Any] = {}
        self._vram_bytes: dict[str, int] = {}

    def compile_program(self, vert_file: str, frag_file: str) -> Any:
        """Compile and link a GLSL vertex + fragment shader program."""
        return self.ctx.program(
            vertex_shader=load_shader_source(vert_file),
            fragment_shader=load_shader_source(frag_file),
        )

    def upload_texture(
        self,
        name: str,
        size: tuple[int, int],
        components: int,
        data: bytes,
        nearest: bool = True,
    ) -> Any:
        """Upload raw bytes to a GPU texture unit and track exact allocated VRAM bytes."""
        if name in self._textures:
            self._textures[name].release()
        tex = self.ctx.texture(size, components, data)
        filt = self._moderngl.NEAREST if nearest else self._moderngl.LINEAR
        tex.filter = (filt, filt)
        tex.repeat_x = False
        tex.repeat_y = False
        self._textures[name] = tex
        self._vram_bytes[name] = len(data)
        return tex

    def total_vram_bytes(self) -> int:
        """Total GPU bytes currently allocated across managed textures."""
        return sum(self._vram_bytes.values())

    def release(self) -> None:
        """Release all managed GPU textures and context resources."""
        for tex in self._textures.values():
            tex.release()
        self._textures.clear()
        self._vram_bytes.clear()
        self.ctx.release()
