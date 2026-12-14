"""Deterministic Wave Function Collapse (WFC) tile solver with Shannon entropy."""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Opposite direction lookup for symmetric adjacency propagation
_OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}
_DELTA = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}


@dataclass(frozen=True)
class WFCResult:
    """Solved WFC tile grid and rendered RGBA map preview."""

    grid: np.ndarray            # Shape: (H, W), int32 tile indices
    tile_names: list[str]       # Mapping from index -> tile name
    preview_rgba: np.ndarray    # Rendered RGBA preview image
    backtracks: int


def default_dungeon_rules() -> dict[str, Any]:
    """Built-in dungeon tileset rules guaranteeing clean zero-setup WFC generation."""
    return {
        "tiles": [
            {"name": "floor", "weight": 4.0, "color": [86, 92, 104, 255]},
            {"name": "wall", "weight": 2.0, "color": [42, 46, 56, 255]},
            {"name": "corridor", "weight": 3.0, "color": [116, 112, 98, 255]},
            {"name": "torch_floor", "weight": 1.0, "color": [224, 152, 62, 255]},
            {"name": "water", "weight": 1.5, "color": [48, 114, 168, 255]},
        ],
        "adjacency": {
            "floor": ["floor", "wall", "corridor", "torch_floor", "water"],
            "wall": ["wall", "floor", "corridor"],
            "corridor": ["corridor", "floor", "wall", "torch_floor"],
            "torch_floor": ["floor", "corridor"],
            "water": ["water", "floor"],
        },
    }


def load_rules_json(rules_path: str | Path) -> dict[str, Any]:
    """Load a WFC tileset rules dictionary from a JSON file."""
    path = Path(rules_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"WFC rules file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


class WFCSolver:
    """Arc-consistency (AC-3) Wave Function Collapse solver using Shannon entropy."""

    def __init__(self, rules: dict[str, Any] | None = None, seed: int = 42) -> None:
        self.rules = rules if rules is not None else default_dungeon_rules()
        self.seed = int(seed)
        tiles = self.rules["tiles"]
        self.tile_names: list[str] = [t["name"] for t in tiles]
        self.weights = np.array([float(t.get("weight", 1.0)) for t in tiles], dtype=np.float64)
        self.colors = np.array(
            [t.get("color", [128, 128, 128, 255]) for t in tiles],
            dtype=np.uint8,
        )
        self.num_tiles = len(tiles)
        name_to_idx = {name: i for i, name in enumerate(self.tile_names)}

        # Build directional compatibility matrix (all 4 directions share symmetric rules unless directional dict given)
        adj_raw = self.rules["adjacency"]
        self.compat: dict[str, list[set[int]]] = {
            d: [set() for _ in range(self.num_tiles)] for d in ("N", "S", "E", "W")
        }
        for src_name, allowed in adj_raw.items():
            si = name_to_idx[src_name]
            if isinstance(allowed, list):
                allowed_ids = {name_to_idx[n] for n in allowed if n in name_to_idx}
                for d in ("N", "S", "E", "W"):
                    self.compat[d][si].update(allowed_ids)
            elif isinstance(allowed, dict):
                for d, names in allowed.items():
                    self.compat[d][si].update(
                        name_to_idx[n] for n in names if n in name_to_idx
                    )

    def _shannon_entropy(self, mask: np.ndarray) -> float:
        """Compute Shannon entropy H(x) = log(sum w_i) - (sum w_i log w_i) / (sum w_i)."""
        w = self.weights[mask]
        if w.size <= 1:
            return 0.0
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            return 0.0
        w_log_w = float(np.sum(w * np.log(np.maximum(w, 1e-12))))
        return math.log(w_sum) - (w_log_w / w_sum)

    def _propagate(
        self,
        wave: np.ndarray,
        start_cells: list[tuple[int, int]],
    ) -> bool:
        """Propagate adjacency constraints via AC-3; return False on contradiction."""
        h, w, _ = wave.shape
        queue: deque[tuple[int, int]] = deque(start_cells)

        while queue:
            r, c = queue.popleft()
            src_possible = np.flatnonzero(wave[r, c])
            if src_possible.size == 0:
                return False

            for d, (dr, dc) in _DELTA.items():
                nr, nc = r + dr, c + dc
                if not (0 <= nr < h and 0 <= nc < w):
                    continue
                allowed = set()
                for ti in src_possible:
                    allowed.update(self.compat[d][int(ti)])
                if not allowed:
                    return False

                nb_mask = wave[nr, nc]
                changed = False
                for nj in range(self.num_tiles):
                    if nb_mask[nj] and nj not in allowed:
                        nb_mask[nj] = False
                        changed = True
                if not np.any(nb_mask):
                    return False
                if changed:
                    queue.append((nr, nc))
        return True

    def solve(self, width: int = 32, height: int = 32, tile_px: int = 8) -> WFCResult:
        """Solve a ``width x height`` WFC grid and render an RGBA preview image."""
        if width < 1 or height < 1:
            raise ValueError("Grid dimensions must be >= 1")

        rng = np.random.default_rng(self.seed)
        wave = np.ones((height, width, self.num_tiles), dtype=bool)
        # Backtracking stack holds (wave_snapshot, chosen_cell, remaining_choices)
        backtracks = 0
        max_backtracks = width * height * 2

        stack: list[tuple[np.ndarray, tuple[int, int], list[int]]] = []

        while True:
            # Find uncollapsed cell with lowest Shannon entropy (+ tiny deterministic tie-break noise)
            counts = wave.sum(axis=2)
            if np.all(counts == 1):
                break

            best_h = float("inf")
            best_cell: tuple[int, int] | None = None
            for r in range(height):
                for c in range(width):
                    if counts[r, c] > 1:
                        ent = self._shannon_entropy(wave[r, c]) + float(rng.uniform(0.0, 1e-4))
                        if ent < best_h:
                            best_h = ent
                            best_cell = (r, c)

            if best_cell is None:
                break

            r, c = best_cell
            options = np.flatnonzero(wave[r, c])
            probs = self.weights[options]
            probs = probs / np.sum(probs)
            order = list(rng.choice(options, size=len(options), replace=False, p=probs))

            chosen = int(order.pop(0))
            snapshot = wave.copy()
            wave[r, c, :] = False
            wave[r, c, chosen] = True

            if self._propagate(wave, [(r, c)]):
                if order:
                    stack.append((snapshot, (r, c), order))
            else:
                # Contradiction encountered -> backtrack
                recovered = False
                while order:
                    backtracks += 1
                    if backtracks > max_backtracks:
                        raise RuntimeError("WFC solver exceeded maximum backtrack limit")
                    wave = snapshot.copy()
                    next_choice = int(order.pop(0))
                    wave[r, c, :] = False
                    wave[r, c, next_choice] = True
                    if self._propagate(wave, [(r, c)]):
                        if order:
                            stack.append((snapshot, (r, c), order))
                        recovered = True
                        break

                while not recovered and stack:
                    backtracks += 1
                    if backtracks > max_backtracks:
                        raise RuntimeError("WFC solver exceeded maximum backtrack limit")
                    prev_snap, (pr, pc), rem = stack.pop()
                    while rem:
                        wave = prev_snap.copy()
                        nxt = int(rem.pop(0))
                        wave[pr, pc, :] = False
                        wave[pr, pc, nxt] = True
                        if self._propagate(wave, [(pr, pc)]):
                            if rem:
                                stack.append((prev_snap, (pr, pc), rem))
                            recovered = True
                            break
                if not recovered:
                    raise RuntimeError("WFC ruleset produced an unsolvable contradiction")

        grid = np.argmax(wave, axis=2).astype(np.int32)
        preview = self.colors[grid]
        preview_up = np.repeat(np.repeat(preview, tile_px, axis=0), tile_px, axis=1)
        return WFCResult(
            grid=grid,
            tile_names=list(self.tile_names),
            preview_rgba=np.ascontiguousarray(preview_up),
            backtracks=backtracks,
        )
