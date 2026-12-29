"""Fine-grained elevation raster used for hex terrain classification.

The raster is sampled at a finer resolution than the hex grid (see
`MapConfig.elevation_supersample`), with sea level fixed at elevation 0. No
Arcade dependency -- this is pure math over a 2D array, testable headless.
"""

from __future__ import annotations

from dataclasses import dataclass, field

try:
    from noise import pnoise2  # C extension; not loadable under Pyodide (WASM)
except ImportError:
    from tla._pnoise2_fallback import pnoise2


@dataclass
class ElevationGrid:
    origin_x: float
    origin_y: float
    cell_size: float
    cols: int
    rows: int
    noise_scale_px: float
    octaves: int
    sea_level: float
    noise_base: int
    values: list[list[float]] = field(default_factory=list)

    def sample(self, x: float, y: float) -> float:
        """Continuous elevation at an arbitrary pixel point (not raster-snapped)."""
        n = pnoise2(x / self.noise_scale_px, y / self.noise_scale_px, octaves=self.octaves, base=self.noise_base)
        return n - self.sea_level


def build_elevation_grid(
    bounds: tuple[float, float, float, float],
    hex_pixel_size: float,
    supersample: int,
    noise_scale: float,
    octaves: int,
    sea_level: float,
    noise_base: int,
) -> ElevationGrid:
    min_x, min_y, max_x, max_y = bounds
    cell_size = hex_pixel_size / supersample
    cols = max(2, int((max_x - min_x) / cell_size) + 1)
    rows = max(2, int((max_y - min_y) / cell_size) + 1)

    grid = ElevationGrid(
        origin_x=min_x,
        origin_y=min_y,
        cell_size=cell_size,
        cols=cols,
        rows=rows,
        noise_scale_px=noise_scale * hex_pixel_size,
        octaves=octaves,
        sea_level=sea_level,
        noise_base=noise_base,
    )
    grid.values = [
        [grid.sample(min_x + c * cell_size, min_y + r * cell_size) for c in range(cols)]
        for r in range(rows)
    ]
    return grid
