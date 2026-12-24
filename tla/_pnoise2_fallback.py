"""Pure-Python 2D Perlin noise -- a drop-in fallback for `noise.pnoise2` (a
C extension) used only where that package isn't importable. See
`tla.elevation`'s import guard: Pyodide (Python compiled to WASM, used for
the browser build) can't load C extensions, so this fills in there while
the desktop app keeps using the real `noise` package unchanged.

Not meant to match the C implementation bit-for-bit -- map generation
already produces a different map per seed/attempt, so exact numerical
agreement was never required -- just similar statistical character
(continuous, roughly bounded, more fractal detail as `octaves` grows) so
generated maps are still playable.
"""

from __future__ import annotations

import math

_GRADIENTS = [(1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]

_perm_cache: dict[int, list[int]] = {}


def _permutation(base: int) -> list[int]:
    """Deterministic shuffle of 0..255, seeded by `base` -- just needs to
    scatter the table, not be cryptographically sound. Uses its own tiny
    LCG rather than the `random` module so this never touches (or is
    affected by) the shared global random state."""
    perm = list(range(256))
    seed = (base & 0xFFFFFFFF) or 1
    for i in range(255, 0, -1):
        seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
        j = seed % (i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def _perm_for(base: int) -> list[int]:
    table = _perm_cache.get(base)
    if table is None:
        table = _permutation(base)
        _perm_cache[base] = table
    return table


def _fade(t: float) -> float:
    return t * t * t * (t * (t * 6 - 15) + 10)


def _lerp(t: float, a: float, b: float) -> float:
    return a + t * (b - a)


def _grad(perm: list[int], ix: int, iy: int, x: float, y: float) -> float:
    gx, gy = _GRADIENTS[perm[(ix + perm[iy & 255]) & 255] & 7]
    return gx * x + gy * y


def _noise2(x: float, y: float, perm: list[int]) -> float:
    ix, iy = math.floor(x), math.floor(y)
    fx, fy = x - ix, y - iy
    u, v = _fade(fx), _fade(fy)
    n00 = _grad(perm, ix, iy, fx, fy)
    n10 = _grad(perm, ix + 1, iy, fx - 1, fy)
    n01 = _grad(perm, ix, iy + 1, fx, fy - 1)
    n11 = _grad(perm, ix + 1, iy + 1, fx - 1, fy - 1)
    return _lerp(v, _lerp(u, n00, n10), _lerp(u, n01, n11))


def pnoise2(x: float, y: float, octaves: int = 1, base: int = 0) -> float:
    """Same call contract as `noise.pnoise2`, the only one
    `tla.elevation.ElevationGrid.sample` relies on: positional `x`/`y`,
    keyword `octaves`/`base`. Fractal sum of progressively higher-frequency,
    lower-amplitude octaves, normalized so the result stays roughly in
    [-1, 1] regardless of `octaves`."""
    perm = _perm_for(base)
    total = 0.0
    amplitude = 1.0
    frequency = 1.0
    max_amplitude = 0.0
    for _ in range(max(1, octaves)):
        total += _noise2(x * frequency, y * frequency, perm) * amplitude
        max_amplitude += amplitude
        amplitude *= 0.5
        frequency *= 2.0
    return total / max_amplitude
