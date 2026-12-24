"""Zips the pure-Python game engine (everything under tla/ except the
Arcade-dependent desktop renderer) for the browser build to load into
Pyodide via `pyodide.unpackArchive()`. See the project plan for why a zip
rather than a wheel/micropip install: it sidesteps pyproject.toml's
`arcade`/`noise` dependency metadata entirely, since those never need to
be installed for the engine to import cleanly under Pyodide (see
tla/elevation.py's noise.pnoise2 fallback for the one real engine-side
adaptation that required).

Run as `python3 web/build_engine.py` (optionally `--output <path>`). Pure
stdlib, no project dependencies needed to run this script itself.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "dist" / "tla_engine.zip"

# tla/rendering/* imports arcade (and transitively pyglet), neither of
# which loads under Pyodide, and is never needed by the web build anyway
# (the browser gets its own JS/Canvas renderer). tla/ai/belief_store.py
# imports h5py at module level; nothing in the engine imports it eagerly
# (see that module's own docstring -- every real call site is a lazy,
# opt-in import gated on main.py's --belief flag, which the web build
# never sets), so excluding it here just keeps the zip smaller/cleaner --
# it would be harmless to include.
EXCLUDE_DIRS = {"rendering", "__pycache__"}
EXCLUDE_FILES = {"tla/ai/belief_store.py"}


def _engine_files() -> list[Path]:
    files = []
    for path in sorted((REPO_ROOT / "tla").rglob("*.py")):
        rel = path.relative_to(REPO_ROOT)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if rel.as_posix() in EXCLUDE_FILES:
            continue
        files.append(path)
    return files


def build(output: Path) -> list[Path]:
    files = _engine_files()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            zf.write(path, arcname=path.relative_to(REPO_ROOT).as_posix())
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    files = build(args.output)
    print(f"Wrote {args.output} ({len(files)} files)")


if __name__ == "__main__":
    main()
