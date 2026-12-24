"""Foundation-phase check for the browser port: the zipped engine (see
web/build_engine.py) must be self-contained and importable with neither
arcade nor the real noise C extension available -- exactly the situation
Pyodide is actually in. This doesn't run Pyodide itself (no browser here),
but extracting the zip fresh and blocking those two imports is a faithful
stand-in for "does the engine load and run a game in the browser."
"""

import builtins
import sys
import zipfile
from pathlib import Path

import pytest

from web.build_engine import build

REPO_ROOT = Path(__file__).resolve().parent.parent


def _build_zip(tmp_path: Path) -> Path:
    output = tmp_path / "tla_engine.zip"
    build(output)
    return output


def test_zip_excludes_rendering_and_belief_store(tmp_path):
    output = _build_zip(tmp_path)
    with zipfile.ZipFile(output) as zf:
        names = zf.namelist()
    assert names, "zip should not be empty"
    assert not any("rendering" in name for name in names)
    assert "tla/ai/belief_store.py" not in names
    assert "tla/_pnoise2_fallback.py" in names
    assert "tla/game_state.py" in names
    assert "tla/ai/policy.py" in names


def test_extracted_engine_runs_a_game_without_arcade_or_noise(tmp_path, monkeypatch):
    output = _build_zip(tmp_path)
    extract_dir = tmp_path / "extracted"
    with zipfile.ZipFile(output) as zf:
        zf.extractall(extract_dir)

    # Block `arcade` and `noise` at import time, same as Pyodide's real
    # situation (neither loads there), without needing them actually
    # uninstalled from this dev environment.
    real_import = builtins.__import__

    def _blocking_import(name, *args, **kwargs):
        if name == "arcade" or name.startswith("arcade.") or name == "noise" or name.startswith("noise."):
            raise ImportError(f"simulated: {name} unavailable under Pyodide")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocking_import)

    # Fresh module objects, and only the extracted zip's own copy of tla/
    # on the path -- this must not silently fall back to the repo's real
    # tla/ package (which still has rendering/belief_store importable).
    for name in list(sys.modules):
        if name == "tla" or name.startswith("tla."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(extract_dir))

    import tla.elevation as elevation
    assert elevation.pnoise2.__module__ == "tla._pnoise2_fallback"

    from tla.config import Config
    from tla.game_state import new_game

    config = Config.from_dict(
        {
            "map": {"width": 16, "height": 10, "noise_scale": 5.0},
            "ports": {"ports_per_player": 2, "min_port_spacing": 2},
        }
    )
    game_state = new_game(config, seed=1)
    assert len(game_state.board.tiles) == 16 * 10
    assert len(game_state.ships) > 0

    with pytest.raises(ImportError):
        import tla.rendering.game_view  # noqa: F401
