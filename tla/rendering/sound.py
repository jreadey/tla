"""Plays the game's sound effects -- see assets/sfx/generate_sfx.py for how
the .wav files themselves were made (synthesized, not licensed audio).
Loaded lazily and cached per name, same pattern as hex_render's anchor
texture, since arcade.Sound decodes the file up front."""

from __future__ import annotations

from pathlib import Path

import arcade

from tla.config import SoundConfig

_SFX_DIR = Path(__file__).parent / "assets" / "sfx"
_cache: dict[str, arcade.Sound] = {}


def _sound(name: str) -> arcade.Sound:
    if name not in _cache:
        _cache[name] = arcade.Sound(_SFX_DIR / f"{name}.wav")
    return _cache[name]


def play(name: str, config: SoundConfig) -> None:
    if not config.enabled:
        return
    _sound(name).play(volume=config.volume)
