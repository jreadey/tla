"""Entrypoint: generate a map from config and open the game window."""

from __future__ import annotations

import argparse
import json
import random
import warnings
from dataclasses import replace
from pathlib import Path

# pyglet (arcade's dependency) warns whenever it doesn't recognize the
# exact FFmpeg build on the system's library path -- harmless noise (the
# versions it loaded are printed right in the message), not something
# this project can fix or is affected by. Filtered before importing
# anything arcade-dependent, which is what actually triggers pyglet's
# codec check.
warnings.filterwarnings("ignore", message="FFmpeg release version not found.*", module="pyglet.media.codecs")

from tla.config import Config
from tla.game_state import new_game
from tla.rendering.app import compute_default_map_size, run
from tla.tile import PLAYER_A, PLAYER_B


def main() -> None:
    parser = argparse.ArgumentParser(description="tla - navy strategy game")
    parser.add_argument(
        "--config", type=str, default=None, help="Path to a JSON config override file"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Fixed map generation seed, to reproduce a specific map. Omit for a random map.",
    )
    parser.add_argument(
        "--ai",
        choices=("a", "b"),
        default=None,
        help="Play one-player against the AI: the given side is AI-controlled, the other stays human. Omit for two-human mode.",
    )
    parser.add_argument(
        "--replay",
        type=str,
        default=None,
        help="Write a post-game replay log (JSON Lines) to this path as the game is played. "
        "Omit for no replay logging. See replay_viewer.py to review one afterward.",
    )
    parser.add_argument(
        "--belief",
        type=str,
        default=None,
        help="Write the AI's position-belief field for each tracked enemy ship to this HDF5 path as it "
        "diffuses. Omit for no belief logging. Requires the 'hdf5' extra (pip install -e .[hdf5]). "
        "Pass alongside --replay -- this path gets saved in the replay log, so replay_gui.py <replay> "
        "alone finds it automatically, no need to pass it again.",
    )
    args = parser.parse_args()

    config = Config.load(args.config)
    if args.ai is not None:
        ai_player = {"a": PLAYER_A, "b": PLAYER_B}[args.ai]
        config = replace(config, player_kinds={**config.player_kinds, ai_player: "ai"})

    # Auto-fit the map to the current screen so the whole thing is visible
    # without panning, unless the chosen config file explicitly pins a map
    # size itself (e.g. configs/large.json, which is meant to require
    # panning regardless of screen size).
    raw_map_config = json.loads(Path(args.config).read_text()).get("map", {}) if args.config else {}
    if "width" not in raw_map_config and "height" not in raw_map_config:
        width, height = compute_default_map_size(config.map.hex_pixel_size)
        updates = {"width": width, "height": height}
        if "noise_scale" not in raw_map_config:
            updates["noise_scale"] = width * 0.15
        config = replace(config, map=replace(config.map, **updates))

    seed = args.seed if args.seed is not None else config.map.seed
    if seed is None:
        seed = random.randrange(1_000_000)
    print(f"Map seed: {seed} (pass --seed {seed} to reproduce this map)")
    print(f"Map size: {config.map.width}x{config.map.height} hexes (fit to your screen)")

    game_state = new_game(config, seed)
    run(game_state, replay_path=args.replay, enemy_belief_path=args.belief, seed=seed)


if __name__ == "__main__":
    main()
