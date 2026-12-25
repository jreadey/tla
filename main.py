"""Entrypoint: generate a map from config and open the game window."""

from __future__ import annotations

import argparse
import json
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

from tla.config import Config, FleetConfig
from tla.game_state import new_game
from tla.mapgen import resolve_seed
from tla.rendering.app import compute_default_map_size, run
from tla.ship import ShipKind
from tla.supabase_sink import SupabaseSink, pseudo_user_id
from tla.tile import PLAYER_A, PLAYER_B

# Command-line fleet overrides (--BB/--CV/--CA/--DD/--SS/--PB): the hull
# classification symbols a naval player already thinks in (this project's
# own replay/log analysis has used exactly these -- "BB2", "CV4", "SS9" --
# throughout), rather than spelling out each ShipKind's full name as a flag.
_FLEET_FLAGS: dict[str, ShipKind] = {
    "BB": ShipKind.BATTLESHIP,
    "CV": ShipKind.CARRIER,
    "CA": ShipKind.CRUISER,
    "DD": ShipKind.DESTROYER,
    "SS": ShipKind.SUBMARINE,
    "PB": ShipKind.PATROL_BOAT,
}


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
    for flag, kind in _FLEET_FLAGS.items():
        parser.add_argument(
            f"--{flag}",
            type=int,
            default=None,
            metavar="N",
            help=f"Starting count of {kind.value} per side (overrides --config's own fleet count for "
            "just this kind). Any ship-count flag given on the command line overrides --config's fleet "
            "entirely -- every kind not also given a flag falls back to 1, not whatever --config set, "
            "so e.g. --BB 3 --SS 2 alone starts each side with 3 battleships, 2 submarines, and 1 of "
            "every other kind. Omit every one of these flags to leave --config's own fleet (or its "
            "default of 1 each) untouched.",
        )
    parser.add_argument(
        "--log-enemy-beliefs",
        action="store_true",
        help="Include each AI-controlled side's full EnemyModel belief (tracked ships plus every "
        "unresolved kind pool's diffusing field) in the --replay log, under each half-turn's "
        "'enemy_beliefs' field. Off by default -- unlike --belief, this writes straight into the "
        "(human-reviewed) replay JSONL, and a kind pool's field scales with board size and how long "
        "it's gone unsighted.",
    )
    parser.add_argument(
        "--show-help",
        action="store_true",
        help="Start the game with the help overlay (controls, then a units/stats page -- toggle with "
        "H, switch pages with Left/Right) already open.",
    )
    parser.add_argument(
        "--turn-timer",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Give each human player's own movement phase a thinking-time limit, in seconds -- when it "
        "runs out, ready or not, it's the next player's turn (an in-progress ship drag is aborted, not "
        "committed). Overrides --config's own 'timer.seconds'. Omit, or pass 0, for unlimited time "
        "(the default) -- never applies to an AI-controlled seat.",
    )
    parser.add_argument(
        "--supabase-url",
        type=str,
        default=None,
        metavar="URL",
        help="Push every replay record (same shape as --replay's JSONL, one per half-turn) to this "
        "Supabase project's REST API as the game is played. Requires --supabase-key too -- see "
        "supabase_schema.sql for the table/RLS policy this expects. Independent of --replay: either, "
        "both, or neither may be given.",
    )
    parser.add_argument(
        "--supabase-key",
        type=str,
        default=None,
        metavar="ANON_KEY",
        help="The Supabase project's public anon key (safe to share -- the same key the browser build "
        "ships in plain JS). Requires --supabase-url too.",
    )
    args = parser.parse_args()

    if bool(args.supabase_url) != bool(args.supabase_key):
        parser.error("--supabase-url and --supabase-key must be given together")

    config = Config.load(args.config)
    fleet_flag_values = {kind: getattr(args, flag) for flag, kind in _FLEET_FLAGS.items()}
    if any(count is not None for count in fleet_flag_values.values()):
        config = replace(
            config,
            fleet=FleetConfig(counts={kind: count if count is not None else 1 for kind, count in fleet_flag_values.items()}),
        )
    if args.ai is not None:
        ai_player = {"a": PLAYER_A, "b": PLAYER_B}[args.ai]
        config = replace(config, player_kinds={**config.player_kinds, ai_player: "ai"})
    if args.turn_timer is not None:
        config = replace(config, timer=replace(config.timer, seconds=args.turn_timer))

    # Built after player_kinds is finalized above, so the pseudo-ids
    # (--ai, if given, is the last thing that can still change it) are
    # correct -- see tla.supabase_sink.pseudo_user_id's own docstring.
    supabase_sink = (
        SupabaseSink(
            args.supabase_url,
            args.supabase_key,
            player_a_user_id=pseudo_user_id(config.player_kinds[PLAYER_A]),
            player_b_user_id=pseudo_user_id(config.player_kinds[PLAYER_B]),
        )
        if args.supabase_url
        else None
    )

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

    # resolve_seed covers --seed, config.map.seed, and (new) a precomputed
    # known-playable seed for this exact map/port profile if one exists
    # (see tla.seed_pools) -- skips generate_map's own retry search
    # entirely when it applies, same reproducibility either way.
    seed = resolve_seed(config.map, config.ports, args.seed)
    print(f"Map seed: {seed} (pass --seed {seed} to reproduce this map)")
    print(f"Map size: {config.map.width}x{config.map.height} hexes (fit to your screen)")

    game_state = new_game(config, seed)
    run(
        game_state,
        replay_path=args.replay,
        enemy_belief_path=args.belief,
        log_enemy_beliefs=args.log_enemy_beliefs,
        seed=seed,
        show_help=args.show_help,
        supabase_sink=supabase_sink,
    )


if __name__ == "__main__":
    main()
