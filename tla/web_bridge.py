"""JSON-safe GameState snapshots for the browser build.

The JS renderer reads a plain dict (via Pyodide's `toJs()`/JSON round-trip)
each time it needs fresh state, rather than reaching into live Pyodide
PyProxy objects directly -- simpler on the JS side, and avoids PyProxy's
manual-destroy memory-leak pitfalls for something that would otherwise be
rebuilt every frame. Reuses `tla.replay`'s own board/ship serializers
(already relied on directly by tests/test_replay.py, so this isn't a new
shape to maintain) rather than duplicating them.

Pure serialization only -- no engine orchestration lives here. The JS side
drives the same `tla.movement`/`tla.battle`/`tla.turn_manager`/
`tla.ai.policy` functions `tla.rendering.game_view` does, directly; this
module just hands it something to draw.
"""

from __future__ import annotations

from tla.board import Board
from tla.config import Config
from tla.fow import is_hidden, visible_hexes_for
from tla.game_state import GameState, new_game
from tla.hexgrid import AxialCoord
from tla.replay import (
    _battle_log_entry_dict,
    _config_dict,
    _ship_dict,
    _tile_dict,
    _turn_stats_dict,
    final_record,
    half_turn_record,
    initial_record,
)
from tla.ship import Ship, ShipKind
from tla.tile import PlayerId, Tile, TerrainType


def config_dict(game_state: GameState) -> dict:
    """The game's own `Config`, JSON-safe -- read once at game start for
    things the JS side needs but that never change mid-game, e.g.
    `player_kinds` (who's AI-controlled, for the AI-turn pacing loop) and
    `ai.turn_pacing_seconds` (how fast to drain it). Reuses `tla.replay`'s
    own config serializer rather than duplicating its enum/dict-key
    handling."""
    return _config_dict(game_state.config)


def board_dict(game_state: GameState) -> dict:
    """Call once, right after `new_game` -- a board's terrain/ports never
    change shape afterward (only `turn_dict`'s `ports` reflects a captured
    port's live display-owner)."""
    board = game_state.board
    return {
        "width": board.width,
        "height": board.height,
        "hex_pixel_size": board.hex_pixel_size,
        "tiles": [_tile_dict(tile) for tile in board.tiles.values()],
    }


def ships_dict(game_state: GameState) -> list[dict]:
    return [_ship_dict(ship) for ship in game_state.ships.values()]


def turn_dict(game_state: GameState) -> dict:
    """Everything else a frame needs besides the ship list: whose move it
    is, the turn/phase counters, the winner (if any), each port's live
    display-owner (captured ports flip mid-game, unlike the rest of
    `board_dict`'s otherwise-static tile data), this turn's running battle
    tally (for the after-action report -- see `_turn_stats_dict`'s own
    docstring on why it covers both halves of the turn at once), this
    half-turn's resolved combat rounds so far (for attack/toast
    detection -- cleared every half-turn same as `GameState.battle_log`
    itself), and the current mover's own port-production progress (for the
    read-only port panel -- `tla.rendering.game_view._selected_port_progress`
    reads this same `gs.players[gs.current_player].port_production`,
    keyed here by `"q,r"` string since a tuple can't be a JSON object key)."""
    gs = game_state
    return {
        "current_player": gs.current_player,
        "turn_number": gs.turn_number,
        "phase": gs.phase.value,
        "winner": gs.winner,
        "ports": [
            {"q": tile.coord.q, "r": tile.coord.r, "display_owner": tile.port_display_owner}
            for tile in gs.board.tiles.values()
            if tile.is_port
        ],
        "turn_stats": _turn_stats_dict(gs.turn_stats),
        "battle_log": [_battle_log_entry_dict(e) for e in gs.battle_log],
        "port_production": {
            f"{coord.q},{coord.r}": {"next_index": pp.next_index, "points": pp.points}
            for coord, pp in gs.players[gs.current_player].port_production.items()
        },
    }


def visible_hexes_dict(game_state: GameState, player: PlayerId) -> list[list[int]]:
    """Every hex `player` currently has vision over -- see
    `tla.fow.visible_hexes_for`. Only meaningful when `config.fow.enabled`
    (the caller should skip calling this otherwise, same as the desktop's
    own `_visible_hexes` short-circuit)."""
    return [[coord.q, coord.r] for coord in visible_hexes_for(game_state, player)]


def hidden_ship_ids_dict(game_state: GameState, player: PlayerId) -> list[int]:
    """Ids of every ship fog-of-war-hidden from `player` right now -- see
    `tla.fow.is_hidden`. Callers needing the "a ship mid-battle is always
    shown" exception (tla.rendering.game_view's own rendering-only rule,
    not a `tla.fow` one) apply it themselves on top of this list."""
    visible = visible_hexes_for(game_state, player)
    return [ship.id for ship in game_state.ships.values() if is_hidden(player, ship, visible)]


def new_game_payload(config: Config, seed: int) -> dict:
    """Runs `new_game` (map generation included) and immediately
    serializes the result to the same JSON-safe shape `board_dict`/
    `ships_dict` produce, plus `next_ship_id` -- everything
    `game_state_from_dict` needs to rebuild an equivalent live `GameState`
    elsewhere. The one call a map-generation Web Worker needs to make
    (see web/js/map_worker.js): map generation's own retry loop is the
    slow part of starting a game, and running it here, off the main
    thread, is the whole point -- the worker never needs to drive the
    rest of the game, so it has no reason to hold onto the live
    `GameState` this builds."""
    game_state = new_game(config, seed)
    return {
        "board": board_dict(game_state),
        "ships": ships_dict(game_state),
        "next_ship_id": {str(player): sid for player, sid in game_state.next_ship_id.items()},
    }


def game_state_from_dict(config: Config, board_data: dict, ships_data: list[dict], next_ship_id_data: dict) -> GameState:
    """Inverse of `new_game_payload`'s board/ships/next_ship_id shape --
    rebuilds a real, live `GameState` from it. Only ever called
    immediately after a fresh `new_game()`'s own result (via that exact
    round trip, see `web/js/map_worker.js`), so every other `GameState`
    field is correct left at its dataclass default (current_player=
    PLAYER_A, phase=MOVE_A, turn_number=1, no winner, empty logs) without
    needing to be part of the payload at all -- this is not a general
    mid-game save/load.

    Exists because Pyodide instances in different threads (a main-thread
    one and a Web Worker's) each have their own separate Python
    interpreter -- a live object built in one is simply not reachable
    from the other, so a worker that generates a map has no way to hand
    the real `GameState` object it built to the main thread; JSON is the
    only thing that crosses that boundary, and this is what rebuilds a
    real `GameState` from it on the other side."""
    tiles: dict[AxialCoord, Tile] = {}
    for tile_data in board_data["tiles"]:
        coord = AxialCoord(*tile_data["coord"])
        tiles[coord] = Tile(
            coord=coord,
            terrain=TerrainType(tile_data["terrain"]),
            is_port=tile_data["is_port"],
            port_owner=tile_data["port_owner"],
            port_controller=tile_data["port_controller"],
            port_name=tile_data["port_name"],
        )
    board = Board(
        width=board_data["width"],
        height=board_data["height"],
        hex_pixel_size=board_data["hex_pixel_size"],
        tiles=tiles,
    )

    ships: dict[int, Ship] = {}
    for ship_data in ships_data:
        ships[ship_data["id"]] = Ship(
            id=ship_data["id"],
            kind=ShipKind(ship_data["kind"]),
            owner=ship_data["owner"],
            position=AxialCoord(*ship_data["position"]),
            current_hp=ship_data["hp"],
            surfaced=ship_data["surfaced"],
            movement_remaining=ship_data["movement_remaining"],
        )

    next_ship_id = {int(player): sid for player, sid in next_ship_id_data.items()}
    return GameState(config=config, board=board, ships=ships, next_ship_id=next_ship_id)


# ---------------------------------------------------------------------
# Replay records for the web build's own Supabase sink (see
# web/js/supabase_sink.js) -- same shape `tla.replay.ReplayWriter`
# produces for the desktop's local JSONL/--supabase-url path, built here
# from the same module-level `tla.replay` functions rather than a second
# copy, so there is exactly one definition of each record's shape
# regardless of which of the three writers (local file, desktop->
# Supabase, web->Supabase) is asking for one. No AI-internal diagnostics
# (task_forces/posture/enemy_beliefs) -- those are opt-in even on the
# desktop and nothing in the web build has them to offer.
# ---------------------------------------------------------------------


def initial_replay_record(game_state: GameState, seed: int | None = None) -> dict:
    return initial_record(game_state, seed=seed)


def half_turn_replay_record(game_state: GameState) -> dict:
    """`phase`/`player` are read off `game_state` itself, not passed in --
    call this *before* `tla.turn_manager.TurnManager.end_movement_phase`
    runs (same timing `tla.rendering.game_view.GameView.
    _end_movement_phase` uses for the desktop), so they still reflect the
    half-turn that just finished rather than the one about to start."""
    return half_turn_record(game_state, phase=game_state.phase, player=game_state.current_player)


def final_replay_record(game_state: GameState) -> dict:
    return final_record(game_state)
