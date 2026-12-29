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
from tla.config import (
    AiConfig,
    CombatConfig,
    Config,
    FleetConfig,
    FowConfig,
    MapConfig,
    PortConfig,
    ProductionConfig,
    ShipStatsConfig,
    SoundConfig,
    TimerConfig,
    TrainingConfig,
)
from tla.fow import is_hidden, visible_hexes_for
from tla.game_state import (
    BattleLogEntry,
    GameState,
    MoveLogEntry,
    PortProduction,
    TurnStats,
    new_game,
    next_display_number_after,
    next_ship_id_after,
)
from tla.hexgrid import AxialCoord
from tla.mapgen import resolve_seed
from tla.production import port_status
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
from tla.ship import Ship, ShipKind, ShipStats
from tla.tile import PLAYER_A, PLAYER_B, PlayerId, Tile, TerrainType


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
    itself), and *every* port's current dry-dock status (`tla.production.
    port_status`, friendly and enemy alike -- "each port has a spy that
    can report back", not just the current mover's own ports the way this
    used to be, since the web UI's port panel can now spy on an enemy
    port too, same as the desktop's; keyed here by `"q,r"` string since a
    tuple can't be a JSON object key)."""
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
        "port_status": {
            f"{tile.coord.q},{tile.coord.r}": _port_status_dict(port_status(gs, tile.coord))
            for tile in gs.board.tiles.values()
            if tile.is_port
        },
    }


def _port_status_dict(status) -> dict:
    """JSON-safe form of a `tla.production.PortStatus` -- `status` is
    never `None` here (`turn_dict` only ever calls this for a real port's
    own coord)."""
    return {
        "owner": status.owner,
        "controller": status.controller,
        "points": status.points,
        "building": status.building.value if status.building is not None else None,
        "building_cost": status.building_cost,
        "repairing_ship_id": status.repairing_ship_id,
        "repairing_kind": status.repairing_kind.value if status.repairing_kind is not None else None,
        "repairing_hp": status.repairing_hp,
        "repairing_max_hp": status.repairing_max_hp,
        "build_ready_blocked": status.build_ready_blocked,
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


def _next_display_number_dict(next_display_number: dict[tuple[PlayerId, ShipKind], int]) -> dict:
    """JSON-safe encoding of `GameState.next_display_number` (a tuple-
    keyed dict, which JSON can't represent directly) -- nested by player
    then ship kind, same shape `_config_dict` already uses for other
    per-player-per-kind maps (e.g. `fleet.counts_by_player`)."""
    data: dict[str, dict[str, int]] = {str(PLAYER_A): {}, str(PLAYER_B): {}}
    for (player, kind), number in next_display_number.items():
        data[str(player)][kind.value] = number
    return data


def _next_display_number_from_dict(data: dict) -> dict[tuple[PlayerId, ShipKind], int]:
    """Inverse of `_next_display_number_dict`."""
    return {
        (int(player), ShipKind(kind_name)): number
        for player, kinds in data.items()
        for kind_name, number in kinds.items()
    }


def new_game_payload(config: Config, seed: int | None) -> dict:
    """Runs `new_game` (map generation included) and immediately
    serializes the result to the same JSON-safe shape `board_dict`/
    `ships_dict` produce, plus `next_ship_id` -- everything
    `game_state_from_dict` needs to rebuild an equivalent live `GameState`
    elsewhere. The one call a map-generation Web Worker needs to make
    (see web/js/map_worker.js): map generation's own retry loop is the
    slow part of starting a game, and running it here, off the main
    thread, is the whole point -- the worker never needs to drive the
    rest of the game, so it has no reason to hold onto the live
    `GameState` this builds.

    `seed=None` resolves one here (see `tla.mapgen.resolve_seed` --
    preferring a precomputed, known-playable seed for this exact config,
    see `tla.seed_pools`, over a plain random one when a pool exists) so
    the chosen value can be reported back in the payload -- the caller
    didn't pick it, but still needs to know which seed this game
    actually is, same as it would if it had."""
    resolved_seed = resolve_seed(config.map, config.ports, seed)
    game_state = new_game(config, resolved_seed)
    return {
        "board": board_dict(game_state),
        "ships": ships_dict(game_state),
        "next_ship_id": {str(player): sid for player, sid in game_state.next_ship_id.items()},
        "next_display_number": _next_display_number_dict(game_state.next_display_number),
        "seed": resolved_seed,
    }


def game_state_from_dict(
    config: Config,
    board_data: dict,
    ships_data: list[dict],
    next_ship_id_data: dict,
    next_display_number_data: dict,
) -> GameState:
    """Inverse of `new_game_payload`'s board/ships/next_ship_id/
    next_display_number shape -- rebuilds a real, live `GameState` from
    it. Only ever called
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
            # Older records (written before this field existed) simply
            # default to 0 -- a ship whose own UI callsign was never
            # assigned shows a plain "0" rather than erroring.
            display_number=ship_data.get("display_number", 0),
        )

    next_ship_id = {int(player): sid for player, sid in next_ship_id_data.items()}
    next_display_number = _next_display_number_from_dict(next_display_number_data)
    return GameState(
        config=config,
        board=board,
        ships=ships,
        next_ship_id=next_ship_id,
        next_display_number=next_display_number,
    )


def config_from_full_dict(data: dict) -> Config:
    """Inverse of `tla.replay._config_dict`'s full dump -- rebuilds the
    exact `Config` a game actually ran with. Deliberately not
    `Config.from_dict`: that one applies override semantics (a small
    partial dict layered onto fresh defaults, e.g. a JS build's own
    DEFAULT_CONFIG) and can't round-trip `_config_dict`'s shape (its
    `ship_stats`/`fleet` are nested under `stats`/`counts`, not the flat
    per-kind maps `_apply_overrides` expects). Needed so a multiplayer-
    joining seat reconstructs precisely what the host's game used --
    including the host's own DEFAULT_CONFIG overrides -- not a second,
    possibly-different copy derived from this seat's own defaults."""
    ship_stats_cfg = ShipStatsConfig(
        stats={ShipKind(name): ShipStats(**stats) for name, stats in data["ship_stats"]["stats"].items()}
    )
    counts_by_player = data["fleet"].get("counts_by_player")
    fleet_cfg = FleetConfig(
        counts={ShipKind(name): count for name, count in data["fleet"]["counts"].items()},
        counts_by_player=(
            {
                int(player): {ShipKind(name): count for name, count in counts.items()}
                for player, counts in counts_by_player.items()
            }
            if counts_by_player is not None
            else None
        ),
    )
    production_data = dict(data["production"])
    production_data["build_order"] = [ShipKind(name) for name in production_data["build_order"]]
    build_order_by_player = production_data.get("build_order_by_player")
    if build_order_by_player is not None:
        production_data["build_order_by_player"] = {
            int(player): [ShipKind(name) for name in build_order]
            for player, build_order in build_order_by_player.items()
        }
    return Config(
        map=MapConfig(**data["map"]),
        ports=PortConfig(**data["ports"]),
        ship_stats=ship_stats_cfg,
        fleet=fleet_cfg,
        production=ProductionConfig(**production_data),
        combat=CombatConfig(**data["combat"]),
        fow=FowConfig(**data["fow"]),
        ai=AiConfig(**data["ai"]),
        sound=SoundConfig(**data["sound"]),
        timer=TimerConfig(**data["timer"]),
        training=TrainingConfig(**data["training"]),
        # Round-tripped through JSON (Supabase's jsonb column) since this
        # record was written, so these keys arrived back as strings, not
        # the ints Config.player_kinds actually uses.
        player_kinds={int(player): kind for player, kind in data["player_kinds"].items()},
    )


def game_state_from_initial_record(record: dict) -> GameState:
    """Rebuilds a live, playable `GameState` from a game's `initial`
    replay/Supabase record (see `tla.replay.initial_record`) -- what a
    multiplayer-joining seat calls instead of `new_game`, so both sides
    play on the exact same map and starting fleet the host generated,
    not two independently-generated ones. Reuses `game_state_from_dict`
    for the board/ships half of the work; neither `next_ship_id` nor
    `next_display_number` is part of the record at all (nothing's been
    produced yet at this point in any game, so both are fully determined
    by the starting ships alone -- see `tla.game_state.
    next_ship_id_after`/`next_display_number_after`), so they're derived
    fresh afterward rather than threading dummy values through
    `game_state_from_dict`."""
    config = config_from_full_dict(record["config"])
    game_state = game_state_from_dict(config, record["board"], record["ships"], {}, {})
    game_state.next_ship_id = next_ship_id_after(game_state.ships)
    game_state.next_display_number = next_display_number_after(game_state.ships)
    return game_state


def apply_remote_record(game_state: GameState, record: dict) -> None:
    """Absorbs a `half_turn`/`final` record describing a move the *other*
    seat's own client already resolved on its own GameState, into this
    (different Pyodide instance's) `game_state`, in place -- the real-PvP
    counterpart to `game_state_from_initial_record` (which only ever runs
    once, at game start). Neither side ever transmits or receives a move
    or a battle result directly -- each client still resolves its own
    seat's moves against its own live engine exactly as
    `tla.rendering.game_view` does, and this only absorbs the end
    *result* once the mover's client has already pushed it: ships, ports,
    next_ship_id, and -- so the *other* seat's toasts/after-action-report/
    sunk-crossbars/spotted-ship UI all work the same way they already do
    for locally-resolved combat, since every one of them is just reading
    these same `GameState` fields regardless of where they came from --
    this half-turn's `turn_stats`/`battle_log`/`move_log` too -- and now
    also both players' `port_production` (see `tla.replay.
    _port_productions`), so a human player's own dry-dock choice
    (`tla.production.choose_production`, no deterministic rotation to
    fall back on the way an AI's `auto_choose_production` has) is
    reflected here before the *other* seat's own local
    `run_production` call ever runs, same as every other kind of
    choice this absorbs. Replaces each player's entire `port_production`
    dict outright rather than merging it -- the sender's dump is the
    complete, authoritative state at this exact instant (a port missing
    from it is a fresh, idle dock, same as a missing dict entry always
    means -- see `PortProduction`'s own docstring), so this also picks
    up a capture-driven reset (`tla.production.handle_port_capture`)
    that happened entirely on the mover's own client, to a port that
    isn't even this half-turn's mover's own.

    Deliberately does not touch `turn_number`/`phase`/`current_player`,
    or run production -- the caller (web/js/game.js) is responsible for
    calling `turn_manager.end_movement_phase()` itself right after this,
    for a `half_turn` record, the same real call the mover's own client
    already made. Since that call is a pure function of `game_state`'s
    own fields (board/ships/each player's port_production progress) with
    no randomness anywhere in it, and this function has just brought
    ships/ports/port_production into agreement with what the mover's
    call already saw, calling it here independently is guaranteed to
    produce the identical phase/turn_number/current_player and any
    newly-produced ships the mover's own call did -- without this
    record (or any record) ever needing to carry that result
    explicitly. A `final` record needs no such call -- the game is
    simply over."""
    ships: dict[int, Ship] = {}
    for ship_data in record["ships"]:
        ships[ship_data["id"]] = Ship(
            id=ship_data["id"],
            kind=ShipKind(ship_data["kind"]),
            owner=ship_data["owner"],
            position=AxialCoord(*ship_data["position"]),
            current_hp=ship_data["hp"],
            surfaced=ship_data["surfaced"],
            movement_remaining=ship_data["movement_remaining"],
            display_number=ship_data.get("display_number", 0),
        )
    game_state.ships = ships

    # Never moves backward -- a ship the other side's client just
    # produced still has to be excluded from this side's own future
    # allocations, whenever it next runs production itself.
    synced_next = next_ship_id_after(ships)
    for player, sid in synced_next.items():
        game_state.next_ship_id[player] = max(game_state.next_ship_id.get(player, sid), sid)

    # Same reasoning as next_ship_id just above, one counter per (owner,
    # kind) pair instead of one shared across all of them.
    synced_next_display = next_display_number_after(ships)
    for key, number in synced_next_display.items():
        game_state.next_display_number[key] = max(game_state.next_display_number.get(key, number), number)

    for port_data in record["ports"]:
        coord = AxialCoord(*port_data["coord"])
        tile = game_state.board.tiles[coord]
        tile.port_owner = port_data["port_owner"]
        tile.port_controller = port_data["port_controller"]

    # Older records (written before this field existed) simply have
    # nothing to absorb here -- a no-op, not an error.
    for player_str, ports in record.get("port_production", {}).items():
        game_state.players[int(player_str)].port_production = {
            AxialCoord(*(int(part) for part in coord_str.split(","))): PortProduction(
                next_index=production["next_index"],
                points=production["points"],
                current_choice=(
                    ShipKind(production["current_choice"]) if production["current_choice"] is not None else None
                ),
            )
            for coord_str, production in ports.items()
        }

    game_state.turn_stats = {
        int(player): TurnStats(
            hp_dealt=stats["hp_dealt"],
            hp_taken=stats["hp_taken"],
            ships_lost=[ShipKind(name) for name in stats["ships_lost"]],
        )
        for player, stats in record["turn_stats"].items()
    }
    game_state.battle_log = [
        BattleLogEntry(
            attacker_id=e["attacker_id"],
            attacker_kind=ShipKind(e["attacker_kind"]),
            attacker_owner=e["attacker_owner"],
            defender_id=e["defender_id"],
            defender_kind=ShipKind(e["defender_kind"]),
            defender_owner=e["defender_owner"],
            attacker_display_number=e.get("attacker_display_number", e["attacker_id"]),
            defender_display_number=e.get("defender_display_number", e["defender_id"]),
            battle_hex=AxialCoord(*e["battle_hex"]),
            damage_to_defender=e["damage_to_defender"],
            damage_to_attacker=e["damage_to_attacker"],
            attacker_carrier_bonus=e["attacker_carrier_bonus"],
            defender_carrier_bonus=e["defender_carrier_bonus"],
            defender_hp_after=e["defender_hp_after"],
            attacker_hp_after=e["attacker_hp_after"],
            defender_sunk=e["defender_sunk"],
            attacker_sunk=e["attacker_sunk"],
        )
        for e in record["battle_log"]
    ]
    game_state.move_log = [
        MoveLogEntry(
            ship_id=e["ship_id"],
            kind=ShipKind(e["kind"]),
            owner=e["owner"],
            path=[AxialCoord(*p) for p in e["path"]],
        )
        for e in record["move_log"]
    ]

    if record["type"] == "final":
        game_state.winner = record["winner"]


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
