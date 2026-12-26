"""Automatic, per-port production: each port independently earns
`ProductionConfig.points_per_turn` points every turn -- not a shared budget
split across ports, so a player's total production scales with how many
ports they control -- and automatically builds from the same fixed,
shared `ProductionConfig.build_order` sequence. There is no player choice
of what to build, for either side: this keeps both players' fleets on
comparable footing regardless of who's making the moment-to-moment calls."""

from __future__ import annotations

from tla.game_state import GameState, PortProduction
from tla.hexgrid import AxialCoord
from tla.ship import Ship, ShipKind
from tla.tile import PlayerId


def handle_port_capture(game_state: GameState, coord: AxialCoord) -> None:
    """Call after any ship's movement (plain move or a battle's approach/
    occupation) ends on `coord`. If `coord` is a port and the ship now
    sitting there belongs to someone other than whoever currently controls
    it (the port's owner, or a previous capturer -- see
    `Tile.port_display_owner`), control changes hands: the previous
    controller's production there -- the order in progress, its banked
    points, and everything else still waiting in its queue -- is lost
    outright, and the new occupant's side becomes the controller, gaining
    the ability to build from this port themselves (see
    `Board.controlled_ports_for`) until someone takes it back. Ownership of
    the port itself (`port_owner`) never changes -- that's fixed at map
    generation and is used only for starting-fleet placement -- only who
    can currently use and build from it changes, which is also what
    `tla.win_condition.check_port_control` tracks.

    Nothing happens if the occupant already is the current controller
    (including a friendly ship simply parking on its own still-controlled
    port), and control does NOT revert just because the ship that captured
    it later leaves -- it stays captured until the other side retakes it.
    Doesn't affect `game_state.winner` itself -- a capture can't complete
    an instant elimination win, and total port control isn't instant
    either (see `tla.win_condition.advance_port_control_claim`, evaluated
    only at turn boundaries), so there's nothing to refresh here.
    """
    tile = game_state.board.get_tile(coord)
    if tile is None or not tile.is_port or tile.port_owner is None:
        return
    occupant = game_state.ship_at(coord)
    if occupant is None:
        return
    previous_controller = tile.port_display_owner
    if occupant.owner != previous_controller:
        game_state.players[previous_controller].port_production.pop(coord, None)
        tile.port_controller = occupant.owner


def run_production(game_state: GameState, player: PlayerId) -> None:
    """Run one turn of `player`'s production: every port they currently
    control (their own unflipped ports plus any of the opponent's they've
    captured -- see `Board.controlled_ports_for`) that's unoccupied banks
    `ProductionConfig.points_per_turn` points independently -- controlling
    more ports means more total production, not a thinner split of a fixed
    budget. Once its banked points cover the cost of whatever `build_order`
    kind its own progress is currently on, it spawns that ship -- one spawn
    per port per turn (the hex becomes occupied) -- carries any leftover
    points toward the next kind, and advances to the next position in the
    sequence, wrapping back to the start once it runs off the end.

    A port occupied by an enemy ship earns nothing this turn -- same as
    always. One occupied by a *friendly* ship, damaged or not, still
    banks `points_per_turn` same as an empty port -- occupied only ever
    blocks the actual *spawn* (there's nowhere to place a new hull), not
    the earning, so whatever banks while it's occupied is immediately
    available the instant it's free again. A *damaged* friendly occupant
    additionally spends from that same pooled total on repairing itself,
    1 point per HP, before anything else; any leftover after a full heal
    stays banked for next time, same as a build's own leftover would.
    This can span multiple turns for a badly damaged ship -- each turn
    this port is processed, whatever's available goes to repair first,
    continuing where it left off via the ship's own current_hp -- no
    separate progress state needed. Never spawns a ship onto an occupied
    hex regardless of any of this, same as always.

    `ProductionConfig.max_ships` (0 = no cap) additionally withholds the
    actual spawn once `player`'s own living ship count is at or over it
    -- points still bank and nothing in build_order's own position is
    lost, see that field's own docstring. Checked fresh against the
    *current* count on every port in this same call (not snapshotted
    once at the top), so a port processed earlier in this very turn that
    just spawned a ship correctly counts toward a later port's own
    check."""
    player_state = game_state.players[player]
    progress = player_state.port_production
    stats = game_state.config.ship_stats.stats
    points_per_turn = game_state.config.production.points_per_turn
    # A per-player override (see ProductionConfig.build_order_by_player)
    # entirely replaces the shared sequence for this player's own ports --
    # e.g. a matchup-testing scenario where one side only ever builds
    # Battleships and the other only Destroyers.
    build_order = (game_state.config.production.build_order_by_player or {}).get(
        player, game_state.config.production.build_order
    )
    max_ships = game_state.config.production.max_ships
    if not build_order:
        return

    for port in game_state.board.controlled_ports_for(player):
        occupant = game_state.ship_at(port)
        if occupant is not None and occupant.owner != player:
            continue  # enemy occupation -- earns nothing, same as always

        state = progress.setdefault(port, PortProduction())
        state.points += points_per_turn

        if occupant is not None:
            # A friendly ship is sitting here -- nowhere to spawn this
            # turn regardless, but repair it first if it's damaged;
            # points already banked (or just earned) fund that before
            # anything else.
            missing = stats[occupant.kind].hp - occupant.current_hp
            if missing > 0:
                repaired = min(missing, state.points)
                occupant.current_hp += repaired
                state.points -= repaired
            continue

        kind = build_order[state.next_index % len(build_order)]
        at_cap = max_ships > 0 and len(game_state.ships_for(player)) >= max_ships
        if state.points >= stats[kind].cost and not at_cap:
            state.points -= stats[kind].cost
            _spawn_ship(game_state, player, port, kind)
            state.next_index += 1


def _spawn_ship(game_state: GameState, player: PlayerId, port: AxialCoord, kind: ShipKind) -> None:
    stats = game_state.config.ship_stats.stats[kind]
    ship_id = game_state.next_ship_id[player]
    game_state.next_ship_id[player] += 2
    game_state.ships[ship_id] = Ship(
        id=ship_id,
        kind=kind,
        owner=player,
        position=port,
        current_hp=stats.hp,
        movement_remaining=0,  # movement phases for this turn are already over
    )
