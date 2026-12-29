"""Per-port production: each controlled, unoccupied port independently
earns `ProductionConfig.points_per_turn` points every turn -- not a shared
budget split across ports, so a player's total production scales with how
many ports they control.

Each port has exactly one "dry dock": it can be building one new ship OR
repairing one damaged friendly occupant, never both at once -- see
`is_dry_dock_free`. A player (or the AI, see `auto_choose_production`)
picks what a free dock builds next via `choose_production`; there is no
queue -- once chosen, a dock keeps building that one kind until it spawns
(or the player's side loses the port), at which point it's free again and
needs a fresh choice. Declining to choose is allowed, but a dock earning
points with nothing chosen yet never banks more than a single turn's
worth (see `run_production`'s own docstring) -- otherwise a player could
stall indefinitely and then instantly complete an expensive ship the
moment they finally commit.

Repair always wins the dock the instant a damaged friendly ship is
sitting there, pre-empting whatever was chosen (nothing lost -- the
chosen kind's banked points just wait, same as they already would behind
an occupied hex) -- see `run_production`. `port_status` lets either
player inspect any port's current dry-dock contents, friendly or enemy
("each port has a spy that can report back") -- ports were never
fog-of-war-hidden to begin with, so this needs no visibility override."""

from __future__ import annotations

import random
from dataclasses import dataclass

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
    controller's production there -- whatever its dry dock was building
    or repairing, and its banked points -- is lost outright, and the new
    occupant's side becomes the controller, gaining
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
    budget.

    A port occupied by an enemy ship earns nothing this turn -- same as
    always. One occupied by a *friendly* ship, damaged or not, still
    banks `points_per_turn` same as an empty port -- occupied only ever
    blocks the actual *spawn* (there's nowhere to place a new hull), not
    the earning, so whatever banks while it's occupied is immediately
    available the instant it's free again. A *damaged* friendly occupant
    additionally spends from that same pooled total on repairing itself,
    1 point per HP, before anything else, taking priority over whatever
    kind was chosen for this port's dry dock (if anything) -- that
    choice's own banked points simply wait untouched, same as they
    already would behind any other occupied hex, so nothing is lost by a
    damaged ship pre-empting an in-progress build this way. Any leftover
    after a full heal stays banked for next time. This can span multiple
    turns for a badly damaged ship -- each turn this port is processed,
    whatever's available goes to repair first, continuing where it left
    off via the ship's own current_hp -- no separate progress state
    needed. Never spawns a ship onto an occupied hex regardless of any of
    this, same as always.

    An unoccupied port with nothing chosen yet (`PortProduction.
    current_choice` is `None` -- see `choose_production`/
    `eligible_ports_for_choice`) still earns, but never banks more than a
    single turn's worth (`points_per_turn`) while undecided -- otherwise a
    player could decline for many turns and then instantly complete an
    expensive ship the moment they finally commit. The instant a kind is
    chosen, this cap stops applying and points accumulate normally
    (uncapped) toward its cost, same math as before. On spawn,
    `current_choice` resets to `None` (the dock is free again, needs a
    fresh choice) and any leftover points stay banked toward whatever's
    chosen next.

    `ProductionConfig.max_ships` (0 = no cap) additionally withholds the
    actual spawn once `player`'s own living ship count is at or over it
    -- points still bank and `current_choice` isn't lost, see that
    field's own docstring. Checked fresh against the *current* count on
    every port in this same call (not snapshotted once at the top), so a
    port processed earlier in this very turn that just spawned a ship
    correctly counts toward a later port's own check."""
    player_state = game_state.players[player]
    progress = player_state.port_production
    stats = game_state.config.ship_stats.stats
    points_per_turn = game_state.config.production.points_per_turn
    max_ships = game_state.config.production.max_ships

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
            # anything else, pre-empting current_choice for the turn.
            missing = stats[occupant.kind].hp - occupant.current_hp
            if missing > 0:
                repaired = min(missing, state.points)
                occupant.current_hp += repaired
                state.points -= repaired
            continue

        kind = state.current_choice
        if kind is None:
            # Nothing chosen for this free dock yet -- earn, but never
            # stockpile past a single turn's worth while undecided.
            state.points = min(state.points, points_per_turn)
            continue

        at_cap = max_ships > 0 and len(game_state.ships_for(player)) >= max_ships
        if state.points >= stats[kind].cost and not at_cap:
            state.points -= stats[kind].cost
            _spawn_ship(game_state, player, port, kind)
            state.current_choice = None


def is_dry_dock_free(game_state: GameState, player: PlayerId, port: AxialCoord) -> bool:
    """Whether `port`'s dry dock has nothing in it -- no kind chosen for
    construction, and no damaged friendly ship waiting on repair. This is
    the gate `choose_production` enforces and `eligible_ports_for_choice`
    filters on; `player` must be the port's current controller."""
    state = game_state.players[player].port_production.get(port)
    if state is not None and state.current_choice is not None:
        return False
    occupant = game_state.ship_at(port)
    if occupant is not None and occupant.owner == player:
        stats = game_state.config.ship_stats.stats[occupant.kind]
        if occupant.current_hp < stats.hp:
            return False
    return True


def eligible_ports_for_choice(game_state: GameState, player: PlayerId) -> list[AxialCoord]:
    """`player`'s own controlled ports whose dry dock is currently free --
    i.e. exactly the ports a "choose what to build" prompt should offer
    this turn (see `choose_production`)."""
    return [
        port
        for port in game_state.board.controlled_ports_for(player)
        if is_dry_dock_free(game_state, player, port)
    ]


def choose_production(game_state: GameState, player: PlayerId, port: AxialCoord, kind: ShipKind) -> None:
    """Commit `port`'s free dry dock to building `kind` -- `run_production`
    accumulates points toward it (uncapped, unlike the idle state) each
    turn until it spawns. Raises ValueError if `player` doesn't control
    `port`, or if its dry dock isn't actually free (see
    `is_dry_dock_free`) -- a caller should only ever offer this for ports
    `eligible_ports_for_choice` already lists."""
    if port not in game_state.board.controlled_ports_for(player):
        raise ValueError(f"{player} does not control the port at {port}")
    if not is_dry_dock_free(game_state, player, port):
        raise ValueError(f"the dry dock at {port} is not free")
    state = game_state.players[player].port_production.setdefault(port, PortProduction())
    state.current_choice = kind


def auto_choose_production(game_state: GameState, player: PlayerId) -> None:
    """The default/AI choice: for every one of `player`'s own eligible
    (dry-dock-free) ports, pick a random kind from their build-order pool
    (`ProductionConfig.build_order_by_player`, falling back to the shared
    `build_order`), weighted by the inverse of each kind's own cost --
    not an equal chance per kind, but an equal *expected total points
    spent* per kind over many picks (pick frequency times cost is the
    same constant for every kind), so e.g. a Patrol Boat costing a tenth
    of a Battleship's gets picked roughly ten times as often, evening out
    how much of a side's total production budget ends up spent on each
    ship type rather than how many ships of each type get built. A
    no-op if the pool is empty. Still deliberately simple/context-free --
    picking reactively (e.g. based on what's visible of the enemy's own
    fleet/production) is real future work, not something this function
    does; each port's choice is also independent of every other port's,
    not coordinated across a player's whole fleet."""
    build_order = (game_state.config.production.build_order_by_player or {}).get(
        player, game_state.config.production.build_order
    )
    if not build_order:
        return
    stats = game_state.config.ship_stats.stats
    weights = [1 / stats[kind].cost for kind in build_order]
    progress = game_state.players[player].port_production
    for port in eligible_ports_for_choice(game_state, player):
        state = progress.setdefault(port, PortProduction())
        state.current_choice = random.choices(build_order, weights=weights, k=1)[0]


@dataclass
class PortStatus:
    """A port's current dry-dock contents, as visible to *either* player
    regardless of who controls it -- "each port has a spy that can report
    back." `controller` is `None` only for a non-port tile (callers
    normally only get a `PortStatus` for an actual port -- see
    `port_status`). Exactly one of `building`/`repairing_ship_id` is set
    at a time (the dry-dock exclusivity `is_dry_dock_free` enforces), or
    neither if the dock is genuinely idle (no choice made yet, nothing to
    repair)."""

    owner: PlayerId | None
    controller: PlayerId | None
    points: int
    building: ShipKind | None
    building_cost: int | None
    repairing_ship_id: int | None
    repairing_kind: ShipKind | None
    repairing_hp: int | None
    repairing_max_hp: int | None
    # True when `building`'s points already cover its cost, but it can't
    # actually spawn yet because a friendly ship (`run_production`'s own
    # occupant check) is sitting on the hex -- the fully-funded ship is
    # sitting in dry dock with nowhere to go until that ship leaves. Never
    # true at the same time as `repairing_ship_id` being set (repairing
    # pre-empts `building` entirely -- see `tla.production.run_production`
    # -- so a dock can't be both mid-repair and launch-blocked at once).
    build_ready_blocked: bool


def port_status(game_state: GameState, port: AxialCoord) -> PortStatus | None:
    """`None` if `port` isn't actually a port. Otherwise works for *any*
    port, friendly or enemy -- see `PortStatus`'s own docstring."""
    tile = game_state.board.get_tile(port)
    if tile is None or not tile.is_port:
        return None
    controller = tile.port_display_owner
    if controller is None:
        return PortStatus(
            owner=tile.port_owner,
            controller=None,
            points=0,
            building=None,
            building_cost=None,
            repairing_ship_id=None,
            repairing_kind=None,
            repairing_hp=None,
            repairing_max_hp=None,
            build_ready_blocked=False,
        )
    state = game_state.players[controller].port_production.get(port)
    stats = game_state.config.ship_stats.stats
    occupant = game_state.ship_at(port)
    repairing = (
        occupant if occupant is not None and occupant.owner == controller and occupant.current_hp < stats[occupant.kind].hp else None
    )
    building = state.current_choice if state is not None and repairing is None else None
    points = state.points if state is not None else 0
    build_ready_blocked = building is not None and occupant is not None and points >= stats[building].cost
    return PortStatus(
        owner=tile.port_owner,
        controller=controller,
        points=points,
        building=building,
        building_cost=stats[building].cost if building is not None else None,
        repairing_ship_id=repairing.id if repairing is not None else None,
        repairing_kind=repairing.kind if repairing is not None else None,
        repairing_hp=repairing.current_hp if repairing is not None else None,
        repairing_max_hp=stats[repairing.kind].hp if repairing is not None else None,
        build_ready_blocked=build_ready_blocked,
    )


def _spawn_ship(game_state: GameState, player: PlayerId, port: AxialCoord, kind: ShipKind) -> None:
    stats = game_state.config.ship_stats.stats[kind]
    ship_id = game_state.next_ship_id[player]
    game_state.next_ship_id[player] += 2
    display_key = (player, kind)
    display_number = game_state.next_display_number[display_key]
    game_state.next_display_number[display_key] += 2
    game_state.ships[ship_id] = Ship(
        id=ship_id,
        kind=kind,
        owner=player,
        position=port,
        current_hp=stats.hp,
        movement_remaining=0,  # movement phases for this turn are already over
        display_number=display_number,
    )
