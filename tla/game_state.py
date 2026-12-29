"""Aggregate game state: the map, all ships, turn/phase tracking, and each
player's production economy. No Arcade dependency."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from tla.board import Board
from tla.config import Config
from tla.fleet_setup import place_initial_fleets
from tla.hexgrid import AxialCoord
from tla.mapgen import generate_map
from tla.ship import Ship, ShipKind
from tla.tile import PLAYER_A, PLAYER_B, PlayerId
from tla.win_condition import check_elimination


class TurnPhase(Enum):
    MOVE_A = "move_a"
    MOVE_B = "move_b"


@dataclass
class PortProduction:
    """One port's own dry-dock state: `current_choice` is the ship kind
    its dock is currently building (`None` if the dock is free -- nothing
    chosen yet, see `tla.production.choose_production`/
    `eligible_ports_for_choice`), and `points` is what's banked toward it
    -- capped at a single turn's worth while `current_choice` is `None`,
    uncapped once something's chosen; see `tla.production.run_production`.
    `next_index` is unrelated to a human's own choice -- it was the
    AI/default's own cursor into a round-robin `ProductionConfig.
    build_order`; `auto_choose_production` now picks each kind at random
    (weighted so every kind gets roughly the same total points spent on
    it over time, not roughly the same number of picks -- see that
    function's own docstring), so this is never read or advanced any
    more. Left in place (always 0 from here on) purely so existing
    on-disk replay JSON and serialization code that already expects this
    key keep working unchanged.

    Both fields persist even while the port is occupied by a friendly
    ship and can't spawn, but are wiped the instant an enemy ship occupies
    the port, resetting to a fresh, undecided dry dock for whoever
    controls it next; see tla.production.handle_port_capture.

    If the occupying friendly ship is damaged, `points` gets spent on
    repairing it (1 point per HP) before anything else, same pool as
    everything above, pre-empting `current_choice` for the turn without
    losing it -- see tla.production.run_production."""

    next_index: int = 0
    points: int = 0
    current_choice: ShipKind | None = None


@dataclass
class PlayerState:
    # Each of the player's ports keeps its own dry-dock state -- see
    # PortProduction and tla.production. A port with no entry here has
    # never had anything happen at it (equivalent to a fresh, idle dock).
    port_production: dict[AxialCoord, PortProduction] = field(default_factory=dict)


def _default_next_display_number() -> dict[tuple[PlayerId, ShipKind], int]:
    """Starting value for every (owner, kind) pair's own UI callsign
    counter (see `Ship.display_number`) -- 1 for Player A, 2 for Player
    B, same parity as `GameState.next_ship_id`'s own default, just one
    counter per ship kind instead of one shared across all of them."""
    return {(player, kind): (1 if player == PLAYER_A else 2) for player in (PLAYER_A, PLAYER_B) for kind in ShipKind}


@dataclass
class TurnStats:
    """One player's running battle tally for the turn currently in
    progress -- both their own and the opponent's movement phases, since
    the after-action report (tla.rendering.game_view) covers the whole
    turn at once. Accumulated by tla.battle.resolve_round/
    apply_battle_outcome as battles happen, and reset by
    tla.turn_manager.end_movement_phase once a new turn actually starts
    (after the report has had a chance to show it)."""

    hp_dealt: int = 0
    hp_taken: int = 0
    ships_lost: list[ShipKind] = field(default_factory=list)


@dataclass
class BattleLogEntry:
    """One resolved combat round -- appended by `tla.battle.resolve_round`,
    the single chokepoint both the AI's synchronous `run_battle` loop and
    the human UI's manual round-by-round driving
    (`tla.rendering.game_view._resolve_battle_round`) already go through,
    so this is a complete, per-round record of every exchange regardless of
    who's playing. Lives here rather than in `tla.battle` for the same
    reason `TurnStats` does: `tla.battle` imports `GameState` from this
    module, so a type it populates can't also be defined there without a
    circular import.

    One entry per *round*, not per battle -- grouping consecutive entries
    that share the same `attacker_id`/`defender_id` into one printed
    "battle" is left to a reader (see `replay_viewer.py`), not tracked
    here with an explicit id.

    Unlike `TurnStats` (deliberately cumulative across both halves of a
    turn, reset once after `move_b`), this is cleared at the start of
    *every* half-turn (see `tla.turn_manager.TurnManager.
    end_movement_phase`) -- half-turn granularity is what following a
    specific battle actually needs, and a turn-cumulative list would just
    force every consumer to de-duplicate what it already saw last record."""

    attacker_id: int
    attacker_kind: ShipKind
    attacker_owner: PlayerId
    defender_id: int
    defender_kind: ShipKind
    defender_owner: PlayerId
    # Each ship's own UI callsign number (see `Ship.display_number`),
    # captured at the moment of the round -- a sunk ship is deleted from
    # `GameState.ships` right after (see `tla.battle.apply_battle_
    # outcome`), so a later reader (a toast drawn from this same entry,
    # or a replay review) can't look it back up by id the way it still
    # can for `attacker_kind`/`defender_kind`.
    attacker_display_number: int
    defender_display_number: int
    battle_hex: AxialCoord
    damage_to_defender: int
    damage_to_attacker: int
    # The carrier-bonus component of each side's damage above, broken out
    # -- see `tla.battle.carrier_bonus_for` -- so a reader can compute
    # exact carrier-assist totals instead of estimating them from ship
    # positions after the fact.
    attacker_carrier_bonus: int
    defender_carrier_bonus: int
    defender_hp_after: int
    attacker_hp_after: int
    defender_sunk: bool
    attacker_sunk: bool


@dataclass
class MoveLogEntry:
    """One continuous stretch of hexes a single ship actually traveled --
    appended, in the exact chronological order ships moved, by
    `tla.movement.move_ship`/`move_ship_along_path` and
    `tla.battle.apply_battle_outcome`'s final capture step (a surviving
    attacker's last hex onto a just-sunk defender's position). `path` is
    inclusive of both ends (`path[0]` is where this stretch started,
    `path[-1]` is where it ended), the exact hex-by-hex route -- not just
    origin/destination -- so a reader (the replay viewer) can animate the
    real route instead of a straight-line jump between the two.

    A single ship can appear more than once in one half-turn: an
    engagement's approach is one entry, and (if the attacker wins) the
    final single-hex capture step is a second, separate entry right after
    it. Same half-turn lifecycle as `battle_log` (see `BattleLogEntry`) --
    cleared at both transitions by `tla.turn_manager.TurnManager.
    end_movement_phase`, for the same reason: this is what happened
    *this* half-turn, not a cumulative history."""

    ship_id: int
    kind: ShipKind
    owner: PlayerId
    path: list[AxialCoord]


@dataclass
class GameState:
    config: Config
    board: Board
    ships: dict[int, Ship] = field(default_factory=dict)
    current_player: PlayerId = PLAYER_A
    phase: TurnPhase = TurnPhase.MOVE_A
    turn_number: int = 1
    players: dict[PlayerId, PlayerState] = field(
        default_factory=lambda: {PLAYER_A: PlayerState(), PLAYER_B: PlayerState()}
    )
    # Per-player, each stepping by 2 -- Player A's ships are always odd
    # ids, Player B's always even, so a ship's own id parity alone tells
    # you its side at a glance (e.g. in a hex-grid printout or a replay
    # log) without needing to cross-reference `owner`.
    next_ship_id: dict[PlayerId, int] = field(default_factory=lambda: {PLAYER_A: 1, PLAYER_B: 2})
    # One counter per (owner, kind) pair, for that ship's own UI callsign
    # number (e.g. "BB1") -- see `Ship.display_number`. Separate from
    # next_ship_id above because the callsign numbers itself per kind
    # (Player A's battleships and carriers each start their own count at
    # 1), while `id` is one shared counter across every kind.
    next_display_number: dict[tuple[PlayerId, ShipKind], int] = field(default_factory=_default_next_display_number)
    winner: PlayerId | None = None
    turn_stats: dict[PlayerId, TurnStats] = field(
        default_factory=lambda: {PLAYER_A: TurnStats(), PLAYER_B: TurnStats()}
    )
    # Every combat round resolved since the current half-turn began -- see
    # BattleLogEntry for why this has a different (shorter) lifecycle than
    # turn_stats above, despite both being populated by tla.battle.
    battle_log: list[BattleLogEntry] = field(default_factory=list)
    # Every ship movement resolved since the current half-turn began, in the
    # order it actually happened -- see MoveLogEntry for why this has the
    # same half-turn lifecycle as battle_log above.
    move_log: list[MoveLogEntry] = field(default_factory=list)
    # Whoever controlled every port on the map as of the most recent full
    # turn boundary -- None if no single player did. See
    # tla.win_condition.advance_port_control_claim: total port control
    # only wins once the SAME player holds this two boundaries running
    # (i.e. continuously through one full intervening turn), so this is
    # the "clock" that tracks whether that streak is still alive.
    port_control_claimant: PlayerId | None = None

    def ship_at(self, coord: AxialCoord) -> Ship | None:
        for ship in self.ships.values():
            if ship.position == coord:
                return ship
        return None

    def ships_for(self, player: PlayerId) -> list[Ship]:
        return [ship for ship in self.ships.values() if ship.owner == player]

    def refresh_winner(self) -> None:
        """Re-evaluate the elimination win condition and set `winner` if
        it's now met. Never un-sets an already-decided winner, so this is
        safe to call speculatively -- it's meant to be called by the rules
        layer itself (movement, battle) right after any mutation that
        could end the game: a ship sunk, rather than left to whatever's
        driving the game (a human UI or an AI) to remember to check
        afterward. Total port control is deliberately NOT checked here --
        unlike elimination, it doesn't win instantly; see
        tla.win_condition.advance_port_control_claim, called once per full
        turn boundary by tla.turn_manager."""
        if self.winner is not None:
            return
        self.winner = check_elimination(self)


def next_ship_id_after(ships: dict[int, Ship]) -> dict[PlayerId, int]:
    """Derives next_ship_id the same way `new_game` always has -- each
    side's next id continues on from its own highest existing ship id (or
    that side's own GameState.next_ship_id default, if it somehow has no
    ships at all). Only valid for a fresh fleet with no production yet
    (true right after `new_game` itself, and equally true of a game's
    `initial` replay/Supabase record -- see
    tla.web_bridge.game_state_from_initial_record, which needs this same
    derivation for a record that doesn't carry next_ship_id separately)."""
    default_start = {PLAYER_A: 1, PLAYER_B: 2}  # matches GameState.next_ship_id's own default
    return {
        player: max((sid for sid, s in ships.items() if s.owner == player), default=default_start[player] - 2) + 2
        for player in (PLAYER_A, PLAYER_B)
    }


def next_display_number_after(ships: dict[int, Ship]) -> dict[tuple[PlayerId, ShipKind], int]:
    """`next_ship_id_after`'s own counterpart for `Ship.display_number` --
    each (owner, kind) pair's next callsign number continues on from its
    own highest existing ship's `display_number` (or that pair's
    `_default_next_display_number` start, if it has no ships of that
    kind at all). Same "fresh fleet, no production yet" caveat as
    `next_ship_id_after`."""
    defaults = _default_next_display_number()
    return {
        (player, kind): max(
            (s.display_number for s in ships.values() if s.owner == player and s.kind == kind),
            default=defaults[(player, kind)] - 2,
        )
        + 2
        for player in (PLAYER_A, PLAYER_B)
        for kind in ShipKind
    }


def new_game(config: Config, seed: int) -> GameState:
    board = generate_map(config.map, config.ports, seed=seed)
    ships = place_initial_fleets(board, config, seed)
    next_ship_id = next_ship_id_after(ships)
    next_display_number = next_display_number_after(ships)
    return GameState(
        config=config,
        board=board,
        ships=ships,
        next_ship_id=next_ship_id,
        next_display_number=next_display_number,
    )
