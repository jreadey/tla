"""Ship kinds, their stat sheet, and the mutable per-instance Ship state."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from tla.hexgrid import AxialCoord
from tla.tile import PlayerId


class ShipKind(Enum):
    BATTLESHIP = "battleship"
    CARRIER = "carrier"
    CRUISER = "cruiser"
    DESTROYER = "destroyer"
    SUBMARINE = "submarine"
    PATROL_BOAT = "patrol_boat"


@dataclass(frozen=True)
class ShipStats:
    """Stat sheet for one ship kind.

    `movement` is the normal move budget; for submarines it is the surfaced
    budget, and `movement_submerged` gives the (lower) submerged budget.
    `damage` applies to any enemy ship except a submerged submarine, which
    can only be damaged by `asw` (anti-submarine warfare).
    """

    movement: int
    hp: int
    damage: int
    asw: int
    cost: int
    movement_submerged: int | None = None


@dataclass
class Ship:
    """One ship on the board. `surfaced` is only meaningful for submarines --
    every other kind stays `True` and is never toggled.

    A submarine may toggle surfaced/submerged at most once per turn, and
    only before it has spent any movement -- `toggled_this_turn` tracks
    whether that one opportunity has been used yet this turn (see
    tla.movement.toggle_submarine_state).
    """

    id: int
    kind: ShipKind
    owner: PlayerId
    position: AxialCoord
    current_hp: int
    surfaced: bool = True
    movement_remaining: int = 0
    toggled_this_turn: bool = False
    # The per-(owner, kind) callsign number shown in the UI (e.g. "BB1") --
    # distinct from `id` (globally unique across every kind, used as the
    # `GameState.ships` dict key) because two different kinds numbering
    # from 1 would otherwise collide there. Same odd-for-A/even-for-B
    # parity as `id`, but counted separately per ship kind -- see
    # `tla.game_state.next_display_number_after`/`GameState.
    # next_display_number`. Defaults to 0 for a bare test-constructed
    # Ship that never goes through `tla.fleet_setup`/`tla.production`'s
    # real assignment -- never shown to a player in practice.
    display_number: int = 0

    def max_movement(self, stats: ShipStats) -> int:
        """`stats` must be this ship's own ShipStats. Submerged submarines
        use the lower movement_submerged budget."""
        if self.kind == ShipKind.SUBMARINE and not self.surfaced:
            return stats.movement_submerged if stats.movement_submerged is not None else stats.movement
        return stats.movement

    @property
    def is_sunk(self) -> bool:
        return self.current_hp <= 0
