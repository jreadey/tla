"""Random initial fleet placement, near each player's own ports."""

from __future__ import annotations

import random

from tla.board import Board
from tla.config import Config
from tla.hexgrid import AxialCoord, hexes_in_range
from tla.mapgen import largest_sea_component
from tla.ship import Ship
from tla.tile import PLAYER_A, PLAYER_B


def place_initial_fleets(board: Board, config: Config, seed: int) -> dict[int, Ship]:
    rng = random.Random(seed)
    ships: dict[int, Ship] = {}
    # Per-player, each stepping by 2 -- matches GameState.next_ship_id's
    # own scheme (Player A always odd, Player B always even) so parity
    # alone identifies a ship's side everywhere, from the very first ship
    # placed through anything production builds later.
    next_id = {PLAYER_A: 1, PLAYER_B: 2}
    # Restrict candidates to the main navigable sea -- otherwise a small
    # enclosed pond within hex-distance of a port (hex distance ignores
    # land in between) could be picked, permanently stranding a ship with
    # no path to the rest of the map.
    main_sea = largest_sea_component(board)

    for player in (PLAYER_A, PLAYER_B):
        ports = board.ports_for(player)
        occupied: set[AxialCoord] = set()
        # A per-player override (see FleetConfig.counts_by_player) entirely
        # replaces the shared `counts` for this player's own starting
        # fleet -- e.g. a matchup-testing scenario where one side starts
        # with only Battleships and the other only Destroyers.
        counts = (config.fleet.counts_by_player or {}).get(player, config.fleet.counts)
        for kind, count in counts.items():
            stats = config.ship_stats.stats[kind]
            for _ in range(count):
                coord = _pick_start_hex(board, ports, occupied, main_sea, rng)
                occupied.add(coord)
                ship_id = next_id[player]
                ships[ship_id] = Ship(
                    id=ship_id,
                    kind=kind,
                    owner=player,
                    position=coord,
                    current_hp=stats.hp,
                    movement_remaining=stats.movement,
                )
                next_id[player] += 2

    return ships


def _pick_start_hex(
    board: Board,
    ports: list[AxialCoord],
    occupied: set[AxialCoord],
    main_sea: set[AxialCoord],
    rng: random.Random,
) -> AxialCoord:
    """A sea hex near one of `ports`, and in the main navigable sea -- never
    a port hex itself, so every port starts free and ready to receive the
    first ship production builds, rather than being blocked by the starting
    fleet; never an isolated pond, so no ship starts permanently stranded."""
    max_radius = board.width + board.height
    radius = 1
    while radius <= max_radius:
        candidates: set[AxialCoord] = set()
        for port in ports:
            candidates.update(hexes_in_range(port, radius))
        valid = [c for c in candidates if c in main_sea and c not in occupied]
        if valid:
            return rng.choice(valid)
        radius += 1
    raise RuntimeError("Could not find enough sea room near a port to place the starting fleet.")
