"""Post-game replay logging: one JSON Lines (.jsonl) file per game, written
turn-by-turn by tla.rendering.game_view as a game is played. One-way
serialization only -- these records are for human review (see
replay_viewer.py at the repo root), never deserialized back into a live
GameState. No Arcade dependency, so ReplayWriter is equally usable from a
headless script (e.g. self-play debugging).

`write_half_turn`/`write_final` optionally also record AI-internal task
force state (goal, retreat status -- see tla.ai.task_force) for whichever
side(s) a caller passes in, so a replay can explain *why* an AI-controlled
side's ships moved where they did, not just where they moved. Purely a
diagnostic add-on -- omit `task_forces` entirely for a human-only game or
a caller that doesn't care.

Every record also includes `battle_log`: every combat round resolved
during the half-turn just written (see `GameState.battle_log`), so a
replay can be followed battle-by-battle -- attacker/defender identity,
exact carrier-assist contribution, round-by-round damage -- instead of
reconstructed after the fact from ship position/HP snapshots. Read
directly off `game_state`, unlike `task_forces` -- no separate param, and
never empty-by-omission the way `task_forces` can be.

`write_half_turn`/`write_final` also optionally record each AI-controlled
side's global-layer posture (see `tla.ai.global_strategy` and
`tla.ai.policy.NaivePolicy.posture_snapshot_for`) -- the posture value
itself plus the exact `(own, believed-enemy)` `(hp, damage)` totals it was
computed from. This exists because reconstructing that belief after the
fact from the rest of the replay log is lossy (the log doesn't capture
each port's internal production-queue state, so a reconstructed
`EnemyModel` can badly undercount a growing enemy fleet) -- logging it
directly avoids that reconstruction entirely. Same opt-in shape as
`task_forces`: omit for a human-only game or a caller that doesn't care.

`write_half_turn`/`write_final` also optionally record each AI-controlled
side's full `EnemyModel` belief (see `EnemyModel.belief_snapshot` and
`tla.ai.policy.NaivePolicy.enemy_belief_snapshot_for`) -- every
individually-tracked enemy ship's last known state, plus every remaining
`KindPool`'s belief field. Same motivation as `posture` above, taken
further: a replay review (game81, turn 3) found that even a *faithful*
reconstruction from everything else in this log -- real board, real
ships, real FOW-filtered visibility -- still had to guess at
`_exposure_term`'s actual reading, because a freshly-built `EnemyModel`
starts blind to anything not visible that exact turn, while the real one
carries forward whatever it diffused from turns of not having seen the
rest of the opponent's fleet. Logging the belief directly removes that
guess entirely. Same opt-in shape as `task_forces`/`posture`.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from tla.ai.task_force import TaskForce
from tla.config import Config
from tla.game_state import BattleLogEntry, GameState, MoveLogEntry, PortProduction, TurnPhase, TurnStats
from tla.ship import Ship
from tla.supabase_sink import SupabaseSink
from tla.tile import PlayerId, Tile


def _ship_dict(ship: Ship) -> dict:
    return {
        "id": ship.id,
        "kind": ship.kind.value,
        "owner": ship.owner,
        "position": [ship.position.q, ship.position.r],
        "hp": ship.current_hp,
        "surfaced": ship.surfaced,
        "movement_remaining": ship.movement_remaining,
        "display_number": ship.display_number,
    }


def _tile_dict(tile: Tile) -> dict:
    return {
        "coord": [tile.coord.q, tile.coord.r],
        "terrain": tile.terrain.value,
        "is_port": tile.is_port,
        "port_owner": tile.port_owner,
        "port_controller": tile.port_controller,
        # Fixed at map generation, never changes turn to turn -- so this
        # only needs to be in the initial board dump, not _port_dict's own
        # per-turn port-state updates below.
        "port_name": tile.port_name,
    }


def _port_dict(tile: Tile) -> dict:
    return {
        "coord": [tile.coord.q, tile.coord.r],
        "port_owner": tile.port_owner,
        "port_controller": tile.port_controller,
        "display_owner": tile.port_display_owner,
    }


def _turn_stats_dict(turn_stats: dict[PlayerId, TurnStats]) -> dict:
    return {
        str(player): {
            "hp_dealt": stats.hp_dealt,
            "hp_taken": stats.hp_taken,
            "ships_lost": [kind.value for kind in stats.ships_lost],
        }
        for player, stats in turn_stats.items()
    }


def _battle_log_entry_dict(entry: BattleLogEntry) -> dict:
    return {
        "attacker_id": entry.attacker_id,
        "attacker_kind": entry.attacker_kind.value,
        "attacker_owner": entry.attacker_owner,
        "defender_id": entry.defender_id,
        "defender_kind": entry.defender_kind.value,
        "defender_owner": entry.defender_owner,
        "attacker_display_number": entry.attacker_display_number,
        "defender_display_number": entry.defender_display_number,
        "battle_hex": [entry.battle_hex.q, entry.battle_hex.r],
        "damage_to_defender": entry.damage_to_defender,
        "damage_to_attacker": entry.damage_to_attacker,
        "attacker_carrier_bonus": entry.attacker_carrier_bonus,
        "defender_carrier_bonus": entry.defender_carrier_bonus,
        "defender_hp_after": entry.defender_hp_after,
        "attacker_hp_after": entry.attacker_hp_after,
        "defender_sunk": entry.defender_sunk,
        "attacker_sunk": entry.attacker_sunk,
    }


def _move_log_entry_dict(entry: MoveLogEntry) -> dict:
    return {
        "ship_id": entry.ship_id,
        "kind": entry.kind.value,
        "owner": entry.owner,
        "path": [[c.q, c.r] for c in entry.path],
    }


def _config_dict(config: Config) -> dict:
    """`dataclasses.asdict` makes every field of Config JSON-safe except the
    three spots that use ShipKind as a dict key or list value -- asdict
    leaves enum instances as-is (they're not dataclasses/list/dict), which
    json.dumps can't handle as dict keys and shouldn't have to for list
    values either."""
    data = dataclasses.asdict(config)
    data["ship_stats"]["stats"] = {
        kind.value: stats for kind, stats in data["ship_stats"]["stats"].items()
    }
    data["fleet"]["counts"] = {
        kind.value: count for kind, count in data["fleet"]["counts"].items()
    }
    if data["fleet"]["counts_by_player"] is not None:
        data["fleet"]["counts_by_player"] = {
            str(player): {kind.value: count for kind, count in counts.items()}
            for player, counts in data["fleet"]["counts_by_player"].items()
        }
    data["production"]["build_order"] = [kind.value for kind in data["production"]["build_order"]]
    if data["production"]["build_order_by_player"] is not None:
        data["production"]["build_order_by_player"] = {
            str(player): [kind.value for kind in build_order]
            for player, build_order in data["production"]["build_order_by_player"].items()
        }
    return data


def _posture_dict(posture: dict[PlayerId, dict]) -> dict:
    """`posture` is `{player: NaivePolicy.posture_snapshot_for(player)}`,
    pre-filtered by the caller to drop `None` entries (players that
    haven't had `plan_movement` called for them yet, or aren't
    AI-controlled) -- this just stringifies the keys the same way
    `_turn_stats_dict` does."""
    return {str(player): snapshot for player, snapshot in posture.items()}


def _enemy_beliefs_dict(enemy_beliefs: dict[PlayerId, dict]) -> dict:
    """`enemy_beliefs` is `{player: NaivePolicy.enemy_belief_snapshot_for(
    player)}`, pre-filtered by the caller to drop `None` entries -- same
    shape and same reasoning as `_posture_dict`."""
    return {str(player): snapshot for player, snapshot in enemy_beliefs.items()}


def _ports(game_state: GameState) -> list[dict]:
    return [_port_dict(tile) for tile in game_state.board.tiles.values() if tile.is_port]


def _port_production_dict(production: PortProduction) -> dict:
    return {
        "next_index": production.next_index,
        "points": production.points,
        "current_choice": production.current_choice.value if production.current_choice is not None else None,
    }


def _port_productions(game_state: GameState) -> dict:
    """Both players' complete per-port dry-dock state (see
    `tla.game_state.PortProduction`), keyed first by player (stringified,
    same convention as `_turn_stats_dict`) then by `"q,r"` port coord --
    a port missing from a player's own mapping has never had anything
    happen at it, equivalent to a fresh, idle dock (see
    `PortProduction`'s own docstring), so only non-default entries need
    transmitting.

    New ground, unlike everything else in this module -- there's no
    prior serialization to extend here, since per-port production
    choice is new, player-driven state (see
    `tla.production.choose_production`). Needed for real multiplayer
    correctness: `tla.turn_manager.TurnManager.end_movement_phase` runs
    `tla.production.run_production` for *both* players at once, at
    every full-turn boundary, independently on each seat's own local
    `GameState` (see `tla.web_bridge.apply_remote_record`'s own
    docstring on why that's safe for a *deterministic* function of
    `game_state`'s own fields) -- but a human player's own
    `current_choice` is a real decision the other seat's client has no
    way to derive on its own the way an AI's plain rotation always
    could. Captured as *both* players' state, not just the mover's own,
    because a port capture mid-movement (see
    `tla.production.handle_port_capture`) can reset the *other*
    player's own dry dock too, entirely on the mover's own client -- the
    other seat needs that reflected as well, not just newly-chosen
    kinds."""
    return {
        str(player): {
            f"{coord.q},{coord.r}": _port_production_dict(production)
            for coord, production in state.port_production.items()
        }
        for player, state in game_state.players.items()
    }


def _task_force_dict(force: TaskForce) -> dict:
    """AI-internal task-force state -- never part of `GameState` itself
    (see `tla.ai.task_force`'s own module docstring), included here purely
    as an opt-in diagnostic so a replay can explain *why* an AI-controlled
    side's ships moved where they did, not just where they moved."""
    goal = (
        {"kind": force.goal.kind.value, "target": [force.goal.target.q, force.goal.target.r]}
        if force.goal is not None
        else None
    )
    return {
        "id": force.id,
        "owner": force.owner,
        "member_ids": sorted(force.member_ids),
        "goal": goal,
        "turns_since_progress": force.turns_since_progress,
        "best_progress_distance": force.best_progress_distance,
        "retreating": force.retreating,
        "retreat_turns": force.retreat_turns,
        "retreat_threat_power": list(force.retreat_threat_power) if force.retreat_threat_power else None,
        "last_strategy": force.last_strategy,
        "last_strategy_gate": force.last_strategy_gate,
        "last_visible_threat": force.last_visible_threat,
        "last_probable_threat": force.last_probable_threat,
    }


def initial_record(
    game_state: GameState, *, seed: int | None = None, belief_path: str | None = None
) -> dict:
    """`belief_path` (as given on the command line, not resolved) is just
    carried along for `replay_gui.py` to auto-locate the paired HDF5
    belief file (see `tla.ai.belief_store`) without needing it passed
    again explicitly -- None if `--belief` wasn't used. Module-level (not
    a `ReplayWriter` method) so `tla.web_bridge`/`tla.supabase_sink` can
    build the exact same shape without needing a `ReplayWriter` instance
    of their own -- one canonical record shape, reused by the local
    JSONL log, the in-game replay-review prompt, and anything pushing
    these records to Supabase (desktop or web)."""
    board = game_state.board
    return {
        "type": "initial",
        "seed": seed,
        "belief_path": belief_path,
        "config": _config_dict(game_state.config),
        "board": {
            "width": board.width,
            "height": board.height,
            "hex_pixel_size": board.hex_pixel_size,
            "tiles": [_tile_dict(tile) for tile in board.tiles.values()],
        },
        "ships": [_ship_dict(ship) for ship in game_state.ships.values()],
    }


def half_turn_record(
    game_state: GameState,
    *,
    phase: TurnPhase,
    player: PlayerId,
    task_forces: list[TaskForce] | None = None,
    posture: dict[PlayerId, dict] | None = None,
    enemy_beliefs: dict[PlayerId, dict] | None = None,
) -> dict:
    return {
        "type": "half_turn",
        "turn_number": game_state.turn_number,
        "player": player,
        "phase": phase.value,
        "ships": [_ship_dict(ship) for ship in game_state.ships.values()],
        "ports": _ports(game_state),
        "port_production": _port_productions(game_state),
        "turn_stats": _turn_stats_dict(game_state.turn_stats),
        "battle_log": [_battle_log_entry_dict(e) for e in game_state.battle_log],
        "move_log": [_move_log_entry_dict(e) for e in game_state.move_log],
        "task_forces": [_task_force_dict(f) for f in (task_forces or [])],
        "posture": _posture_dict(posture or {}),
        "enemy_beliefs": _enemy_beliefs_dict(enemy_beliefs or {}),
    }


def final_record(
    game_state: GameState,
    *,
    task_forces: list[TaskForce] | None = None,
    posture: dict[PlayerId, dict] | None = None,
    enemy_beliefs: dict[PlayerId, dict] | None = None,
) -> dict:
    return {
        "type": "final",
        "turn_number": game_state.turn_number,
        "winner": game_state.winner,
        "ships": [_ship_dict(ship) for ship in game_state.ships.values()],
        "ports": _ports(game_state),
        "port_production": _port_productions(game_state),
        "turn_stats": _turn_stats_dict(game_state.turn_stats),
        "battle_log": [_battle_log_entry_dict(e) for e in game_state.battle_log],
        "move_log": [_move_log_entry_dict(e) for e in game_state.move_log],
        "task_forces": [_task_force_dict(f) for f in (task_forces or [])],
        "posture": _posture_dict(posture or {}),
        "enemy_beliefs": _enemy_beliefs_dict(enemy_beliefs or {}),
    }


class ReplayWriter:
    """Builds one record per call -- an "initial" record, then one
    "half_turn" record per player movement phase, then a single "final"
    record once the game ends -- appending each to `self.records` in
    memory. If `path` is given, each is also written as one JSON object
    per line, flushed immediately (turn frequency is low, and flushing
    means a crash mid-game doesn't lose the log); if `path` is None,
    `self.records` is the only record of the game, never touching disk --
    this is how tla.rendering.game_view.GameView's in-game "Review game?"
    prompt (see `GameView._open_review`) can always replay the game that
    was just played, whether or not --replay was passed.

    `supabase_sink`, if given (see `tla.supabase_sink.SupabaseSink`, wired
    up by main.py's --supabase-url/--supabase-key flags), also pushes
    every record to a Supabase table over its REST API -- opt-in, and
    independent of local file logging (a game with neither --replay nor
    Supabase configured still builds `self.records` in memory only, for
    the in-game review prompt)."""

    def __init__(self, path: str | Path | None = None, *, supabase_sink: SupabaseSink | None = None) -> None:
        self._file = open(path, "w") if path is not None else None
        self._supabase_sink = supabase_sink
        self.records: list[dict] = []
        self.finalized = False

    def _write(self, record: dict) -> None:
        self.records.append(record)
        if self._file is not None:
            self._file.write(json.dumps(record) + "\n")
            self._file.flush()
        if self._supabase_sink is not None:
            self._supabase_sink.write(record)

    def write_initial(
        self, game_state: GameState, *, seed: int | None = None, belief_path: str | None = None
    ) -> None:
        self._write(initial_record(game_state, seed=seed, belief_path=belief_path))

    def write_half_turn(
        self,
        game_state: GameState,
        *,
        phase: TurnPhase,
        player: PlayerId,
        task_forces: list[TaskForce] | None = None,
        posture: dict[PlayerId, dict] | None = None,
        enemy_beliefs: dict[PlayerId, dict] | None = None,
    ) -> None:
        self._write(
            half_turn_record(
                game_state, phase=phase, player=player, task_forces=task_forces, posture=posture, enemy_beliefs=enemy_beliefs
            )
        )

    def write_final(
        self,
        game_state: GameState,
        *,
        task_forces: list[TaskForce] | None = None,
        posture: dict[PlayerId, dict] | None = None,
        enemy_beliefs: dict[PlayerId, dict] | None = None,
    ) -> None:
        """No-op if already finalized -- safe to call speculatively (e.g.
        every frame once the winner is set) without writing duplicate
        records or writing to a closed file."""
        if self.finalized:
            return
        self._write(final_record(game_state, task_forces=task_forces, posture=posture, enemy_beliefs=enemy_beliefs))
        self.finalized = True
        if self._file is not None:
            self._file.close()
