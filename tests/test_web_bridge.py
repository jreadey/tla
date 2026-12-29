import json

from tla.config import Config
from tla.game_state import PortProduction, new_game
from tla.hexgrid import AxialCoord
from tla.production import choose_production
from tla.ship import ShipKind
from tla.tile import PLAYER_A, PLAYER_B
from tla.replay import final_record, half_turn_record, initial_record
from tla.web_bridge import (
    apply_remote_record,
    board_dict,
    config_dict,
    config_from_full_dict,
    final_replay_record,
    game_state_from_dict,
    game_state_from_initial_record,
    half_turn_replay_record,
    hidden_ship_ids_dict,
    initial_replay_record,
    new_game_payload,
    ships_dict,
    turn_dict,
    visible_hexes_dict,
)


def _small_game(**config_overrides):
    config = Config.from_dict(
        {
            "map": {"width": 16, "height": 10, "noise_scale": 5.0},
            "ports": {"ports_per_player": 2, "min_port_spacing": 2},
            **config_overrides,
        }
    )
    return new_game(config, seed=1)


def test_board_dict_is_json_safe_and_matches_board_shape():
    game_state = _small_game()
    data = board_dict(game_state)
    json.dumps(data)  # must not raise
    assert data["width"] == game_state.board.width
    assert data["height"] == game_state.board.height
    assert len(data["tiles"]) == len(game_state.board.tiles)
    tile = data["tiles"][0]
    assert set(tile) == {"coord", "terrain", "is_port", "port_owner", "port_controller", "port_name"}


def test_ships_dict_is_json_safe_and_matches_ship_count():
    game_state = _small_game()
    data = ships_dict(game_state)
    json.dumps(data)
    assert len(data) == len(game_state.ships)
    ship = data[0]
    assert set(ship) == {
        "id",
        "kind",
        "owner",
        "position",
        "hp",
        "surfaced",
        "movement_remaining",
        "display_number",
    }


def test_turn_dict_is_json_safe_and_reflects_initial_state():
    game_state = _small_game()
    data = turn_dict(game_state)
    json.dumps(data)
    assert data["current_player"] == game_state.current_player
    assert data["turn_number"] == 1
    assert data["winner"] is None
    assert len(data["ports"]) == sum(1 for t in game_state.board.tiles.values() if t.is_port)
    assert data["turn_stats"]["1"]["hp_dealt"] == 0
    assert data["battle_log"] == []
    assert len(data["port_status"]) == len(data["ports"])  # every port, not just the mover's


def test_turn_dict_port_status_is_keyed_by_qr_string_and_covers_either_side():
    # Covers both a port the current mover controls (fresh, idle dock) and
    # one the *other* player controls (building something) -- turn_dict's
    # own "every port, friendly or enemy" spy contract (see tla.production.
    # port_status).
    game_state = _small_game()
    port_coords = [c for c, t in game_state.board.tiles.items() if t.is_port]
    own_port = next(c for c in port_coords if game_state.board.get_tile(c).port_owner == game_state.current_player)
    enemy_port = next(c for c in port_coords if game_state.board.get_tile(c).port_owner != game_state.current_player)

    from tla.production import choose_production

    other_player = PLAYER_B if game_state.current_player == PLAYER_A else PLAYER_A
    choose_production(game_state, other_player, enemy_port, ShipKind.DESTROYER)

    data = turn_dict(game_state)
    json.dumps(data)

    own_status = data["port_status"][f"{own_port.q},{own_port.r}"]
    assert own_status["controller"] == game_state.current_player
    assert own_status["building"] is None

    enemy_status = data["port_status"][f"{enemy_port.q},{enemy_port.r}"]
    assert enemy_status["controller"] == other_player
    assert enemy_status["building"] == "destroyer"
    assert enemy_status["building_cost"] == 4


def test_config_dict_is_json_safe_and_exposes_player_kinds_and_pacing():
    game_state = _small_game(player_kinds={"b": "ai"})
    data = config_dict(game_state)
    json.dumps(data)
    assert data["player_kinds"][2] == "ai"
    assert data["player_kinds"][1] == "human"
    assert isinstance(data["ai"]["turn_pacing_seconds"], float)


def test_visible_hexes_dict_is_json_safe_and_includes_own_ship_hex():
    game_state = _small_game()
    ship = next(s for s in game_state.ships.values() if s.owner == PLAYER_A)
    data = visible_hexes_dict(game_state, PLAYER_A)
    json.dumps(data)
    assert [ship.position.q, ship.position.r] in data


def test_hidden_ship_ids_dict_hides_a_distant_submerged_submarine():
    game_state = _small_game()
    enemy_sub = next(s for s in game_state.ships.values() if s.owner == PLAYER_B)
    enemy_sub.kind = ShipKind.SUBMARINE
    enemy_sub.surfaced = False
    enemy_sub.position = AxialCoord(0, 0)  # far from every PLAYER_A ship
    data = hidden_ship_ids_dict(game_state, PLAYER_A)
    json.dumps(data)
    assert enemy_sub.id in data
    # Never hidden from its own owner.
    assert hidden_ship_ids_dict(game_state, PLAYER_B) == [] or enemy_sub.id not in hidden_ship_ids_dict(
        game_state, PLAYER_B
    )


def test_hidden_ship_ids_dict_never_hides_the_viewers_own_ships():
    game_state = _small_game()
    data = hidden_ship_ids_dict(game_state, PLAYER_A)
    own_ids = {s.id for s in game_state.ships.values() if s.owner == PLAYER_A}
    assert not (own_ids & set(data))


def _small_config(**config_overrides):
    return Config.from_dict(
        {
            "map": {"width": 16, "height": 10, "noise_scale": 5.0},
            "ports": {"ports_per_player": 2, "min_port_spacing": 2},
            **config_overrides,
        }
    )


def test_new_game_payload_is_json_safe_and_matches_a_direct_new_game():
    config = _small_config()
    direct = new_game(config, seed=1)
    payload = new_game_payload(config, seed=1)
    json.dumps(payload)
    assert payload["board"] == board_dict(direct)
    assert payload["ships"] == ships_dict(direct)
    assert payload["next_ship_id"] == {str(p): sid for p, sid in direct.next_ship_id.items()}
    assert payload["next_display_number"]["1"]["battleship"] == direct.next_display_number[(PLAYER_A, ShipKind.BATTLESHIP)]
    assert payload["next_display_number"]["2"]["battleship"] == direct.next_display_number[(PLAYER_B, ShipKind.BATTLESHIP)]
    assert payload["seed"] == 1


def test_new_game_payload_resolves_and_reports_a_seed_when_none_is_given():
    """The web build passes seed=None so a precomputed pool (see tla.
    seed_pools) can apply -- it still needs to know which seed it got,
    to report/replay it, the same way it would if it had picked one
    itself."""
    config = _small_config()
    payload = new_game_payload(config, seed=None)
    assert isinstance(payload["seed"], int)
    # Reproducible: the resolved seed, used directly, gives the same game.
    direct = new_game(config, seed=payload["seed"])
    assert payload["board"] == board_dict(direct)


def test_game_state_from_dict_round_trips_new_game_payload():
    config = _small_config()
    direct = new_game(config, seed=1)
    payload = new_game_payload(config, seed=1)
    rebuilt = game_state_from_dict(
        config, payload["board"], payload["ships"], payload["next_ship_id"], payload["next_display_number"]
    )

    assert rebuilt.board.width == direct.board.width
    assert rebuilt.board.height == direct.board.height
    assert rebuilt.board.hex_pixel_size == direct.board.hex_pixel_size
    assert set(rebuilt.board.tiles) == set(direct.board.tiles)
    for coord, tile in direct.board.tiles.items():
        rebuilt_tile = rebuilt.board.tiles[coord]
        assert rebuilt_tile.terrain == tile.terrain
        assert rebuilt_tile.is_port == tile.is_port
        assert rebuilt_tile.port_owner == tile.port_owner
        assert rebuilt_tile.port_name == tile.port_name

    assert set(rebuilt.ships) == set(direct.ships)
    for ship_id, ship in direct.ships.items():
        rebuilt_ship = rebuilt.ships[ship_id]
        assert rebuilt_ship.kind == ship.kind
        assert rebuilt_ship.owner == ship.owner
        assert rebuilt_ship.position == ship.position
        assert rebuilt_ship.current_hp == ship.current_hp
        assert rebuilt_ship.surfaced == ship.surfaced
        assert rebuilt_ship.movement_remaining == ship.movement_remaining
        assert rebuilt_ship.display_number == ship.display_number

    assert rebuilt.next_ship_id == direct.next_ship_id
    assert rebuilt.next_display_number == direct.next_display_number
    # Everything else is a fresh GameState's own default, same as a real
    # new_game() -- not part of the payload at all.
    assert rebuilt.current_player == direct.current_player
    assert rebuilt.phase == direct.phase
    assert rebuilt.turn_number == 1
    assert rebuilt.winner is None


def test_game_state_from_dict_result_is_actually_playable():
    """Not just structurally equal -- a real movement call must work on
    the reconstructed GameState, proving it's genuinely usable by the
    rest of the engine, not just a lookalike."""
    config = _small_config()
    payload = new_game_payload(config, seed=1)
    game_state = game_state_from_dict(
        config, payload["board"], payload["ships"], payload["next_ship_id"], payload["next_display_number"]
    )

    from tla.movement import reachable_hexes

    ship = next(iter(game_state.ships.values()))
    reachable = reachable_hexes(ship, game_state)
    assert len(reachable) > 0


def test_config_from_full_dict_round_trips_config_dict_through_json():
    """`config_dict` is `_config_dict`'s same full dump -- `config_from_
    full_dict` is its inverse, not `Config.from_dict`'s override
    semantics (see that function's own docstring). Round-tripped through
    json.dumps/loads too, same as a real Supabase jsonb column would."""
    game_state = _small_game()
    data = json.loads(json.dumps(config_dict(game_state)))
    assert config_from_full_dict(data) == game_state.config


def test_config_from_full_dict_round_trips_fleet_and_production_by_player():
    """Same round-trip as the test above, but specifically exercising the
    per-player fleet/production overrides -- these nest ShipKind/PlayerId
    keys one level deeper than `counts`/`build_order` do, so they need
    their own JSON-safety handling in _config_dict, not just inherited
    coverage from the plain-shared-sequence case."""
    game_state = _small_game(
        fleet_by_player={"a": {"battleship": 4}, "b": {"destroyer": 10}},
        production_by_player={"a": {"build_order": ["battleship"]}, "b": {"build_order": ["destroyer"]}},
    )
    data = json.loads(json.dumps(config_dict(game_state)))
    assert config_from_full_dict(data) == game_state.config
    assert game_state.config.fleet.counts_by_player == {
        PLAYER_A: {ShipKind.BATTLESHIP: 4},
        PLAYER_B: {ShipKind.DESTROYER: 10},
    }


def test_config_from_full_dict_round_trips_training_mode_enabled():
    game_state = _small_game(training={"enabled": True})
    data = json.loads(json.dumps(config_dict(game_state)))
    assert config_from_full_dict(data) == game_state.config
    assert game_state.config.training.enabled is True


def test_game_state_from_initial_record_round_trips_through_json():
    game_state = _small_game()
    record = json.loads(json.dumps(initial_replay_record(game_state, seed=3)))
    rebuilt = game_state_from_initial_record(record)

    assert rebuilt.config == game_state.config
    assert rebuilt.board.width == game_state.board.width
    assert rebuilt.board.height == game_state.board.height
    assert set(rebuilt.board.tiles) == set(game_state.board.tiles)
    for coord, tile in game_state.board.tiles.items():
        rebuilt_tile = rebuilt.board.tiles[coord]
        assert rebuilt_tile.terrain == tile.terrain
        assert rebuilt_tile.is_port == tile.is_port
        assert rebuilt_tile.port_owner == tile.port_owner

    assert set(rebuilt.ships) == set(game_state.ships)
    for ship_id, ship in game_state.ships.items():
        rebuilt_ship = rebuilt.ships[ship_id]
        assert rebuilt_ship.kind == ship.kind
        assert rebuilt_ship.owner == ship.owner
        assert rebuilt_ship.position == ship.position
        assert rebuilt_ship.current_hp == ship.current_hp
        assert rebuilt_ship.surfaced == ship.surfaced
        assert rebuilt_ship.movement_remaining == ship.movement_remaining
        assert rebuilt_ship.display_number == ship.display_number

    assert rebuilt.next_ship_id == game_state.next_ship_id
    assert rebuilt.next_display_number == game_state.next_display_number
    assert rebuilt.current_player == game_state.current_player
    assert rebuilt.phase == game_state.phase
    assert rebuilt.turn_number == 1
    assert rebuilt.winner is None


def test_game_state_from_initial_record_result_is_actually_playable():
    """Not just structurally equal -- a real movement call must work on
    the reconstructed GameState, same proof test_game_state_from_dict_
    result_is_actually_playable makes for the Worker-handoff path."""
    game_state = _small_game()
    record = json.loads(json.dumps(initial_replay_record(game_state, seed=3)))
    rebuilt = game_state_from_initial_record(record)

    from tla.movement import reachable_hexes

    ship = next(iter(rebuilt.ships.values()))
    reachable = reachable_hexes(ship, rebuilt)
    assert len(reachable) > 0


def test_apply_remote_record_keeps_two_independent_game_states_in_lockstep():
    """The actual correctness claim real multiplayer rests on: a `half_
    turn` record carries no turn_number/phase/current_player/production
    result at all (see apply_remote_record's own docstring) -- two
    independently-running engines given the same ships/ports and then
    each calling TurnManager.end_movement_phase() themselves must land
    on identical state regardless, including whatever production just
    ran, purely because that call has no randomness in it anywhere. Also
    resolves a real battle, so battle_log/turn_stats -- what the other
    seat's toasts/after-action-report/sunk-crossbars actually read --
    sync correctly too, not just the ships/ports game state itself."""
    from tla.battle import resolve_round
    from tla.movement import move_ship, reachable_hexes
    from tla.turn_manager import TurnManager

    host = _small_game()
    record = json.loads(json.dumps(initial_replay_record(host, seed=5)))
    remote = game_state_from_initial_record(record)

    # The host's own client: a real move, exactly as a human dragging a
    # ship would trigger, then the half_turn record gets built *before*
    # end_movement_phase advances phase/current_player (see game.js's own
    # endMovementPhase, which this mirrors) -- then the call itself.
    ship = next(iter(host.ships.values()))
    destination = next(iter(reachable_hexes(ship, host)))
    move_ship(ship, destination, host)

    # A real battle round, same as a human dragging onto an enemy ship --
    # appends to battle_log/turn_stats, exactly what this test is for.
    attacker = next(s for s in host.ships.values() if s.owner == PLAYER_A)
    defender = next(s for s in host.ships.values() if s.owner == PLAYER_B)
    resolve_round(attacker, defender, host)

    half_turn = json.loads(json.dumps(half_turn_replay_record(host)))
    TurnManager(host).end_movement_phase()

    # The remote seat's own client: absorb that record, then make the
    # exact same real engine call the host's own client already did --
    # never told what it produced, if anything.
    apply_remote_record(remote, half_turn)
    TurnManager(remote).end_movement_phase()

    assert remote.turn_number == host.turn_number
    assert remote.phase == host.phase
    assert remote.current_player == host.current_player
    assert set(remote.ships) == set(host.ships)
    for ship_id, host_ship in host.ships.items():
        remote_ship = remote.ships[ship_id]
        assert remote_ship.kind == host_ship.kind
        assert remote_ship.owner == host_ship.owner
        assert remote_ship.position == host_ship.position
        assert remote_ship.current_hp == host_ship.current_hp
        assert remote_ship.movement_remaining == host_ship.movement_remaining
        assert remote_ship.display_number == host_ship.display_number
    assert remote.next_ship_id == host.next_ship_id
    assert remote.next_display_number == host.next_display_number
    for coord, tile in host.board.tiles.items():
        if tile.is_port:
            assert remote.board.tiles[coord].port_owner == tile.port_owner
            assert remote.board.tiles[coord].port_controller == tile.port_controller

    # turn_stats/battle_log/move_log were cleared by end_movement_phase's
    # own transition (half-turn lifecycle, see BattleLogEntry's own
    # docstring) on both `host` and `remote` by this point -- check the
    # pre-transition sync actually populated them (not just left them at
    # their fresh-GameState defaults) via a second, pre-transition remote
    # built straight from the same half_turn dict.
    remote2 = game_state_from_initial_record(record)
    apply_remote_record(remote2, half_turn)
    assert remote2.turn_stats[PLAYER_A].hp_dealt == half_turn["turn_stats"]["1"]["hp_dealt"] > 0
    assert remote2.turn_stats[PLAYER_B].hp_taken == half_turn["turn_stats"]["1"]["hp_dealt"]
    assert len(remote2.battle_log) == 1
    assert remote2.battle_log[0].attacker_id == attacker.id
    assert remote2.battle_log[0].defender_id == defender.id
    assert len(remote2.move_log) == len(half_turn["move_log"]) > 0


def test_apply_remote_record_syncs_a_human_players_production_choice():
    """A human player's own choose_production pick has no deterministic
    rotation for the other seat to derive the way an AI's
    auto_choose_production always would -- this is the one genuinely
    new piece of information Phase 4 has to transmit (points/next_index
    stay naturally in sync once current_choice does, since
    run_production itself is deterministic -- see apply_remote_record's
    own docstring)."""
    host = _small_game()
    record = json.loads(json.dumps(initial_replay_record(host, seed=9)))
    remote = game_state_from_initial_record(record)

    port = next(
        coord for coord, tile in host.board.tiles.items() if tile.is_port and tile.port_display_owner == PLAYER_A
    )
    choose_production(host, PLAYER_A, port, ShipKind.DESTROYER)

    half_turn = json.loads(json.dumps(half_turn_replay_record(host)))
    apply_remote_record(remote, half_turn)

    remote_production = remote.players[PLAYER_A].port_production[port]
    host_production = host.players[PLAYER_A].port_production[port]
    assert remote_production.current_choice == ShipKind.DESTROYER
    assert remote_production.points == host_production.points
    assert remote_production.next_index == host_production.next_index


def test_apply_remote_record_replaces_rather_than_merges_port_production():
    """A port recapture pops the previous controller's own dry-dock
    state outright (see tla.production.handle_port_capture) -- the
    remote seat must see a stale pick actually disappear once synced,
    not keep it merged in underneath whatever the host's own dump (here,
    empty) says."""
    host = _small_game()
    record = json.loads(json.dumps(initial_replay_record(host, seed=3)))
    remote = game_state_from_initial_record(record)

    port = next(
        coord for coord, tile in host.board.tiles.items() if tile.is_port and tile.port_display_owner == PLAYER_A
    )
    remote.players[PLAYER_A].port_production[port] = PortProduction(points=99, current_choice=ShipKind.BATTLESHIP)

    half_turn = json.loads(json.dumps(half_turn_replay_record(host)))  # host never touched this port
    apply_remote_record(remote, half_turn)

    assert port not in remote.players[PLAYER_A].port_production


def test_apply_remote_record_sets_winner_from_a_final_record():
    host = _small_game()
    host.winner = PLAYER_A
    record = json.loads(json.dumps(final_replay_record(host)))

    remote_record = json.loads(json.dumps(initial_replay_record(host, seed=1)))
    remote = game_state_from_initial_record(remote_record)
    assert remote.winner is None

    apply_remote_record(remote, record)
    assert remote.winner == PLAYER_A


def test_initial_replay_record_matches_the_desktop_shape():
    game_state = _small_game()
    assert initial_replay_record(game_state, seed=7) == initial_record(game_state, seed=7)


def test_half_turn_replay_record_matches_the_desktop_shape_and_reads_live_phase_player():
    game_state = _small_game()
    data = half_turn_replay_record(game_state)
    assert data == half_turn_record(game_state, phase=game_state.phase, player=game_state.current_player)
    assert data["player"] == game_state.current_player
    assert data["phase"] == game_state.phase.value
    # No AI-internal diagnostics -- opt-in even on the desktop, and the
    # web build has none to offer.
    assert data["task_forces"] == []
    assert data["posture"] == {}


def test_final_replay_record_matches_the_desktop_shape():
    game_state = _small_game()
    assert final_replay_record(game_state) == final_record(game_state)
