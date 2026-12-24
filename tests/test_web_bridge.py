import json

from tla.config import Config
from tla.game_state import new_game
from tla.hexgrid import AxialCoord
from tla.ship import ShipKind
from tla.tile import PLAYER_A, PLAYER_B
from tla.replay import final_record, half_turn_record, initial_record
from tla.web_bridge import (
    board_dict,
    config_dict,
    final_replay_record,
    game_state_from_dict,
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
    assert set(ship) == {"id", "kind", "owner", "position", "hp", "surfaced", "movement_remaining"}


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
    assert isinstance(data["port_production"], dict)


def test_turn_dict_port_production_is_keyed_by_qr_string():
    game_state = _small_game()
    port_coord = next(c for c, t in game_state.board.tiles.items() if t.is_port)
    from tla.game_state import PortProduction

    game_state.players[game_state.current_player].port_production[port_coord] = PortProduction(
        next_index=2, points=3
    )
    data = turn_dict(game_state)
    json.dumps(data)
    key = f"{port_coord.q},{port_coord.r}"
    assert data["port_production"][key] == {"next_index": 2, "points": 3}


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


def test_game_state_from_dict_round_trips_new_game_payload():
    config = _small_config()
    direct = new_game(config, seed=1)
    payload = new_game_payload(config, seed=1)
    rebuilt = game_state_from_dict(config, payload["board"], payload["ships"], payload["next_ship_id"])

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

    assert rebuilt.next_ship_id == direct.next_ship_id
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
    game_state = game_state_from_dict(config, payload["board"], payload["ships"], payload["next_ship_id"])

    from tla.movement import reachable_hexes

    ship = next(iter(game_state.ships.values()))
    reachable = reachable_hexes(ship, game_state)
    assert len(reachable) > 0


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
