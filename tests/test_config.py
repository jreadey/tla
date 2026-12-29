import json

from tla.config import Config
from tla.ship import ShipKind
from tla.tile import PLAYER_A, PLAYER_B


def test_from_dict_matches_load_for_the_same_json(tmp_path):
    """Config.from_dict (for callers with no filesystem, e.g. a browser
    build handed a config object straight from JS) must apply the exact
    same overrides as Config.load(path) given the same JSON content."""
    data = {
        "map": {"width": 22, "height": 14, "seed": 7},
        "production": {"build_order": ["battleship", "patrol_boat"]},
        "fleet": {"carrier": 2},
        "player_kinds": {"b": "ai"},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))

    from_file = Config.load(path)
    from_dict = Config.from_dict(data)

    assert from_file == from_dict


def test_load_with_no_path_matches_default_config():
    assert Config.load(None) == Config()


def test_from_dict_with_empty_dict_matches_default_config():
    assert Config.from_dict({}) == Config()


def test_training_mode_defaults_off_and_can_be_enabled_via_override():
    assert Config().training.enabled is False
    assert Config.from_dict({"training": {"enabled": True}}).training.enabled is True


def test_from_dict_parses_fleet_and_production_by_player():
    data = {
        "fleet_by_player": {
            "a": {"battleship": 4},
            "b": {"destroyer": 10},
        },
        "production_by_player": {
            "a": {"build_order": ["battleship"]},
            "b": {"build_order": ["destroyer"]},
        },
    }

    config = Config.from_dict(data)

    assert config.fleet.counts_by_player == {
        PLAYER_A: {ShipKind.BATTLESHIP: 4},
        PLAYER_B: {ShipKind.DESTROYER: 10},
    }
    assert config.production.build_order_by_player == {
        PLAYER_A: [ShipKind.BATTLESHIP],
        PLAYER_B: [ShipKind.DESTROYER],
    }
    # A config with neither key set still gets None for both -- the
    # "no override, use the shared default" case -- not an empty dict.
    assert Config.from_dict({}).fleet.counts_by_player is None
    assert Config.from_dict({}).production.build_order_by_player is None
