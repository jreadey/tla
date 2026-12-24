import json

from tla.config import Config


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
