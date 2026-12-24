import json
import urllib.error
from unittest.mock import patch

from tla.supabase_sink import SupabaseSink, pseudo_user_id


def test_write_posts_the_record_wrapped_with_game_id_seq_and_player_ids():
    sink = SupabaseSink(
        "https://example.supabase.co",
        "anon-key-123",
        game_id="game-1",
        player_a_user_id="anon",
        player_b_user_id="ai",
    )
    with patch("tla.supabase_sink.urllib.request.urlopen") as mock_urlopen:
        sink.write({"type": "initial", "seed": 7})
        sink.write({"type": "half_turn", "turn_number": 1})

    assert mock_urlopen.call_count == 2
    first_request = mock_urlopen.call_args_list[0].args[0]
    assert first_request.full_url == "https://example.supabase.co/rest/v1/tla_events"
    assert first_request.get_header("Apikey") == "anon-key-123"
    assert first_request.get_header("Authorization") == "Bearer anon-key-123"
    body = json.loads(first_request.data)
    assert body == {
        "game_id": "game-1",
        "seq": 0,
        "type": "initial",
        "player_a_user_id": "anon",
        "player_b_user_id": "ai",
        "payload": {"type": "initial", "seed": 7},
    }

    second_body = json.loads(mock_urlopen.call_args_list[1].args[0].data)
    assert second_body["seq"] == 1
    assert second_body["type"] == "half_turn"
    # Fixed for the sink's whole lifetime, same on every write.
    assert second_body["player_a_user_id"] == "anon"
    assert second_body["player_b_user_id"] == "ai"


def test_player_ids_default_to_anon():
    sink = SupabaseSink("https://example.supabase.co", "key", game_id="g")
    with patch("tla.supabase_sink.urllib.request.urlopen") as mock_urlopen:
        sink.write({"type": "initial"})
    body = json.loads(mock_urlopen.call_args_list[0].args[0].data)
    assert body["player_a_user_id"] == "anon"
    assert body["player_b_user_id"] == "anon"


def test_pseudo_user_id():
    assert pseudo_user_id("ai") == "ai"
    assert pseudo_user_id("human") == "anon"


def test_url_trailing_slash_is_stripped():
    sink = SupabaseSink("https://example.supabase.co/", "key", game_id="g")
    with patch("tla.supabase_sink.urllib.request.urlopen") as mock_urlopen:
        sink.write({"type": "initial"})
    assert mock_urlopen.call_args_list[0].args[0].full_url == "https://example.supabase.co/rest/v1/tla_events"


def test_custom_table_name_is_used():
    sink = SupabaseSink("https://example.supabase.co", "key", table="custom_events", game_id="g")
    with patch("tla.supabase_sink.urllib.request.urlopen") as mock_urlopen:
        sink.write({"type": "initial"})
    assert mock_urlopen.call_args_list[0].args[0].full_url == "https://example.supabase.co/rest/v1/custom_events"


def test_missing_game_id_defaults_to_a_fresh_uuid():
    a = SupabaseSink("https://example.supabase.co", "key")
    b = SupabaseSink("https://example.supabase.co", "key")
    assert a.game_id != b.game_id
    assert len(a.game_id) == 36  # a UUID's string form


def test_network_errors_are_swallowed_not_raised():
    sink = SupabaseSink("https://example.supabase.co", "key", game_id="g")
    with patch("tla.supabase_sink.urllib.request.urlopen", side_effect=urllib.error.URLError("boom")):
        sink.write({"type": "initial"})  # must not raise
    assert sink._seq == 1  # still counted, even though the request failed
