"""Pushes replay records (see tla.replay.initial_record/half_turn_record/
final_record) to a Supabase table over its REST API (PostgREST), using the
project's public anon key -- see this module's own docstring below for why
the anon key is fine for both the desktop app and the browser build, and
supabase_schema.sql (repo root) for the table + Row Level Security policy
this expects.

Why the anon key, not a privileged one: the browser build ships this same
key in plain JS to every visitor -- it is public the moment the page is
deployed, no matter how it's delivered. Using anything more privileged for
the desktop app would just be a second credential to manage for no real
security benefit, since the *data* here (hex positions, ship stats, turn
numbers) is the same whether it came from a trusted local process or an
anonymous browser tab. The actual security boundary is the table's RLS
policy (insert/select only, never update/delete), not key secrecy.

Every record also carries `player_a_user_id`/`player_b_user_id` -- see
`pseudo_user_id` below. Neither the desktop app nor the web build has a
real logged-in user to attach yet (the desktop has no login concept at
all; the web build doesn't check the Hugo site's own Supabase Auth
session), so a human seat is always "anon" for now -- a real user id can
replace that fallback later (once that auth wiring exists) without any
other change here or to the table.

Opt-in and isolated: only constructed when both --supabase-url and
--supabase-key are given on the command line (see main.py) -- a game
played without them never makes a network call from this module at all.
Network errors are swallowed (logged, not raised): a flaky connection or
an unreachable project must never interrupt a game in progress, since this
is a mirror of the local replay log, not a requirement for play.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
import uuid

DEFAULT_TABLE = "tla_events"
_TIMEOUT_SECONDS = 5

# Pseudo-ids for a seat with no real logged-in user to attach -- an
# AI-controlled seat always gets AI_USER_ID; a human seat gets
# ANON_USER_ID until real auth session detection exists (see this
# module's own docstring). Plain strings, not real auth.users rows, so
# the table's player_a_user_id/player_b_user_id columns are left
# unconstrained (no foreign key) rather than requiring a sentinel row to
# exist in auth.users -- see supabase_schema.sql.
AI_USER_ID = "ai"
ANON_USER_ID = "anon"


def pseudo_user_id(player_kind: str) -> str:
    """`player_kind` is a `Config.player_kinds` value ("human" or "ai")."""
    return AI_USER_ID if player_kind == "ai" else ANON_USER_ID


class SupabaseSink:
    """One instance per game -- `game_id` (a fresh UUID if not given)
    identifies every record this writes as belonging to the same game;
    `seq` orders them within it (see supabase_schema.sql's own
    `unique (game_id, seq)` constraint). `player_a_user_id`/
    `player_b_user_id` (see `pseudo_user_id`) are fixed for the sink's
    whole lifetime and included on every write."""

    def __init__(
        self,
        url: str,
        anon_key: str,
        *,
        player_a_user_id: str = ANON_USER_ID,
        player_b_user_id: str = ANON_USER_ID,
        table: str = DEFAULT_TABLE,
        game_id: str | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.anon_key = anon_key
        self.player_a_user_id = player_a_user_id
        self.player_b_user_id = player_b_user_id
        self.table = table
        self.game_id = game_id or str(uuid.uuid4())
        self._seq = 0

    def write(self, record: dict) -> None:
        body = json.dumps(
            {
                "game_id": self.game_id,
                "seq": self._seq,
                "type": record.get("type", "unknown"),
                "player_a_user_id": self.player_a_user_id,
                "player_b_user_id": self.player_b_user_id,
                "payload": record,
            }
        ).encode("utf-8")
        self._seq += 1
        request = urllib.request.Request(
            f"{self.url}/rest/v1/{self.table}",
            data=body,
            method="POST",
            headers={
                "apikey": self.anon_key,
                "Authorization": f"Bearer {self.anon_key}",
                "Content-Type": "application/json",
                # No row representation needed back -- cuts the response
                # size and avoids PostgREST's default "return the inserted
                # row" behavior, which this never reads.
                "Prefer": "return=minimal",
            },
        )
        try:
            urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS)
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            print(f"warning: failed to push a replay record to Supabase: {err}")
