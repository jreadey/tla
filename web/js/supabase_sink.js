// Fetch-based mirror of tla/supabase_sink.py -- pushes the same
// {game_id, seq, type, player_a_user_id, player_b_user_id, payload}
// shape to the same table, using the project's public anon key (safe to
// ship in plain JS -- see supabase_schema.sql, in the repo root, for
// why: the real security boundary is that table's Row Level Security
// policy, not key secrecy).
//
// player_a_user_id/player_b_user_id identify each *seat* for the whole
// game: AI_USER_ID for an AI-controlled seat, ANON_USER_ID otherwise --
// this build doesn't check for a logged-in Hugo-site session yet, so a
// human seat is always "anon" for now (see pseudoUserId, and
// tla/supabase_sink.py's own module docstring for the desktop side of
// this same tradeoff).
//
// Opt-in and isolated: only constructed when both a URL and an anon key
// are configured (see main.js) -- a page with neither never imports a
// network call from here at all. Network errors are swallowed (logged,
// not raised): a flaky connection must never interrupt a game in
// progress, since this is a mirror of the desktop's local replay log,
// not a requirement for play.

const DEFAULT_TABLE = "tla_events";

export const AI_USER_ID = "ai";
export const ANON_USER_ID = "anon";

// playerKind: a tla.config.Config.player_kinds value ("human" or "ai").
export function pseudoUserId(playerKind) {
  return playerKind === "ai" ? AI_USER_ID : ANON_USER_ID;
}

export class SupabaseSink {
  constructor(
    url,
    anonKey,
    {
      table = DEFAULT_TABLE,
      gameId = crypto.randomUUID(),
      playerAUserId = ANON_USER_ID,
      playerBUserId = ANON_USER_ID,
    } = {},
  ) {
    this.url = url.replace(/\/+$/, "");
    this.anonKey = anonKey;
    this.table = table;
    this.gameId = gameId;
    this.playerAUserId = playerAUserId;
    this.playerBUserId = playerBUserId;
    this._seq = 0;
  }

  write(record) {
    const seq = this._seq++;
    const body = JSON.stringify({
      game_id: this.gameId,
      seq,
      type: record.type ?? "unknown",
      player_a_user_id: this.playerAUserId,
      player_b_user_id: this.playerBUserId,
      payload: record,
    });
    fetch(`${this.url}/rest/v1/${this.table}`, {
      method: "POST",
      headers: {
        apikey: this.anonKey,
        Authorization: `Bearer ${this.anonKey}`,
        "Content-Type": "application/json",
        Prefer: "return=minimal",
      },
      body,
    }).catch((err) => console.warn(`failed to push a replay record to Supabase: ${err}`));
  }
}
