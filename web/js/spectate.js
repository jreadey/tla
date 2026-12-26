// Watch-only mode: renders a game being played in *another* browser tab,
// live, from its Supabase replay-sync stream -- no Pyodide/engine instance
// of its own. First slice toward real PvP (see the plan this came out of):
// proves the two pieces multiplayer actually needs -- fetching an
// in-progress game by id, and a push trigger for "the other side's move
// just landed" -- without yet tackling the harder "two authoritative
// engines, only one of them mine" input-ownership rework.
//
// Deliberately not using engine.js at all: every record already carries a
// full ships/ports snapshot (see tla/replay.py's half_turn_record), so
// there's nothing here that needs a live GameState to reconstruct or
// replay through -- plain JSON in, straight to render.js/hud.js's drawing
// functions, same shapes they already consume from a live engine snapshot.

import { createCamera, drawBoard, drawShips } from "./render.js";

const SUPABASE_JS_CDN_URL = "https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2/+esm";

// Exported for web/js/main.js's own multiplayer-join path (a joining
// seat needs the exact same record this does, to rebuild a real, live,
// playable GameState rather than this module's inert drawing-only view --
// see engine.js's newGameFromInitialRecord).
export async function fetchInitialRecord(url, anonKey, gameId) {
  const endpoint =
    `${url}/rest/v1/tla_events?game_id=eq.${gameId}&type=eq.initial&select=payload&order=seq.asc&limit=1`;
  const res = await fetch(endpoint, {
    headers: { apikey: anonKey, Authorization: `Bearer ${anonKey}` },
  });
  if (!res.ok) throw new Error(`Failed to fetch game ${gameId}: HTTP ${res.status}`);
  const rows = await res.json();
  if (rows.length === 0) throw new Error(`No game found with id ${gameId}`);
  return rows[0].payload;
}

// Realtime needs the full websocket/Phoenix-channel client -- not worth
// hand-rolling, so this is the one place the web build loads a second
// external dependency (alongside Pyodide). `onRecord` fires once per
// half_turn/final row, in the order Postgres committed them, including
// rows this same client itself just wrote (every subscriber hears every
// insert for the game_id, writer included) -- see web/js/game.js's own
// multiplayer sync, which relies on exactly that to tell "my own move,
// already applied locally" apart from "the other seat's, not yet
// applied" by checking the record's own player/owner fields, not by
// filtering here. Returns an unsubscribe function.
export async function subscribeToGameEvents(url, anonKey, gameId, onRecord) {
  const { createClient } = await import(SUPABASE_JS_CDN_URL);
  const client = createClient(url, anonKey);
  const channel = client
    .channel(`tla_events:${gameId}`)
    .on(
      "postgres_changes",
      { event: "INSERT", schema: "public", table: "tla_events", filter: `game_id=eq.${gameId}` },
      (change) => onRecord(change.new.payload),
    )
    .subscribe();
  return () => client.removeChannel(channel);
}

// `ports` shape differs between tla.replay's half_turn/final records
// ({coord: [q, r], display_owner, ...}) and what render.js's drawBoard
// expects ({q, r, display_owner}) -- that's an existing, pre-this-feature
// mismatch between tla.replay's serializer and tla.web_bridge's own (see
// turn_dict), not something to paper over by changing either -- adapted
// locally instead, right at this boundary.
function portsFromRecord(record) {
  return record.ports.map((p) => ({ q: p.coord[0], r: p.coord[1], display_owner: p.display_owner }));
}

// No half_turn/final record has landed yet -- every port's display owner
// is just whoever owns it at map-gen time.
function portsFromBoard(board) {
  return board.tiles
    .filter((t) => t.is_port)
    .map((t) => ({ q: t.coord[0], r: t.coord[1], display_owner: t.port_owner }));
}

const DEFAULT_PLAYER_LABELS = { 1: "Player A", 2: "Player B" };

// `playerNames`, when given (see main.js's own playerAName/playerBName
// URL params -- the same cosmetic, lobby-supplied handles game.js uses),
// replaces the generic labels here too, so a spectate link shows real
// names in its status-bar text the same way the players' own game does.
export async function startSpectating(canvas, statusEl, { url, anonKey, gameId, playerNames }) {
  const labels = playerNames ?? DEFAULT_PLAYER_LABELS;
  const ctx = canvas.getContext("2d");
  statusEl.textContent = `Loading game ${gameId}...`;

  const initial = await fetchInitialRecord(url, anonKey, gameId);
  const hexSize = initial.board.hex_pixel_size;
  const camera = createCamera(canvas, initial.board.tiles, hexSize);

  let ships = initial.ships;
  let ports = portsFromBoard(initial.board);

  function redraw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    drawBoard(ctx, camera, initial.board, ports, hexSize);
    drawShips(ctx, camera, ships, hexSize);
  }

  redraw();
  statusEl.textContent = `Spectating game ${gameId} -- waiting for a move...`;

  const unsubscribe = await subscribeToGameEvents(url, anonKey, gameId, (record) => {
    if (record.type === "half_turn" || record.type === "final") {
      ships = record.ships;
      ports = portsFromRecord(record);
      redraw();
    }
    if (record.type === "final") {
      const label = record.winner != null ? (labels[record.winner] ?? record.winner) : null;
      statusEl.textContent = label ? `${label} wins! (Turn ${record.turn_number})` : `Game over (Turn ${record.turn_number})`;
    } else if (record.type === "half_turn") {
      const label = labels[record.player] ?? record.player;
      statusEl.textContent = `Turn ${record.turn_number} -- after ${label}'s move`;
    }
  });

  window.addEventListener("beforeunload", unsubscribe, { once: true });
}
