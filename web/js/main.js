import { bootEngine, newGameFromPayload, newGameFromInitialRecord } from "./engine.js";
import { startGame } from "./game.js";
import { startSpectating, startReplay, fetchInitialRecord } from "./spectate.js";
import { SupabaseSink, pseudoUserId } from "./supabase_sink.js";

const STATUS_EL = document.getElementById("status");
const CANVAS = document.getElementById("board");

// Small, fast-generating default -- this phase is about proving the
// input/combat/turn-advancement pipeline, not final map-size tuning (see
// configs/dev.json for the desktop app's own default).
const DEFAULT_CONFIG = {
  map: { width: 20, height: 12, noise_scale: 6.0 },
  ports: { ports_per_player: 2, min_port_spacing: 2 },
  player_kinds: { b: "ai" },
};

function resizeCanvasToWindow() {
  CANVAS.width = window.innerWidth;
  CANVAS.height = window.innerHeight;
}

// Runs map generation in a Web Worker (see map_worker.js) so its own
// retry loop -- sometimes several seconds -- doesn't freeze this tab.
// Resolves to the {board, ships, next_ship_id, next_display_number} payload
// tla.web_bridge.new_game_payload produces.
function generateMapInWorker(configData, seed) {
  return new Promise((resolve, reject) => {
    const worker = new Worker("./js/map_worker.js", { type: "module" });
    worker.onmessage = (event) => {
      worker.terminate();
      if (event.data.ok) resolve(event.data.payload);
      else reject(new Error(event.data.error));
    };
    worker.onerror = (event) => {
      worker.terminate();
      reject(event.error ?? new Error(event.message));
    };
    worker.postMessage({ configData, seed });
  });
}

// supabase_config.js is gitignored and per-deployment (see
// supabase_config.example.js) -- a checkout/deployment with no such file
// just disables Supabase sync rather than failing to load at all.
async function loadSupabaseConfig() {
  try {
    return await import("./supabase_config.js");
  } catch {
    return { SUPABASE_URL: "", SUPABASE_ANON_KEY: "" };
  }
}

// Both-human config for a real PvP game -- DEFAULT_CONFIG's own
// player_kinds defaults seat B to AI, right for solo play but wrong here.
const MULTIPLAYER_CONFIG = { ...DEFAULT_CONFIG, player_kinds: { a: "human", b: "human" } };

async function startSoloGame(supabaseConfig) {
  const { SUPABASE_URL, SUPABASE_ANON_KEY } = supabaseConfig;

  STATUS_EL.textContent = "Generating map...";
  // seed: null -- lets the Python side resolve one (tla.mapgen.
  // resolve_seed), preferring a precomputed, known-playable seed for
  // this exact map/port profile (tla.seed_pools) over a plain random
  // one when a pool exists -- skips generate_map's own retry search
  // entirely, which is most of why a fresh game can take a few seconds.
  // The worker's own Pyodide boot (it needs the engine loaded too, to
  // call new_game) runs independently of this thread's -- concurrently,
  // not blocking each other, rather than paying for Pyodide's startup
  // cost twice in sequence.
  const [engine, payload] = await Promise.all([bootEngine(), generateMapInWorker(DEFAULT_CONFIG, null)]);
  console.log(`Map seed: ${payload.seed}`);

  const game = newGameFromPayload(engine, DEFAULT_CONFIG, payload);
  game.seed = payload.seed;
  // DEFAULT_CONFIG.player_kinds only lists overrides (Config's own
  // default is "human" for a side it omits) -- same fallback Config.
  // from_dict's _apply_overrides applies on the Python side.
  const supabaseSink =
    SUPABASE_URL && SUPABASE_ANON_KEY
      ? new SupabaseSink(SUPABASE_URL, SUPABASE_ANON_KEY, {
          playerAUserId: pseudoUserId(DEFAULT_CONFIG.player_kinds?.a ?? "human"),
          playerBUserId: pseudoUserId(DEFAULT_CONFIG.player_kinds?.b ?? "human"),
        })
      : null;
  if (supabaseSink) {
    const shareUrl = `${location.origin}${location.pathname}?game=${supabaseSink.gameId}`;
    console.log(`Spectate this game live at: ${shareUrl}`);
  }
  startGame(engine, CANVAS, STATUS_EL, game, { supabaseSink });
}

// The hand-off contract a Hugo-site lobby uses to launch a real PvP game
// (see the design discussion this came out of -- lobby/matchmaking/
// identity all live there, not here): on challenge-accept, it constructs
// one URL per browser, both sharing the same `game` id and `playerA`/
// `playerB` real user ids, differing only in `seat` -- which one *this*
// browser controls. Whoever's seat is "a" generates the map and is the
// one other clients join against (arbitrary but has to be someone, since
// a map needs generating exactly once); seat "b" fetches that exact map/
// fleet/config instead of generating its own (see
// newGameFromInitialRecord) so both sides play the same game, not two
// different ones that happen to share an id. Both seats write to the
// same tla_events stream now (see game.js's own Realtime sync) -- each
// just applies the *other* seat's own moves instead of computing them.
//
// `playerNames` ({1, 2} -> display handle) is optional and purely
// cosmetic -- game.js falls back to "Player A"/"Player B" when it's
// missing (an older link, or a lobby that hasn't been updated to send
// it yet). The lobby already knows both handles from its own
// login/matchmaking, so this is just it passing that along, not a new
// lookup -- this repo still never queries Supabase for identity itself
// (see main()'s own playerAName/playerBName parsing).
async function startMultiplayerHost(gameId, playerAUserId, playerBUserId, playerNames, supabaseConfig) {
  const { SUPABASE_URL, SUPABASE_ANON_KEY } = supabaseConfig;
  STATUS_EL.textContent = "Generating map...";
  // seed: null -- see startSoloGame's own comment on why.
  const [engine, payload] = await Promise.all([bootEngine(), generateMapInWorker(MULTIPLAYER_CONFIG, null)]);

  const game = newGameFromPayload(engine, MULTIPLAYER_CONFIG, payload);
  game.seed = payload.seed;
  const supabaseSink = new SupabaseSink(SUPABASE_URL, SUPABASE_ANON_KEY, {
    gameId,
    playerAUserId,
    playerBUserId,
  });
  startGame(engine, CANVAS, STATUS_EL, game, { supabaseSink, mySeat: 1, playerNames });
}

// writeInitialRecord: false -- this seat didn't generate the game, it
// has no "initial" of its own to push; the host already pushed the one
// both sides share (see game.js's own startGame docstring).
async function startMultiplayerJoin(gameId, playerAUserId, playerBUserId, playerNames, supabaseConfig) {
  const { SUPABASE_URL, SUPABASE_ANON_KEY } = supabaseConfig;
  STATUS_EL.textContent = "Loading game...";
  const [engine, record] = await Promise.all([
    bootEngine(),
    fetchInitialRecord(SUPABASE_URL, SUPABASE_ANON_KEY, gameId),
  ]);

  const game = newGameFromInitialRecord(engine, record);
  game.seed = record.seed;
  const supabaseSink = new SupabaseSink(SUPABASE_URL, SUPABASE_ANON_KEY, {
    gameId,
    playerAUserId,
    playerBUserId,
  });
  startGame(engine, CANVAS, STATUS_EL, game, { supabaseSink, mySeat: 2, writeInitialRecord: false, playerNames });
}

async function main() {
  resizeCanvasToWindow();
  window.addEventListener("resize", resizeCanvasToWindow);

  const supabaseConfig = await loadSupabaseConfig();
  const { SUPABASE_URL, SUPABASE_ANON_KEY } = supabaseConfig;
  const params = new URLSearchParams(location.search);
  const gameId = params.get("game");
  const seat = params.get("seat");

  // Optional, cosmetic -- real display handles from the lobby (see
  // startMultiplayerHost's own comment on playerNames). `null` for
  // either one lets game.js/spectate.js fall back to "Player A"/"Player
  // B" rather than showing a half-populated labels object.
  const playerAName = params.get("playerAName");
  const playerBName = params.get("playerBName");
  const playerNames = playerAName && playerBName ? { 1: playerAName, 2: playerBName } : undefined;
  const isReplay = params.get("replay") === "1";

  if (gameId && isReplay) {
    // ?game=<id>&replay=1 -- step back and forth through a *finished*
    // game's full recorded history (see game.js's own "Review Game"
    // button, the only real source of this link) rather than either
    // starting a new game or live-spectating an in-progress one.
    if (!SUPABASE_URL || !SUPABASE_ANON_KEY) {
      throw new Error("Replay needs Supabase configured on this deployment (see supabase_config.js)");
    }
    await startReplay(CANVAS, STATUS_EL, { url: SUPABASE_URL, anonKey: SUPABASE_ANON_KEY, gameId, playerNames });
    return;
  }

  if (gameId && !seat) {
    // ?game=<id> alone -- watch an in-progress game from another tab,
    // live, via its Supabase replay-sync stream, instead of generating a
    // new one (see spectate.js).
    if (!SUPABASE_URL || !SUPABASE_ANON_KEY) {
      throw new Error("Spectating needs Supabase configured on this deployment (see supabase_config.js)");
    }
    await startSpectating(CANVAS, STATUS_EL, { url: SUPABASE_URL, anonKey: SUPABASE_ANON_KEY, gameId, playerNames });
    return;
  }

  if (gameId && seat) {
    // ?game=<id>&seat=a|b&playerA=<id>&playerB=<id>[&playerAName=<name>
    // &playerBName=<name>] -- the multiplayer hand-off contract, see
    // startMultiplayerHost/startMultiplayerJoin.
    if (!SUPABASE_URL || !SUPABASE_ANON_KEY) {
      throw new Error("Multiplayer needs Supabase configured on this deployment (see supabase_config.js)");
    }
    const playerAUserId = params.get("playerA");
    const playerBUserId = params.get("playerB");
    if (!playerAUserId || !playerBUserId) {
      throw new Error("Multiplayer needs playerA and playerB in the URL");
    }
    if (seat === "a") {
      await startMultiplayerHost(gameId, playerAUserId, playerBUserId, playerNames, supabaseConfig);
    } else if (seat === "b") {
      await startMultiplayerJoin(gameId, playerAUserId, playerBUserId, playerNames, supabaseConfig);
    } else {
      throw new Error(`seat must be "a" or "b", got ${JSON.stringify(seat)}`);
    }
    return;
  }

  await startSoloGame(supabaseConfig);
}

main().catch((err) => {
  console.error(err);
  STATUS_EL.textContent = `Error: ${err.message}`;
});
