import { bootEngine, newGameFromPayload } from "./engine.js";
import { startGame } from "./game.js";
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
// Resolves to the {board, ships, next_ship_id} payload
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

async function main() {
  resizeCanvasToWindow();
  window.addEventListener("resize", resizeCanvasToWindow);

  const seed = Math.floor(Math.random() * 1_000_000);
  console.log(`Map seed: ${seed}`);

  STATUS_EL.textContent = "Generating map...";
  // The worker's own Pyodide boot (it needs the engine loaded too, to
  // call new_game) runs independently of this thread's -- concurrently,
  // not blocking each other, rather than paying for Pyodide's startup
  // cost twice in sequence.
  const [engine, payload, { SUPABASE_URL, SUPABASE_ANON_KEY }] = await Promise.all([
    bootEngine(),
    generateMapInWorker(DEFAULT_CONFIG, seed),
    loadSupabaseConfig(),
  ]);

  const game = newGameFromPayload(engine, DEFAULT_CONFIG, payload);
  game.seed = seed;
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
  startGame(engine, CANVAS, STATUS_EL, game, supabaseSink);
}

main().catch((err) => {
  console.error(err);
  STATUS_EL.textContent = `Error: ${err.message}`;
});
