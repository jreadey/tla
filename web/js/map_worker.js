// Web Worker: runs tla.game_state.new_game (its own retry loop is the
// slow part of starting a game, sometimes several seconds) off the main
// thread, so the page stays interactive while a map generates. Posts
// back the exact {board, ships, next_ship_id, next_display_number} shape
// tla.web_bridge.new_game_payload produces; the main thread rebuilds an
// equivalent live GameState from that JSON via
// engine.js's newGameFromPayload/tla.web_bridge.game_state_from_dict --
// not a live object handoff, since this worker's Pyodide instance is its
// own separate Python interpreter, unreachable from the main thread's.
//
// A module worker (see main.js's `new Worker(..., {type: "module"})`),
// so it can `import` engine.js directly rather than duplicating its
// boot sequence -- it just needs its own `loadPyodide` first, which the
// main thread gets for free from index.html's <script> tag but a worker
// has no <script> tags to run, so it's imported here from Pyodide's own
// ESM build instead and stashed on `self` under the same name
// engine.js's bootEngine already expects to find as a global.

import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.mjs";
self.loadPyodide = loadPyodide;

import { bootEngine } from "./engine.js";

// Relative to this worker script's own URL (/web/js/map_worker.js), not
// the page's -- a worker has no "document" to resolve against, unlike a
// normal module/script running in the window.
let enginePromise = null;

self.onmessage = async (event) => {
  const { configData, seed } = event.data;
  try {
    enginePromise ??= bootEngine({ zipUrl: "../dist/tla_engine.zip" });
    const engine = await enginePromise;
    const configDataPy = engine.pyodide.toPy(configData);
    const config = engine.config.Config.from_dict(configDataPy);
    configDataPy.destroy();
    const payloadPy = engine.bridge.new_game_payload(config, seed);
    config.destroy();
    const payload = payloadPy.toJs({ dict_converter: Object.fromEntries });
    payloadPy.destroy();
    self.postMessage({ ok: true, payload });
  } catch (err) {
    self.postMessage({ ok: false, error: err && err.message ? err.message : String(err) });
  }
};
