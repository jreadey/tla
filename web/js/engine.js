// Boots Pyodide, loads the zipped tla engine (see web/build_engine.py),
// and exposes just enough to start a game, read back JSON-safe snapshots,
// and call straight into tla.movement/tla.battle/tla.turn_manager -- the
// same functions tla/rendering/game_view.py already calls on the desktop.
// No game-rule logic lives here, only wiring.

const PYODIDE_VERSION = "0.26.4";
const PYODIDE_CDN_BASE = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

export async function bootEngine({ zipUrl = "./dist/tla_engine.zip" } = {}) {
  if (typeof loadPyodide !== "function") {
    throw new Error("pyodide.js was not loaded before engine.js ran");
  }
  const pyodide = await loadPyodide({ indexURL: PYODIDE_CDN_BASE });
  await pyodide.loadPackage("numpy");

  const response = await fetch(zipUrl);
  if (!response.ok) {
    throw new Error(`failed to fetch ${zipUrl}: ${response.status}`);
  }
  const buffer = await response.arrayBuffer();
  pyodide.unpackArchive(buffer, "zip");

  return {
    pyodide,
    config: pyodide.pyimport("tla.config"),
    gameState: pyodide.pyimport("tla.game_state"),
    bridge: pyodide.pyimport("tla.web_bridge"),
    movement: pyodide.pyimport("tla.movement"),
    battle: pyodide.pyimport("tla.battle"),
    turnManagerModule: pyodide.pyimport("tla.turn_manager"),
    hexgrid: pyodide.pyimport("tla.hexgrid"),
    policyModule: pyodide.pyimport("tla.ai.policy"),
  };
}

function buildConfig(engine, configData) {
  const configDataPy = engine.pyodide.toPy(configData);
  const config = engine.config.Config.from_dict(configDataPy);
  configDataPy.destroy();
  return config;
}

function finishNewGame(engine, gameState) {
  const turnManager = engine.turnManagerModule.TurnManager(gameState);
  // One NaivePolicy instance covers whichever seat(s) end up AI-controlled
  // for the whole game -- it remembers each AI side's task forces and
  // enemy-fleet belief across turns, same requirement tla.rendering.
  // game_view's own GameView.ai_policy documents.
  const aiPolicy = engine.policyModule.NaivePolicy();
  return { gameState, turnManager, aiPolicy }; // PyProxies -- caller owns them for the life of the game.
}

// configData: a plain JS object with the same shape as a tla config JSON
// file (see tla/config.py's _apply_overrides) -- e.g. {map: {width: 40,
// height: 20}, player_kinds: {b: "ai"}}. Runs new_game (map generation
// included) synchronously on this thread -- fine for a quick map, but see
// newGameFromPayload for the Web-Worker-backed alternative that doesn't
// block the page while a slower one generates.
export function newGame(engine, configData, seed) {
  const config = buildConfig(engine, configData);
  const gameState = engine.gameState.new_game(config, seed);
  config.destroy();
  return finishNewGame(engine, gameState);
}

// payload: the exact {board, ships, next_ship_id} shape
// tla.web_bridge.new_game_payload produces -- typically handed over from
// a map-generation Web Worker (see web/js/map_worker.js), which ran that
// same call on its own thread so its own retry loop (map generation's
// slow part) doesn't freeze the page. Rebuilds an equivalent live
// GameState on *this* thread's own Pyodide instance via
// tla.web_bridge.game_state_from_dict, since a worker's Python objects
// aren't reachable from here directly -- each Pyodide instance is its
// own separate interpreter.
export function newGameFromPayload(engine, configData, payload) {
  const config = buildConfig(engine, configData);
  const boardPy = engine.pyodide.toPy(payload.board);
  const shipsPy = engine.pyodide.toPy(payload.ships);
  const nextIdPy = engine.pyodide.toPy(payload.next_ship_id);
  const gameState = engine.bridge.game_state_from_dict(config, boardPy, shipsPy, nextIdPy);
  config.destroy();
  boardPy.destroy();
  shipsPy.destroy();
  nextIdPy.destroy();
  return finishNewGame(engine, gameState);
}

// {player_kinds: {1: "human"|"ai", 2: ...}, ai: {turn_pacing_seconds, ...},
// ...} -- read once at game start, see tla/web_bridge.py's config_dict.
export function configSnapshot(engine, gameState) {
  return toPlainJs(engine.bridge.config_dict(gameState));
}

export function toPlainJs(proxy) {
  const value = proxy.toJs({ dict_converter: Object.fromEntries });
  proxy.destroy();
  return value;
}

// {board, ships, turn} as plain JSON-safe JS objects/arrays -- see
// tla/web_bridge.py for exactly what each contains.
export function snapshot(engine, gameState) {
  return {
    board: toPlainJs(engine.bridge.board_dict(gameState)),
    ships: toPlainJs(engine.bridge.ships_dict(gameState)),
    turn: toPlainJs(engine.bridge.turn_dict(gameState)),
  };
}

// A Python list[AxialCoord] built from plain [q, r] pairs -- tla.movement/
// tla.battle's path-taking functions compare/hash these against the real
// AxialCoord instances already on the board and on ships, so a bare
// Python list/tuple of numbers isn't a substitute (NamedTuple equality
// happens to work against a plain tuple, but not reliably enough to lean
// on -- this is the explicit, correct way). Caller must `.destroy()` the
// returned proxy once done with it.
export function buildPath(engine, pairs) {
  const coords = pairs.map(([q, r]) => engine.hexgrid.AxialCoord(q, r));
  const pyList = engine.pyodide.toPy(coords);
  coords.forEach((c) => c.destroy());
  return pyList;
}

// Live Ship PyProxy for a ship id, or null. Caller must `.destroy()` it
// once done.
export function shipById(gameState, shipId) {
  const ship = gameState.ships.get(shipId);
  return ship ?? null;
}

export function shipAt(engine, gameState, q, r) {
  const coord = engine.hexgrid.AxialCoord(q, r);
  const ship = gameState.ship_at(coord);
  coord.destroy();
  return ship ?? null;
}
