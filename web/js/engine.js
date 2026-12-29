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

  // no-cache (revalidate, not no-store) since this is rebuilt often
  // during development (see web/build_engine.py) -- a plain fetch() can
  // otherwise silently serve a stale disk-cached copy even past a hard
  // reload, which has bitten real testing sessions more than once.
  const response = await fetch(zipUrl, { cache: "no-cache" });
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
    production: pyodide.pyimport("tla.production"),
    turnManagerModule: pyodide.pyimport("tla.turn_manager"),
    hexgrid: pyodide.pyimport("tla.hexgrid"),
    ship: pyodide.pyimport("tla.ship"),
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

// payload: the exact {board, ships, next_ship_id, next_display_number} shape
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
  const nextDisplayNumberPy = engine.pyodide.toPy(payload.next_display_number);
  const gameState = engine.bridge.game_state_from_dict(config, boardPy, shipsPy, nextIdPy, nextDisplayNumberPy);
  config.destroy();
  boardPy.destroy();
  shipsPy.destroy();
  nextIdPy.destroy();
  nextDisplayNumberPy.destroy();
  return finishNewGame(engine, gameState);
}

// record: a game's `initial` row payload, exactly as read back from
// Supabase (see web/js/spectate.js's fetchInitialRecord) -- used by a
// multiplayer-joining seat instead of newGame/newGameFromPayload, so it
// plays on the exact map/fleet/config the host generated rather than a
// second, possibly-different one of its own. Rebuilds via
// tla.web_bridge.game_state_from_initial_record, which also derives
// next_ship_id/next_display_number itself (neither is part of the
// record -- see that function's own docstring), so there's no separate
// payload for it here the way newGameFromPayload needs.
export function newGameFromInitialRecord(engine, record) {
  const recordPy = engine.pyodide.toPy(record);
  const gameState = engine.bridge.game_state_from_initial_record(recordPy);
  recordPy.destroy();
  return finishNewGame(engine, gameState);
}

// Absorbs a half_turn/final record describing a move the *other* seat's
// own client already resolved, into this live gameState, in place -- see
// tla.web_bridge.apply_remote_record's own docstring for why calling
// turnManager.end_movement_phase() right after this (for a half_turn
// record only -- a final one needs no further call) independently
// reproduces the mover's own phase/turn_number/production, with nothing
// about that result ever transmitted explicitly.
export function applyRemoteRecord(engine, gameState, record) {
  const recordPy = engine.pyodide.toPy(record);
  engine.bridge.apply_remote_record(gameState, recordPy);
  recordPy.destroy();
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

// Records the player's dry-dock pick for a port (see tla.production.
// choose_production) -- kindValue is a plain ShipKind string, e.g.
// "destroyer", matching SHIP_ABBREVIATIONS' keys and cfg.ship_stats'.
export function choosePortProduction(engine, gameState, player, q, r, kindValue) {
  const coord = engine.hexgrid.AxialCoord(q, r);
  const kind = engine.ship.ShipKind(kindValue);
  try {
    engine.production.choose_production(gameState, player, coord, kind);
  } finally {
    coord.destroy();
    kind.destroy();
  }
}

// AI/default path: cycles the shared build_order (or build_order_by_player)
// across every eligible port for `player` -- see tla.production.
// auto_choose_production.
export function autoChooseProduction(engine, gameState, player) {
  engine.production.auto_choose_production(gameState, player);
}
