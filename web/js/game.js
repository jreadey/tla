// Interactive game controller: owns the camera and all input handling,
// and calls straight into tla.movement/tla.battle/tla.turn_manager/
// tla.ai.policy via engine.js -- the same functions tla/rendering/
// game_view.py calls on the desktop for the equivalent action. No
// game-rule logic lives here, only orchestration of calls into the
// engine plus redrawing.
//
// Phase 3 was hex hit-testing/drag-to-move/pan/zoom/battle rounds/turn
// advancement. Phase 4 added the AI-turn pacing loop. Phase 5 added full
// HUD parity. Phase 6 (this pass) adds Web Audio sfx, fog of war, and the
// last bits of visual polish (explosions, sunk crossbars).

import { pixelToAxial, axialToPixel } from "./hexgrid.js";
import {
  createCamera,
  drawBoard,
  drawShips,
  drawHexHighlight,
  drawPathLine,
  drawSunkCrossbars,
  drawExplosions,
} from "./render.js";
import {
  PATH_HIGHLIGHT_COLOR,
  PATH_LINE_COLOR,
  ATTACK_HIGHLIGHT,
  SUNK_BG,
  SUNK_BORDER,
  SUB_CONTACT_BG,
  SUB_CONTACT_BORDER,
  ATTACK_BG,
  ATTACK_BORDER,
  SURRENDER_BG,
  SURRENDER_BORDER,
  TOAST_BG,
  TOAST_BORDER,
  EXPLOSION_SECONDS,
  EXPLOSION_POINTS,
  EXPLOSION_MIN_RADIUS_FRACTION,
  EXPLOSION_MAX_RADIUS_FRACTION,
  SUNK_MARK_FADE_PER_TURN,
  PLAYER_COLORS,
  REMOTE_WAIT_DIM_COLOR,
  rgb,
} from "./colors.js";
import {
  snapshot,
  configSnapshot,
  buildPath,
  shipAt,
  toPlainJs,
  applyRemoteRecord,
  choosePortProduction,
  autoChooseProduction,
} from "./engine.js";
import { subscribeToGameEvents } from "./spectate.js";
import {
  Scoreboard,
  StopwatchTimer,
  Toasts,
  portScreenPoints,
  drawMessageBox,
  drawHelpOverlay,
  drawIntroOverlay,
  drawShipDetailsOverlay,
  SHIP_DETAILS_VISIBLE_ROWS,
  SHIP_DETAILS_ROWS_PER_SCROLL_NOTCH,
  pointInPortPanel,
  pointInPortPanelClose,
  drawPortPanel,
  portPanelGeometry,
  drawHoverTooltip,
  TOOLTIP_PADDING,
  TOOLTIP_FONT,
  buttonBarIndexAt,
  drawButtonBar,
  drawVictoryBanner,
  DEFAULT_PLAYER_LABELS,
} from "./hud.js";
import { play as playSound } from "./sound.js";

const ZOOM_STEP = 1.1;

// Experiment (user's own call, playtesting in progress -- easy to flip
// back): whether a resize/orientation change re-fits the camera to
// exactly show the whole map (true), or leaves the current pan/zoom
// alone the way a plain window resize always used to (false). Manual
// wheel-zoom and left-drag-pan (see the mousedown handler's own "nothing
// grabbable here" fallback) are independent of this flag either way --
// pan is already a no-op once the whole map fits on its own, via
// camera.pan()'s own floor check, so the two compose correctly without
// this flag needing to know about them at all.
const SCALE_TO_WINDOW = true;

const SHIP_ABBREVIATIONS = {
  battleship: "BB",
  carrier: "CV",
  cruiser: "CA",
  destroyer: "DD",
  submarine: "SS",
  patrol_boat: "PB",
};

// Every buildable kind, in the order the end-of-movement production
// picker offers them -- mirrors desktop's PRODUCTION_PICKER_KINDS.
const PRODUCTION_PICKER_KINDS = Object.keys(SHIP_ABBREVIATIONS);

// `displayNumber` (see tla.ship.Ship.display_number / the ship dict's own
// "display_number" field) counts separately per (owner, kind) pair --
// Player A's battleships are 1, 3, 5... and Player B's are 2, 4, 6...,
// independently of every other kind -- not the ship's own globally-unique
// "id". Mirrors the desktop's own _label_for.
function shipLabel(kind, displayNumber) {
  return `${SHIP_ABBREVIATIONS[kind] ?? "??"}${displayNumber}`;
}

function findShipAt(ships, q, r) {
  return ships.find((s) => s.position[0] === q && s.position[1] === r) ?? null;
}

const SHIP_KIND_NAMES = {
  battleship: "Battleship",
  carrier: "Carrier",
  cruiser: "Cruiser",
  destroyer: "Destroyer",
  submarine: "Submarine",
  patrol_boat: "Patrol Boat",
};

// Same content/order as the desktop's own _draw_hover_tooltip.
function shipTooltipLines(ship, shipStatsCfg) {
  const stats = shipStatsCfg[ship.kind];
  const maxMovement =
    ship.kind === "submarine" && !ship.surfaced && stats.movement_submerged != null
      ? stats.movement_submerged
      : stats.movement;
  const lines = [
    `${SHIP_KIND_NAMES[ship.kind] ?? ship.kind} - ${shipLabel(ship.kind, ship.display_number)}`,
    `Movement: ${ship.movement_remaining}/${maxMovement}`,
    `HP: ${ship.hp}/${stats.hp}`,
    `Damage: ${stats.damage}`,
  ];
  lines.push(ship.kind === "submarine" ? (ship.surfaced ? "Surfaced" : "Submerged") : `ASW: ${stats.asw}`);
  return lines;
}

// Training mode only (cfg.training.enabled) -- a plain-language, one-
// paragraph explanation appended under the normal tooltip, wrapped to
// fit the widened box (see TRAINING_TOOLTIP_WIDTH/wrapTooltipText).
// Pulled from this ship's own live stats, not hardcoded numbers, so it
// stays accurate even under a custom ship_stats config.
const TRAINING_TOOLTIP_WIDTH = 260;
const NEUTRAL_TOOLTIP_BAR_COLOR = "rgb(150, 150, 150)";

function trainingShipExplanation(ship, shipStatsCfg, fowCfg) {
  const stats = shipStatsCfg[ship.kind];
  switch (ship.kind) {
    case "submarine": {
      const bbDamage = shipStatsCfg.battleship.damage;
      const punch = stats.damage === bbDamage ? "same as a battleship" : `${stats.damage} attack`;
      return (
        `Must surface or submerge at the start of its move, before it spends any movement -- moves ` +
        `${stats.movement} hexes surfaced, only ${stats.movement_submerged} submerged, but hidden from ` +
        `the enemy while submerged until it attacks or is attacked. A heavy hitter either way (${punch}), ` +
        "and especially dangerous submerged against a battleship or carrier -- their own ASW is too " +
        "weak to fight back at full strength."
      );
    }
    case "battleship":
      return (
        `Heavy hitter: ${stats.damage} attack and ${stats.hp} HP, but slow (moves ${stats.movement}) and ` +
        `costs ${stats.cost} production. Only ASW ${stats.asw}, so it's an easy target for a submerged submarine.`
      );
    case "carrier": {
      let text =
        `Boosts nearby friendly ships' attack in battle. ${stats.hp} HP, moves ${stats.movement}. Only ` +
        `ASW ${stats.asw}, so it's vulnerable to a submerged submarine -- best kept behind other ships ` +
        "that do the actual fighting.";
      if (fowCfg.enabled) {
        text +=
          " Spots enemy ships (other than a submerged submarine) from " +
          `${fowCfg.port_and_carrier_visibility_radius} hexes away, same as a friendly port.`;
      }
      return text;
    }
    case "cruiser":
      return (
        `A balanced all-rounder -- ${stats.damage} attack, ${stats.hp} HP, moves ${stats.movement}. ASW ` +
        `${stats.asw} makes it moderately effective against submerged submarines.`
      );
    case "destroyer": {
      const subHp = shipStatsCfg.submarine.hp;
      const subPunch =
        stats.asw >= subHp
          ? `can sink a submerged submarine in a single hit (ASW ${stats.asw})`
          : `is very effective against submarines (ASW ${stats.asw})`;
      return (
        `Not as fast or as heavy a hitter as a battleship or cruiser, but costs less (${stats.cost} ` +
        `production) and ${subPunch}.`
      );
    }
    case "patrol_boat":
      return (
        `Cheap (cost ${stats.cost}) and fast (moves ${stats.movement}), but very fragile (${stats.hp} HP). ` +
        "Good for scouting out the enemy fleet or a quick raid on an undefended port -- though a " +
        "submerged submarine stays hidden even from a scout until something fights it."
      );
    default:
      return "";
  }
}

// `owner` is the port's current display owner (null for a non-port tile);
// `viewer` is displayPlayer() -- mirrors the desktop's own
// _training_port_explanation, using `tile.port_owner` (static, from the
// board snapshot) vs. `owner` (the live, possibly-captured one) to tell
// an original port from a captured one.
function trainingPortExplanation(tile, owner, viewer) {
  const mine = owner === viewer;
  const captured = owner !== tile.port_owner;
  const buildRepair =
    "Ports let you repair a damaged ship or build a new one -- see the on-screen panel for what this one is building.";
  if (mine) {
    const origin = captured ? "You captured this port from the enemy." : "This is one of your original ports.";
    return (
      `${origin} ${buildRepair} If it's captured, you won't be able to build or repair ships here anymore ` +
      "-- and if the enemy ends up holding every port on the map for a full turn, you lose the game."
    );
  }
  const origin = captured ? "The enemy captured this port from you." : "This is one of the enemy's ports.";
  return (
    `${origin} Capture it to build and repair ships here yourself, and deny the enemy the same. Hold ` +
    "every port on the map for a full turn and you win the game instantly."
  );
}

// `visible`: whether this hex is within the display player's current fog-
// of-war vision (always true when fog of war is disabled) -- mirrors the
// desktop's own _visible_hexes check in _training_terrain_explanation.
function trainingTerrainExplanation(tile, { owner, viewer, visible } = {}) {
  if (tile.is_port) {
    return trainingPortExplanation(tile, owner, viewer);
  }
  if (tile.terrain === "land") {
    return "Land -- ships can't move onto or stop here.";
  }
  if (visible) {
    return (
      "Open sea -- ships can move, fight, and (submarines) submerge here. This hex is within sight of " +
      "a friendly port or carrier, so you'd spot any enemy ship here (unless it's a submerged submarine)."
    );
  }
  return (
    "Open sea -- ships can move, fight, and (submarines) submerge here. This hex is out of sight of " +
    "any friendly port or carrier, so an enemy ship could be sitting here without you knowing."
  );
}

// Splits `text` into lines that each fit within `maxLineWidth` at
// `font` -- neither drawHoverTooltip nor drawMessageBox wraps on their
// own (plain fillText), so a caller with a long training-mode string
// has to hand over already-short-enough lines itself.
function wrapText(ctx, text, maxLineWidth, font) {
  ctx.font = font;
  const words = text.split(" ");
  const lines = [];
  let current = "";
  for (const word of words) {
    const trial = current ? `${current} ${word}` : word;
    if (current && ctx.measureText(trial).width > maxLineWidth) {
      lines.push(current);
      current = word;
    } else {
      current = trial;
    }
  }
  if (current) lines.push(current);
  return lines;
}

// Tooltip-specific convenience: wraps at TOOLTIP_FONT, within a tooltip
// box of total width `boxWidth` (accounting for its own left/right
// padding).
function wrapTooltipText(ctx, text, boxWidth) {
  return wrapText(ctx, text, boxWidth - 2 * TOOLTIP_PADDING, TOOLTIP_FONT);
}

// Training-message modal convenience: wraps at drawMessageBox's own
// bold-16px line-0 font (slightly wider per character than its regular
// 13px -- conservative, so even a continuation line rendered at the
// smaller size never overflows), within a box of total width
// `boxWidth` (minus drawMessageBox's own left/right padding).
const TRAINING_MESSAGE_BOX_WIDTH = 600;
const TRAINING_MESSAGE_BOX_PADDING = 18;

function wrapTrainingMessage(ctx, text) {
  return wrapText(ctx, text, TRAINING_MESSAGE_BOX_WIDTH - 2 * TRAINING_MESSAGE_BOX_PADDING, "bold 16px sans-serif");
}

// Intro overlay (see introOpen below) -- training mode's welcome screen,
// one paragraph per entry so wrapText (which only wraps within a single
// paragraph, same as HELP_CONTROLS_LINES' own line-at-a-time approach on
// the desktop) can't run a line break straight into the next paragraph's
// first word. drawIntroOverlay (hud.js) inserts a blank line between
// wrapped paragraphs.
const INTRO_PANEL_WIDTH = 640;
const INTRO_PANEL_PADDING = 24;
const INTRO_PARAGRAPHS = [
  "Welcome to Task Force, the navy strategy game! Your goal is to maneuver your "
    + "fleet to either capture all the enemy ports (hexes with the red/green anchor "
    + "symbols) or sink all the other side's ships. Of course they'll be trying to do "
    + "the same to you, so the best strategy requires a careful combination of "
    + "defensive and offensive actions.",
  "There are six different ship types: Battleships, Carriers, Cruisers, Destroyers, "
    + "Submarines, and Patrol Boats. Each type has a unique set of capabilities -- "
    + "there's no one best type. In general a mixture of different types will work "
    + "better than say all destroyers or all battleships.",
  "Another important aspect of the game is that you don't always know where the "
    + "other side's ships are. You can only \"see\" hexes near the ports you control, "
    + "or next to your ships (4 hexes from a carrier, 1 hex for other ship types), so "
    + "assessing where the enemy's attack is likely to come from is important.",
  "Now it's time to weigh anchor and get to work. Info texts in the game and the "
    + "help screen will fill you in on any detailed information you may need. Good "
    + "hunting!",
];

function wrapIntroLines(ctx) {
  const maxWidth = INTRO_PANEL_WIDTH - 2 * INTRO_PANEL_PADDING;
  const lines = [];
  INTRO_PARAGRAPHS.forEach((paragraph, i) => {
    if (i > 0) lines.push("");
    lines.push(...wrapText(ctx, paragraph, maxWidth, "13px sans-serif"));
  });
  return lines;
}

// `game` is the already-built {gameState, turnManager, aiPolicy} (see
// engine.js's newGame/newGameFromPayload/newGameFromInitialRecord) --
// callers decide how the initial GameState gets built (synchronously on
// this thread, handed off from a map-generation Web Worker, or rebuilt
// from another seat's own initial record) before handing it here; this
// function only ever drives an existing one.
//
// `supabaseSink`, if given (see web/js/supabase_sink.js, only
// constructed by main.js when both a URL and an anon key are
// configured), gets the same {initial, half_turn, final} records the
// desktop's --supabase-url/--supabase-key path pushes -- built from the
// exact same tla.replay functions via tla.web_bridge's own wrappers, so
// there's one record shape regardless of which of the three writers
// (local JSONL, desktop->Supabase, web->Supabase) produced it.
//
// `mySeat` (1, 2, or null) is set only for a real multiplayer game (see
// main.js's startMultiplayerHost/startMultiplayerJoin) -- the PlayerId
// *this* browser actually controls. When set: normal input is blocked
// whenever it isn't this seat's own turn (mirrors the existing AI-turn
// block, same priority position in the input chain -- an overlay already
// up stays dismissible, same reasoning as the AI case), and a Realtime
// subscription absorbs the other seat's own half_turn/final records as
// they land (see tla.web_bridge.apply_remote_record's own docstring for
// why calling turnManager.end_movement_phase() right after absorbing one
// independently reproduces the mover's exact phase/turn_number/
// production with nothing about that result ever transmitted
// explicitly). `writeInitialRecord` is false only for the joining seat
// (seat "b"): it didn't generate this game, so it has no "initial" of
// its own to push -- the host already pushed the one both sides share.
//
// `playerNames` ({1: "...", 2: "..."}), when given, replaces the generic
// "Player A"/"Player B" labels everywhere they'd otherwise show (status
// bar, scoreboard header, turn report, victory banner) with real user
// handles -- the Hugo-site lobby's own job to supply (it already owns
// login/matchmaking/identity; see main.js's own playerAName/playerBName
// URL params), not something looked up from here. Defaults to the
// generic labels for solo-vs-AI play, where there's no second human
// handle to show.
export function startGame(
  engine,
  canvas,
  statusEl,
  game,
  { supabaseSink = null, mySeat = null, writeInitialRecord = true, playerNames = DEFAULT_PLAYER_LABELS } = {},
) {
  function playerLabel(playerId) {
    return playerNames[playerId] ?? DEFAULT_PLAYER_LABELS[playerId] ?? String(playerId);
  }

  const { gameState, turnManager, aiPolicy, seed } = game;
  let snap = snapshot(engine, gameState);
  const hexSize = snap.board.hex_pixel_size;
  const camera = createCamera(canvas, snap.board.tiles, hexSize);
  const portPts = () => portScreenPoints(camera, snap.board.tiles, hexSize);

  const cfg = configSnapshot(engine, gameState);
  const playerKinds = cfg.player_kinds; // {1: "human"|"ai", 2: ...} -- fixed for the whole game
  const humanPlayer = Object.keys(playerKinds).find((p) => playerKinds[p] === "human");
  const humanPlayerNum = humanPlayer != null ? Number(humanPlayer) : null;
  const aiPacingMs = cfg.ai.turn_pacing_seconds * 1000;
  const shipStatsCfg = cfg.ship_stats.stats; // {kind: {cost, hp, damage, asw}}
  const soundCfg = cfg.sound; // {enabled, volume}
  const combatCfg = cfg.combat; // {ac_bonus_radius, ac_bonus_amount}

  // The seat whose vision fog of war shows -- normally current_player, but
  // if exactly one seat is human, always that seat's (even during the
  // AI's own turn), so a human watching an AI-vs-human game never gets a
  // "free look" through the AI's eyes. Mirrors the desktop's own
  // _display_player. In a real multiplayer game (mySeat set) both seats
  // are "human" as far as playerKinds goes, so humanPlayerNum (whichever
  // one Object.keys().find() happens to hit first) would otherwise
  // always resolve to the same seat regardless of which one this browser
  // actually is -- mySeat takes priority for exactly that reason.
  function displayPlayer() {
    if (mySeat != null) return mySeat;
    return humanPlayerNum != null ? humanPlayerNum : snap.turn.current_player;
  }

  let drag = null; // {shipId, shipProxy, shipInfo, path: [[q,r], ...]}
  let panning = null; // {lastX, lastY}
  // A ship "selected" by tapping it without dragging anywhere (see
  // commitDrag's own no-op branch) -- by id, not position, so it still
  // resolves correctly if the ship later moves. Exists only so the
  // button bar's Submerge/Surface button has something to act on: unlike
  // a mouse hover, tapping that button is itself a second, separate tap
  // elsewhere on screen, by which point the ship is no longer "under the
  // cursor" the way T's own keyboard shortcut assumes. See
  // buttonBarSpec's own comment for the fallback-to-live-hover case.
  let selectedShipForToggle = null; // ship id | null
  let battle = null; // {attackerProxy, defenderProxy, attackerInfo, defenderInfo, awaitingDecision, lastRound}
  let lastMouse = null; // {x, y} in canvas pixels
  let aiTurnIter = null; // PyProxy generator, non-null while draining
  let aiIntervalId = null;

  const scoreboard = new Scoreboard();
  const timer = new StopwatchTimer();
  const toasts = new Toasts();
  let scoreboardDrag = null; // {offsetX, offsetY}
  let timerDrag = null;

  let helpOpen = false;
  let helpPage = 0;
  // Training mode's welcome screen (see drawIntroOverlay/anyBlockingOverlay)
  // -- shown once at the very start of a game with cfg.training.enabled,
  // dismissed by any key/tap/the bar's own Begin button, never reopened
  // after that (no toggle key, unlike helpOpen). Mirrors the desktop's
  // own intro_open.
  let introOpen = cfg.training.enabled;
  // Which player's scrollable ship-details modal is open, if any -- see
  // drawShipDetailsOverlay/scoreboard's own "Details" row. shipDetailsScroll
  // is a whole-row offset into that player's (sorted) ship list, not a
  // pixel offset -- reset to 0 every time a details panel is (re)opened.
  let shipDetailsOpen = null; // 1 | 2 | null
  let shipDetailsScroll = 0;
  let pendingSurrender = false;
  let sunkMessage = null; // string | null
  let pendingAttackHex = null; // [q, r] | null
  let pendingAttackMessage = null;
  let pendingTurnReport = null; // {turnNumber, stats: {1:{...},2:{...}}} | null
  let pendingSubContact = null; // {attackerInfo, defenderInfo} | null
  // Training-mode-only expanded notifications (e.g. "Enemy Battleship
  // sighted!...") -- a modal queue, consumed one at a time via
  // dismissTrainingMessage, same shape as pendingProductionPorts. Outside
  // training mode this never fills; the same event instead pushes a
  // plain, non-blocking Toast (see updateFogOfWar).
  let pendingTrainingMessages = []; // string[]
  // Ports still needing an end-of-movement production choice, for the
  // player who just finished moving -- [[q, r], ...], consumed one at a
  // time via resolveProductionPrompt. Mirrors desktop's own
  // pending_production_ports. Non-empty only for a human mover; an AI
  // mover's choices are all made automatically before this ever fills.
  let pendingProductionPorts = [];
  let selectedPort = null; // [q, r] | null

  let battleLogWatermark = 0;
  let attackToastedShipIds = new Set();
  let attackPausedShipIds = new Set();
  // Ports currently toasted for "ready but blocked" production (see
  // toastBlockedProduction) -- rebuilt fresh every call, so a port that
  // clears and later blocks again re-fires instead of staying silent
  // forever. Mirrors desktop's own _production_blocked_notified.
  let blockedProductionNotified = new Set(); // Set<"q,r">

  // Cumulative (whole-game) ships lost per side, for the scoreboard --
  // GameState.turn_stats resets every full turn, so it can't answer this;
  // tracked here the same way the desktop's own GameView._ships_lost is
  // (diffing which ship ids disappeared between one refresh and the next).
  let lastShipsById = new Map(snap.ships.map((s) => [s.id, s]));
  const shipsLostTotal = { 1: 0, 2: 0 };

  // True once the "final" Supabase record has been pushed -- checked
  // every refresh() once a winner exists, same as the desktop checking
  // every frame and relying on ReplayWriter.finalized to no-op after the
  // first (see GameView.on_draw's own comment on that).
  let finalRecordWritten = false;

  if (supabaseSink && writeInitialRecord) {
    supabaseSink.write(toPlainJs(engine.bridge.initial_replay_record(gameState, seed ?? null)));
  }

  // Only meaningful in a real multiplayer game (mySeat != null) -- true
  // whenever it's the *other* seat's turn, so this client has nothing
  // to do locally but wait.
  function isRemoteTurnActive() {
    // pendingTurnReport (handleRemoteHalfTurn's own deferred report, same
    // as a local mover's own endMovementPhase) must always stay
    // dismissible regardless of current_player -- current_player is
    // deliberately still the *other* seat's at this exact point (the
    // real transition is deferred until dismissal, see dismissTurnReport/
    // reallyEndMovementPhase), unlike aiTurnIter (whose own equivalent
    // check this mirrors), which is never simultaneously true alongside
    // pendingTurnReport in solo/AI play -- this one genuinely can be.
    if (pendingTurnReport || pendingSubContact || pendingTrainingMessages.length) return false;
    return mySeat != null && snap.turn.winner == null && snap.turn.current_player !== mySeat;
  }

  // Fog of war -- recomputed in refresh() (only when config.fow.enabled;
  // both stay null otherwise, same as the desktop's own no-op
  // short-circuit), not every animation frame, since visibility only
  // changes when game state actually does.
  let visibleHexKeys = null; // Set<"q,r"> | null
  let hiddenShipIds = null; // Set<id> | null
  const knownEnemyShipIds = new Set(); // for the "spotted!" toast, keyed by display player

  // Explosions: {q, r, radii, remaining} -- aged every animation frame
  // (real time, independent of the AI's own pacing) in frame() below.
  let explosions = [];
  // Sunk-hex crossbars: "q,r" -> {owners: Set<PlayerId>, opacity}, faded
  // and merged with this turn's new sinks once the after-action report is
  // dismissed (see dismissTurnReport) -- same timing as the desktop's own
  // SunkMark bookkeeping.
  const sunkMarks = new Map();
  // This turn's sunk hexes so far (both halves) -- "q,r" -> Set<owner>,
  // merged into sunkMarks and cleared at the report-dismiss boundary.
  const turnSunkHexes = new Map();

  function recordSunkHex(q, r, owner) {
    const key = `${q},${r}`;
    if (!turnSunkHexes.has(key)) turnSunkHexes.set(key, new Set());
    turnSunkHexes.get(key).add(owner);
  }

  function spawnExplosion(q, r) {
    const radii = Array.from(
      { length: EXPLOSION_POINTS },
      () => EXPLOSION_MIN_RADIUS_FRACTION + Math.random() * (EXPLOSION_MAX_RADIUS_FRACTION - EXPLOSION_MIN_RADIUS_FRACTION),
    );
    explosions.push({ q, r, radii, remaining: EXPLOSION_SECONDS });
  }

  // One "KIND# cur/max" line per `player`'s currently-live ship, in
  // ShipKind order (PRODUCTION_PICKER_KINDS) then by display_number --
  // same ordering as the help screen's own units page. `max` is read
  // live off shipStatsCfg (not a hardcoded copy), so it stays correct
  // under a --config override, same reasoning as the help screen's
  // table.
  function shipDetailsRows(player) {
    const kindOrder = Object.fromEntries(PRODUCTION_PICKER_KINDS.map((k, i) => [k, i]));
    const ships = snap.ships
      .filter((s) => s.owner === player)
      .slice()
      .sort((a, b) => kindOrder[a.kind] - kindOrder[b.kind] || a.display_number - b.display_number);
    return ships.map((s) => `${shipLabel(s.kind, s.display_number)} ${s.hp}/${shipStatsCfg[s.kind].hp}`);
  }

  // Moves shipDetailsScroll by `deltaRows`, clamped so the last row is
  // never scrolled past -- a no-op if shipDetailsOpen is null (e.g. a
  // stray wheel event).
  function scrollShipDetails(deltaRows) {
    if (shipDetailsOpen == null) return;
    const total = shipDetailsRows(shipDetailsOpen).length;
    const maxScroll = Math.max(0, total - SHIP_DETAILS_VISIBLE_ROWS);
    shipDetailsScroll = Math.min(Math.max(shipDetailsScroll + deltaRows, 0), maxScroll);
  }

  function anyBlockingOverlay() {
    return (
      introOpen ||
      helpOpen ||
      shipDetailsOpen != null ||
      pendingSurrender ||
      sunkMessage != null ||
      pendingAttackHex != null ||
      pendingTurnReport != null ||
      pendingSubContact != null ||
      pendingProductionPorts.length > 0 ||
      pendingTrainingMessages.length > 0 ||
      battle != null
    );
  }

  // Additionally pauses the AI-turn loop while an explosion is still
  // playing -- same as the desktop's own _advance_ai_turn, which outlasts
  // even an early-dismissed sunk overlay this way.
  function aiStepBlocked() {
    return anyBlockingOverlay() || explosions.length > 0;
  }

  function redraw() {
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    drawBoard(ctx, camera, snap.board, snap.turn.ports, hexSize, visibleHexKeys);
    if (drag) {
      for (const [q, r] of drag.path) {
        drawHexHighlight(ctx, camera, q, r, hexSize, PATH_HIGHLIGHT_COLOR);
      }
      drawPathLine(ctx, camera, drag.path, hexSize, PATH_LINE_COLOR);
    }
    if (pendingAttackHex) {
      drawHexHighlight(ctx, camera, pendingAttackHex[0], pendingAttackHex[1], hexSize, ATTACK_HIGHLIGHT);
    }
    drawSunkCrossbars(ctx, camera, sunkMarks, hexSize);
    drawShips(ctx, camera, snap.ships, hexSize, hiddenShipIds, snap.turn.current_player);
    drawExplosions(ctx, camera, explosions, hexSize);

    const shipCounts = { 1: 0, 2: 0 };
    const hpTotals = { 1: 0, 2: 0 };
    for (const s of snap.ships) {
      shipCounts[s.owner]++;
      hpTotals[s.owner] += s.hp;
    }
    scoreboard.draw(ctx, canvas, {
      shipCounts,
      lostCounts: shipsLostTotal,
      hpTotals,
      flagHovered: lastMouse != null && scoreboard.pointInFlag(canvas, lastMouse.x, lastMouse.y),
      toggleHovered: lastMouse != null && scoreboard.pointInToggle(canvas, lastMouse.x, lastMouse.y),
      detailsHoveredPlayer:
        lastMouse != null && scoreboard.pointInDetailsButton(canvas, 1, lastMouse.x, lastMouse.y)
          ? 1
          : lastMouse != null && scoreboard.pointInDetailsButton(canvas, 2, lastMouse.x, lastMouse.y)
            ? 2
            : null,
      labels: { 1: playerLabel(1), 2: playerLabel(2) },
    });
    timer.draw(ctx, canvas, portPts());
    toasts.draw(ctx, canvas, scoreboard.geometry(canvas).top + scoreboard.height() + 10);

    if (isRemoteTurnActive()) {
      ctx.fillStyle = REMOTE_WAIT_DIM_COLOR;
      ctx.fillRect(0, 0, canvas.width, canvas.height);
    }

    if (selectedPort && !pendingTurnReport) {
      const status = selectedPortStatus();
      if (status && status.controller != null) {
        const closeHovered = lastMouse != null && pointInPortPanelClose(canvas, lastMouse.x, lastMouse.y);
        const isOwn = status.controller === displayPlayer();
        drawPortPanel(ctx, canvas, status, isOwn, { closeHovered });
      }
    }

    if (sunkMessage) {
      drawMessageBox(ctx, canvas, [sunkMessage], { bg: SUNK_BG, border: SUNK_BORDER });
    } else if (pendingTrainingMessages.length) {
      drawMessageBox(
        ctx,
        canvas,
        [...wrapTrainingMessage(ctx, pendingTrainingMessages[0]), "Tap Continue below, or press any key"],
        { bg: TOAST_BG, border: TOAST_BORDER, width: TRAINING_MESSAGE_BOX_WIDTH },
      );
    } else if (pendingSubContact) {
      drawMessageBox(ctx, canvas, ["Submerged sub encountered!", "Tap Continue below, or press any key"], {
        bg: SUB_CONTACT_BG,
        border: SUB_CONTACT_BORDER,
      });
    } else if (pendingAttackMessage) {
      drawMessageBox(ctx, canvas, [pendingAttackMessage, "Tap Continue below, or press any key"], {
        bg: ATTACK_BG,
        border: ATTACK_BORDER,
      });
    } else if (pendingSurrender) {
      drawMessageBox(
        ctx,
        canvas,
        ["Surrender?", "Confirm/Cancel below, or [Y]/any other key"],
        { bg: SURRENDER_BG, border: SURRENDER_BORDER },
      );
    } else if (pendingProductionPorts.length) {
      drawMessageBox(ctx, canvas, [`Choose production at ${pendingProductionPortLabel()}`, "Tap a ship below, or Skip"], {
        bg: SUNK_BG,
        border: SUNK_BORDER,
      });
    } else if (pendingTurnReport) {
      drawTurnReport(ctx);
    } else if (battle && battle.awaitingDecision) {
      const r = battle.lastRound;
      drawMessageBox(
        ctx,
        canvas,
        [
          `${shipLabel(battle.attackerInfo.kind, battle.attackerInfo.display_number)} vs ${shipLabel(battle.defenderInfo.kind, battle.defenderInfo.display_number)}`,
          `Round dealt ${r.damage_to_defender}, took ${r.damage_to_attacker}`,
          "Stay/Retreat below, or [Enter]/[Esc]",
        ],
        { bg: ATTACK_BG, border: ATTACK_BORDER },
      );
    } else if (lastMouse) {
      const { ship, tile } = hoverTarget();
      if (ship) {
        const lines = shipTooltipLines(ship, shipStatsCfg);
        if (cfg.training.enabled) {
          lines.push(
            "",
            ...wrapTooltipText(ctx, trainingShipExplanation(ship, shipStatsCfg, cfg.fow), TRAINING_TOOLTIP_WIDTH),
          );
        }
        drawHoverTooltip(
          ctx,
          canvas,
          lastMouse.x,
          lastMouse.y,
          lines,
          rgb(PLAYER_COLORS[ship.owner]),
          cfg.training.enabled ? { width: TRAINING_TOOLTIP_WIDTH } : undefined,
        );
      } else if (tile) {
        const portEntry = tile.is_port ? snap.turn.ports.find((p) => p.q === tile.coord[0] && p.r === tile.coord[1]) : null;
        const owner = tile.is_port ? (portEntry ? portEntry.display_owner : tile.port_owner) : null;
        const barColor = owner != null ? rgb(PLAYER_COLORS[owner]) : NEUTRAL_TOOLTIP_BAR_COLOR;
        const lines = [tile.is_port ? tile.port_name || "Port" : tile.terrain === "land" ? "Land" : "Sea"];
        if (cfg.training.enabled) {
          const visible = visibleHexKeys === null || visibleHexKeys.has(`${tile.coord[0]},${tile.coord[1]}`);
          const explanation = trainingTerrainExplanation(tile, { owner, viewer: displayPlayer(), visible });
          lines.push("", ...wrapTooltipText(ctx, explanation, TRAINING_TOOLTIP_WIDTH));
        }
        drawHoverTooltip(
          ctx,
          canvas,
          lastMouse.x,
          lastMouse.y,
          lines,
          barColor,
          cfg.training.enabled ? { width: TRAINING_TOOLTIP_WIDTH } : undefined,
        );
      }
    }

    if (snap.turn.winner != null) {
      drawVictoryBanner(ctx, canvas, playerLabel(snap.turn.winner), rgb(PLAYER_COLORS[snap.turn.winner]));
    }

    if (helpOpen) {
      drawHelpOverlay(ctx, canvas, helpPage, shipStatsCfg, combatCfg);
    }
    if (shipDetailsOpen != null) {
      drawShipDetailsOverlay(ctx, canvas, {
        player: shipDetailsOpen,
        playerLabel: playerLabel(shipDetailsOpen),
        rows: shipDetailsRows(shipDetailsOpen),
        scroll: shipDetailsScroll,
      });
    }
    if (introOpen) {
      drawIntroOverlay(ctx, canvas, wrapIntroLines(ctx));
    }

    const barButtons = buttonBarSpec();
    if (barButtons.length) {
      const bottomOffset = buttonBarBottomOffset();
      const hoveredIndex = lastMouse ? buttonBarIndexAt(canvas, barButtons, bottomOffset, lastMouse.x, lastMouse.y) : -1;
      drawButtonBar(ctx, canvas, barButtons, { bottomOffset, hoveredIndex });
    }
  }

  function pendingProductionPortLabel() {
    const [q, r] = pendingProductionPorts[0];
    const tile = snap.board.tiles.find((t) => t.coord[0] === q && t.coord[1] === r);
    return tile && tile.port_name ? tile.port_name : `port (${q}, ${r})`;
  }

  function drawTurnReport(ctx) {
    const lines = [`Turn ${pendingTurnReport.turnNumber} Report`];
    for (const player of [1, 2]) {
      const stats = pendingTurnReport.stats[player] ?? { hp_dealt: 0, hp_taken: 0, ships_lost: [] };
      const label = playerLabel(player);
      lines.push(`${label}: dealt ${stats.hp_dealt} HP, took ${stats.hp_taken} HP`);
      lines.push(
        stats.ships_lost.length
          ? `  Lost: ${stats.ships_lost.map((k) => SHIP_KIND_NAMES[k] ?? k).join(", ")}`
          : "  (no ships lost)",
      );
    }
    lines.push("Tap Continue below, or press any key");
    drawMessageBox(ctx, canvas, lines, { bg: SUNK_BG, border: SUNK_BORDER, width: 480 });
  }

  function updateStatus() {
    if (snap.turn.winner != null) {
      const label = playerLabel(snap.turn.winner);
      statusEl.textContent = `${label} wins! (Turn ${snap.turn.turn_number})`;
      return;
    }
    const label = playerLabel(snap.turn.current_player);
    let text = `Turn ${snap.turn.turn_number} -- ${label}'s move`;
    if (aiTurnIter) {
      text = `Turn ${snap.turn.turn_number} -- ${label} (AI) is thinking...`;
    } else if (isRemoteTurnActive()) {
      text = `Turn ${snap.turn.turn_number} -- waiting for ${label}'s move...`;
    } else if (pendingProductionPorts.length) {
      text = `Turn ${snap.turn.turn_number} -- ${label}, choose production at ${pendingProductionPortLabel()}`;
    }
    statusEl.textContent = text;
  }

  function refresh() {
    snap = snapshot(engine, gameState);
    const current = new Map(snap.ships.map((s) => [s.id, s]));
    for (const [id, ship] of lastShipsById) {
      if (!current.has(id)) shipsLostTotal[ship.owner]++;
    }
    lastShipsById = current;
    if (supabaseSink && snap.turn.winner != null && !finalRecordWritten) {
      finalRecordWritten = true;
      supabaseSink.write(toPlainJs(engine.bridge.final_replay_record(gameState)));
    }
    updateFogOfWar();
    redraw();
    updateStatus();
  }

  // A no-op entirely if config.fow.enabled is False, same as the
  // desktop's own short-circuit -- visibleHexKeys/hiddenShipIds both stay
  // null, and drawBoard/drawShips treat null as "show everything".
  function updateFogOfWar() {
    if (!cfg.fow.enabled) {
      visibleHexKeys = null;
      hiddenShipIds = null;
      return;
    }
    const player = displayPlayer();
    visibleHexKeys = new Set(
      toPlainJs(engine.bridge.visible_hexes_dict(gameState, player)).map(([q, r]) => `${q},${r}`),
    );
    hiddenShipIds = new Set(toPlainJs(engine.bridge.hidden_ship_ids_dict(gameState, player)));
    // Combat always reveals a submerged sub -- a rendering-only exception
    // layered on top of tla.fow's own rule (see hidden_ship_ids_dict's
    // docstring), same as the desktop's own _is_ship_visible.
    for (const info of [battle?.attackerInfo, battle?.defenderInfo, pendingSubContact?.attackerInfo, pendingSubContact?.defenderInfo]) {
      if (info) hiddenShipIds.delete(info.id);
    }
    // "Spotted!" -- once per enemy ship id the first time it's actually
    // visible (not fog-hidden) to the display player. A plain, non-
    // blocking Toast normally; in training mode, an expanded modal
    // message instead, queued so several ships spotted in the same tick
    // (e.g. an AI's own move revealing more than one) each get their own
    // turn to be read rather than overwriting one another.
    for (const ship of snap.ships) {
      if (ship.owner === player || hiddenShipIds.has(ship.id) || knownEnemyShipIds.has(ship.id)) continue;
      knownEnemyShipIds.add(ship.id);
      if (cfg.training.enabled) {
        const kindName = SHIP_KIND_NAMES[ship.kind] ?? ship.kind;
        pendingTrainingMessages.push(
          `Enemy ${kindName} sighted! Hold the mouse over it (or tap it) to see its hit points and other stats.`,
        );
      } else {
        toasts.push(`${shipLabel(ship.kind, ship.display_number)} spotted!`);
      }
    }
  }

  function screenToHex(sx, sy) {
    const [wx, wy] = camera.screenToWorld(sx, sy);
    return pixelToAxial(wx, wy, hexSize);
  }

  // The ship or port currently under the cursor, for the hover tooltip --
  // recomputed from the latest `snap`/`lastMouse` at draw time (not
  // cached on mousemove) so it stays current even while state changes
  // under a stationary cursor (an AI turn progressing, a repair landing,
  // etc.), same as the desktop's _hovered_ship holding the live Ship
  // object rather than a snapshot. A fog-of-war-hidden enemy ship never
  // hovers (no tooltip, no "T" toggle target) -- mirrors _update_hover.
  function hoverTarget() {
    if (!lastMouse) return { ship: null, tile: null };
    const [q, r] = screenToHex(lastMouse.x, lastMouse.y);
    let ship = findShipAt(snap.ships, q, r);
    if (ship && hiddenShipIds && hiddenShipIds.has(ship.id)) ship = null;
    if (ship) return { ship, tile: null };
    const tile = snap.board.tiles.find((t) => t.coord[0] === q && t.coord[1] === r);
    if (!tile) return { ship: null, tile: null };
    // Outside training mode, only a port is worth a tooltip (plain land/
    // sea needs no explanation to someone who already knows the rules).
    // In training mode, any hex does.
    return { ship: null, tile: tile.is_port || cfg.training.enabled ? tile : null };
  }

  // `self.selected_port`'s current dry-dock contents, for *any* port
  // (friendly or enemy -- see tla.production.port_status's own
  // docstring on why that's not a visibility violation). `null` if no
  // port is selected or the tile isn't actually a port.
  function selectedPortStatus() {
    if (!selectedPort) return null;
    const key = `${selectedPort[0]},${selectedPort[1]}`;
    return snap.turn.port_status[key] ?? null;
  }

  // The bottom button bar's current content -- a touch-only device has no
  // keyboard at all, so every keyboard-only action (T/Enter/Q/H) needs an
  // on-screen equivalent, and two decisions (battle Stay-or-Retreat,
  // surrender Confirm/Cancel) had NO tap equivalent whatsoever before this
  // (a plain tap could only ever cancel a surrender confirm, never
  // confirm it; a battle awaiting a round decision ignored taps
  // entirely). Mirrors the keydown handler's own branch order exactly
  // (helpOpen > pendingSurrender > sunk/attack/production-prompt/
  // turn-report/sub-contact > battle > drag > winner/AI-turn/remote-turn
  // > normal play), so the
  // bar never offers an action the corresponding key itself wouldn't
  // currently accept. Returns [] to hide the bar entirely (AI/remote
  // turn in progress, or the game already has a winner) -- empty-handed
  // waiting has nothing a button would do.
  function buttonBarSpec() {
    if (snap.turn.winner != null) {
      // Only offered when this game was actually being recorded to
      // Supabase (see spectate.js's own startReplay) -- finalRecordWritten
      // additionally means the game-over record itself has at least been
      // sent, not just that a sink exists, so the replay this opens
      // always has the whole game to show.
      if (supabaseSink && finalRecordWritten) {
        return [
          {
            label: "Review Game",
            onPress: () => {
              location.href = `${location.origin}${location.pathname}?game=${supabaseSink.gameId}&replay=1`;
            },
          },
        ];
      }
      return [];
    }
    if (introOpen) {
      return [{ label: "Begin", onPress: () => { introOpen = false; redraw(); } }];
    }
    if (helpOpen) {
      return [
        { label: helpPage === 0 ? "Units ›" : "‹ Controls", onPress: () => { helpPage = 1 - helpPage; redraw(); } },
        { label: "Close", onPress: () => { helpOpen = false; redraw(); } },
      ];
    }
    if (shipDetailsOpen != null) {
      return [
        { label: "▲ Scroll", onPress: () => { scrollShipDetails(-SHIP_DETAILS_ROWS_PER_SCROLL_NOTCH); redraw(); } },
        { label: "▼ Scroll", onPress: () => { scrollShipDetails(SHIP_DETAILS_ROWS_PER_SCROLL_NOTCH); redraw(); } },
        { label: "Close", onPress: () => { shipDetailsOpen = null; redraw(); } },
      ];
    }
    if (pendingSurrender) {
      return [
        { label: "Confirm Surrender", onPress: confirmSurrender },
        { label: "Cancel", onPress: () => { pendingSurrender = false; redraw(); } },
      ];
    }
    if (sunkMessage != null) {
      return [{ label: "Continue", onPress: () => { sunkMessage = null; redraw(); } }];
    }
    if (pendingAttackHex != null) {
      return [{ label: "Continue", onPress: () => { pendingAttackHex = null; pendingAttackMessage = null; redraw(); } }];
    }
    if (pendingTrainingMessages.length) {
      return [{ label: "Continue", onPress: dismissTrainingMessage }];
    }
    if (pendingProductionPorts.length) {
      return [
        ...PRODUCTION_PICKER_KINDS.map((kind) => ({
          label: `${SHIP_ABBREVIATIONS[kind]} ${shipStatsCfg[kind].cost}`,
          onPress: () => resolveProductionPrompt(kind),
        })),
        { label: "Skip", onPress: () => resolveProductionPrompt(null) },
      ];
    }
    if (pendingTurnReport) {
      return [{ label: "Continue", onPress: dismissTurnReport }];
    }
    // Checked before the `battle` block below even though a sub contact
    // is itself raised *from* startBattle() (battle is already non-null,
    // awaitingDecision: false, the whole time this is up) -- otherwise
    // that block's own "mid-resolve, nothing to press yet" branch would
    // swallow this entirely, hiding the Continue button this message box
    // itself claims exists. See the keydown handler's identical ordering
    // fix, and isRemoteTurnActive's own note on why this (like
    // pendingTurnReport) must stay dismissible regardless of whose turn
    // it technically is.
    if (pendingSubContact) {
      return [{ label: "Continue", onPress: dismissSubContact }];
    }
    if (battle) {
      if (!battle.awaitingDecision) return []; // mid-resolve, nothing to press yet
      return [
        { label: "Stay and Fight", onPress: () => { battle.awaitingDecision = false; resolveBattleRound(); } },
        { label: "Retreat", onPress: concludeBattleByRetreat },
      ];
    }
    if (drag) {
      return [{ label: "Cancel Move", onPress: () => { cancelDrag(); redraw(); } }];
    }
    if (aiTurnIter || isRemoteTurnActive()) return [];
    // Prefers the sticky tap-selection (see selectedShipForToggle) over
    // live mouse hover -- reaching for this button is itself a second,
    // separate click/tap elsewhere on screen, so by the time it's
    // pressed the mouse (or the touch that's now gone) is no longer
    // "over" the ship the way T's own keyboard shortcut assumes live
    // hover for. Live hover is still checked as a fallback purely for a
    // desktop mouse user who hasn't tapped-to-select anything yet but is
    // currently hovering a submarine -- harmless, since a real touch tap
    // always sets selectedShipForToggle and never leaves a stale hover
    // behind the way a mouse can.
    const selected = selectedShipForToggle != null ? snap.ships.find((s) => s.id === selectedShipForToggle) : null;
    const hovered = selected ?? hoverTarget().ship;
    const canToggleSub = hovered && hovered.owner === snap.turn.current_player && hovered.kind === "submarine";
    return [
      {
        label: canToggleSub ? (hovered.surfaced ? "Submerge" : "Surface") : "Submerge/Surface",
        onPress: canToggleSub ? () => toggleSubmarineAt(hovered.position[0], hovered.position[1]) : () => {},
        disabled: !canToggleSub,
      },
      { label: "End Move", onPress: endMovementPhase },
      { label: "Surrender", onPress: maybeOpenSurrenderConfirm },
      { label: "Help", onPress: () => { helpOpen = true; redraw(); } },
    ];
  }

  // Clears the port panel docked at the bottom of the screen instead of
  // overlapping it -- both the button bar and the port panel gravitate
  // to that same spot. Shared by redraw() (drawing) and the pointerdown
  // handler (hit-testing), so they can never disagree about where the
  // bar actually is.
  function buttonBarBottomOffset() {
    const status = selectedPort && !pendingTurnReport ? selectedPortStatus() : null;
    return status && status.controller != null ? portPanelGeometry(canvas).height + 10 : 0;
  }

  function cancelDrag() {
    if (!drag) return;
    drag.shipProxy.destroy();
    drag = null;
  }

  function tryExtendDrag(newHex) {
    const path = drag.path;
    const last = path[path.length - 1];
    if (last[0] === newHex[0] && last[1] === newHex[1]) return;
    if (path.length >= 2) {
      const prev = path[path.length - 2];
      if (prev[0] === newHex[0] && prev[1] === newHex[1]) {
        path.pop();
        redraw();
        return;
      }
    }
    const trial = [...path, newHex];
    const pyPath = buildPath(engine, trial);
    try {
      engine.movement.validate_path.callKwargs(drag.shipProxy, pyPath, gameState, {
        allow_passthrough_final: true,
      });
      drag.path = trial;
    } catch (err) {
      // Illegal extension (blocked/out of range/etc.) -- just ignore it,
      // same as the desktop app's drag preview.
    } finally {
      pyPath.destroy();
    }
    redraw();
  }

  function commitDrag() {
    const path = drag.path;
    if (path.length < 2) {
      selectedShipForToggle = drag.shipInfo.id;
      cancelDrag();
      redraw();
      return;
    }
    const [dq, dr] = path[path.length - 1];
    const occupant = findShipAt(snap.ships, dq, dr);
    const pyPath = buildPath(engine, path);
    const shipProxy = drag.shipProxy;
    const shipInfo = drag.shipInfo;
    drag = null;
    try {
      if (occupant) {
        const defenderProxy = engine.movement.begin_engagement(shipProxy, pyPath, gameState);
        startBattle(shipProxy, defenderProxy, shipInfo, occupant);
      } else {
        engine.movement.move_ship_along_path(shipProxy, pyPath, gameState);
        shipProxy.destroy();
        refresh();
      }
    } catch (err) {
      console.error("move failed", err);
      shipProxy.destroy();
      refresh();
    } finally {
      pyPath.destroy();
    }
  }

  function startBattle(attackerProxy, defenderProxy, attackerInfo, defenderInfo) {
    battle = { attackerProxy, defenderProxy, attackerInfo, defenderInfo, awaitingDecision: false, lastRound: null };
    if (defenderInfo.kind === "submarine" && !defenderInfo.surfaced) {
      pendingSubContact = { attackerInfo, defenderInfo };
      redraw();
      return;
    }
    resolveBattleRound();
  }

  function dismissSubContact() {
    pendingSubContact = null;
    resolveBattleRound();
  }

  // Pops the front training-mode message off the queue -- purely
  // informational, unlike dismissSubContact, so there's no further
  // engine call to make; just redraw to either show the next one or
  // return to normal play.
  function dismissTrainingMessage() {
    pendingTrainingMessages.shift();
    redraw();
  }

  function resolveBattleRound() {
    playSound("attack", soundCfg);
    const result = toPlainJs(engine.battle.resolve_round(battle.attackerProxy, battle.defenderProxy, gameState));
    if (result.attacker_sunk || result.defender_sunk) {
      const message = sunkMessageFor(result, battle.attackerInfo, battle.defenderInfo);
      const [q, r] = battle.defenderInfo.position;
      if (result.defender_sunk) recordSunkHex(q, r, battle.defenderInfo.owner);
      if (result.attacker_sunk) recordSunkHex(q, r, battle.attackerInfo.owner);
      spawnExplosion(q, r);
      playSound("sink", soundCfg);
      engine.battle.apply_battle_outcome(gameState, battle.attackerProxy, battle.defenderProxy);
      battle.attackerProxy.destroy();
      battle.defenderProxy.destroy();
      battle = null;
      sunkMessage = message;
      refresh();
    } else {
      battle.awaitingDecision = true;
      battle.lastRound = result;
      refresh();
    }
  }

  function sunkMessageFor(result, attackerInfo, defenderInfo) {
    const atk = shipLabel(attackerInfo.kind, attackerInfo.display_number);
    const def = shipLabel(defenderInfo.kind, defenderInfo.display_number);
    if (result.attacker_sunk && result.defender_sunk) return `${atk} and ${def} both sunk!`;
    if (result.attacker_sunk) return `${atk} sunk!`;
    return `${def} sunk!`;
  }

  function concludeBattleByRetreat() {
    engine.battle.apply_battle_outcome(gameState, battle.attackerProxy, battle.defenderProxy);
    battle.attackerProxy.destroy();
    battle.defenderProxy.destroy();
    battle = null;
    refresh();
  }

  // Auto-advances the current human player's movement phase, exactly as
  // if they'd pressed Enter/tapped End Move, the instant every one of
  // their own ships has used up its whole movement budget -- there's
  // nothing left for them to do this half-turn. Checked once per
  // animation frame (see frame() below) rather than threaded through
  // every place a ship's movement could hit zero, since several of
  // those (dismissing an overlay via a bare redraw(), not a full
  // refresh()) don't otherwise have one single hook to call this from.
  // Mirrors the turn timer's own auto-end call just above it in frame(),
  // same guards (no blocking overlay, no AI/remote turn in progress),
  // plus not mid-drag -- a drag still being dragged out hasn't committed
  // any movement change yet, so checking mid-drag could fire on stale
  // pre-drag state. Mirrors tla.rendering.game_view.GameView.
  // _maybe_auto_end_movement_phase.
  function maybeAutoEndMovementPhase() {
    if (snap.turn.winner != null || anyBlockingOverlay() || aiTurnIter || isRemoteTurnActive() || drag) return;
    const player = snap.turn.current_player;
    if (playerKinds[player] !== "human") return;
    const own = snap.ships.filter((s) => s.owner === player);
    if (own.length === 0 || !own.every((s) => s.movement_remaining === 0)) return;
    endMovementPhase();
  }

  // Every half-turn transition (a human's "End Movement", or an AI's
  // plan_movement generator running out) funnels through here -- mirrors
  // tla.rendering.game_view.GameView._end_movement_phase's own role as
  // "the one gating entry point every half-turn transition funnels
  // through". Branches on whether the mover who just finished moving is
  // AI or human: an AI side picks every eligible port's production
  // automatically (auto_choose_production) and proceeds straight on; a
  // human side is prompted one eligible port at a time (see
  // advanceProductionPrompt/resolveProductionPrompt) before
  // continueEndMovementPhase() ever runs. Multiplayer note: a human
  // mover's picks are only ever made/applied on *this* client -- see
  // tla.web_bridge.apply_remote_record's own docstring on why the other
  // seat's local run_production independently reproduces an AI's
  // rotation but not a human's choice (Phase 4, not yet addressed).
  function endMovementPhase() {
    const mover = snap.turn.current_player;
    if (playerKinds[mover] === "ai") {
      autoChooseProduction(engine, gameState, mover);
      continueEndMovementPhase();
      return;
    }
    pendingProductionPorts = eligiblePortsForChoice(mover);
    advanceProductionPrompt();
  }

  // Controlled ports belonging to `player` whose dry dock is currently
  // free -- derived straight from snap.turn.port_status (already
  // present for every port, friendly or enemy, see turn_dict), no
  // separate engine query needed.
  function eligiblePortsForChoice(player) {
    return snap.turn.ports
      .filter((p) => p.display_owner === player)
      .map((p) => [p.q, p.r])
      .filter(([q, r]) => {
        const status = snap.turn.port_status[`${q},${r}`];
        return status && status.building == null && status.repairing_ship_id == null;
      });
  }

  // Shows the next still-pending port's picker (via redraw()'s own
  // pendingProductionPorts branch + buttonBarSpec), or falls through to
  // continueEndMovementPhase() once the queue is empty -- same shape as
  // desktop's _advance_production_prompt.
  function advanceProductionPrompt() {
    if (pendingProductionPorts.length) {
      redraw();
      updateStatus();
      return;
    }
    continueEndMovementPhase();
  }

  // `kind` is a ShipKind string (e.g. "destroyer") to build, or null to
  // decline (skip) this port for now -- mirrors desktop's
  // _resolve_production_prompt.
  function resolveProductionPrompt(kind) {
    const [q, r] = pendingProductionPorts.shift();
    if (kind != null) {
      choosePortProduction(engine, gameState, snap.turn.current_player, q, r, kind);
    }
    advanceProductionPrompt();
  }

  // The body endMovementPhase() itself used to be, before the
  // production-prompt gating above was inserted in front of it --
  // mirrors desktop's _continue_end_movement_phase (a straight rename
  // of its own prior _end_movement_phase body).
  function continueEndMovementPhase() {
    if (supabaseSink) {
      // phase/current_player still reflect the half-turn that just
      // finished at this exact point -- must run before
      // reallyEndMovementPhase()'s turn_manager.end_movement_phase()
      // call advances them. See half_turn_replay_record's own docstring.
      supabaseSink.write(toPlainJs(engine.bridge.half_turn_replay_record(gameState)));
    }
    if (snap.turn.phase === "move_b") {
      const stats = {};
      for (const [player, s] of Object.entries(snap.turn.turn_stats)) stats[player] = s;
      pendingTurnReport = { turnNumber: snap.turn.turn_number, stats };
      selectedPort = null;
      redraw();
      updateStatus();
      return;
    }
    reallyEndMovementPhase();
  }

  function dismissTurnReport() {
    pendingTurnReport = null;
    // Every existing crossbar fades a step, then this turn's own sinks
    // merge in at full opacity (overwriting, not stacking) -- same timing
    // and behavior as the desktop's own _dismiss_turn_report.
    for (const [key, mark] of sunkMarks) {
      mark.opacity -= SUNK_MARK_FADE_PER_TURN;
      if (mark.opacity <= 0) sunkMarks.delete(key);
    }
    for (const [key, owners] of turnSunkHexes) {
      sunkMarks.set(key, { owners: new Set(owners), opacity: 1.0 });
    }
    turnSunkHexes.clear();
    reallyEndMovementPhase();
  }

  function reallyEndMovementPhase() {
    selectedShipForToggle = null; // stale across a phase/turn change
    const hpBefore = new Map(snap.ships.map((s) => [s.id, s.hp]));
    turnManager.end_movement_phase();
    refresh();
    for (const s of snap.ships) {
      const before = hpBefore.get(s.id);
      const maxHp = shipStatsCfg[s.kind].hp;
      if (before != null && before < maxHp && s.hp === maxHp) {
        // Fires only the exact turn a damaged ship crosses to full HP --
        // same as the desktop's own _toast_completed_repairs.
        toasts.push(`${shipLabel(s.kind, s.display_number)} repaired`);
      }
    }
    toastBlockedProduction();
    battleLogWatermark = 0;
    attackToastedShipIds = new Set();
    attackPausedShipIds = new Set();
    maybeStartAiTurn();
  }

  // A fully-funded ship can't launch while its port is occupied (by a
  // ship still being built/repaired there -- see
  // tla.production.PortStatus.build_ready_blocked). Toasts once per
  // port per occurrence -- see blockedProductionNotified's own comment
  // on why it's rebuilt fresh each call instead of only ever growing.
  // Scoped to both players, same as the repair toast above (not
  // display-player-scoped).
  function toastBlockedProduction() {
    const stillBlocked = new Set();
    for (const p of snap.turn.ports) {
      const key = `${p.q},${p.r}`;
      const status = snap.turn.port_status[key];
      if (!status || !status.build_ready_blocked) continue;
      stillBlocked.add(key);
      if (!blockedProductionNotified.has(key)) {
        const tile = snap.board.tiles.find((t) => t.coord[0] === p.q && t.coord[1] === p.r);
        const label = tile && tile.port_name ? tile.port_name : `port (${p.q}, ${p.r})`;
        toasts.push(`New ${SHIP_ABBREVIATIONS[status.building]} ready at ${label} -- blocked until it's cleared!`);
      }
    }
    blockedProductionNotified = stillBlocked;
  }

  // Multiplayer only: absorbs the *other* seat's own half_turn record
  // (see tla.web_bridge.apply_remote_record's own docstring) and mirrors
  // endMovementPhase()'s exact control flow from here -- a full-turn
  // boundary (move_b) shows the same after-action report, deferring
  // reallyEndMovementPhase() until this client's own user dismisses it,
  // exactly as if they'd been the one who just moved.
  function handleRemoteHalfTurn(record) {
    applyRemoteRecord(engine, gameState, record);
    refresh();
    processNewBattleLogEntries(false);
    if (record.phase === "move_b") {
      const stats = {};
      for (const [player, s] of Object.entries(snap.turn.turn_stats)) stats[player] = s;
      pendingTurnReport = { turnNumber: snap.turn.turn_number, stats };
      selectedPort = null;
      redraw();
      updateStatus();
      return;
    }
    reallyEndMovementPhase();
  }

  // A win the *other* seat's move just produced -- ships/ports/winner
  // only (see apply_remote_record), no end_movement_phase() call needed,
  // the game is simply over. finalRecordWritten is set so refresh()'s
  // own "push a final record" doesn't also redundantly push one from
  // this side -- the mover's client already did.
  function handleRemoteFinal(record) {
    applyRemoteRecord(engine, gameState, record);
    finalRecordWritten = true;
    refresh();
  }

  function maybeStartAiTurn() {
    if (snap.turn.winner != null) {
      timer.clear();
      return;
    }
    if (isRemoteTurnActive()) {
      // The *other* seat's own turn in a real multiplayer game -- both
      // seats are "human" as far as playerKinds goes, so the plain
      // "not ai" branch below would otherwise wrongly play this
      // client's own your_turn chime and start its own thinking-timer
      // for a turn that isn't its own at all.
      timer.clear();
      updateStatus();
      return;
    }
    if (playerKinds[snap.turn.current_player] !== "ai") {
      playSound("your_turn", soundCfg);
      timer.start(cfg.timer.seconds); // fresh thinking-time limit for this human phase, if configured
      updateStatus();
      return;
    }
    timer.clear(); // never applies to an AI-controlled seat
    aiTurnIter = aiPolicy.plan_movement(gameState, snap.turn.current_player);
    aiIntervalId = setInterval(stepAiTurn, aiPacingMs);
    updateStatus();
  }

  function stepAiTurn() {
    if (aiStepBlocked()) return; // paused, same as the desktop's own early-return guard
    const step = aiTurnIter.next();
    if (step.done) {
      clearInterval(aiIntervalId);
      aiIntervalId = null;
      aiTurnIter.destroy();
      aiTurnIter = null;
      endMovementPhase(); // covers an AI-vs-AI handoff too, same as the desktop
      return;
    }
    refresh();
    processNewBattleLogEntries();
  }

  // Scans snap.turn.battle_log for entries since battleLogWatermark and
  // reacts to them (attack sound/toast, sunk overlay+explosion+crossbar,
  // under-attack pause) -- shared by stepAiTurn (one AI step at a time,
  // so usually 0-1 new entries) and the multiplayer Realtime sync below
  // (a whole absorbed half-turn's worth at once, no per-round pacing to
  // key off since there's no local generator driving it the way the AI's
  // own plan_movement is) -- same reaction either way, since both are
  // just "new battle_log entries appeared since last time", regardless
  // of whether local AI computation or a remote sync produced them.
  // `relevantPlayer` is whoever should get the under-attack pause for
  // their own ship -- humanPlayerNum for vs-AI (the one human watching),
  // mySeat for real multiplayer (see displayPlayer's own note on why
  // humanPlayerNum alone is wrong once both seats are "human").
  // `blocking` is true for the AI-stepping path, where a sunk/under-
  // attack overlay pausing the next step makes sense (there's natural
  // per-round pacing to hang it off). The one-shot remote-sync path
  // (a whole absorbed half-turn at once, no pacing to pause between)
  // passes false: still toasts/sounds/crossbars/explosions for every
  // entry, just never the blocking dialogs, so it can proceed straight
  // to the after-action-report-or-transition decision right after.
  function processNewBattleLogEntries(blocking = true) {
    const relevantPlayer = mySeat ?? humanPlayerNum;
    const entries = snap.turn.battle_log.slice(battleLogWatermark);
    battleLogWatermark = snap.turn.battle_log.length;
    if (entries.length > 0) {
      // Once per call that produced new battle_log entries, not once per
      // entry -- same as the desktop's own "attack" sound trigger.
      playSound("attack", soundCfg);
    }
    let sunkEntry = null;
    for (const entry of entries) {
      if (!attackToastedShipIds.has(entry.attacker_id)) {
        attackToastedShipIds.add(entry.attacker_id);
        toasts.push(
          `${shipLabel(entry.attacker_kind, entry.attacker_display_number)} attacks ${shipLabel(entry.defender_kind, entry.defender_display_number)}!`,
        );
      }
      if (entry.defender_sunk || entry.attacker_sunk) {
        sunkEntry = entry;
        const [hq, hr] = entry.battle_hex;
        if (entry.defender_sunk) recordSunkHex(hq, hr, entry.defender_owner);
        if (entry.attacker_sunk) recordSunkHex(hq, hr, entry.attacker_owner);
        spawnExplosion(hq, hr);
        playSound("sink", soundCfg);
      }
    }
    if (sunkEntry && blocking) {
      const attackerInfo = {
        kind: sunkEntry.attacker_kind,
        id: sunkEntry.attacker_id,
        display_number: sunkEntry.attacker_display_number,
      };
      const defenderInfo = {
        kind: sunkEntry.defender_kind,
        id: sunkEntry.defender_id,
        display_number: sunkEntry.defender_display_number,
      };
      sunkMessage = sunkMessageFor(
        { attacker_sunk: sunkEntry.attacker_sunk, defender_sunk: sunkEntry.defender_sunk },
        attackerInfo,
        defenderInfo,
      );
      redraw();
      return;
    }
    if (!blocking) {
      redraw();
      return;
    }
    for (const entry of entries) {
      if (
        relevantPlayer != null &&
        entry.defender_owner === relevantPlayer &&
        !attackPausedShipIds.has(entry.defender_id)
      ) {
        attackPausedShipIds.add(entry.defender_id);
        pendingAttackHex = entry.battle_hex;
        pendingAttackMessage = `${shipLabel(entry.defender_kind, entry.defender_display_number)} is under attack!`;
        redraw();
        return;
      }
    }
  }

  function maybeOpenSurrenderConfirm() {
    if (snap.turn.winner != null || anyBlockingOverlay() || aiTurnIter || isRemoteTurnActive()) return;
    if (playerKinds[snap.turn.current_player] !== "human") return;
    pendingSurrender = true;
    redraw();
  }

  function confirmSurrender() {
    gameState.winner = snap.turn.current_player === 1 ? 2 : 1;
    pendingSurrender = false;
    refresh();
  }

  function toggleSubmarineAt(q, r) {
    const shipData = findShipAt(snap.ships, q, r);
    if (!shipData || shipData.owner !== snap.turn.current_player || shipData.kind !== "submarine") {
      return;
    }
    const shipProxy = shipAt(engine, gameState, q, r);
    if (!shipProxy) return;
    try {
      const statsProxy = gameState.config.ship_stats.stats.get(shipProxy.kind);
      engine.movement.toggle_submarine_state(shipProxy, statsProxy);
      statsProxy.destroy();
    } catch (err) {
      console.warn("submarine toggle failed", err);
    } finally {
      shipProxy.destroy();
    }
    refresh();
  }

  // T key only -- derives the target hex from the live mouse position at
  // keypress time. The button bar's own Submerge/Surface button can't
  // use this: by the time its onPress runs, the tap that pressed the
  // button has already moved lastMouse onto the button itself, so it
  // captures the hovered ship's hex directly instead (see buttonBarSpec).
  function toggleSubmarineUnderCursor() {
    if (!lastMouse) return;
    const [q, r] = screenToHex(lastMouse.x, lastMouse.y);
    toggleSubmarineAt(q, r);
  }

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  // Pointer Events (not mouse-only) so touch/stylus drive the exact same
  // ship-drag/pan/scoreboard-drag/timer-drag logic mouse input already
  // does -- PointerEvent extends MouseEvent (same offsetX/offsetY/button
  // semantics, button 0 for a touch's primary contact too), so the single-
  // pointer branches below are an unmodified port of the old mousedown/
  // mousemove/mouseup handlers, just reached via pointerdown/pointermove/
  // pointerup. A second simultaneous pointer (pinch-to-zoom) is handled
  // separately, layered on top: it preempts whatever the first pointer
  // started, since placing a second finger means "zoom", not "keep
  // dragging this ship/panel with the first finger". Each pointer is
  // captured on the canvas (setPointerCapture) so a drag/pan continues to
  // track correctly even if it strays outside the canvas's own bounds,
  // which plain mouse events never could.
  const activePointers = new Map(); // pointerId -> {x, y} in canvas pixels
  let pinchDist = null; // last two-pointer distance, or null when not pinching

  function pointerDistance() {
    const pts = [...activePointers.values()];
    if (pts.length < 2) return null;
    return Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
  }

  function pointerMidpoint() {
    const [a, b] = [...activePointers.values()];
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
  }

  function abandonSinglePointerGestures() {
    scoreboardDrag = null;
    timerDrag = null;
    panning = null;
    if (drag) cancelDrag();
  }

  canvas.addEventListener("pointerdown", (e) => {
    // Capture failure is rare but real (e.g. a pointer that's already
    // gone by the time this runs) -- must never abort the rest of this
    // handler, which is what sets up our own gesture-tracking state.
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch (err) {
      // ignore -- activePointers below is our own source of truth either way
    }
    activePointers.set(e.pointerId, { x: e.offsetX, y: e.offsetY });

    if (activePointers.size >= 2) {
      abandonSinglePointerGestures();
      pinchDist = pointerDistance();
      redraw();
      return;
    }

    // Built from the hover state as it stood *before* this event (the
    // same state the bar was last drawn with) -- built after updating
    // lastMouse below, the Submerge/Surface button would always see
    // itself as the "hovered" thing (this click's own position), never
    // whatever ship was actually tapped beforehand.
    const barButtons = buttonBarSpec();

    lastMouse = { x: e.offsetX, y: e.offsetY };

    // Checked before everything else, including helpOpen's own "any tap
    // closes" shortcut right below -- otherwise tapping the Units/Close
    // buttons while help is open would just be swallowed as a generic
    // dismiss-tap rather than reaching the button actually pressed.
    if (barButtons.length) {
      const idx = buttonBarIndexAt(canvas, barButtons, buttonBarBottomOffset(), e.offsetX, e.offsetY);
      if (idx >= 0) {
        barButtons[idx].onPress();
        return;
      }
    }

    if (introOpen) {
      // Same ordering reasoning as helpOpen's own "any tap closes"
      // check just below -- the barButtons dispatch above (this intro's
      // own Begin button) must still win when it's actually tapped.
      introOpen = false;
      redraw();
      return;
    }
    if (shipDetailsOpen != null) {
      // Same "any tap closes" convention as helpOpen just above.
      shipDetailsOpen = null;
      redraw();
      return;
    }
    if (e.button === 0 && scoreboard.pointInFlag(canvas, e.offsetX, e.offsetY)) {
      maybeOpenSurrenderConfirm();
      return;
    }
    if (e.button === 0 && scoreboard.pointInToggle(canvas, e.offsetX, e.offsetY)) {
      scoreboard.toggle();
      redraw();
      return;
    }
    // Unlike the flag/toggle/drag checks just above and below, these are
    // NOT unconditional: anyBlockingOverlay() covers every other modal
    // with its own click-handling further down (the production picker
    // in particular -- its message box can visually overlap this same
    // screen position), and a Details tap swallowed here instead of
    // reaching that modal's own handling left a production choice with
    // no way to ever actually resolve it (every further tap just
    // toggled this modal open/closed instead of hitting the picker
    // underneath).
    if (e.button === 0 && !anyBlockingOverlay() && scoreboard.pointInDetailsButton(canvas, 1, e.offsetX, e.offsetY)) {
      shipDetailsOpen = 1;
      shipDetailsScroll = 0;
      redraw();
      return;
    }
    if (e.button === 0 && !anyBlockingOverlay() && scoreboard.pointInDetailsButton(canvas, 2, e.offsetX, e.offsetY)) {
      shipDetailsOpen = 2;
      shipDetailsScroll = 0;
      redraw();
      return;
    }
    if (e.button === 0 && scoreboard.pointIn(canvas, e.offsetX, e.offsetY)) {
      const g = scoreboard.geometry(canvas);
      scoreboardDrag = { offsetX: e.offsetX - g.left, offsetY: e.offsetY - g.top };
      return;
    }
    if (e.button === 0 && timer.remaining != null && timer.pointIn(canvas, portPts(), e.offsetX, e.offsetY)) {
      const g = timer.geometry(canvas, portPts());
      timerDrag = { offsetX: e.offsetX - g.left, offsetY: e.offsetY - g.top };
      return;
    }
    if (e.button !== 0) return;
    if (snap.turn.winner != null) return;
    if (pendingSurrender) {
      pendingSurrender = false;
      redraw();
      return;
    }
    if (sunkMessage != null) {
      sunkMessage = null;
      redraw();
      return;
    }
    if (pendingAttackHex != null) {
      pendingAttackHex = null;
      pendingAttackMessage = null;
      redraw();
      return;
    }
    if (pendingTrainingMessages.length) {
      dismissTrainingMessage();
      return;
    }
    // The picker's own buttons are already handled by the generic
    // button-bar hit-test above -- this just consumes any OTHER click
    // (on the map, say) so it can't fall through to a normal-play action
    // underneath, mirroring desktop's "every click consumed" guard.
    if (pendingProductionPorts.length) return;
    if (pendingTurnReport) {
      dismissTurnReport();
      return;
    }
    if (pendingSubContact) {
      dismissSubContact();
      return;
    }
    if (battle || drag) return;
    if (aiTurnIter || isRemoteTurnActive()) return;
    if (selectedPort && pointInPortPanelClose(canvas, e.offsetX, e.offsetY)) {
      selectedPort = null;
      redraw();
      return;
    }
    if (selectedPort && pointInPortPanel(canvas, e.offsetX, e.offsetY)) return;

    const [q, r] = screenToHex(e.offsetX, e.offsetY);
    const shipData = findShipAt(snap.ships, q, r);
    if (shipData && shipData.owner === snap.turn.current_player && shipData.movement_remaining > 0) {
      const shipProxy = shipAt(engine, gameState, q, r);
      if (!shipProxy) return;
      drag = { shipId: shipData.id, shipProxy, shipInfo: shipData, path: [[q, r]] };
      redraw();
      return;
    }
    const tile = snap.board.tiles.find((t) => t.coord[0] === q && t.coord[1] === r);
    const portOwner = tile && tile.is_port ? (snap.turn.ports.find((p) => p.q === q && p.r === r)?.display_owner ?? tile.port_owner) : null;
    // Any port can be opened now, not just one's own -- see
    // tla.production.port_status's "spy" docstring on why enemy ports
    // showing their build/repair status read-only isn't a visibility
    // violation.
    if (tile && tile.is_port && portOwner != null) {
      selectedPort = selectedPort && selectedPort[0] === q && selectedPort[1] === r ? null : [q, r];
      redraw();
      return;
    }
    // Nothing grabbable here (no ship of this player's own with movement
    // left, no friendly port to open) -- left-drag (or a single touch)
    // pans instead. Only the left/primary button, since a right-button
    // drag is awkward on a Mac trackpad; camera.pan() itself is already a
    // no-op once the whole map already fits the window, so this
    // harmlessly does nothing until the player has actually zoomed in.
    panning = { lastX: e.offsetX, lastY: e.offsetY };
  });

  canvas.addEventListener("pointermove", (e) => {
    if (activePointers.has(e.pointerId)) {
      activePointers.set(e.pointerId, { x: e.offsetX, y: e.offsetY });
    }

    if (activePointers.size >= 2) {
      const dist = pointerDistance();
      const mid = pointerMidpoint();
      if (pinchDist != null && dist != null) {
        camera.zoomAt(mid.x, mid.y, dist / pinchDist);
      }
      pinchDist = dist;
      redraw();
      return;
    }

    lastMouse = { x: e.offsetX, y: e.offsetY };
    if (scoreboardDrag) {
      scoreboard.pos = { left: e.offsetX - scoreboardDrag.offsetX, top: e.offsetY - scoreboardDrag.offsetY };
      redraw();
      return;
    }
    if (timerDrag) {
      timer.pos = { left: e.offsetX - timerDrag.offsetX, top: e.offsetY - timerDrag.offsetY };
      redraw();
      return;
    }
    if (panning) {
      const dx = e.offsetX - panning.lastX;
      const dy = e.offsetY - panning.lastY;
      panning.lastX = e.offsetX;
      panning.lastY = e.offsetY;
      camera.pan(dx, dy);
      redraw();
      return;
    }
    if (drag) {
      const hex = screenToHex(e.offsetX, e.offsetY);
      tryExtendDrag(hex);
    }
  });

  // A pointer lifting normally (finger/stylus/mouse-button released) --
  // commits whatever single-pointer gesture was in progress, same as the
  // old mouseup. While a pinch was active (>=2 pointers right before this
  // one lifts), one finger coming up just narrows the pinch back toward a
  // single remaining pointer rather than resuming a drag/pan with it --
  // abandonSinglePointerGestures() already cleared those when the pinch
  // started, and starting a new one requires a fresh pointerdown.
  function onPointerUp(e) {
    const wasPinching = activePointers.size >= 2;
    activePointers.delete(e.pointerId);
    if (activePointers.size < 2) pinchDist = null;
    // lastMouse deliberately stays put after a touch ends (unlike a real
    // mouse, which keeps sending hover updates) -- it's what lets the
    // button bar's Submerge/Surface button target whatever ship the
    // player just tapped, and a lingering tooltip for the last tap is a
    // reasonable "tap to inspect" affordance on touch anyway.
    if (wasPinching || activePointers.size >= 1) return;

    if (scoreboardDrag) {
      scoreboardDrag = null;
      return;
    }
    if (timerDrag) {
      timerDrag = null;
      return;
    }
    if (e.button !== 0) return;
    if (panning) {
      panning = null;
      return;
    }
    if (drag) commitDrag();
  }
  canvas.addEventListener("pointerup", onPointerUp);

  // The browser aborting a gesture outright (e.g. an OS-level interrupt
  // mid-touch) -- unlike a normal release, never commit a drag from
  // whatever hex it happened to be over when cancelled; just abandon it,
  // same as pressing Escape.
  canvas.addEventListener("pointercancel", (e) => {
    activePointers.delete(e.pointerId);
    if (activePointers.size < 2) pinchDist = null;
    scoreboardDrag = null;
    timerDrag = null;
    panning = null;
    if (drag) cancelDrag();
    redraw();
  });

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (shipDetailsOpen != null) {
      // Repurposes the wheel to scroll the list instead of zooming the
      // board, which has nothing to do while this covers the window.
      scrollShipDetails(e.deltaY < 0 ? -SHIP_DETAILS_ROWS_PER_SCROLL_NOTCH : SHIP_DETAILS_ROWS_PER_SCROLL_NOTCH);
      redraw();
      return;
    }
    camera.zoomAt(e.offsetX, e.offsetY, e.deltaY < 0 ? ZOOM_STEP : 1 / ZOOM_STEP);
    redraw();
  });

  // Double-click/double-tap directly on a submarine toggles it in one
  // gesture, right on the ship -- an alternative to tap-selecting it then
  // reaching for the bottom button bar's separate Submerge/Surface
  // button, same shortcut [T] already is for a mouse hovering it. Native
  // dblclick already fires for a real double-tap on touch too (Chrome and
  // Safari both synthesize it from two quick taps in roughly the same
  // spot), so no custom timing/tracking is needed here -- each tap's own
  // pointerdown/pointerup already completes normally first (see
  // commitDrag's no-op-move "tap to select" branch), this just layers the
  // toggle on top once the second one lands.
  canvas.addEventListener("dblclick", (e) => {
    if (snap.turn.winner != null || anyBlockingOverlay() || aiTurnIter || isRemoteTurnActive()) return;
    const [q, r] = screenToHex(e.offsetX, e.offsetY);
    toggleSubmarineAt(q, r);
  });

  window.addEventListener("keydown", (e) => {
    if (introOpen) {
      // Checked before even the "h" toggle just below -- the welcome
      // screen is the very first thing a training-mode player should
      // see, and any key dismisses it (no toggle key, no page-switching,
      // unlike helpOpen).
      introOpen = false;
      redraw();
      return;
    }
    if (shipDetailsOpen != null) {
      // Same "pure reference material" reasoning as helpOpen -- Up/W and
      // Down/S scroll, Escape closes; any other key (including "h") is
      // ignored rather than closing or opening help on top of this.
      if (e.key === "Escape") shipDetailsOpen = null;
      else if (e.key === "ArrowUp" || e.key.toLowerCase() === "w") scrollShipDetails(-1);
      else if (e.key === "ArrowDown" || e.key.toLowerCase() === "s") scrollShipDetails(1);
      redraw();
      return;
    }
    if (e.key.toLowerCase() === "h") {
      helpOpen = !helpOpen;
      redraw();
      return;
    }
    if (helpOpen) {
      if (e.key === "ArrowLeft" || e.key.toLowerCase() === "a") helpPage = 0;
      else if (e.key === "ArrowRight" || e.key.toLowerCase() === "d" || e.key === "Tab") helpPage = 1 - helpPage;
      else if (e.key === "Escape") helpOpen = false;
      redraw();
      return;
    }
    if (pendingSurrender) {
      if (e.key.toLowerCase() === "y") confirmSurrender();
      else {
        pendingSurrender = false;
        redraw();
      }
      return;
    }
    if (sunkMessage != null) {
      sunkMessage = null;
      redraw();
      return;
    }
    if (pendingAttackHex != null) {
      pendingAttackHex = null;
      pendingAttackMessage = null;
      redraw();
      return;
    }
    if (pendingTrainingMessages.length) {
      dismissTrainingMessage();
      return;
    }
    if (pendingProductionPorts.length) {
      // Only Escape declines (skip) -- unlike the other "any key
      // dismisses" overlays above, picking a kind is a real decision
      // that needs its own explicit button tap, so every other key is
      // swallowed here. Mirrors desktop's own on_key_press branch.
      if (e.key === "Escape") resolveProductionPrompt(null);
      return;
    }
    if (pendingTurnReport) {
      dismissTurnReport();
      return;
    }
    // Checked before the `battle` block below even though a sub contact
    // is itself raised *from* startBattle() (battle is already non-null,
    // awaitingDecision: false, the whole time this is up) -- otherwise
    // that block's own unconditional `return` (true whenever `battle`
    // exists, regardless of awaitingDecision) would swallow every key
    // press here, which is exactly the bug this ordering fixes: "press
    // any key" doing nothing while a submerged-sub pause is up.
    if (pendingSubContact) {
      dismissSubContact();
      return;
    }
    if (battle) {
      if (battle.awaitingDecision && e.key === "Enter") {
        battle.awaitingDecision = false;
        resolveBattleRound();
      } else if (battle.awaitingDecision && e.key === "Escape") {
        concludeBattleByRetreat();
      }
      return;
    }
    if (drag) {
      if (e.key === "Escape") {
        cancelDrag();
        redraw();
      }
      return;
    }
    if (snap.turn.winner != null || aiTurnIter || isRemoteTurnActive()) return;
    if (e.key === "Enter") {
      endMovementPhase();
    } else if (e.key.toLowerCase() === "t") {
      toggleSubmarineUnderCursor();
    } else if (e.key.toLowerCase() === "q") {
      maybeOpenSurrenderConfirm();
    } else if (e.key === "Escape" && selectedPort) {
      selectedPort = null;
      redraw();
    }
  });

  window.addEventListener("resize", () => {
    // main.js's own resize listener (registered before startGame is ever
    // called, so it always runs first) already updated canvas.width/
    // height by this point -- refit() reads those live.
    if (SCALE_TO_WINDOW) camera.refit();
    redraw();
  });

  // Continuous loop for time-based state (toast fade, timer countdown) --
  // everything else still redraws immediately on its own triggering
  // event; this just keeps those two smooth between events.
  let lastFrameTime = performance.now();
  function frame(now) {
    const dt = (now - lastFrameTime) / 1000;
    lastFrameTime = now;
    toasts.tick(dt);
    for (const explosion of explosions) explosion.remaining -= dt;
    explosions = explosions.filter((e) => e.remaining > 0);
    if (timer.tick(dt, anyBlockingOverlay() || aiTurnIter != null || isRemoteTurnActive())) {
      if (drag) cancelDrag();
      selectedPort = null;
      endMovementPhase();
    } else {
      maybeAutoEndMovementPhase();
    }
    redraw();
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  updateFogOfWar();
  updateStatus();
  maybeStartAiTurn(); // mirrors the desktop's on_show_view -- also arms the timer for the first mover

  // Real multiplayer only: hears the other seat's own writes the moment
  // they land (Realtime, over a websocket -- not polling), and ignores
  // its own writes echoing back (every subscriber hears every insert for
  // the game_id, writer included -- see subscribeToGameEvents's own
  // docstring) since this client already applied its own moves locally
  // the instant it made them.
  if (mySeat != null && supabaseSink) {
    subscribeToGameEvents(supabaseSink.url, supabaseSink.anonKey, supabaseSink.gameId, (record) => {
      if (record.type === "half_turn") {
        if (record.player === mySeat) return; // my own move, already applied locally
        handleRemoteHalfTurn(record);
      } else if (record.type === "final") {
        if (snap.turn.winner == null) handleRemoteFinal(record);
      }
    });
  }

  // Debug hook -- lets devtools (or a test script) inspect live state and
  // convert hex<->screen coordinates without duplicating this module's
  // internals. Harmless to leave in a shipped build.
  window.__tla = {
    camera,
    hexSize,
    playerKinds,
    scoreboard,
    timer,
    toasts,
    snapshot: () => snap,
    isAiTurnRunning: () => aiTurnIter !== null,
    hexCenterScreen: (q, r) => camera.worldToScreen(...axialToPixel(q, r, hexSize)),
    shortestPath: (shipId, q, r) => {
      const shipProxy = gameState.ships.get(shipId);
      if (!shipProxy) return null;
      const coord = engine.hexgrid.AxialCoord(q, r);
      let pathProxy;
      try {
        pathProxy = engine.movement.shortest_path(shipProxy, coord, gameState);
      } catch (err) {
        return null;
      } finally {
        coord.destroy();
      }
      const path = toPlainJs(pathProxy).map((c) => [c[0], c[1]]);
      return path;
    },
    debugState: () => ({
      pendingSurrender,
      sunkMessage,
      pendingAttackHex,
      pendingTurnReport,
      pendingSubContact,
      selectedPort,
      helpOpen,
      introOpen,
      shipDetailsOpen,
      shipDetailsScroll,
      battle: battle ? { awaitingDecision: battle.awaitingDecision } : null,
      toastCount: toasts.items.length,
      toastTexts: toasts.items.map((t) => t.text),
      visibleHexKeys: visibleHexKeys ? [...visibleHexKeys] : null,
      hiddenShipIds: hiddenShipIds ? [...hiddenShipIds] : null,
      explosionCount: explosions.length,
      sunkMarkCount: sunkMarks.size,
    }),
  };
}
