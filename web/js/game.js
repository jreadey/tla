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
  EXPLOSION_SECONDS,
  EXPLOSION_POINTS,
  EXPLOSION_MIN_RADIUS_FRACTION,
  EXPLOSION_MAX_RADIUS_FRACTION,
  SUNK_MARK_FADE_PER_TURN,
  PLAYER_COLORS,
  rgb,
} from "./colors.js";
import { snapshot, configSnapshot, buildPath, shipAt, toPlainJs, applyRemoteRecord } from "./engine.js";
import { subscribeToGameEvents } from "./spectate.js";
import {
  Scoreboard,
  StopwatchTimer,
  Toasts,
  portScreenPoints,
  drawMessageBox,
  drawHelpOverlay,
  pointInPortPanel,
  drawPortPanel,
  drawHoverTooltip,
} from "./hud.js";
import { play as playSound } from "./sound.js";

const ZOOM_STEP = 1.1;

const SHIP_ABBREVIATIONS = {
  battleship: "BB",
  carrier: "CV",
  cruiser: "CA",
  destroyer: "DD",
  submarine: "SS",
  patrol_boat: "PB",
};

function shipLabel(kind, id) {
  return `${SHIP_ABBREVIATIONS[kind] ?? "??"}${id}`;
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
    SHIP_KIND_NAMES[ship.kind] ?? ship.kind,
    `Movement: ${ship.movement_remaining}/${maxMovement}`,
    `HP: ${ship.hp}/${stats.hp}`,
    `Damage: ${stats.damage}`,
  ];
  lines.push(ship.kind === "submarine" ? (ship.surfaced ? "Surfaced" : "Submerged") : `ASW: ${stats.asw}`);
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
export function startGame(
  engine,
  canvas,
  statusEl,
  game,
  { supabaseSink = null, mySeat = null, writeInitialRecord = true } = {},
) {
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
  let pendingSurrender = false;
  let sunkMessage = null; // string | null
  let pendingAttackHex = null; // [q, r] | null
  let pendingAttackMessage = null;
  let pendingTurnReport = null; // {turnNumber, stats: {1:{...},2:{...}}} | null
  let pendingSubContact = null; // {attackerInfo, defenderInfo} | null
  let selectedPort = null; // [q, r] | null

  let battleLogWatermark = 0;
  let attackToastedShipIds = new Set();
  let attackPausedShipIds = new Set();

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
    if (pendingTurnReport || pendingSubContact) return false;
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

  function anyBlockingOverlay() {
    return (
      helpOpen ||
      pendingSurrender ||
      sunkMessage != null ||
      pendingAttackHex != null ||
      pendingTurnReport != null ||
      pendingSubContact != null ||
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
    });
    timer.draw(ctx, canvas, portPts());
    toasts.draw(ctx, canvas, scoreboard.geometry(canvas).top + scoreboard.height() + 10);

    if (selectedPort && !pendingTurnReport) {
      const progress = selectedPortProgress();
      if (progress) drawPortPanel(ctx, canvas, progress);
    }

    if (sunkMessage) {
      drawMessageBox(ctx, canvas, [sunkMessage], { bg: SUNK_BG, border: SUNK_BORDER });
    } else if (pendingSubContact) {
      drawMessageBox(ctx, canvas, ["Submerged sub encountered!", "[Any key] Continue"], {
        bg: SUB_CONTACT_BG,
        border: SUB_CONTACT_BORDER,
      });
    } else if (pendingAttackMessage) {
      drawMessageBox(ctx, canvas, [pendingAttackMessage, "[Any key] Continue"], {
        bg: ATTACK_BG,
        border: ATTACK_BORDER,
      });
    } else if (pendingSurrender) {
      drawMessageBox(
        ctx,
        canvas,
        ["Surrender?", "[Y] Confirm    [Any other key] Cancel"],
        { bg: SURRENDER_BG, border: SURRENDER_BORDER },
      );
    } else if (pendingTurnReport) {
      drawTurnReport(ctx);
    } else if (battle && battle.awaitingDecision) {
      const r = battle.lastRound;
      drawMessageBox(
        ctx,
        canvas,
        [
          `${shipLabel(battle.attackerInfo.kind, battle.attackerInfo.id)} vs ${shipLabel(battle.defenderInfo.kind, battle.defenderInfo.id)}`,
          `Round dealt ${r.damage_to_defender}, took ${r.damage_to_attacker}`,
          "[Enter] Stay and Fight    [Esc] Retreat",
        ],
        { bg: ATTACK_BG, border: ATTACK_BORDER },
      );
    } else if (lastMouse) {
      const { ship, tile } = hoverTarget();
      if (ship) {
        drawHoverTooltip(
          ctx,
          canvas,
          lastMouse.x,
          lastMouse.y,
          shipTooltipLines(ship, shipStatsCfg),
          rgb(PLAYER_COLORS[ship.owner]),
        );
      } else if (tile) {
        const portEntry = snap.turn.ports.find((p) => p.q === tile.coord[0] && p.r === tile.coord[1]);
        const owner = portEntry ? portEntry.display_owner : tile.port_owner;
        drawHoverTooltip(ctx, canvas, lastMouse.x, lastMouse.y, [tile.port_name || "Port"], rgb(PLAYER_COLORS[owner]));
      }
    }

    if (helpOpen) {
      drawHelpOverlay(ctx, canvas, helpPage, shipStatsCfg, combatCfg);
    }
  }

  function drawTurnReport(ctx) {
    const lines = [`Turn ${pendingTurnReport.turnNumber} Report`];
    for (const player of [1, 2]) {
      const stats = pendingTurnReport.stats[player] ?? { hp_dealt: 0, hp_taken: 0, ships_lost: [] };
      const label = player === 1 ? "Player A" : "Player B";
      lines.push(`${label}: dealt ${stats.hp_dealt} HP, took ${stats.hp_taken} HP`);
      lines.push(
        stats.ships_lost.length
          ? `  Lost: ${stats.ships_lost.map((k) => SHIP_KIND_NAMES[k] ?? k).join(", ")}`
          : "  (no ships lost)",
      );
    }
    lines.push("[Any key] Continue");
    drawMessageBox(ctx, canvas, lines, { bg: SUNK_BG, border: SUNK_BORDER, width: 480 });
  }

  function updateStatus() {
    if (snap.turn.winner != null) {
      const label = snap.turn.winner === 1 ? "Player A" : "Player B";
      statusEl.textContent = `${label} wins! (Turn ${snap.turn.turn_number})`;
      return;
    }
    const label = snap.turn.current_player === 1 ? "Player A" : "Player B";
    let text = `Turn ${snap.turn.turn_number} -- ${label}'s move    [Drag a ship] Move    [Esc] Cancel move    [Enter] End Movement    [T] Toggle hovered submarine    [Q] Surrender    [H] Help`;
    if (aiTurnIter) {
      text = `Turn ${snap.turn.turn_number} -- ${label} (AI) is thinking...`;
    } else if (isRemoteTurnActive()) {
      text = `Turn ${snap.turn.turn_number} -- waiting for ${label}'s move...`;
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
    // "Spotted!" toast -- once per enemy ship id the first time it's
    // actually visible (not fog-hidden) to the display player.
    for (const ship of snap.ships) {
      if (ship.owner === player || hiddenShipIds.has(ship.id) || knownEnemyShipIds.has(ship.id)) continue;
      knownEnemyShipIds.add(ship.id);
      toasts.push(`${shipLabel(ship.kind, ship.id)} spotted!`);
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
    return { ship: null, tile: tile && tile.is_port ? tile : null };
  }

  function selectedPortProgress() {
    if (!selectedPort) return null;
    const buildOrder = cfg.production.build_order;
    if (!buildOrder.length) return null;
    const key = `${selectedPort[0]},${selectedPort[1]}`;
    const progress = snap.turn.port_production[key];
    const index = progress ? progress.next_index : 0;
    const points = progress ? progress.points : 0;
    const kind = buildOrder[index % buildOrder.length];
    return { kind, points, cost: shipStatsCfg[kind].cost };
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
    const atk = shipLabel(attackerInfo.kind, attackerInfo.id);
    const def = shipLabel(defenderInfo.kind, defenderInfo.id);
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

  // Every half-turn transition (a human's "End Movement", or an AI's
  // plan_movement generator running out) funnels through here -- mirrors
  // tla.rendering.game_view.GameView._maybe_start_ai_turn's own role as
  // "the one place every half-turn transition funnels through". Shows the
  // after-action report *before* the real engine call, when this is the
  // full-turn boundary (MOVE_B -> MOVE_A), so turn_stats/battle_log are
  // read before that call resets them -- same deferral as the desktop's
  // own pending_turn_report.
  function endMovementPhase() {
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
    const hpBefore = new Map(snap.ships.map((s) => [s.id, s.hp]));
    turnManager.end_movement_phase();
    refresh();
    for (const s of snap.ships) {
      const before = hpBefore.get(s.id);
      const maxHp = shipStatsCfg[s.kind].hp;
      if (before != null && before < maxHp && s.hp === maxHp) {
        // Fires only the exact turn a damaged ship crosses to full HP --
        // same as the desktop's own _toast_completed_repairs.
        toasts.push(`${shipLabel(s.kind, s.id)} repaired`);
      }
    }
    battleLogWatermark = 0;
    attackToastedShipIds = new Set();
    attackPausedShipIds = new Set();
    maybeStartAiTurn();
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
          `${shipLabel(entry.attacker_kind, entry.attacker_id)} attacks ${shipLabel(entry.defender_kind, entry.defender_id)}!`,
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
      const attackerInfo = { kind: sunkEntry.attacker_kind, id: sunkEntry.attacker_id };
      const defenderInfo = { kind: sunkEntry.defender_kind, id: sunkEntry.defender_id };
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
        pendingAttackMessage = `${shipLabel(entry.defender_kind, entry.defender_id)} is under attack!`;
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

  function toggleSubmarineUnderCursor() {
    if (!lastMouse) return;
    const [q, r] = screenToHex(lastMouse.x, lastMouse.y);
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

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  canvas.addEventListener("mousedown", (e) => {
    lastMouse = { x: e.offsetX, y: e.offsetY };

    if (helpOpen) {
      helpOpen = false;
      redraw();
      return;
    }
    if (e.button === 0 && scoreboard.pointInFlag(canvas, e.offsetX, e.offsetY)) {
      maybeOpenSurrenderConfirm();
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
    if (e.button === 2) {
      panning = { lastX: e.offsetX, lastY: e.offsetY };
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
    if (aiTurnIter || isRemoteTurnActive()) return;
    if (pendingTurnReport) {
      dismissTurnReport();
      return;
    }
    if (pendingSubContact) {
      dismissSubContact();
      return;
    }
    if (battle || drag) return;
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
    if (tile && tile.is_port && portOwner === snap.turn.current_player) {
      selectedPort = selectedPort && selectedPort[0] === q && selectedPort[1] === r ? null : [q, r];
      redraw();
    }
  });

  canvas.addEventListener("mousemove", (e) => {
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

  canvas.addEventListener("mouseup", (e) => {
    if (scoreboardDrag) {
      scoreboardDrag = null;
      return;
    }
    if (timerDrag) {
      timerDrag = null;
      return;
    }
    if (e.button === 2) {
      panning = null;
      return;
    }
    if (e.button !== 0) return;
    if (drag) commitDrag();
  });

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    camera.zoomAt(e.offsetX, e.offsetY, e.deltaY < 0 ? ZOOM_STEP : 1 / ZOOM_STEP);
    redraw();
  });

  window.addEventListener("keydown", (e) => {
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
    if (pendingTurnReport) {
      dismissTurnReport();
      return;
    }
    if (pendingSubContact) {
      dismissSubContact();
      return;
    }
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

  window.addEventListener("resize", () => redraw());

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
