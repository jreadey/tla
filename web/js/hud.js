// HUD overlays: scoreboard, stopwatch timer, toasts, and the generic
// "centered message box" overlays (sunk/sub-contact/attack-pause/
// surrender/after-action-report), plus the help screen and the
// read-only port panel. Screen-space only (no world camera involved,
// except the stopwatch's one-time corner-placement heuristic and the
// port panel's world-space highlight, both of which take `camera`/
// `hexSize` explicitly). Ported from tla/rendering/game_view.py's own
// HUD drawing methods and constants -- geometry is simplified where
// faithfully reproducing Arcade's exact pixel layout wasn't worth the
// extra code (colors, sizes, and behavior are kept faithful; the
// desktop's bottom-up panel coordinates are reframed here as plain
// top-left {left, top, width, height} boxes, Canvas's native convention).

import { axialToPixel } from "./hexgrid.js";
import {
  PLAYER_COLORS,
  rgb,
  rgba,
  SCOREBOARD_BG,
  SCOREBOARD_HEADER_BG,
  SCOREBOARD_FLAG_COLOR,
  SCOREBOARD_FLAG_POLE_COLOR,
  SCOREBOARD_FLAG_HOVER_BG,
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
  TOAST_SECONDS,
  HELP_FADE,
  HELP_PANEL_BG,
  HELP_PANEL_BORDER,
  HELP_TEXT,
  HELP_FOOTER,
  PORT_PANEL_BG,
  TOOLTIP_BG,
  TEXT_WHITE,
} from "./colors.js";
import { drawShipGlyph } from "./ship_glyphs.js";

// Default labels wherever a caller doesn't supply real player handles
// (solo-vs-AI play, or an older multiplayer link that predates the
// hand-off contract's playerAName/playerBName params -- see main.js).
export const DEFAULT_PLAYER_LABELS = { 1: "Player A", 2: "Player B" };

const SCOREBOARD_WIDTH = 230;
const SCOREBOARD_HEADER_HEIGHT = 26;
const SCOREBOARD_LINE_HEIGHT = 20;
const SCOREBOARD_PADDING = 10;
const SCOREBOARD_MARGIN = 14;
const SCOREBOARD_LABEL_COL_WIDTH = 55;
const SCOREBOARD_FLAG_SIZE = 16;
// Fixed offset rather than measuring "Scoreboard"'s rendered text width --
// it's a constant string, and there's plenty of slack before the toggle
// button on the header's other end either way.
const SCOREBOARD_FLAG_LEFT = 135;
const SCOREBOARD_TOGGLE_SIZE = 16;
const SCOREBOARD_ROWS = ["Ships", "Lost", "HP"];
// "Details" row -- a "View" button per player, opening that player's
// scrollable ship-details modal (see game.js's own shipDetailsOpen and
// drawShipDetailsOverlay just below). Button geometry only -- the row's
// own label is drawn inline in Scoreboard.draw(), same as the plain
// stat rows just above it.
const SCOREBOARD_DETAILS_BUTTON_WIDTH = 64;
const SCOREBOARD_DETAILS_BUTTON_HEIGHT = 18;
const SCOREBOARD_DETAILS_BUTTON_BG = "rgba(60, 60, 60, 0.92)";
const SCOREBOARD_DETAILS_BUTTON_HOVER_BG = "rgba(85, 85, 85, 0.92)";

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

// Shortens `text` with a trailing ellipsis if it would overflow
// `maxWidth` under ctx's *currently set* font -- caller must set font
// before calling. Used wherever a user-supplied handle (unbounded
// length, unlike the fixed "Player A"/"Player B" labels it can replace)
// needs to fit a fixed-width column.
function fitText(ctx, text, maxWidth) {
  if (ctx.measureText(text).width <= maxWidth) return text;
  let truncated = text;
  while (truncated.length > 1 && ctx.measureText(`${truncated}…`).width > maxWidth) {
    truncated = truncated.slice(0, -1);
  }
  return `${truncated}…`;
}

function roundedRect(ctx, left, top, width, height, radius = 6) {
  ctx.beginPath();
  ctx.moveTo(left + radius, top);
  ctx.arcTo(left + width, top, left + width, top + height, radius);
  ctx.arcTo(left + width, top + height, left, top + height, radius);
  ctx.arcTo(left, top + height, left, top, radius);
  ctx.arcTo(left, top, left + width, top, radius);
  ctx.closePath();
}

// ---------------------------------------------------------------------
// Scoreboard: ship counts/losses/HP per side, draggable, plus the
// surrender flag. Ship/lost/HP counts are explicitly *not* fog-of-war
// hidden on the desktop (kind/count/alive-or-sunk is public knowledge;
// only position is hidden) -- same here.
// ---------------------------------------------------------------------
export class Scoreboard {
  constructor() {
    this.pos = null; // {left, top} -- lazily defaulted top-right, draggable after
    // Collapsed: header strip only (title, flag, toggle) -- no stat rows.
    // For small window sizes where the full panel takes up too much room
    // (see also web/js/game.js's SCALE_TO_WINDOW experiment).
    this.collapsed = false;
  }

  height() {
    if (this.collapsed) return SCOREBOARD_HEADER_HEIGHT;
    // 3 stat rows (Ships/Lost/HP) + 1 Details row.
    return SCOREBOARD_HEADER_HEIGHT + SCOREBOARD_PADDING + SCOREBOARD_LINE_HEIGHT * 4;
  }

  geometry(canvas) {
    const width = SCOREBOARD_WIDTH;
    const height = this.height();
    if (!this.pos) {
      this.pos = { left: canvas.width - width - SCOREBOARD_MARGIN, top: SCOREBOARD_MARGIN };
    }
    const left = clamp(this.pos.left, 0, Math.max(canvas.width - width, 0));
    const top = clamp(this.pos.top, 0, Math.max(canvas.height - height, 0));
    this.pos = { left, top };
    return { left, top, width, height };
  }

  pointIn(canvas, x, y) {
    const g = this.geometry(canvas);
    return x >= g.left && x <= g.left + g.width && y >= g.top && y <= g.top + g.height;
  }

  // Flag and toggle both live in the header strip now (not a dedicated
  // row of their own), so their rects only ever depend on g.left/g.top,
  // never g.height -- safe to compute regardless of collapsed state.
  flagRect(canvas) {
    const g = this.geometry(canvas);
    const iconLeft = g.left + SCOREBOARD_FLAG_LEFT;
    const iconTop = g.top + (SCOREBOARD_HEADER_HEIGHT - SCOREBOARD_FLAG_SIZE) / 2;
    return { left: iconLeft, top: iconTop, width: SCOREBOARD_FLAG_SIZE, height: SCOREBOARD_FLAG_SIZE };
  }

  pointInFlag(canvas, x, y) {
    const r = this.flagRect(canvas);
    return x >= r.left && x <= r.left + r.width && y >= r.top && y <= r.top + r.height;
  }

  toggleRect(canvas) {
    const g = this.geometry(canvas);
    const iconLeft = g.left + g.width - SCOREBOARD_PADDING - SCOREBOARD_TOGGLE_SIZE;
    const iconTop = g.top + (SCOREBOARD_HEADER_HEIGHT - SCOREBOARD_TOGGLE_SIZE) / 2;
    return { left: iconLeft, top: iconTop, width: SCOREBOARD_TOGGLE_SIZE, height: SCOREBOARD_TOGGLE_SIZE };
  }

  pointInToggle(canvas, x, y) {
    const r = this.toggleRect(canvas);
    return x >= r.left && x <= r.left + r.width && y >= r.top && y <= r.top + r.height;
  }

  // `player` is 1 or 2 (PLAYER_A/PLAYER_B) -- the Details row's own
  // "View" button for that column. Only meaningful (and only drawn)
  // while expanded, same as the stat rows above it.
  detailsButtonRect(canvas, player) {
    const g = this.geometry(canvas);
    const valueColWidth = (g.width - SCOREBOARD_LABEL_COL_WIDTH) / 2;
    const colCenter =
      g.left + SCOREBOARD_LABEL_COL_WIDTH + valueColWidth * (player === 1 ? 0.5 : 1.5);
    const headerY = g.top + SCOREBOARD_HEADER_HEIGHT + SCOREBOARD_PADDING / 2;
    const rowY = headerY + SCOREBOARD_LINE_HEIGHT * 0.5 + SCOREBOARD_LINE_HEIGHT * 3;
    return {
      left: colCenter - SCOREBOARD_DETAILS_BUTTON_WIDTH / 2,
      top: rowY - SCOREBOARD_DETAILS_BUTTON_HEIGHT / 2,
      width: SCOREBOARD_DETAILS_BUTTON_WIDTH,
      height: SCOREBOARD_DETAILS_BUTTON_HEIGHT,
    };
  }

  pointInDetailsButton(canvas, player, x, y) {
    if (this.collapsed) return false;
    const r = this.detailsButtonRect(canvas, player);
    return x >= r.left && x <= r.left + r.width && y >= r.top && y <= r.top + r.height;
  }

  toggle() {
    this.collapsed = !this.collapsed;
  }

  drag(dx, dy) {
    if (!this.pos) return;
    this.pos = { left: this.pos.left + dx, top: this.pos.top + dy };
  }

  draw(ctx, canvas, { shipCounts, lostCounts, hpTotals, flagHovered, toggleHovered, detailsHoveredPlayer = null, labels = DEFAULT_PLAYER_LABELS }) {
    const g = this.geometry(canvas);
    ctx.fillStyle = SCOREBOARD_BG;
    roundedRect(ctx, g.left, g.top, g.width, g.height);
    ctx.fill();
    ctx.fillStyle = SCOREBOARD_HEADER_BG;
    ctx.fillRect(g.left, g.top, g.width, SCOREBOARD_HEADER_HEIGHT);

    ctx.textBaseline = "middle";
    ctx.font = "bold 13px sans-serif";
    ctx.fillStyle = TEXT_WHITE;
    ctx.textAlign = "left";
    ctx.fillText("Scoreboard", g.left + SCOREBOARD_PADDING, g.top + SCOREBOARD_HEADER_HEIGHT / 2);

    if (flagHovered) {
      const r = this.flagRect(canvas);
      ctx.fillStyle = SCOREBOARD_FLAG_HOVER_BG;
      ctx.fillRect(r.left - 3, r.top - 3, r.width + 6, r.height + 6);
    }
    this._drawFlag(ctx, this.flagRect(canvas));

    if (toggleHovered) {
      const r = this.toggleRect(canvas);
      ctx.fillStyle = SCOREBOARD_FLAG_HOVER_BG;
      ctx.fillRect(r.left - 3, r.top - 3, r.width + 6, r.height + 6);
    }
    this._drawToggle(ctx, this.toggleRect(canvas));

    if (this.collapsed) return;

    const valueColWidth = (g.width - SCOREBOARD_LABEL_COL_WIDTH) / 2;
    const colCenters = [
      g.left + SCOREBOARD_LABEL_COL_WIDTH + valueColWidth * 0.5,
      g.left + SCOREBOARD_LABEL_COL_WIDTH + valueColWidth * 1.5,
    ];
    const headerY = g.top + SCOREBOARD_HEADER_HEIGHT + SCOREBOARD_PADDING / 2;
    ctx.textAlign = "center";
    ctx.font = "bold 12px sans-serif";
    // A user handle (unlike the fixed "Player A"/"Player B" default) has
    // no guaranteed length -- fit it to the column rather than letting it
    // overflow into its neighbor.
    const headerMaxWidth = valueColWidth - 6;
    ctx.fillStyle = rgb(PLAYER_COLORS[1]);
    ctx.fillText(fitText(ctx, labels[1], headerMaxWidth), colCenters[0], headerY);
    ctx.fillStyle = rgb(PLAYER_COLORS[2]);
    ctx.fillText(fitText(ctx, labels[2], headerMaxWidth), colCenters[1], headerY);

    const rowsTop = headerY + SCOREBOARD_LINE_HEIGHT * 0.5;
    const values = [
      [shipCounts[1], shipCounts[2]],
      [lostCounts[1], lostCounts[2]],
      [hpTotals[1], hpTotals[2]],
    ];
    ctx.font = "12px sans-serif";
    SCOREBOARD_ROWS.forEach((label, i) => {
      const y = rowsTop + SCOREBOARD_LINE_HEIGHT * i;
      ctx.textAlign = "left";
      ctx.fillStyle = "rgb(200, 200, 200)";
      ctx.fillText(label, g.left + SCOREBOARD_PADDING, y);
      ctx.textAlign = "center";
      ctx.fillStyle = rgb(PLAYER_COLORS[1]);
      ctx.fillText(String(values[i][0]), colCenters[0], y);
      ctx.fillStyle = rgb(PLAYER_COLORS[2]);
      ctx.fillText(String(values[i][1]), colCenters[1], y);
    });

    const detailsY = rowsTop + SCOREBOARD_LINE_HEIGHT * 3;
    ctx.textAlign = "left";
    ctx.fillStyle = "rgb(200, 200, 200)";
    ctx.fillText("Details", g.left + SCOREBOARD_PADDING, detailsY);
    for (const player of [1, 2]) {
      const r = this.detailsButtonRect(canvas, player);
      ctx.fillStyle = detailsHoveredPlayer === player ? SCOREBOARD_DETAILS_BUTTON_HOVER_BG : SCOREBOARD_DETAILS_BUTTON_BG;
      roundedRect(ctx, r.left, r.top, r.width, r.height, 3);
      ctx.fill();
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = "11px sans-serif";
      ctx.fillStyle = TEXT_WHITE;
      ctx.fillText("View", r.left + r.width / 2, r.top + r.height / 2);
    }
    ctx.textBaseline = "middle";
    ctx.font = "12px sans-serif";
  }

  _drawFlag(ctx, rect) {
    const { left, top, width, height } = rect;
    ctx.strokeStyle = SCOREBOARD_FLAG_POLE_COLOR;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(left, top + height);
    ctx.lineTo(left, top);
    ctx.stroke();
    ctx.fillStyle = SCOREBOARD_FLAG_COLOR;
    ctx.beginPath();
    ctx.moveTo(left, top);
    ctx.lineTo(left + width * 0.75, top + height * 0.2);
    ctx.lineTo(left, top + height * 0.4);
    ctx.closePath();
    ctx.fill();
  }

  // A small outlined box with a minus (collapse) or plus (expand) glyph
  // -- hand-drawn lines rather than a text character, matching the
  // flag's own vector-drawn style rather than relying on font rendering.
  _drawToggle(ctx, rect) {
    const { left, top, width, height } = rect;
    ctx.strokeStyle = SCOREBOARD_FLAG_POLE_COLOR;
    ctx.lineWidth = 1.5;
    roundedRect(ctx, left, top, width, height, 2);
    ctx.stroke();
    const cx = left + width / 2;
    const cy = top + height / 2;
    const arm = width * 0.3;
    ctx.beginPath();
    ctx.moveTo(cx - arm, cy);
    ctx.lineTo(cx + arm, cy);
    if (this.collapsed) {
      ctx.moveTo(cx, cy - arm);
      ctx.lineTo(cx, cy + arm);
    }
    ctx.stroke();
  }
}

// ---------------------------------------------------------------------
// Stopwatch turn timer -- analog clock face, hand sweeps clockwise from
// 12 back to 12 as time runs out. Draggable; defaults to whichever
// screen corner (other than top-right, the scoreboard's) sits farthest
// from every port on the map.
// ---------------------------------------------------------------------
const TIMER_RADIUS = 17;
const TIMER_MARGIN = 14;
const TIMER_WARNING_SECONDS = 10;
const TIMER_URGENT_SECONDS = 5;
const TIMER_NORMAL_COLOR = [255, 255, 255];
const TIMER_WARNING_COLOR = [230, 170, 40];
const TIMER_URGENT_COLOR = [220, 60, 60];

export class StopwatchTimer {
  constructor() {
    this.pos = null; // {left, top}
    this.remaining = null;
    this.total = null;
  }

  start(totalSeconds) {
    if (totalSeconds > 0) {
      this.remaining = totalSeconds;
      this.total = totalSeconds;
    } else {
      this.remaining = null;
      this.total = null;
    }
  }

  clear() {
    this.remaining = null;
    this.total = null;
  }

  // Returns true the instant time runs out (caller should force-end the
  // movement phase), false otherwise. `paused` mirrors the desktop's
  // _turn_timer_paused -- true while any blocking modal is up.
  tick(dt, paused) {
    if (this.remaining == null || paused) return false;
    this.remaining -= dt;
    if (this.remaining <= 0) {
      this.clear();
      return true;
    }
    return false;
  }

  _defaultPos(canvas, portScreenPoints) {
    const diameter = TIMER_RADIUS * 2;
    if (!portScreenPoints.length) {
      return { left: canvas.width / 2 - TIMER_RADIUS, top: TIMER_MARGIN * 3 };
    }
    const inset = SCOREBOARD_MARGIN + TIMER_RADIUS;
    const candidates = {
      top_left: [inset, inset],
      bottom_left: [inset, canvas.height - inset],
      bottom_right: [canvas.width - inset, canvas.height - inset],
    };
    let best = null;
    let bestScore = -Infinity;
    for (const center of Object.values(candidates)) {
      const minDist = Math.min(
        ...portScreenPoints.map(([px, py]) => Math.hypot(center[0] - px, center[1] - py)),
      );
      if (minDist > bestScore) {
        bestScore = minDist;
        best = center;
      }
    }
    return { left: best[0] - TIMER_RADIUS, top: best[1] - TIMER_RADIUS };
  }

  geometry(canvas, portScreenPoints) {
    const diameter = TIMER_RADIUS * 2;
    if (!this.pos) {
      this.pos = this._defaultPos(canvas, portScreenPoints);
    }
    const left = clamp(this.pos.left, 0, Math.max(canvas.width - diameter, 0));
    const top = clamp(this.pos.top, 0, Math.max(canvas.height - diameter, 0));
    this.pos = { left, top };
    return { left, top, width: diameter, height: diameter };
  }

  pointIn(canvas, portScreenPoints, x, y) {
    const g = this.geometry(canvas, portScreenPoints);
    return x >= g.left && x <= g.left + g.width && y >= g.top && y <= g.top + g.height;
  }

  drag(dx, dy) {
    if (!this.pos) return;
    this.pos = { left: this.pos.left + dx, top: this.pos.top + dy };
  }

  draw(ctx, canvas, portScreenPoints) {
    if (this.remaining == null || !this.total) return;
    const remaining = Math.max(0, this.remaining);
    let color = TIMER_NORMAL_COLOR;
    if (remaining <= TIMER_URGENT_SECONDS) color = TIMER_URGENT_COLOR;
    else if (remaining <= TIMER_WARNING_SECONDS) color = TIMER_WARNING_COLOR;

    const sweptFraction = 1 - remaining / this.total;
    const g = this.geometry(canvas, portScreenPoints);
    const cx = g.left + TIMER_RADIUS;
    const cy = g.top + TIMER_RADIUS;

    if (sweptFraction > 0) {
      // 12 o'clock is "up" (negative-Y in canvas space); sweep clockwise.
      const startAngle = -Math.PI / 2;
      const endAngle = startAngle + sweptFraction * Math.PI * 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, TIMER_RADIUS, startAngle, endAngle);
      ctx.closePath();
      ctx.fillStyle = rgba(color, 0.5);
      ctx.fill();
    }
    ctx.beginPath();
    ctx.arc(cx, cy, TIMER_RADIUS, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.4)";
    ctx.lineWidth = 2;
    ctx.stroke();

    const handAngle = -Math.PI / 2 + sweptFraction * Math.PI * 2;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + TIMER_RADIUS * Math.cos(handAngle), cy + TIMER_RADIUS * Math.sin(handAngle));
    ctx.strokeStyle = rgb(color);
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}

export function portScreenPoints(camera, boardTiles, hexSize) {
  return boardTiles
    .filter((t) => t.is_port)
    .map((t) => camera.worldToScreen(...axialToPixel(t.coord[0], t.coord[1], hexSize)));
}

// ---------------------------------------------------------------------
// Toasts: non-blocking, stacked top-right (below the scoreboard's usual
// spot -- see draw()'s own top offset), each fading out after
// TOAST_SECONDS.
// ---------------------------------------------------------------------
export class Toasts {
  constructor() {
    this.items = []; // {text, remaining}
  }

  push(text) {
    this.items.push({ text, remaining: TOAST_SECONDS });
  }

  tick(dt) {
    this.items = this.items.filter((t) => (t.remaining -= dt) > 0);
  }

  draw(ctx, canvas, topOffset) {
    const width = 260;
    const height = 26;
    const margin = 10;
    let y = topOffset;
    ctx.font = "12px sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    for (const toast of this.items) {
      const alpha = Math.min(1, toast.remaining / 1.0);
      const left = canvas.width - width - margin;
      ctx.fillStyle = TOAST_BG;
      roundedRect(ctx, left, y, width, height, 4);
      ctx.fill();
      ctx.strokeStyle = TOAST_BORDER;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.fillStyle = TEXT_WHITE;
      ctx.fillText(toast.text, left + 10, y + height / 2, width - 20);
      ctx.restore();
      y += height + 6;
    }
  }
}

// ---------------------------------------------------------------------
// Generic centered message box -- sunk/sub-contact/attack-pause/
// surrender/after-action-report all use this same shape, just different
// colors and line content.
// ---------------------------------------------------------------------
export function drawMessageBox(ctx, canvas, lines, { bg, border, width = 420 }) {
  const lineHeight = 22;
  const padding = 18;
  const height = padding * 2 + lineHeight * lines.length;
  const left = (canvas.width - width) / 2;
  const top = (canvas.height - height) / 2;
  ctx.fillStyle = bg;
  roundedRect(ctx, left, top, width, height, 8);
  ctx.fill();
  ctx.strokeStyle = border;
  ctx.lineWidth = 2;
  roundedRect(ctx, left, top, width, height, 8);
  ctx.stroke();
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  lines.forEach((line, i) => {
    ctx.font = i === 0 ? "bold 16px sans-serif" : "13px sans-serif";
    ctx.fillStyle = TEXT_WHITE;
    ctx.fillText(line, canvas.width / 2, top + padding + lineHeight * i + lineHeight / 2);
  });
  return { left, top, width, height };
}

export function drawDimOverlay(ctx, canvas, color) {
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}

// ---------------------------------------------------------------------
// Help screen -- page 0: controls reference. Page 1: unit stats table,
// built from the live `ship_stats` config so a --config override is
// reflected, same as the desktop.
// ---------------------------------------------------------------------
export const HELP_CONTROLS_LINES = [
  "MOVING & CAMERA",
  "  Drag your own ship, release to move it",
  "  Drag empty water: pan    Mouse wheel / pinch: zoom",
  "",
  "TURNS & COMBAT",
  "  Enter: end your move phase, or continue a battle round",
  "  Escape: retreat from a battle, cancel a drag, or close a panel",
  "  Move a ship onto an enemy ship to attack it",
  "  T: surface/submerge a hovered submarine (before it moves this turn)",
  "  (or double-click/double-tap the submarine itself)",
  "",
  "PORTS & WINNING",
  "  Click any port (yours or the enemy's) to spy on its dry dock",
  "  (tap it again, the x in its corner, or Escape, to close it)",
  "  After ending your move, pick what each free dry dock builds next",
  "  Capture an enemy port by moving a ship onto it",
  "  Win by sinking the enemy's whole fleet, or by holding every port",
  "  on the map for one full turn running",
  "",
  "OTHER",
  "  Q, or the flag icon by the scoreboard: surrender",
  "  H: toggle this help screen    Left/Right: switch page",
  "  The button bar at the bottom mirrors every action -- no keyboard needed",
];

const HELP_UNITS_COLUMNS = ["Cost", "HP", "Attack", "ASW"];
const SHIP_KIND_LABELS = {
  battleship: "Battleship",
  carrier: "Carrier",
  cruiser: "Cruiser",
  destroyer: "Destroyer",
  submarine: "Submarine",
  patrol_boat: "Patrol Boat",
};

export function drawHelpOverlay(ctx, canvas, page, shipStats, combatConfig) {
  drawDimOverlay(ctx, canvas, HELP_FADE);
  const width = 640;
  const height = 520;
  const padding = 24;
  const left = (canvas.width - width) / 2;
  const top = (canvas.height - height) / 2;
  ctx.fillStyle = HELP_PANEL_BG;
  roundedRect(ctx, left, top, width, height, 10);
  ctx.fill();
  ctx.strokeStyle = HELP_PANEL_BORDER;
  ctx.lineWidth = 2;
  roundedRect(ctx, left, top, width, height, 10);
  ctx.stroke();

  ctx.textAlign = "center";
  ctx.font = "bold 20px sans-serif";
  ctx.fillStyle = TEXT_WHITE;
  ctx.fillText(page === 0 ? "Controls" : "Units", canvas.width / 2, top + padding + 10);

  if (page === 0) {
    ctx.textAlign = "left";
    ctx.font = "13px monospace";
    ctx.fillStyle = HELP_TEXT;
    let y = top + padding + 50;
    for (const line of HELP_CONTROLS_LINES) {
      ctx.fillText(line, left + padding, y);
      y += 20;
    }
  } else {
    const rowHeight = 46;
    const iconColWidth = 60;
    const nameColWidth = 160;
    const statColWidth = (width - padding * 2 - iconColWidth - nameColWidth) / HELP_UNITS_COLUMNS.length;
    let y = top + padding + 50;
    ctx.font = "bold 12px sans-serif";
    ctx.fillStyle = HELP_FOOTER;
    ctx.textAlign = "left";
    let x = left + padding + iconColWidth + nameColWidth;
    for (const col of HELP_UNITS_COLUMNS) {
      ctx.textAlign = "center";
      ctx.fillText(col, x + statColWidth / 2, y);
      x += statColWidth;
    }
    y += 26;
    for (const [kind, label] of Object.entries(SHIP_KIND_LABELS)) {
      const stats = shipStats[kind];
      if (!stats) continue;
      const rowCenterY = y + rowHeight / 2;
      drawShipGlyph(
        ctx,
        [left + padding + iconColWidth / 2, rowCenterY],
        16,
        kind,
        "rgb(200, 200, 200)",
        {},
      );
      ctx.textAlign = "left";
      ctx.font = "13px sans-serif";
      ctx.fillStyle = TEXT_WHITE;
      ctx.fillText(label, left + padding + iconColWidth, rowCenterY + 4);
      const values = [stats.cost, stats.hp, stats.damage, stats.asw];
      let cx = left + padding + iconColWidth + nameColWidth;
      ctx.textAlign = "center";
      for (const value of values) {
        ctx.fillText(String(value), cx + statColWidth / 2, rowCenterY + 4);
        cx += statColWidth;
      }
      y += rowHeight;
    }

    // Read live off the game's own combat config (not hardcoded), same
    // reasoning as the stats table above -- stays correct under a dev
    // config that overrides these.
    const amount = combatConfig?.ac_bonus_amount ?? 1;
    const radius = combatConfig?.ac_bonus_radius ?? 2;
    ctx.textAlign = "left";
    ctx.font = "12px sans-serif";
    ctx.fillStyle = HELP_FOOTER;
    ctx.fillText(
      `Each carrier adds +${amount} to any friendly battle within ${radius} hexes`,
      left + padding,
      y + 16,
    );
    ctx.fillText("(no bonus against a submerged submarine).", left + padding, y + 34);
    ctx.fillText(
      "ASW is the attack value used instead of Attack against a submerged submarine.",
      left + padding,
      y + 56,
    );
  }

  ctx.textAlign = "center";
  ctx.font = "12px sans-serif";
  ctx.fillStyle = HELP_FOOTER;
  ctx.fillText("H or Esc: close    <-/-> : switch page", canvas.width / 2, top + height - padding);
}

// ---------------------------------------------------------------------
// Intro overlay -- training mode's welcome screen (see game.js's own
// introOpen/wrapIntroLines). Same dim-then-centered-panel chrome as
// drawHelpOverlay just above, reusing its colors; `lines` is already
// wrapped (and paragraph-separated with blank entries) by the caller,
// same contract drawMessageBox's callers already follow for a long
// training-mode string.
// ---------------------------------------------------------------------
export function drawIntroOverlay(ctx, canvas, lines) {
  drawDimOverlay(ctx, canvas, HELP_FADE);
  const width = 640;
  const padding = 24;
  const lineHeight = 20;
  const titleAreaHeight = 50;
  const footerAreaHeight = 36;
  const height = Math.min(
    canvas.height - 40,
    padding * 2 + titleAreaHeight + lineHeight * lines.length + footerAreaHeight,
  );
  const left = (canvas.width - width) / 2;
  const top = (canvas.height - height) / 2;
  ctx.fillStyle = HELP_PANEL_BG;
  roundedRect(ctx, left, top, width, height, 10);
  ctx.fill();
  ctx.strokeStyle = HELP_PANEL_BORDER;
  ctx.lineWidth = 2;
  roundedRect(ctx, left, top, width, height, 10);
  ctx.stroke();

  ctx.textAlign = "center";
  ctx.font = "bold 20px sans-serif";
  ctx.fillStyle = TEXT_WHITE;
  ctx.fillText("Welcome to Task Force", canvas.width / 2, top + padding + 10);

  ctx.textAlign = "left";
  ctx.font = "13px sans-serif";
  ctx.fillStyle = HELP_TEXT;
  let y = top + padding + titleAreaHeight;
  for (const line of lines) {
    ctx.fillText(line, left + padding, y);
    y += lineHeight;
  }

  ctx.textAlign = "center";
  ctx.font = "12px sans-serif";
  ctx.fillStyle = HELP_FOOTER;
  ctx.fillText("Tap anywhere, or press any key, to begin", canvas.width / 2, top + height - padding);
}

// ---------------------------------------------------------------------
// Ship-details modal -- a scrollable per-player list of every live
// ship's callsign and current/undamaged HP ("BB1 8/12"), opened from
// the scoreboard's own "Details" row (see Scoreboard.detailsButtonRect).
// Scroll position (`scroll`) is a whole-row offset into `rows`, not a
// pixel offset, so every visible row is always drawn complete, never
// clipped -- same approach as the desktop's own _draw_ship_details_
// overlay.
// ---------------------------------------------------------------------
export const SHIP_DETAILS_VISIBLE_ROWS = 16;
export const SHIP_DETAILS_ROWS_PER_SCROLL_NOTCH = 3;
const SHIP_DETAILS_PANEL_WIDTH = 360;
const SHIP_DETAILS_PANEL_PADDING = 20;
const SHIP_DETAILS_TITLE_AREA_HEIGHT = 40;
const SHIP_DETAILS_FOOTER_AREA_HEIGHT = 30;
const SHIP_DETAILS_ROW_HEIGHT = 22;

export function drawShipDetailsOverlay(ctx, canvas, { player, playerLabel, rows, scroll }) {
  drawDimOverlay(ctx, canvas, HELP_FADE);
  const width = SHIP_DETAILS_PANEL_WIDTH;
  const height =
    SHIP_DETAILS_PANEL_PADDING * 2
    + SHIP_DETAILS_TITLE_AREA_HEIGHT
    + SHIP_DETAILS_ROW_HEIGHT * SHIP_DETAILS_VISIBLE_ROWS
    + SHIP_DETAILS_FOOTER_AREA_HEIGHT;
  const left = (canvas.width - width) / 2;
  const top = (canvas.height - height) / 2;
  ctx.fillStyle = HELP_PANEL_BG;
  roundedRect(ctx, left, top, width, height, 10);
  ctx.fill();
  ctx.strokeStyle = HELP_PANEL_BORDER;
  ctx.lineWidth = 2;
  roundedRect(ctx, left, top, width, height, 10);
  ctx.stroke();

  ctx.textAlign = "center";
  ctx.font = "bold 16px sans-serif";
  ctx.fillStyle = rgb(PLAYER_COLORS[player]);
  ctx.fillText(`${playerLabel} Ships`, canvas.width / 2, top + SHIP_DETAILS_PANEL_PADDING + 10);

  const visible = rows.slice(scroll, scroll + SHIP_DETAILS_VISIBLE_ROWS);
  ctx.textAlign = "left";
  ctx.font = "13px monospace";
  ctx.fillStyle = HELP_TEXT;
  let y = top + SHIP_DETAILS_PANEL_PADDING + SHIP_DETAILS_TITLE_AREA_HEIGHT;
  for (const line of visible) {
    ctx.fillText(line, left + SHIP_DETAILS_PANEL_PADDING, y);
    y += SHIP_DETAILS_ROW_HEIGHT;
  }

  ctx.textAlign = "center";
  ctx.font = "12px sans-serif";
  ctx.fillStyle = HELP_FOOTER;
  const footer = rows.length
    ? `Showing ${scroll + 1}-${scroll + visible.length} of ${rows.length}    Wheel: scroll    Esc or tap: close`
    : "No ships remaining    Esc or tap: close";
  ctx.fillText(footer, canvas.width / 2, top + height - SHIP_DETAILS_PANEL_PADDING);
}

// ---------------------------------------------------------------------
// Read-only port panel -- a port's current build-in-progress, centered
// at the bottom of the screen. Fixed screen position, independent of the
// port's actual map location (same as the desktop).
// ---------------------------------------------------------------------
const PORT_PANEL_MARGIN = 14;
const PORT_PANEL_ICON_ROW_HEIGHT = 92;
const PORT_PANEL_HEADER_HEIGHT = 30;
const PORT_PANEL_MIN_WIDTH = 230;
const PORT_PANEL_CLOSE_SIZE = 16;
const PORT_PANEL_CLOSE_PADDING = 8;

export function portPanelGeometry(canvas) {
  const width = PORT_PANEL_MIN_WIDTH;
  const height = PORT_PANEL_MARGIN + PORT_PANEL_HEADER_HEIGHT + PORT_PANEL_ICON_ROW_HEIGHT;
  const left = (canvas.width - width) / 2;
  const top = canvas.height - PORT_PANEL_MARGIN - height;
  return { left, top, width, height };
}

export function pointInPortPanel(canvas, x, y) {
  const g = portPanelGeometry(canvas);
  return x >= g.left && x <= g.left + g.width && y >= g.top && y <= g.top + g.height;
}

// Small "x" in the panel's header, top-right -- tapping the port's own
// hex again (or Escape, on a keyboard) already closes this panel, but
// neither is discoverable on a touch device with the panel's info
// covering the port itself, so this is the explicit, visible affordance.
// Same corner/size convention as the scoreboard's own collapse toggle.
export function portPanelCloseRect(canvas) {
  const g = portPanelGeometry(canvas);
  const left = g.left + g.width - PORT_PANEL_CLOSE_PADDING - PORT_PANEL_CLOSE_SIZE;
  const top = g.top + (PORT_PANEL_HEADER_HEIGHT - PORT_PANEL_CLOSE_SIZE) / 2;
  return { left, top, width: PORT_PANEL_CLOSE_SIZE, height: PORT_PANEL_CLOSE_SIZE };
}

export function pointInPortPanelClose(canvas, x, y) {
  const r = portPanelCloseRect(canvas);
  return x >= r.left && x <= r.left + r.width && y >= r.top && y <= r.top + r.height;
}

// `status` is a tla.production.PortStatus-shaped object (see
// tla.web_bridge.turn_dict's "port_status" key) -- works for any port,
// friendly or enemy (see tla.production.port_status's own docstring on
// why showing it isn't a visibility violation). `isOwn` picks the
// title/accent; caller derives it from whichever seat is actually
// looking (see game.js's displayPlayer()).
export function drawPortPanel(ctx, canvas, status, isOwn, { closeHovered = false } = {}) {
  const g = portPanelGeometry(canvas);
  const accent = rgb(PLAYER_COLORS[status.controller]);
  ctx.fillStyle = PORT_PANEL_BG;
  roundedRect(ctx, g.left, g.top, g.width, g.height, 8);
  ctx.fill();
  ctx.fillStyle = accent;
  ctx.fillRect(g.left, g.top, g.width, 4);
  ctx.textAlign = "center";
  ctx.font = "bold 13px sans-serif";
  ctx.fillStyle = TEXT_WHITE;
  ctx.fillText(
    isOwn ? "Port Production" : "Enemy Port (spy)",
    g.left + g.width / 2,
    g.top + PORT_PANEL_HEADER_HEIGHT / 2 + PORT_PANEL_MARGIN / 2,
  );

  const closeRect = portPanelCloseRect(canvas);
  if (closeHovered) {
    ctx.fillStyle = SCOREBOARD_FLAG_HOVER_BG;
    ctx.fillRect(closeRect.left - 3, closeRect.top - 3, closeRect.width + 6, closeRect.height + 6);
  }
  ctx.strokeStyle = SCOREBOARD_FLAG_POLE_COLOR;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(closeRect.left, closeRect.top);
  ctx.lineTo(closeRect.left + closeRect.width, closeRect.top + closeRect.height);
  ctx.moveTo(closeRect.left + closeRect.width, closeRect.top);
  ctx.lineTo(closeRect.left, closeRect.top + closeRect.height);
  ctx.stroke();

  const iconCenterY = g.top + PORT_PANEL_HEADER_HEIGHT + PORT_PANEL_ICON_ROW_HEIGHT / 2;
  ctx.font = "12px sans-serif";
  ctx.fillStyle = "rgb(200, 200, 200)";
  if (status.building != null) {
    drawShipGlyph(ctx, [g.left + g.width / 2, iconCenterY - 14], 24, status.building, accent, {});
    ctx.fillText(
      `${SHIP_KIND_LABELS[status.building] ?? status.building} -- ${status.points}/${status.building_cost}`,
      g.left + g.width / 2,
      iconCenterY + 30,
    );
  } else if (status.repairing_kind != null) {
    drawShipGlyph(ctx, [g.left + g.width / 2, iconCenterY - 14], 24, status.repairing_kind, accent, {});
    ctx.fillText(
      `Repairing -- ${status.repairing_hp}/${status.repairing_max_hp} HP`,
      g.left + g.width / 2,
      iconCenterY + 30,
    );
  } else {
    ctx.fillText("Idle", g.left + g.width / 2, iconCenterY + 30);
  }
}

// ---------------------------------------------------------------------
// Hover tooltip -- a hovered ship or port, mouse-anchored and screen-
// edge-aware (flips to whichever side/direction keeps it fully on
// screen), same shared box both cases use on the desktop (just
// different content and owner-colored top bar).
// ---------------------------------------------------------------------
const TOOLTIP_WIDTH = 170;
export const TOOLTIP_PADDING = 10;
const TOOLTIP_LINE_HEIGHT = 18;
const TOOLTIP_OFFSET = 16;
export const TOOLTIP_FONT = "12px sans-serif";

// `width` defaults to the normal, narrow tooltip -- training mode (see
// game.js's own trainingShipExplanation/trainingTerrainExplanation)
// passes a wider one so its own extra, wrapped explanation lines have
// room to breathe.
export function drawHoverTooltip(ctx, canvas, mouseX, mouseY, lines, barColorRgbString, { width = TOOLTIP_WIDTH } = {}) {
  const height = TOOLTIP_PADDING * 2 + TOOLTIP_LINE_HEIGHT * lines.length;
  let left = mouseX + TOOLTIP_OFFSET;
  if (left + width > canvas.width) left = mouseX - TOOLTIP_OFFSET - width;
  let top = mouseY + TOOLTIP_OFFSET;
  if (top + height > canvas.height) top = mouseY - TOOLTIP_OFFSET - height;

  ctx.fillStyle = TOOLTIP_BG;
  ctx.fillRect(left, top, width, height);
  ctx.fillStyle = barColorRgbString;
  ctx.fillRect(left, top, width, 4);

  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.font = TOOLTIP_FONT;
  ctx.fillStyle = TEXT_WHITE;
  lines.forEach((line, i) => {
    ctx.fillText(line, left + TOOLTIP_PADDING, top + TOOLTIP_PADDING + i * TOOLTIP_LINE_HEIGHT);
  });
}

// ---------------------------------------------------------------------
// Bottom button bar -- on-screen equivalents of the keyboard-only
// actions (T/Enter/Q/H), plus the battle Stay-and-Fight/Retreat and
// surrender Confirm/Cancel decisions, neither of which had any tap
// equivalent at all -- so a touch-only device (no physical keyboard)
// can fully play the game. Which buttons show is entirely game.js's own
// call (see buttonBarSpec there); this module only lays out, draws, and
// hit-tests an arbitrary row of labeled buttons along the bottom edge.
// `bottomOffset` shifts the whole row up (e.g. to clear the port panel,
// which also docks at the bottom) -- 0 leaves it at its usual resting
// place just above the screen edge.
// ---------------------------------------------------------------------
const BUTTON_HEIGHT = 44;
const BUTTON_GAP = 8;
const BUTTON_MAX_WIDTH = 160;
const BUTTON_MARGIN_BOTTOM = 14;
const BUTTON_BG = "rgba(25, 25, 25, 0.88)";
const BUTTON_BG_HOVER = "rgba(65, 65, 65, 0.92)";
const BUTTON_BG_DISABLED = "rgba(25, 25, 25, 0.5)";
const BUTTON_BORDER = "rgba(255, 255, 255, 0.35)";
const BUTTON_TEXT_DISABLED = "rgba(255, 255, 255, 0.4)";

export function buttonBarRects(canvas, buttons, bottomOffset = 0) {
  const n = buttons.length;
  const width = Math.min(canvas.width - BUTTON_GAP * 2, n * BUTTON_MAX_WIDTH + BUTTON_GAP * (n - 1));
  const buttonWidth = (width - BUTTON_GAP * (n - 1)) / n;
  const left = (canvas.width - width) / 2;
  const top = canvas.height - BUTTON_MARGIN_BOTTOM - BUTTON_HEIGHT - bottomOffset;
  return buttons.map((button, i) => ({
    ...button,
    left: left + i * (buttonWidth + BUTTON_GAP),
    top,
    width: buttonWidth,
    height: BUTTON_HEIGHT,
  }));
}

export function buttonBarIndexAt(canvas, buttons, bottomOffset, x, y) {
  return buttonBarRects(canvas, buttons, bottomOffset).findIndex(
    (r) => !r.disabled && x >= r.left && x <= r.left + r.width && y >= r.top && y <= r.top + r.height,
  );
}

export function drawButtonBar(ctx, canvas, buttons, { bottomOffset = 0, hoveredIndex = -1 } = {}) {
  const rects = buttonBarRects(canvas, buttons, bottomOffset);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = "bold 13px sans-serif";
  rects.forEach((r, i) => {
    ctx.fillStyle = r.disabled ? BUTTON_BG_DISABLED : i === hoveredIndex ? BUTTON_BG_HOVER : BUTTON_BG;
    roundedRect(ctx, r.left, r.top, r.width, r.height, 8);
    ctx.fill();
    ctx.strokeStyle = BUTTON_BORDER;
    ctx.lineWidth = 1.5;
    roundedRect(ctx, r.left, r.top, r.width, r.height, 8);
    ctx.stroke();
    ctx.fillStyle = r.disabled ? BUTTON_TEXT_DISABLED : TEXT_WHITE;
    ctx.fillText(r.label, r.left + r.width / 2, r.top + r.height / 2);
  });
}

// ---------------------------------------------------------------------
// Victory banner -- a big, translucent "<Player> wins!" watermark across
// the center of the final board, replacing the status bar's small
// corner text as the main "the game just ended" signal (user's own
// request: large and transparent, so the ending battle is still visible
// through it rather than hidden behind an opaque box the way the
// sunk/surrender/turn-report message boxes are). Font size is scaled to
// the canvas, with a fallback shrink if the text would still overflow a
// narrow window.
// ---------------------------------------------------------------------
export function drawVictoryBanner(ctx, canvas, winnerLabel, winnerColorRgbString) {
  const text = `${winnerLabel} wins!`;
  let fontSize = Math.max(36, Math.min(120, canvas.width * 0.1));
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = `bold ${fontSize}px sans-serif`;
  const maxWidth = canvas.width * 0.92;
  const measured = ctx.measureText(text).width;
  if (measured > maxWidth) {
    fontSize *= maxWidth / measured;
    ctx.font = `bold ${fontSize}px sans-serif`;
  }
  ctx.save();
  ctx.globalAlpha = 0.3;
  ctx.fillStyle = winnerColorRgbString;
  ctx.fillText(text, canvas.width / 2, canvas.height / 2);
  ctx.restore();
}

