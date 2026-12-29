// Ported 1:1 from tla/rendering/hex_render.py's color constants -- same
// palette so the web build reads as the same game, not a re-skin.

export const TERRAIN_COLORS = {
  land: [86, 125, 70],
  sea: [43, 92, 138],
};

export const OUTLINE_COLOR = "rgba(30, 30, 30, 0.55)";

// In-progress drag path -- same palette as the desktop app's
// PATH_HIGHLIGHT_COLOR/PATH_LINE_COLOR.
export const PATH_HIGHLIGHT_COLOR = "rgba(255, 165, 0, 0.55)";
export const PATH_LINE_COLOR = "rgba(255, 165, 0, 1)";

// PlayerId values from tla/tile.py: PLAYER_A = 1, PLAYER_B = 2.
export const PLAYER_COLORS = {
  1: [220, 60, 60],
  2: [60, 100, 230],
};

export function lighten([r, g, b], amount) {
  return [
    Math.round(r + (255 - r) * amount),
    Math.round(g + (255 - g) * amount),
    Math.round(b + (255 - b) * amount),
  ];
}

// Blend toward neutral gray -- used for a ship that can't currently be
// moved: either it's not the current player's, or it's theirs but
// already out of movement this turn. Same formula/amount as the
// desktop's own _dim.
export function dim([r, g, b], amount = 0.55) {
  const gray = 120;
  return [
    Math.round(r + (gray - r) * amount),
    Math.round(g + (gray - g) * amount),
    Math.round(b + (gray - b) * amount),
  ];
}

export const PORT_COLORS = Object.fromEntries(
  Object.entries(PLAYER_COLORS).map(([player, color]) => [player, lighten(color, 0.55)]),
);

// How much a hex currently within the display player's fog-of-war vision
// is lightened -- see tla.rendering.hex_render's own
// FOW_VISIBLE_LIGHTEN_AMOUNT.
export const FOW_VISIBLE_LIGHTEN_AMOUNT = 0.3;

// Black (not either PLAYER_COLORS entry) marks a hex where both sides
// lost a ship this turn -- see tla.rendering.game_view's
// MUTUAL_SUNK_CROSSBAR_COLOR.
export const MUTUAL_SUNK_CROSSBAR_COLOR = [20, 20, 20];
export const SUNK_MARK_FADE_PER_TURN = 0.2;

export const EXPLOSION_SECONDS = 2.5;
export const EXPLOSION_POINTS = 11;
export const EXPLOSION_MIN_RADIUS_FRACTION = 0.35;
export const EXPLOSION_MAX_RADIUS_FRACTION = 0.8;
export const EXPLOSION_OUTER_COLOR = [255, 110, 20];
export const EXPLOSION_INNER_COLOR = [255, 220, 60];
export const EXPLOSION_INNER_SCALE = 0.55;

export function rgb([r, g, b]) {
  return `rgb(${r}, ${g}, ${b})`;
}

export function rgba([r, g, b], a) {
  return `rgba(${r}, ${g}, ${b}, ${a})`;
}

// HUD overlay palette -- ported from tla/rendering/game_view.py's own
// constants (SCOREBOARD_*/SUNK_*/SUB_CONTACT_*/ATTACK_*/SURRENDER_*/
// TOAST_*/HELP_*), kept as CSS color strings rather than raw channel
// tuples since every use site here is a Canvas fill/stroke style.
export const SCOREBOARD_BG = "rgba(25, 25, 25, 0.92)";
export const SCOREBOARD_HEADER_BG = "rgba(45, 45, 45, 0.92)";
export const SCOREBOARD_FLAG_COLOR = "rgb(235, 235, 235)";
export const SCOREBOARD_FLAG_POLE_COLOR = "rgb(150, 150, 150)";
export const SCOREBOARD_FLAG_HOVER_BG = "rgba(70, 70, 70, 0.86)";

export const SUNK_BG = "rgba(40, 10, 10, 0.92)";
export const SUNK_BORDER = "rgb(220, 60, 60)";

export const SUB_CONTACT_BG = "rgba(40, 32, 5, 0.92)";
export const SUB_CONTACT_BORDER = "rgb(230, 180, 40)";

export const ATTACK_HIGHLIGHT = "rgba(255, 40, 40, 0.51)";
export const ATTACK_BG = "rgba(40, 10, 10, 0.92)";
export const ATTACK_BORDER = "rgb(220, 60, 60)";

export const SURRENDER_BG = "rgba(40, 30, 5, 0.92)";
export const SURRENDER_BORDER = "rgb(230, 170, 40)";

export const TOAST_BG = "rgba(20, 20, 20, 0.86)";
export const TOAST_BORDER = "rgb(200, 170, 60)";
export const TOAST_SECONDS = 4.0;

// Covers the whole canvas while waiting on the *other* real seat's own
// move in a multiplayer game (see game.js's isRemoteTurnActive) -- that
// wait has no animation of its own (unlike an AI's turn, which visibly
// steps ship-by-ship), so without this the board just sits there with
// nothing to show anything is actually happening. Translucent, not
// opaque -- the board/scoreboard/timer stay legible underneath, just
// visibly inert; the status line (a DOM element, not drawn on this
// canvas) stays at full brightness on top of it either way.
export const REMOTE_WAIT_DIM_COLOR = "rgba(0, 0, 0, 0.55)";

export const HELP_FADE = "rgba(0, 0, 0, 0.7)";
export const HELP_PANEL_BG = "rgba(18, 18, 18, 0.98)";
export const HELP_PANEL_BORDER = "rgb(200, 170, 60)";
export const HELP_TEXT = "rgb(220, 220, 220)";
export const HELP_FOOTER = "rgb(150, 150, 150)";

export const PORT_PANEL_BG = "rgba(25, 25, 25, 0.92)";

export const TOOLTIP_BG = "rgba(25, 25, 25, 0.90)";

export const TEXT_WHITE = "rgb(255, 255, 255)";
