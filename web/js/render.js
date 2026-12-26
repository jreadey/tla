import { axialToPixel, boardPixelBounds } from "./hexgrid.js";
import {
  TERRAIN_COLORS,
  PORT_COLORS,
  PLAYER_COLORS,
  OUTLINE_COLOR,
  rgb,
  rgba,
  lighten,
  dim,
  FOW_VISIBLE_LIGHTEN_AMOUNT,
  MUTUAL_SUNK_CROSSBAR_COLOR,
  EXPLOSION_SECONDS,
  EXPLOSION_INNER_SCALE,
  EXPLOSION_OUTER_COLOR,
  EXPLOSION_INNER_COLOR,
} from "./colors.js";
import { drawShipGlyph } from "./ship_glyphs.js";

// Hand-rolled equivalent of the desktop app's arcade.Camera2D: world<->
// screen transform (pan + zoom), fit to the board once at creation.
// Reads canvas.width/height live on every call (rather than capturing them
// once) so a window resize changes how much of the map is visible without
// needing the camera recreated.
//
// Python's axial_to_pixel has world Y increasing "up" (standard math
// convention); Canvas has it increasing down. The hex grid has no
// inherent "north", so this flip is purely a display-orientation choice,
// made here rather than inside hexgrid.js's own math (so that module
// stays a faithful, flip-free 1:1 port of tla/hexgrid.py).
export function createCamera(canvas, tiles, hexSize) {
  const [minX, minY, maxX, maxY] = boardPixelBounds(tiles, hexSize);
  const boardCenterX = (minX + maxX) / 2;
  const boardCenterY = (minY + maxY) / 2;

  // "The whole map fits the window" -- Math.min of the two axis ratios,
  // since the tighter one is what keeps the other axis from overflowing.
  // Recomputed from *live* canvas dimensions (not captured once), so a
  // resize/orientation change can refit to the new size -- see refit().
  function fitScale() {
    return Math.min(canvas.width / (maxX - minX), canvas.height / (maxY - minY));
  }

  let scale = fitScale();
  let centerX = boardCenterX;
  let centerY = boardCenterY;
  // The zoom-out floor: past fitScale there's nothing left to reveal,
  // only blank space beyond the map's own edges. MAX_SCALE is pinned to
  // the *initial* fit rather than recomputed, so zooming back out always
  // returns to the same familiar maximum regardless of any later resize.
  const MIN_SCALE = fitScale();
  const MAX_SCALE = fitScale() * 6;

  const camera = {
    get scale() {
      return scale;
    },
    worldToScreen(x, y) {
      return [
        canvas.width / 2 + (x - centerX) * scale,
        canvas.height / 2 - (y - centerY) * scale,
      ];
    },
    screenToWorld(sx, sy) {
      return [(sx - canvas.width / 2) / scale + centerX, centerY - (sy - canvas.height / 2) / scale];
    },
    // Screen-space drag by (dx, dy) pixels -- "grab and drag" feel: the
    // world point under the cursor before the drag stays under the cursor
    // after it. A no-op at (or past) the zoom-out floor -- the whole map
    // is already on screen then, so there's nothing for panning to
    // reveal; dragging there would just push the map off-center with
    // blank space on one side instead.
    pan(dx, dy) {
      if (scale <= fitScale()) return;
      centerX -= dx / scale;
      centerY += dy / scale;
    },
    // Zoom by `factor` while keeping the world point under (sx, sy) fixed
    // on screen -- mirrors the desktop app's _zoom_toward_screen_point.
    zoomAt(sx, sy, factor) {
      const [wx, wy] = camera.screenToWorld(sx, sy);
      const newScale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, scale * factor));
      if (newScale <= MIN_SCALE) {
        // Landed on (or past) the zoom-out floor -- the whole map fits
        // on screen now, so re-center on the board exactly like refit(),
        // regardless of where (sx, sy) was pinned. Without this, zooming
        // out from a panned-off-center view would clamp the scale but
        // keep the pinned-point center, leaving the view stuck off-
        // center with no way back (pan() itself refuses to move anything
        // once at this same floor).
        scale = MIN_SCALE;
        centerX = boardCenterX;
        centerY = boardCenterY;
        return;
      }
      scale = newScale;
      centerX = wx - (sx - canvas.width / 2) / scale;
      centerY = wy + (sy - canvas.height / 2) / scale;
    },
    // "Scale hexes to window" experiment (see main.js's SCALE_TO_WINDOW):
    // snaps back to exactly fitScale()/board-centered, reading *current*
    // canvas dimensions -- call on resize to make the map always fill
    // whatever window it's in, instead of a fixed on-screen hex size the
    // player pans/zooms around. Harmless to call even when that mode is
    // off; nothing calls it unless main.js's flag enables it.
    refit() {
      scale = fitScale();
      centerX = boardCenterX;
      centerY = boardCenterY;
    },
  };
  return camera;
}

// Hex corners directly in (already Y-flipped) screen space -- a flat-top
// hexagon's vertices, same angles as tla.rendering.hex_render.hex_corners,
// with the Y term negated to match worldToScreen's own flip.
function hexCornersScreen(cx, cy, hexSize) {
  const corners = [];
  for (let i = 0; i < 6; i++) {
    const angle = (Math.PI / 180) * (60 * i);
    corners.push([cx + hexSize * Math.cos(angle), cy - hexSize * Math.sin(angle)]);
  }
  return corners;
}

function drawAnchor(ctx, cx, cy, size, colorRgbString) {
  // Simple vector anchor (shank + crossbar + ring + flukes) rather than
  // porting the desktop app's bitmap-tinting trick (draw_texture_rect's
  // color multiply has no direct Canvas equivalent).
  const r = size / 2;
  ctx.strokeStyle = colorRgbString;
  ctx.fillStyle = colorRgbString;
  ctx.lineWidth = Math.max(1.5, size * 0.12);
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(cx, cy - r * 0.8);
  ctx.lineTo(cx, cy + r * 0.7);
  ctx.moveTo(cx - r * 0.35, cy - r * 0.55);
  ctx.lineTo(cx + r * 0.35, cy - r * 0.55);
  ctx.moveTo(cx - r * 0.55, cy + r * 0.15);
  ctx.quadraticCurveTo(cx - r * 0.55, cy + r * 0.75, cx, cy + r * 0.7);
  ctx.moveTo(cx + r * 0.55, cy + r * 0.15);
  ctx.quadraticCurveTo(cx + r * 0.55, cy + r * 0.75, cx, cy + r * 0.7);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(cx, cy - r * 0.8, r * 0.18, 0, Math.PI * 2);
  ctx.stroke();
}

// `visibleHexKeys`, when given (fog of war enabled), is the display
// player's current vision (a Set of "q,r" strings) -- those hexes are
// lightened so the extent of their vision is visible at a glance, same
// as the desktop's own FOW_VISIBLE_LIGHTEN_AMOUNT. The map itself is
// always fully known either way; fog of war only hides ship positions
// (see drawShips's `hiddenIds`).
export function drawBoard(ctx, camera, board, ports, hexSize, visibleHexKeys = null) {
  const portOwnerByCoord = new Map(ports.map((p) => [`${p.q},${p.r}`, p.display_owner]));

  for (const tile of board.tiles) {
    const [q, r] = tile.coord;
    const [wx, wy] = axialToPixel(q, r, hexSize);
    const [sx, sy] = camera.worldToScreen(wx, wy);
    const corners = hexCornersScreen(sx, sy, hexSize * 0.98 * camera.scale);

    const owner = tile.is_port ? portOwnerByCoord.get(`${q},${r}`) ?? tile.port_owner : null;
    let fillColorTuple = tile.is_port ? PORT_COLORS[owner] : TERRAIN_COLORS[tile.terrain];
    if (visibleHexKeys && visibleHexKeys.has(`${q},${r}`)) {
      fillColorTuple = lighten(fillColorTuple, FOW_VISIBLE_LIGHTEN_AMOUNT);
    }
    const fillColor = rgb(fillColorTuple);

    ctx.beginPath();
    corners.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    ctx.closePath();
    ctx.fillStyle = fillColor;
    ctx.fill();
    ctx.strokeStyle = OUTLINE_COLOR;
    ctx.lineWidth = 1;
    ctx.stroke();

    if (tile.is_port) {
      drawAnchor(ctx, sx, sy, hexSize * 0.85 * camera.scale, rgb(PLAYER_COLORS[owner]));
    }
  }
}

// Translucent fill over one hex -- used for the in-progress drag path
// (PATH_HIGHLIGHT_COLOR on the desktop) and the current-player highlight.
export function drawHexHighlight(ctx, camera, q, r, hexSize, fillStyle) {
  const [wx, wy] = axialToPixel(q, r, hexSize);
  const [sx, sy] = camera.worldToScreen(wx, wy);
  const corners = hexCornersScreen(sx, sy, hexSize * 0.98 * camera.scale);
  ctx.beginPath();
  corners.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
  ctx.closePath();
  ctx.fillStyle = fillStyle;
  ctx.fill();
}

// The orange route line along an in-progress drag (PATH_LINE_COLOR on the
// desktop) -- `path` is a list of [q, r] pairs, hex centers in order.
export function drawPathLine(ctx, camera, path, hexSize, strokeStyle) {
  if (path.length < 2) return;
  ctx.beginPath();
  path.forEach(([q, r], i) => {
    const [wx, wy] = axialToPixel(q, r, hexSize);
    const [sx, sy] = camera.worldToScreen(wx, wy);
    i === 0 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy);
  });
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = 3;
  ctx.stroke();
}

// `hiddenIds`, when given, skips drawing any ship whose id is in it (fog
// of war) -- callers are responsible for the "a ship mid-battle is always
// shown" exception (combat reveals a submerged sub), by not including
// that ship's id in the set in the first place.
//
// `currentPlayer`, when given, dims every ship that can't currently be
// moved: the whole opposing fleet (that side can't act right now), plus
// any of the current player's own ships already out of movement this
// turn -- same rule and blend as the desktop's own draw_ships. Pass null
// (the default) to dim nothing, e.g. while no side is "current" yet.
export function drawShips(ctx, camera, ships, hexSize, hiddenIds = null, currentPlayer = null) {
  for (const ship of ships) {
    if (hiddenIds && hiddenIds.has(ship.id)) continue;
    const [q, r] = ship.position;
    const [wx, wy] = axialToPixel(q, r, hexSize);
    const [sx, sy] = camera.worldToScreen(wx, wy);
    let colorTuple = PLAYER_COLORS[ship.owner];
    if (currentPlayer != null) {
      const shouldDim = ship.owner !== currentPlayer || ship.movement_remaining <= 0;
      if (shouldDim) colorTuple = dim(colorTuple);
    }
    drawShipGlyph(ctx, [sx, sy], hexSize * camera.scale, ship.kind, rgb(colorTuple), {
      submerged: !ship.surfaced,
    });
  }
}

// A crossbar over every hex in `sunkMarks` (Map of "q,r" -> {owners:
// Set<PlayerId>, opacity}) -- colored per-owner, or
// MUTUAL_SUNK_CROSSBAR_COLOR if both sides lost a ship there this turn,
// alpha scaled by the mark's own current opacity. Call *before*
// drawShips, same as the desktop, so a ship now sitting there renders on
// top of the crossbar instead of the crossbar obscuring which ship is
// there.
export function drawSunkCrossbars(ctx, camera, sunkMarks, hexSize) {
  for (const [key, mark] of sunkMarks) {
    const [q, r] = key.split(",").map(Number);
    const [wx, wy] = axialToPixel(q, r, hexSize);
    const [sx, sy] = camera.worldToScreen(wx, wy);
    const color = mark.owners.size > 1 ? MUTUAL_SUNK_CROSSBAR_COLOR : PLAYER_COLORS[[...mark.owners][0]];
    const size = hexSize * camera.scale * 0.35;
    ctx.strokeStyle = rgba(color, mark.opacity);
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(sx - size, sy - size);
    ctx.lineTo(sx + size, sy + size);
    ctx.moveTo(sx + size, sy - size);
    ctx.lineTo(sx - size, sy + size);
    ctx.stroke();
  }
}

// Two-layer jagged burst (a larger orange outer polygon, a smaller
// brighter yellow inner one) over a just-sunk ship's hex -- `explosions`
// is a list of {q, r, radii, remaining}; `radii` (one entry per vertex,
// each a fraction of hexSize) is rolled once per burst by the caller (see
// game.js's spawnExplosion) so repeated sinkings don't look identical.
// Call *after* drawShips so the burst is never hidden under whatever
// ship is now on that hex.
export function drawExplosions(ctx, camera, explosions, hexSize) {
  for (const explosion of explosions) {
    const alpha = Math.min(1, explosion.remaining / EXPLOSION_SECONDS);
    const [wx, wy] = axialToPixel(explosion.q, explosion.r, hexSize);
    const [cx, cy] = camera.worldToScreen(wx, wy);
    const scale = hexSize * camera.scale;
    drawBurst(ctx, cx, cy, scale, explosion.radii, rgba(EXPLOSION_OUTER_COLOR, alpha));
    const innerRadii = explosion.radii.map((r) => r * EXPLOSION_INNER_SCALE);
    drawBurst(ctx, cx, cy, scale, innerRadii, rgba(EXPLOSION_INNER_COLOR, alpha));
  }
}

function drawBurst(ctx, cx, cy, scale, radii, fillStyle) {
  const n = radii.length;
  ctx.beginPath();
  radii.forEach((r, i) => {
    // Canvas Y is flipped relative to the world space this angle formula
    // was written for (see createCamera's own flip comment) -- negate
    // the sin term so the burst isn't mirrored vertically.
    const angle = (2 * Math.PI * i) / n;
    const x = cx + scale * r * Math.cos(angle);
    const y = cy - scale * r * Math.sin(angle);
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  });
  ctx.closePath();
  ctx.fillStyle = fillStyle;
  ctx.fill();
}
