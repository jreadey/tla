// Ported 1:1 from tla/rendering/ship_glyphs.py -- same hull/turret/accent
// coordinate lists, same SHIP_SCALE, same submerged-submarine convention
// (hollow outline, no fill, conning tower hidden -- an alpha-fade
// alternative was tried on the desktop app and explicitly rejected, see
// that file's own comment, so this keeps the same convention rather than
// reinventing one).

const SHIP_SCALE = 1.4;
const OUTLINE_COLOR = "rgba(20, 20, 20, 0.86)";
const OUTLINE_WIDTH = 1.5;

function hullFromProfile(profile) {
  const right = profile.map(([y, hw]) => [hw, y]);
  const left = [...profile].reverse().map(([y, hw]) => [-hw, y]);
  return [...right, ...left];
}

const HULL_PROFILES = {
  battleship: [
    [0.5, 0.0],
    [0.38, 0.11],
    [0.1, 0.15],
    [-0.2, 0.15],
    [-0.42, 0.09],
    [-0.5, 0.04],
  ],
  carrier: [
    [0.475, 0.19],
    [0.3, 0.21],
    [-0.3, 0.21],
    [-0.475, 0.17],
  ],
  cruiser: [
    [0.375, 0.0],
    [0.2, 0.1],
    [0.0, 0.13],
    [-0.25, 0.11],
    [-0.375, 0.05],
  ],
  destroyer: [
    [0.275, 0.0],
    [0.1, 0.08],
    [-0.1, 0.08],
    [-0.275, 0.0],
  ],
  submarine: [
    [0.325, 0.0],
    [0.28, 0.045],
    [0.15, 0.06],
    [-0.15, 0.06],
    [-0.28, 0.045],
    [-0.325, 0.0],
  ],
  patrol_boat: [
    [0.175, 0.0],
    [-0.05, 0.08],
    [-0.175, 0.06],
  ],
};

const TURRETS = {
  battleship: [
    [0.0, 0.3, 0.045],
    [0.0, 0.02, 0.045],
    [0.0, -0.28, 0.045],
  ],
  cruiser: [[0.0, 0.05, 0.04]],
  carrier: [],
  destroyer: [],
  submarine: [],
  patrol_boat: [],
};

const STRUCTURE_ACCENTS = {
  carrier: [
    [
      [0.085, -0.13],
      [0.175, -0.13],
      [0.175, 0.03],
      [0.085, 0.03],
    ],
  ],
  submarine: [
    [
      [-0.03, -0.11],
      [0.03, -0.11],
      [0.03, 0.01],
      [-0.03, 0.01],
    ],
  ],
  battleship: [],
  cruiser: [],
  destroyer: [],
  patrol_boat: [],
};

const SHIP_HULLS = Object.fromEntries(
  Object.entries(HULL_PROFILES).map(([kind, profile]) => [kind, hullFromProfile(profile)]),
);

function drawPolygon(ctx, points, fillStyle, strokeStyle, lineWidth) {
  ctx.beginPath();
  points.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
  ctx.closePath();
  if (fillStyle) {
    ctx.fillStyle = fillStyle;
    ctx.fill();
  }
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = lineWidth;
  ctx.stroke();
}

// center: [x, y] in screen space (see render.js's camera transform).
// hexSize in that same space. The local profiles above have the bow at
// +y, same as the Python original; screen space has Y increasing down
// (Python's world space has it increasing up), so the Y term is negated
// here to keep ships drawn bow-up rather than mirrored vertically.
export function drawShipGlyph(ctx, center, hexSize, kind, colorRgbString, { submerged = false } = {}) {
  const [cx, cy] = center;
  const scale = hexSize * SHIP_SCALE;
  const toPixels = (points) => points.map(([x, y]) => [cx + x * scale, cy - y * scale]);

  const hull = toPixels(SHIP_HULLS[kind]);
  if (!submerged) {
    drawPolygon(ctx, hull, colorRgbString, OUTLINE_COLOR, OUTLINE_WIDTH);
  } else {
    drawPolygon(ctx, hull, null, colorRgbString, Math.max(OUTLINE_WIDTH, 2.0));
    return;
  }

  for (const accent of STRUCTURE_ACCENTS[kind]) {
    drawPolygon(ctx, toPixels(accent), colorRgbString, OUTLINE_COLOR, OUTLINE_WIDTH);
  }

  for (const [tx, ty, tr] of TURRETS[kind]) {
    const px = cx + tx * scale;
    const py = cy - ty * scale;
    const radius = tr * scale;
    ctx.beginPath();
    ctx.arc(px, py, radius, 0, Math.PI * 2);
    ctx.fillStyle = colorRgbString;
    ctx.fill();
    ctx.strokeStyle = OUTLINE_COLOR;
    ctx.lineWidth = OUTLINE_WIDTH;
    ctx.stroke();
  }
}
