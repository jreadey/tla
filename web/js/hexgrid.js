// Ported 1:1 from tla/hexgrid.py -- flat-top, odd-q offset axial grid.
// hex_size is the center-to-corner radius, same meaning as the Python side.

export function axialToPixel(q, r, hexSize) {
  const x = hexSize * 1.5 * q;
  const y = hexSize * Math.sqrt(3) * (r + q / 2);
  return [x, y];
}

export function roundToAxial(q, r) {
  const x = q;
  const z = r;
  const y = -x - z;
  let rx = Math.round(x);
  let ry = Math.round(y);
  let rz = Math.round(z);
  const dx = Math.abs(rx - x);
  const dy = Math.abs(ry - y);
  const dz = Math.abs(rz - z);
  if (dx > dy && dx > dz) {
    rx = -ry - rz;
  } else if (dy > dz) {
    ry = -rx - rz;
  } else {
    rz = -rx - ry;
  }
  return [rx, rz];
}

// Inverse of axialToPixel -- which hex contains pixel point (x, y).
export function pixelToAxial(x, y, hexSize) {
  const q = x / (1.5 * hexSize);
  const r = y / (Math.sqrt(3) * hexSize) - q / 2;
  return roundToAxial(q, r);
}

export function hexCorners(cx, cy, hexSize) {
  const corners = [];
  for (let i = 0; i < 6; i++) {
    const angle = (Math.PI / 180) * (60 * i);
    corners.push([cx + hexSize * Math.cos(angle), cy + hexSize * Math.sin(angle)]);
  }
  return corners;
}

// (minX, minY, maxX, maxY) of every tile's center, padded by one hex --
// matches tla.rendering.hex_render.board_pixel_bounds.
export function boardPixelBounds(tiles, hexSize) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const tile of tiles) {
    const [q, r] = tile.coord;
    const [x, y] = axialToPixel(q, r, hexSize);
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const pad = hexSize * 2;
  return [minX - pad, minY - pad, maxX + pad, maxY + pad];
}
