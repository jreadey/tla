# Integration brief: tla browser build → Hugo site

Source: the `web/` directory in this repo (hex-grid naval strategy game,
Python engine running in-browser via Pyodide). Fully self-contained,
vs-AI only (no multiplayer yet -- that's a deliberate future phase, not
missing).

## Files to copy

```
web/
├── index.html          # the whole page
├── js/
│   ├── main.js         # entry point (ES module)
│   ├── engine.js       # Pyodide bootstrap + engine calls
│   ├── game.js         # input handling, game loop, HUD orchestration
│   ├── render.js       # canvas drawing
│   ├── hud.js          # scoreboard/timer/toasts/overlays drawing
│   ├── hexgrid.js      # hex math
│   ├── ship_glyphs.js  # vector ship icons
│   ├── sound.js        # Web Audio sfx
│   └── map_worker.js   # Web Worker: map generation off the main thread
├── assets/sfx/*.wav    # 3 small sound files
└── dist/tla_engine.zip # the Python engine, zipped -- see build step below
```

**Important**: `dist/tla_engine.zip` is gitignored in this repo -- it's a
build artifact, not checked in. Before copying, regenerate it fresh from
this repo's root:

```
python3 web/build_engine.py
```

That writes `web/dist/tla_engine.zip`. Copy the *entire* `web/` tree
(preserving the relative directory structure exactly -- paths like
`./dist/tla_engine.zip` and `../dist/tla_engine.zip` from inside
`map_worker.js` depend on it) into wherever it lands in the Hugo site.
Treat it as a static, pre-built bundle -- Hugo's own templating/markdown
pipeline shouldn't touch these files at all (e.g. drop it under `static/`
so Hugo serves it byte-for-byte, not through `content/` + layouts).

## What it needs from hosting

- **Plain static file serving** -- no server-side logic needed. Must be
  served over `http(s)`, not opened as `file://` (Pyodide's
  `fetch()`-based loading and the module Worker both require a real
  origin).
- **One external dependency**: Pyodide v0.26.4 loaded from
  `https://cdn.jsdelivr.net/pyodide/v0.26.4/full/` -- once via a
  `<script>` tag in `index.html` (main thread) and once via ESM `import`
  inside `map_worker.js` (the worker has no `<script>` tags, so it pulls
  the same version from Pyodide's `.mjs` build directly). If the site has
  a **Content-Security-Policy** header, it needs to allow:
  - `script-src https://cdn.jsdelivr.net 'wasm-unsafe-eval'` (Pyodide
    compiles WASM)
  - `worker-src 'self'` (the module Worker)
  - `connect-src https://cdn.jsdelivr.net 'self'` (fetching Pyodide's
    data files + the local zip/wav assets)
- No other third-party hosts, no cookies, no server-side anything.

## Verifying it locally before wiring into Hugo

```
python3 -m http.server 8765   # from wherever web/ landed
```

Visit `/web/index.html` (or wherever `index.html` ends up), check the
browser console for errors. A fresh load takes a few seconds (Pyodide
boot + map generation, off the main thread in a Worker so the tab stays
responsive).

## Things worth a product decision on the Hugo side (not blocking)

- `web/js/main.js`'s `DEFAULT_CONFIG` currently uses a small/fast map
  (20x12 hexes, 2 ports/side) -- that's what was used throughout
  dev/testing. For a real public page you may want a larger map (see
  `configs/dev.json` in this repo for the desktop app's own default,
  22x14/3 ports) -- just edit that one object.
- No "new game" / restart button exists yet -- reloading the page starts
  a fresh random game. Fine for now, flag if a button is wanted.
- Title/favicon/page chrome in `index.html` is minimal placeholder --
  adjust freely, nothing else depends on it.
