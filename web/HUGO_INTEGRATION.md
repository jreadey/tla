# Integration brief: tla browser build → Hugo site

Source: the `web/` directory in this repo (hex-grid naval strategy game,
Python engine running in-browser via Pyodide). Fully self-contained,
vs-AI only for actual play (real two-human PvP is a deliberate future
phase, not missing) -- though live *spectating* of an in-progress game
already works, see the Supabase section below.

## Files to copy

```
web/
├── index.html              # the whole page
├── js/
│   ├── main.js             # entry point (ES module)
│   ├── engine.js           # Pyodide bootstrap + engine calls
│   ├── game.js             # input handling, game loop, HUD orchestration
│   ├── render.js           # canvas drawing
│   ├── colors.js           # terrain/ship color palette
│   ├── hud.js               # scoreboard/timer/toasts/overlays drawing
│   ├── hexgrid.js          # hex math
│   ├── ship_glyphs.js      # vector ship icons
│   ├── sound.js            # Web Audio sfx
│   ├── supabase_sink.js    # optional replay-sync writer, see below
│   ├── spectate.js         # optional live-spectate mode (?game=<id>), see below
│   ├── supabase_config.example.js  # template, see below -- do NOT copy supabase_config.js itself
│   └── map_worker.js       # Web Worker: map generation off the main thread
├── assets/sfx/*.wav        # 3 small sound files
└── dist/tla_engine.zip     # the Python engine, zipped -- see build step below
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

## Optional: Supabase replay sync (7b1)

Every half-turn can optionally be pushed to a Supabase table as the game
is played -- groundwork for eventual multiplayer move sync, opt-in and
silent-failing if not configured.

- Run `supabase_schema.sql` (repo root) once in the target Supabase
  project's SQL editor -- creates `tla_events` (one JSONB row per
  record) with an insert/select-only RLS policy for the `anon` role, plus
  `tla_games` (one row per game: players, started_at, turn_number,
  half_turn_count, winner), kept in sync automatically by a trigger --
  a "my games" listing page should read from `tla_games`, not aggregate
  `tla_events` itself. Run this against the **production** Supabase
  project (not the dev project this repo's own local testing uses) --
  these are two separate Supabase projects with separate URLs/keys.
- Create `web/js/supabase_config.js` from `web/js/supabase_config.example.js`
  and fill in the production project's `SUPABASE_URL`/`SUPABASE_ANON_KEY`.
  This file is gitignored in this repo on purpose (see the comment in the
  example file) -- **do not copy this repo's own `supabase_config.js`**
  (it points at the dev project, and may not even exist in your checkout
  since it's gitignored); create a fresh one in the Hugo repo instead, with
  its own credentials. Missing/blank = Supabase sync disabled, the safe
  default if this step is skipped. The anon key is meant to be public --
  safe to commit in the Hugo repo, same key the desktop app's
  `--supabase-url`/`--supabase-key` flags would use for the same project.
  The RLS policy is the actual security boundary, not key secrecy -- see
  `tla/supabase_sink.py`'s module docstring if that tradeoff needs
  revisiting later.
- Nothing else to wire up -- `web/js/supabase_sink.js` fires
  automatically once `supabase_config.js` provides both values.

## Optional: live spectating (`?game=<id>`)

Opening the page with `?game=<a game's id>` in the URL watches that game
live from another tab, instead of starting a new one -- `web/js/
spectate.js`, no Pyodide/engine boot needed for this (it renders straight
from the Supabase rows). A host playing with Supabase configured logs a
shareable link for this to the browser console on game start.

Needs one more one-time step in `supabase_schema.sql` beyond the above:
it also enables Supabase Realtime (a websocket push, not polling) on
`tla_events`, since tables aren't Realtime-enabled there by default --
already in the schema file as an idempotent `do $$ ... end $$` block, so
running the whole file once covers both pieces.

This is groundwork for real multiplayer, not real multiplayer yet --
there's no way for two humans to each drive their own seat's input in
the same game today, only to watch one play out.

## Optional: multiplayer join hand-off (`?game=<id>&seat=a|b`)

The lobby/matchmaking/identity UI (who's online, challenge, accept) is
meant to live entirely in the Hugo site, not here -- this page only
accepts the hand-off once a challenge is accepted. The contract: on
accept, the lobby builds one URL per browser, both sharing the same
`game` id and the two real `playerA`/`playerB` user ids, differing only
in `seat`:

```
?game=<uuid>&seat=a&playerA=<idA>&playerB=<idB>   -- the challenger's browser
?game=<uuid>&seat=b&playerA=<idA>&playerB=<idB>   -- the accepter's browser
```

Seat "a" generates the map (same as a solo game, just forced to
both-human and using the given id/real ids instead of a random id/pseudo
ids) and is the one other clients join against. Seat "b" skips map
generation entirely and instead fetches that exact game and rebuilds a
live, playable copy of it (`web/js/engine.js`'s `newGameFromInitialRecord`
+ `tla.web_bridge.game_state_from_initial_record`) -- both sides end up
playing the identical map/fleet, not two different ones that happen to
share an id.

Real two-human PvP works end to end from here: both seats write to the
same `tla_events` stream and each absorbs the other's moves via Realtime
(`web/js/game.js`'s `handleRemoteHalfTurn`/`handleRemoteFinal`), blocking
local input whenever it isn't that seat's own turn. The two engines stay
in lockstep without ever transmitting a move's *result* explicitly --
`turn_manager.end_movement_phase()` has no randomness anywhere in it, so
both clients calling it locally (their own move ending, or right after
absorbing the other seat's) from agreed-upon ships/ports always land on
identical phase/turn/production. Verified live across a full turn
(both halves, including the production boundary) in two real browser
tabs.

**Two known reliability gaps, not yet addressed** (surfaced by a real
transient network failure during testing, not code bugs in themselves):
- No retry on a failed Supabase write -- a lost write permanently
  strands the other seat waiting for a move that already happened. Worth
  a retry-with-backoff before relying on this for anything but casual
  play.
- No catch-up/backfill for a client that subscribes to Realtime after
  some half-turns already landed (e.g. a tab reload mid-game) --
  Realtime only pushes *new* inserts from the moment of subscription
  onward, so a reconnecting client waits forever for events already in
  the past. Fixable by fetching any rows newer than the last-seen `id`
  on (re)connect, same REST query `fetchInitialRecord` already uses.

Also still open from slice 2: the RLS write policy lets any client
insert as either seat -- tolerable only while `game_id` acts like an
unguessable invite link.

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
