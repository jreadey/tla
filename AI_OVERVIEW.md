# AI Overview

How the computer opponent (`tla/ai/`) actually works, for anyone (including
future-you) about to touch its behavior. Written 2026-12-29, reflecting the
code as of this session -- `tla/ai/` has grown through many short, focused
sessions driven almost entirely by self-play and replay review (see the
"found via a real replay review" notes scattered through the code itself),
not a single up-front design, so this doc leans on that history to explain
*why* things are shaped the way they are, not just what they do.

## What it is, and isn't

`NaivePolicy` (`tla/ai/policy.py`) is the only AI implementation in the
game. It is:

- **Fully deterministic and heuristic** -- every decision is closed-form
  arithmetic over the current `GameState` (distances, HP/damage races,
  simple thresholds). There is no search, no minimax, no machine learning,
  and (with one very recent, narrow exception -- see "Known issues and
  simplifications" below) no randomness anywhere in the decision pipeline.
  Combat itself (`tla.battle`) is also fully deterministic, so the AI's own
  predictions of "if I attack, what happens" are *exact*, not estimates.
- **Built from real play, not spec.** Nearly every heuristic exists because
  a specific self-play or human-vs-AI game exposed a specific bad behavior
  (a camping ship, a carrier dying for nothing, split fire, a stalled task
  force, a sub that never resurfaces...), which was then root-caused via
  replay review and fixed with a narrowly-targeted rule. The code comments
  usually say which game/turn/seed exposed the bug.
- **Mostly stateless, with three deliberate exceptions.** `decide_battle`
  (mid-combat stay-or-retreat) is a pure function of the current
  `GameState`. But `plan_movement` needs continuity across turns, so one
  `NaivePolicy` *instance* persists, per player, for the whole game, and
  carries:
  1. **Task forces** (`tla.ai.task_force.TaskForce` list) -- an AI-internal
     grouping of ships pursuing one shared goal.
  2. **An `EnemyModel`** per player -- belief about the opponent's fleet.
  3. **The true, unshifted `AiConfig`** -- `plan_movement` temporarily
     overwrites `game_state.config.ai` with a posture-adjusted copy every
     call (see "Global layer" below), so the real baseline has to be
     captured once, separately, or each turn's shift would compound onto
     the last one's.

  None of this lives in `GameState` itself, is ever persisted, or is
  visible to a human player or the UI. **Constructing a fresh `NaivePolicy`
  mid-game silently forgets everything** (every force, all enemy belief,
  the true base config) -- `tla.rendering.game_view.GameView` and
  `web/js/engine.js`'s Pyodide wrapper around this same engine both keep
  exactly one instance alive for the whole game for this reason.

- Every decision drives the *same* `tla.movement`/`tla.battle`/
  `tla.production` functions a human's input goes through -- never a
  bypass. Anything the AI does is exactly as legal as a human move, and
  `GameState.refresh_winner()` (called automatically by those functions)
  keeps tracking the winner with no AI-specific effort.

## Where it plugs into the turn loop

- **Desktop** (`tla/rendering/game_view.py`): `GameView.__init__` builds one
  `NaivePolicy()` covering whichever seat(s) `Config.player_kinds` marks
  `"ai"` (`main.py`'s `--ai a|b` flag). `_maybe_start_ai_turn` detects an
  AI-controlled seat's movement phase starting and kicks off
  `plan_movement` as a generator; `on_update` drains it one `yield` (one
  ship) at a time, paced by `AiConfig.turn_pacing_seconds`, so a human
  opponent can actually watch the AI's turn unfold rather than it
  resolving instantly. `on_show_view` runs `_maybe_start_ai_turn` once at
  game start too, in case Player A itself is AI (AI vs AI).
- **Web** (`web/js/game.js` + `web/js/engine.js`): the same Python engine
  runs inside Pyodide; `game.js` drains the AI's `plan_movement` generator
  via a JS `setInterval` at the same `turn_pacing_seconds` cadence.
- Either way, a human player's own move never touches `NaivePolicy` at
  all -- it goes straight through `tla.movement`/`tla.production` from UI
  input. The AI is purely an alternative *source* of the same legal moves.

## One AI half-turn, start to finish (`NaivePolicy.plan_movement`)

In order:

1. **`EnemyModel.begin_turn`** -- advance belief about the opponent by one
   turn (diffuse unseen positions, fold in anything newly known). Must run
   first, while `game_state.battle_log` is still guaranteed empty.
2. **Global layer** (`tla.ai.global_strategy`) -- compare this player's own
   strength to the enemy's *believed* strength (`EnemyModel.
   expected_strength`, a safe upper bound) via `compute_posture`, producing
   `AGGRESSIVE` / `NEUTRAL` / `DEFENSIVE`. `game_state.config.ai` is then
   overwritten with a posture-adjusted copy (`posture_adjusted_ai_config`)
   for the rest of this call: `AGGRESSIVE` raises
   `task_force_outnumbered_margin`/`port_defense_margin`/
   `carrier_defense_margin` (tolerate worse odds before retreating/
   blocking instead of counterattacking); `DEFENSIVE` lowers them;
   `NEUTRAL` is a no-op. Always computed from the *true* base config
   captured on `self`, never from whatever the previous call left in
   `game_state.config.ai`.
3. **Task-force bookkeeping**, in order: `repair_task_forces` (drop sunk
   members, dissolve empty forces) -> `recruit_into_open_forces`
   (under-strength forces absorb nearby stray/new ships first) ->
   `form_task_forces` (whatever's still unassigned spins up new forces,
   one per carrier plus optionally one more). Pace for the turn
   (`_compute_force_pace` -- each force's slowest member's movement
   budget) is captured *now*, before anything moves.
4. **Port recapture**: if this player just lost a port since their last
   turn (`_detect_lost_ports`), every force's real goal is unconditionally
   overridden to retake it (`force_recapture_goal`) -- losing a port is
   urgent enough to redirect everything at once, bypassing the normal
   stall/completion-driven goal-reassignment path.
5. **Defensive port priority** (`apply_defensive_port_priority`): under
   `DEFENSIVE` posture, if the single most (believed-)threatened
   controlled port is actually outmatched, redirect one force (preferring
   an already-idle one; recalling an active `CAPTURE_PORT` force only if
   close enough and nothing idle is available) to `DEFEND_PORT`.
   Belief-driven and persistent (a real goal, not a one-turn directive).
6. **Immediate port/carrier defense directives** -- unconditional priority,
   *visible*-enemy-only, one-turn directives (NOT the goal system):
   `compute_port_defense_directives`/`compute_carrier_defense_directives`
   each: if the player's own nearby ships collectively aren't outmatched
   by a visible threat near a controlled port/carrier, every one of them
   counterattacks; otherwise a single ship (a submarine first, for its own
   stealth; else a patrol boat, the cheapest loss) physically blocks the
   threat's route in (`block_hex_toward`) as a deliberate sacrifice.
   `AiConfig.defense_stall_turns` lets a counterattack-role ship that keeps
   failing to actually land a hit give up and fall through to ordinary
   movement instead of being stuck on permanent guard duty. Port defense
   claims ships before carrier defense gets a turn at the same pool.
7. **Per-force tactical strategy** (`_pick_strategy_for_force`): for every
   not-already-retreating force, pick `AGGRESSIVE` / `ADVANCE` / `HOLD` /
   `RETREAT` for this turn. Cheap early-outs when the force and nearby
   visible enemies clearly one-sidedly outmatch each other (checked
   against the fuller `EnemyModel` belief too, not just visible sightings,
   per the game92 fix below); otherwise all four are dry-run-scored via
   `_project_engagement_value` (secure-kill value gained this turn, minus
   carrier-weighted damage this force's own *projected* positions would be
   exposed to next turn, as a fraction of total force firepower) and the
   best wins ties broken toward the least drastic option.
8. **`update_task_force_stance`** -- actually applies retreat: a force
   retreats if it's outnumbered right now (`is_outnumbered`), has been
   losing members for several turns running with no progress
   (`is_attritting`), or step 7's own verdict was `RETREAT`. A retreating
   force keeps its real `goal` untouched (only `retreating` flips), falls
   back toward `rally_point` (or a capped `retreat_waypoint`), and only
   resumes once clearly stronger than what it fled (or, optionally, close
   enough to home -- `retreat_cancel_port_distance`) -- not a fixed timer
   (`task_force_max_retreat_turns` is a safety valve only).
9. **`update_task_force_goals`** -- dissolves forces fallen below
   `task_force_min_size`; clears a goal that's complete or stalled
   (`task_force_stall_turns` with no strict sea-route-distance improvement
   -- see `record_task_force_progress`) and immediately reassigns a fresh
   one via `assign_goal` (nearest uncontrolled port by real sea route,
   falling back to a `BLOCKADE` at `find_chokepoint`).
10. **(Optional) scored task-force movement** -- see "The experimental,
    off-by-default path" below.
11. **Carrier scouting** (`AiConfig.carrier_scouting_enabled`) -- an
    eligible carrier (one that would otherwise just take the flat-capped
    cautious advance) instead advances hex-by-hex, re-checking real
    reachable-next-turn danger after each hop.
12. **`secure_kills_pass`** (`tla.ai.tactics`) -- before ships pick their
    own independent best target (and potentially split fire across two
    enemies that could instead be jointly focused down), find any enemy
    target no single ship can solo-finish this turn but a small group can,
    and commit to it first.
13. **The ordinary per-ship loop** -- every remaining, unclaimed ship (own
    carriers first, for their wider vision): toggle submarine stealth if
    warranted, then `_choose_destination` dispatches to carrier logic, a
    task-force member's `choose_task_force_destination`, or an unassigned
    ship's simple `_choose_generic_destination` (nearest visible enemy to
    fight, else nearest uncontrolled port to expand toward).
14. **`record_task_force_progress`**, then **`EnemyModel.end_turn`**
    (battle_log from this half-turn is still populated here -- the one
    place combat updates belief) and **`reconcile_defender_belief`**
    (lets the *other* player's `EnemyModel` learn about whoever just
    attacked this player's own ships, since that model never otherwise
    runs during this half-turn).

## The task-force abstraction (`tla/ai/task_force.py`)

A `TaskForce` is a purely AI-internal grouping of a player's own ships
pursuing one shared `TaskForceGoal` (`CAPTURE_PORT`, `BLOCKADE`,
`DEFEND_PORT`, or the ephemeral `RETREAT` override) -- never part of
`GameState`, never visible to a human.

- **Formation**: one force per carrier (its own anchor), pulling in nearby
  unassigned non-carriers up to `task_force_max_size`; one more
  non-carrier force from whatever's left, if it clears `task_force_min_size`.
  `_gather` picks greedily for *kind diversity*, not just nearest-first.
- **Recruitment vs. formation**: an *existing* force under
  `task_force_target_min_size` absorbs nearby stray/new ships
  (`recruit_into_open_forces`) *before* formation ever runs -- this is how
  several carriers end up consolidated into one large force over time
  (carriers stack their air-cover bonus), rather than every new ship
  spinning up its own tiny force.
- **Cohesion**: `task_force_max_separation` (default off) caps how far any
  member can end a move from an *established* cluster of its own
  force-mates (union-find over pairwise distance) -- a brand-new recruit
  still racing to catch up never anchors the rest of the formation
  backward.
- **Staging** (`base_hex`): a force picks a stable, roomy staging point
  along its own real sea route to the goal (the friendly third of the
  route, most open water nearby, spread apart from sibling forces'
  own staging points) and a flagship-anchored advance waits for the whole
  force to actually assemble there (`base_hex_reached`, checked by the
  *farthest* reachable member, not the nearest) before pressing on.
- **Retreat**: triggers on `is_outnumbered` (nearby visible enemies clearly
  outmatch the force) or `is_attritting` (losing members several turns
  running with no progress, even if no single snapshot looks clearly
  outmatched -- catches a piecemeal-reinforcement grind). Resumes only once
  clearly stronger than the snapshotted threat it fled (`retreat_threat_power`),
  not a fixed turn count.
- **Port/carrier defense directives** (`compute_port_defense_directives`/
  `compute_carrier_defense_directives`) are a *separate*, unconditional-
  priority, visible-only, one-turn mechanism -- not goals, and claimed
  ships are excluded from the goal-driven loop the same turn.
- **Combat-caution building blocks**: `group_power`/`outmatched` (a naive
  "rounds to kill" race generalized from single-ship `matchup_score` to
  summed HP/damage) back `is_outnumbered`, `is_outmatched_by_target_support`
  (don't pick a seemingly-easy 1v1 that's actually screening a much larger
  nearby force), and the port/carrier defense trade decisions.

## Enemy modeling / fog of war (`tla/ai/enemy_model.py`, `hexfield.py`)

The core trick: **kind, count, and alive-or-sunk are deterministic public
information**, not actually uncertain (`Config.fleet.counts` and
`ProductionConfig.build_order` are shared and fixed, and port
control/production state has no fog-of-war filtering) -- the same things a
rules-literate human opponent could work out by hand. Only a ship's
*position* (and, as a consequence, its HP while never personally hit) is
genuinely hidden.

- **`EnemyModel`** tracks, per opponent: individually-`TrackedShip`s
  (resolved by sighting or combat, with an exact last-known position/HP,
  diffusing forward via a `HexField` the instant they leave vision) and
  per-kind `KindPool`s (everyone never yet individually resolved, as a
  diffusing probability mass with an *exact* count).
- **`HexField`** (`tla/ai/hexfield.py`) is a generic, numpy-vectorized
  scalar field over sea hexes: `diffuse_step` conserves total mass exactly
  while spreading it outward (isotropically, or *directed* toward the
  player's own most-threatened port when `enemy_model_directional_diffusion`
  is on -- models "this unsighted ship is probably heading somewhere on
  purpose"). `mass_near`/mass-weighted queries are vectorized via a cached
  distance kernel -- a real profiling find: the naive per-hex Python loop
  was 85% of a scored-move turn's total time on a large board.
- **Production tracking**: `_observe_production` diffs each opponent port's
  `PortProduction.next_index` against what was last seen, and replays
  `ProductionConfig.build_order[i % len(build_order)]` for each newly-built
  index to know exactly which kind spawned where, with no sighting needed
  -- **this currently relies on production being deterministic round-robin**
  (see "Known issues" below -- this session's production change breaks it).
- **Vision seam**: everything in `tla.ai.scoring`/`policy` reads enemy
  ships exclusively through `tla.ai.vision.enemy_ships_visible_to`, never
  `game_state.ships` directly for an opponent -- the AI can never react to
  a ship it wouldn't actually have vision into.
- **Cross-model reconciliation**: since `battle_log` only lives for one
  half-turn, `NaivePolicy.reconcile_defender_belief` hands every entry a
  player's ships generated as attacker to the *opponent's* `EnemyModel`
  too, right after `plan_movement` -- being attacked reveals the attacker,
  the same way spotting it would.
- **Diagnostics**: `EnemyModel.belief_snapshot()` dumps the whole current
  belief for replay logging (see "Diagnostics" below) -- added after a
  replay review found a cold, rebuilt-from-scratch model badly
  misjudging a hex's real danger because it had no way to know about mass
  a real, continuously-updated model already believed was there.

## Combat-caution heuristics (`tla/ai/tactics.py`, `tla/ai/scoring.py`)

- **`matchup_score`** (`scoring.py`): exact "rounds to kill me minus rounds
  to kill them" race using real stats (ASW instead of Attack vs. a
  submerged sub, carrier bonus included) -- `+inf`/`-inf` for a one-sided
  "can't be hurt at all" case, `0` for a mutual-kill tie (combat damage is
  simultaneous, so ties favor the attacker, never a loss).
- **`worth_a_tie`**: a tie is only taken if the target's own replacement
  cost strictly exceeds the attacker's -- an even trade is still declined.
- **`secure_kills_pass`** (`tactics.py`): runs *before* the ordinary
  per-ship loop. The motivating gap: the per-ship loop processes ships one
  at a time, each independently best-target-picking -- two battleships
  facing two enemy battleships could each pick a *different* target and
  split fire, leaving both enemies alive to both hit back next turn, when
  concentrating on one would remove its entire future damage output. This
  pass finds joint-only-securable kills (ranked by the firepower removed)
  and commits to them first, via `would_secure_kill`/`secures_kill` --
  exact, closed-form, never a simulation, since combat has no randomness.
- **`is_outmatched_by_target_support`**: before taking a seemingly-easy 1v1,
  check whether the target has enough visible backup nearby to actually
  mean fighting more than just it.
- **`action_value`**: `matchup_score` plus a bonus, weighted by the
  future damage-per-round a secured kill removes, when `tactics_enabled`.

## Navigation & global strategy

- **Real sea-route distance**, not straight-line hex distance, everywhere
  that matters (`tla.ai.task_force.sea_distance_field`/
  `sea_route_distance`, a plain BFS over sea tiles) -- a landmass or
  narrow strait can leave two hexes close as the crow flies but far apart
  (or disconnected) by water. Fixed a confirmed landlocked-stall bug.
- **`find_chokepoint`**: the narrowest point along the real sea route
  between the two sides' home territories -- a `BLOCKADE` goal once every
  port is already controlled or claimed.
- **`global_strategy.py`**: `compute_posture` (own strength vs. believed
  enemy strength -> `AGGRESSIVE`/`NEUTRAL`/`DEFENSIVE`) and
  `rank_port_threats` (query-only -- nothing consumes it yet; exposed for
  a future belief-driven port-defense trigger once posture itself was
  self-play-validated). Explicitly documented as "the first, most
  strategic layer of the three-level AI design: global -> task-force ->
  tactical."

## The experimental, off-by-default path

- **`tla/ai/move_scoring.py`** (`AiConfig.scored_task_force_movement_enabled`,
  **default `False`**): a prototype *replacement* for the fixed procedural
  priority chain (cohesion > screening > carrier-bonus-cohesion >
  rearguard > goal-advance, plus the separate carrier-scouting/
  `secure_kills_pass` passes ahead of it) that normally decides a task-force
  member's move. The motivating gap: whichever pass claims a ship first
  wins under the old chain regardless of how much better a later-checked
  option might have been (a cruiser ordered to screen a carrier never gets
  to compare that against a better available multi-kill elsewhere). This
  instead scores every reachable hex for every still-unresolved force
  member against several weighted terms (`move_score_*_weight` in
  `AiConfig`: goal progress, attack value, screening, cohesion, exposure,
  vision gained, rearguard positioning, own-port avoidance, fog
  proximity) and executes only the single highest-scoring (ship, hex) pair
  across the whole force before re-scoring everyone else fresh. Scoped
  strictly to a force's own members, only while its chosen `Strategy` is
  `ADVANCE`/`AGGRESSIVE` and not retreating -- port/carrier defense and
  `RETREAT`/`HOLD` are untouched either way, same as the procedural path.
  **A known, deliberately-deferred gap**: several large, near-max-size
  forces can end up blockading the same chokepoint indefinitely rather
  than ever engaging (`task_force_readiness_bonus` is a scoped partial
  mitigation -- the real fix needs a "theater" layer deciding how many
  forces a player should field and where, explicitly deferred by the
  user's own call). Weights are a reasonable-guess baseline, not yet
  self-play-tuned.
- **`tla/ai/search_experiment.py`** (added 2026-12-28, not integrated
  anywhere): a standalone, intentionally terse scratch script -- not
  this project's usual commented style -- that runs a shallow lookahead
  search over a handful of named `AiConfig` variants (`base`/`scored`/
  `bold`/`careful`) via repeated `deepcopy`+simulate, picking whichever
  variant scores best by a simple material/port evaluation a few half-turns
  ahead, then compares that against always using one fixed variant. Not
  wired into `NaivePolicy` or any real game -- a research tool for
  exploring whether *switching* `AiConfig` profiles based on lookahead
  beats any single fixed profile, run directly (`python
  tla/ai/search_experiment.py`), not via pytest or the normal game loop.

## `AiConfig` tuning knobs, by area

All in `tla/config.py`'s `AiConfig`; see each field's own doc-comment for
full reasoning -- this is a map of what exists, not a replacement for
reading them.

| Area | Key fields |
|---|---|
| Pacing | `turn_pacing_seconds` |
| Task force shape | `task_force_gather_radius`, `_max_size`, `_min_size`, `_allow_non_carrier_forces`, `_max_separation`, `_target_min_size`, `_target_max_size`, `_recruit_radius` |
| Stalls/goals | `task_force_stall_turns` |
| Outnumbered/attrition | `task_force_threat_radius`, `_outnumbered_margin`, `_attrition_turns`, `_max_retreat_turns` |
| Retreat tuning | `retreat_cancel_port_distance`, `reset_progress_on_distance_resume`, `retreat_pullback_hexes` |
| Port/carrier defense | `port_defense_trigger_radius`, `_response_radius`, `_margin`; `carrier_defense_response_radius`, `_margin`; `defense_stall_turns` |
| Carrier doctrine | `carrier_advance_reserve`, `carrier_scouting_enabled`, `carrier_scout_retreat_reserve`, `carrier_formation_optimization_enabled`, `carrier_screen_enabled`, `_heavy_screen_radius`, `_light_screen_radius`, `carrier_assist_value`, `carrier_assist_reserve_hexes` |
| Enemy model | `enemy_model_stale_turns`, `enemy_model_directional_diffusion` |
| Global posture | `posture_margin`, `posture_margin_shift` |
| Tactics | `tactics_enabled`, `tactics_kill_weight`, `tactics_max_focus_fire_group` |
| Submarines | `submarine_task_force_cohesion` |
| Engagement/strategy picking | `min_engagement_value`, `probable_threat_engagement_enabled`, `probable_threat_radius`, `reevaluate_strategy_on_new_sighting` |
| Scored movement (experimental) | `scored_task_force_movement_enabled`, every `move_score_*_weight`, `move_score_sub_threat_radius`/`_threshold`, `task_force_readiness_bonus` |

## Known issues and simplifications

- **Weak overall opponent**: the original self-play verdict (Phase 6) was
  blunt -- "it's a start," not competitive. Everything described above is
  the accumulated result of many small, targeted fixes since then, not a
  claim the AI is now strong.
- **⚠️ Active regression, introduced this session, not yet resolved**: in
  this same session, `tla.production.auto_choose_production` was changed
  from a deterministic round-robin over `build_order` to a **weighted
  random** pick (equal expected *points spent* per kind, not equal picks),
  per the user's own request. `EnemyModel._observe_production` was *not*
  updated to match, and it hard-depends on the old determinism: it diffs
  `PortProduction.next_index` and replays `build_order[i %
  len(build_order)]` to infer exactly which kind the opponent just built,
  with no sighting needed at all -- documented repeatedly as deterministic
  public information (see `tla.ai.enemy_model`'s own module docstring, and
  `TaskForce.last_strategy_gate`'s docstring, which explicitly credits a
  real replay review's success to "deterministic production tracking
  work[ing] exactly as designed"). Since `auto_choose_production` no longer
  advances `next_index` at all now, **this diffing loop never fires any
  more** -- an AI's own belief about the opponent's fleet will silently
  stop learning about new auto-produced ships entirely (not even added to
  a kind pool) unless that ship is later sighted directly or reveals
  itself in combat, which will skew `expected_strength`/posture/engagement
  decisions low over a long game. This needs a real fix (e.g. `_observe_
  production` folding a newly-detected spawn into every kind in
  `build_order` proportionally to the same selection weights, as an
  *expected* contribution, rather than one exact kind) before this is
  genuinely load-bearing again -- flagged here rather than silently
  patched over, since the right fix is a design choice, not just a bugfix.
- **`move_scoring.py`'s carrier-bonus context is current-state, not
  projected**: scoring reads which *other* nearby ships grant an assist
  from the real, current game state throughout, not each other candidate
  move's own projected position -- a deliberate, documented simplification
  (a full scratch-state copy per candidate was out of scope for a first
  pass).
- **`_project_engagement_value`'s same simplification**, for the same
  reason, in the procedural (non-scored) path's own strategy-picking.
- **Carrier doctrine has already flip-flopped once**: an earlier version
  made a carrier structurally trail behind its own force's vanguard,
  unconditionally -- reverted after self-play showed it stalling several
  games indefinitely (the carrier's freedom to keep advancing unmolested
  was often the only thing actually finishing a capture). The current
  doctrine instead leads with the force but flees/screens reactively.
- **No "theater" layer** (how many task forces to field, and where) --
  see `scored_task_force_movement_enabled`'s chokepoint-standoff gap above.
- **`tactics.secure_kills_pass` is kill-prioritization only** -- a
  documented, deliberately out-of-scope follow-up would add a post-attack
  "will an uninvolved enemy be able to reach and punish me next turn"
  exposure penalty.
- **`rank_port_threats` is query-only**, wired nowhere yet (see "Navigation
  & global strategy" above).
- **`search_experiment.py` isn't integrated** -- a standalone research
  tool, not a path toward a real feature yet.

## Where to look when tuning

- **`--replay out.jsonl`** (`main.py`) logs every half-turn; pass
  `--log-enemy-beliefs` to also include each AI seat's full `EnemyModel`
  snapshot (`enemy_beliefs`), and task-force diagnostics
  (`goal`/`retreating`/`last_strategy`/`last_strategy_gate`/
  `last_visible_threat`/`last_probable_threat`) and each side's `posture`
  (plus the own/believed-enemy HP/damage totals it was computed from) are
  always included when available. `--belief path.h5` (needs the `hdf5`
  extra) separately records every tracked ship's full diffusing position
  field over time, for offline animation/inspection (`tla.ai.belief_store`).
- **`replay_gui.py`** is the graphical viewer for a `--replay` log --
  hex-by-hex ship paths, step-by-step playback, combat tally, and (per the
  diagnostics above) task-force/posture/belief state alongside it.
- **In-game battle log**: replay now logs every combat round exactly
  (attacker/defender, carrier-bonus breakdown, outcome) -- the authoritative
  source for "what actually happened in this fight," not a reconstruction.
- **`COMBAT_BALANCE.md`** (repo root) is the equal-cost matchup analysis
  this AI's own self-play already informed (e.g. the Patrol Boat cost
  change) -- read it before assuming a lopsided matchup result is an AI
  bug rather than a stats-balance one.
