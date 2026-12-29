"""All tunable game parameters, in one place.

Everything here has an in-code default matching the game design spec, and can
be partially overridden by a JSON file via `Config.load(path)` -- e.g. a small
dev map + tiny fleet for fast iteration (see configs/dev.json).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from tla.ship import ShipKind, ShipStats
from tla.tile import PLAYER_A, PLAYER_B, PlayerId

DEFAULT_SHIP_STATS: dict[ShipKind, ShipStats] = {
    ShipKind.BATTLESHIP: ShipStats(movement=4, hp=12, damage=4, asw=1, cost=10),
    ShipKind.CARRIER: ShipStats(movement=4, hp=7, damage=2, asw=1, cost=10),
    ShipKind.CRUISER: ShipStats(movement=4, hp=8, damage=3, asw=2, cost=7),
    ShipKind.DESTROYER: ShipStats(movement=3, hp=6, damage=2, asw=4, cost=4),
    ShipKind.SUBMARINE: ShipStats(
        movement=3, movement_submerged=1, hp=4, damage=4, asw=1, cost=4
    ),
    ShipKind.PATROL_BOAT: ShipStats(movement=6, hp=2, damage=1, asw=2, cost=2),
}

DEFAULT_FLEET: dict[ShipKind, int] = {
    ShipKind.BATTLESHIP: 2,
    ShipKind.CARRIER: 2,
    ShipKind.CRUISER: 4,
    ShipKind.DESTROYER: 8,
    ShipKind.SUBMARINE: 8,
    ShipKind.PATROL_BOAT: 8,
}


@dataclass
class MapConfig:
    # Sized to fit on-screen without panning at the default hex_pixel_size on
    # most laptop screens. For a bigger map that requires panning to see the
    # whole thing, see configs/large.json.
    width: int = 50
    height: int = 25
    seed: int | None = None
    noise_scale: float = 7.5
    octaves: int = 4
    # Perlin noise (roughly -1..1) minus sea_level defines a continuous
    # elevation field; elevation > 0 is land, <= 0 is sea -- see tla.elevation.
    sea_level: float = 0.15
    # A hex is LAND if more than this fraction of its elevation-raster
    # samples are above sea level; otherwise it's SEA. There is no separate
    # "shore" terrain -- coastal land hexes (bordering a sea hex) are simply
    # where ports may be placed, see tla.mapgen._place_ports.
    land_area_threshold: float = 0.10
    # Elevation raster resolution, as a multiple of hex_pixel_size -- higher
    # means finer-grained shore detection and a smoother drawn coastline.
    elevation_supersample: int = 4
    # Pixel scale shared by map generation (elevation raster spacing) and
    # rendering (hex drawing size), so both stay in sync.
    hex_pixel_size: float = 18.0
    # A generated map is rejected (see tla.mapgen.generate_map) unless
    # every sea hex is within `max_route_distance_fraction * max(width,
    # height)` real sea-route hexes of one of the (up to two) shortest
    # routes between the two sides' ports -- see tla.mapgen.has_sea_route_
    # coverage. Without this, a map can pass every other playability
    # condition while still burying a large stretch of open ocean nowhere
    # near anywhere the two sides could plausibly ever meet -- user's own
    # diagnosis of a real generated map. A fraction of map size rather than
    # a flat hex count so it scales with the map instead of needing its
    # own per-config retuning -- empirically, the typical (median, across
    # several seeds) real gap on a random candidate map sits at roughly
    # 0.5-0.55x the longer map dimension on both this module's small
    # default map and configs/large.json's much bigger one; 0.6 sits just
    # above that median on both, so it still meaningfully rejects the
    # worst outlier candidates without making an already-rare acceptable
    # candidate (see has_fully_connected_sea) rarer still by compounding
    # with an overly strict threshold.
    max_route_distance_fraction: float = 0.6
    # How many candidate maps generate_map will try (each with a different
    # derived seed) before giving up and raising -- see PortConfig.
    # min_port_sea_neighbors and tla.mapgen.has_wide_enough_sea_passage,
    # two of the several conditions a candidate map/port-placement must
    # all pass -- see tla.mapgen._map_is_playable. 100, not a smaller round
    # number, because has_fully_connected_sea (requiring literally zero
    # stray disconnected ponds anywhere, not just away from a port) can
    # take several dozen attempts to satisfy by chance even at this
    # module's own default map size -- an empirical sweep of 30 seeds at
    # that size found one needing 66 attempts and none needing more.
    max_generation_attempts: int = 100


@dataclass
class PortConfig:
    ports_per_player: int = 4
    min_port_spacing: int = 4
    # A generated map is rejected (see tla.mapgen.generate_map) unless
    # every port has at least this many sea-hex neighbors -- fewer would
    # let a single blockading ship pin a port shut right at its own
    # doorstep, with no other way in or out at all.
    min_port_sea_neighbors: int = 2
    # A generated map is also rejected unless every pair of a single
    # player's own ports has a real sea-route distance (see
    # tla.mapgen.has_allied_ports_within_sea_range) within this fraction
    # of the longer map dimension -- a port can look close to its
    # teammates by plain hex distance while actually sitting a long way
    # around by the only sea route available (e.g. the far side of an
    # island), letting the enemy mass against it long before
    # reinforcements could arrive by sea (user's own reported game: one
    # side had an isolated port exactly this way, and it decided the
    # game). A fraction of the map's own size, not a flat hex count, for
    # the same reason MapConfig.max_route_distance_fraction is -- scales
    # automatically with map size instead of needing its own per-size
    # retuning.
    max_allied_port_sea_distance_fraction: float = 0.5


@dataclass
class ShipStatsConfig:
    stats: dict[ShipKind, ShipStats] = field(
        default_factory=lambda: dict(DEFAULT_SHIP_STATS)
    )


@dataclass
class FleetConfig:
    counts: dict[ShipKind, int] = field(default_factory=lambda: dict(DEFAULT_FLEET))
    # Optional per-player override -- if a player's id is a key here, their
    # starting fleet uses ONLY this dict instead of `counts` above (not
    # merged with it). Lets a scenario config give the two sides genuinely
    # different starting fleets (e.g. an equal-cost matchup test: one side
    # all Battleships, the other all Destroyers) -- see
    # tla.fleet_setup.place_initial_fleets. `None` (the default) keeps
    # every existing config's symmetric behavior unchanged; a player with
    # no entry here still falls back to the shared `counts`.
    counts_by_player: dict[PlayerId, dict[ShipKind, int]] | None = None


@dataclass
class ProductionConfig:
    # Added to *each* controlled, unoccupied port every turn -- not a
    # shared budget split across ports, so a player's total production
    # scales with how many ports they control.
    points_per_turn: int = 5
    # A port's own dry dock is normally a player's explicit choice (see
    # tla.production.choose_production) -- this is only the AI/default
    # fallback pool for an eligible port: tla.production.
    # auto_choose_production picks one kind at random each time, weighted
    # by that kind's own cost so cheaper kinds are picked more often --
    # every kind in this list ends up with roughly the same total points
    # spent on it over time, not roughly the same number of picks (e.g. a
    # Patrol Boat costing a tenth of a Battleship gets built roughly ten
    # times as often). Not responsive to the opponent's own fleet or
    # production in any way -- still a fixed, context-free pool, just
    # randomized instead of a round-robin order (the name "build_order"
    # predates that and is now a misnomer, kept only because it's also
    # the on-disk config/replay JSON key).
    build_order: list[ShipKind] = field(
        default_factory=lambda: [
            ShipKind.BATTLESHIP,
            ShipKind.CARRIER,
            ShipKind.CRUISER,
            ShipKind.DESTROYER,
            ShipKind.SUBMARINE,
            ShipKind.PATROL_BOAT,
        ]
    )
    # Optional per-player override, same idea as FleetConfig.
    # counts_by_player -- a player's own sequence entirely replaces the
    # shared `build_order` above for their ports, rather than merging with
    # it (see tla.production.run_production). `None` (the default) keeps
    # every existing config's symmetric behavior unchanged.
    build_order_by_player: dict[PlayerId, list[ShipKind]] | None = None
    # A hard cap on each player's own total living ship count, checked
    # independently per player (one side hitting it never affects the
    # other's own production) -- added for a large map, where an
    # unbounded fleet over a long game gets slow to simulate and tedious
    # for a human to manage. 0 means no cap (today's behavior,
    # unchanged). Once a player is at or over the cap, a port that would
    # otherwise spawn its next ship this turn still banks its points
    # (see tla.production.run_production) -- it just doesn't spend them
    # or advance build_order's own position yet, so nothing earned is
    # ever lost. The instant that player's count drops back under the
    # cap (losses, mainly), the next port processed with enough already-
    # banked points spawns immediately -- no separate resume state
    # needed, since this is checked fresh every call, not latched.
    max_ships: int = 0


@dataclass
class CombatConfig:
    ac_bonus_radius: int = 2
    ac_bonus_amount: int = 1


@dataclass
class FowConfig:
    """Fog of war: when enabled, a player can't see the enemy's ships
    unless they're within vision -- see tla.fow.visible_hexes_for."""

    enabled: bool = True
    # Every hex within this many steps of one of the player's own ships.
    ship_visibility_radius: int = 1
    # Every hex within this many steps of a port the player controls, or
    # one of their own aircraft carriers -- both see further than a
    # regular ship does.
    port_and_carrier_visibility_radius: int = 4


@dataclass
class TrainingConfig:
    """First-time-player aids -- off by default, so a returning player's
    experience is unchanged. When enabled: hovering any hex shows a
    plain-language explanation of what it is and why it matters (land
    vs. sea vs. a port; a ship's own movement/surface-submerge rules),
    and some notifications that are normally a brief, non-blocking toast
    (see tla.rendering.game_view's/web/js/game.js's own Toast(s)) are
    expanded into a modal message the player has to read and dismiss
    instead -- see each renderer's own training-mode call sites for
    exactly which ones."""

    enabled: bool = False


@dataclass
class SoundConfig:
    """Sound effects (attack, sink, your-turn chime) -- see
    tla.rendering.sound.play, the sole reader of this."""

    enabled: bool = True
    volume: float = 0.5


@dataclass
class TimerConfig:
    """Optional per-move thinking-time limit for a human player's own
    movement phase -- see tla.rendering.game_view.GameView's
    turn_timer_remaining/_turn_timer_paused/on_update for how this is
    enforced: once time runs out, ready or not, the phase ends exactly
    as if Enter had been pressed (any in-progress drag is aborted, not
    committed -- nothing beyond what was already moved this phase is
    lost). Counts down only during actual real time the player could be
    acting on their own move -- paused while any blocking modal overlay
    is up (a battle decision, the after-action report, help, etc. -- see
    _turn_timer_paused), so a long battle or dialog doesn't silently eat
    into the next move's own thinking time. Never applies to an
    AI-controlled seat -- AiConfig.turn_pacing_seconds already paces
    that, and it isn't "thinking" in the sense this is about.

    seconds <= 0 (the default) disables the timer entirely -- unlimited
    time, today's behavior, unchanged."""

    seconds: float = 0


@dataclass
class AiConfig:
    """Tuning knobs for tla.ai.NaivePolicy -- see that module for how each
    is used."""

    # A carrier retreats toward its escorts once a visible enemy battleship,
    # cruiser, or submarine -- the kinds that can actually hurt a carrier in
    # a fight, per tla.ai.policy._DANGEROUS_TO_CARRIER_KINDS -- could reach
    # (and so attack) its hex on that enemy's own next turn; a destroyer or
    # patrol boat alone doesn't trigger it. See tla.ai.policy.
    # _enemy_reachable_next_turn for that reachability check -- a real one
    # (terrain/other ships accounted for, each kind's own actual movement
    # stat), not a flat hex-distance radius (an earlier version of this
    # used one; abandoned after self-play showed no single radius working
    # well across map/ship-movement scales -- too tight and it doesn't
    # notice real threats, too loose and it freezes the carrier's advance
    # entirely). Modeled on a human player's own reported tactic: advance
    # a couple hexes at a time, and don't stop somewhere a dangerous enemy
    # could reach and hit you on its own turn.
    #
    # How many of its own movement points a carrier holds back each turn
    # when advancing toward a task-force goal, rather than spending its
    # full budget -- see tla.ai.policy._choose_carrier_destination. Same
    # human tactic as above, described precisely: advance one hex, and if
    # nothing dangerous has come into view, advance one more next turn --
    # never committing more than a single hex per turn while blind, so a
    # threat sitting just past the carrier's own vision (see FowConfig.
    # port_and_carrier_visibility_radius) gets one more chance to be
    # spotted before the carrier closes the rest of the gap itself. 3
    # (leaving 1 of the carrier's 4 movement to actually spend) is that one
    # hex; a real game (see the project's own carrier-formation memory)
    # showed a 2-hex version of this same reserve let a carrier jump clean
    # over a threat sitting one hex past its own vision, straight into
    # that threat's own reach, without either side ever having seen the
    # other first.
    carrier_advance_reserve: int = 3
    # tla.ai.policy._carrier_scouting_advance: master switch for hex-by-
    # hex carrier scouting, replacing carrier_advance_reserve/_carrier_
    # cautious_max_steps above for any carrier that isn't threatened,
    # retreating, or needing a cohesion correction this turn (see
    # _carrier_scouting_eligible) -- every other carrier still goes
    # through the unchanged flat-reserve path regardless of this flag.
    # Instead of committing a single capped multi-hex move blind, the
    # carrier takes one real hex at a time and rechecks DANGEROUS_TO_
    # CARRIER_KINDS reachability against freshly recomputed vision after
    # each hop (a real position change genuinely reveals more of the
    # board -- FowConfig.port_and_carrier_visibility_radius moves with
    # the ship), falling back exactly one hop if a hop turns out unsafe.
    # This also naturally avoids the exact failure the flat reserve above
    # was raised to 3 (from 2) to prevent -- jumping a multi-hex move
    # clean over a threat sitting just past the carrier's own vision,
    # straight into that threat's reach, with neither side ever having
    # seen the other first -- since a hop-by-hop advance re-derives
    # danger_hexes from fresh vision before choosing *each* next hex, not
    # once before the whole move. A real replay review (game61) found
    # the flat reserve throttling a carrier to 1 hex/turn even through a
    # completely fog-blind opening with nothing dangerous anywhere
    # nearby. Default **False**, deliberately -- a bare AiConfig() (no
    # task_force_max_separation set) showed a real stall (seed 3 of
    # tests/test_ai_selfplay.py's own regression seeds, never reached a
    # winner in 1000 turns): an unbounded carrier could outrun its own
    # combat-bogged force with nothing to rein it back in (see
    # _carrier_scouting_eligible's cohesion check, a no-op whenever
    # max_separation is unset). Under configs/dev.json's actual settings
    # (max_separation=4, the cohesion cap present), a head-to-head
    # self-play sweep across seeds 1/2/3/4/6 showed no stalls and
    # faster-or-equal turns-to-winner on 4 of 5 (e.g. seed 6: 627 -> 315
    # turns), same winner either way -- confirmed worth enabling, but only
    # together with a real max_separation, so it's turned on in configs/
    # dev.json itself (next to that setting) rather than defaulted here,
    # where nothing guarantees the two travel together.
    carrier_scouting_enabled: bool = False
    # tla.ai.policy._carrier_scouting_advance: how many of a scouting
    # carrier's own movement points stay unspent as a guaranteed one-hex
    # retreat "escape hatch" -- retreating costs a real movement point
    # same as any other move (tla.movement.move_ship has no special-cased
    # undo anywhere in this codebase), so a carrier that spent its entire
    # budget advancing and only then discovered a threat on the final hop
    # would otherwise have nothing left to fall back with. 1 is the
    # minimum that guarantees an affordable retreat from any hop actually
    # taken -- deliberately much smaller than carrier_advance_reserve,
    # since the safety here comes from verifying each hop's real vision,
    # not from staying artificially close to the last known-clear hex.
    carrier_scout_retreat_reserve: int = 1
    # tla.ai.policy._carrier_formation_destination: master switch for a
    # carrier's task-force-goal advance to actively seek a position that
    # maximizes how many of its force's projected AC-bonus-eligible
    # escorts (battleship/cruiser/destroyer) end this turn within
    # CombatConfig.ac_bonus_radius of it, instead of simply advancing
    # straight toward the goal (_carrier_cautious_step_toward, the prior
    # and still-default behavior). Among positions tied on coverage,
    # prefers one no DANGEROUS_TO_CARRIER_KINDS enemy could reach next
    # turn -- credited even against a screen that will only exist once
    # escorts finish their own move this turn -- falling back to the
    # least-exposed coverage-tied position rather than refusing to move.
    # Remaining ties favor whichever position best matches the force's
    # Strategy this turn.
    #
    # Born from a replay review (game62): the human attacker's carriers
    # had 2-3 of 3 in ac_bonus_radius of each fight, the AI defender's
    # only 1-2 of 3 (one entirely uninvolved) -- reworking the same
    # battle with the AI's carriers hypothetically repositioned for
    # coverage turned a 3-ships-lost-for-1 rout into a roughly even
    # trade.
    #
    # Default False, pending the same kind of self-play validation
    # carrier_scouting_enabled required -- in particular a bare
    # AiConfig() (no task_force_max_separation set) self-play check, not
    # just a configs/dev.json-flavored one: that flag alone looked
    # stall-free and clearly beneficial under dev.json's separation cap
    # but stalled a real seed without one, since an unconstrained carrier
    # had nothing reining it back to its own force. This flag changes
    # carrier positioning in a similarly unconstrained way and needs the
    # identical check before any default or configs/dev.json flip.
    carrier_formation_optimization_enabled: bool = False
    # tla.ai.policy._carrier_screen_destination: master switch for a
    # standing screen between each of a force's carriers and any nearby
    # enemy of the matching weight class -- an own battleship/cruiser
    # screens an enemy battleship/cruiser within carrier_heavy_screen_
    # radius, an own destroyer/submarine screens an enemy (surfaced)
    # destroyer/submarine within carrier_light_screen_radius -- rather
    # than leaving escort positioning to whatever a reactive pass (port/
    # carrier defense) happens to produce.
    #
    # Born from a replay review (game65): compute_carrier_defense_
    # directives swept nearly the AI's whole fleet into ad hoc "close the
    # distance on the threat" duty the instant one enemy battleship came
    # within range of a carrier -- each ship moving independently, no
    # coordination -- which is how a destroyer ended up exposed in front
    # while two battleships ended up too far away to matter, and all
    # three of the AI's carriers (moving last, since nearly everyone else
    # had already been claimed) got caught with zero real screen and lost
    # two of three in one turn. User's own doctrine, from direct
    # playtesting.
    #
    # Default False, pending the same self-play validation every prior
    # carrier-positioning flag this session has required -- in particular
    # a bare AiConfig() check, not just a configs/dev.json-flavored one.
    carrier_screen_enabled: bool = False
    # Radius (plain hex distance from the carrier) within which a visible
    # enemy battleship or cruiser counts as needing a heavy screen -- see
    # carrier_screen_enabled.
    carrier_heavy_screen_radius: int = 4
    # Radius (plain hex distance from the carrier) within which a visible,
    # surfaced enemy destroyer or submarine counts as needing a light
    # screen -- see carrier_screen_enabled.
    carrier_light_screen_radius: int = 3
    # Seconds paced between each AI ship's move, so a human opponent can
    # watch an AI turn unfold instead of it resolving instantly.
    turn_pacing_seconds: float = 0.4
    # Task forces (see tla.ai.task_force) -- an AI-internal grouping of
    # ships pursuing one shared strategic goal, never visible outside the
    # AI itself.
    # Max hex distance a ship can be pulled into a forming force.
    task_force_gather_radius: int = 3
    # Cap on a force's size at the instant it *first forms* (anchor
    # included) -- not how big it can ever grow. A force seeded this small
    # then grows toward task_force_target_max_size afterward, turn by
    # turn, via recruit_into_open_forces -- deliberately kept separate
    # (rather than just raising this instead) so a force never forms
    # already-huge in one shot, only builds up to that size gradually.
    task_force_max_size: int = 4
    # Below this many members after casualties, a force dissolves; also
    # the minimum size to bother forming a non-carrier-anchored force.
    task_force_min_size: int = 2
    task_force_allow_non_carrier_forces: bool = True
    # If set, a non-submarine force member advancing toward a non-RETREAT
    # goal (tla.ai.policy.choose_task_force_destination) won't let its own
    # sea-route progress toward that goal get more than this many hexes
    # ahead of the force's own straggler (its slowest-progressing living
    # non-submarine member) -- it redirects toward the straggler instead
    # of continuing to advance. None (default) leaves cohesion purely
    # emergent from the shared per-turn pace cap (_compute_force_pace),
    # which bounds *speed* but not the position drift that different
    # members' independent path choices (favorable attacks taken, escort
    # rerouting, etc.) can still accumulate turn over turn.
    task_force_max_separation: int | None = None
    # Turns with no strict improvement in distance-to-goal before a force
    # gives up on its current goal and gets reassigned a new one -- the
    # fix for a ship/force camping forever next to a fight it can't win.
    task_force_stall_turns: int = 8
    # Consecutive turns a force can lose a member while also making no
    # progress toward its goal (see is_attritting) before that alone
    # triggers a retreat, same as is_outnumbered would -- an enemy
    # reinforcing piecemeal can keep a fight looking "close" turn after
    # turn without ever presenting one clearly-superior force at a single
    # instant, so a force can bleed to death in a stalled fight that
    # is_outnumbered's own instantaneous group-power check never flags.
    # (Lowering task_force_stall_turns instead -- reassign sooner rather
    # than retreat sooner -- was tried first and reverted: self-play
    # showed forces abandoning goals before they had a real chance to
    # succeed, stalling otherwise-winnable games. This is the version of
    # the fix that held up under the same 20-seed sweep.)
    task_force_attrition_turns: int = 3
    # Radius (from any force member) within which enemies count as
    # "nearby" for the is_outnumbered check.
    task_force_threat_radius: int = 4
    # How much clearer the disadvantage must be than a bare tie before a
    # force retreats -- 0 means retreat the instant the race would go
    # against it. Also the margin used to decide when a *retreating* force
    # has recruited enough to safely resume -- see task_force_max_retreat_
    # turns. A margin of 0 was originally found to be *far* too
    # trigger-happy on its own: self-play showed otherwise-winnable games
    # never concluding, because a retreating force could get stuck unable
    # to clear even a zero margin against its frozen threat snapshot,
    # having also retreated too readily in the first place. That regression
    # is specific to margin 0 with no other way to stop retreating --
    # retesting after adding retreat_cancel_port_distance (an independent,
    # non-strength way to end a retreat) showed the same margin of 0 winning
    # a head-to-head tournament ~62% of the time against the old default (4)
    # with zero non-convergent games across a 20-seed sweep, since a force
    # is no longer solely dependent on clearing this margin to ever resume.
    task_force_outnumbered_margin: int = 0
    # A retreating force keeps retreating toward its rally port -- absorbing
    # nearby unassigned ships via recruit_into_open_forces the same as any
    # other open force -- until its own current strength clearly outmatches
    # (by task_force_outnumbered_margin) whatever it retreated from, not for
    # a fixed number of turns; home isn't safety in itself, it's just where
    # new production shows up to actually change the balance. This caps how
    # long ONE continuous retreat is allowed to chase that condition before
    # giving up instead -- reassigning the goal exactly like a stall does --
    # in case the opponent is reinforcing just as fast and the force would
    # otherwise never catch up. Generous relative to task_force_stall_turns
    # (8) and task_force_attrition_turns (3) since the whole point here is
    # giving real production time to matter.
    task_force_max_retreat_turns: int = 15
    # A retreating force also stops retreating -- regardless of whether it
    # has actually out-grown what it retreated from -- once it comes within
    # this many hexes (real sea route, not straight-line) of one of its own
    # controlled ports. Rationale: retreating helps an attacker advance
    # unopposed more than it helps the defender, since the defender bleeds
    # ships either way and a fight near home still slows the attacker down
    # while staying close to where new production actually arrives -- so
    # once a force is already that close, standing and fighting is worth
    # more than continuing to retreat purely because it hasn't cleared
    # task_force_outnumbered_margin yet. Confirmed via a self-play
    # head-to-head tournament (30 seeds, both sides swapped): every
    # threshold from 1 to 100 hexes beat "disabled" ~60-63% of the time,
    # with results essentially flat across that whole range -- the value
    # itself barely matters (the real fix is having *any* non-strength way
    # to stop retreating), so 8 was picked on the original strategic
    # reasoning above, not because the data preferred it specifically. See
    # project_retreat_cancel_near_port memory for the full experiment.
    # None disables this, leaving the strength check as the only way to
    # stop retreating (the pre-tournament behavior).
    retreat_cancel_port_distance: int | None = 8
    # Whether resuming via retreat_cancel_port_distance (as opposed to
    # actually out-growing the threat) also resets turns_since_progress/
    # best_progress_distance for the force's goal, same as a strength-based
    # resume always does. False (default) keeps the prior progress tracking
    # intact across a distance-based resume instead -- found necessary
    # after a real game showed a force cycling trigger-retreat-resume-
    # repeat near its own territory, each fast, cheap resume erasing
    # hard-won progress toward a distant goal and trapping the whole war
    # near one side of the map. A head-to-head self-play tournament (30
    # seeds, both sides swapped, both a 14x10 and a 20x12 map) came back an
    # even 48-50% against the old (True) behavior either way -- not a
    # measured improvement, but no measured cost either, and it directly
    # fixes a diagnosed, reproducible failure mode the aggregate win-rate
    # metric is apparently too coarse to reward or punish. See
    # project_retreat_cancel_near_port memory for the full experiment,
    # including a second candidate fix (capping how far a retreat travels)
    # that was tried and NOT adopted -- it measurably regressed in one of
    # the two tournament configurations.
    reset_progress_on_distance_resume: bool = False
    # If set, a retreating force's movement target is capped to this many
    # hexes along the real sea route toward its rally port (see
    # rally_point/_pullback_waypoint), not the port itself -- so a force
    # already reasonably safe doesn't have to fully retreat before the
    # resume checks above can apply. None (default) retreats all the way
    # to the rally port, as before.
    retreat_pullback_hexes: int | None = None
    # Below this many members, a force is "open" and actively recruits
    # nearby unassigned ships (see tla.ai.task_force.recruit_into_open_
    # forces) instead of them always spinning up a new, separate force.
    # Distinct from task_force_min_size (the dissolution floor) -- a force
    # can be open without being anywhere near dissolving.
    task_force_target_min_size: int = 12
    # Recruitment stops once a force reaches this many members -- the real
    # ceiling on how big a force ever gets, as opposed to task_force_max_
    # size (only the cap at the moment a force first forms).
    task_force_target_max_size: int = 20
    # How far a stray/new ship can be from an open force's centroid and
    # still be pulled into it. Deliberately larger than
    # task_force_gather_radius (used only at the instant a force first
    # forms, among already-co-located ships) -- a reinforcement (e.g. a
    # newly produced ship spawning at a home port) needs to reach a force
    # that may already be deployed far away.
    task_force_recruit_radius: int = 10
    # Port-defense doctrine (see tla.ai.task_force.compute_port_defense_
    # directives), specified directly by the user from their own playtest
    # strategy: a controlled port is "threatened" once a visible enemy is
    # within this many sea hexes of it.
    port_defense_trigger_radius: int = 4
    # Only a player's own ships within this many sea hexes of a threatened
    # port are considered as candidate responders -- anything farther is
    # judged too far to arrive in time and is left doing whatever it's
    # already doing rather than recalled.
    port_defense_response_radius: int = 8
    # How much stronger the threat must be (see tla.ai.task_force.
    # outmatched) before responders fall back to a single delaying
    # blocker instead of counterattacking as a group. 0 -- the default,
    # matching the user's own stated doctrine -- means "counterattack as
    # long as we're at least as strong," not strictly stronger.
    port_defense_margin: int = 0
    # Carrier-defense doctrine (see tla.ai.task_force.compute_carrier_
    # defense_directives), specified directly by the user after a real
    # game showed the naive AI declining to engage a dangerous enemy
    # converging on one of its own carriers, purely because the fight
    # itself was an exact tie -- a mutual kill is still far better than
    # losing an unescorted carrier for nothing next turn. No separate
    # trigger radius here (unlike port defense's own): a carrier is
    # "threatened" exactly when `tla.ai.task_force.enemy_reachable_next_
    # turn` says a dangerous-kind enemy could reach its hex, the same
    # real reachability check its own individual retreat already uses.
    # Only a player's own ships within this many sea hexes of a
    # threatened carrier are considered as candidate responders --
    # anything farther is judged too far to arrive in time.
    carrier_defense_response_radius: int = 8
    # Same meaning as port_defense_margin, for carrier defense: 0 means
    # "counterattack as long as we're at least as strong as the threat,"
    # not strictly stronger.
    carrier_defense_margin: int = 0
    # Consecutive turns a single ship can be assigned a port/carrier-
    # defense counterattack directive without actually landing an attack
    # (tla.ai.policy._port_defense_destination/_carrier_defense_
    # destination's own favorable/tie-tolerant checks both declining,
    # every turn, leaving only the close-the-distance fallback) before it
    # gives up on this defense response and reverts to ordinary movement
    # for a turn -- letting the group's *other* responders continue
    # unaffected (this is one ship's own giving-up, not the group's
    # counterattack-vs-block decision, which tla.ai.task_force.
    # compute_port_defense_directives/compute_carrier_defense_directives
    # still make once, fresh, every turn).
    #
    # Fixes a real bug found via replay review: a losing counterattacker
    # used to be walked straight onto the threat's own hex regardless of
    # its own matchup (see _step_toward's `avoid` fix in the same two
    # functions) -- an unconditional, if self-destructive, attack. Once
    # that was fixed to correctly decline the fight instead, self-play
    # showed the *new* failure mode this guards against: nothing told the
    # ship to stop perpetually shadowing a threat it will never be able
    # to beat, so it could camp there indefinitely -- unlike a task
    # force's own goal, which already has exactly this kind of stall
    # detection (task_force_stall_turns). Smaller than task_force_stall_
    # turns (8) since camping next to a live danger is worse than
    # stalling on a goal far from one; giving up quickly just hands the
    # ship back to its task force's own (already-tested) stall handling.
    #
    # Counted per ship, not per directive/threat -- see NaivePolicy's own
    # tracking: the count resets to 0 the instant the ship lands a real
    # attack, and is dropped entirely (not just reset) the first turn the
    # ship isn't a counterattack candidate at all, so an old count can
    # never quietly carry over and pre-exclude a ship from a later,
    # unrelated threat. A block-role responder (a deliberate, expected-
    # loss sacrifice, not a repeatedly-declined fight) is never tracked
    # here at all.
    defense_stall_turns: int = 3
    # tla.ai.enemy_model.EnemyModel: a tracked enemy ship unseen for more
    # than this many turns is folded back into its kind's pool (its
    # individual position belief merged into the shared per-kind field,
    # its own id-level tracking dropped) rather than keeping an
    # ever-more-diffuse per-ship field alive forever. Bounds how many live
    # per-ship fields a long game accumulates; purely a memory/performance
    # knob, not a fairness one -- a folded-back ship's belief mass is
    # preserved, just merged into a coarser bucket.
    enemy_model_stale_turns: int = 10
    # tla.ai.enemy_model.EnemyModel._diffuse_all: whether a never-
    # individually-sighted ship's belief (KindPool.field only --
    # TrackedShip.field, a ship we've actually seen before, keeps plain
    # isotropic diffusion regardless; we know less about a total
    # stranger's intent than a ship whose real last heading we observed)
    # diffuses biased toward this player's own currently most-threatened
    # controlled port at max speed, instead of spreading evenly in every
    # direction -- "assume an unsighted new arrival is heading somewhere
    # on purpose." Same total believed mass either way, just reshaped.
    # False reverts every KindPool to the original pure random walk.
    enemy_model_directional_diffusion: bool = True
    # tla.ai.global_strategy.compute_posture: how much clearer an edge (in
    # the same "rounds to kill" units tla.ai.task_force.outmatched already
    # uses) than the default-0 local-tactical margins before the *global*
    # force-balance assessment calls a player aggressive/defensive rather
    # than neutral -- a global posture shift shouldn't flip on the same
    # hair-trigger a single local fight does.
    posture_margin: int = 2
    # tla.ai.global_strategy.posture_adjusted_ai_config: how far
    # task_force_outnumbered_margin/port_defense_margin/
    # carrier_defense_margin move under a non-neutral posture (aggressive
    # raises them, defensive lowers them, by this same amount for all
    # three -- see that function's own docstring for why one shared delta
    # applies uniformly). Deliberately modest to start.
    posture_margin_shift: int = 1
    # tla.ai.tactics.action_value: weight applied to a target's own damage
    # stat when a candidate attack is predicted to secure its kill this
    # turn -- concretely operationalizes "finishing off a target is worth
    # exactly the future damage-per-round it stops dealing," not an
    # arbitrary flat bonus (a real user complaint: two half-damaged
    # survivors both still hit back next turn, a sunk ship never does).
    # 1.0 means this term enters action_value on the same raw-damage-stat
    # scale matchup_score's own race already uses -- a starting point for
    # self-play tuning, not a settled value.
    tactics_kill_weight: float = 1.0
    # tla.ai.tactics.secure_kills_pass: caps how many of the player's own
    # ships get chained onto one joint-kill target when no single one can
    # solo-secure it -- bounds that pass's cost (O(group_size^2) per
    # target) and stops it from over-committing the whole fleet to one
    # kill at the expense of every other ship's turn. One less than
    # task_force_max_size (4) -- a full 4-ship pile-on is already an
    # extreme case better left to the ordinary per-ship loop's emergent
    # behavior than to this deliberately narrow coordination pass.
    tactics_max_focus_fire_group: int = 3
    # Master switch for tla.ai.tactics (the kill-prioritization pass and
    # action_value-based target ranking) -- False reverts to the prior
    # matchup_score-only behavior. Purely so self-play tuning/regression
    # can A/B the two directly.
    tactics_enabled: bool = True
    # tla.ai.policy: whether a task force's submarine participates in
    # cohesion (_cohesion_destination) and shared pacing (_compute_force_
    # pace/_choose_destination) the same as any other member, instead of
    # being unconditionally exempt from both. Ship.max_movement already
    # gives a submarine the right budget for whichever state it's in (full
    # speed surfaced, a crawl submerged), so this alone makes a force
    # travel normally with a surfaced sub and deliberately slow to the
    # sub's pace once it submerges near a visible enemy -- the user's own
    # tested doctrine: keep the sub in formation so an attacking enemy is
    # likely to end up fighting the one ship that barely takes damage,
    # not picking off the fleet's real firepower. False restores the
    # prior unconditional exemption -- found via replay review after a
    # lone submarine, with no cohesion holding it back, raced several
    # hexes ahead of its own task force and was picked off alone.
    submarine_task_force_cohesion: bool = True
    # tla.ai.task_force.apply_defensive_port_priority: how far (sea
    # hexes, real route) an active CAPTURE_PORT force is allowed to be
    # recalled from to instead go defend a threatened controlled port --
    # only considered at all when no free (goal-less or BLOCKADE) force
    # is available, so an offense in progress is never abandoned for a
    # threat that's too far to actually get back to in time. Same default
    # and "close enough to matter" scale as port_defense_response_radius,
    # expressed directly in hexes rather than an estimated turn count --
    # this codebase's other distance knobs (port_defense_trigger_radius,
    # retreat_pullback_hexes) work the same way, none of them model a
    # specific force's own pace either.
    defend_port_recall_max_distance: int = 8
    # tla.ai.policy._weighted_damage: extra value credited to a carrier
    # beyond its own modest damage stat (2), reflecting the assist bonus
    # it grants nearby eligible ships (or removes from the enemy's side
    # when it's the one sunk) -- so a carrier-losing trade scores clearly
    # worse than its bare attack stat would suggest, and sinking an enemy
    # carrier scores clearly better.
    carrier_assist_value: float = 2.5
    # tla.ai.task_force.update_task_force_stance's third retreat trigger:
    # tla.ai.policy._project_engagement_value's score must be at least
    # this before a force commits to its normal advance this turn --
    # below it, retreat instead. Negative means some net loss is still
    # tolerated (this is about avoiding a clearly bad trade, not
    # requiring a guaranteed win) -- a starting point for self-play
    # tuning like every other threshold introduced this session.
    min_engagement_value: float = -0.25
    # tla.ai.policy._project_engagement_value: whether a force's at-risk
    # assessment also treats a believed-but-never-sighted enemy
    # concentration (tla.ai.enemy_model.EnemyModel.expected_strength_near,
    # around a member's *projected* end-of-turn position) as a threat, the
    # same way a visible enemy that could reach and secure-kill that
    # position already is -- extends "should this force retreat/hold
    # instead of advancing" to account for fog, not just what's currently
    # on screen. False restores the prior visible-enemies-only at_risk
    # assessment.
    probable_threat_engagement_enabled: bool = True
    # tla.ai.policy._project_engagement_value: radius (straight-line sea
    # hexes -- expected_strength_near/mass_near are hexes_in_range-based,
    # not a real sea-route reachability check the way
    # enemy_reachable_next_turn is for the visible half of this same
    # function) around a member's projected position to sum believed
    # enemy damage over, when probable_threat_engagement_enabled. 6 -- the
    # fastest ship kind's (patrol boat) movement stat -- is a defensible
    # upper bound on how far whatever's actually out there could have
    # closed in one turn, even though any single believed contributor
    # might be slower.
    probable_threat_radius: int = 6
    # tla.ai.policy._reevaluate_strategy_on_new_sightings: whether a task
    # force's AGGRESSIVE/ADVANCE/HOLD/RETREAT pick and retreat-stance check
    # (normally computed once per turn, off whatever's visible before that
    # turn's own ships have moved) gets re-run whenever a ship sighted
    # later in the same turn -- revealed by the fleet's own ships advancing
    # and their vision moving with them -- wasn't accounted for in the
    # original pick. A real replay review (game61, turn 6) found a force
    # advance blindly past 2 newly-revealed enemy battleships mid-turn with
    # no mechanism to reconsider until the turn after. Default False
    # pending self-play comparison -- flip once confirmed no worse, same
    # caution as carrier_scouting_enabled after its own self-play
    # regression this session.
    reevaluate_strategy_on_new_sighting: bool = False

    # tla.ai.move_scoring: a scoring-based replacement for the fixed
    # procedural priority chain (port/carrier defense > carrier scouting >
    # secure_kills_pass > cohesion > screening > carrier-bonus-cohesion >
    # rearguard > goal-advance) that ordinarily decides a task force
    # member's move. Whichever pass claims a ship first wins under that
    # chain regardless of how much better a later-checked option might
    # have been -- e.g. a cruiser ordered to screen a carrier never gets
    # to compare that against a better available multi-kill elsewhere,
    # since screening is simply checked first. This instead evaluates
    # every reachable hex for every still-unresolved member of an
    # ADVANCE/AGGRESSIVE, non-retreating force each iteration and executes
    # only the single highest-scoring (ship, hex) pair across the whole
    # force before re-evaluating everyone else fresh -- see
    # plan_force_movement_scored's own docstring. Port/carrier defense,
    # RETREAT, and HOLD are untouched either way -- see move_scoring's
    # module docstring for the full scope boundary. Default off pending
    # self-play/tournament comparison against the existing procedural
    # path, same caution as every other optional AI capability this
    # session.
    scored_task_force_movement_enabled: bool = False
    # Weight applied to each scoring term in tla.ai.move_scoring.score_move
    # -- see that function's own docstring for exactly what each term
    # measures. Starting values are a reasonable-guess baseline, not yet
    # self-play-tuned; every other weighted AiConfig knob this session
    # (tactics_kill_weight, carrier_assist_value, ...) started the same
    # way and was tuned afterward once the mechanism itself was proven
    # not to stall or misbehave.
    move_score_goal_weight: float = 1.0
    move_score_attack_weight: float = 1.0
    move_score_screen_weight: float = 1.0
    move_score_cohesion_weight: float = 1.0
    move_score_exposure_weight: float = 1.0
    move_score_vision_weight: float = 1.0
    move_score_rearguard_weight: float = 0.5
    # Discourages landing on a port the ship's own side already controls
    # (tla.tile.Tile.port_display_owner == ship.owner) and isn't
    # currently occupied by an enemy -- doing so earns nothing (the hex
    # was already friendly) and, worse, blocks that port's own
    # production from ever spawning a ship it's already paid for while
    # occupied (tla.production.run_production never places a new hull
    # on an occupied hex, no matter how many points are banked). Does
    # not discourage capturing or recapturing a port that ISN'T already
    # the ship's own -- the opposite situation, a deliberate goal, not
    # self-sabotage. Found via a real playtest: a patrol boat wandered
    # onto its own just-built, undefended port for no reason, and (at
    # the time) that silently blocked the port's own production for as
    # long as it sat there -- see also the production-rule fix in the
    # same session, which makes points keep banking while occupied
    # rather than being lost outright, so this term is about not
    # blocking the *spawn* unnecessarily, not about points being lost.
    move_score_own_port_weight: float = 1.0
    # Radius (sea hexes) EnemyModel.mass_near/expected_strength_near use
    # for both the exposure term (any enemy kind) and the vision term's
    # submerged-submarine suppression check (submarines only).
    move_score_sub_threat_radius: int = 3
    # mass_near (0.0-1.0-ish believed-submarine-probability) above this,
    # at a carrier's own candidate hex, suppresses that hex's vision bonus
    # to ~0 -- the carrier's own move-scoring at that point already
    # reflects the exposure risk; this specifically stops the *vision*
    # term from independently pulling a carrier toward danger on top of
    # that, addressing the "probe with a cheap ASW-capable ship first"
    # case without a separate ordering rule (see move_scoring's own
    # module docstring).
    move_score_sub_threat_threshold: float = 0.15
    # tla.ai.move_scoring._attack_term: flat bonus added to an attack's
    # own value, scaled by how close the attacking ship's force is to
    # AiConfig.task_force_target_max_size (0 well below it, this value's
    # full amount once at or above it -- see _readiness_fraction). User's
    # own design and framing, given directly: multiple carriers stacked
    # in one force are a lot more useful than the same carriers split
    # across separate forces (their air-cover bonuses actually stack in
    # a single engagement -- 2 lets a battleship one-shot a destroyer, 3
    # a carrier, 4 a cruiser), so there's no hard one-carrier-per-force
    # rule to begin with (see form_task_forces/recruit_into_open_forces),
    # but a large, well-developed force sitting idle wastes exactly that
    # advantage. This doesn't send a force looking for a fight -- it only
    # ever applies to a destination already being scored as a genuine
    # attack -- just makes it noticeably more willing to actually take
    # one on once it's grown large enough to be dangerous, rather than
    # continuing to hang back the same amount a brand-new force would.
    # Deliberately additive (not a multiplier on the whole attack value)
    # so it nudges a marginal attack toward worth taking without also
    # making an already-bad trade look even worse. Born from a replay
    # review (game88/configs/dev_scored.json): several of a player's
    # own large forces, each near its own target size, sat blockading
    # the same chokepoint indefinitely rather than ever engaging
    # anything -- the deeper fix (how many task forces a player should
    # field, and where -- a "theater" layer) is explicitly deferred by
    # the user's own call; this is the scoped piece addressed now. Not
    # yet self-play-tuned.
    task_force_readiness_bonus: float = 1.0
    # Weight for tla.ai.move_scoring._fog_proximity_term -- a candidate
    # hex's proximity to currently-unseen territory, scaled by how much
    # of the opponent's fleet is still entirely unaccounted for (never
    # individually sighted or inferred from a battle -- see
    # EnemyModel.unresolved_strength), tiered by hex distance to the
    # nearest unseen hex (see move_scoring._FOG_PROXIMITY_TIERS). A
    # deliberately cruder, worst-case-flavored complement to the exposure
    # term's own diffused-belief estimate: that estimate is an *average*
    # concentration, which reads as safe near a wide fog boundary purely
    # because many still-unresolved ships' believed mass is spread thin
    # across everywhere they could plausibly be -- this term doesn't
    # care how thin the average is, only that something unseen remains
    # possible nearby. Born from a replay review (game82, turn 3): a
    # battleship walked itself right up next to a visible enemy
    # battleship, in open sea only 1-2 hexes from genuinely unseen
    # territory, with 7 of the opponent's ships still completely
    # unaccounted for -- the exposure term alone saw essentially zero
    # risk there. 0 unconditionally with fog of war disabled (nothing is
    # ever "unseen" to flag), and 0 unconditionally for a carrier -- see
    # that function's own docstring for why (it's the one ship equipped
    # to resolve its own uncertainty before fully committing, rather than
    # genuinely wandering in blind).
    #
    # Lowered from the original 1.0 after a further replay review
    # (game84/85): at full weight this term didn't just discourage a
    # genuinely blind advance, it dominated goal-progress almost
    # everywhere early in a game (when nearly the whole opponent fleet
    # is still unresolved by construction) regardless of real danger --
    # a non-carrier escort would rather sit at its own starting hex, or
    # even step backward, than take the one available step that happened
    # to point toward any not-yet-scouted hex, since that one term alone
    # could outweigh a dozen hexes' worth of goal-progress. User's own
    # call after seeing it in play: "the bias for the fog should be
    # turned down a bit." Still not self-play-tuned -- a further pass
    # once this mechanism's shape has settled is expected.
    move_score_fog_proximity_weight: float = 0.3

    # How many hexes of its own movement a carrier holds back each turn,
    # unspent on its own goal-seeking, specifically so it has something
    # left to reposition with afterward if a nearby escort's already-
    # committed attack would newly secure a kill with carrier-bonus
    # backup it doesn't have yet (see tla.ai.move_scoring._assist_
    # attacks_with_reserved_carriers). User's own design, including the
    # tension it exists to resolve: a carrier sitting exactly where an
    # escort's fight needs it is also a carrier more exposed than it
    # would otherwise choose to be -- so the reserve is spent only when
    # it actually flips a kill from unsecured to secured (never for a
    # partial assist that doesn't change the outcome), and only the
    # deliberately-withheld tail end of the carrier's own turn is ever
    # at stake, never the whole thing: everything before this is still
    # the carrier's own ordinary, risk-aware move. 0 disables the
    # mechanism entirely (today's behavior -- a carrier spends its whole
    # turn on its own goal/safety, with nothing held back).
    carrier_assist_reserve_hexes: int = 2


@dataclass
class Config:
    map: MapConfig = field(default_factory=MapConfig)
    ports: PortConfig = field(default_factory=PortConfig)
    ship_stats: ShipStatsConfig = field(default_factory=ShipStatsConfig)
    fleet: FleetConfig = field(default_factory=FleetConfig)
    production: ProductionConfig = field(default_factory=ProductionConfig)
    combat: CombatConfig = field(default_factory=CombatConfig)
    fow: FowConfig = field(default_factory=FowConfig)
    ai: AiConfig = field(default_factory=AiConfig)
    sound: SoundConfig = field(default_factory=SoundConfig)
    timer: TimerConfig = field(default_factory=TimerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    # Which side each player is -- "human" (default) or "ai". Session/launch
    # configuration (who's driving each seat), not persisted game state --
    # see main.py's --ai flag and tla.rendering.game_view's use of this to
    # decide when to drive tla.ai.NaivePolicy instead of waiting on input.
    player_kinds: dict[PlayerId, str] = field(
        default_factory=lambda: {PLAYER_A: "human", PLAYER_B: "human"}
    )

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        if path is None:
            return cls()
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        """Same override semantics as `load`, applied directly to an
        already-parsed dict rather than a file path -- for callers with no
        filesystem to read from (e.g. a browser build running under
        Pyodide, handed a config object straight from JS)."""
        return _apply_overrides(cls(), data)


_PLAYER_NAMES = {"a": PLAYER_A, "b": PLAYER_B}


def _apply_overrides(base: Config, data: dict) -> Config:
    map_cfg = replace(base.map, **data.get("map", {}))
    ports_cfg = replace(base.ports, **data.get("ports", {}))

    production_overrides = dict(data.get("production", {}))
    if "build_order" in production_overrides:
        production_overrides["build_order"] = [
            ShipKind(name) for name in production_overrides["build_order"]
        ]
    # "production_by_player": {"a": {"build_order": [...]}, "b": {...}} --
    # a scenario config giving one or both sides their own fixed build
    # sequence instead of the shared one above (see ProductionConfig.
    # build_order_by_player's own docstring). A side with no entry here
    # still falls back to the shared build_order.
    if "production_by_player" in data:
        production_overrides["build_order_by_player"] = {
            _PLAYER_NAMES[name.lower()]: [ShipKind(kind_name) for kind_name in overrides["build_order"]]
            for name, overrides in data["production_by_player"].items()
        }
    production_cfg = replace(base.production, **production_overrides)

    combat_cfg = replace(base.combat, **data.get("combat", {}))
    fow_cfg = replace(base.fow, **data.get("fow", {}))
    ai_cfg = replace(base.ai, **data.get("ai", {}))
    sound_cfg = replace(base.sound, **data.get("sound", {}))
    timer_cfg = replace(base.timer, **data.get("timer", {}))
    training_cfg = replace(base.training, **data.get("training", {}))

    player_kinds = dict(base.player_kinds)
    for name, kind in data.get("player_kinds", {}).items():
        player_kinds[_PLAYER_NAMES[name.lower()]] = kind

    fleet_counts = dict(base.fleet.counts)
    for name, count in data.get("fleet", {}).items():
        fleet_counts[ShipKind(name)] = count
    # "fleet_by_player": {"a": {"battleship": 4}, "b": {"destroyer": 10}}
    # -- a scenario config giving one or both sides a starting fleet that
    # entirely replaces the shared `counts` above (see FleetConfig.
    # counts_by_player's own docstring). A side with no entry here still
    # falls back to the shared `counts`.
    fleet_counts_by_player = None
    if "fleet_by_player" in data:
        fleet_counts_by_player = {
            _PLAYER_NAMES[name.lower()]: {ShipKind(kind_name): count for kind_name, count in counts.items()}
            for name, counts in data["fleet_by_player"].items()
        }
    fleet_cfg = FleetConfig(counts=fleet_counts, counts_by_player=fleet_counts_by_player)

    ship_stats = dict(base.ship_stats.stats)
    for name, overrides in data.get("ship_stats", {}).items():
        kind = ShipKind(name)
        ship_stats[kind] = replace(ship_stats[kind], **overrides)
    ship_stats_cfg = ShipStatsConfig(stats=ship_stats)

    return Config(
        map=map_cfg,
        ports=ports_cfg,
        ship_stats=ship_stats_cfg,
        fleet=fleet_cfg,
        production=production_cfg,
        combat=combat_cfg,
        fow=fow_cfg,
        ai=ai_cfg,
        sound=sound_cfg,
        timer=timer_cfg,
        training=training_cfg,
        player_kinds=player_kinds,
    )
