"""Scoring-based task-force movement -- a prototype replacement for the
fixed procedural priority chain `tla.ai.policy.choose_task_force_destination`
normally applies (cohesion > screening > carrier-bonus-cohesion > rearguard
> goal-advance), and for the separate `secure_kills_pass`/carrier-scouting
passes that run ahead of it. See `AiConfig.scored_task_force_movement_enabled`
for the full motivation: whichever procedural pass claims a ship first wins
under the old chain, regardless of how much better a later-checked option
might have been -- a cruiser ordered to screen a carrier never gets to
compare that against a better available multi-kill elsewhere, since
screening is simply checked earlier. This module instead scores every
reachable hex for every candidate ship directly against each other.

Scope, exactly matching `AiConfig.scored_task_force_movement_enabled`'s own
doc-comment: only a force's members, only when its chosen `Strategy` this
turn is `ADVANCE` or `AGGRESSIVE` and it isn't `retreating`. Port/carrier
defense (still unconditional-priority, checked first, by the caller) and
`Strategy.RETREAT`/`HOLD` (still their own dedicated paths) are untouched
either way -- genuinely different kinds of decisions ("respond to an
emergency now" / "disengage"), not what this redesign is about.

Deliberately has no dependency on `tla.ai.policy` (which imports this
module instead) -- `apply_move` is injected by the caller exactly the way
`tla.ai.tactics.secure_kills_pass` already injects `apply_attack`, for the
identical reason: policy.py's own submarine-toggle/`_execute`/strategy-
reevaluation logic can't be imported back into this module without a cycle.
"""

from __future__ import annotations

from typing import Callable, Iterator

from tla import movement
from tla.ai import scoring
from tla.ai.enemy_model import EnemyModel
from tla.ai.tactics import action_value, secures_kill
from tla.ai.task_force import (
    DANGEROUS_TO_CARRIER_KINDS,
    TaskForce,
    base_hex_reached,
    enemy_reachable_next_turn,
    group_power,
    sea_distance_field,
    sea_route_distance,
)
from tla.ai.vision import enemy_ships_visible_to
from tla.battle import AC_BONUS_ELIGIBLE_KINDS
from tla.config import AiConfig
from tla.fow import visible_hexes_for
from tla.game_state import GameState
from tla.hexgrid import AxialCoord, distance, hexes_in_range, neighbors
from tla.movement import _classify_step
from tla.ship import Ship, ShipKind
from tla.tile import PlayerId

# Round-robin planning order (tla.ai.move_scoring.plan_force_movement_scored):
# capital ships first, patrol boats last. Found necessary via real play-
# testing (game68): a fast/cheap ship (patrol boat, movement 6 -- the
# highest of any kind) can otherwise commit to a huge solo leap before the
# rest of the force has had any chance to plan its own, much more modest,
# advance -- see plan_force_movement_scored's own docstring.
_ROUND_ROBIN_PRIORITY: dict[ShipKind, int] = {
    ShipKind.CARRIER: 0,
    ShipKind.BATTLESHIP: 1,
    ShipKind.CRUISER: 2,
    ShipKind.DESTROYER: 3,
    ShipKind.SUBMARINE: 3,
    ShipKind.PATROL_BOAT: 4,
}

# A ship kind that can meaningfully stand between a carrier and a threat,
# and how much credit it gets for doing so -- mirrors policy.py's
# _HEAVY_SCREEN_KINDS/_LIGHT_SCREEN_KINDS split (battleship/cruiser vs.
# destroyer/submarine) but as a graded multiplier instead of a hard
# category gate, extended to patrol boats at a low weight (the user's own
# example: "more points if it's a BB or CA... less for a DD or SS, less
# for a PB") -- a carrier itself never screens another carrier here, same
# as it never solo-attacks being a matter of its own exposure term
# dominating rather than a hard exclusion (see AiConfig's own doc-comment
# on why this session deliberately stopped hard-coding that rule).
_SCREEN_MULTIPLIER: dict[ShipKind, float] = {
    ShipKind.BATTLESHIP: 1.0,
    ShipKind.CRUISER: 0.8,
    ShipKind.DESTROYER: 0.5,
    ShipKind.SUBMARINE: 0.5,
    ShipKind.PATROL_BOAT: 0.15,
}
# Threats worth screening against at all -- everything but a carrier or
# patrol boat, matching what policy.py's own screening doctrine already
# treats as dangerous enough to matter.
_SCREENABLE_THREAT_KINDS = frozenset(
    {ShipKind.BATTLESHIP, ShipKind.CRUISER, ShipKind.DESTROYER, ShipKind.SUBMARINE}
)
_CAPITAL_KINDS = frozenset({ShipKind.BATTLESHIP, ShipKind.CARRIER})
_ESCORT_KINDS = frozenset({ShipKind.PATROL_BOAT, ShipKind.DESTROYER})
# User's own design, an AI-internal concept only (no UI/user-visible
# change): every force has one flagship -- a carrier if it has one, else
# the highest-ranked kind present, in this descending order. _cohesion_
# term measures separation against the flagship specifically now, not
# whichever teammate happens to be nearest -- see that function's own
# docstring for why "nearest neighbor" wasn't enough (a force could
# fracture into tight sub-pairs that each satisfied cohesion locally
# while drifting apart as a whole).
_FLAGSHIP_PRIORITY: dict[ShipKind, int] = {
    ShipKind.CARRIER: 0,
    ShipKind.BATTLESHIP: 1,
    ShipKind.CRUISER: 2,
    ShipKind.DESTROYER: 3,
    ShipKind.SUBMARINE: 4,
    ShipKind.PATROL_BOAT: 5,
}


def _flagship(force: TaskForce, game_state: GameState) -> Ship | None:
    """The force's own anchor ship this instant -- always recomputed
    fresh from `force.member_ids`'s *current* living members (never
    cached), so the flag automatically passes to the next-highest-ranked
    survivor the moment the previous flagship is sunk, and automatically
    passes back up to a newly-joined higher-ranked ship the moment it's
    actually a member (recruitment's own radius/eligibility logic, e.g.
    `AiConfig.task_force_recruit_radius`, already gates *that* -- this
    only ever looks at whoever is already in `force.member_ids`). Ties
    (same kind, shouldn't normally arise within one force) broken by id
    for determinism. None if the force has no living members."""
    members = [game_state.ships[i] for i in force.member_ids if i in game_state.ships]
    if not members:
        return None
    return min(members, key=lambda s: (_FLAGSHIP_PRIORITY.get(s.kind, len(_FLAGSHIP_PRIORITY)), s.id))
# _rearguard_term's own two roles -- deliberately separate from
# _CAPITAL_KINDS/_ESCORT_KINDS above (used elsewhere for cohesion-bonus
# and round-robin-priority purposes unrelated to this): the actual
# front-line shield a carrier should stay behind can't include the
# carrier itself, so "who to hide behind" and "who should be hiding" must
# be two different sets once the carrier is one of the ships being kept
# behind (see _rearguard_term's own docstring for why that's needed now).
_FRONT_LINE_KINDS = frozenset({ShipKind.BATTLESHIP, ShipKind.CRUISER})
_SCREENED_KINDS = frozenset({ShipKind.CARRIER, ShipKind.PATROL_BOAT, ShipKind.DESTROYER})
# Flat, one-time penalty applied by _rearguard_term for being ahead of
# the front line at all -- deliberately well above 1.0 (move_score_
# goal_weight's own per-hex value) so breaking level with the screen in
# the first place is a clear net loss rather than merely cancelling out
# that hex's goal-progress gain; a tie wouldn't actually stop it. Not
# graded by how far ahead -- see _rearguard_term's own docstring for why
# a graded version ends up dragging an already-ahead ship all the way
# back down to zero gap instead of just discouraging the initial break.
# Picked by direct repro (a lone carrier/destroyer vs. its own front
# line, see tests/test_ai_move_scoring.py), not yet self-play-tuned.
_AHEAD_OF_SCREEN_PENALTY_SCALE = 3.0
# _cohesion_term: per-hex rate of the mild, continuous pull toward the
# flagship *within* task_force_max_separation -- deliberately much
# smaller than move_score_goal_weight's own per-hex value (1.0), so an
# escort still advances toward the force's actual goal rather than
# orbiting the flagship, while still having some real reason to tighten
# up instead of just coasting at whatever gap it already has. Picked by
# direct repro (see tests/test_ai_move_scoring.py), not yet self-play-
# tuned -- see _cohesion_term's own docstring for the real example
# (game85) this exists to fix.
_FOLLOW_LEADER_PULL_SCALE = 0.3


def _goal_progress_term(destination: AxialCoord, goal_field: dict[AxialCoord, int] | None) -> float:
    if goal_field is None:
        return 0.0
    return -float(sea_route_distance(goal_field, destination))


def _readiness_fraction(force: TaskForce, ai_config: AiConfig) -> float:
    """0.0-1.0: how close `force` is to `AiConfig.task_force_target_max_
    size` -- 0 well below it, 1.0 once at or above. Feeds `_attack_term`'s
    own readiness bonus; see `AiConfig.task_force_readiness_bonus`'s own
    docstring for the full motivation. 0.0 unconditionally if the config
    has no real cap to measure against (`target_max_size <= 0`)."""
    cap = ai_config.task_force_target_max_size
    if cap <= 0:
        return 0.0
    return min(1.0, len(force.member_ids) / cap)


def _attack_term(
    ship: Ship, destination: AxialCoord, game_state: GameState, force: TaskForce, ai_config: AiConfig
) -> float:
    """`action_value` for attacking `target`, minus an extra penalty when
    this attack wouldn't actually finish `target` off this turn
    (`tactics.secures_kill`) -- `action_value`'s own 0.0 for a declined,
    not-worth-it tie is right for a true stalemate (neither side can
    hurt the other at all), but wrong for an active exchange that merely
    ties in rounds-to-kill: real HP is still spent on both sides for no
    strategic gain. User's own standing rule, confirmed directly: "if
    you're just attacking to reduce hit points you might as well wait
    for the enemy to come to you." Real example (game72 turn 3): a
    carrier attacked a surfaced submarine in a declined tie -- action_
    value exactly 0, no deterrent at all -- taking a real -4 HP for a
    real -2 dealt. The penalty is the attacker's own certain damage taken
    this round, weighted by its own replacement value (same `cost` +
    `carrier_assist_value` framing `_exposure_term` already uses) -- so a
    cheap ship baiting a strong one (the user's own "first ship attacks,
    gets sunk as planned, second finishes it" tactic) still barely costs
    anything here, while a valuable carrier doing the same costs a lot.
    Does not affect `secure_kills_pass`/`decide_battle` -- both are
    untouched, and still decide once a fight is already underway; this
    only shapes whether to *start* one as an ordinary move.

    Then a flat bonus on top, scaled by `_readiness_fraction` -- see
    `AiConfig.task_force_readiness_bonus`'s own docstring. Additive, not
    a multiplier on the whole value: it nudges a marginal attack toward
    worth taking without making an already-bad trade look even worse by
    amplifying its own negative value. Only ever applies to a
    destination already being scored as a genuine attack -- this does
    not send a force looking for one."""
    target = game_state.ship_at(destination)
    if target is None or target.owner == ship.owner:
        return 0.0
    value = action_value(ship, target, game_state, ai_config)
    if not secures_kill(ship, target, game_state):
        own_stats = game_state.config.ship_stats.stats[ship.kind]
        own_value = own_stats.cost + (ai_config.carrier_assist_value if ship.kind == ShipKind.CARRIER else 0.0)
        damage_taken = scoring.effective_damage(target, ship, target.position, game_state)
        value -= damage_taken * own_value
    value += _readiness_fraction(force, ai_config) * ai_config.task_force_readiness_bonus
    return value


def _screen_term(
    ship: Ship,
    destination: AxialCoord,
    game_state: GameState,
    force: TaskForce,
    visible_enemies: dict[int, Ship],
) -> float:
    """Whether `destination` genuinely stands between one of the force's
    own carriers and a visible dangerous threat -- "genuinely" meaning
    `destination` is closer to the threat than the carrier itself is
    (same cheap distance-based detection `_carrier_screen_destination`'s
    own `is_screened` check uses; picking the actual best interposing hex
    via real sea-route pathing, `block_hex_toward`, is that function's
    job, not scoring's -- here we're just judging candidates already on
    the table). Scaled by `_SCREEN_MULTIPLIER[ship.kind]`; 0 for a kind
    not in that mapping (a carrier never screens another carrier)."""
    multiplier = _SCREEN_MULTIPLIER.get(ship.kind, 0.0)
    if multiplier <= 0.0:
        return 0.0
    carriers = [
        game_state.ships[i]
        for i in force.member_ids
        if i in game_state.ships and game_state.ships[i].kind == ShipKind.CARRIER
    ]
    if not carriers:
        return 0.0
    threats = [e for e in visible_enemies.values() if e.kind in _SCREENABLE_THREAT_KINDS]
    if not threats:
        return 0.0
    best = 0.0
    for carrier in carriers:
        for threat in threats:
            carrier_distance = distance(carrier.position, threat.position)
            if distance(destination, threat.position) >= carrier_distance:
                continue  # not actually in front of the threat
            # Credit scales with how much closer than the carrier itself
            # this candidate stands -- a hex right next to the threat is
            # a far better screen than one merely a hair closer than the
            # carrier is.
            best = max(best, multiplier * (carrier_distance - distance(destination, threat.position)))
    return best


def _cohesion_term(
    ship: Ship,
    destination: AxialCoord,
    game_state: GameState,
    force: TaskForce,
    ai_config: AiConfig,
) -> float:
    """A graded pull toward the force's own flagship (see `_flagship`),
    plus a smaller bonus for staying within `CombatConfig.ac_bonus_radius`
    of a friendly carrier.

    Used to measure against whichever *teammate* happened to be nearest,
    not a single shared anchor -- found via self-play review (game73
    turn 2) to let a 6-ship force silently fracture into three tight
    pairs (a battleship+submarine duo, a cruiser+destroyer duo, a
    carrier+patrol-boat duo), each exactly 1 hex apart internally and so
    each individually satisfying the old "nearest neighbor" check, while
    the pairs themselves drifted 4 hexes apart from each other -- nothing
    in that formulation could ever detect the force splitting as a
    whole, only whether each ship personally had *some* neighbor close
    by. The flagship itself always scores 0 penalty here -- it's the
    anchor, not something that can be distant from itself.

    Within `task_force_max_separation`, a mild, continuous reward for
    closing the gap further (`_FOLLOW_LEADER_PULL_SCALE`) -- not just a
    flat 0 up to the cap. The original flat-until-the-cap version gave an
    escort *no* reason to tighten up once already inside it, only a hard
    line never to cross: a flagship that successfully scouts ahead (a
    carrier's own wider vision is exactly what it's for) got nothing
    pulling its escorts forward with it, so they'd sit still indefinitely
    the moment their own candidate hexes stopped offering goal-progress
    worth more than standing pat -- found via self-play review (game85):
    a carrier pushed 5+ hexes ahead over 4 turns while every one of its
    escorts sat at its exact starting hex the entire time, right at the
    old cap's edge, with nothing drawing them in any closer. Beyond the
    cap, the penalty escalates sharply (steeper than the mild pull, same
    per-hex rate as the original flat version) -- continuous at the
    boundary, still a hard backstop against real fracturing, just no
    longer the *only* thing this term does."""
    flagship = _flagship(force, game_state)
    penalty = 0.0
    if flagship is not None and flagship.id != ship.id and ai_config.task_force_max_separation is not None:
        cap = ai_config.task_force_max_separation
        gap = distance(destination, flagship.position)
        penalty = -min(gap, cap) * _FOLLOW_LEADER_PULL_SCALE - max(0.0, gap - cap)
    bonus = 0.0
    carriers = [
        game_state.ships[i].position
        for i in force.member_ids
        if i in game_state.ships and game_state.ships[i].kind == ShipKind.CARRIER and i != ship.id
    ]
    if carriers:
        nearest_carrier = min(distance(destination, p) for p in carriers)
        if nearest_carrier <= game_state.config.combat.ac_bonus_radius:
            bonus = 1.0
    return penalty + bonus


def _outmatch_fraction(ship_hp: float, group_damage: float, threat_hp: float, threat_damage: float) -> float:
    """0.0-1.0: how much of the believed exposure at a hex should actually
    count. Deliberately asymmetric between the two halves of the race,
    unlike `tla.ai.task_force.outmatched` (the force-level retreat
    decision this was originally modeled on, which uses the group's own
    aggregate hp on both sides): how fast *we* can kill the threat
    (`they_die_in`) legitimately benefits from the whole nearby group's
    combined firepower -- several ships really can pile damage onto the
    same target -- but how long *this one ship* survives (`we_die_in`)
    must use its own hp alone, not the group's aggregate. A teammate's
    full health doesn't protect this ship from being the one actually
    targeted and killed; using the group's pooled hp there let an
    already-wounded ship read itself as nearly safe purely because
    healthy teammates were nearby, on paper strong enough to win the
    fight overall -- found via self-play review (game79 turn 3: a
    battleship at 4 hp, surrounded, scored only ~9% outmatched because
    six full-health teammates' hp got pooled into the same number,
    versus ~92% using its own hp alone -- the fight it actually can't
    survive, not the one its group could theoretically win).

    Smooth fraction feeding a per-hex score rather than `outmatched`'s
    single, binary stance decision, and without its own `ceil`/`margin`
    (those exist to avoid a one-shot decision flapping right at a
    threshold -- not a concern for a continuous score). 0 when not
    outmatched at all -- the threat dies at least as fast as this ship
    would, so a close or even favorable fight shouldn't discourage
    holding or advancing -- rising smoothly toward 1 as the mismatch
    grows severe. Exists at all because `_exposure_term` used to apply
    its full penalty regardless of whether the fight looked winnable,
    letting a single ship quietly back a force away from a roughly even
    fight one hex at a time, with no real retreat decision
    (`Strategy.RETREAT`/`force.retreating`) ever made -- found via
    self-play review (game70, turn 6)."""
    if threat_damage <= 0 or threat_hp <= 0:
        return 0.0  # no real threat here regardless of our own strength
    if group_damage <= 0:
        return 1.0  # can't fight back at all -- full exposure applies
    we_die_in = ship_hp / threat_damage
    they_die_in = threat_hp / group_damage
    if we_die_in >= they_die_in:
        return 0.0  # we'd win or draw this toe-to-toe race, naively
    return 1.0 - we_die_in / they_die_in


def _exposure_term(
    ship: Ship,
    destination: AxialCoord,
    game_state: GameState,
    force: TaskForce,
    model: EnemyModel,
    ai_config: AiConfig,
) -> float:
    """Expected damage `ship` risks taking next turn by ending at
    `destination`, weighted by what it would cost to replace `ship`
    (`ShipStats.cost`, plus `AiConfig.carrier_assist_value` for a
    carrier -- losing one also costs the fleet its ac-bonus coverage, not
    just the hull). Reads `EnemyModel.expected_strength_near`, not just
    currently-visible enemies -- a believed-but-unconfirmed threat (a
    submerged submarine, most notably) should already discourage a risky
    move even before it's actually sighted. This is the uniform version
    of "risking the carrier should lower the score": every ship's own
    exposure is weighted by its own value, a carrier is not a special
    case. Discounted by `_outmatch_fraction` -- see that function's own
    docstring for why a close or favorable fight shouldn't drive this at
    all, only a real mismatch should.

    If `destination` is itself an attack (enemy-occupied), two corrections
    account for what the attack's own outcome does to `ship`'s survival --
    both found via a real example (a submerged submarine declining a
    submarine-for-battleship trade solely because a second battleship
    happened to be sitting next to the first): the target's own damage is
    subtracted out of the believed total first, since landing the attack
    is exactly what resolves that particular threat before any "next
    turn" could arrive -- scoring it as still-present danger would
    double-count the fight `_attack_term`'s own `action_value` already
    prices in the outcome of. Second, and more fundamental: if this
    attack is a worthwhile tie (`scoring.worth_a_tie`, `matchup_score ==
    0` -- this engine's combat is deterministic, so a tie always means
    mutual destruction, never a maybe), `ship` itself dies in this same
    engagement and exposure is exactly 0 rather than computed as if it
    survived -- there is no future left for a dead ship to be exposed in.
    A clean win (`matchup_score > 0`) does leave `ship` alive, often at
    reduced HP, so real future exposure remains -- but netted against
    `action_value`'s own number for this exact attack, since a battleship
    just secured is worth discounting a good deal of "but now I'm at 1 HP
    next to another battleship" against, not charging in full on top of
    the value already banked."""
    target = game_state.ship_at(destination)
    is_enemy_attack = target is not None and target.owner != ship.owner
    if is_enemy_attack:
        score = scoring.matchup_score(ship, target, game_state)
        if score == 0 and scoring.worth_a_tie(ship, target, game_state):
            return 0.0  # ship dies in this same engagement -- no future to protect

    believed_hp, believed_damage = model.expected_strength_near(destination, ai_config.move_score_sub_threat_radius)
    if is_enemy_attack:
        target_stats = game_state.config.ship_stats.stats[target.kind]
        believed_damage = max(0.0, believed_damage - target_stats.damage)

    # Narrowed to members actually near `destination` (always including
    # `ship` itself, win or lose) -- the same backup-narrowing `tla.ai.
    # policy._favorable_attack`/`is_outmatched_by_target_support` already
    # established (game64 turn 5: a battleship detached alone into a
    # 9-ship concentration because its whole force's *aggregate* power
    # looked sufficient, even though only that one battleship was
    # actually anywhere near the fight). Using the whole force
    # unconditionally here had the identical failure mode on the
    # exposure side: a ship could read itself as well-backed purely
    # because a teammate far away (a carrier hanging back at port, say)
    # was strong on paper, regardless of whether that teammate could
    # possibly help in this specific fight -- found via self-play review
    # (game75): individual ships reached conflicting conclusions about
    # the same local threat because each one's own "am I backed up"
    # check counted the same distant, uninvolved force-mates.
    nearby_members = [
        game_state.ships[i]
        for i in force.member_ids
        if i in game_state.ships
        and (i == ship.id or distance(game_state.ships[i].position, destination) <= ai_config.task_force_threat_radius)
    ]
    _, group_damage = group_power(nearby_members, game_state)
    believed_damage *= _outmatch_fraction(ship.current_hp, group_damage, believed_hp, believed_damage)

    stats = game_state.config.ship_stats.stats[ship.kind]
    value = stats.cost + (ai_config.carrier_assist_value if ship.kind == ShipKind.CARRIER else 0.0)
    raw_exposure = believed_damage * value

    if is_enemy_attack:
        secured = max(0.0, action_value(ship, target, game_state, ai_config))
        raw_exposure = max(0.0, raw_exposure - secured)

    return -raw_exposure


def _vision_term(
    ship: Ship,
    destination: AxialCoord,
    model: EnemyModel,
    ai_config: AiConfig,
) -> float:
    """A flat bonus for a carrier's own move (its materially wider vision
    radius means moving one is the likeliest single move to reveal more
    of the board this turn -- same reasoning `plan_movement`'s "carriers
    first" ordering already used), suppressed to 0 whenever `destination`
    carries meaningful believed-submarine mass (`AiConfig.move_score_sub_
    threat_radius`/`_threshold`) -- the user's "probe first with a cheap
    ASW-capable ship" case, expressed as a scoring suppression rather than
    a separate ordering rule: a risky hex simply isn't worth more to a
    carrier than to anything else once its own exposure term already
    accounts for the danger, so nothing else needs to independently favor
    sending the carrier there first."""
    if ship.kind != ShipKind.CARRIER:
        return 0.0
    sub_mass = model.mass_near(destination, ai_config.move_score_sub_threat_radius, frozenset({ShipKind.SUBMARINE}))
    if sub_mass >= ai_config.move_score_sub_threat_threshold:
        return 0.0
    return 1.0


def _own_port_term(ship: Ship, destination: AxialCoord, game_state: GameState) -> float:
    """Flat penalty for landing on a port the ship's own side already
    controls (`Tile.port_display_owner == ship.owner`) -- see
    `AiConfig.move_score_own_port_weight`'s own docstring for the real
    example this fixes. 0 for every other destination, including
    capturing or recapturing a port that isn't already this ship's own
    (`port_display_owner` is exactly "whoever controls it *right now*",
    so an enemy- or neutral-owned port never trips this at all) --
    that's a deliberate goal, not self-sabotage. Exempts a damaged ship
    (`current_hp` below its own max): that's exactly when sitting at a
    controlled port is actually useful (`tla.production.run_production`'s
    own in-port repair), not self-sabotage, even though `NaivePolicy`
    doesn't yet seek repair out deliberately -- no reason to steer a
    ship away from an opportunistic heal it stumbles into anyway."""
    tile = game_state.board.get_tile(destination)
    if tile is None or not tile.is_port or tile.port_display_owner != ship.owner:
        return 0.0
    stats = game_state.config.ship_stats.stats[ship.kind]
    if ship.current_hp < stats.hp:
        return 0.0
    return -3.0


# tla.ai.move_scoring._fog_proximity_term: hex distance to the nearest
# currently-unseen hex -> how much of that term's weight applies. Tiered
# by distance rather than a smooth falloff -- a deliberately crude,
# worst-case-flavored signal (see that function's and AiConfig.move_
# score_fog_proximity_weight's own docstrings), not a precise model of
# anything, so a simple schedule is honest about what it actually is.
# Distance 0 (the destination hex itself unseen) never occurs in practice
# -- a ship always sees its own position -- so this starts at 1.
_FOG_PROXIMITY_TIERS: dict[int, float] = {1: 1.0, 2: 1.0, 3: 0.6, 4: 0.3}
_FOG_PROXIMITY_MAX_RADIUS = max(_FOG_PROXIMITY_TIERS)


def _nearest_unseen_distance(
    game_state: GameState, player: PlayerId, destination: AxialCoord, max_radius: int
) -> int | None:
    """Hex distance from `destination` to the closest currently-unseen,
    occupiable (sea or port) hex within `max_radius` -- `None` if
    everything that close is already visible. Deliberately a plain
    bounded scan (`hexes_in_range` is small at these radii), not a BFS --
    `visible_hexes_for` is already a flat set lookup per candidate, and
    this only ever runs for a handful of radii."""
    visible = visible_hexes_for(game_state, player)
    unseen_distances = [
        distance(destination, coord)
        for coord in hexes_in_range(destination, max_radius)
        if coord != destination and coord not in visible and game_state.board.is_occupiable(coord)
    ]
    return min(unseen_distances) if unseen_distances else None


def _fog_proximity_term(
    ship: Ship,
    destination: AxialCoord,
    game_state: GameState,
    force: TaskForce,
    model: EnemyModel,
    ai_config: AiConfig,
) -> float:
    """Penalty for `destination` sitting close to currently-unseen
    territory, scaled by the *total* damage still-unresolved across the
    whole opponent's fleet (`EnemyModel.unresolved_strength` -- see that
    method's own docstring for why this is a deliberately cruder,
    worst-case-flavored complement to `_exposure_term`'s diffused-belief
    estimate rather than a replacement for it: an average concentration
    can read as safe near a wide fog boundary purely because many
    unresolved ships' believed mass is spread thin, while this term only
    cares that *something* unseen remains possible nearby, regardless of
    how thin that average happens to be). 0 with fog of war disabled
    (`_nearest_unseen_distance` would have nothing to ever find), 0 if
    nothing's left unresolved (every enemy ship already individually
    sighted or inferred -- there's no "could be anything out there" left
    to weigh), 0 beyond `_FOG_PROXIMITY_TIERS`' own max radius, and 0
    unconditionally for a carrier.

    That carrier exemption is deliberate, not an oversight: this term
    exists for ships that would otherwise wander blind into whatever's
    just out of sight, but a carrier is exactly the one ship that can
    resolve its own uncertainty before fully committing --
    `port_and_carrier_visibility_radius` means a 2-hex advance usually
    reveals anything but a submerged submarine or a patrol boat well
    before its own movement budget runs out, leaving it free to pull
    back if that reveal looks bad. Penalizing it the same way as a
    ship that genuinely can't look before it leaps fights directly
    against `_vision_term`'s own "a carrier should go explore" bonus,
    for no corresponding safety benefit -- a real gap found immediately
    after this term shipped (replay review, game83 turn 1): it kept the
    carrier from using 3 of its own 4 movement points on the opening
    turn, in literally every direction, despite nothing on the board
    being able to threaten it that early. User's own framing: "if it
    doesn't know what's out there it should go exploring... if it moves
    2 and feels it's too dangerous it can step back.\"

    Two further discounts on the base tier, both the user's own design
    ("having potential enemies is a lot less scary if your friends are
    there to back you up... a solitary ship is better off not wandering
    into danger"):

    - Local backup: discounted by `_outmatch_fraction`, reusing exactly
      `_exposure_term`'s own nearby-members pattern, but against the
      whole unresolved pool's worst-case combined strength
      (`unresolved_hp`/`unresolved_damage`) rather than one specific
      believed-local threat -- a solitary ship reads the full tier, one
      about to land well inside its own clustered task force discounts
      it by however much that local backup could out-fight the worst
      case the fog could plausibly be hiding. Reuses `task_force_threat_
      radius`, the same "how far away still counts as backup" knob
      `_exposure_term` already defines.

    - Overall force balance: a flat multiplier on top, scaled by how
      this whole force's current strength compares to the *entire*
      believed enemy fleet (`EnemyModel.expected_strength`) -- 1.0 dead
      even, down toward 0 the further ahead the force is, up toward 2
      the further behind. An AI that's already winning the arms race can
      afford to press into uncertain territory; one that's already
      losing it should be weighing unknown risk more heavily, not the
      same amount regardless of how the war is actually going.

    No longer scaled by the ship's own `stats.cost` (removed -- user's
    own call, after a replay review (game90) showed it was why a
    battleship/cruiser/destroyer/submarine sat frozen near port for
    several turns while the cost-exempt carrier and the cheap patrol
    boat kept advancing normally): a more expensive kind already carries
    more hp/damage to look after itself with (carrier aside, which this
    term already exempts for its own, separate reason above), so costing
    its own caution on top double-counts the same "more valuable, be
    more careful" idea this term was already trying to express -- it
    isn't a plain dollar amount at risk the way, say, an actual combat
    loss would be."""
    if ship.kind == ShipKind.CARRIER:
        return 0.0
    if not game_state.config.fow.enabled:
        return 0.0
    unresolved_hp, unresolved_damage = model.unresolved_strength()
    if unresolved_damage <= 0:
        return 0.0
    unseen_distance = _nearest_unseen_distance(game_state, ship.owner, destination, _FOG_PROXIMITY_MAX_RADIUS)
    if unseen_distance is None:
        return 0.0
    tier = _FOG_PROXIMITY_TIERS[unseen_distance]

    force_members = [game_state.ships[i] for i in force.member_ids if i in game_state.ships]
    nearby_members = [
        s for s in force_members
        if s.id == ship.id or distance(s.position, destination) <= ai_config.task_force_threat_radius
    ]
    _, group_damage = group_power(nearby_members, game_state)
    tier *= _outmatch_fraction(ship.current_hp, group_damage, unresolved_hp, unresolved_damage)
    if tier <= 0.0:
        return 0.0

    _, own_damage = group_power(force_members, game_state)
    _, enemy_damage = model.expected_strength()
    total_damage = own_damage + enemy_damage
    balance_scale = 2.0 * (1.0 - own_damage / total_damage) if total_damage > 0 else 1.0
    tier *= balance_scale
    if tier <= 0.0:
        return 0.0

    return -tier * unresolved_damage


def _rearguard_term(
    ship: Ship,
    destination: AxialCoord,
    game_state: GameState,
    force: TaskForce,
    goal_field: dict[AxialCoord, int] | None,
    ai_config: AiConfig,
) -> float:
    """For a carrier/destroyer/patrol boat (`_SCREENED_KINDS`): a flat,
    one-time penalty for ending *ahead* of the force's rearmost
    front-line ship (`_FRONT_LINE_KINDS` -- battleship/cruiser, the
    actual shield; deliberately not `_CAPITAL_KINDS`, which still
    includes carrier -- see that constant's own comment) by sea-route
    progress toward the goal; 0 at or behind it. 0 unconditionally if
    `ship` isn't a screened kind, there's no living front-line ship, or
    `goal_field` is None.

    Deliberately flat, not graded by how far ahead -- a graded version
    (scaled by the gap, even capped) makes *every* hex of closing an
    existing gap worth more (`_AHEAD_OF_SCREEN_PENALTY_SCALE` x this
    weight) than the `_goal_progress_term` hex it costs to do so,
    which doesn't just stop the gap from growing, it actively drags the
    screened ship all the way down to zero gap -- i.e. onto the
    front-line ship's own position -- even when nothing but the
    reference itself is the problem. Found via self-play review
    (game74/75/77): a carrier walked itself all the way back into its
    own port for several turns straight, with no threat anywhere near
    that port, solely because the rearmost reference it was measured
    against (repeatedly, a straggler stuck for its own unrelated reason
    -- a brand-new recruit still at its spawn point, a tied-up
    battleship) never caught up, and closing the gap toward it kept
    outscoring every hex of real progress. User's own standing rule,
    given directly: "there's no reason for the AI to leave CV4 at the
    port ... bringing more ships to the potential battle will help." A
    flat penalty still makes breaking *level* with the front line in
    the first place a clear loss (deterring the original game72/73
    "carrier dashes out alone" case this term exists for at all), but
    once a screened ship is already ahead for whatever reason, it has
    nothing further to gain by retreating -- goal progress, exposure,
    and cohesion (toward the flagship, not this reference) are free to
    decide the rest on their own terms, same as for any other ship."""
    if ship.kind not in _SCREENED_KINDS or goal_field is None:
        return 0.0
    front_line = [
        game_state.ships[i]
        for i in force.member_ids
        if i in game_state.ships and game_state.ships[i].kind in _FRONT_LINE_KINDS
    ]
    if not front_line:
        return 0.0
    rearmost = max(front_line, key=lambda s: (sea_route_distance(goal_field, s.position), s.id))
    rearmost_dist = sea_route_distance(goal_field, rearmost.position)
    dest_dist = sea_route_distance(goal_field, destination)
    if dest_dist >= rearmost_dist:
        return 0.0  # at or behind the screen -- fine; cohesion (toward the flagship) handles staying with the group
    return -_AHEAD_OF_SCREEN_PENALTY_SCALE


def _carrier_newly_threatened(
    ship: Ship, game_state: GameState, exclude_ids: frozenset[int] = frozenset()
) -> bool:
    """Whether `ship` (a carrier, already moved to its current
    hypothetical position within `_plan_moves`'s own hop-by-hop walk) is
    reachable next turn by any now-*visible* `DANGEROUS_TO_CARRIER_
    KINDS` enemy -- using freshly recomputed vision from exactly where
    it just hypothetically arrived, not the single static `visible_
    enemies` snapshot `_plan_moves` took before any of this ship's own
    hops. Mirrors `tla.ai.policy._carrier_reaching_threat`, the real
    (non-scored) carrier-scouting pass's own identical per-hop check --
    see `_plan_moves`'s own docstring for why Phase 1's one-snapshot
    exposure read can't already cover this on its own: `_exposure_term`
    only ever consults `model`'s diffused belief, which this hop's own
    fresh sighting hasn't been folded into (nor should it be -- Phase 1
    is purely hypothetical and must never mutate the real, persistent
    `EnemyModel` on the strength of a plan that might not even be
    executed for real).

    `exclude_ids` (default empty, every other call site) leaves out
    specific enemy ids from the "dangerous" scan -- `_try_reserved_
    carrier_assist` needs this for the one ship it's never fair to
    count against the carrier it's helping kill: that ship is, by
    definition (`DANGEROUS_TO_CARRIER_KINDS` includes every kind
    `secures_kill`'s own targets usually are -- a battleship, cruiser, or
    submarine), the single most common case the unqualified version would
    always veto, since getting close enough to assist against a
    dangerous target necessarily brings the carrier within *that same
    target's* own reach too. But a target this turn's attack actually
    secures never gets a next turn to use it."""
    visible_enemies = enemy_ships_visible_to(game_state, ship.owner)
    dangerous = (
        e for e in visible_enemies.values() if e.kind in DANGEROUS_TO_CARRIER_KINDS and e.id not in exclude_ids
    )
    return any(ship.position in enemy_reachable_next_turn(e, game_state) for e in dangerous)


def _force_pace(force: TaskForce, game_state: GameState, ai_config: AiConfig) -> int | None:
    """The force's shared advance budget for this turn, in hexes: the
    lowest current `movement_remaining` among its living members. Mirrors
    `tla.ai.policy._compute_force_pace` (that mechanism's own docstring
    has the full doctrine and the self-play review -- an unconstrained
    sub racing ahead alone -- that motivated it); this is the scored
    path's own port of it, found necessary the same way: a lone flagship
    (almost always the carrier, round-robin's own first mover and the one
    every escort's `_cohesion_term` chases, never the other way around)
    had nothing pacing its own advance to what its slower escorts could
    actually keep up with, so it would walk its own full movement budget
    toward the goal every single turn regardless -- confirmed via a
    direct repro (a carrier and a submarine starting together, far from
    an open-sea goal): the carrier reached the goal in uninterrupted
    turns while the submarine was left 20+ hexes behind, only slowly
    closing *after* the carrier had nothing left to gain by moving
    further and stopped on its own -- exactly the user's own "TF not
    joining up with its lone CV" report. Must be computed once per force
    per turn, by the caller, from every member's full unspent budget --
    see that function's own docstring for why (the same reasoning
    applies here unchanged). `None` if the force has no living members,
    or if `AiConfig.submarine_task_force_cohesion` is off and every
    member able to set the pace is a submarine (restores the old,
    unpaced behavior entirely, matching `_compute_force_pace`'s own
    identical fallback).

    A member that's already spent its entire movement budget *before*
    this force's own call (port/carrier defense -- still checked first,
    unconditionally, by the caller -- can do exactly that) is excluded
    from the minimum, not treated as "the pace is zero, nobody in this
    force may move at all this turn": it's already finished for the
    turn regardless of what anyone else's pace is, so it has nothing
    left to lag behind on -- found via a real test conflict (a carrier
    deliberately zeroed out as a stationary anchor froze an unrelated
    escort's own corrective side-step, which has nothing to do with
    keeping pace with anyone)."""
    exempt_submarine = not ai_config.submarine_task_force_cohesion
    members = [
        game_state.ships[i]
        for i in force.member_ids
        if i in game_state.ships
        and game_state.ships[i].movement_remaining > 0
        and not (exempt_submarine and game_state.ships[i].kind == ShipKind.SUBMARINE)
    ]
    if not members:
        return None
    return min(m.movement_remaining for m in members)


def score_move(
    ship: Ship,
    destination: AxialCoord,
    game_state: GameState,
    force: TaskForce,
    visible_enemies: dict[int, Ship],
    model: EnemyModel,
    goal_field: dict[AxialCoord, int] | None,
    ai_config: AiConfig,
) -> float:
    """`ship` ending its move at `destination` this turn, as one number --
    see this module's own docstring for the full list of terms and what
    each measures. `goal_field` is `sea_distance_field(game_state,
    force.goal.target)` -- computed once per force per outer-loop
    iteration by the caller (`plan_force_movement_scored`) and passed in
    rather than recomputed per candidate hex, since it doesn't change
    just because one ship moved elsewhere in the force; `None` for a
    force with no goal (nothing to advance toward, that term drops out)."""
    return (
        ai_config.move_score_goal_weight * _goal_progress_term(destination, goal_field)
        + ai_config.move_score_attack_weight * _attack_term(ship, destination, game_state, force, ai_config)
        + ai_config.move_score_screen_weight * _screen_term(ship, destination, game_state, force, visible_enemies)
        + ai_config.move_score_cohesion_weight * _cohesion_term(ship, destination, game_state, force, ai_config)
        + ai_config.move_score_exposure_weight * _exposure_term(ship, destination, game_state, force, model, ai_config)
        + ai_config.move_score_vision_weight * _vision_term(ship, destination, model, ai_config)
        + ai_config.move_score_rearguard_weight * _rearguard_term(ship, destination, game_state, force, goal_field, ai_config)
        + ai_config.move_score_own_port_weight * _own_port_term(ship, destination, game_state)
        + ai_config.move_score_fog_proximity_weight * _fog_proximity_term(ship, destination, game_state, force, model, ai_config)
    )


def _round_robin_order(ship_ids: list[int], game_state: GameState) -> list[int]:
    return sorted(
        ship_ids, key=lambda i: (_ROUND_ROBIN_PRIORITY.get(game_state.ships[i].kind, 5), i)
    )


def _plan_moves(
    game_state: GameState,
    force: TaskForce,
    plannable_ids: set[int],
    model: EnemyModel,
    ai_config: AiConfig,
    visible_enemies: dict[int, Ship],
    goal_field: dict[AxialCoord, int] | None,
    pace_budget: dict[int, int] | None = None,
) -> tuple[dict[int, AxialCoord], list[int]]:
    """Phase 1: builds a mutually-consistent plan (`{ship_id: destination}`)
    for every living member of `plannable_ids`, without physically moving
    anyone for real, plus the order those destinations were actually
    decided in -- the caller must execute in *this* order, not just
    `_round_robin_order` again, since a blocked ship can pull another one
    forward out of its normal turn (see the blocker-resolution paragraph
    below) -- a plan built on "the escort will have already stepped aside
    by the time I get here" is only consistent if that's also the order
    it's really executed in. See `plan_force_movement_scored`'s own
    docstring for the full motivation and `AiConfig.scored_task_force_movement_enabled`'s
    real-example writeup (game68, patrol_boat6).

    A carrier's own walk gets one extra check after each hop it takes:
    `_carrier_newly_threatened`, using freshly recomputed vision from
    its new hypothetical hex rather than the single `visible_enemies`/
    `model` snapshot this whole call started with. That snapshot can't
    already cover a threat a hop itself reveals -- `_exposure_term` only
    ever reads `model`'s diffused belief, and nothing re-derives that
    belief mid-walk (nor should it: this is all still hypothetical, and
    must never teach the real, persistent `EnemyModel` something from a
    plan that might not be executed for real at all). Found via a real
    replay review (game86): a carrier walked its full planned 4-hex
    move in one committed hypothetical plan and was sunk the very next
    turn by a battleship/cruiser pair its own stale exposure read, from
    before any of its own hops, had no way to see coming. On a positive
    hit, retreats exactly one hop and stops advancing for the rest of
    this call -- mirrors `tla.ai.policy._carrier_scouting_advance`'s own
    identical real-world doctrine (that mechanism doesn't cover this
    path at all: it's `AiConfig.carrier_scouting_enabled`'s separate,
    older code path, which `scored_task_force_movement_enabled` replaces
    wholesale for a force it claims, not something layered on top of
    it).

    Ships take turns proposing **one hex step at a time** (round-robin,
    `_round_robin_order` -- capital ships first, patrol boats last), rather
    than each ship claiming its whole move in one shot: this is what lets
    a fast ship's own cohesion term see where the rest of the force
    actually intends to end up, not just their stale start-of-turn
    position, since by the time it's a fast/cheap ship's turn the heavier
    ships have typically already taken several of their own steps.

    Mutates `game_state.ships[i].position`/`.movement_remaining` for
    `i in plannable_ids` *directly* as the hypothetical planning state --
    safe because nothing else reads `game_state` mid-call (no `yield`
    happens here), and it's what lets every other ship's own `score_move`
    call see the latest hypothetical position via the normal `game_state.
    ships[...]` lookups `_cohesion_term`/`_screen_term`/etc. already use,
    with no separate shadow-state plumbing needed. Restored to each ship's
    real starting position/movement before returning -- this function only
    ever plans, the caller (`plan_force_movement_scored`) does the real
    moving in its own, separate execution phase.

    Each ship's turn, each round: classify its up to 6 neighbors via the
    same `_classify_step` `movement.reachable_hexes`/`shortest_path` use;
    `"open"`/`"enemy"` neighbors are real candidate next-hexes, scored with
    `score_move`. A ship only ever advances to a neighbor that strictly
    beats its *own current* hypothetical score -- so it naturally stops
    the moment nothing nearby helps (no separate "did we converge" check,
    and its final hypothetical position is always its own best by
    construction, since every step actually taken was an improvement over
    the one before it).

    If a ship's would-be best move is blocked by a `"passthrough"` (an
    unmoved, still-`plannable_ids` friendly ship occupying that neighbor),
    that blocker is forced one step toward the force's own goal (see
    `_step_aside`) rather than given its own full scoring-based turn --
    a blocker already scoring well by staying put would otherwise have no
    reason to ever move, indefinitely vetoing the ship behind it (see
    `_step_aside`'s own docstring for the real self-play failure this
    fixes). `_step_aside` only ever considers strictly-`"open"` neighbors
    of its own, never another `"passthrough"`, so this never recurses --
    no cycle-protection bookkeeping is needed for it (the `pending` set
    below exists only for `resolve` itself, which is no longer called
    recursively now that the blocker branch uses `_step_aside` instead).
    No separate fallback for a ship "boxed in"
    by terrain alone: `sea_distance_field` is a pure terrain BFS (no
    occupancy awareness), and by construction every hex with distance d>0
    has at least one neighbor with distance d-1 -- a downhill-toward-goal
    direction always exists purely from terrain, including the first hex
    of a detour around an island, so this greedy walk finds it without
    needing lookahead. The only thing that can make a ship's terrain-
    optimal neighbor unavailable is occupancy, which the blocker-resolution
    above (friendly) or the attack/exposure terms (enemy -- a real
    tactical decision, not an algorithmic gap) already cover.

    `pace_budget` (see `_force_pace`, computed once per force per turn by
    the caller) caps how many of the ordinary, score-driven hops below
    each ship may take *this call* -- `None` for a ship not in the dict
    means no cap. Deliberately only throttles this walk, not the attack
    seed just below (a securable kill is a real tactical opportunity, the
    same unconditional-priority kind of decision port/carrier defense
    already is elsewhere, not the casual "advance toward the goal" this
    pacing doctrine is actually about) and not `_step_aside` (a blocked
    ship forced one step aside isn't racing ahead on its own initiative;
    it gets its own pace-respecting turn later, same as any other
    member)."""
    member_ids = [i for i in plannable_ids if i in game_state.ships]
    if not member_ids:
        return {}

    start_position = {i: game_state.ships[i].position for i in member_ids}
    start_remaining = {i: game_state.ships[i].movement_remaining for i in member_ids}
    started_at_port = {
        i: (tile := game_state.board.get_tile(start_position[i])) is not None and tile.is_port
        for i in member_ids
    }
    first_step_taken = {i: False for i in member_ids}
    hops_taken = {i: 0 for i in member_ids}
    # Each carrier holds back AiConfig.carrier_assist_reserve_hexes of its
    # own movement before taking its ordinary turn below -- not spent on
    # its own goal-seeking at all (invisible to both the attack-seed scan
    # just below and its own resolve() walk, both of which only ever see
    # whatever's left in movement_remaining), so there's something left
    # to reposition with afterward, once every member's ordinary move is
    # settled, if a nearby escort's own already-committed attack would
    # newly secure a kill with carrier-bonus backup it doesn't have yet
    # (see _assist_attacks_with_reserved_carriers, called after the round-
    # robin loop below).
    carrier_reserve: dict[int, int] = {}
    for i in member_ids:
        ship = game_state.ships[i]
        if ship.kind == ShipKind.CARRIER and ai_config.carrier_assist_reserve_hexes > 0:
            reserve = min(ai_config.carrier_assist_reserve_hexes, ship.movement_remaining)
            ship.movement_remaining -= reserve
            carrier_reserve[i] = reserve
    best_score: dict[int, float] = {}
    best_position: dict[int, AxialCoord] = {}
    # enemy ship id -> id of the plannable ship currently claiming it as an
    # attack target this call, whether via the seed below or a later step
    # in the walk -- prevents two of our own ships from both targeting the
    # same enemy (found via real play-testing: once the first one's real
    # attack kills or occupies it, the second's planned destination is
    # left pointing at a hex it can no longer legally reach at all).
    claimed_by: dict[int, int] = {}
    for i in _round_robin_order(member_ids, game_state):
        ship = game_state.ships[i]
        best_score[i] = score_move(ship, ship.position, game_state, force, visible_enemies, model, goal_field, ai_config)
        best_position[i] = ship.position
        # Seed with any attack reachable this turn's whole movement
        # budget allows -- unlike the goal term (which has a real
        # gradient toward the target via sea_distance_field, so the
        # one-hex-ahead walk below always finds it eventually), an
        # attack's value only appears once actually adjacent to the
        # target, giving the walk nothing to head toward from farther
        # away. Without this seed a ship can walk straight past a
        # securable kill it would have taken under the old whole-
        # destination scoring, simply because none of its immediate
        # neighbors look better than continuing toward its goal.
        #
        # Seeded in round-robin order, and a target already claimed by an
        # earlier-seeded ship this same call is skipped -- otherwise two
        # ships can independently both seed the same juicy target, and
        # once the first one's real attack kills (or occupies) it, the
        # second's planned destination is left pointing at a hex it can
        # no longer legally reach at all (found via real play-testing).
        for coord, _cost in scoring.reachable_attack_candidates(ship, game_state, visible_enemies):
            target = game_state.ship_at(coord)
            if target is not None and target.id in claimed_by:
                continue
            # A reserved carrier's assist (see carrier_reserve above) is
            # never actually *committed* here -- only tried, scored, and
            # undone -- so this candidate's score reflects what the
            # attack would really be worth if the assist happens for
            # real, without yet spending anything. Otherwise a currently-
            # declined tie that a carrier's bonus would flip into a
            # secured kill never gets seeded as worth attacking over
            # simply staying in the first place (score_move's own
            # _attack_term penalizes exactly that kind of declined
            # exchange), and the real commitment pass after the full
            # round-robin below (_assist_attacks_with_reserved_carriers)
            # never gets an attack to assist at all -- found via direct
            # repro, see tests/test_ai_move_scoring.py.
            #
            # No carrier has actually taken its own turn yet at this
            # point (this whole seed loop runs before the round-robin
            # resolve() loop below) -- every reserved carrier is still
            # sitting at its real starting hex with only `movement_
            # remaining - reserve` of its budget visible (the reserve
            # itself was already held back, right before this seed loop,
            # so this candidate's lookahead needs it added back
            # temporarily to see what the carrier's *reserve alone*
            # could reach from here, undone again right after regardless
            # of outcome -- this is pure evaluation, never a commitment.
            tentative_assist: list[tuple[int, AxialCoord, int]] = []
            boosted = [cid for cid, reserve in carrier_reserve.items() if reserve > 0]
            for cid in boosted:
                game_state.ships[cid].movement_remaining += carrier_reserve[cid]
            if target is not None and carrier_reserve and ship.kind in AC_BONUS_ELIGIBLE_KINDS:
                tentative_assist = _try_reserved_carrier_assist(game_state, ship, target, carrier_reserve)
            attack_score = score_move(ship, coord, game_state, force, visible_enemies, model, goal_field, ai_config)
            for carrier_id, previous_position, previous_remaining in tentative_assist:
                game_state.ships[carrier_id].position = previous_position
                game_state.ships[carrier_id].movement_remaining = previous_remaining
            for cid in boosted:
                game_state.ships[cid].movement_remaining -= carrier_reserve[cid]
            if attack_score > best_score[i]:
                best_score[i] = attack_score
                best_position[i] = coord
        claimed_target = game_state.ship_at(best_position[i])
        if claimed_target is not None and claimed_target.owner != ship.owner:
            claimed_by[claimed_target.id] = i

    done: set[int] = set()
    pending: list[int] = []
    # The order ships actually finished planning in. Now always equal to
    # _round_robin_order (a blocked capital ship's escort is nudged aside
    # via _step_aside, not given an out-of-order resolve() of its own --
    # see that function's docstring), but Phase 2 (plan_force_movement_
    # scored) still must execute in *this* order rather than assume that
    # equivalence, since that's what it's actually for: a plan built
    # assuming the escort has already stepped out of the way is only
    # consistent if it really does move first for real too (found via
    # real self-play: executing in fixed order instead left a later
    # ship's planned destination sitting on a hex an earlier-in-fixed-
    # order/later-in-actual-resolution ship hadn't vacated yet).
    resolution_order: list[int] = []
    # Every hex each member has occupied so far this call (hypothetically
    # -- never the real position until Phase 2 executes), starting with
    # its own real starting hex -- see _step_aside's own docstring for
    # why this exists: without it, a ship repeatedly forced aside within
    # one call can ping-pong back into a hex it already vacated.
    visited: dict[int, set[AxialCoord]] = {i: {start_position[i]} for i in member_ids}

    def _step_aside(sid: int) -> bool:
        """Forces `sid` one step aside -- to whichever open neighbor its
        own `score_move` ranks best, but *unconditionally* taking one
        (never comparing against staying, unlike the ordinary walk below)
        -- when it's blocking a higher-priority (earlier-round-robin)
        member that's already decided its own best move runs through
        `sid`'s current hex. The previous behaviour (`resolve(sid)` -- the
        blocker's own full scoring-based decision, requiring a *strict*
        improvement over staying) let a blocker that was already scoring
        well right where it stood veto the ship behind it forever -- found
        via self-play (seed 1, configs/dev_scored.json vs itself never
        reaching a winner in 1000 turns; battle_log and ship counts both
        went flat around turn 200, capital ships included). Escorts exist
        to serve the formation's advance, not to independently veto it, so
        clearing the way takes priority over `sid` simply staying put --
        but *which* open neighbor it steps to should still be `sid`'s own
        best available choice (e.g. `_rearguard_term`-aware -- a carrier
        getting bumped from behind by its own catching-up battleship
        should still prefer falling back closer to it, not getting shoved
        further ahead by always greedily minimizing goal distance, which
        is what this used to do and is exactly what let a bumped carrier
        stay perpetually out in front of its own screen no matter how
        steep `_AHEAD_OF_SCREEN_PENALTY_SCALE` got -- found via direct
        repro, see tests/test_ai_move_scoring.py). Returns whether `sid`
        actually moved (False if out of movement or boxed in itself --
        the caller falls back to today's "genuinely stuck" handling).

        Never steps `sid` into a hex it has already occupied earlier in
        *this* `_plan_moves` call (see `visited` above) -- without that,
        two ships packed into a tight knot (a crowded force still bunched
        up near its own port, say) can force the exact same blocker aside
        repeatedly across a single other ship's `resolve()` retries, each
        time nudging it to whichever *adjacent* hex scores best from
        wherever it currently sits -- which, for two hexes that score
        almost identically, is often the hex it was just nudged out of,
        one call ago. The blocker ping-pongs back and forth between the
        same two cells, burning its own movement on a "clearing" that
        never actually stays cleared, while the ship it was supposedly
        unblocking never gets a hex to move into either -- found via a
        real replay review (game90): a battleship boxed in by its own
        force-mates sat dead still for several turns, and a direct,
        instrumented repro of this exact call confirmed the thrash
        (`_step_aside(6)` called five times in a row for the same
        cruiser, alternating two destinations, before anyone's
        `movement_remaining` ran out). Refusing to revisit a hex still
        allows the legitimate case this must keep working (see
        `test_plan_force_movement_scored_reorders_around_a_blocking_
        escort`'s own corridor): a single-file corridor forces the same
        blocker to be nudged again and again as the ship behind it keeps
        closing the gap, but each nudge is onto genuinely new ground, so
        `visited` never rules it out. Only a blocker with nothing left
        but ground it's already covered is treated as unresolvable --
        same outcome as being boxed in by terrain, just without the
        pointless movement spent finding that out."""
        ship = game_state.ships[sid]
        if ship.movement_remaining <= 0 or goal_field is None:
            return False
        leaving_port = started_at_port[sid] and not first_step_taken[sid]
        open_candidates = [
            n
            for n in neighbors(ship.position)
            if n not in visited[sid]
            and _classify_step(game_state, ship.owner, n, leaving_port, ship.movement_remaining) == "open"
        ]
        if not open_candidates:
            return False
        best_n = max(
            open_candidates,
            key=lambda n: (
                score_move(ship, n, game_state, force, visible_enemies, model, goal_field, ai_config),
                -sea_route_distance(goal_field, n),
                n,
            ),
        )
        ship.position = best_n
        ship.movement_remaining -= 1
        first_step_taken[sid] = True
        visited[sid].add(best_n)
        best_position[sid] = best_n
        # sid hasn't been through resolve() of its own yet (it's still
        # unresolved -- that's exactly why it was available to block in
        # the first place), so this also re-seeds its own running best
        # score from its new hypothetical position, the same way the
        # Phase 1 seed loop above originally did from its start position.
        best_score[sid] = score_move(ship, best_n, game_state, force, visible_enemies, model, goal_field, ai_config)
        return True

    def resolve(sid: int) -> None:
        if sid in done or sid in pending:
            return
        pending.append(sid)
        while True:
            ship = game_state.ships[sid]
            if ship.movement_remaining <= 0:
                break
            if pace_budget is not None and hops_taken[sid] >= pace_budget.get(sid, float("inf")):
                break
            leaving_port = started_at_port[sid] and not first_step_taken[sid]
            open_candidates: list[AxialCoord] = []
            blocker_id: int | None = None
            for n in neighbors(ship.position):
                step = _classify_step(game_state, ship.owner, n, leaving_port, ship.movement_remaining)
                if step == "enemy":
                    occupant = game_state.ship_at(n)
                    if occupant is not None and claimed_by.get(occupant.id, sid) != sid:
                        continue  # already claimed by a different plannable ship this call
                    open_candidates.append(n)
                elif step == "open":
                    open_candidates.append(n)
                elif step == "passthrough" and blocker_id is None:
                    occupant = game_state.ship_at(n)
                    if occupant is not None and occupant.id in member_ids and occupant.id not in done:
                        blocker_id = occupant.id

            scored = [
                (n, score_move(ship, n, game_state, force, visible_enemies, model, goal_field, ai_config))
                for n in open_candidates
            ]
            # Tie-break toward whichever candidate makes real sea-route
            # progress -- see the acceptance check just below for why a
            # pure tie needs this to ever actually move anyone.
            progress_key = (lambda n: -sea_route_distance(goal_field, n)) if goal_field is not None else (lambda n: 0)
            best_n, best_s = max(scored, key=lambda p: (p[1], progress_key(p[0]), p[0])) if scored else (None, None)

            # A strict improvement always qualifies, same as before. An
            # exact *tie* with the current best now also qualifies if it
            # makes real progress toward the goal -- otherwise two
            # separate, unrelated flat ties (one ship's goal-progress
            # exactly cancelling another term's own flat credit) can
            # mutually deadlock a whole force with no blocking relation
            # between them at all, so _step_aside never even engages
            # (found via self-play review, game74: a cruiser's advance
            # exactly tied against losing CombatConfig.ac_bonus_radius
            # proximity to its own carrier, while the carrier's own
            # _rearguard_term measured its gap against that same, now
            # permanently-stuck cruiser -- each straightforwardly
            # deadlocked the other, forever, with neither strictly
            # "blocking" the other's hex at all).
            is_progress = (
                best_n is not None
                and goal_field is not None
                and sea_route_distance(goal_field, best_n) < sea_route_distance(goal_field, ship.position)
            )
            if best_n is not None and (best_s > best_score[sid] or (best_s == best_score[sid] and is_progress)):
                previous_position = ship.position
                ship.position = best_n
                ship.movement_remaining -= 1
                first_step_taken[sid] = True
                hops_taken[sid] += 1
                visited[sid].add(best_n)
                best_score[sid] = best_s
                best_position[sid] = best_n
                new_target = game_state.ship_at(best_n)
                if new_target is not None and new_target.owner != ship.owner:
                    claimed_by[new_target.id] = sid
                if (
                    ship.kind == ShipKind.CARRIER
                    and ship.movement_remaining > 0
                    and _carrier_newly_threatened(ship, game_state)
                ):
                    # This exact hop just revealed a real, reachable
                    # threat that the stale visible_enemies/model
                    # snapshot this whole call started with had no way
                    # to know about -- retreat exactly one hop and stop
                    # advancing this ship for the rest of this call,
                    # mirroring tla.ai.policy._carrier_scouting_advance's
                    # own identical real-world behavior (see this
                    # function's own docstring for why that doctrine
                    # doesn't already carry over here on its own).
                    # Un-claims any target this hop had claimed -- never
                    # actually attacked, so nothing should still be
                    # reserving it. No reserved-movement safety margin
                    # the way that real mechanism keeps (AiConfig.
                    # carrier_scout_retreat_reserve) -- simpler here: if
                    # this exact hop happened to spend the last point,
                    # there's genuinely nothing left to retreat with,
                    # same as it would be for any other ship.
                    if new_target is not None:
                        claimed_by.pop(new_target.id, None)
                    ship.position = previous_position
                    ship.movement_remaining -= 1
                    best_score[sid] = score_move(
                        ship, previous_position, game_state, force, visible_enemies, model, goal_field, ai_config
                    )
                    best_position[sid] = previous_position
                    break
                continue

            if blocker_id is not None and blocker_id not in pending and _step_aside(blocker_id):
                continue  # retry now that the blocker has stepped aside

            break  # genuinely stuck: nothing improves, no resolvable blocker
        pending.pop()
        done.add(sid)
        resolution_order.append(sid)

    for sid in _round_robin_order(member_ids, game_state):
        resolve(sid)

    if carrier_reserve:
        for cid, reserve in carrier_reserve.items():
            game_state.ships[cid].movement_remaining += reserve
        _assist_attacks_with_reserved_carriers(game_state, set(member_ids), claimed_by, best_position, carrier_reserve)

    for i in member_ids:
        ship = game_state.ships[i]
        ship.position = start_position[i]
        ship.movement_remaining = start_remaining[i]

    return best_position, resolution_order


def _try_reserved_carrier_assist(
    game_state: GameState,
    attacker: Ship,
    target: Ship,
    carrier_reserve: dict[int, int],
) -> list[tuple[int, AxialCoord, int]]:
    """Tentatively moves as many of `carrier_reserve`'s still-available
    carriers (skipping `attacker` itself, in case it's a carrier) as
    needed into `CombatConfig.ac_bonus_radius` of `target`, stopping the
    instant `secures_kill(attacker, target, game_state)` flips true --
    the user's own stacking example: a single carrier's assist might not
    be enough, but a second one's, stacked on top of the first, can be.
    Exactly mirrors the real combat math (`secures_kill`/`carrier_bonus_
    for` both read `game_state.ships` fresh, so moving a carrier's
    *hypothetical* position here is immediately visible to them, same as
    any other ship's hypothetical move already is throughout this
    module). Each candidate hex is also vetoed by `_carrier_newly_
    threatened`, the same safety check every other carrier hop in this
    module already goes through -- an assist is never allowed to walk a
    carrier somewhere it would otherwise refuse to go on safety grounds
    alone.

    Returns the `(carrier_id, previous_position, previous_movement_
    remaining)` of every carrier actually moved, for the caller to
    either keep (a real commitment -- see `_assist_attacks_with_
    reserved_carriers`) or undo right away (a seed-time-only lookahead,
    just to decide whether attacking here is worth it in the first place
    -- see `_plan_moves`'s own attack-seed loop). Empty if the kill was
    already secured with no help needed, or if every available carrier's
    help combined still doesn't secure it -- in the latter case every
    tentative move already tried is rolled back before returning, so the
    caller never has anything left to undo itself: unlike
    `_carrier_newly_threatened`'s own per-candidate veto, there's no
    partial credit here, since the whole point of holding movement back
    is the tension the user raised directly ("getting maximum attack
    bonus often puts the CVs in a more vulnerable position... but if it
    enables more kills it can be worth it") -- worth spending only when
    it actually flips the outcome, never for a partial assist that
    changes nothing. Does not mutate `carrier_reserve` itself -- only
    reads it to know which carriers still have anything left to spend;
    the caller decides whether a real commitment happened."""
    if secures_kill(attacker, target, game_state):
        return []
    radius = game_state.config.combat.ac_bonus_radius
    committed: list[tuple[int, AxialCoord, int]] = []
    for carrier_id, reserve in carrier_reserve.items():
        if carrier_id == attacker.id or reserve <= 0:
            continue
        carrier = game_state.ships[carrier_id]
        reachable = movement.reachable_hexes(carrier, game_state)
        in_range = [
            h for h in reachable
            if distance(h, target.position) <= radius and game_state.ship_at(h) is None
        ]
        if not in_range:
            continue
        best_hex = min(in_range, key=lambda h: (reachable[h], h))
        previous_position, previous_remaining = carrier.position, carrier.movement_remaining
        carrier.position = best_hex
        carrier.movement_remaining -= reachable[best_hex]
        if _carrier_newly_threatened(carrier, game_state, exclude_ids=frozenset({target.id})):
            carrier.position, carrier.movement_remaining = previous_position, previous_remaining
            continue
        committed.append((carrier_id, previous_position, previous_remaining))
        if secures_kill(attacker, target, game_state):
            return committed
    for carrier_id, previous_position, previous_remaining in committed:
        game_state.ships[carrier_id].position = previous_position
        game_state.ships[carrier_id].movement_remaining = previous_remaining
    return []


def _assist_attacks_with_reserved_carriers(
    game_state: GameState,
    member_ids: set[int],
    claimed_by: dict[int, int],
    best_position: dict[int, AxialCoord],
    carrier_reserve: dict[int, int],
) -> None:
    """Phase 3 of the user's own three-phase design (phase 1: each
    carrier's ordinary move earlier in `_plan_moves`, minus its held-back
    reserve; phase 2: every other member's own ordinary move/attack-seed,
    also earlier -- the seed loop's own tentative use of `_try_reserved_
    carrier_assist` already made sure an attack worth taking *with*
    assist looks worth taking at all): for every attack this call's plan
    actually commits to (`claimed_by`) by an `AC_BONUS_ELIGIBLE_KINDS`
    member, spend the same helper for real -- this time keeping whatever
    it moves instead of undoing it. A carrier that ends up committed has
    its reserve zeroed out (so a later attack in this same pass can't
    also claim it) and `best_position` updated to its new hex, exactly
    like any other member's own planned destination."""
    if not any(reserve > 0 for reserve in carrier_reserve.values()):
        return
    for target_id, attacker_id in list(claimed_by.items()):
        if attacker_id not in member_ids:
            continue
        attacker = game_state.ships.get(attacker_id)
        target = game_state.ships.get(target_id)
        if attacker is None or target is None or attacker.kind not in AC_BONUS_ELIGIBLE_KINDS:
            continue
        committed = _try_reserved_carrier_assist(game_state, attacker, target, carrier_reserve)
        for carrier_id, _, _ in committed:
            carrier_reserve[carrier_id] = 0
            best_position[carrier_id] = game_state.ships[carrier_id].position


def plan_force_movement_scored(
    game_state: GameState,
    player: PlayerId,
    force: TaskForce,
    model: EnemyModel,
    ai_config: AiConfig,
    visible_enemies_fn: Callable[[], dict[int, Ship]],
    apply_move: Callable[[Ship, AxialCoord], None],
) -> Iterator[None]:
    """Moves every still-alive member of `force` this turn, in two phases
    -- see `_plan_moves`'s own docstring for the planning phase in detail,
    and `AiConfig.scored_task_force_movement_enabled` for the real example
    (game68) that motivated this two-phase design over the original
    single-phase "score full destinations, execute the single best one,
    refresh, repeat," which let a fast/cheap ship commit to a solo leap
    before the rest of the force had a chance to plan its own advance.

    Phase 1 (`_plan_moves`) builds a destination for every still-unresolved
    member without physically moving anyone. Phase 2 then actually
    executes that plan, one ship at a time, via `apply_move` -- in the
    *same order Phase 1 actually resolved them in* (not just `_round_
    robin_order` again -- a blocked ship can pull another one forward out
    of its normal turn during planning, see `_plan_moves`'s own
    docstring, and a plan built on "the escort will have already stepped
    aside by the time I get here" is only consistent if that's the real
    execution order too). After each real move, if it revealed an
    enemy that wasn't visible when this phase's plan was built, the
    remaining, not-yet-executed members get a fresh Phase 1 plan built
    from their real current positions and the updated visibility, rather
    than blindly continuing the stale one -- the outer `while unresolved`
    loop is what drives this replan-on-new-sighting behavior. The ship
    whose own move did the revealing is folded back into that replan too,
    if it still has movement left -- otherwise it would stay permanently
    finalized for the turn despite unspent movement and despite the
    reveal being a direct result of its own last step (real example from
    self-play review: a carrier stepping forward just far enough to spot
    an enemy for the first time, then sitting there exposed with 3
    movement unused for the rest of the turn, with no mechanism to even
    consider backing off).

    Each outer-loop iteration's `goal_field` targets `TaskForce.base_hex`
    instead of the real `force.goal.target`, for every member, until
    `base_hex_reached` -- the user's own design: a newly assigned force
    heads for its own staging point first, with room to actually
    assemble, rather than departing straight from a cramped, jammed-up
    home port toward its real objective. Doesn't touch `force.goal`
    itself at all -- purely a movement-target substitution, the same way
    `force.retreating` already shadows the real goal for movement
    without ever changing it -- so this falls away on its own,
    permanently, the first time the check finds the force already there.
    Shares that one check with `record_task_force_progress`'s own stall
    exemption rather than each independently deciding "arrived" -- see
    that function's own docstring for the real regression (a self-play
    stall) two disagreeing checks caused.

    `apply_move` is the caller's own closure -- submarine-toggle,
    `_execute`, and `reevaluate_strategy_on_new_sighting` handling all
    live in `tla.ai.policy` and are injected here exactly the way `tla.ai.
    tactics.secure_kills_pass` already injects `apply_attack`, for the
    identical circular-import reason (see this module's own docstring).

    Yields once per ship actually moved, same per-ship pacing every other
    pass in `plan_movement` already uses.

    `_force_pace` is computed exactly once here, at the very top, from
    every member's full unspent movement budget for the turn -- before
    anyone (including an earlier replan iteration) has moved for real --
    see that function's own docstring for why a stable, once-per-turn
    pace matters (recomputing it from an already-partly-spent budget on
    a later replan iteration would only shrink it further, over-
    throttling). `hops_used` tracks real hops already executed per ship
    across replan iterations, so the per-iteration `pace_budget` handed
    to `_plan_moves` -- each member's remaining allowance this turn --
    stays correct the whole way through, however many replans it takes
    to finish the turn."""
    unresolved = {i for i in force.member_ids if i in game_state.ships}
    if not unresolved:
        return

    pace = _force_pace(force, game_state, ai_config)
    hops_used: dict[int, int] = {}

    while unresolved:
        visible_enemies = visible_enemies_fn()
        goal_target = force.goal.target if force.goal is not None else None
        if goal_target is not None and force.base_hex is not None and not base_hex_reached(force, game_state):
            # Not there yet -- head for the force's own staging point
            # first, same as every other goal-directed move (this
            # doesn't touch force.goal itself, only what goal_field
            # points at for now, exactly the way `retreating` already
            # shadows the real goal for movement purposes only). Once
            # arrived, this falls through to the real goal every other
            # turn after. base_hex_reached is shared with (and must stay
            # consistent with) record_task_force_progress's own stall
            # exemption -- see that function's docstring for why: this
            # module deliberately targets base_hex instead of goal.target
            # here, so progress-tracking must agree about when that's
            # still true, not use a second, independent "are we there
            # yet" check that could drift out of sync with this one.
            goal_target = force.base_hex
        goal_field = sea_distance_field(game_state, goal_target) if goal_target is not None else None
        pace_budget = (
            {sid: max(0, pace - hops_used.get(sid, 0)) for sid in unresolved} if pace is not None else None
        )
        plan, resolution_order = _plan_moves(
            game_state, force, set(unresolved), model, ai_config, visible_enemies, goal_field, pace_budget
        )
        if not plan:
            return  # nobody left who can move at all this turn

        # Execute in resolution_order where possible -- it's usually
        # already a legal order (ships mostly finish planning in roughly
        # the order they'd need to move in for real) -- but not always:
        # a ship recursively pulled forward to unblock another can finish
        # *before* the ship that unblocked it, even though that ship's own
        # destination only became free because a *third* ship vacated it
        # partway through -- an ordering relationship resolution_order
        # doesn't capture, since it only records when each ship's whole
        # walk finished, not the finer-grained sequence of who-vacated-
        # what-when inside it (found via real self-play). So this sweeps
        # resolution_order repeatedly, executing whichever planned ships
        # are *actually* reachable right now and deferring the rest to
        # the next sweep, until nothing more can progress -- self-
        # correcting for that regardless of exactly how it arose, rather
        # than trying to derive the perfect order from planning's own
        # internal recursion.
        pending_sids = list(resolution_order)
        replan = False
        while pending_sids and not replan:
            deferred: list[int] = []
            progressed = False
            for sid in pending_sids:
                if sid not in plan:
                    unresolved.discard(sid)
                    continue
                ship = game_state.ships[sid]
                destination = plan[sid]
                if destination != ship.position and destination not in movement.reachable_hexes(ship, game_state):
                    deferred.append(sid)  # not yet reachable -- still blocked by an unmoved ship
                    continue
                progressed = True
                unresolved.discard(sid)
                hops_used[sid] = hops_used.get(sid, 0) + distance(ship.position, destination)
                before_visible = set(visible_enemies_fn())
                apply_move(ship, destination)
                yield
                if sid not in game_state.ships:
                    continue  # sunk by return fire in its own attack -- nothing more to check
                if set(visible_enemies_fn()) - before_visible:
                    replan = True  # a new sighting -- replan everyone left from scratch, real positions
                    if ship.movement_remaining > 0:
                        # sid's own move is what revealed this -- its plan
                        # was built blind to it (same stale `visible_enemies`
                        # every other member of this call saw), and without
                        # this it would stay permanently finalized despite
                        # unspent movement: a carrier that steps into its
                        # own enemy-spotting range and then just stops dead
                        # there for the rest of the turn, real example from
                        # self-play review (game70, CV8, turn 2) -- it still
                        # had 3 movement left and could have at least backed
                        # off, but nothing gave it the chance to reconsider.
                        unresolved.add(sid)
                    break
            if not progressed:
                # A genuine, unresolvable conflict (shouldn't normally
                # happen -- the reordering in _plan_moves is meant to
                # avoid exactly this) -- give up on whoever's left this
                # turn rather than crashing (or looping forever: they'd
                # otherwise stay in `unresolved`, and the outer `while
                # unresolved` loop would just plan the exact same stuck
                # situation again). They'll get a fresh plan, from
                # wherever they really are, next turn.
                for sid in deferred:
                    unresolved.discard(sid)
                break
            pending_sids = deferred
