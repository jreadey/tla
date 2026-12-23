from tla.ai.enemy_model import EnemyModel
from tla.ai.move_scoring import (
    _flagship,
    _nearest_unseen_distance,
    _plan_moves,
    _readiness_fraction,
    _round_robin_order,
    plan_force_movement_scored,
    score_move,
)
from tla.ai.tactics import action_value
from tla.ai.task_force import GoalKind, TaskForce, TaskForceGoal, sea_distance_field
from tla.board import Board
from tla.config import AiConfig, Config, FleetConfig, FowConfig
from tla.game_state import GameState
from tla.hexgrid import AxialCoord, distance, hexes_in_range
from tla.ship import Ship, ShipKind
from tla.tile import PLAYER_A, PLAYER_B, Tile, TerrainType


def _sea_board(radius: int = 10) -> Board:
    board = Board(width=radius * 2 + 1, height=radius * 2 + 1)
    for coord in hexes_in_range(AxialCoord(0, 0), radius):
        board.tiles[coord] = Tile(coord=coord, terrain=TerrainType.SEA)
    return board


def _ship(
    coord: AxialCoord, kind: ShipKind, owner, ship_id: int, hp: int | None = None, surfaced: bool = True
) -> Ship:
    stats = Config().ship_stats.stats[kind]
    return Ship(
        id=ship_id, kind=kind, owner=owner, position=coord,
        current_hp=hp if hp is not None else stats.hp, surfaced=surfaced, movement_remaining=stats.movement,
    )


def _config(ai: AiConfig | None = None) -> Config:
    """FowConfig disabled (every test scenario's own visible_enemies dict
    is explicit, not FOW-derived) and FleetConfig zeroed -- a naively
    default FleetConfig would otherwise seed EnemyModel with real believed
    mass for the opponent's whole unplaced starting fleet, contaminating
    the exposure/vision terms with phantom "unseen ship" pool mass that
    has nothing to do with what a given scenario actually placed on the
    board. Same reasoning test_ai_naive.py's own _empty_enemy_model
    exists for."""
    return Config(fow=FowConfig(enabled=False), fleet=FleetConfig(counts={}), ai=ai or AiConfig())


def _game_state(board: Board, ships: list[Ship], config: Config | None = None) -> GameState:
    return GameState(config=config or _config(), board=board, ships={s.id: s for s in ships})


def _zeroed_ai_config(**overrides) -> AiConfig:
    """Every move_score_* weight at 0 except whatever `overrides` sets --
    isolates a single scoring term for a test, same reasoning
    `test_ai_scoring.py` isolates matchup_score's own sub-terms."""
    fields = {
        "move_score_goal_weight": 0.0,
        "move_score_attack_weight": 0.0,
        "move_score_screen_weight": 0.0,
        "move_score_cohesion_weight": 0.0,
        "move_score_exposure_weight": 0.0,
        "move_score_vision_weight": 0.0,
        "move_score_rearguard_weight": 0.0,
        "move_score_own_port_weight": 0.0,
        "move_score_fog_proximity_weight": 0.0,
        "task_force_readiness_bonus": 0.0,
    }
    fields.update(overrides)
    return AiConfig(**fields)


# -- score_move: attack term ------------------------------------------------


def test_score_move_attack_term_equals_action_value_at_an_enemy_hex():
    board = _sea_board()
    config = _config(ai=_zeroed_ai_config(move_score_attack_weight=1.0))
    attacker = _ship(AxialCoord(0, 0), ShipKind.CRUISER, PLAYER_A, 1)
    target = _ship(AxialCoord(1, 0), ShipKind.DESTROYER, PLAYER_B, 2, hp=2)
    gs = _game_state(board, [attacker, target], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    score = score_move(attacker, target.position, gs, force, {2: target}, model, None, gs.config.ai)

    assert score == action_value(attacker, target, gs, gs.config.ai)


def test_score_move_attack_term_penalizes_a_declined_tie_rather_than_staying_neutral():
    # Regression test for a real self-play review finding (game72, turn
    # 3): a carrier attacked a surfaced submarine in a declined tie
    # (matchup_score == 0, worth_a_tie == False -- a cost-4 sub isn't
    # worth losing a cost-10 carrier over) and took a real -4 HP for a
    # real -2 dealt. action_value alone returns exactly 0 for this --
    # correct for a true stalemate, but not a deterrent at all for an
    # active, costly exchange that secures nothing. User's own standing
    # rule, confirmed directly: "if you're just attacking to reduce hit
    # points you might as well wait for the enemy to come to you."
    board = _sea_board()
    config = _config(ai=_zeroed_ai_config(move_score_attack_weight=1.0))
    carrier = _ship(AxialCoord(0, 0), ShipKind.CARRIER, PLAYER_A, 1)
    sub = _ship(AxialCoord(1, 0), ShipKind.SUBMARINE, PLAYER_B, 2)
    gs = _game_state(board, [carrier, sub], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    score = score_move(carrier, sub.position, gs, force, {2: sub}, model, None, gs.config.ai)

    assert action_value(carrier, sub, gs, gs.config.ai) == 0.0  # confirms the declined tie itself is real
    assert score < 0.0  # but the move score must still actively discourage it


def test_score_move_attack_term_still_equals_action_value_when_a_kill_is_secured():
    # The new penalty above must not touch the ordinary, already-tested
    # case (test_score_move_attack_term_equals_action_value_at_an_enemy_hex)
    # -- restated explicitly here as a direct secures_kill contrast against
    # the declined-tie case right above, rather than relying on that older
    # test alone to cover it.
    board = _sea_board()
    config = _config(ai=_zeroed_ai_config(move_score_attack_weight=1.0))
    cruiser = _ship(AxialCoord(0, 0), ShipKind.CRUISER, PLAYER_A, 1)
    weak_target = _ship(AxialCoord(1, 0), ShipKind.DESTROYER, PLAYER_B, 2, hp=2)
    gs = _game_state(board, [cruiser, weak_target], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    score = score_move(cruiser, weak_target.position, gs, force, {2: weak_target}, model, None, gs.config.ai)

    assert score == action_value(cruiser, weak_target, gs, gs.config.ai)


def test_readiness_fraction_scales_with_force_size_toward_the_target_max():
    ai_config = AiConfig(task_force_target_max_size=20)
    small = TaskForce(id=1, owner=PLAYER_A, member_ids=set(range(4)))  # 4 members
    large = TaskForce(id=2, owner=PLAYER_A, member_ids=set(range(20)))  # at the cap

    assert _readiness_fraction(small, ai_config) == 0.2
    assert _readiness_fraction(large, ai_config) == 1.0


def test_readiness_fraction_caps_at_one_beyond_the_target_max():
    ai_config = AiConfig(task_force_target_max_size=10)
    oversized = TaskForce(id=1, owner=PLAYER_A, member_ids=set(range(25)))

    assert _readiness_fraction(oversized, ai_config) == 1.0


def test_attack_term_grows_with_force_readiness():
    # User's own design: a large, well-developed force should be
    # noticeably more willing to actually take a fight than a brand-new
    # one would be -- multiple carriers stacked in one force are far
    # more useful in a single engagement than split across separate
    # forces, so a force that's grown large shouldn't hang back the same
    # amount a tiny one would.
    board = _sea_board()
    config = _config(ai=_zeroed_ai_config(move_score_attack_weight=1.0, task_force_readiness_bonus=1.0))
    cruiser = _ship(AxialCoord(0, 0), ShipKind.CRUISER, PLAYER_A, 1)
    target = _ship(AxialCoord(1, 0), ShipKind.DESTROYER, PLAYER_B, 2, hp=2)
    gs = _game_state(board, [cruiser, target], config)
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    small_force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    large_force = TaskForce(id=2, owner=PLAYER_A, member_ids={1} | set(range(100, 100 + 19)))

    small_score = score_move(cruiser, target.position, gs, small_force, {2: target}, model, None, gs.config.ai)
    large_score = score_move(cruiser, target.position, gs, large_force, {2: target}, model, None, gs.config.ai)

    assert large_score > small_score


def test_score_move_attack_term_is_zero_at_an_empty_hex():
    board = _sea_board()
    config = _config(ai=_zeroed_ai_config(move_score_attack_weight=1.0))
    ship = _ship(AxialCoord(0, 0), ShipKind.CRUISER, PLAYER_A, 1)
    gs = _game_state(board, [ship], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    assert score_move(ship, AxialCoord(1, 0), gs, force, {}, model, None, gs.config.ai) == 0.0


# -- score_move: the CA-vs-screening-vs-a-securable-kill case ---------------


def test_score_move_prefers_a_securable_kill_over_screening_the_carrier():
    # game65/game66-shaped: a cruiser could either stand between its own
    # carrier and a visible battleship threat, or attack a weak destroyer
    # it can solo-secure -- the exact scenario that motivated this whole
    # redesign (screening used to win unconditionally by being checked
    # first in the old procedural chain, regardless of what else was on
    # the table).
    board = _sea_board()
    config = _config(ai=AiConfig())
    carrier = _ship(AxialCoord(0, 0), ShipKind.CARRIER, PLAYER_A, 1)
    cruiser = _ship(AxialCoord(2, 0), ShipKind.CRUISER, PLAYER_A, 2)
    threat = _ship(AxialCoord(4, 0), ShipKind.BATTLESHIP, PLAYER_B, 3)
    weak_target = _ship(AxialCoord(2, -2), ShipKind.DESTROYER, PLAYER_B, 4, hp=2)
    gs = _game_state(board, [carrier, cruiser, threat, weak_target], config)
    force = TaskForce(
        id=1, owner=PLAYER_A, member_ids={1, 2}, goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(8, 0))
    )
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    visible = {3: threat, 4: weak_target}
    goal_field = sea_distance_field(gs, force.goal.target)

    screen_hex = AxialCoord(3, 0)  # genuinely between the carrier and the threat
    attack_hex = weak_target.position

    screen_score = score_move(cruiser, screen_hex, gs, force, visible, model, goal_field, gs.config.ai)
    attack_score = score_move(cruiser, attack_hex, gs, force, visible, model, goal_field, gs.config.ai)

    assert attack_score > screen_score


# -- _flagship / score_move: cohesion ------------------------------------


def test_flagship_prefers_a_carrier_over_every_other_kind():
    board = _sea_board()
    carrier = _ship(AxialCoord(0, 0), ShipKind.CARRIER, PLAYER_A, 1)
    battleship = _ship(AxialCoord(1, 0), ShipKind.BATTLESHIP, PLAYER_A, 2)
    gs = _game_state(board, [carrier, battleship])
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 2})

    assert _flagship(force, gs).id == 1


def test_flagship_falls_back_through_rank_order_as_higher_ranks_die():
    # User's own design: CV > BB > CA > DD > SS > PB, and the flag passes
    # to the next-highest-ranked survivor the instant a higher one is
    # gone -- confirmed by removing ships from game_state.ships entirely
    # (a real sinking), not just by varying which ids are *present*.
    board = _sea_board()
    battleship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    cruiser = _ship(AxialCoord(1, 0), ShipKind.CRUISER, PLAYER_A, 2)
    destroyer = _ship(AxialCoord(2, 0), ShipKind.DESTROYER, PLAYER_A, 3)
    gs = _game_state(board, [battleship, cruiser, destroyer])
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 2, 3})

    assert _flagship(force, gs).id == 1  # battleship -- highest rank present
    del gs.ships[1]
    assert _flagship(force, gs).id == 2  # cruiser -- next in line
    del gs.ships[2]
    assert _flagship(force, gs).id == 3  # destroyer -- last one standing


def test_flagship_is_none_for_a_force_with_no_living_members():
    board = _sea_board()
    gs = _game_state(board, [])
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 2})

    assert _flagship(force, gs) is None


def test_cohesion_term_measures_against_the_flagship_not_the_nearest_teammate():
    # Regression test for a real self-play review finding (game73 turn
    # 2): a 6-ship force split into three tight pairs that each satisfied
    # the old "nearest teammate" cohesion check internally while drifting
    # apart from each other as a whole -- a battleship+submarine duo
    # raced far ahead of the carrier, each one individually always within
    # task_force_max_separation of its own partner. Here, a battleship
    # sits right next to a submarine (distance 1 -- would fully satisfy
    # the old nearest-neighbor check) but both are far from the carrier
    # (the flagship) -- the battleship's cohesion score must still
    # reflect that real distance, not the cheap nearby submarine.
    board = _sea_board(radius=15)
    config = _config(ai=_zeroed_ai_config(move_score_cohesion_weight=1.0, task_force_max_separation=4))
    carrier = _ship(AxialCoord(0, 0), ShipKind.CARRIER, PLAYER_A, 1)
    battleship = _ship(AxialCoord(8, 0), ShipKind.BATTLESHIP, PLAYER_A, 2)
    submarine = _ship(AxialCoord(9, 0), ShipKind.SUBMARINE, PLAYER_A, 3)  # right next to the battleship
    gs = _game_state(board, [carrier, battleship, submarine], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 2, 3})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    score = score_move(battleship, battleship.position, gs, force, {}, model, None, config.ai)

    # 8 hexes from the carrier, 4 over the separation budget -- a real
    # penalty, not the ~0 the old nearest-teammate (distance 1) check
    # would have given it: -4.0 for the 4 hexes beyond the cap, plus
    # -1.2 (4 hexes within the cap * _FOLLOW_LEADER_PULL_SCALE) for the
    # mild, continuous pull that applies even inside the cap -- see
    # _cohesion_term's own docstring.
    assert score == -5.2


def test_cohesion_term_rewards_closing_the_gap_even_within_the_separation_cap():
    # Real example (game85): a carrier (the flagship) pushed 5+ hexes
    # ahead over several turns while its escorts sat at their exact
    # starting hexes the whole time, each already within the old cap and
    # so getting zero further credit for closing in behind it. A ship
    # moving to a hex closer to the flagship -- still well within the
    # cap either way -- must now score strictly better than one moving
    # to a hex farther away.
    board = _sea_board(radius=15)
    config = _config(ai=_zeroed_ai_config(move_score_cohesion_weight=1.0, task_force_max_separation=4))
    carrier = _ship(AxialCoord(0, 0), ShipKind.CARRIER, PLAYER_A, 1)
    battleship = _ship(AxialCoord(3, 0), ShipKind.BATTLESHIP, PLAYER_A, 2)
    gs = _game_state(board, [carrier, battleship], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 2})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    closer = score_move(battleship, AxialCoord(1, 0), gs, force, {}, model, None, config.ai)
    farther = score_move(battleship, AxialCoord(3, 0), gs, force, {}, model, None, config.ai)

    assert closer > farther


def test_cohesion_term_penalty_is_continuous_across_the_separation_cap():
    # The mild in-cap pull and the steeper beyond-cap penalty must meet
    # exactly at the cap -- no discontinuous jump right at the boundary,
    # just a change in slope.
    board = _sea_board(radius=15)
    config = _config(ai=_zeroed_ai_config(move_score_cohesion_weight=1.0, task_force_max_separation=4))
    carrier = _ship(AxialCoord(0, 0), ShipKind.CARRIER, PLAYER_A, 1)
    battleship = _ship(AxialCoord(4, 0), ShipKind.BATTLESHIP, PLAYER_A, 2)
    gs = _game_state(board, [carrier, battleship], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 2})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    at_cap = score_move(battleship, AxialCoord(4, 0), gs, force, {}, model, None, config.ai)  # gap 4
    one_beyond = score_move(battleship, AxialCoord(5, 0), gs, force, {}, model, None, config.ai)  # gap 5

    assert at_cap == -4 * 0.3
    assert one_beyond == -4 * 0.3 - 1.0


# -- score_move: exposure -----------------------------------------------


def test_score_move_exposure_weighs_a_carrier_more_than_a_destroyer():
    # Threat is a *pair* of battleships, not one -- with just one, this
    # carrier+destroyer force isn't actually outmatched (see
    # _outmatch_fraction), so exposure would be fully discounted to 0 for
    # both ships and this comparison would trivially pass with nothing
    # left to compare. Two makes the force genuinely overmatched, same as
    # the comparison originally intended.
    board = _sea_board()
    config = _config(ai=_zeroed_ai_config(move_score_exposure_weight=1.0))
    carrier = _ship(AxialCoord(0, 0), ShipKind.CARRIER, PLAYER_A, 1)
    destroyer = _ship(AxialCoord(0, 1), ShipKind.DESTROYER, PLAYER_A, 2)
    enemy_bb = _ship(AxialCoord(5, 0), ShipKind.BATTLESHIP, PLAYER_B, 3)
    enemy_bb2 = _ship(AxialCoord(5, 1), ShipKind.BATTLESHIP, PLAYER_B, 4)
    gs = _game_state(board, [carrier, destroyer, enemy_bb, enemy_bb2], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 2})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    model.observe_ship_state(3, ShipKind.BATTLESHIP, enemy_bb.position, enemy_bb.current_hp, gs)
    model.observe_ship_state(4, ShipKind.BATTLESHIP, enemy_bb2.position, enemy_bb2.current_hp, gs)
    risky_hex = AxialCoord(4, 0)

    visible = {3: enemy_bb, 4: enemy_bb2}
    carrier_score = score_move(carrier, risky_hex, gs, force, visible, model, None, gs.config.ai)
    destroyer_score = score_move(destroyer, risky_hex, gs, force, visible, model, None, gs.config.ai)

    assert carrier_score < destroyer_score  # same risk, but the carrier's own loss would cost more


def test_score_move_exposure_does_not_double_count_the_target_being_attacked():
    # A real bug caught via a full plan_movement integration run: scoring
    # an attack hex used to fold the target's own believed damage into
    # the exposure penalty, as if it would still be standing there
    # hitting back next turn -- when landing the attack is exactly what
    # resolves it. Confirmed via the actual numbers: a cruiser (cost 7)
    # attacking a destroyer (damage 2) it can solo-secure should NOT pay
    # a -14 (2 * 7) exposure penalty on top of the attack's own value.
    board = _sea_board()
    config = _config(ai=_zeroed_ai_config(move_score_exposure_weight=1.0))
    cruiser = _ship(AxialCoord(0, 0), ShipKind.CRUISER, PLAYER_A, 1)
    target = _ship(AxialCoord(1, 0), ShipKind.DESTROYER, PLAYER_B, 2, hp=2)
    gs = _game_state(board, [cruiser, target], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    model.observe_ship_state(2, ShipKind.DESTROYER, target.position, target.current_hp, gs)

    score = score_move(cruiser, target.position, gs, force, {2: target}, model, None, gs.config.ai)

    assert score == 0.0  # the target's own damage stat is exactly what got subtracted out


def test_score_move_exposure_still_counts_a_bystander_near_an_attack_hex():
    # The fix above only excludes the specific ship being attacked --
    # some other, still-alive visible threat near the same hex should
    # still count against it.
    board = _sea_board()
    config = _config(ai=_zeroed_ai_config(move_score_exposure_weight=1.0))
    cruiser = _ship(AxialCoord(0, 0), ShipKind.CRUISER, PLAYER_A, 1)
    target = _ship(AxialCoord(1, 0), ShipKind.DESTROYER, PLAYER_B, 2, hp=2)
    bystander = _ship(AxialCoord(1, 1), ShipKind.BATTLESHIP, PLAYER_B, 3)
    gs = _game_state(board, [cruiser, target, bystander], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    model.observe_ship_state(2, ShipKind.DESTROYER, target.position, target.current_hp, gs)
    model.observe_ship_state(3, ShipKind.BATTLESHIP, bystander.position, bystander.current_hp, gs)

    score = score_move(cruiser, target.position, gs, force, {2: target, 3: bystander}, model, None, gs.config.ai)

    assert score < 0.0  # the bystander battleship's own damage still counts


def test_score_move_exposure_is_zero_when_the_ship_dies_in_a_worthwhile_tie():
    # Real example: a submerged submarine (hp 3) attacking a full-hp
    # battleship is an exact tie (matchup_score == 0) that's worth taking
    # (scoring.worth_a_tie -- a battleship is worth far more than the
    # submarine). This engine's combat is deterministic, so a tie always
    # means mutual destruction -- the submarine is dead after this exact
    # move, so a second battleship sitting right next to the first has no
    # future submarine left to threaten. Exposure must be exactly 0, not
    # just reduced.
    board = _sea_board()
    config = _config(ai=_zeroed_ai_config(move_score_exposure_weight=1.0))
    sub = _ship(AxialCoord(0, 0), ShipKind.SUBMARINE, PLAYER_A, 1, hp=3, surfaced=False)
    target = _ship(AxialCoord(1, 0), ShipKind.BATTLESHIP, PLAYER_B, 2)
    bystander = _ship(AxialCoord(2, 0), ShipKind.BATTLESHIP, PLAYER_B, 3)
    gs = _game_state(board, [sub, target, bystander], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    model.observe_ship_state(2, ShipKind.BATTLESHIP, target.position, target.current_hp, gs)
    model.observe_ship_state(3, ShipKind.BATTLESHIP, bystander.position, bystander.current_hp, gs)

    score = score_move(sub, target.position, gs, force, {2: target, 3: bystander}, model, None, gs.config.ai)

    assert score == 0.0


def test_score_move_exposure_nets_against_the_value_secured_by_a_clean_win():
    # Same shape, but the submarine has full HP: a clean win
    # (matchup_score > 0), so it survives at low HP -- a second battleship
    # nearby is a real future risk this time, but it should be discounted
    # by the value this exact attack already banked (tactics.action_value
    # for sinking the first battleship), not charged in full on top of it.
    board = _sea_board()
    config = _config(ai=_zeroed_ai_config(move_score_exposure_weight=1.0))
    sub = _ship(AxialCoord(0, 0), ShipKind.SUBMARINE, PLAYER_A, 1, surfaced=False)
    target = _ship(AxialCoord(1, 0), ShipKind.BATTLESHIP, PLAYER_B, 2)
    bystander = _ship(AxialCoord(2, 0), ShipKind.BATTLESHIP, PLAYER_B, 3)
    gs = _game_state(board, [sub, target, bystander], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    model.observe_ship_state(2, ShipKind.BATTLESHIP, target.position, target.current_hp, gs)
    model.observe_ship_state(3, ShipKind.BATTLESHIP, bystander.position, bystander.current_hp, gs)
    secured = action_value(sub, target, gs, gs.config.ai)

    score = score_move(sub, target.position, gs, force, {2: target, 3: bystander}, model, None, gs.config.ai)

    # Raw exposure (bystander's damage(4) * submarine's cost(4)) would be
    # -16 undiscounted -- but the lone submarine (hp 4, damage 4) is
    # genuinely outmatched by the believed threat (both battleships' hp,
    # 24, vs. its own damage), so _outmatch_fraction scales the bystander's
    # damage down first: own dies-in = 4/4 = 1 round, threat dies-in =
    # 24/4 = 6 rounds, fraction = 1 - 1/6 = 5/6. Then netted against the
    # value just secured, same as before.
    assert score == -((4.0 * (5 / 6)) * 4.0 - secured)
    assert score > -16.0


def test_score_move_exposure_does_not_favor_retreating_from_a_roughly_even_fight():
    # Regression test for a real self-play review finding (game70, turn
    # 6: an 8-ship force facing a roughly-even enemy TF drifted backward
    # for 6 straight turns under nominal ADVANCE, with force.retreating
    # never set -- a genuine retreat decision never got made, exposure
    # avoidance alone did it, one hex at a time). Real, un-zeroed default
    # weights: a lone battleship (hp 12, damage 4) 3 hexes from an equally
    # strong enemy battleship, with a goal straight ahead. Before
    # _outmatch_fraction, stepping away from the threat (clearing its
    # believed-exposure radius entirely) beat both staying and advancing
    # -- confirmed directly against the pre-fix formula. Not actually
    # outmatched here (even strength), so the fix should let advancing win.
    board = _sea_board(radius=15)
    config = _config(ai=AiConfig())  # real default weights
    bb = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    enemy_bb = _ship(AxialCoord(3, 0), ShipKind.BATTLESHIP, PLAYER_B, 2)
    gs = _game_state(board, [bb, enemy_bb], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1}, goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(12, 0)))
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    model.observe_ship_state(2, ShipKind.BATTLESHIP, enemy_bb.position, enemy_bb.current_hp, gs)
    field = sea_distance_field(gs, force.goal.target)

    forward = score_move(bb, AxialCoord(1, 0), gs, force, {}, model, field, config.ai)
    stay = score_move(bb, AxialCoord(0, 0), gs, force, {}, model, field, config.ai)
    backward = score_move(bb, AxialCoord(-1, 0), gs, force, {}, model, field, config.ai)

    assert forward > stay > backward


def test_score_move_exposure_still_favors_retreating_when_truly_outmatched():
    # Same shape as above, but 3 enemy battleships, not 1 -- genuinely
    # outmatched this time, so _outmatch_fraction should barely discount
    # the exposure penalty at all, and stepping away from the cluster
    # should still clearly win. Confirms the fix discounts exposure by
    # how the fight actually looks, rather than disabling retreat-like
    # caution outright.
    board = _sea_board(radius=15)
    config = _config(ai=AiConfig())
    bb = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    enemies = [
        _ship(AxialCoord(3, 0), ShipKind.BATTLESHIP, PLAYER_B, 2),
        _ship(AxialCoord(3, 1), ShipKind.BATTLESHIP, PLAYER_B, 3),
        _ship(AxialCoord(2, -1), ShipKind.BATTLESHIP, PLAYER_B, 4),
    ]
    gs = _game_state(board, [bb, *enemies], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1}, goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(12, 0)))
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    for enemy in enemies:
        model.observe_ship_state(enemy.id, ShipKind.BATTLESHIP, enemy.position, enemy.current_hp, gs)
    field = sea_distance_field(gs, force.goal.target)

    forward = score_move(bb, AxialCoord(1, 0), gs, force, {}, model, field, config.ai)
    stay = score_move(bb, AxialCoord(0, 0), gs, force, {}, model, field, config.ai)
    backward = score_move(bb, AxialCoord(-1, 0), gs, force, {}, model, field, config.ai)

    assert backward > stay > forward


def test_score_move_exposure_uses_the_ships_own_hp_not_the_groups_pooled_hp():
    # Regression test for a real self-play review finding (game79 turn
    # 3): a battleship at 4 hp, surrounded by a believed threat, scored
    # as only ~9% outmatched -- because _outmatch_fraction's own "how
    # long do I survive" half pooled this ship's hp together with its
    # healthy teammates' hp into one combined number, which could absorb
    # the threat's damage for a while even though *this* ship personally
    # cannot. A teammate's own hp doesn't protect this ship from being
    # the one actually targeted and killed, so it must not change this
    # ship's own exposure at all -- confirmed by swapping the *same*
    # nearby teammate between full health and equally wounded: its
    # damage output (which legitimately helps kill the threat faster,
    # and so should still matter) is unchanged either way, isolating hp
    # as the only variable.
    board = _sea_board(radius=15)
    config = _config(ai=_zeroed_ai_config(move_score_exposure_weight=1.0))
    wounded = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1, hp=4)
    teammate = _ship(AxialCoord(1, 0), ShipKind.BATTLESHIP, PLAYER_A, 2, hp=12)
    threats = [
        _ship(AxialCoord(1, 1), ShipKind.BATTLESHIP, PLAYER_B, 3),
        _ship(AxialCoord(1, -1), ShipKind.BATTLESHIP, PLAYER_B, 4),
    ]
    gs = _game_state(board, [wounded, teammate, *threats], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 2})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    for threat in threats:
        model.observe_ship_state(threat.id, ShipKind.BATTLESHIP, threat.position, threat.current_hp, gs)

    score_with_healthy_teammate = score_move(wounded, wounded.position, gs, force, {}, model, None, config.ai)
    teammate.current_hp = 4  # same position, same damage output -- only its own hp changes
    score_with_equally_wounded_teammate = score_move(wounded, wounded.position, gs, force, {}, model, None, config.ai)

    assert score_with_healthy_teammate == score_with_equally_wounded_teammate


def test_score_move_exposure_outmatch_check_only_counts_nearby_backup():
    # Regression test for a real self-play review finding (game75):
    # individual ships in the same force reached contradictory
    # conclusions about the same local threat, because each one's own
    # "am I backed up" check (_outmatch_fraction) counted the *whole*
    # force's aggregate strength, including teammates nowhere near the
    # actual fight -- the identical failure mode `tla.ai.policy.
    # _favorable_attack`'s own backup check already fixed for a
    # different case (game64 turn 5: a battleship detached alone into a
    # 9-ship concentration because its whole force's aggregate power
    # looked sufficient). Here, a lone patrol boat is isolated right next
    # to a battleship, while its own force's real muscle (three more
    # battleships) sits far away, outside task_force_threat_radius of
    # the fight. The whole-force aggregate is plenty strong on paper;
    # the patrol boat alone is badly outmatched, and only the second
    # reading is the one that actually matters here.
    board = _sea_board(radius=15)
    config = _config(ai=_zeroed_ai_config(move_score_exposure_weight=1.0, task_force_threat_radius=4))
    patrol_boat = _ship(AxialCoord(0, 0), ShipKind.PATROL_BOAT, PLAYER_A, 1)
    far_backup = [
        _ship(AxialCoord(-10, 0), ShipKind.BATTLESHIP, PLAYER_A, 2),
        _ship(AxialCoord(-10, 1), ShipKind.BATTLESHIP, PLAYER_A, 3),
        _ship(AxialCoord(-11, 0), ShipKind.BATTLESHIP, PLAYER_A, 4),
    ]
    enemy = _ship(AxialCoord(1, 0), ShipKind.BATTLESHIP, PLAYER_B, 5)
    gs = _game_state(board, [patrol_boat, *far_backup, enemy], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 2, 3, 4})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    model.observe_ship_state(5, ShipKind.BATTLESHIP, enemy.position, enemy.current_hp, gs)

    score = score_move(patrol_boat, patrol_boat.position, gs, force, {}, model, None, config.ai)

    # Raw exposure (enemy battleship's damage(4) * patrol boat's cost(1))
    # is -4 undiscounted. The old whole-force check found this force not
    # outmatched at all (three distant battleships inflate its own side's
    # paper strength), discounting exposure to ~0 -- essentially no
    # caution at all for a ship about to be alone against a battleship.
    assert score < -3.0


# -- score_move: own port -------------------------------------------------


def test_own_port_term_penalizes_landing_on_an_already_controlled_port():
    # Real playtest finding: a patrol boat wandered onto its own,
    # already-controlled, undefended port for no reason -- which, at the
    # time, silently blocked that port's own production for as long as
    # it sat there (see the same-session production-rule fix: points
    # now keep banking while occupied, but the hex still can't spawn a
    # ship onto itself while occupied, so there's still no good reason
    # to park there unprompted).
    board = _sea_board()
    board.tiles[AxialCoord(2, 0)] = Tile(
        coord=AxialCoord(2, 0), terrain=TerrainType.LAND, is_port=True, port_owner=PLAYER_A
    )
    config = _config(ai=_zeroed_ai_config(move_score_own_port_weight=1.0))
    patrol_boat = _ship(AxialCoord(0, 0), ShipKind.PATROL_BOAT, PLAYER_A, 1)
    gs = _game_state(board, [patrol_boat], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    score = score_move(patrol_boat, AxialCoord(2, 0), gs, force, {}, model, None, config.ai)

    assert score < 0.0


def test_own_port_term_does_not_penalize_capturing_an_enemy_port():
    # The opposite situation -- a port that ISN'T already this ship's
    # own -- is a deliberate goal, not self-sabotage, and must be
    # unaffected.
    board = _sea_board()
    board.tiles[AxialCoord(2, 0)] = Tile(
        coord=AxialCoord(2, 0), terrain=TerrainType.LAND, is_port=True, port_owner=PLAYER_B
    )
    config = _config(ai=_zeroed_ai_config(move_score_own_port_weight=1.0))
    battleship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    gs = _game_state(board, [battleship], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    score = score_move(battleship, AxialCoord(2, 0), gs, force, {}, model, None, config.ai)

    assert score == 0.0


def test_own_port_term_does_not_penalize_a_damaged_ship():
    # Sitting at a controlled port while damaged is useful (tla.
    # production.run_production's own in-port repair), not
    # self-sabotage -- even though NaivePolicy doesn't yet seek repair
    # out deliberately, a ship that ends up there anyway shouldn't be
    # steered away from an opportunistic heal.
    board = _sea_board()
    board.tiles[AxialCoord(2, 0)] = Tile(
        coord=AxialCoord(2, 0), terrain=TerrainType.LAND, is_port=True, port_owner=PLAYER_A
    )
    config = _config(ai=_zeroed_ai_config(move_score_own_port_weight=1.0))
    battleship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1, hp=6)  # damaged (full hp is 12)
    gs = _game_state(board, [battleship], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    score = score_move(battleship, AxialCoord(2, 0), gs, force, {}, model, None, config.ai)

    assert score == 0.0


# -- score_move: vision -------------------------------------------------


def test_score_move_vision_term_only_applies_to_a_carrier():
    board = _sea_board()
    config = _config(ai=_zeroed_ai_config(move_score_vision_weight=1.0))
    carrier = _ship(AxialCoord(0, 0), ShipKind.CARRIER, PLAYER_A, 1)
    destroyer = _ship(AxialCoord(0, 1), ShipKind.DESTROYER, PLAYER_A, 2)
    gs = _game_state(board, [carrier, destroyer], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 2})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    assert score_move(carrier, AxialCoord(1, 0), gs, force, {}, model, None, gs.config.ai) > 0.0
    assert score_move(destroyer, AxialCoord(1, 1), gs, force, {}, model, None, gs.config.ai) == 0.0


def test_score_move_vision_term_is_suppressed_near_believed_submarine_mass():
    board = _sea_board()
    config = _config(ai=_zeroed_ai_config(move_score_vision_weight=1.0, move_score_sub_threat_threshold=0.15))
    carrier = _ship(AxialCoord(0, 0), ShipKind.CARRIER, PLAYER_A, 1)
    enemy_sub = _ship(AxialCoord(3, 0), ShipKind.SUBMARINE, PLAYER_B, 2)
    gs = _game_state(board, [carrier, enemy_sub], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    # A direct sighting collapses belief to certainty at the sub's own
    # hex -- mass_near a nearby destination should clear the threshold.
    model.observe_ship_state(2, ShipKind.SUBMARINE, enemy_sub.position, enemy_sub.current_hp, gs, surfaced=True)

    safe_score = score_move(carrier, AxialCoord(-2, 0), gs, force, {}, model, None, gs.config.ai)
    risky_score = score_move(carrier, enemy_sub.position, gs, force, {2: enemy_sub}, model, None, gs.config.ai)

    assert safe_score > 0.0
    assert risky_score == 0.0


# -- score_move: rearguard -------------------------------------------------


def test_rearguard_term_now_covers_a_carrier_not_just_destroyers_and_patrol_boats():
    # Previously `_rearguard_term` applied only to _ESCORT_KINDS (destroyer,
    # patrol boat) -- a carrier got exactly 0.0 regardless of position,
    # meaning nothing in the score ever pulled it back toward its own
    # front line. Real example (game72 turn 3): a carrier ran far ahead of
    # its own battleship/cruiser and ended up alone next to an enemy
    # submarine.
    board = _sea_board(radius=15)  # goal is at q=12 -- must be reachable, not past the board edge
    config = _config(ai=_zeroed_ai_config(move_score_rearguard_weight=1.0))
    battleship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    carrier = _ship(AxialCoord(3, 0), ShipKind.CARRIER, PLAYER_A, 2)  # already ahead of the battleship
    gs = _game_state(board, [battleship, carrier], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 2}, goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(12, 0)))
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    field = sea_distance_field(gs, force.goal.target)

    further_ahead = score_move(carrier, AxialCoord(4, 0), gs, force, {}, model, field, config.ai)
    assert further_ahead != 0.0  # no longer silently excluded


def test_rearguard_term_penalizes_breaking_level_but_not_each_further_hex():
    # Being ahead of the rearmost front-line ship (_FRONT_LINE_KINDS --
    # battleship/cruiser) used to return a plain 0.0 -- "no bonus," but
    # also no objection, which left nothing to outweigh a single hex of
    # _goal_progress_term, letting a destroyer or carrier wander ahead of
    # its own screen one hex at a time with nothing actively saying not
    # to. A *graded* penalty (scaled by how far ahead) fixed that, but
    # overshot into a different bug: it made every further hex of
    # *closing* an already-existing gap outscore the goal-progress hex it
    # cost, dragging an already-ahead ship all the way back down to
    # exactly level -- see _rearguard_term's own docstring (game74/75/77:
    # a carrier walked itself back into its own port for several turns
    # straight for exactly this reason). The fix is a flat, one-time
    # penalty instead: breaking level with the front line costs
    # something (first assertion), but a *second* ship's own best move,
    # already ahead for its own unrelated reason, isn't penalized any
    # further just for being even more ahead (second assertion) -- real
    # progress toward goal is free to win once the initial break has
    # already happened.
    board = _sea_board(radius=15)  # goal is at q=12 -- must be reachable, not past the board edge
    config = _config(ai=_zeroed_ai_config(move_score_goal_weight=1.0, move_score_rearguard_weight=1.0))
    battleship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    destroyer = _ship(AxialCoord(0, 0), ShipKind.DESTROYER, PLAYER_A, 2)
    gs = _game_state(board, [battleship, destroyer], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 2}, goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(12, 0)))
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    field = sea_distance_field(gs, force.goal.target)

    level = score_move(destroyer, AxialCoord(0, 0), gs, force, {}, model, field, config.ai)
    one_ahead = score_move(destroyer, AxialCoord(1, 0), gs, force, {}, model, field, config.ai)
    two_ahead = score_move(destroyer, AxialCoord(2, 0), gs, force, {}, model, field, config.ai)

    assert one_ahead < level  # breaking level with the front line is a real loss
    assert two_ahead > one_ahead  # but a second hex of real goal progress isn't penalized on top of that


def test_rearguard_term_does_not_drag_an_already_far_ahead_ship_backward():
    # Regression test for a real self-play review finding (game74/75/77):
    # a carrier walked itself all the way back into its own port for
    # several turns straight, with no actual threat anywhere near that
    # port -- solely because the front-line reference it was measured
    # against (a straggler stuck for its own unrelated reason: a
    # brand-new recruit still at its spawn point, a tied-up battleship)
    # never caught up, and every hex of closing that gap kept outscoring
    # the goal-progress hex it cost (see _rearguard_term's own docstring
    # for the graded-penalty version's exact failure mode). User's own
    # standing rule, given directly: "there's no reason for the AI to
    # leave CV4 at the port ... bringing more ships to the potential
    # battle will help."
    #
    # Here the battleship (front-line reference) is stuck 10 sea-route
    # hexes behind the carrier (destination) -- an extreme, already-large
    # gap, not just the one-hex break the test above covers. Advancing
    # one more hex should still score *better* than retreating one hex
    # toward the battleship, since the flat rearguard penalty doesn't
    # care how far ahead it already is, only whether it's ahead at all.
    board = _sea_board(radius=15)
    config = _config(ai=AiConfig(move_score_goal_weight=1.0, move_score_rearguard_weight=1.0, task_force_max_separation=4))
    battleship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    battleship.movement_remaining = 0  # stuck -- e.g. a brand-new recruit, or tied up by its own concerns
    carrier = _ship(AxialCoord(10, 0), ShipKind.CARRIER, PLAYER_A, 2)  # already well ahead of the stuck battleship
    gs = _game_state(board, [battleship, carrier], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 2}, goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(12, 0)))
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    field = sea_distance_field(gs, force.goal.target)

    forward = score_move(carrier, AxialCoord(11, 0), gs, force, {}, model, field, config.ai)
    backward = score_move(carrier, AxialCoord(9, 0), gs, force, {}, model, field, config.ai)

    assert forward > backward


# -- plan_force_movement_scored ------------------------------------------


def test_round_robin_order_moves_the_carrier_before_the_battleship():
    # Regression test for a real self-play review finding (game78 turn
    # 3): a carrier and battleship were both priority-tied for round-
    # robin purposes, so the tie broke by raw ship id -- which has
    # nothing to do with scouting value. The battleship (id 1, lower)
    # moved first, advancing "blind" into the heart of the enemy fleet,
    # while the carrier (materially wider vision) hadn't moved yet to
    # reveal anything it could have reacted to. Deliberately gives the
    # battleship the lower id here, so the old id-based tiebreak would
    # have put it first -- confirming the fix is about kind, not id.
    board = _sea_board()
    battleship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    carrier = _ship(AxialCoord(1, 0), ShipKind.CARRIER, PLAYER_A, 2)
    gs = _game_state(board, [battleship, carrier])

    assert _round_robin_order([1, 2], gs) == [2, 1]


def test_plan_force_movement_scored_lets_the_carrier_reveal_before_the_battleship_commits():
    # The practical payoff of carrier-before-battleship ordering: since
    # the carrier moves first, whatever its move reveals is already
    # visible to the battleship's own plan, built fresh via the existing
    # replan-on-new-sighting mechanism (see
    # test_plan_force_movement_scored_replans_on_a_new_sighting_mid_execution)
    # -- not the stale, enemy-blind picture from before anyone moved.
    # Battleship again given the lower id.
    board = _sea_board()
    battleship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    carrier = _ship(AxialCoord(1, 0), ShipKind.CARRIER, PLAYER_A, 2)
    enemy = _ship(AxialCoord(5, 0), ShipKind.DESTROYER, PLAYER_B, 3)
    gs = _game_state(board, [battleship, carrier, enemy])
    force = TaskForce(
        id=1, owner=PLAYER_A, member_ids={1, 2}, goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(8, 0))
    )
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    revealed = False
    moved_order: list[int] = []

    def visible_enemies_fn():
        return {3: enemy} if revealed else {}

    def apply_move(ship: Ship, destination: AxialCoord) -> None:
        nonlocal revealed
        moved_order.append(ship.id)
        ship.position = destination
        ship.movement_remaining = 0
        revealed = True  # this move "reveals" the enemy from here on

    list(plan_force_movement_scored(gs, PLAYER_A, force, model, gs.config.ai, visible_enemies_fn, apply_move))

    assert moved_order[0] == 2  # the carrier moved (and revealed) first, despite the higher id


def test_plan_force_movement_scored_moves_every_living_member_exactly_once():
    board = _sea_board()
    config = _config(ai=AiConfig())
    carrier = _ship(AxialCoord(0, 0), ShipKind.CARRIER, PLAYER_A, 1)
    cruiser = _ship(AxialCoord(1, 0), ShipKind.CRUISER, PLAYER_A, 2)
    gs = _game_state(board, [carrier, cruiser], config)
    force = TaskForce(
        id=1, owner=PLAYER_A, member_ids={1, 2}, goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(8, 0))
    )
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    moved: list[int] = []

    def apply_move(ship: Ship, destination: AxialCoord) -> None:
        moved.append(ship.id)
        ship.position = destination
        ship.movement_remaining = 0

    list(plan_force_movement_scored(gs, PLAYER_A, force, model, gs.config.ai, lambda: {}, apply_move))

    assert sorted(moved) == [1, 2]


def test_plan_force_movement_scored_ignores_a_dead_member_id():
    # A force whose member_ids still references a sunk ship (not yet
    # pruned elsewhere) shouldn't crash or loop -- just skipped.
    board = _sea_board()
    config = _config(ai=AiConfig())
    cruiser = _ship(AxialCoord(0, 0), ShipKind.CRUISER, PLAYER_A, 1)
    gs = _game_state(board, [cruiser], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 99}, goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(8, 0)))
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    moved: list[int] = []

    def apply_move(ship: Ship, destination: AxialCoord) -> None:
        moved.append(ship.id)
        ship.position = destination
        ship.movement_remaining = 0

    list(plan_force_movement_scored(gs, PLAYER_A, force, model, gs.config.ai, lambda: {}, apply_move))

    assert moved == [1]


def test_plan_force_movement_scored_keeps_a_fast_cheap_ship_with_the_pack():
    # The real bug this phase's whole redesign fixes (game68, seed 431795,
    # turn 2): a patrol boat -- the fastest kind in the game (movement 6,
    # vs. 4 for a battleship) -- used to win the very first iteration of
    # the old single-phase algorithm and run several hexes ahead of the
    # rest of a slower, mixed-speed force, alone, straight into the enemy.
    # `task_force_max_separation` set explicitly (bare AiConfig() defaults
    # it to None, making cohesion a no-op) to match the real config
    # (configs/dev.json) the bug was actually found under.
    board = _sea_board(radius=15)
    config = _config(ai=AiConfig(task_force_max_separation=4))
    battleship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    patrol_boat = _ship(AxialCoord(1, 0), ShipKind.PATROL_BOAT, PLAYER_A, 2)
    gs = _game_state(board, [battleship, patrol_boat], config)
    force = TaskForce(
        id=1, owner=PLAYER_A, member_ids={1, 2}, goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(14, 0))
    )
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    def apply_move(ship: Ship, destination: AxialCoord) -> None:
        ship.position = destination
        ship.movement_remaining = 0

    list(plan_force_movement_scored(gs, PLAYER_A, force, model, gs.config.ai, lambda: {}, apply_move))

    assert distance(gs.ships[1].position, gs.ships[2].position) <= gs.config.ai.task_force_max_separation


def test_plan_force_movement_scored_breaks_an_unblocked_tie_toward_progress():
    # Regression test for a real self-play review finding (game74): the
    # whole force froze solid for 5+ turns, the carrier never leaving its
    # own port at all (blocking production). Root cause: two *separate*,
    # unrelated flat ties deadlocked each other with no blocking
    # relationship between them at all, so _step_aside (which only ever
    # engages when one ship's move is physically blocked by another)
    # never got a chance to intervene. Reproduced here in its simplest,
    # single-ship form: a cruiser sitting exactly at ac_bonus_radius from
    # a stationary carrier (off to the side, not in its path at all --
    # nothing here is blocked by anything) finds that advancing exactly
    # ties staying, the same real tie `_step_aside`'s own test found
    # (one hex of goal-progress exactly cancelling the carrier-bonus-
    # proximity credit it would leave behind) -- except this time there's
    # no blocker to force the issue, so the ordinary walk's old strict
    # `>` requirement would leave it stuck forever.
    board = _corridor_board()
    config = _config(ai=AiConfig())  # real default weights, not zeroed
    carrier = _ship(AxialCoord(-1, 0), ShipKind.CARRIER, PLAYER_A, 1)
    cruiser = _ship(AxialCoord(1, 0), ShipKind.CRUISER, PLAYER_A, 2)  # exactly ac_bonus_radius (2) from the carrier
    carrier.movement_remaining = 0  # a pure stationary anchor -- nothing to interact with, just sits there
    gs = _game_state(board, [carrier, cruiser], config)
    force = TaskForce(
        id=1, owner=PLAYER_A, member_ids={1, 2}, goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(9, 0))
    )
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    field = sea_distance_field(gs, force.goal.target)
    stay_score = score_move(cruiser, AxialCoord(1, 0), gs, force, {}, model, field, config.ai)
    forward_score = score_move(cruiser, AxialCoord(2, 0), gs, force, {}, model, field, config.ai)
    assert forward_score == stay_score  # confirms the tie is real, at the ships' starting positions

    def apply_move(ship: Ship, destination: AxialCoord) -> None:
        ship.position = destination
        ship.movement_remaining = 0

    list(plan_force_movement_scored(gs, PLAYER_A, force, model, gs.config.ai, lambda: {}, apply_move))

    assert gs.ships[2].position.q > 1  # the cruiser actually advanced despite the tie


def _corridor_board(length: int = 10) -> Board:
    """A sea lane exactly one hex wide -- the only way forward or back is
    straight along it, no diagonal detours available at all."""
    board = Board(width=length + 2, height=3)
    for q in range(-1, length + 1):
        board.tiles[AxialCoord(q, 0)] = Tile(coord=AxialCoord(q, 0), terrain=TerrainType.SEA)
    return board


def test_plan_force_movement_scored_reorders_around_a_blocking_escort():
    # A capital ship's own best next step is occupied by a slower,
    # not-yet-moved escort -- rather than stalling there for the rest of
    # the turn, the escort is forced one step aside (see _step_aside),
    # which should clear the way. A one-hex-wide corridor (rather than
    # open sea) rules out the battleship simply detouring around the
    # destroyer diagonally without ever needing it to move -- the only
    # way past is genuinely through where it's sitting.
    board = _corridor_board()
    config = _config(ai=AiConfig())
    battleship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    destroyer = _ship(AxialCoord(1, 0), ShipKind.DESTROYER, PLAYER_A, 2)  # directly in BB's path to the goal
    gs = _game_state(board, [battleship, destroyer], config)
    force = TaskForce(
        id=1, owner=PLAYER_A, member_ids={1, 2}, goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(9, 0))
    )
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    def apply_move(ship: Ship, destination: AxialCoord) -> None:
        ship.position = destination
        ship.movement_remaining = 0

    list(plan_force_movement_scored(gs, PLAYER_A, force, model, gs.config.ai, lambda: {}, apply_move))

    # The battleship must have actually advanced past destroyer's own
    # starting hex (1, 0) -- if reordering hadn't kicked in, it would have
    # stalled at (0, 0) for the whole turn, since the corridor leaves it
    # no other way forward at all.
    assert gs.ships[1].position.q > 1


def test_plan_force_movement_scored_steps_a_tied_escort_aside_anyway():
    # Regression test for the real self-play deadlock _step_aside fixed
    # (seed 1, configs/dev_scored.json vs itself never reached a winner
    # in 1000 turns -- battle_log and ship counts both went flat around
    # turn 200, capital ships included). Under real, un-zeroed default
    # weights, a destroyer escorting a carrier can find that its own best
    # move exactly *ties* staying put: one hex of goal-progress
    # (move_score_goal_weight) precisely cancels the carrier-bonus-
    # proximity credit (part of _cohesion_term, same weight) it would
    # leave behind by crossing out of CombatConfig.ac_bonus_radius. The
    # old mechanism (resolve(blocker_id) -- the blocker's own full
    # scoring decision) required a *strict* improvement to move at all,
    # so a tied escort blocking a capital ship's only path stalled it
    # forever. _step_aside instead forces the blocker one step regardless
    # of its own score -- this confirms both that the tie is genuine (not
    # a mistaken setup) and that the escort moves anyway.
    board = _corridor_board()
    # Real default weights, not zeroed -- except move_score_rearguard_weight:
    # a destroyer sitting ahead of the force's only battleship is exactly
    # what AiConfig.scored_task_force_movement_enabled's own rearguard fix
    # now actively penalizes (see _rearguard_term), which would otherwise
    # throw off the precise tie this test is specifically about -- a
    # different, unrelated mechanism, isolated out the same way this
    # file's _zeroed_ai_config isolates a single term elsewhere.
    config = _config(ai=AiConfig(move_score_rearguard_weight=0.0))
    carrier = _ship(AxialCoord(-1, 0), ShipKind.CARRIER, PLAYER_A, 1)
    battleship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 2)
    # Exactly ac_bonus_radius (2) from the carrier -- and directly in the
    # battleship's only path forward, the corridor ruling out any detour.
    destroyer = _ship(AxialCoord(1, 0), ShipKind.DESTROYER, PLAYER_A, 3)
    carrier.movement_remaining = 0  # a pure stationary anchor this turn
    gs = _game_state(board, [carrier, battleship, destroyer], config)
    force = TaskForce(
        id=1, owner=PLAYER_A, member_ids={1, 2, 3}, goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(9, 0))
    )
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    field = sea_distance_field(gs, force.goal.target)
    stay_score = score_move(destroyer, AxialCoord(1, 0), gs, force, {}, model, field, config.ai)
    forward_score = score_move(destroyer, AxialCoord(2, 0), gs, force, {}, model, field, config.ai)
    assert forward_score == stay_score  # confirms the tie is real, at the ships' starting positions

    def apply_move(ship: Ship, destination: AxialCoord) -> None:
        ship.position = destination
        ship.movement_remaining = 0

    list(plan_force_movement_scored(gs, PLAYER_A, force, model, gs.config.ai, lambda: {}, apply_move))

    assert gs.ships[3].position.q > 1  # destroyer actually stepped aside despite the tie
    assert gs.ships[2].position.q > 0  # battleship actually got past its own starting hex


def test_plan_force_movement_scored_breaks_a_reordering_cycle_without_hanging():
    # Two ships each want the other's current hex (a manufactured mutual
    # block) -- must not deadlock or hang. _step_aside never recurses (it
    # only ever considers its own strictly-"open" neighbours, never chases
    # a "passthrough" of its own), so this can no longer cycle the way the
    # old resolve(blocker_id)-calls-resolve(blocker_id) version could --
    # kept as a regression/safety check that this genuinely terminates.
    board = _sea_board(radius=6)
    config = _config(ai=AiConfig())
    ship_a = _ship(AxialCoord(0, 0), ShipKind.DESTROYER, PLAYER_A, 1)
    ship_b = _ship(AxialCoord(1, 0), ShipKind.DESTROYER, PLAYER_A, 2)
    gs = _game_state(board, [ship_a, ship_b], config)
    force = TaskForce(
        id=1, owner=PLAYER_A, member_ids={1, 2}, goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(8, 0))
    )
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    moved: list[int] = []

    def apply_move(ship: Ship, destination: AxialCoord) -> None:
        moved.append(ship.id)
        ship.position = destination
        ship.movement_remaining = 0

    # No assertion on the exact outcome -- just that this terminates at
    # all (a real risk with naive recursive reordering) and still resolves
    # every member exactly once.
    list(plan_force_movement_scored(gs, PLAYER_A, force, model, gs.config.ai, lambda: {}, apply_move))

    assert sorted(moved) == [1, 2]


def test_plan_force_movement_scored_replans_on_a_new_sighting_mid_execution():
    # Confirms the mechanism the user's "re-run the evaluation after any
    # CV step" point depends on: a sighting revealed by one ship's real
    # move causes a fresh Phase-1 plan for the ships that haven't moved
    # yet this call, rather than blindly continuing the stale one built
    # before anything executed. `visible_enemies_fn` starts empty and
    # "reveals" an enemy the moment the first ship's real move executes
    # (a stateful thunk stands in for a real newly-revealed sighting).
    board = _sea_board()
    config = _config(ai=AiConfig())
    ship_a = _ship(AxialCoord(0, 0), ShipKind.CRUISER, PLAYER_A, 1)
    ship_b = _ship(AxialCoord(1, 0), ShipKind.CRUISER, PLAYER_A, 2)
    enemy = _ship(AxialCoord(5, 0), ShipKind.DESTROYER, PLAYER_B, 3)
    gs = _game_state(board, [ship_a, ship_b], config)
    force = TaskForce(
        id=1, owner=PLAYER_A, member_ids={1, 2}, goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(8, 0))
    )
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    revealed = False
    plan_calls = 0

    def visible_enemies_fn():
        return {3: enemy} if revealed else {}

    def apply_move(ship: Ship, destination: AxialCoord) -> None:
        nonlocal revealed
        ship.position = destination
        ship.movement_remaining = 0
        revealed = True  # this move "reveals" the enemy from here on

    import tla.ai.move_scoring as move_scoring_module

    original_plan_moves = move_scoring_module._plan_moves

    def counting_plan_moves(*args, **kwargs):
        nonlocal plan_calls
        plan_calls += 1
        return original_plan_moves(*args, **kwargs)

    move_scoring_module._plan_moves = counting_plan_moves
    try:
        list(plan_force_movement_scored(gs, PLAYER_A, force, model, gs.config.ai, visible_enemies_fn, apply_move))
    finally:
        move_scoring_module._plan_moves = original_plan_moves

    assert plan_calls >= 2  # the reveal after ship_a's move forced a fresh plan for ship_b


def test_plan_force_movement_scored_refolds_the_revealing_ship_itself():
    # Regression test for a real self-play review finding (game70, CV8,
    # turn 2): a carrier stepped forward just far enough to spot an enemy
    # for the first time, then sat there exposed with 3 movement unused
    # for the rest of the turn, with no mechanism to even consider backing
    # off -- because the above test's mechanism only ever replans the
    # *other*, not-yet-moved members of the force. The ship whose own move
    # did the revealing was already finalized (discarded from `unresolved`
    # before `apply_move` ran) and never got folded back in, even with
    # movement left. Single-member force: `apply_move` leaves real
    # movement_remaining behind on the first call (unlike the test above,
    # which zeroes it out to isolate the *other*-member mechanism) and
    # "reveals" an enemy from then on, same thunk pattern as above.
    board = _sea_board()
    config = _config(ai=AiConfig())
    ship_a = _ship(AxialCoord(0, 0), ShipKind.CRUISER, PLAYER_A, 1)
    enemy = _ship(AxialCoord(5, 0), ShipKind.DESTROYER, PLAYER_B, 2)
    gs = _game_state(board, [ship_a], config)
    force = TaskForce(
        id=1, owner=PLAYER_A, member_ids={1}, goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(8, 0))
    )
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    revealed = False
    moves_applied: list[int] = []

    def visible_enemies_fn():
        return {2: enemy} if revealed else {}

    def apply_move(ship: Ship, destination: AxialCoord) -> None:
        nonlocal revealed
        moves_applied.append(ship.id)
        ship.position = destination
        if not revealed:
            ship.movement_remaining -= 1  # real movement left over, same as any ordinary step
        revealed = True  # this move "reveals" the enemy from here on

    list(plan_force_movement_scored(gs, PLAYER_A, force, model, gs.config.ai, visible_enemies_fn, apply_move))

    # Ship 1 must have been handed a second, fresh decision after its own
    # move revealed the enemy -- not just finalized for the rest of the
    # turn with movement still unspent.
    assert moves_applied.count(1) >= 2


# -- score_move: fog proximity term -----------------------------------------


def _fow_config(radius: int) -> FowConfig:
    return FowConfig(enabled=True, ship_visibility_radius=radius, port_and_carrier_visibility_radius=radius)


def test_nearest_unseen_distance_matches_the_vision_boundary():
    # A single ship's vision is exactly hexes_in_range(ship.position, R) --
    # by the hex triangle inequality, every hex within (R - D) of a
    # destination D hexes from the ship is guaranteed inside that disk
    # (so never the answer), while the hex exactly (R - D + 1) steps
    # further out along the same ray sits exactly one step past the
    # boundary -- not a coincidence, the exact geometry this function
    # relies on.
    board = _sea_board(radius=15)
    config = Config(fow=_fow_config(radius=5), fleet=FleetConfig(counts={}))
    ship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    gs = _game_state(board, [ship], config)

    assert _nearest_unseen_distance(gs, PLAYER_A, AxialCoord(4, 0), max_radius=4) == 2
    assert _nearest_unseen_distance(gs, PLAYER_A, AxialCoord(3, 0), max_radius=4) == 3
    assert _nearest_unseen_distance(gs, PLAYER_A, AxialCoord(2, 0), max_radius=4) == 4
    # Fully inside vision with room to spare -- nothing within max_radius
    # is unseen at all.
    assert _nearest_unseen_distance(gs, PLAYER_A, AxialCoord(0, 0), max_radius=4) is None


def test_fog_proximity_term_is_zero_with_fow_disabled():
    board = _sea_board(radius=10)
    config = _config(ai=_zeroed_ai_config(move_score_fog_proximity_weight=1.0))
    ship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    gs = _game_state(board, [ship], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    score = score_move(ship, AxialCoord(4, 0), gs, force, {}, model, None, config.ai)

    assert score == 0.0


def test_fog_proximity_term_is_zero_when_nothing_is_unresolved():
    board = _sea_board(radius=10)
    config = Config(
        fow=_fow_config(radius=5),
        fleet=FleetConfig(counts={}),  # nothing left unaccounted for
        ai=_zeroed_ai_config(move_score_fog_proximity_weight=1.0),
    )
    ship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    gs = _game_state(board, [ship], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    score = score_move(ship, AxialCoord(4, 0), gs, force, {}, model, None, config.ai)

    assert score == 0.0


def test_fog_proximity_term_penalizes_proximity_to_unseen_territory():
    board = _sea_board(radius=10)
    config = Config(
        fow=_fow_config(radius=5),
        fleet=FleetConfig(counts={ShipKind.CRUISER: 2}),
        ai=_zeroed_ai_config(move_score_fog_proximity_weight=1.0),
    )
    ship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    gs = _game_state(board, [ship], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    near_fog_edge = score_move(ship, AxialCoord(4, 0), gs, force, {}, model, None, config.ai)  # nearest unseen: 2
    well_inside_vision = score_move(ship, AxialCoord(0, 0), gs, force, {}, model, None, config.ai)  # nothing unseen nearby

    assert near_fog_edge < 0.0
    assert well_inside_vision == 0.0


def test_fog_proximity_term_exempts_the_carrier():
    # A carrier can resolve its own uncertainty before fully committing
    # (port_and_carrier_visibility_radius) and still has movement left to
    # retreat -- unlike a ship that would genuinely wander in blind, so
    # this term shouldn't discourage it from approaching unseen territory
    # at all. Same setup as the penalizing test above, but a carrier
    # ends up at the exact same "nearest unseen: 2" hex.
    board = _sea_board(radius=10)
    config = Config(
        fow=_fow_config(radius=5),
        fleet=FleetConfig(counts={ShipKind.CRUISER: 2}),
        ai=_zeroed_ai_config(move_score_fog_proximity_weight=1.0),
    )
    carrier = _ship(AxialCoord(0, 0), ShipKind.CARRIER, PLAYER_A, 1)
    gs = _game_state(board, [carrier], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    score = score_move(carrier, AxialCoord(4, 0), gs, force, {}, model, None, config.ai)

    assert score == 0.0


def test_fog_proximity_term_discounts_for_local_backup():
    # User's own design: "having potential enemies is a lot less scary
    # if your friends are there to back you up... a solitary ship is
    # better off not wandering into danger." A second battleship right
    # at the candidate destination must discount the penalty versus the
    # same ship moving there alone. ship_visibility_radius deliberately
    # much smaller than port_and_carrier_visibility_radius here -- a
    # non-carrier ship's own ordinary vision shouldn't already cover the
    # whole fog check radius, or there's nothing left near the
    # destination to ever read as unseen in the first place.
    board = _sea_board(radius=10)
    config = Config(
        fow=FowConfig(enabled=True, ship_visibility_radius=1, port_and_carrier_visibility_radius=1),
        fleet=FleetConfig(counts={ShipKind.BATTLESHIP: 2}),
        ai=_zeroed_ai_config(move_score_fog_proximity_weight=1.0),
    )
    ship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    backup = _ship(AxialCoord(4, 0), ShipKind.BATTLESHIP, PLAYER_A, 2)

    gs_alone = _game_state(board, [ship], config)
    alone = score_move(
        ship, AxialCoord(4, 0), gs_alone, TaskForce(id=1, owner=PLAYER_A, member_ids={1}),
        {}, EnemyModel(gs_alone, PLAYER_A, PLAYER_B), None, config.ai,
    )

    gs_backed = _game_state(board, [ship, backup], config)
    backed = score_move(
        ship, AxialCoord(4, 0), gs_backed, TaskForce(id=1, owner=PLAYER_A, member_ids={1, 2}),
        {}, EnemyModel(gs_backed, PLAYER_A, PLAYER_B), None, config.ai,
    )

    assert alone < backed < 0.0


def test_fog_proximity_term_scales_with_overall_force_balance():
    # User's own design: "if the AI is ahead in ships it can be more
    # aggressive, if behind, more conservative." Extra teammates far
    # from the destination (well outside task_force_threat_radius, so
    # they don't change the *local* backup discount above) must still
    # discount the term further, purely by shifting the force's overall
    # balance against the whole believed enemy fleet.
    board = _sea_board(radius=20)
    config = Config(
        fow=FowConfig(enabled=True, ship_visibility_radius=1, port_and_carrier_visibility_radius=1),
        fleet=FleetConfig(counts={ShipKind.BATTLESHIP: 2}),
        ai=_zeroed_ai_config(move_score_fog_proximity_weight=1.0),
    )
    ship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    backup = _ship(AxialCoord(4, 0), ShipKind.BATTLESHIP, PLAYER_A, 2)
    far_teammates = [
        _ship(AxialCoord(-15, 0), ShipKind.BATTLESHIP, PLAYER_A, 100 + i) for i in range(5)
    ]

    gs_behind = _game_state(board, [ship, backup], config)
    behind = score_move(
        ship, AxialCoord(4, 0), gs_behind, TaskForce(id=1, owner=PLAYER_A, member_ids={1, 2}),
        {}, EnemyModel(gs_behind, PLAYER_A, PLAYER_B), None, config.ai,
    )

    gs_ahead = _game_state(board, [ship, backup, *far_teammates], config)
    force_ahead = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 2, *(s.id for s in far_teammates)})
    ahead = score_move(
        ship, AxialCoord(4, 0), gs_ahead, force_ahead,
        {}, EnemyModel(gs_ahead, PLAYER_A, PLAYER_B), None, config.ai,
    )

    assert behind < ahead < 0.0


def test_fog_proximity_term_grows_with_more_unresolved_ships():
    # Both scenarios must still genuinely outmatch the lone acting ship
    # (see test_fog_proximity_term_discounts_for_local_backup below) --
    # a weak-enough unresolved pool now reads as no real worst-case
    # threat at all and zeroes the term outright, by design.
    board = _sea_board(radius=10)
    ship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})

    config_light = Config(
        fow=_fow_config(radius=5),
        fleet=FleetConfig(counts={ShipKind.BATTLESHIP: 2}),
        ai=_zeroed_ai_config(move_score_fog_proximity_weight=1.0),
    )
    gs_light = _game_state(board, [ship], config_light)
    light = score_move(ship, AxialCoord(4, 0), gs_light, force, {}, EnemyModel(gs_light, PLAYER_A, PLAYER_B), None, config_light.ai)

    config_heavy = Config(
        fow=_fow_config(radius=5),
        fleet=FleetConfig(counts={ShipKind.BATTLESHIP: 5, ShipKind.CRUISER: 5}),
        ai=_zeroed_ai_config(move_score_fog_proximity_weight=1.0),
    )
    gs_heavy = _game_state(board, [ship], config_heavy)
    heavy = score_move(ship, AxialCoord(4, 0), gs_heavy, force, {}, EnemyModel(gs_heavy, PLAYER_A, PLAYER_B), None, config_heavy.ai)

    assert heavy < light < 0.0


def test_fog_proximity_term_tiers_down_with_distance_from_the_fog_edge():
    board = _sea_board(radius=10)
    config = Config(
        fow=_fow_config(radius=5),
        fleet=FleetConfig(counts={ShipKind.CRUISER: 2}),
        ai=_zeroed_ai_config(move_score_fog_proximity_weight=1.0),
    )
    ship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    gs = _game_state(board, [ship], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    closest = score_move(ship, AxialCoord(4, 0), gs, force, {}, model, None, config.ai)  # nearest unseen: 2
    middle = score_move(ship, AxialCoord(3, 0), gs, force, {}, model, None, config.ai)  # nearest unseen: 3
    farthest = score_move(ship, AxialCoord(2, 0), gs, force, {}, model, None, config.ai)  # nearest unseen: 4

    assert closest < middle < farthest < 0.0


# -- _plan_moves: carrier hop-by-hop retreat ---------------------------------


def test_plan_moves_retreats_a_carrier_that_hops_into_newly_revealed_danger():
    # Real example (game86): a carrier committed its whole multi-hex move
    # in one plan built against a single stale visible_enemies/model
    # snapshot from before any of its own hops, then was sunk the very
    # next turn by a battleship/cruiser pair that snapshot had no way to
    # see coming. Here, an enemy battleship sits just outside the
    # carrier's starting vision (port_and_carrier_visibility_radius=2,
    # distance 3) but within it from the carrier's first planned hop
    # (distance 2) -- and within the enemy's own next-turn reach of that
    # hop. The carrier must retreat back to its start rather than
    # continuing toward a goal far beyond the danger.
    board = _sea_board(radius=15)
    config = Config(
        fow=FowConfig(enabled=True, ship_visibility_radius=1, port_and_carrier_visibility_radius=2),
        fleet=FleetConfig(counts={}),
        ai=_zeroed_ai_config(move_score_goal_weight=1.0),
    )
    carrier = _ship(AxialCoord(0, 0), ShipKind.CARRIER, PLAYER_A, 1)
    enemy = _ship(AxialCoord(3, 0), ShipKind.BATTLESHIP, PLAYER_B, 2)
    gs = _game_state(board, [carrier, enemy], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)
    goal_field = sea_distance_field(gs, AxialCoord(12, 0))  # reachable within the radius-15 board

    plan, _ = _plan_moves(gs, force, {1}, model, config.ai, {}, goal_field)

    # Took exactly one hop forward, saw the enemy from there, retreated
    # exactly one hop back -- not all the way to (0, 0) (that would mean
    # it never advanced at all), and nowhere near the enemy's own reach.
    assert plan[1] == AxialCoord(0, 0)
    # Real positions must be restored afterward -- _plan_moves only ever
    # plans, never actually moves anyone (see its own docstring).
    assert carrier.position == AxialCoord(0, 0)


# -- plan_force_movement_scored: base_hex staging ---------------------------


def test_plan_force_movement_scored_heads_to_base_hex_before_the_real_goal():
    # User's own design: a force heads for its own staging point first,
    # with room to actually assemble, rather than departing straight
    # from a cramped home port toward its real, far-off objective.
    board = _sea_board(radius=15)
    config = _config(ai=AiConfig())
    ship = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    gs = _game_state(board, [ship], config)
    force = TaskForce(
        id=1, owner=PLAYER_A, member_ids={1},
        goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(10, 0)), base_hex=AxialCoord(3, 0),
    )
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    def apply_move(s: Ship, dest: AxialCoord) -> None:
        s.position = dest
        s.movement_remaining -= 1

    list(plan_force_movement_scored(gs, PLAYER_A, force, model, gs.config.ai, lambda: {}, apply_move))

    # 4 movement available, base_hex only 3 away, the real goal 10 away --
    # stops right at base_hex rather than continuing on toward the goal
    # with its last point (continuing past would only increase distance
    # to the hex it's actually being scored against this turn).
    assert ship.position == AxialCoord(3, 0)


def test_plan_force_movement_scored_pursues_the_real_goal_once_base_hex_is_reached():
    board = _sea_board(radius=15)
    config = _config(ai=AiConfig())
    ship = _ship(AxialCoord(1, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    gs = _game_state(board, [ship], config)
    force = TaskForce(
        id=1, owner=PLAYER_A, member_ids={1},
        goal=TaskForceGoal(GoalKind.CAPTURE_PORT, AxialCoord(10, 0)), base_hex=AxialCoord(0, 0),
    )
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    def apply_move(s: Ship, dest: AxialCoord) -> None:
        s.position = dest
        s.movement_remaining -= 1

    list(plan_force_movement_scored(gs, PLAYER_A, force, model, gs.config.ai, lambda: {}, apply_move))

    # Already within _BASE_HEX_ARRIVAL_RADIUS of base_hex -- advances
    # toward the real goal instead, using its full movement budget.
    assert ship.position == AxialCoord(5, 0)


# -- carrier assist reserve (_assist_attacks_with_reserved_carriers) --------


def test_single_reserved_carrier_assist_flips_a_declined_tie_into_a_secured_kill():
    # Attacker and defender are both battleships -- a plain tie
    # (3 rounds to kill either way), not worth taking since neither
    # outcosts the other. One carrier's +1 bonus damage drops the
    # attacker's own rounds-to-kill-them to 2, a clean win.
    board = _sea_board(radius=10)
    attacker = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    defender = _ship(AxialCoord(1, 0), ShipKind.BATTLESHIP, PLAYER_B, 2, hp=9)
    carrier = _ship(AxialCoord(4, 0), ShipKind.CARRIER, PLAYER_A, 3)
    config = _config(ai=AiConfig(carrier_assist_reserve_hexes=2))
    gs = _game_state(board, [attacker, defender, carrier], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 3})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    plan, _ = _plan_moves(gs, force, {1, 3}, model, config.ai, {2: defender}, None)

    assert plan[1] == AxialCoord(1, 0)  # attacker still goes in for the kill
    assert distance(plan[3], defender.position) <= config.combat.ac_bonus_radius
    assert plan[3] != carrier.position  # actually spent its reserve to get there


def test_reserved_carrier_assist_is_declined_when_it_would_not_secure_the_kill():
    # Same shape, but the defender has enough hp that even a single
    # carrier's +1 bonus still leaves it a tie -- not worth exposing the
    # carrier for, so it should stay exactly where it started.
    board = _sea_board(radius=10)
    attacker = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    defender = _ship(AxialCoord(1, 0), ShipKind.BATTLESHIP, PLAYER_B, 2, hp=11)
    carrier = _ship(AxialCoord(4, 0), ShipKind.CARRIER, PLAYER_A, 3)
    config = _config(ai=AiConfig(carrier_assist_reserve_hexes=2))
    gs = _game_state(board, [attacker, defender, carrier], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 3})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    plan, _ = _plan_moves(gs, force, {1, 3}, model, config.ai, {2: defender}, None)

    assert plan[3] == carrier.position  # declined -- not worth the exposure


def test_two_reserved_carriers_stack_to_secure_a_kill_neither_alone_would():
    # The user's own example: one carrier's assist alone (dpr 5, 11 hp ->
    # still 3 rounds, a tie) isn't enough, but a second one stacked on
    # top (dpr 6 -> 2 rounds) is.
    board = _sea_board(radius=10)
    attacker = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    defender = _ship(AxialCoord(1, 0), ShipKind.BATTLESHIP, PLAYER_B, 2, hp=11)
    carrier_a = _ship(AxialCoord(4, 0), ShipKind.CARRIER, PLAYER_A, 3)
    carrier_b = _ship(AxialCoord(0, 4), ShipKind.CARRIER, PLAYER_A, 5)
    config = _config(ai=AiConfig(carrier_assist_reserve_hexes=2))
    gs = _game_state(board, [attacker, defender, carrier_a, carrier_b], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 3, 5})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    plan, _ = _plan_moves(gs, force, {1, 3, 5}, model, config.ai, {2: defender}, None)

    assert distance(plan[3], defender.position) <= config.combat.ac_bonus_radius
    assert distance(plan[5], defender.position) <= config.combat.ac_bonus_radius


def test_reserved_carrier_assist_never_walks_into_a_newly_visible_threat():
    # The same assist opportunity as the single-carrier test, but the
    # only hex that would put the carrier in ac_bonus_radius is itself
    # reachable next turn by a dangerous visible enemy -- _carrier_newly_
    # threatened must veto it, same as any other carrier hop in this
    # module, leaving the carrier right where it started.
    board = _sea_board(radius=10)
    attacker = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    defender = _ship(AxialCoord(1, 0), ShipKind.BATTLESHIP, PLAYER_B, 2, hp=9)
    carrier = _ship(AxialCoord(4, 0), ShipKind.CARRIER, PLAYER_A, 3)
    threat = _ship(AxialCoord(2, 1), ShipKind.CRUISER, PLAYER_B, 4)
    config = _config(ai=AiConfig(carrier_assist_reserve_hexes=2))
    gs = _game_state(board, [attacker, defender, carrier, threat], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 3})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    plan, _ = _plan_moves(gs, force, {1, 3}, model, config.ai, {2: defender, 4: threat}, None)

    assert plan[3] == carrier.position


def test_carrier_assist_reserve_disabled_by_default_zero_is_a_pure_no_op():
    board = _sea_board(radius=10)
    attacker = _ship(AxialCoord(0, 0), ShipKind.BATTLESHIP, PLAYER_A, 1)
    defender = _ship(AxialCoord(1, 0), ShipKind.BATTLESHIP, PLAYER_B, 2, hp=9)
    carrier = _ship(AxialCoord(4, 0), ShipKind.CARRIER, PLAYER_A, 3)
    config = _config(ai=AiConfig(carrier_assist_reserve_hexes=0))
    gs = _game_state(board, [attacker, defender, carrier], config)
    force = TaskForce(id=1, owner=PLAYER_A, member_ids={1, 3})
    model = EnemyModel(gs, PLAYER_A, PLAYER_B)

    plan, _ = _plan_moves(gs, force, {1, 3}, model, config.ai, {2: defender}, None)

    assert plan[3] == carrier.position
