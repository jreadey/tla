"""Phase 2: board + starting fleets rendered. Camera pans; hex size is fixed."""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import arcade

from tla.ai.policy import NaivePolicy
from tla.battle import RoundResult, apply_battle_outcome, resolve_round
from tla.fow import is_hidden, visible_hexes_for
from tla.game_state import BattleLogEntry, GameState, TurnPhase
from tla.hexgrid import AxialCoord, axial_to_pixel, pixel_to_axial
from tla.movement import (
    begin_engagement,
    move_ship_along_path,
    reachable_hexes,
    toggle_submarine_state,
    validate_path,
)
from tla.production import (
    PortStatus,
    auto_choose_production,
    choose_production,
    eligible_ports_for_choice,
    port_status,
)
from tla.replay import ReplayWriter
from tla.supabase_sink import SupabaseSink
from tla.rendering.hex_render import (
    PATH_HIGHLIGHT_COLOR,
    PATH_LINE_COLOR,
    PLAYER_COLORS,
    RANGE_PREVIEW_COLOR,
    board_pixel_bounds,
    draw_board,
    draw_explosion,
    draw_hex_highlight,
    draw_ships,
    draw_sunk_crossbar,
)
from tla.rendering.replay_view import ReplayView
from tla.rendering.ship_glyphs import draw_ship_glyph
from tla.rendering.sound import play as play_sound
from tla.ship import Ship, ShipKind
from tla.tile import PLAYER_A, PLAYER_B, PlayerId, TerrainType, Tile
from tla.turn_manager import TurnManager

PORT_PANEL_BG_COLOR = (25, 25, 25, 235)
PORT_PANEL_ICON_BOX = 84.0
PORT_PANEL_ICON_HEX_SIZE = 32.0
PORT_PANEL_MARGIN = 14.0
PORT_PANEL_ICON_ROW_HEIGHT = 92.0
PORT_PANEL_HEADER_HEIGHT = 44.0
# The panel is always exactly one glyph wide (a port's current dry-dock
# contents -- see tla.production.port_status -- is shown read-only here;
# choosing happens separately, via the end-of-movement picker below, not
# by clicking this panel) -- this just keeps the title from feeling
# cramped. Works for *any* port, friendly or enemy -- "each port has a
# spy that can report back."
PORT_PANEL_MIN_WIDTH = 230.0

# The end-of-movement "choose what to build" picker (see
# _end_movement_phase/_advance_production_prompt) -- one slot per
# ShipKind plus a trailing Skip slot, in a row across the bottom of the
# screen. Deliberately separate sizing from PORT_PANEL_* above: that
# panel is a single large glyph, this is several small ones side by side.
PRODUCTION_PICKER_KINDS: list[ShipKind] = [
    ShipKind.BATTLESHIP,
    ShipKind.CARRIER,
    ShipKind.CRUISER,
    ShipKind.DESTROYER,
    ShipKind.SUBMARINE,
    ShipKind.PATROL_BOAT,
]
PRODUCTION_PICKER_BG_COLOR = (25, 25, 25, 235)
PRODUCTION_PICKER_SLOT_BOX = 72.0
PRODUCTION_PICKER_ICON_HEX_SIZE = 20.0
PRODUCTION_PICKER_MARGIN = 14.0
PRODUCTION_PICKER_ROW_HEIGHT = 80.0
PRODUCTION_PICKER_HEADER_HEIGHT = 44.0

# Scoreboard (ship count / lost / total HP, both sides) -- see
# _draw_scoreboard/_scoreboard_geometry. Full ground truth for both
# players, same as tla.rendering.replay_view's own combat tally: neither
# of these is actually fog-of-war-hidden information in this game (see
# tla.ai.enemy_model's own module docstring -- kind/count/alive-or-sunk
# are deterministic public information by design, and every battle is
# strictly between the two players, so neither side ever loses a ship or
# takes/deals damage without directly witnessing it; only *position* is
# ever genuinely hidden).
SCOREBOARD_BG_COLOR = (25, 25, 25, 235)
SCOREBOARD_HEADER_BG_COLOR = (45, 45, 45, 235)
SCOREBOARD_WIDTH = 230.0
SCOREBOARD_HEADER_HEIGHT = 26.0
SCOREBOARD_LINE_HEIGHT = 20.0
SCOREBOARD_PADDING = 10.0
SCOREBOARD_MARGIN = 14.0
# Two-column layout: this much of the width is the row-label column
# ("Ships"/"Lost"/"HP"/"Details"); the rest splits evenly between Player
# A's and Player B's own value columns. 1 (header strip) + 1 (column-
# header row, "Player A"/"Player B") + 3 (one per stat) + 1 (Details
# buttons) rows total.
SCOREBOARD_LABEL_COL_WIDTH = 55.0
# 1 (the "Player A"/"Player B" column-header row) + 3 (one per stat) +
# 1 (the Details row -- see _scoreboard_details_button_rect).
SCOREBOARD_ROWS = 5
# "Details" row button -- opens ship_details_open for that column's
# player (see _point_in_scoreboard_details_button/_draw_scoreboard).
SCOREBOARD_DETAILS_BUTTON_WIDTH = 64.0
SCOREBOARD_DETAILS_BUTTON_HEIGHT = 18.0
SCOREBOARD_DETAILS_BUTTON_BG_COLOR = (60, 60, 60, 235)
SCOREBOARD_DETAILS_BUTTON_HOVER_BG_COLOR = (85, 85, 85, 235)
# The surrender ("white flag") icon lives in the header strip itself now
# (see _draw_scoreboard_flag/_scoreboard_flag_rect), next to the title --
# not a dedicated row of its own, so collapsing the panel down to just
# the header still leaves it reachable.
SCOREBOARD_FLAG_SIZE = 16.0
SCOREBOARD_FLAG_COLOR = (235, 235, 235)
SCOREBOARD_FLAG_POLE_COLOR = (150, 150, 150)
SCOREBOARD_FLAG_HOVER_BG_COLOR = (70, 70, 70, 220)
# Fixed offset past the title text rather than measuring it -- "Scoreboard"
# is a constant string, and there's slack either side regardless.
SCOREBOARD_FLAG_LEFT_OFFSET = 135.0
SCOREBOARD_TOGGLE_SIZE = 16.0

# Ship-details modal (see ship_details_open/_draw_ship_details_overlay)
# -- a scrollable per-player list of every live ship's callsign and
# current/undamaged HP ("BB1 8/12"), opened from the scoreboard's own
# "Details" row (see _scoreboard_details_button_rect). Scroll position is
# tracked in whole rows, not pixels, so there's never a partially-clipped
# row to worry about drawing.
SHIP_DETAILS_PANEL_WIDTH = 360.0
SHIP_DETAILS_PANEL_PADDING = 20.0
SHIP_DETAILS_TITLE_AREA_HEIGHT = 40.0
SHIP_DETAILS_FOOTER_AREA_HEIGHT = 30.0
SHIP_DETAILS_ROW_HEIGHT = 22.0
SHIP_DETAILS_VISIBLE_ROWS = 16
SHIP_DETAILS_ROWS_PER_SCROLL_NOTCH = 3
SHIP_DETAILS_BG_COLOR = (18, 18, 18, 250)
SHIP_DETAILS_BORDER_COLOR = (200, 170, 60)
SHIP_DETAILS_TITLE_COLOR = arcade.color.WHITE
SHIP_DETAILS_TEXT_COLOR = (220, 220, 220)
SHIP_DETAILS_FOOTER_COLOR = (150, 150, 150)


@dataclass
class ActiveBattle:
    """A battle awaiting the human attacker's stay/retreat decision after
    the round that just happened -- driven by key presses (Enter/Escape)
    rather than a synchronous decision_fn, since the player needs to see
    each round's outcome before choosing."""

    attacker: Ship
    defender: Ship
    rounds: list[RoundResult] = field(default_factory=list)


@dataclass
class Toast:
    """A brief, non-blocking notification (a ship spotted, first coming
    under attack, or a port changing hands -- see `_update_spotted_ships`/
    `_advance_ai_turn`/`_toast_port_captures`) -- unlike the sunk/battle/
    turn-report overlays, this never pauses input; it just fades on its
    own after TOAST_SECONDS. `segments` is colored text -- see
    `_draw_text_line` -- rather than a plain string, so a ship callsign
    ("BB17") can be colored by side while the rest of the message stays
    plain white."""

    segments: list[tuple[str, tuple]]
    remaining: float = 0.0


@dataclass
class SunkMark:
    """One hex's crossbar (see `_draw_sunk_crossbars`) -- who sank there
    (`owners`, for `_sunk_crossbar_color`) and how visible it still is.
    `opacity` starts at 1.0 the turn it's created and fades by
    `SUNK_MARK_FADE_PER_TURN` each subsequent turn boundary (see
    `_dismiss_turn_report`) until it's removed entirely, rather than
    staying at full visibility for one turn and then vanishing outright
    -- user's own request, since a still-solid crossbar can make it hard
    to tell what ship (if any) is actually sitting on that hex now."""

    owners: set[PlayerId]
    opacity: float = 1.0


@dataclass
class Explosion:
    """A brief, jagged burst drawn on the hex a ship just sank at (see
    `_spawn_explosion`/`_draw_explosions`) -- purely so a sinking is easy
    to spot, especially during a paced AI turn you're only half watching.
    Expires on its own after `EXPLOSION_SECONDS`, fading out as it goes
    (see `_update_explosions`); while any explosion is still playing,
    `_advance_ai_turn` stays paused, same reasoning as (and on top of,
    outlasting it if dismissed early) the click-to-dismiss `sunk_message`
    pause. `radii` is a jagged polygon's per-vertex radius, as a fraction
    of `hex_size` -- generated once at creation (see `_spawn_explosion`)
    so the shape doesn't reroll every frame."""

    coord: AxialCoord
    radii: tuple[float, ...]
    remaining: float = 0.0


# Screen pixels/second for keyboard panning (divided by zoom so it always
# feels like the same on-screen speed, not the same world-space speed).
PAN_SPEED = 600.0

_PAN_KEYS = {
    arcade.key.LEFT: (-1, 0),
    arcade.key.A: (-1, 0),
    arcade.key.RIGHT: (1, 0),
    arcade.key.D: (1, 0),
    arcade.key.UP: (0, 1),
    arcade.key.W: (0, 1),
    arcade.key.DOWN: (0, -1),
    arcade.key.S: (0, -1),
}

# zoom > 1 magnifies (zoomed in); zoom < 1 shrinks (zoomed out).
ZOOM_STEP = 1.1
MIN_ZOOM = 0.4
MAX_ZOOM = 3.0

# Experiment (user's own call, playtesting in progress -- easy to flip
# back), matching web/js/game.js's own SCALE_TO_WINDOW flag for parity
# between the two builds: whether a resize/orientation change re-fits
# the camera to exactly show the whole map (True), or leaves the current
# pan/zoom alone and only ever grows zoom to keep covering a bigger
# window the way a plain resize always used to (False). Manual zoom
# (wheel, +/-/0) and left-drag-pan (see _start_drag's own "nothing
# grabbable here" fallback) are independent of this flag either way --
# both are already floored at the current fit zoom (see _fit_zoom), so
# they compose correctly without this flag needing to know about them.
SCALE_TO_WINDOW = True

TOOLTIP_BG_COLOR = (25, 25, 25, 230)
TOOLTIP_TEXT_COLOR = arcade.color.WHITE
TOOLTIP_PADDING = 10
TOOLTIP_LINE_HEIGHT = 18
TOOLTIP_WIDTH = 170
TOOLTIP_OFFSET = 16
# Initial size of the reusable arcade.Text pool (_draw_tooltip grows it
# on demand if a tooltip ever needs more lines than this -- training
# mode's wrapped explanation lines vary with ship stats/wording, so
# there's no safe fixed cap to count up front). Covers the common case:
# Title, Movement, HP, Damage, and one of (ASW | Surfaced/Submerged).
TOOLTIP_MAX_LINES = 5
# Training mode only (config.training.enabled) -- a wider tooltip box so
# the extra plain-language explanation (see _training_ship_explanation/
# _training_terrain_explanation) has room to wrap into a few short lines
# instead of one very long one. No cheap way to measure arcade.Text width
# before it's actually laid out, so wrapping uses a per-character
# estimate instead (see TOOLTIP_CHAR_WIDTH_ESTIMATE just below).
TRAINING_TOOLTIP_WIDTH = 260
TOOLTIP_CHAR_WIDTH_ESTIMATE = 7.0
# Neutral (nobody's hex) tooltip bar color for a hovered land/sea tile --
# see _draw_terrain_tooltip.
TERRAIN_TOOLTIP_BAR_COLOR = (150, 150, 150)

SUNK_BG_COLOR = (40, 10, 10, 235)
SUNK_BORDER_COLOR = (220, 60, 60)
SUNK_TEXT_COLOR = arcade.color.WHITE

GAME_OVER_BG_COLOR = (10, 10, 10, 245)

SUB_CONTACT_BG_COLOR = (40, 32, 5, 235)
SUB_CONTACT_BORDER_COLOR = (230, 180, 40)
SUB_CONTACT_TEXT_COLOR = arcade.color.WHITE

ATTACK_HIGHLIGHT_COLOR = (255, 40, 40, 130)
ATTACK_BG_COLOR = (40, 10, 10, 235)
ATTACK_BORDER_COLOR = (220, 60, 60)
ATTACK_TEXT_COLOR = arcade.color.WHITE

SURRENDER_BG_COLOR = (40, 30, 5, 235)
SURRENDER_BORDER_COLOR = (230, 170, 40)
SURRENDER_TEXT_COLOR = arcade.color.WHITE

# Training mode's expanded notifications (see pending_training_messages/
# _draw_training_message_overlay) -- same gold "toast" palette as the
# plain, non-blocking Toast this replaces in training mode, since it's
# the same underlying event, just promoted to a modal the player has to
# read and dismiss. Up to 3 wrapped lines (see _wrap_tooltip_text) plus a
# trailing "(press any key)" footer line.
TRAINING_MESSAGE_BOX_WIDTH = 600
TRAINING_MESSAGE_PADDING = 18
TRAINING_MESSAGE_LINE_HEIGHT = 24
TRAINING_MESSAGE_MAX_LINES = 4

# Turn timer (see TimerConfig.seconds/turn_timer_remaining/_draw_turn_
# timer) -- a clock face whose hand sweeps clockwise from 12 o'clock
# (straight up) back around to 12 as time runs out, with a matching pie
# wedge marking how much has been swept. Normal color until
# TURN_TIMER_WARNING_SECONDS are left, then a warning color, then an
# urgent one right at the very end, so the display itself (not just the
# hand position) makes it obvious time is about to run out. Centered
# below the HUD instructions line (not on top of it -- see _draw_hud)
# so it never overlaps that text.
TURN_TIMER_NORMAL_COLOR = arcade.color.WHITE
TURN_TIMER_WARNING_COLOR = (230, 170, 40)
TURN_TIMER_URGENT_COLOR = (220, 60, 60)
TURN_TIMER_WARNING_SECONDS = 10.0
TURN_TIMER_URGENT_SECONDS = 5.0
TURN_TIMER_FACE_COLOR = (255, 255, 255, 40)
TURN_TIMER_SWEEP_COLOR_ALPHA = 130
TURN_TIMER_RADIUS = 17.0
TURN_TIMER_CENTER_Y_OFFSET = 48.0

# Black (not either PLAYER_COLORS entry) marks a hex where both sides lost a
# ship this turn -- see _sunk_crossbar_color.
MUTUAL_SUNK_CROSSBAR_COLOR = (20, 20, 20)
# How much a SunkMark's opacity drops each turn boundary -- see
# _dismiss_turn_report. 0.2 fades a mark out over 5 turns (full visibility
# the turn it's created, then 80%/60%/40%/20% before it's gone).
SUNK_MARK_FADE_PER_TURN = 0.2

# How long a sinking's explosion burst (see Explosion/_spawn_explosion) stays
# on screen, fading out over the back half of that -- real seconds, not
# turns, since (unlike SunkMark) this is about catching the eye the moment
# it happens, not marking the hex for later review.
EXPLOSION_SECONDS = 2.5
# Jagged polygon vertex count -- enough to read as a ragged burst rather
# than a smooth blob or an obviously-regular star.
EXPLOSION_POINTS = 11
# Per-vertex radius, as a fraction of hex_size, randomized between these two
# (see _spawn_explosion) for the jaggedness -- capped below a flat-top hex's
# own apothem (hex_size * sqrt(3)/2 ~= 0.866) so every vertex lands inside
# the hex's own lines, never poking out over a neighboring hex.
EXPLOSION_MIN_RADIUS_FRACTION = 0.35
EXPLOSION_MAX_RADIUS_FRACTION = 0.8
EXPLOSION_OUTER_COLOR = (255, 110, 20)
EXPLOSION_INNER_COLOR = (255, 220, 60)
# The inner (brighter) jagged layer is drawn at this fraction of the outer
# layer's own radii, same per-vertex shape, smaller -- a plain two-layer
# "fireball" look without needing a second random polygon.
EXPLOSION_INNER_SCALE = 0.55

TOAST_SECONDS = 4.0
TOAST_BG_COLOR = (20, 20, 20, 220)
TOAST_BORDER_COLOR = (200, 170, 60)
TOAST_WIDTH = 260.0
TOAST_HEIGHT = 26.0
TOAST_MARGIN = 10.0
# Max colored segments any one message line needs -- the worst case is a
# "<ship> and <ship> both sunk!" line: [label, " and ", label, " both
# sunk!"], 4 segments. Every per-line Text-object pool below is sized to
# this so the same _draw_text_line helper works for all of them.
MESSAGE_MAX_SEGMENTS = 4
MESSAGE_TEXT_COLOR = arcade.color.WHITE

# User's own shorthand from play-testing sessions -- used in every message
# this UI shows (toasts, sunk overlay, battle banner) instead of spelling
# out "Player A Battleship"; which side a ship belongs to is conveyed by
# color (_ship_color/PLAYER_COLORS) instead.
SHIP_ABBREVIATIONS: dict[ShipKind, str] = {
    ShipKind.BATTLESHIP: "BB",
    ShipKind.CARRIER: "CV",
    ShipKind.CRUISER: "CA",
    ShipKind.DESTROYER: "DD",
    ShipKind.SUBMARINE: "SS",
    ShipKind.PATROL_BOAT: "PB",
}

TURN_REPORT_BG_COLOR = (18, 18, 18, 245)
TURN_REPORT_BORDER_COLOR = (200, 170, 60)
TURN_REPORT_WIDTH = 620.0
TURN_REPORT_PADDING = 20.0
TURN_REPORT_TITLE_HEIGHT = 34.0
TURN_REPORT_STAT_LINE_HEIGHT = 26.0
TURN_REPORT_GLYPH_ROW_HEIGHT = 84.0
TURN_REPORT_FOOTER_HEIGHT = 30.0
TURN_REPORT_GLYPH_HEX_SIZE = 34.0
TURN_REPORT_GLYPH_SPACING = 66.0
TURN_REPORT_SUNK_X_COLOR = (230, 40, 40)
GAME_OVER_TEXT_COLOR = arcade.color.WHITE
GAME_OVER_PROMPT_COLOR = (200, 200, 200)

# Help overlay (see help_open/_toggle_help/_draw_help_overlay) -- toggled by
# H, or started open via --show-help (see main.py). Dims the whole frame
# (already fully drawn by the time this runs -- see on_draw) rather than
# skipping the draw underneath, which is what gives the "fade the board"
# look the user asked for with no change to the normal drawing path at all.
HELP_FADE_COLOR = (0, 0, 0, 180)
HELP_PANEL_BG_COLOR = (18, 18, 18, 250)
HELP_PANEL_BORDER_COLOR = (200, 170, 60)
HELP_PANEL_WIDTH = 640.0
HELP_PANEL_HEIGHT = 520.0
HELP_PANEL_PADDING = 24.0
HELP_TITLE_COLOR = arcade.color.WHITE
HELP_TEXT_COLOR = (220, 220, 220)
HELP_FOOTER_COLOR = (150, 150, 150)
HELP_PAGE_COUNT = 2
# Units page (page 1) table geometry -- one row per ShipKind, a glyph plus
# name on the left and four stat columns (Cost/HP/Attack/ASW) to its right.
HELP_UNITS_ICON_COL_WIDTH = 50.0
HELP_UNITS_NAME_COL_WIDTH = 160.0
HELP_UNITS_STAT_COL_WIDTH = 90.0
HELP_UNITS_ROW_HEIGHT = 46.0
HELP_UNITS_HEADER_HEIGHT = 26.0
HELP_UNITS_GLYPH_HEX_SIZE = 16.0
HELP_UNITS_GLYPH_COLOR = (200, 200, 200)
# Cost, HP, Attack (= ShipStats.damage), ASW -- exactly the stats the user
# asked this page to show, in this order.
HELP_UNITS_COLUMNS = ("Cost", "HP", "Attack", "ASW")
HELP_UNITS_NOTE_COLOR = (170, 170, 170)

# Help overlay, page 0 -- plain reference text describing every control
# actually wired up elsewhere in this file (on_key_press/on_mouse_press/
# _start_battle/etc.); kept here as one block so it's easy to proofread
# against those against a change to the real bindings.
HELP_CONTROLS_TEXT = (
    "MOVING & CAMERA\n"
    "  Drag your own ship, release to move it\n"
    "  Drag empty water, or WASD/arrow keys: pan\n"
    "  Mouse wheel, +/-, or 0: zoom in / out / reset\n"
    "  F11: toggle fullscreen\n"
    "\n"
    "TURNS & COMBAT\n"
    "  Enter: end your move phase, or continue a battle round\n"
    "  (ends automatically once every ship of yours is out of movement)\n"
    "  Escape: retreat from a battle, cancel a drag, or close a panel\n"
    "  Move a ship onto an enemy ship to attack it\n"
    "  T: surface/submerge a hovered submarine (before it moves this turn)\n"
    "\n"
    "PORTS & WINNING\n"
    "  Click any port -- yours or the enemy's -- to spy on what its\n"
    "  dry dock is building or repairing\n"
    "  When one of your own ports' dry docks is free, you'll be asked\n"
    "  what to build there as your move phase ends (Escape skips it)\n"
    "  Capture an enemy port by moving a ship onto it\n"
    "  Win by sinking the enemy's whole fleet, or by holding every port\n"
    "  on the map for one full turn running\n"
    "\n"
    "OTHER\n"
    "  Q, or the flag icon by the scoreboard: surrender\n"
    "  H: toggle this help screen"
)

# Intro overlay (see intro_open/_draw_intro_overlay) -- training mode's
# welcome screen, shown once at the very start of a game with
# config.training.enabled (see __init__), dismissed by any key or click
# (see on_key_press/on_mouse_press). Same dim-the-board look as the help
# overlay, reusing its fade color; its own panel is just large enough for
# the wrapped welcome text below.
INTRO_PANEL_BG_COLOR = HELP_PANEL_BG_COLOR
INTRO_PANEL_BORDER_COLOR = HELP_PANEL_BORDER_COLOR
INTRO_PANEL_WIDTH = 640.0
INTRO_PANEL_HEIGHT = 480.0
INTRO_PANEL_PADDING = 24.0
INTRO_TITLE_COLOR = arcade.color.WHITE
INTRO_TEXT_COLOR = (220, 220, 220)
INTRO_FOOTER_COLOR = (150, 150, 150)
INTRO_TITLE = "Welcome to Task Force"
INTRO_TEXT = (
    "Welcome to Task Force, the navy strategy game! Your goal is to maneuver your "
    "fleet to either capture all the enemy ports (hexes with the red/green anchor "
    "symbols) or sink all the other side's ships. Of course they'll be trying to do "
    "the same to you, so the best strategy requires a careful combination of "
    "defensive and offensive actions.\n"
    "\n"
    "There are six different ship types: Battleships, Carriers, Cruisers, "
    "Destroyers, Submarines, and Patrol Boats. Each type has a unique set of "
    "capabilities -- there's no one best type. In general a mixture of different "
    "types will work better than say all destroyers or all battleships.\n"
    "\n"
    "Another important aspect of the game is that you don't always know where the "
    "other side's ships are. You can only \"see\" hexes near the ports you control, "
    "or next to your ships (4 hexes from a carrier, 1 hex for other ship types), so "
    "assessing where the enemy's attack is likely to come from is important.\n"
    "\n"
    "Now it's time to weigh anchor and get to work. Info texts in the game and the "
    "help screen will fill you in on any detailed information you may need. Good "
    "hunting!"
)


class GameView(arcade.View):
    def __init__(
        self,
        game_state: GameState,
        hex_size: float | None = None,
        *,
        replay_path: str | None = None,
        enemy_belief_path: str | None = None,
        log_enemy_beliefs: bool = False,
        seed: int | None = None,
        show_help: bool = False,
        supabase_sink: SupabaseSink | None = None,
    ) -> None:
        super().__init__()
        self.game_state = game_state
        board = game_state.board
        self.hex_size = hex_size if hex_size is not None else board.hex_pixel_size

        min_x, min_y, max_x, max_y = board_pixel_bounds(board, self.hex_size)
        self._board_pixel_bounds = (min_x, min_y, max_x, max_y)
        self.camera = arcade.Camera2D(position=((min_x + max_x) / 2, (min_y + max_y) / 2))
        # Screen-space camera for the hover tooltip -- fixed 1:1 with window
        # pixels regardless of the world camera's pan/zoom.
        self.ui_camera = arcade.Camera2D()

        self.turn_manager = TurnManager(game_state)
        # AI opponent: one NaivePolicy instance covers whichever seat(s)
        # game_state.config.player_kinds marks "ai" (see main.py's --ai
        # flag) -- it must be the same instance for the whole game, since
        # it remembers each player's task forces and enemy-fleet belief
        # across turns (see tla.ai.policy.NaivePolicy's own docstring).
        # _ai_turn_iter is the in-progress plan_movement generator being
        # drained one ship per AiConfig.turn_pacing_seconds by on_update,
        # so a human opponent can watch the AI's turn unfold rather than
        # it resolving instantly; None means no AI turn is currently
        # running. enemy_belief_path is None unless --belief was passed,
        # in which case the AI's position-belief field for each tracked
        # enemy ship is dumped to HDF5 as it diffuses (see
        # tla.ai.belief_store) -- closed alongside the replay writer at
        # game end, in on_draw below.
        self.ai_policy = NaivePolicy(enemy_belief_path=enemy_belief_path)
        self._ai_turn_iter: Iterator[None] | None = None
        self._ai_pace_timer: float = 0.0
        # Whether to include each AI-controlled side's full EnemyModel
        # belief (see EnemyModel.belief_snapshot) in the replay log's
        # "enemy_beliefs" field -- off by default, like --belief, since a
        # kind pool's belief field scales with board size and how long
        # it's gone unsighted, unlike the small, fixed-size "posture"/
        # "task_forces" diagnostics logged unconditionally below. See
        # main.py's --log-enemy-beliefs flag.
        self.log_enemy_beliefs = log_enemy_beliefs
        # Post-game replay logging (see tla.replay) -- every half-turn
        # boundary and the game's end get appended to it (see
        # _end_movement_phase and on_draw) *whether or not* --replay was
        # passed: ReplayWriter always keeps those records in memory, only
        # also writing them to replay_path on disk if one was given. The
        # in-memory records are what the in-game "Review game?" prompt
        # (see _open_review) replays from, so that always works even for
        # a game started with no --replay flag at all.
        self.replay_writer = ReplayWriter(replay_path, supabase_sink=supabase_sink)
        # Saved *relative to replay_path's own directory*, not as given on
        # the command line -- replay_gui.py resolves it the same way at
        # read time (against wherever the .jsonl actually is then, not the
        # original cwd), so the pair keeps resolving correctly even if both
        # files are later moved/archived together. Saving the raw --belief
        # string instead would double up the directory when both flags
        # share a common parent (e.g. --replay logs/g.jsonl --belief
        # logs/g.h5 -> naively resolving "logs/g.h5" against "logs/" gives
        # "logs/logs/g.h5"). See ReplayWriter.write_initial's own
        # docstring. None outright if there's no replay_path to resolve
        # against in the first place.
        saved_belief_path = None
        if replay_path is not None and enemy_belief_path is not None:
            saved_belief_path = os.path.relpath(enemy_belief_path, start=Path(replay_path).parent)
        self.replay_writer.write_initial(game_state, seed=seed, belief_path=saved_belief_path)
        # An in-progress drag: the ship being moved, the exact route drawn
        # so far (starting with its current hex), and a background "how far
        # could I go" hint computed once at drag-start.
        self.drag_ship: Ship | None = None
        self.drag_path: list[AxialCoord] = []
        self.range_preview: dict[AxialCoord, int] = {}
        # Cumulative ships lost, whole game, both players -- see
        # _record_turn_sunk_hexes (incremented there, alongside the
        # existing per-hex sunk-mark bookkeeping, since that already runs
        # exactly once per half-turn while battle_log is still populated).
        self._ships_lost: dict[PlayerId, int] = {PLAYER_A: 0, PLAYER_B: 0}
        # Scoreboard panel's own (left, bottom) screen position -- None
        # until first drawn (see _scoreboard_geometry, which picks a
        # default top-right position then, since self.window isn't
        # available yet here in __init__). User-draggable (see
        # on_mouse_press/_drag/_release) so it can be moved off whatever
        # part of the map it's obscuring.
        self._scoreboard_pos: tuple[float, float] | None = None
        self._dragging_scoreboard: bool = False
        self._scoreboard_drag_offset: tuple[float, float] = (0.0, 0.0)
        # Collapsed: header strip only (title, flag, toggle) -- no stat
        # rows. For small window sizes where the full panel takes up too
        # much room (see also SCALE_TO_WINDOW).
        self._scoreboard_collapsed: bool = False
        # Turn timer's own (left, bottom) screen position -- same pattern
        # as _scoreboard_pos just above (None until first drawn, see
        # _turn_timer_geometry; user-draggable, see on_mouse_press/_drag/
        # _release) so it too can be moved off whatever it's obscuring.
        self._turn_timer_pos: tuple[float, float] | None = None
        self._dragging_turn_timer: bool = False
        self._turn_timer_drag_offset: tuple[float, float] = (0.0, 0.0)
        self.active_battle: ActiveBattle | None = None
        # True the instant contact is made with a previously-hidden
        # submerged submarine, before the first round of that battle has
        # actually been resolved -- see _start_battle. Blocks all input
        # except the dismiss that lets the battle proceed, so the player
        # gets a moment to register what's happening before any damage is
        # dealt, rather than seeing the outcome and the reveal at once.
        self.pending_sub_contact: bool = False
        # Set when a battle just concluded with a sink, dismissed by any
        # key press or click. Colored text segments (see _draw_text_line),
        # not a plain string -- e.g. a red "BB17" callsign.
        self.sunk_message: list[tuple[str, tuple]] | None = None
        # True once the second mover's (MOVE_B) movement phase is over and
        # the after-action report covering the whole turn is waiting to be
        # dismissed -- see _end_movement_phase. The actual phase transition
        # (production + turn_stats reset) is deferred until dismissal.
        self.pending_turn_report: bool = False
        # True while the "Surrender?" confirmation prompt (see
        # on_key_press/_confirm_surrender) is up, blocking everything else
        # the same way the other pending_* overlays do -- opened by
        # pressing Q on the current (human) mover's own turn. Only Y
        # confirms (current_player concedes, see _confirm_surrender);
        # any other key or a click cancels (no state change) -- same
        # "any key dismisses" convention as every other pending_*
        # overlay, so this can't be mistaken for a frozen game by anyone
        # who presses something other than exactly N/Escape to back out.
        self.pending_surrender: bool = False
        # Whether the help overlay (see on_key_press/_draw_help_overlay)
        # is showing -- toggled by H, or starts True if --show-help was
        # passed (see main.py). Unlike the pending_* modals above, H
        # always wins (checked first in on_key_press/on_draw) rather than
        # only when nothing else is pending -- it's pure reference
        # material with no game-state interaction, so there's no reason
        # not to let it interrupt (and cleanly resume back to) anything
        # else. help_page (0 = controls, 1 = units) persists across
        # closing and reopening.
        self.help_open = show_help
        self.help_page = 0
        # Training mode's welcome screen (see _draw_intro_overlay) -- shown
        # once at the very start of a game with config.training.enabled,
        # dismissed by any key or click (on_key_press/on_mouse_press),
        # never reopened after that (no toggle key, unlike help_open).
        # Checked even before help_open in every input/pause guard below,
        # since it's the very first thing a training-mode player should
        # see and nothing else should be reachable until it's dismissed.
        self.intro_open: bool = game_state.config.training.enabled
        # Seconds left in the current human mover's own thinking-time
        # limit (see TimerConfig.seconds) -- None whenever no limit
        # applies right now: the timer is off entirely (seconds <= 0),
        # or it's an AI-controlled seat's turn instead. Set fresh at the
        # start of every human movement phase (see _maybe_start_ai_turn,
        # despite its name the one place every half-turn transition
        # funnels through) and counted down in on_update (see
        # _turn_timer_paused for when that counting actually holds off).
        self.turn_timer_remaining: float | None = None
        # The full `TimerConfig.seconds` this phase started with --
        # alongside `turn_timer_remaining` so _draw_turn_timer can work
        # out what fraction of the clock face's sweep to draw. None
        # exactly when turn_timer_remaining is None.
        self.turn_timer_total: float | None = None
        # Enemy ship ids each player has ever had in fog-of-war vision --
        # used to fire a one-time "<ship> spotted!" toast the moment a new
        # one is first seen. Keyed by viewer, since fog of war (and so
        # what's "new") can differ per player. See _update_spotted_ships.
        self._known_enemy_ship_ids: dict[PlayerId, set[int]] = {}
        # Ports currently toasted as "fully funded but can't launch, the
        # hex is occupied" (see _toast_blocked_production) -- so this only
        # fires once per occurrence, not every single turn the same
        # blocking ship keeps sitting there. Rebuilt fresh each call, so a
        # port drops out (and a *future* occurrence fires again) the
        # instant it stops being blocked.
        self._production_blocked_notified: set[AxialCoord] = set()
        self._toasts: list[Toast] = []
        # Brief jagged bursts on a hex a ship just sank at -- see
        # Explosion/_spawn_explosion/_update_explosions/_draw_explosions.
        # Pauses _advance_ai_turn for as long as any is still playing.
        self._explosions: list[Explosion] = []
        # Ship ids already toasted as "under attack" during the current
        # half-turn's AI draining (see _advance_ai_turn) -- so a multi-round
        # battle only announces itself once, not every round. Reset in
        # _maybe_start_ai_turn alongside _battle_log_watermark.
        self._attack_toasted_ship_ids: set[int] = set()
        # How many of game_state.battle_log's (half-turn-scoped, see
        # GameState.battle_log) entries have already been considered for an
        # attack toast -- battle_log only grows during one player's whole
        # move, so this is the position to resume scanning from on the next
        # _advance_ai_turn step rather than re-scanning entries already
        # handled.
        self._battle_log_watermark: int = 0
        # Set the first time, during the AI's current half-turn draining,
        # that one of the *watching human's own* ships (see
        # _display_player) comes under attack -- the hex to highlight, and
        # a "<attacker> attacks <your ship>!" message. Dismissed by any key
        # press or click, like sunk_message/pending_sub_contact -- without
        # this, a battle against one of your own ships could otherwise
        # flash by during a paced AI turn along with everything else,
        # leaving it unclear which of your ships even got hit. See
        # _advance_ai_turn/_first_attack_on_display_player.
        self.pending_attack_hex: AxialCoord | None = None
        self.pending_attack_message: list[tuple[str, tuple]] | None = None
        # Ship ids already paused-and-highlighted for coming under attack
        # during the current half-turn's AI draining -- companion to
        # _attack_toasted_ship_ids (a separate set: the toast fires for
        # every battle, this only for one involving the display player's
        # own ship), so a multi-round battle only pauses once. Reset in
        # _maybe_start_ai_turn alongside _attack_toasted_ship_ids.
        self._attack_paused_ship_ids: set[int] = set()
        # Hexes where a ship was sunk, accumulated across both halves of
        # the turn *in progress* (see _end_movement_phase, which reads
        # game_state.battle_log -- half-turn-scoped -- into this before
        # TurnManager.end_movement_phase clears it) -- mirrors TurnStats's
        # own whole-turn accumulation window. Keyed by hex, valued by the
        # owner(s) of whichever ship(s) sank there, so a hex where both
        # sides lost a ship (not necessarily to each other, just the same
        # hex sometime this turn) reads as a mutual loss -- see
        # _sunk_crossbar_color.
        self._current_turn_sunk: dict[AxialCoord, set[PlayerId]] = {}
        # Merged in from _current_turn_sunk at the actual turn boundary
        # (see _dismiss_turn_report) as fresh, full-opacity SunkMarks --
        # what's actually drawn on the board (see on_draw/_draw_sunk_
        # crossbars) so the player can see at a glance where losses
        # happened without having to reopen the after-action report.
        # Every existing mark also fades a little at that same boundary
        # (SUNK_MARK_FADE_PER_TURN) and is dropped once fully faded,
        # rather than the older single-turn snapshot this used to be.
        self._sunk_marks: dict[AxialCoord, SunkMark] = {}
        # The port currently showing its (read-only) production panel, if
        # any -- opened by clicking it, closed by clicking elsewhere,
        # Escape, or ending movement. Works for *any* port, friendly or
        # enemy (see tla.production.port_status) -- this panel never lets
        # you choose anything; see pending_production_ports for that.
        self.selected_port: AxialCoord | None = None
        # Queue of the current (human) mover's own eligible ports --
        # dry-dock-free, see tla.production.eligible_ports_for_choice --
        # still needing a build choice before this movement phase can
        # actually end. The front of this list is whichever port's picker
        # overlay is showing right now (see _draw_production_picker);
        # empty means no choice is pending. Set up by _end_movement_phase,
        # drained one port at a time by _resolve_production_prompt.
        self.pending_production_ports: list[AxialCoord] = []
        # Training-mode-only expanded notifications (e.g. "Enemy
        # Battleship sighted!...") -- a modal queue, consumed one at a
        # time (see on_key_press/on_mouse_press), same shape as
        # pending_production_ports. Outside training mode this never
        # fills; the same event instead pushes a plain, non-blocking
        # Toast (see _update_spotted_ships).
        self.pending_training_messages: list[str] = []

        self._held_pan_keys: set[int] = set()
        self._dragging = False
        self._mouse_screen_pos = (0.0, 0.0)
        self._hovered_ship: Ship | None = None
        self._hovered_port: AxialCoord | None = None
        # Training mode only -- any OTHER hex (land or sea, not a port)
        # currently under the cursor, for _draw_terrain_tooltip. Outside
        # training mode this never gets set (see _update_hover); a
        # returning player sees no tooltip for plain land/sea, same as
        # before this existed.
        self._hovered_terrain_tile: AxialCoord | None = None

        # arcade.Text objects are reused and repositioned every frame rather
        # than calling arcade.draw_text() fresh each time, which rebuilds a
        # full text layout from scratch and is too slow to do every frame.
        self._hud_texts = [arcade.Text("", 10, 0, arcade.color.WHITE, 13) for _ in range(1)]
        # Which player's ship-details modal is open, if any -- see
        # _draw_ship_details_overlay/_scoreboard_details_button_rect.
        # _ship_details_scroll is a whole-row offset into that player's
        # (sorted) ship list, not a pixel offset -- reset to 0 every time
        # a details panel is (re)opened, see on_mouse_press.
        self.ship_details_open: PlayerId | None = None
        self._ship_details_scroll: int = 0
        self._tooltip_texts = [
            arcade.Text("", 0, 0, TOOLTIP_TEXT_COLOR, 12) for _ in range(TOOLTIP_MAX_LINES)
        ]
        self._battle_texts = [arcade.Text("", 0, 0, arcade.color.WHITE, 14) for _ in range(4)]
        # The "BATTLE -- BB17 (.../.. HP)  vs  CA9 (.../.. HP)" line needs
        # its two ship callsigns colored by side -- drawn separately from
        # _battle_texts's other (plain, single-color) lines via
        # _draw_text_line. See MESSAGE_MAX_SEGMENTS.
        self._battle_line_texts = [
            arcade.Text("", 0, 0, arcade.color.WHITE, 14) for _ in range(MESSAGE_MAX_SEGMENTS + 1)
        ]
        self._sunk_texts = [
            arcade.Text("", 0, 0, SUNK_TEXT_COLOR, 16) for _ in range(MESSAGE_MAX_SEGMENTS + 1)
        ]
        self._game_over_text = arcade.Text(
            "", 0, 0, GAME_OVER_TEXT_COLOR, 36, anchor_x="center", bold=True
        )
        self._game_over_prompt_text = arcade.Text(
            "Review game?  [R] Review   [Esc] Close", 0, 0, GAME_OVER_PROMPT_COLOR, 16, anchor_x="center"
        )
        self._port_panel_title_text = arcade.Text("", 0, 0, arcade.color.WHITE, 13)
        self._port_panel_caption_text = arcade.Text(
            "", 0, 0, arcade.color.WHITE, 12, anchor_x="center"
        )
        self._production_picker_title_text = arcade.Text("", 0, 0, arcade.color.WHITE, 13)
        self._production_picker_cost_texts = [
            arcade.Text("", 0, 0, arcade.color.WHITE, 12, anchor_x="center")
            for _ in PRODUCTION_PICKER_KINDS
        ]
        self._production_picker_skip_text = arcade.Text(
            "Skip", 0, 0, arcade.color.WHITE, 12, anchor_x="center"
        )
        self._scoreboard_title_text = arcade.Text("Scoreboard", 0, 0, arcade.color.WHITE, 12, bold=True)
        # Two-column layout: a row-label column ("Ships"/"Lost"/"HP") plus
        # one value column per player -- see _draw_scoreboard. Labels and
        # column headers are static text (set once here); only position
        # and the value cells' own text change per frame.
        self._scoreboard_column_texts = [
            arcade.Text(label, 0, 0, PLAYER_COLORS[owner], 12, bold=True, anchor_x="center")
            for owner, label in ((PLAYER_A, "Player A"), (PLAYER_B, "Player B"))
        ]
        self._scoreboard_row_label_texts = [
            arcade.Text(label, 0, 0, arcade.color.LIGHT_GRAY, 12) for label in ("Ships", "Lost", "HP")
        ]
        self._scoreboard_value_texts = [
            [
                arcade.Text("", 0, 0, PLAYER_COLORS[owner], 12, anchor_x="center")
                for owner in (PLAYER_A, PLAYER_B)
            ]
            for _ in range(3)
        ]
        self._scoreboard_details_label_text = arcade.Text("Details", 0, 0, arcade.color.LIGHT_GRAY, 12)
        self._scoreboard_details_button_texts = {
            owner: arcade.Text("View", 0, 0, arcade.color.WHITE, 11, anchor_x="center", anchor_y="center")
            for owner in (PLAYER_A, PLAYER_B)
        }
        self._sub_contact_text = arcade.Text(
            "", 0, 0, SUB_CONTACT_TEXT_COLOR, 16, anchor_x="center"
        )
        self._attack_pause_texts = [
            arcade.Text("", 0, 0, ATTACK_TEXT_COLOR, 16) for _ in range(MESSAGE_MAX_SEGMENTS + 1)
        ]
        self._surrender_text = arcade.Text(
            "", 0, 0, SURRENDER_TEXT_COLOR, 16, anchor_x="center"
        )
        # One per possible wrapped line (see TRAINING_MESSAGE_MAX_LINES) --
        # unlike _sunk_texts/_attack_pause_texts, these are plain single-
        # color lines (_draw_training_message_overlay has no colored
        # ship-callsign segments to assemble), so no _draw_text_line here.
        self._training_message_texts = [
            arcade.Text("", 0, 0, arcade.color.WHITE, 16, anchor_x="center")
            for _ in range(TRAINING_MESSAGE_MAX_LINES)
        ]
        # Reused for up to this many simultaneously-visible toasts (spotted,
        # under-attack, or port captured/retaken); any beyond that just
        # don't get a slot until an older one expires. One inner list of
        # Text objects per toast slot, sized to MESSAGE_MAX_SEGMENTS, since
        # a toast's text is now colored segments (_draw_text_line), not a
        # single plain string.
        self._toast_texts = [
            [arcade.Text("", 0, 0, arcade.color.WHITE, 12) for _ in range(MESSAGE_MAX_SEGMENTS)] for _ in range(5)
        ]
        self._turn_report_title_text = arcade.Text(
            "", 0, 0, arcade.color.WHITE, 18, anchor_x="center", bold=True
        )
        self._turn_report_player_texts = [
            arcade.Text("", 0, 0, arcade.color.WHITE, 14) for _ in range(2)
        ]
        self._turn_report_none_texts = [
            arcade.Text("(no ships lost)", 0, 0, (170, 170, 170), 12) for _ in range(2)
        ]
        self._turn_report_footer_text = arcade.Text(
            "(press any key to continue)", 0, 0, (190, 190, 190), 12, anchor_x="center"
        )
        self._help_title_text = arcade.Text(
            "", 0, 0, HELP_TITLE_COLOR, 20, anchor_x="center", bold=True
        )
        self._help_footer_text = arcade.Text(
            "H or Esc: close    <-/-> : switch page", 0, 0, HELP_FOOTER_COLOR, 12, anchor_x="center"
        )
        self._help_body_text = arcade.Text(
            "", 0, 0, HELP_TEXT_COLOR, 13, multiline=True, width=int(HELP_PANEL_WIDTH - 2 * HELP_PANEL_PADDING)
        )
        self._help_units_header_texts = [
            arcade.Text(label, 0, 0, HELP_TITLE_COLOR, 13, anchor_x="center", bold=True)
            for label in HELP_UNITS_COLUMNS
        ]
        self._help_units_name_texts = [arcade.Text("", 0, 0, HELP_TEXT_COLOR, 13) for _ in ShipKind]
        self._help_units_stat_texts = [
            [arcade.Text("", 0, 0, HELP_TEXT_COLOR, 13, anchor_x="center") for _ in HELP_UNITS_COLUMNS]
            for _ in ShipKind
        ]
        self._help_units_note_text = arcade.Text(
            "", 0, 0, HELP_UNITS_NOTE_COLOR, 12, multiline=True, width=int(HELP_PANEL_WIDTH - 2 * HELP_PANEL_PADDING)
        )
        self._intro_title_text = arcade.Text(
            INTRO_TITLE, 0, 0, INTRO_TITLE_COLOR, 20, anchor_x="center", bold=True
        )
        self._intro_footer_text = arcade.Text(
            "Press any key, or click, to begin", 0, 0, INTRO_FOOTER_COLOR, 12, anchor_x="center"
        )
        self._intro_body_text = arcade.Text(
            INTRO_TEXT, 0, 0, INTRO_TEXT_COLOR, 13, multiline=True,
            width=int(INTRO_PANEL_WIDTH - 2 * INTRO_PANEL_PADDING),
        )
        self._ship_details_title_text = arcade.Text(
            "", 0, 0, SHIP_DETAILS_TITLE_COLOR, 16, anchor_x="center", bold=True
        )
        self._ship_details_footer_text = arcade.Text(
            "", 0, 0, SHIP_DETAILS_FOOTER_COLOR, 12, anchor_x="center"
        )
        self._ship_details_row_texts = [
            arcade.Text("", 0, 0, SHIP_DETAILS_TEXT_COLOR, 13, font_name="monospace")
            for _ in range(SHIP_DETAILS_VISIBLE_ROWS)
        ]

    def on_show_view(self) -> None:
        self.window.background_color = arcade.color.BLACK
        if SCALE_TO_WINDOW:
            # The initial window size (see app.py's compute_default_map_
            # size) already roughly matches a freshly-generated default
            # map, but a user-specified --config width/height can be
            # very different from the actual window -- fit immediately
            # rather than waiting for the player's first resize.
            self._refit_zoom_to_window(self.window.width, self.window.height)
        self._maybe_start_ai_turn()

    def _maybe_start_ai_turn(self) -> None:
        """If it's now an AI-controlled seat's movement phase, start
        draining its movement turn (see `_advance_ai_turn`, called from
        `on_update`). If instead it's a human-controlled seat's movement
        phase starting, plays the `your_turn` chime and starts a fresh
        thinking-time limit if `TimerConfig.seconds` sets one (see
        `turn_timer_remaining`/`on_update`) -- this is the one place
        every half-turn transition (initial, MOVE_A -> MOVE_B, and
        post-production MOVE_A) funnels through, see `on_show_view`/
        `_end_movement_phase`/`_dismiss_turn_report`. No-op (no chime,
        no AI turn, no timer) if the game's already over. An AI seat's
        own production choice already happened by this point -- see
        `_end_movement_phase`'s own `auto_choose_production` call, made
        right as that seat's movement phase ended, before this runs."""
        gs = self.game_state
        if gs.winner is not None:
            self.turn_timer_remaining = None
            self.turn_timer_total = None
            return
        if gs.config.player_kinds.get(gs.current_player) != "ai":
            play_sound("your_turn", gs.config.sound)
            seconds = gs.config.timer.seconds
            self.turn_timer_remaining = seconds if seconds > 0 else None
            self.turn_timer_total = seconds if seconds > 0 else None
            return
        self.turn_timer_remaining = None
        self.turn_timer_total = None
        self._ai_turn_iter = self.ai_policy.plan_movement(gs, gs.current_player)
        self._ai_pace_timer = 0.0
        # gs.battle_log was just cleared for this half-turn (see
        # tla.turn_manager.TurnManager.end_movement_phase) -- start
        # scanning it from the beginning, with a clean slate of which ships
        # have already gotten an under-attack toast/pause this half-turn.
        self._battle_log_watermark = 0
        self._attack_toasted_ship_ids = set()
        self._attack_paused_ship_ids = set()

    def _advance_ai_turn(self, delta_time: float) -> None:
        """Drain one step of `_ai_turn_iter` every `AiConfig.turn_pacing_
        seconds`, so a human opponent can watch the AI's turn unfold ship
        by ship. Ends the AI's movement phase itself once the generator is
        exhausted -- mirroring exactly what the Enter key does for a human
        -- and immediately checks for another AI seat, covering an
        AI-vs-AI handoff.

        Each step also fires a one-time, non-blocking "<ship> attacks
        <ship>!" toast for any battle that started this step (see
        `_toast_new_attacks`) -- otherwise it's hard to follow which of the
        AI's ships are even fighting during a paced turn you're only half
        watching.

        If that step sank a ship, draining pauses there and shows the same
        blocking sunk-ship overlay a human's own battles use (see
        `on_key_press`/`on_mouse_press`), plus a brief explosion burst on
        the hex it happened at (see `_spawn_explosion`) -- otherwise a
        ship lost while it wasn't your move (an AI attack, or a scout it
        sent ahead) would just flash by unnoticed during a paced turn
        you're only half watching, and could still be hard to spot on the
        board even once noticed. Paused for as long as `sunk_message` is
        set *or* any explosion is still playing (so the pause lasts the
        explosion's full `EXPLOSION_SECONDS` even if the human dismisses
        the overlay right away); resumes automatically once both have
        cleared, since this is called again every `on_update` tick
        regardless.

        Failing that, if this step is the first attack against one of the
        *watching human's own* ships, draining pauses and highlights that
        hex instead (see `_first_attack_on_display_player`) -- same
        reasoning as the sunk pause: during a paced AI turn you're only
        half watching, it's otherwise easy to miss which of your ships
        just came under fire until the outcome (or a sinking) is already
        old news."""
        if (
            self.sunk_message is not None
            or self.pending_attack_hex is not None
            or self.pending_training_messages
            or self._explosions
            or self.help_open
            or self.intro_open
            or self.ship_details_open is not None
        ):
            return
        self._ai_pace_timer += delta_time
        pacing = self.game_state.config.ai.turn_pacing_seconds
        while self._ai_turn_iter is not None and self._ai_pace_timer >= pacing:
            self._ai_pace_timer -= pacing
            before = {sid: (s.owner, s.kind, s.display_number) for sid, s in self.game_state.ships.items()}
            before_ports = self._port_controller_snapshot()
            try:
                next(self._ai_turn_iter)
            except StopIteration:
                self._ai_turn_iter = None
                self._end_movement_phase()
                return
            entries = self.game_state.battle_log[self._battle_log_watermark :]
            self._battle_log_watermark = len(self.game_state.battle_log)
            if entries:
                play_sound("attack", self.game_state.config.sound)
            self._toast_new_attacks(entries)
            self._toast_port_captures(before_ports)
            sunk = [
                (display_number, owner, kind)
                for sid, (owner, kind, display_number) in before.items()
                if sid not in self.game_state.ships
            ]
            if sunk:
                self.sunk_message = self._sunk_message_for(sunk)
                play_sound("sink", self.game_state.config.sound)
                for entry in entries:
                    if entry.attacker_sunk or entry.defender_sunk:
                        self._spawn_explosion(entry.battle_hex)
                return
            attack = self._first_attack_on_display_player(entries)
            if attack is not None:
                self.pending_attack_hex, self.pending_attack_message = attack
                return

    def _toast_new_attacks(self, entries: list[BattleLogEntry]) -> None:
        """Fire a one-time, non-blocking "<ship> attacks <ship>!" toast the
        first time each ship enters combat during the AI's current
        half-turn (as attacker or defender) -- a later round of the same,
        still-ongoing battle doesn't re-announce either ship (only skipped
        once BOTH ships in a round have already been toasted, so a ship
        that gets attacked again later by a *different* ship still gets a
        fresh toast). `entries` is the slice of `game_state.battle_log`
        (see `tla.battle.resolve_round`) new since the last check -- see
        `_advance_ai_turn`, the sole caller, which owns the watermark this
        is read from."""
        for entry in entries:
            if entry.attacker_id in self._attack_toasted_ship_ids and entry.defender_id in self._attack_toasted_ship_ids:
                continue
            self._attack_toasted_ship_ids.add(entry.attacker_id)
            self._attack_toasted_ship_ids.add(entry.defender_id)
            attacker_label = self._label_for(entry.attacker_kind, entry.attacker_display_number)
            defender_label = self._label_for(entry.defender_kind, entry.defender_display_number)
            segments = [
                (attacker_label, self._ship_color(entry.attacker_owner)),
                (" attacks ", MESSAGE_TEXT_COLOR),
                (defender_label, self._ship_color(entry.defender_owner)),
                ("!", MESSAGE_TEXT_COLOR),
            ]
            self._toasts.append(Toast(segments=segments, remaining=TOAST_SECONDS))

    def _port_controller_snapshot(self) -> dict[AxialCoord, PlayerId | None]:
        """Every port's current `Tile.port_display_owner`, keyed by coord --
        paired with `_toast_port_captures` (called with the snapshot taken
        just before whatever step might have changed it) to detect a
        capture/retake the same way `_advance_ai_turn` already detects a
        sinking: diff a before/after snapshot around the step, rather than
        threading a callback through `tla.production.handle_port_capture`
        (a pure game-logic function with no UI awareness)."""
        board = self.game_state.board
        coords = board.ports_for(PLAYER_A) + board.ports_for(PLAYER_B)
        return {coord: board.get_tile(coord).port_display_owner for coord in coords}

    def _toast_port_captures(self, before: dict[AxialCoord, PlayerId | None]) -> None:
        """Fires a "<port name> captured by <ship>!" toast (or "retaken by",
        if the port's original owner -- `Tile.port_owner`, fixed at map
        generation -- just took it back) for every port whose
        `port_display_owner` differs from `before`'s snapshot of it. The
        ship credited is whoever now occupies that hex -- by the time
        control changes at all (see `handle_port_capture`), that's always
        the ship that triggered it."""
        board = self.game_state.board
        for coord, previous_owner in before.items():
            tile = board.get_tile(coord)
            if tile is None or tile.port_display_owner == previous_owner:
                continue
            name = tile.port_name or "Port"
            verb = "retaken" if tile.port_display_owner == tile.port_owner else "captured"
            occupant = self.game_state.ship_at(coord)
            segments = [(f"{name} {verb}", MESSAGE_TEXT_COLOR)]
            if occupant is not None:
                segments.append((" by ", MESSAGE_TEXT_COLOR))
                segments.append((self._ship_label(occupant), self._ship_color(occupant.owner)))
            segments.append(("!", MESSAGE_TEXT_COLOR))
            self._toasts.append(Toast(segments=segments, remaining=TOAST_SECONDS))

    def _hp_snapshot(self) -> dict[int, tuple[int, int]]:
        """Every living ship's (current_hp, max_hp), keyed by id -- paired
        with `_toast_completed_repairs` around `run_production` (the only
        place a ship's HP can increase -- see `tla.production.
        run_production`'s in-port repair) to fire a toast exactly when a
        ship crosses from damaged to fully healed, the same before/after
        diff pattern already used for sinks (`_advance_ai_turn`) and port
        captures (`_port_controller_snapshot`)."""
        stats = self.game_state.config.ship_stats.stats
        return {s.id: (s.current_hp, stats[s.kind].hp) for s in self.game_state.ships.values()}

    def _toast_completed_repairs(self, before: dict[int, tuple[int, int]]) -> None:
        """Fires a "<ship> fully repaired!" toast for every ship that was
        damaged in `before`'s snapshot and is now at full HP -- not for a
        ship still mid-repair (still damaged), and not on every turn it
        sits in port, only the one turn repair actually finishes (user's
        own framing: "so the user knows he can leave port"). A ship id
        with no `before` entry (freshly spawned this same production
        step) is skipped -- spawning at full HP is not a repair."""
        for ship in self.game_state.ships.values():
            prev = before.get(ship.id)
            if prev is None:
                continue
            prev_hp, max_hp = prev
            if prev_hp < max_hp and ship.current_hp >= max_hp:
                segments = [
                    (self._ship_label(ship), self._ship_color(ship.owner)),
                    (" fully repaired!", MESSAGE_TEXT_COLOR),
                ]
                self._toasts.append(Toast(segments=segments, remaining=TOAST_SECONDS))

    def _first_attack_on_display_player(
        self, entries: list[BattleLogEntry]
    ) -> tuple[AxialCoord, list[tuple[str, tuple]]] | None:
        """The (hex, message) for the first `entries` battle where the
        *watching human's own* ship (see `_display_player`) is the
        defender -- None if none qualify. Only the defender side, never
        the attacker: during the AI's own turn only AI ships move, so any
        battle it starts necessarily has an AI ship as attacker -- the
        display player's ship, if involved at all, is always the one
        getting hit. Deduplicated by `_attack_paused_ship_ids` the same
        way `_toast_new_attacks` dedupes toasts, but tracked separately:
        this only ever fires for the display player's own ship, a strict
        subset of what gets toasted, so the two sets naturally diverge."""
        display_player = self._display_player()
        for entry in entries:
            if entry.defender_owner != display_player:
                continue
            if entry.defender_id in self._attack_paused_ship_ids:
                continue
            self._attack_paused_ship_ids.add(entry.defender_id)
            attacker_label = self._label_for(entry.attacker_kind, entry.attacker_display_number)
            defender_kind_label = entry.defender_kind.value.replace("_", " ").title()
            segments = [
                (attacker_label, self._ship_color(entry.attacker_owner)),
                (f" attacks your {defender_kind_label}!", MESSAGE_TEXT_COLOR),
            ]
            return entry.battle_hex, segments
        return None

    def _posture_snapshot(self) -> dict[PlayerId, dict]:
        """Both players' current global-layer posture (see
        `tla.ai.global_strategy`), for `ReplayWriter.write_half_turn`/
        `write_final`'s optional `posture` param -- filters out `None`
        (a human-controlled or not-yet-planned-for player), the same
        omit-if-absent shape `task_forces` already uses there."""
        snapshots = {
            player: self.ai_policy.posture_snapshot_for(player) for player in (PLAYER_A, PLAYER_B)
        }
        return {player: snapshot for player, snapshot in snapshots.items() if snapshot is not None}

    def _enemy_belief_snapshot(self) -> dict[PlayerId, dict]:
        """Both players' current `EnemyModel` belief (see
        `EnemyModel.belief_snapshot`), for `ReplayWriter.write_half_turn`/
        `write_final`'s optional `enemy_beliefs` param -- same
        omit-if-absent filtering `_posture_snapshot` already uses, plus
        the `self.log_enemy_beliefs` opt-in gate itself (empty, same as
        omitted, unless --log-enemy-beliefs was passed)."""
        if not self.log_enemy_beliefs:
            return {}
        snapshots = {
            player: self.ai_policy.enemy_belief_snapshot_for(player) for player in (PLAYER_A, PLAYER_B)
        }
        return {player: snapshot for player, snapshot in snapshots.items() if snapshot is not None}

    def _end_movement_phase(self) -> None:
        """End the current player's movement phase -- the shared path for
        the human's Enter key, the turn timer expiring, and an AI's turn
        finishing. First gives `mover` a chance to fill any of their own
        eligible (dry-dock-free) ports (see `tla.production.
        eligible_ports_for_choice`): an AI mover auto-decides immediately
        via `tla.production.auto_choose_production` (no prompt, no
        strategy yet -- see that function's own docstring) and proceeds;
        a human mover instead gets a modal picker, one eligible port at a
        time (see `_advance_production_prompt`/`_resolve_production_
        prompt`), with everything below deferred until they've all been
        addressed (a decision, or an explicit skip). Choosing only ever
        sets `PortProduction.current_choice` -- the actual points/spawn
        math still runs on its own normal cadence inside
        `_continue_end_movement_phase`'s own `turn_manager.
        end_movement_phase()` call, same as before this existed."""
        mover = self.game_state.current_player
        if self.game_state.config.player_kinds.get(mover) == "ai":
            auto_choose_production(self.game_state, mover)
            self._continue_end_movement_phase()
            return
        self._close_port_panel()
        self.pending_production_ports = eligible_ports_for_choice(self.game_state, mover)
        self._advance_production_prompt()

    def _advance_production_prompt(self) -> None:
        """Called once up front (possibly finding nothing pending at all --
        the common case, since most ports already have a kind chosen and
        just sit accumulating points) and again each time
        `_resolve_production_prompt` drains one port off the front of
        `pending_production_ports`. Falls through to the real, deferred
        `_continue_end_movement_phase` the instant none remain."""
        if self.pending_production_ports:
            return  # the picker for pending_production_ports[0] is now showing -- see on_draw
        self._continue_end_movement_phase()

    def _resolve_production_prompt(self, kind: ShipKind | None) -> None:
        """Handles the currently-showing picker's port -- `kind=None` means
        the player explicitly skipped it for now (see on_key_press's
        Escape handling and the picker's own Skip slot); any other value
        commits that port's dry dock to building it (see
        `tla.production.choose_production`)."""
        port = self.pending_production_ports.pop(0)
        if kind is not None:
            choose_production(self.game_state, self.game_state.current_player, port, kind)
        self._advance_production_prompt()

    def _continue_end_movement_phase(self) -> None:
        """The real phase-ending logic, deferred behind
        `_end_movement_phase`'s own production-choice gating above. If
        this is the *second* mover (MOVE_B) ending, a full turn's worth of
        battles is now complete, so the after-action report is shown first
        (see _dismiss_turn_report); the actual phase transition -- which
        runs production and resets turn_stats -- is deferred until it's
        dismissed, so the report still has the turn's real numbers to
        read. Ending the first mover's (MOVE_A) phase has nothing to
        report yet and proceeds immediately, as before."""
        mover = self.game_state.current_player
        if self.game_state.config.player_kinds.get(mover) != "ai":
            # A human mover's attacks never run through NaivePolicy.
            # plan_movement, so nothing would otherwise call this on their
            # behalf -- see reconcile_defender_belief's own docstring for
            # the real bug (game89) this closes. An AI mover already gets
            # this below, as the last step of its own plan_movement call;
            # calling it again here for an AI mover would double-process
            # its own battle_log entries.
            self.ai_policy.reconcile_defender_belief(self.game_state, mover)
        # Recorded here, before either branch below runs, so phase/
        # current_player/turn_stats still reflect the half-turn that just
        # finished -- the MOVE_B branch doesn't mutate game_state itself
        # (it only defers to _dismiss_turn_report), so this is correct
        # and sufficient for both branches. Always runs, --replay or not
        # -- see self.replay_writer's own init comment.
        self.replay_writer.write_half_turn(
            self.game_state,
            phase=self.game_state.phase,
            player=self.game_state.current_player,
            task_forces=self.ai_policy.task_forces_for(PLAYER_A) + self.ai_policy.task_forces_for(PLAYER_B),
            posture=self._posture_snapshot(),
            enemy_beliefs=self._enemy_belief_snapshot(),
        )
        # Same "before battle_log is cleared" reasoning as the replay write
        # above -- see _record_turn_sunk_hexes.
        self._record_turn_sunk_hexes()
        if self.game_state.phase == TurnPhase.MOVE_B:
            self.pending_turn_report = True
            return
        self.turn_manager.end_movement_phase()
        self._maybe_start_ai_turn()

    def _record_turn_sunk_hexes(self) -> None:
        """Merge every sinking in `game_state.battle_log` (half-turn-
        scoped -- cleared by the `TurnManager.end_movement_phase` call
        this always runs just before, in `_end_movement_phase`) into
        `_current_turn_sunk`, keyed by hex and valued by the sunk ship's
        owner. Called once per half-turn, so a full turn's worth (both
        movement phases) accumulates before `_dismiss_turn_report` merges
        it into `_sunk_marks` for display -- see that method and
        `_draw_sunk_crossbars`.

        Also tallies `_ships_lost` (whole-game cumulative, for the
        scoreboard -- see _draw_scoreboard): each sunk flag is its own
        ship, so (unlike `_current_turn_sunk`'s per-hex `owners` set,
        which only needs to know *which* sides lost something there for
        coloring) attacker and defender sinking in the same round are
        counted separately, not deduplicated."""
        for entry in self.game_state.battle_log:
            owners: set[PlayerId] = set()
            if entry.attacker_sunk:
                owners.add(entry.attacker_owner)
                self._ships_lost[entry.attacker_owner] += 1
            if entry.defender_sunk:
                owners.add(entry.defender_owner)
                self._ships_lost[entry.defender_owner] += 1
            if not owners:
                continue
            self._current_turn_sunk.setdefault(entry.battle_hex, set()).update(owners)

    def _dismiss_turn_report(self) -> None:
        self.pending_turn_report = False
        # Every existing mark fades a step first -- including ones from
        # the turn just ending, so a mark isn't visible at full strength
        # for two turns in a row -- then what just accumulated in
        # _current_turn_sunk (both halves of the turn now ending) is
        # merged in as fresh, full-opacity marks, overwriting a fading
        # mark at the same hex rather than compounding with it (a new
        # sinking there is a new event, not a continuation of the old
        # one). See _draw_sunk_crossbars for the actual drawing.
        for mark in self._sunk_marks.values():
            mark.opacity -= SUNK_MARK_FADE_PER_TURN
        self._sunk_marks = {h: m for h, m in self._sunk_marks.items() if m.opacity > 0}
        for hex_coord, owners in self._current_turn_sunk.items():
            self._sunk_marks[hex_coord] = SunkMark(owners=owners)
        self._current_turn_sunk = {}
        before_hp = self._hp_snapshot()
        self.turn_manager.end_movement_phase()  # runs both players' production -- see tla.production.run_production
        self._toast_completed_repairs(before_hp)
        self._toast_blocked_production()
        self._maybe_start_ai_turn()

    def _toast_blocked_production(self) -> None:
        """Fires a one-time "New <kind> ready at <port> -- blocked until
        it's cleared!" toast the moment a port's fully-funded ship can't
        actually launch because a friendly ship is sitting on the hex
        (see `tla.production.PortStatus.build_ready_blocked`) -- both
        sides, not just the watching human's own, same reasoning as
        `_toast_completed_repairs`/`_toast_port_captures`: port
        production is never secret in this game (either player can
        already spy on any port, friendly or enemy -- see
        `tla.production.port_status`), so there's nothing to hide here
        either. `_production_blocked_notified` is rebuilt fresh every
        call so a port stops being tracked (and a *future* occurrence
        fires again) the instant it's no longer blocked -- the ship
        leaves and it actually launches, or the player chooses something
        else."""
        gs = self.game_state
        still_blocked: set[AxialCoord] = set()
        for player in (PLAYER_A, PLAYER_B):
            for port in gs.board.controlled_ports_for(player):
                status = port_status(gs, port)
                if status is None or not status.build_ready_blocked:
                    continue
                still_blocked.add(port)
                if port in self._production_blocked_notified:
                    continue
                tile = gs.board.get_tile(port)
                port_label = tile.port_name if tile is not None and tile.port_name else "the port"
                segments = [
                    ("New ", MESSAGE_TEXT_COLOR),
                    (SHIP_ABBREVIATIONS[status.building], self._ship_color(player)),
                    (f" ready at {port_label} -- blocked until it's cleared!", MESSAGE_TEXT_COLOR),
                ]
                self._toasts.append(Toast(segments=segments, remaining=TOAST_SECONDS))
        self._production_blocked_notified = still_blocked

    def on_resize(self, width: int, height: int) -> None:
        # Keep the camera's current position -- only the viewport/projection
        # need to match the new window size, so panning isn't reset.
        self.camera.match_window(position=False)
        self.ui_camera.match_window(position=True)
        if SCALE_TO_WINDOW:
            self._refit_zoom_to_window(width, height)
        else:
            self._grow_zoom_to_fill_window(width, height)

    def _fit_zoom(self, width: int, height: int) -> float | None:
        """The zoom level that shows the whole map with neither axis
        cropped (contain, as opposed to _grow_zoom_to_fill_window's own
        cover) -- `None` if the board has no real extent yet. Recomputed
        fresh from *current* width/height each call (not cached), so it
        tracks a live resize the same way web/js/render.js's own
        fitScale() does -- shared by _refit_zoom_to_window and
        on_mouse_drag's own pan-floor check below, so the two can never
        disagree about where that floor actually is."""
        min_x, min_y, max_x, max_y = self._board_pixel_bounds
        natural_width = max_x - min_x
        natural_height = max_y - min_y
        if natural_width <= 0 or natural_height <= 0:
            return None
        return min(width / natural_width, height / natural_height)

    def _refit_zoom_to_window(self, width: int, height: int) -> None:
        """SCALE_TO_WINDOW's own resize behavior -- unlike
        _grow_zoom_to_fill_window (cover: only ever zooms in, map always
        at least fills the frame, cropping whichever axis overflows),
        this is contain: always re-fit to *exactly* the zoom level that
        shows the whole map with neither axis cropped (recentering too,
        since at that exact zoom there's only one position that does
        that) -- matches web/js/render.js's own refit(), same reasoning."""
        fit_zoom = self._fit_zoom(width, height)
        if fit_zoom is None:
            return
        min_x, min_y, max_x, max_y = self._board_pixel_bounds
        self.camera.zoom = fit_zoom
        self.camera.position = ((min_x + max_x) / 2, (min_y + max_y) / 2)

    def _grow_zoom_to_fill_window(self, width: int, height: int) -> None:
        """If the window has grown past the map's natural size at the
        current zoom, zoom in just enough that the map keeps filling the
        frame -- otherwise a bigger window just reveals more blank canvas
        around the same content, and the player has to zoom/pan manually
        to compensate (which is exactly the reported annoyance).

        Never zooms *out* on a resize: a map that needs panning to see in
        full at its native size (see app.py's initial window sizing,
        which deliberately never shrinks hexes to force a big map to fit
        on screen) keeps that behavior unchanged, and a deliberate manual
        zoom-in the player already made is never undone by an incidental
        resize.
        """
        min_x, min_y, max_x, max_y = self._board_pixel_bounds
        natural_width = max_x - min_x
        natural_height = max_y - min_y
        if natural_width <= 0 or natural_height <= 0:
            return
        cover_zoom = max(width / natural_width, height / natural_height)
        self.camera.zoom = max(self.camera.zoom, min(cover_zoom, MAX_ZOOM))

    def on_key_press(self, symbol: int, modifiers: int) -> None:
        if self.intro_open:
            # Checked before even help_open -- the welcome screen is the
            # very first thing a training-mode player should see, and any
            # key dismisses it (no toggle key, no page-switching, unlike
            # help_open just below).
            self.intro_open = False
            return
        if self.help_open:
            # H always wins, even over itself -- so H reliably closes
            # what H opened, same as Escape. Page-switching reuses the
            # pan keys (Left/Right/A/D) and Tab -- panning has nothing to
            # do while this overlay covers the whole window, so there's
            # no conflict to worry about.
            if symbol in (arcade.key.H, arcade.key.ESCAPE):
                self.help_open = False
            elif symbol in (arcade.key.RIGHT, arcade.key.D, arcade.key.TAB):
                self.help_page = (self.help_page + 1) % HELP_PAGE_COUNT
            elif symbol in (arcade.key.LEFT, arcade.key.A):
                self.help_page = (self.help_page - 1) % HELP_PAGE_COUNT
            return
        if self.ship_details_open is not None:
            # Same "pure reference material" reasoning as help_open just
            # above -- Up/W and Down/S scroll (reusing the pan keys,
            # which have nothing to do while this covers the window) and
            # Escape closes; any other key is ignored rather than closing,
            # same convention as help_open's own page-switch keys.
            if symbol == arcade.key.ESCAPE:
                self.ship_details_open = None
            elif symbol in (arcade.key.UP, arcade.key.W):
                self._scroll_ship_details(-1)
            elif symbol in (arcade.key.DOWN, arcade.key.S):
                self._scroll_ship_details(1)
            return
        if symbol == arcade.key.H:
            # Deliberately checked before every pending_*/winner/battle
            # guard below -- help is pure reference material with no
            # game-state interaction, so there's no reason it shouldn't
            # interrupt (and, since nothing here mutates anything,
            # cleanly resume back into) whatever else is going on.
            self.help_open = True
            return
        if self.game_state.winner is not None:
            if symbol == arcade.key.R:
                self._open_review()
            return
        if self.pending_surrender:
            # Confirming is deliberately narrow -- only Y does it, since
            # surrender is final (sets game_state.winner outright) and
            # Enter in particular is muscle-memory for ending a turn, not
            # something that should ever double as "yes, I surrender".
            # Canceling is the opposite: ANY other key works, same "any
            # key dismisses" convention every other pending_* overlay
            # uses -- otherwise a player who presses something other than
            # exactly N/Escape (reasonably expecting that to back out, as
            # it would everywhere else in this game) is stuck looking at
            # a dialog with no apparent way out, not actually a frozen
            # game but indistinguishable from one.
            if symbol == arcade.key.Y:
                self._confirm_surrender()
            else:
                self.pending_surrender = False
            return
        if self.sunk_message is not None:
            # Checked BEFORE the _ai_turn_iter guard below: a sink during
            # the AI's own turn (see _advance_ai_turn) pauses draining and
            # sets this with _ai_turn_iter still non-None -- if the guard
            # ran first, the human could never dismiss it and the game
            # would be stuck. A human-driven sink (_conclude_battle) only
            # ever happens with _ai_turn_iter already None, so this
            # ordering is safe for both cases.
            self.sunk_message = None
            return
        if self.pending_attack_hex is not None:
            # Same ordering reasoning as sunk_message just above -- set
            # during the AI's own turn with _ai_turn_iter still non-None.
            self.pending_attack_hex = None
            self.pending_attack_message = None
            return
        if self.pending_training_messages:
            # Same ordering reasoning as sunk_message/pending_attack_hex
            # above -- a ship can be newly sighted during the AI's own
            # turn (see _update_spotted_ships, called from on_update
            # unconditionally), with _ai_turn_iter still non-None.
            self.pending_training_messages.pop(0)
            return
        if self._ai_turn_iter is not None:
            return  # an AI seat's paced turn is playing out -- not the human's input to give
        if self.pending_turn_report:
            self._dismiss_turn_report()
            return
        if self.pending_sub_contact:
            self.pending_sub_contact = False
            self._resolve_battle_round()
            return
        if self.pending_production_ports:
            # Deliberately narrow, same reasoning as pending_surrender
            # above -- this is a real decision with consequences (nothing
            # gets built this turn if skipped), not an inert banner any
            # key should dismiss. Only Escape explicitly skips; picking a
            # kind is a picker-slot click (see on_mouse_press) only.
            if symbol == arcade.key.ESCAPE:
                self._resolve_production_prompt(None)
            return
        if self.active_battle is not None:
            if symbol == arcade.key.ENTER:
                self._resolve_battle_round()
            elif symbol == arcade.key.ESCAPE:
                self._conclude_battle(retreated=True)
            return

        if symbol in _PAN_KEYS:
            if not SCALE_TO_WINDOW:
                self._held_pan_keys.add(symbol)
        elif symbol == arcade.key.F11:
            self.window.set_fullscreen(not self.window.fullscreen)
        elif symbol == arcade.key.ESCAPE:
            if self.window.fullscreen:
                self.window.set_fullscreen(False)
            elif self.drag_ship is not None:
                self._abort_drag()
            elif self.selected_port is not None:
                self._close_port_panel()
        elif symbol in (arcade.key.PLUS, arcade.key.EQUAL, arcade.key.NUM_ADD):
            self._zoom_toward_screen_point(self.window.width / 2, self.window.height / 2, ZOOM_STEP)
        elif symbol in (arcade.key.MINUS, arcade.key.NUM_SUBTRACT):
            self._zoom_toward_screen_point(self.window.width / 2, self.window.height / 2, 1 / ZOOM_STEP)
        elif symbol == arcade.key.KEY_0:
            self.camera.zoom = 1.0
        elif symbol == arcade.key.ENTER:
            self._abort_drag()
            self._close_port_panel()
            self._end_movement_phase()
        elif symbol == arcade.key.T:
            self._toggle_hovered_submarine()
        elif symbol == arcade.key.Q:
            self._maybe_open_surrender_confirm()

    def on_key_release(self, symbol: int, modifiers: int) -> None:
        self._held_pan_keys.discard(symbol)

    def _toggle_hovered_submarine(self) -> None:
        """T toggles surfaced/submerged for whichever of your own submarines
        is under the cursor -- independent of the drag-to-move gesture,
        since there's no natural pause in a press-drag-release move to
        squeeze a key press into otherwise."""
        ship = self._hovered_ship
        if ship is None or ship.kind != ShipKind.SUBMARINE or ship.owner != self.game_state.current_player:
            return
        stats = self.game_state.config.ship_stats.stats[ship.kind]
        try:
            toggle_submarine_state(ship, stats)
        except ValueError:
            return
        if self.drag_ship is ship:
            self._abort_drag()

    def _maybe_open_surrender_confirm(self) -> None:
        """Opens the "Surrender?" confirmation -- from the Q key or a
        click on the scoreboard's white-flag icon (see on_key_press/
        on_mouse_press, its two callers). Owns every real precondition
        itself, rather than trusting each call site's own surrounding
        guards, since the flag-icon click reaches this well before
        on_mouse_press's usual winner/pending_*/ai_turn_iter checks:
        a no-op if the game's already over, anything else is currently
        pending (a modal, an active battle, or the AI's own paced turn
        playing out), or -- the real point -- the current mover's seat
        isn't human-controlled (there's no seat to surrender on the
        other player's behalf, and no sense asking during their own
        turn)."""
        gs = self.game_state
        if (
            gs.winner is not None
            or self.sunk_message is not None
            or self.pending_attack_hex is not None
            or self._ai_turn_iter is not None
            or self.pending_turn_report
            or self.pending_sub_contact
            or self.pending_production_ports
            or self.active_battle is not None
        ):
            return
        if gs.config.player_kinds.get(gs.current_player) != "human":
            return
        self.pending_surrender = True

    def _confirm_surrender(self) -> None:
        """The current mover concedes outright -- same final, instant
        effect as an elimination win (see `GameState.winner`'s own
        docstring: once set, it's never un-set), just player-initiated
        instead of rules-triggered. The opponent is declared the winner
        regardless of the board's actual state."""
        self.pending_surrender = False
        surrendering = self.game_state.current_player
        self.game_state.winner = PLAYER_B if surrendering == PLAYER_A else PLAYER_A

    def on_mouse_press(self, x: int, y: int, button: int, modifiers: int) -> None:
        if self.intro_open:
            # Same ordering reasoning as on_key_press's own intro_open
            # check -- must win over the help_open click-dismiss just
            # below, and everything else.
            self.intro_open = False
            return
        if self.help_open:
            # A click anywhere closes it, same "click dismisses" feel as
            # every other overlay -- nothing underneath should be
            # reachable while the whole window is dimmed, so this must be
            # the very first check, same reasoning as the H-key check at
            # the top of on_key_press.
            self.help_open = False
            return
        if self.ship_details_open is not None:
            # Same "any click closes" convention as help_open just above.
            self.ship_details_open = None
            return
        # Checked before the scoreboard-drag guard just below -- the flag
        # icon sits inside the scoreboard's own bounds, and must win over
        # starting a panel-drag there. _maybe_open_surrender_confirm owns
        # every real precondition (whose turn, whether that's safe right
        # now), so this can run unconditionally regardless of game-over/
        # pending-whatever state -- same reasoning as the scoreboard-drag
        # guard below, just for a click specifically on the flag.
        if button == arcade.MOUSE_BUTTON_LEFT and self._point_in_scoreboard_flag(x, y):
            self._maybe_open_surrender_confirm()
            return
        # Same reasoning as the flag check just above -- must win over
        # starting a panel-drag there too.
        if button == arcade.MOUSE_BUTTON_LEFT and self._point_in_scoreboard_toggle(x, y):
            self._scoreboard_collapsed = not self._scoreboard_collapsed
            return
        # The scoreboard's own "Details" row -- only reachable (and only
        # drawn, see _draw_scoreboard) while expanded. Unlike the flag/
        # toggle/drag checks just above and below, this one is NOT
        # unconditional: _turn_timer_paused() covers every blocking
        # modal with its own click-handling further down (the production
        # picker in particular -- its slot buttons can visually overlap
        # this same screen position), and a Details click swallowed here
        # instead of reaching that modal's own handling left a production
        # choice with no way to ever actually resolve it (every further
        # click just toggled this modal open/closed instead of hitting
        # the picker underneath).
        if (
            button == arcade.MOUSE_BUTTON_LEFT
            and not self._scoreboard_collapsed
            and not self._turn_timer_paused()
            and self._point_in_scoreboard_details_button(PLAYER_A, x, y)
        ):
            self.ship_details_open = PLAYER_A
            self._ship_details_scroll = 0
            return
        if (
            button == arcade.MOUSE_BUTTON_LEFT
            and not self._scoreboard_collapsed
            and not self._turn_timer_paused()
            and self._point_in_scoreboard_details_button(PLAYER_B, x, y)
        ):
            self.ship_details_open = PLAYER_B
            self._ship_details_scroll = 0
            return
        # Checked before every other guard below (even game-over) -- a UI
        # panel's own position is orthogonal to whatever else is going
        # on, and the user should always be able to drag it clear of
        # whatever it's obscuring, win screen included.
        if button == arcade.MOUSE_BUTTON_LEFT and self._point_in_scoreboard(x, y):
            self._dragging_scoreboard = True
            left, bottom, _width, _height = self._scoreboard_geometry()
            self._scoreboard_drag_offset = (x - left, y - bottom)
            return
        # Same reasoning as the scoreboard-drag guard just above -- only
        # while the timer is actually showing (self.turn_timer_remaining
        # is not None), since there's nothing visible to grab otherwise.
        if (
            button == arcade.MOUSE_BUTTON_LEFT
            and self.turn_timer_remaining is not None
            and self._point_in_turn_timer(x, y)
        ):
            self._dragging_turn_timer = True
            left, bottom, _width, _height = self._turn_timer_geometry()
            self._turn_timer_drag_offset = (x - left, y - bottom)
            return
        if self.game_state.winner is not None:
            return
        if self.pending_surrender:
            # A click only ever cancels (same reasoning as on_key_press --
            # confirming takes an explicit Y, nothing a click can send),
            # never confirms -- but it must do *that* much, or a player
            # who clicks the board instead of pressing N/Escape, same
            # reasonable instinct every other overlay in this game
            # rewards, finds nothing responds and the game looks frozen.
            self.pending_surrender = False
            return
        if self.sunk_message is not None:
            # See the matching comment in on_key_press for why this must
            # be checked before the _ai_turn_iter guard.
            self.sunk_message = None
            return
        if self.pending_attack_hex is not None:
            self.pending_attack_hex = None
            self.pending_attack_message = None
            return
        if self.pending_training_messages:
            # See the matching comment in on_key_press for why this must
            # be checked before the _ai_turn_iter guard.
            self.pending_training_messages.pop(0)
            return
        if self._ai_turn_iter is not None:
            return  # an AI seat's paced turn is playing out -- not the human's input to give
        if self.pending_turn_report:
            self._dismiss_turn_report()
            return
        if self.pending_sub_contact:
            self.pending_sub_contact = False
            self._resolve_battle_round()
            return
        if self.pending_production_ports:
            # Consumed either way (even a miss, or the wrong button) --
            # unlike most other pending_* overlays, a stray click must
            # never be mistaken for a decision here (see on_key_press's
            # own reasoning for why Escape alone, not any key, skips).
            if button == arcade.MOUSE_BUTTON_LEFT:
                index = self._production_picker_slot_at(x, y)
                if index is not None:
                    kind = PRODUCTION_PICKER_KINDS[index] if index < len(PRODUCTION_PICKER_KINDS) else None
                    self._resolve_production_prompt(kind)
            return
        if button != arcade.MOUSE_BUTTON_LEFT or self.active_battle is not None:
            return
        if self.selected_port is not None:
            # The panel is read-only (nothing to click -- see tla.production),
            # so any click within its bounds is simply consumed rather than
            # falling through to _start_drag, which would reinterpret it as
            # a click on whatever map hex happens to be underneath the
            # panel. Except when that hex holds the player's own movable
            # ship: the panel is drawn at a fixed screen position unrelated
            # to where the selected port actually sits on the map, so it
            # can coincidentally overlap an unrelated ship elsewhere on
            # screen -- a click meant to drag that ship must still win, or
            # the ship becomes stuck with no visible cause.
            if self._point_in_port_panel(x, y) and self._draggable_ship_at_screen_point(x, y) is None:
                return
        self._start_drag(x, y)

    def _draggable_ship_at_screen_point(self, screen_x: float, screen_y: float) -> Ship | None:
        """The current player's own ship at this screen position, if it
        still has movement left this turn -- i.e. exactly what a click
        there would start dragging (see _start_drag). Used by
        on_mouse_press to let such a click win over an open port panel's
        fixed-position bounds check."""
        gs = self.game_state
        world = self.camera.unproject((screen_x, screen_y))
        hex_coord = pixel_to_axial(world[0], world[1], self.hex_size)
        ship = gs.ship_at(hex_coord)
        if ship is not None and ship.owner == gs.current_player and ship.movement_remaining > 0:
            return ship
        return None

    def _open_port_panel(self, coord: AxialCoord) -> None:
        self.selected_port = coord

    def _close_port_panel(self) -> None:
        self.selected_port = None

    def _start_drag(self, screen_x: float, screen_y: float) -> None:
        gs = self.game_state
        world = self.camera.unproject((screen_x, screen_y))
        hex_coord = pixel_to_axial(world[0], world[1], self.hex_size)

        ship = gs.ship_at(hex_coord)
        if ship is not None and ship.owner == gs.current_player and ship.movement_remaining > 0:
            self._close_port_panel()
            self.drag_ship = ship
            self.drag_path = [hex_coord]
            self.range_preview = reachable_hexes(
                ship, gs, treat_as_open=self._hidden_submerged_sub_positions()
            )
            return

        tile = gs.board.get_tile(hex_coord)
        # Any port, friendly or enemy -- the panel itself is always
        # read-only (see _draw_port_panel/tla.production.port_status),
        # so there's no distinction to make here between "mine" and
        # "spying on theirs".
        if ship is None and tile is not None and tile.is_port and tile.port_display_owner is not None:
            if self.selected_port == hex_coord:
                self._close_port_panel()
            else:
                self._open_port_panel(hex_coord)
            return

        # Nothing grabbable here (no own ship with movement left, no
        # friendly port to open) -- left-drag pans instead. Only the left
        # button, since a right-button drag is awkward on a Mac trackpad;
        # the camera's own pan already does nothing once the whole map
        # already fits the window (see _zoom_toward_screen_point's own
        # MIN_ZOOM/SCALE_TO_WINDOW handling), so this harmlessly does
        # nothing until the player has actually zoomed in.
        self._close_port_panel()
        self._dragging = True

    def _extend_drag(self, screen_x: float, screen_y: float) -> None:
        world = self.camera.unproject((screen_x, screen_y))
        hex_coord = pixel_to_axial(world[0], world[1], self.hex_size)

        if hex_coord == self.drag_path[-1]:
            return
        if hex_coord in self.drag_path:
            # Dragging back over an already-drawn hex undoes the path back
            # to that point, rather than requiring a precise one-step undo.
            index = self.drag_path.index(hex_coord)
            self.drag_path = self.drag_path[: index + 1]
            return
        trial_path = self.drag_path + [hex_coord]
        try:
            # The newest hex is only provisionally the end of the drag --
            # the player may keep going -- so a friendly-occupied hex is
            # tolerated here even though it could never actually be the
            # final stop; _commit_drag's move call enforces that for real.
            # treat_as_open likewise previews a hidden submerged sub's hex
            # as if it were empty, so its exact location can't be inferred
            # from where the drag would otherwise refuse to extend --
            # _commit_drag snaps the committed path back to the real thing.
            validate_path(
                self.drag_ship,
                trial_path,
                self.game_state,
                allow_passthrough_final=True,
                treat_as_open=self._hidden_submerged_sub_positions(),
            )
        except ValueError:
            return
        self.drag_path = trial_path

    def _hidden_submerged_sub_positions(self) -> frozenset[AxialCoord]:
        """Positions of enemy submerged submarines currently hidden by fog
        of war. Used only to make the drag preview (range highlight and
        incremental path validation) behave as if those hexes were empty,
        so their exact location can't be deduced from where movement would
        otherwise be blocked -- the actual committed move is snapped back
        to reality by `_truncate_path_at_first_hidden_sub`. Empty if fog of
        war is disabled, since then nothing is hidden in the first place."""
        gs = self.game_state
        if not gs.config.fow.enabled:
            return frozenset()
        return frozenset(
            s.position
            for s in gs.ships.values()
            if s.owner != gs.current_player and s.kind == ShipKind.SUBMARINE and not s.surfaced
        )

    def _truncate_path_at_first_hidden_sub(self, ship: Ship, path: list[AxialCoord]) -> list[AxialCoord]:
        """If the drawn `path` runs through or ends on a hex holding a
        submerged enemy submarine -- hidden during the drag preview, see
        `_hidden_submerged_sub_positions` -- truncate it at the first one
        encountered: the player couldn't see it coming, so their ship
        makes contact and stops (triggering a battle) there instead of
        sailing straight through to wherever they actually aimed."""
        gs = self.game_state
        if not gs.config.fow.enabled:
            return path
        for i in range(1, len(path)):
            occupant = gs.ship_at(path[i])
            if (
                occupant is not None
                and occupant.owner != ship.owner
                and occupant.kind == ShipKind.SUBMARINE
                and not occupant.surfaced
            ):
                return path[: i + 1]
        return path

    def _commit_drag(self) -> None:
        ship = self.drag_ship
        path = self.drag_path
        self._abort_drag()
        if ship is None or len(path) < 2:
            return
        path = self._truncate_path_at_first_hidden_sub(ship, path)

        if self.game_state.ship_at(path[-1]) is not None:
            try:
                defender = begin_engagement(ship, path, self.game_state)
            except ValueError:
                return
            self._start_battle(ship, defender)
        else:
            before_ports = self._port_controller_snapshot()
            try:
                # Captures a port and ends the game on the spot if that
                # completes total port control -- see move_ship_along_path.
                move_ship_along_path(ship, path, self.game_state)
            except ValueError:
                return
            self._toast_port_captures(before_ports)

    def _abort_drag(self) -> None:
        self.drag_ship = None
        self.drag_path = []
        self.range_preview = {}

    def _start_battle(self, attacker: Ship, defender: Ship) -> None:
        self.active_battle = ActiveBattle(attacker=attacker, defender=defender)
        if defender.kind == ShipKind.SUBMARINE and not defender.surfaced:
            # First contact with a submerged sub: pause for acknowledgment
            # before the first round -- which always happens the instant
            # contact is made (see battle.run_battle) -- deals any damage,
            # so the player has a moment to register what's going on
            # instead of seeing the reveal and the outcome simultaneously.
            # Dismissed by any key/click, see on_key_press/on_mouse_press.
            self.pending_sub_contact = True
            return
        self._resolve_battle_round()

    def _resolve_battle_round(self) -> None:
        play_sound("attack", self.game_state.config.sound)
        battle = self.active_battle
        round_result = resolve_round(battle.attacker, battle.defender, self.game_state)
        battle.rounds.append(round_result)
        if round_result.attacker_sunk or round_result.defender_sunk:
            self._conclude_battle(retreated=False)

    def _conclude_battle(self, retreated: bool) -> None:
        battle = self.active_battle
        attacker, defender = battle.attacker, battle.defender
        self.sunk_message = self._sunk_message(attacker, defender)
        if self.sunk_message is not None:
            play_sound("sink", self.game_state.config.sound)
            self._spawn_explosion(defender.position)  # battle_hex -- see resolve_round
        if defender.is_sunk and self._hovered_ship is defender:
            self._hovered_ship = None
        if attacker.is_sunk and self._hovered_ship is attacker:
            self._hovered_ship = None
        # Removes sunk ship(s), repositions a surviving attacker (which may
        # capture a port), and refreshes game_state.winner -- see
        # tla.battle.apply_battle_outcome. A pure retreat is a no-op here.
        before_ports = self._port_controller_snapshot()
        apply_battle_outcome(self.game_state, attacker, defender)
        self._toast_port_captures(before_ports)
        self.active_battle = None

    def _sunk_message(self, attacker: Ship, defender: Ship) -> list[tuple[str, tuple]] | None:
        if attacker.is_sunk and defender.is_sunk:
            return [
                (self._ship_label(attacker), self._ship_color(attacker.owner)),
                (" and ", MESSAGE_TEXT_COLOR),
                (self._ship_label(defender), self._ship_color(defender.owner)),
                (" both sunk!", MESSAGE_TEXT_COLOR),
            ]
        if attacker.is_sunk:
            return [(self._ship_label(attacker), self._ship_color(attacker.owner)), (" sunk!", MESSAGE_TEXT_COLOR)]
        if defender.is_sunk:
            return [(self._ship_label(defender), self._ship_color(defender.owner)), (" sunk!", MESSAGE_TEXT_COLOR)]
        return None

    def on_mouse_release(self, x: int, y: int, button: int, modifiers: int) -> None:
        if button == arcade.MOUSE_BUTTON_LEFT:
            if self._dragging_scoreboard:
                self._dragging_scoreboard = False
                return
            if self._dragging_turn_timer:
                self._dragging_turn_timer = False
                return
            if self._dragging:
                self._dragging = False
                return
            self._commit_drag()

    def on_mouse_drag(self, x: int, y: int, dx: int, dy: int, buttons: int, modifiers: int) -> None:
        if self._dragging_scoreboard:
            ox, oy = self._scoreboard_drag_offset
            self._scoreboard_pos = (x - ox, y - oy)
            return
        if self._dragging_turn_timer:
            ox, oy = self._turn_timer_drag_offset
            self._turn_timer_pos = (x - ox, y - oy)
            return
        if self._dragging:
            # A no-op at (or past) the zoom-out floor -- the whole map is
            # already on screen then, so there's nothing for panning to
            # reveal; same reasoning as web/js/render.js's own pan().
            fit_zoom = self._fit_zoom(self.window.width, self.window.height)
            if fit_zoom is None or self.camera.zoom > fit_zoom:
                cx, cy = self.camera.position
                zoom = self.camera.zoom
                self.camera.position = (cx - dx / zoom, cy - dy / zoom)
        if self.drag_ship is not None:
            self._extend_drag(x, y)
        self._update_hover(x, y)

    def on_mouse_motion(self, x: int, y: int, dx: int, dy: int) -> None:
        self._update_hover(x, y)

    def _update_hover(self, screen_x: float, screen_y: float) -> None:
        self._mouse_screen_pos = (screen_x, screen_y)
        world = self.camera.unproject((screen_x, screen_y))
        hex_coord = pixel_to_axial(world[0], world[1], self.hex_size)
        gs = self.game_state
        ship = gs.ship_at(hex_coord)
        if ship is not None and ship.owner != self._display_player():
            visible = self._visible_hexes()
            if visible is not None and not self._is_ship_visible(ship, visible):
                ship = None  # hidden by fog of war -- no tooltip, no "T" toggle target
        self._hovered_ship = ship
        # Ports are static map terrain, not fog-of-war-gated like ships --
        # a port's name/owner is common knowledge to both players.
        tile = gs.board.get_tile(hex_coord) if ship is None else None
        self._hovered_port = hex_coord if tile is not None and tile.is_port else None
        # Training mode only -- outside it, only a port is worth a
        # tooltip (plain land/sea needs no explanation to someone who
        # already knows the rules).
        self._hovered_terrain_tile = (
            hex_coord
            if tile is not None and not tile.is_port and gs.config.training.enabled
            else None
        )

    def _is_ship_visible(self, ship: Ship, visible_hexes: set[AxialCoord]) -> bool:
        """Whether an enemy `ship` should currently be shown, given fog of
        war is enabled (`visible_hexes` is `_display_player`'s vision). The
        one exception to the normal fog rules (including the
        submerged-submarine override -- see tla.fow.is_hidden): a ship
        currently being fought is always shown, since direct combat
        contact is the only way to spot a submerged sub in the first
        place."""
        if self.active_battle is not None and ship is self.active_battle.defender:
            return True
        return not is_hidden(self._display_player(), ship, visible_hexes)

    def _display_player(self) -> PlayerId:
        """Whose fog-of-war perspective the screen should currently show.
        Normally whoever's turn it is (`current_player`) -- correct for
        two-human hotseat play, where the screen always represents
        whichever player is at the keyboard right now. But while an AI
        seat is playing out its own turn, `current_player` is the AI, and
        showing *its* vision would hand the watching human a free look at
        everything the AI can see -- including ships fog of war would
        otherwise hide from them. Whenever exactly one seat is
        human-controlled, that seat's own vision is used instead,
        regardless of whose turn it technically is."""
        gs = self.game_state
        human_players = [p for p, kind in gs.config.player_kinds.items() if kind == "human"]
        if len(human_players) == 1:
            return human_players[0]
        return gs.current_player

    def _visible_hexes(self) -> set[AxialCoord] | None:
        """`_display_player`'s fog-of-war vision, or None if fog of war is
        disabled -- in which case callers should treat everything as
        visible."""
        gs = self.game_state
        if not gs.config.fow.enabled:
            return None
        return visible_hexes_for(gs, self._display_player())

    def _ship_label(self, ship: Ship) -> str:
        return self._label_for(ship.kind, ship.display_number)

    def _label_for(self, kind: ShipKind, display_number: int) -> str:
        """The short "<kind abbreviation><number>" callsign used in every
        message this UI shows (toasts, sunk overlay, battle banner) --
        e.g. "BB1" -- user's own shorthand from play-testing sessions.
        `display_number` (see `Ship.display_number`) counts separately
        per (owner, kind) pair -- Player A's battleships are 1, 3, 5...
        and Player B's are 2, 4, 6..., independently of every other kind
        -- not the ship's own globally-unique `id`. Which side a ship
        belongs to is conveyed by color (`_ship_color`), not by spelling
        out "Player A"/"Player B" in the text itself."""
        return f"{SHIP_ABBREVIATIONS[kind]}{display_number}"

    def _ship_color(self, owner: PlayerId) -> tuple:
        return PLAYER_COLORS[owner]

    def _sunk_message_for(self, sunk: list[tuple[int, PlayerId, ShipKind]]) -> list[tuple[str, tuple]]:
        """Same "<ship> sunk!" / "<ship> and <ship> both sunk!" phrasing as
        `_sunk_message`, but built from bare (display_number, owner,
        kind) tuples rather than live Ship objects -- used for a sink
        discovered during the AI's own turn (see `_advance_ai_turn`),
        where the ships involved are already gone from `game_state.ships`
        by the time it's noticed, so their own `display_number` has to be
        captured ahead of time rather than looked up here. Returns
        colored text segments -- see `_draw_text_line`."""
        labels = [
            (self._label_for(kind, display_number), self._ship_color(owner))
            for display_number, owner, kind in sunk
        ]
        if len(labels) == 2:
            return [labels[0], (" and ", MESSAGE_TEXT_COLOR), labels[1], (" both sunk!", MESSAGE_TEXT_COLOR)]
        return [labels[0], (" sunk!", MESSAGE_TEXT_COLOR)]

    def _update_toasts(self, delta_time: float) -> None:
        """Age every current toast (spotted-ship or under-attack -- see
        `_update_spotted_ships`/`_advance_ai_turn`) and drop any that have
        faded out. Called once per frame regardless of what's producing
        toasts, so timing is smooth and independent of the AI's own
        (slower, paced) update cadence."""
        for toast in self._toasts:
            toast.remaining -= delta_time
        self._toasts = [t for t in self._toasts if t.remaining > 0]

    def _spawn_explosion(self, coord: AxialCoord) -> None:
        """Starts a new, fresh `Explosion` at `coord` -- called once per
        sunk-ship hex alongside the "sink" sound (see `_conclude_battle`/
        `_advance_ai_turn`, its only two callers, same as `play_sound`).
        `radii` is rolled fresh each time so repeated sinkings on nearby
        hexes don't look identical."""
        radii = tuple(
            random.uniform(EXPLOSION_MIN_RADIUS_FRACTION, EXPLOSION_MAX_RADIUS_FRACTION)
            for _ in range(EXPLOSION_POINTS)
        )
        self._explosions.append(Explosion(coord=coord, radii=radii, remaining=EXPLOSION_SECONDS))

    def _update_explosions(self, delta_time: float) -> None:
        """Age every current explosion and drop any that have finished --
        same pattern as `_update_toasts`, called every frame regardless of
        the AI's own slower pacing so the 2-3 second lifetime is real time,
        not AI-turn-pacing time."""
        for explosion in self._explosions:
            explosion.remaining -= delta_time
        self._explosions = [e for e in self._explosions if e.remaining > 0]

    def _update_spotted_ships(self) -> None:
        """Fire a one-time "<ship> spotted!" notification the moment an
        enemy ship is first seen in the display player's fog of war
        vision (never for a submerged submarine -- fow.is_hidden keeps
        those out of `visible` entirely regardless, so a combat reveal is
        the SUB CONTACT flow's job, not this one). No-op if fog of war is
        disabled -- there's no "first sighting" moment without it.

        Normally a plain, non-blocking Toast; in training mode, an
        expanded modal message instead (see pending_training_messages),
        queued so several ships spotted in the same tick (e.g. an AI's
        own move revealing more than one) each get their own turn to be
        read rather than overwriting one another."""
        gs = self.game_state
        if not gs.config.fow.enabled:
            return
        display_player = self._display_player()
        visible = visible_hexes_for(gs, display_player)
        known = self._known_enemy_ship_ids.setdefault(display_player, set())
        for ship in gs.ships.values():
            if ship.owner == display_player or ship.id in known:
                continue
            if is_hidden(display_player, ship, visible):
                continue
            known.add(ship.id)
            if gs.config.training.enabled:
                kind_name = ship.kind.value.replace("_", " ").title()
                self.pending_training_messages.append(
                    f"Enemy {kind_name} sighted! Hold the mouse over it (or tap it) to see its "
                    "hit points and other stats."
                )
            else:
                segments = [(self._ship_label(ship), self._ship_color(ship.owner)), (" spotted!", MESSAGE_TEXT_COLOR)]
                self._toasts.append(Toast(segments=segments, remaining=TOAST_SECONDS))

    def _turn_timer_paused(self) -> bool:
        """Whether `turn_timer_remaining` should hold off counting down
        right now -- true while any blocking modal overlay is up (a
        battle decision, the after-action report, a sub-contact/attack
        pause, the surrender confirm, help, the production-choice
        picker), since none of those are the
        player actually having a free, timed decision to make; counting
        through one would silently eat into their next move's own
        thinking time. Mirrors the same conditions `on_key_press`'s own
        early-return chain gates ordinary input on. Deliberately does
        NOT pause for an ordinary in-progress ship drag, an open port
        panel, or camera panning/zooming -- those ARE the player's own
        thinking time, not a pause from it."""
        return (
            self.intro_open
            or self.help_open
            or self.ship_details_open is not None
            or self.pending_surrender
            or self.sunk_message is not None
            or self.pending_attack_hex is not None
            or self.pending_training_messages
            or self.pending_turn_report
            or self.pending_sub_contact
            or self.pending_production_ports
            or self.active_battle is not None
        )

    def _update_turn_timer(self, delta_time: float) -> None:
        """Counts `turn_timer_remaining` down in real time once per frame
        (independent of the AI's own slower pacing, same as
        `_update_toasts`/`_update_explosions`) -- a no-op whenever it's
        `None` (no limit set, or it's an AI-controlled seat's turn -- see
        `_maybe_start_ai_turn`) or `_turn_timer_paused` says now isn't a
        fair moment to be spending it. Once it reaches zero, ends the
        current mover's movement phase exactly as if Enter had been
        pressed (see `on_key_press`'s own ENTER branch) -- ready or not,
        it's the next player's turn; any ship mid-drag is aborted, not
        committed, same as a manual Enter would do to it."""
        if self.turn_timer_remaining is None or self._turn_timer_paused():
            return
        self.turn_timer_remaining -= delta_time
        if self.turn_timer_remaining > 0:
            return
        self.turn_timer_remaining = None
        self.turn_timer_total = None
        self._abort_drag()
        self._close_port_panel()
        self._end_movement_phase()

    def _all_own_movement_exhausted(self) -> bool:
        """Whether every one of the current player's own ships has spent
        its entire movement budget for this half-turn -- see
        `_maybe_auto_end_movement_phase`'s own docstring on why this
        auto-advances the turn. `False` with no ships at all (shouldn't
        happen -- elimination would already have ended the game -- but
        an empty fleet trivially satisfying `all()` would otherwise
        auto-end a phase that was never really played)."""
        own = self.game_state.ships_for(self.game_state.current_player)
        return bool(own) and all(ship.movement_remaining == 0 for ship in own)

    def _maybe_auto_end_movement_phase(self) -> None:
        """Auto-advances the current player's movement phase, exactly as
        if they'd pressed Enter, the instant every one of their own
        ships has used up its whole movement budget -- there's nothing
        left for them to do this half-turn, so don't make them reach for
        Enter/End Move anyway. Mirrors `_update_turn_timer`'s own guards
        (no blocking overlay via `_turn_timer_paused`, not mid-AI-turn),
        plus not mid-drag -- a drag still being dragged out hasn't
        committed any movement change yet, so checking mid-drag could
        fire on stale pre-drag state."""
        if (
            self.game_state.winner is not None
            or self._ai_turn_iter is not None
            or self._turn_timer_paused()
            or self.drag_ship is not None
        ):
            return
        if not self._all_own_movement_exhausted():
            return
        self._end_movement_phase()

    def on_mouse_scroll(self, x: int, y: int, scroll_x: int, scroll_y: int) -> None:
        if self.ship_details_open is not None:
            # Repurposes the wheel to scroll the list instead of zooming
            # the board, which has nothing to do while this covers the
            # window -- positive scroll_y is "scroll up" (same sign
            # convention as the zoom-in branch below), which reveals
            # earlier rows, hence the negated delta.
            self._scroll_ship_details(-SHIP_DETAILS_ROWS_PER_SCROLL_NOTCH if scroll_y > 0 else SHIP_DETAILS_ROWS_PER_SCROLL_NOTCH)
            return
        if self.help_open or self.intro_open:
            return
        if scroll_y > 0:
            self._zoom_toward_screen_point(x, y, ZOOM_STEP)
        elif scroll_y < 0:
            self._zoom_toward_screen_point(x, y, 1 / ZOOM_STEP)

    def _zoom_toward_screen_point(self, screen_x: float, screen_y: float, factor: float) -> None:
        """Change zoom by `factor`, keeping the world point under
        (screen_x, screen_y) fixed on screen -- so scrolling over a spot on
        the map zooms toward that spot rather than the window's center.

        The floor is the current fit zoom (see _fit_zoom), not the fixed
        MIN_ZOOM -- past it there's nothing left to reveal by zooming out
        further, only blank space beyond the map's own edges, same
        reasoning as web/js/render.js's own MIN_SCALE. Falls back to the
        fixed MIN_ZOOM only if the board has no real extent yet."""
        floor = self._fit_zoom(self.window.width, self.window.height) or MIN_ZOOM
        new_zoom = max(floor, min(MAX_ZOOM, self.camera.zoom * factor))
        if new_zoom == self.camera.zoom:
            return
        if new_zoom <= floor:
            # Landed on (or past) the zoom-out floor -- the whole map
            # fits the window now, so re-center on the board exactly like
            # _refit_zoom_to_window, regardless of where (screen_x,
            # screen_y) was pinned. Without this, zooming out from a
            # panned-off-center view would clamp to the floor zoom but
            # leave position wherever the pin math landed it -- stuck
            # off-center with no way back, since on_mouse_drag's own pan
            # refuses to move anything once already at this same floor.
            min_x, min_y, max_x, max_y = self._board_pixel_bounds
            self.camera.zoom = floor
            self.camera.position = ((min_x + max_x) / 2, (min_y + max_y) / 2)
            return
        world_before = self.camera.unproject((screen_x, screen_y))
        self.camera.zoom = new_zoom
        world_after = self.camera.unproject((screen_x, screen_y))
        cx, cy = self.camera.position
        self.camera.position = (
            cx + (world_before[0] - world_after[0]),
            cy + (world_before[1] - world_after[1]),
        )

    def on_update(self, delta_time: float) -> None:
        if self._ai_turn_iter is not None:
            self._advance_ai_turn(delta_time)
        self._update_toasts(delta_time)
        self._update_explosions(delta_time)
        self._update_spotted_ships()
        self._update_turn_timer(delta_time)
        self._maybe_auto_end_movement_phase()
        if not self._held_pan_keys:
            return
        move_x = sum(dx for key, (dx, _) in _PAN_KEYS.items() if key in self._held_pan_keys)
        move_y = sum(dy for key, (_, dy) in _PAN_KEYS.items() if key in self._held_pan_keys)
        if move_x == 0 and move_y == 0:
            return
        cx, cy = self.camera.position
        speed = PAN_SPEED / self.camera.zoom
        self.camera.position = (
            cx + move_x * speed * delta_time,
            cy + move_y * speed * delta_time,
        )

    def on_draw(self) -> None:
        gs = self.game_state
        visible = self._visible_hexes()

        self.clear()
        self.camera.use()
        draw_board(gs.board, self.hex_size, visible_hexes=visible)
        for coord in self.range_preview:
            draw_hex_highlight(coord, self.hex_size, RANGE_PREVIEW_COLOR)
        for coord in self.drag_path:
            draw_hex_highlight(coord, self.hex_size, PATH_HIGHLIGHT_COLOR)
        self._draw_drag_path_line()
        if visible is None:
            ships_to_draw = gs.ships.values()
        else:
            # Fog of war: the display player's own ships are always shown
            # (see _display_player -- normally current_player, but the
            # watching human's own seat while an AI's turn is playing
            # out); an enemy ship only if currently visible -- see
            # _is_ship_visible for the submerged-submarine and
            # active-battle exceptions.
            ships_to_draw = [
                s for s in gs.ships.values()
                if s.owner == self._display_player() or self._is_ship_visible(s, visible)
            ]
        self._draw_sunk_crossbars()
        draw_ships(ships_to_draw, self.hex_size, current_player=gs.current_player)
        self._draw_explosions()
        if self.pending_attack_hex is not None:
            draw_hex_highlight(self.pending_attack_hex, self.hex_size, ATTACK_HIGHLIGHT_COLOR)

        self.ui_camera.use()
        self._draw_scoreboard()
        if self.game_state.winner is not None:
            # A win can occur mid-movement-phase (e.g. an elimination via
            # battle), and the game-over overlay gate below means the
            # player may never get to trigger _end_movement_phase again --
            # checking here instead, every frame, reliably fires exactly
            # once (write_final no-ops once finalized). Always runs,
            # --replay or not -- see self.replay_writer's own init
            # comment; this is also what makes the "final" record (final
            # ship positions/winner) available to _open_review below.
            self.replay_writer.write_final(
                self.game_state,
                task_forces=self.ai_policy.task_forces_for(PLAYER_A) + self.ai_policy.task_forces_for(PLAYER_B),
                posture=self._posture_snapshot(),
                enemy_beliefs=self._enemy_belief_snapshot(),
            )
            self.ai_policy.close_enemy_belief_store()  # no-op unless --belief was passed; idempotent
            self._draw_game_over_overlay()
            if self.help_open:
                self._draw_help_overlay()
            if self.ship_details_open is not None:
                self._draw_ship_details_overlay()
            if self.intro_open:
                self._draw_intro_overlay()
            return
        self._draw_hud()
        if self.selected_port is not None:
            self._draw_port_panel()
        if self.sunk_message is not None:
            self._draw_sunk_overlay()
        elif self.pending_surrender:
            self._draw_surrender_confirm_overlay()
        elif self.pending_attack_hex is not None:
            self._draw_attack_pause_overlay()
        elif self.pending_training_messages:
            self._draw_training_message_overlay()
        elif self.pending_turn_report:
            self._draw_turn_report()
        elif self.pending_sub_contact:
            self._draw_sub_contact_overlay()
        elif self.pending_production_ports:
            self._draw_production_picker()
        elif self.active_battle is not None:
            self._draw_battle_banner(self.active_battle)
        elif self._hovered_ship is not None:
            self._draw_hover_tooltip(self._hovered_ship)
        elif self._hovered_port is not None:
            self._draw_port_tooltip(self._hovered_port)
        elif self._hovered_terrain_tile is not None:
            self._draw_terrain_tooltip(self._hovered_terrain_tile)
        self._draw_toasts()
        if self.help_open:
            self._draw_help_overlay()
        if self.ship_details_open is not None:
            self._draw_ship_details_overlay()
        if self.intro_open:
            self._draw_intro_overlay()

    def _draw_drag_path_line(self) -> None:
        if len(self.drag_path) < 2:
            return
        points = [axial_to_pixel(coord, self.hex_size) for coord in self.drag_path]
        arcade.draw_line_strip(points, PATH_LINE_COLOR, 3)

    def _draw_sunk_crossbars(self) -> None:
        """A crossbar over every hex in `_sunk_marks` -- see
        `_dismiss_turn_report`/`_record_turn_sunk_hexes` for how that's
        populated and faded. Colored per `_sunk_crossbar_color`, alpha
        scaled by the mark's own current `opacity`. Drawn *before*
        `draw_ships` in `on_draw`, not after -- so a ship now sitting on a
        hex that sank last turn (its own, if it recaptured the spot, or
        an enemy's that moved in afterward) always renders on top of the
        crossbar instead of the crossbar obscuring which ship is there."""
        for hex_coord, mark in self._sunk_marks.items():
            r, g, b = self._sunk_crossbar_color(mark.owners)
            alpha = round(255 * mark.opacity)
            draw_sunk_crossbar(hex_coord, self.hex_size, (r, g, b, alpha))

    def _sunk_crossbar_color(self, owners: set[PlayerId]) -> tuple[int, int, int]:
        """Whichever player's color a sunk-hex crossbar (see
        `_draw_sunk_crossbars`) should use -- that player's own fixed
        `PLAYER_COLORS` entry if only their ship(s) were lost there this
        turn, or `MUTUAL_SUNK_CROSSBAR_COLOR` (black) if hexes sank for
        both sides."""
        if len(owners) > 1:
            return MUTUAL_SUNK_CROSSBAR_COLOR
        return PLAYER_COLORS[next(iter(owners))]

    def _draw_explosions(self) -> None:
        """Every current `Explosion` (see `_spawn_explosion`/
        `_update_explosions`) as a two-layer jagged burst -- a larger
        orange outer polygon plus a smaller, brighter yellow inner one,
        both using the explosion's own `radii` (see `draw_explosion`).
        Alpha scales with `remaining` so it fades out over its last
        moments rather than vanishing abruptly. Drawn *after* `draw_ships`
        in `on_draw` so the burst is never hidden under the ship that just
        sank (or whatever moved in after)."""
        for explosion in self._explosions:
            alpha = round(255 * min(1.0, explosion.remaining / EXPLOSION_SECONDS))
            draw_explosion(
                explosion.coord, self.hex_size, explosion.radii, (*EXPLOSION_OUTER_COLOR, alpha)
            )
            inner_radii = tuple(r * EXPLOSION_INNER_SCALE for r in explosion.radii)
            draw_explosion(explosion.coord, self.hex_size, inner_radii, (*EXPLOSION_INNER_COLOR, alpha))

    def _draw_hud(self) -> None:
        gs = self.game_state
        player_label = "Player A" if gs.current_player == PLAYER_A else "Player B"
        lines = [
            f"Turn {gs.turn_number} -- {player_label}'s move    "
            "[Drag a ship] Move    [Esc] Cancel move    "
            "[Enter] End Movement    [T] Toggle hovered submarine",
        ]
        for i, line in enumerate(lines):
            text_obj = self._hud_texts[i]
            text_obj.text = line
            text_obj.y = self.window.height - 22 - i * 20
            text_obj.draw()
        self._draw_turn_timer()

    def _ship_details_rows(self, player: PlayerId) -> list[str]:
        """One "KIND# cur/max" line per `player`'s currently-live ship,
        in ShipKind order then by display_number -- same ordering as the
        help screen's own units page. `max` is read live off
        ShipStats.hp (not a hardcoded copy), so it stays correct under a
        --config override, same reasoning as the help screen's table."""
        stats = self.game_state.config.ship_stats.stats
        ships = sorted(
            self.game_state.ships_for(player),
            key=lambda s: (list(ShipKind).index(s.kind), s.display_number),
        )
        return [
            f"{SHIP_ABBREVIATIONS[s.kind]}{s.display_number} {s.current_hp}/{stats[s.kind].hp}"
            for s in ships
        ]

    def _scroll_ship_details(self, delta_rows: int) -> None:
        """Moves `_ship_details_scroll` by `delta_rows`, clamped so the
        last row is never scrolled past -- a no-op if ship_details_open
        is None (e.g. a stray wheel event)."""
        if self.ship_details_open is None:
            return
        total = len(self.game_state.ships_for(self.ship_details_open))
        max_scroll = max(0, total - SHIP_DETAILS_VISIBLE_ROWS)
        self._ship_details_scroll = min(max(self._ship_details_scroll + delta_rows, 0), max_scroll)

    def _draw_ship_details_overlay(self) -> None:
        """The scrollable per-player ship list (see ship_details_open) --
        same dim-then-centered-panel chrome as the help/intro overlays.
        Scrolling is in whole rows (_ship_details_scroll), so every
        visible row is always drawn complete, never clipped."""
        player = self.ship_details_open
        assert player is not None
        arcade.draw_lbwh_rectangle_filled(0, 0, self.window.width, self.window.height, HELP_FADE_COLOR)

        width = SHIP_DETAILS_PANEL_WIDTH
        rows = self._ship_details_rows(player)
        height = (
            SHIP_DETAILS_PANEL_PADDING * 2
            + SHIP_DETAILS_TITLE_AREA_HEIGHT
            + SHIP_DETAILS_ROW_HEIGHT * SHIP_DETAILS_VISIBLE_ROWS
            + SHIP_DETAILS_FOOTER_AREA_HEIGHT
        )
        left = (self.window.width - width) / 2
        top = (self.window.height + height) / 2
        bottom = top - height
        arcade.draw_lbwh_rectangle_filled(left, bottom, width, height, SHIP_DETAILS_BG_COLOR)
        arcade.draw_lbwh_rectangle_filled(left, top - 4, width, 4, SHIP_DETAILS_BORDER_COLOR)

        label = "Player A" if player == PLAYER_A else "Player B"
        self._ship_details_title_text.text = f"{label} Ships"
        self._ship_details_title_text.color = PLAYER_COLORS[player]
        self._ship_details_title_text.x = self.window.width / 2
        self._ship_details_title_text.y = top - SHIP_DETAILS_PANEL_PADDING - 10
        self._ship_details_title_text.draw()

        visible = rows[self._ship_details_scroll : self._ship_details_scroll + SHIP_DETAILS_VISIBLE_ROWS]
        row_top = top - SHIP_DETAILS_PANEL_PADDING - SHIP_DETAILS_TITLE_AREA_HEIGHT
        for i, text_obj in enumerate(self._ship_details_row_texts):
            text_obj.text = visible[i] if i < len(visible) else ""
            text_obj.x = left + SHIP_DETAILS_PANEL_PADDING
            text_obj.y = row_top - i * SHIP_DETAILS_ROW_HEIGHT
            text_obj.draw()

        shown_to = self._ship_details_scroll + len(visible)
        self._ship_details_footer_text.text = (
            f"Showing {self._ship_details_scroll + 1}-{shown_to} of {len(rows)}    "
            "Wheel: scroll    Esc or click: close"
            if rows
            else "No ships remaining    Esc or click: close"
        )
        self._ship_details_footer_text.x = self.window.width / 2
        self._ship_details_footer_text.y = bottom + SHIP_DETAILS_PANEL_PADDING - 6
        self._ship_details_footer_text.draw()

    def _initial_turn_timer_pos(self) -> tuple[float, float]:
        """(left, bottom) the stopwatch starts at, the very first time
        `_turn_timer_geometry` needs a default: whichever screen corner
        -- other than top-right, the scoreboard's own corner (see
        `_scoreboard_geometry`) -- sits farthest from every port on the
        map, so it opens clear of both the scoreboard and wherever the
        actual fighting is likely to happen. "Farthest" means the
        corner whose closest port is still farther away than any other
        corner's closest port -- maximizing the minimum, not the
        average, so a corner near just one lone port is never picked
        over one that's merely a bit farther from a cluster of several.
        Ports are projected through the current camera (see
        `axial_to_pixel`/`self.camera.project`) rather than compared in
        raw hex coordinates, since screen corners are what's being
        chosen between. Falls back to centered under the HUD line (the
        old fixed default) if the board somehow has no ports to measure
        against."""
        board = self.game_state.board
        port_coords = [coord for coord, tile in board.tiles.items() if tile.is_port]
        if not port_coords:
            return (
                self.window.width / 2 - TURN_TIMER_RADIUS,
                self.window.height - TURN_TIMER_CENTER_Y_OFFSET - TURN_TIMER_RADIUS,
            )
        port_screen_points = [
            self.camera.project(axial_to_pixel(coord, self.hex_size)) for coord in port_coords
        ]
        inset = SCOREBOARD_MARGIN + TURN_TIMER_RADIUS
        candidate_centers = {
            "top_left": (inset, self.window.height - inset),
            "bottom_left": (inset, inset),
            "bottom_right": (self.window.width - inset, inset),
        }
        best = max(
            candidate_centers.values(),
            key=lambda center: min(math.dist(center, p) for p in port_screen_points),
        )
        return best[0] - TURN_TIMER_RADIUS, best[1] - TURN_TIMER_RADIUS

    def _turn_timer_geometry(self) -> tuple[float, float, float, float]:
        """(left, bottom, width, height) of the turn timer's own square
        bounding box in screen space -- same pattern as
        `_scoreboard_geometry`. `_turn_timer_pos` (the draggable left/
        bottom corner) is picked here, lazily, the first time this runs
        (see `_initial_turn_timer_pos` for where that default comes
        from). Clamped to stay fully on-screen every call, not just once
        -- a resize after being dragged near an edge must not leave it
        stranded off-window."""
        diameter = TURN_TIMER_RADIUS * 2
        if self._turn_timer_pos is None:
            self._turn_timer_pos = self._initial_turn_timer_pos()
        left, bottom = self._turn_timer_pos
        left = min(max(left, 0.0), max(self.window.width - diameter, 0.0))
        bottom = min(max(bottom, 0.0), max(self.window.height - diameter, 0.0))
        self._turn_timer_pos = (left, bottom)
        return left, bottom, diameter, diameter

    def _point_in_turn_timer(self, screen_x: float, screen_y: float) -> bool:
        left, bottom, width, height = self._turn_timer_geometry()
        return left <= screen_x <= left + width and bottom <= screen_y <= bottom + height

    def _draw_turn_timer(self) -> None:
        """The current human mover's own thinking-time countdown (see
        `turn_timer_remaining`/`turn_timer_total`) -- a no-op entirely if
        no limit is running right now (the timer's off, or it's an AI
        seat's turn -- see `_maybe_start_ai_turn`). Still drawn (showing
        whatever fraction was left at the moment it froze) while
        `_turn_timer_paused` holds the countdown off, so the display
        never silently disappears out from under the player mid-battle
        or mid-dialog -- only actually ticking down implies otherwise.

        Drawn as an analog stopwatch rather than a digital readout: a
        hand that starts pointing at 12 (straight up) and sweeps
        clockwise, together with a pie wedge marking what's already been
        swept, so time running out reads as "the hand gets back around
        to 12" rather than a number hitting zero. Centered (by default)
        below the HUD instructions line (see _draw_hud) so it never
        overlaps that text -- draggable like the scoreboard (see
        `_turn_timer_geometry`/`on_mouse_press`) if it ever ends up over
        something else instead. Color escalates from plain white through
        a warning amber to an urgent red as time actually runs low
        (`TURN_TIMER_WARNING_SECONDS`/`TURN_TIMER_URGENT_SECONDS`), so
        the sweep is hard to miss right when it matters most."""
        if self.turn_timer_remaining is None or not self.turn_timer_total:
            return
        remaining = max(0.0, self.turn_timer_remaining)
        if remaining <= TURN_TIMER_URGENT_SECONDS:
            color = TURN_TIMER_URGENT_COLOR
        elif remaining <= TURN_TIMER_WARNING_SECONDS:
            color = TURN_TIMER_WARNING_COLOR
        else:
            color = TURN_TIMER_NORMAL_COLOR
        swept_fraction = 1.0 - remaining / self.turn_timer_total
        left, bottom, diameter, _diameter = self._turn_timer_geometry()
        center_x = left + diameter / 2
        center_y = bottom + diameter / 2
        r, g, b = color[0], color[1], color[2]
        if swept_fraction > 0:
            arcade.draw_arc_filled(
                center_x,
                center_y,
                diameter,
                diameter,
                (r, g, b, TURN_TIMER_SWEEP_COLOR_ALPHA),
                90 - swept_fraction * 360,
                90,
            )
        arcade.draw_circle_outline(
            center_x, center_y, TURN_TIMER_RADIUS, TURN_TIMER_FACE_COLOR, border_width=2
        )
        hand_angle = math.radians(90 - swept_fraction * 360)
        arcade.draw_line(
            center_x,
            center_y,
            center_x + TURN_TIMER_RADIUS * math.cos(hand_angle),
            center_y + TURN_TIMER_RADIUS * math.sin(hand_angle),
            color,
            2,
        )

    def _port_panel_geometry(self) -> tuple[float, float, float, float]:
        """(left, bottom, width, height) of the port panel in screen space.
        Always sized for exactly one glyph -- a port's dry-dock contents
        are shown read-only here, never a choice to make -- with width
        floored at PORT_PANEL_MIN_WIDTH so the title text isn't cramped."""
        content_width = PORT_PANEL_MARGIN * 2 + PORT_PANEL_ICON_BOX
        width = max(content_width, PORT_PANEL_MIN_WIDTH)
        height = PORT_PANEL_MARGIN + PORT_PANEL_HEADER_HEIGHT + PORT_PANEL_ICON_ROW_HEIGHT
        left = (self.window.width - width) / 2
        return left, PORT_PANEL_MARGIN, width, height

    def _port_panel_slot_center(self) -> tuple[float, float]:
        left, bottom, width, _height = self._port_panel_geometry()
        return left + width / 2, bottom + PORT_PANEL_ICON_ROW_HEIGHT / 2

    def _point_in_port_panel(self, screen_x: float, screen_y: float) -> bool:
        if self.selected_port is None:
            return False
        left, bottom, width, height = self._port_panel_geometry()
        return left <= screen_x <= left + width and bottom <= screen_y <= bottom + height

    def _selected_port_status(self) -> PortStatus | None:
        """`self.selected_port`'s current dry-dock contents -- works for
        any port, friendly or enemy (see `tla.production.port_status`'s
        own docstring on why that's not a visibility violation). `None`
        if no port is selected."""
        if self.selected_port is None:
            return None
        return port_status(self.game_state, self.selected_port)

    def _draw_port_panel(self) -> None:
        gs = self.game_state
        status = self._selected_port_status()
        if status is None or status.controller is None:
            return
        is_own = status.controller == gs.current_player
        accent_color = PLAYER_COLORS[status.controller]

        left, bottom, width, height = self._port_panel_geometry()
        top = bottom + height
        arcade.draw_lbwh_rectangle_filled(left, bottom, width, height, PORT_PANEL_BG_COLOR)
        arcade.draw_lbwh_rectangle_filled(left, top - 4, width, 4, accent_color)

        self._port_panel_title_text.text = "Port Production" if is_own else "Enemy Port (spy)"
        self._port_panel_title_text.x = left + PORT_PANEL_MARGIN
        self._port_panel_title_text.y = top - 20
        self._port_panel_title_text.draw()

        half = PORT_PANEL_ICON_BOX / 2
        cx, cy = self._port_panel_slot_center()
        arcade.draw_lbwh_rectangle_outline(cx - half, cy - half, PORT_PANEL_ICON_BOX, PORT_PANEL_ICON_BOX, (100, 100, 100), 1)

        if status.building is not None:
            draw_ship_glyph((cx, cy + 9), PORT_PANEL_ICON_HEX_SIZE, status.building, accent_color)
            caption = f"{status.building.value.replace('_', ' ').title()}  {status.points}/{status.building_cost}"
        elif status.repairing_kind is not None:
            draw_ship_glyph((cx, cy + 9), PORT_PANEL_ICON_HEX_SIZE, status.repairing_kind, accent_color)
            caption = f"Repairing  {status.repairing_hp}/{status.repairing_max_hp} HP"
        else:
            caption = "Idle"
        self._port_panel_caption_text.text = caption
        self._port_panel_caption_text.x = cx
        self._port_panel_caption_text.y = cy - half + 5
        self._port_panel_caption_text.draw()

    def _production_picker_geometry(self) -> tuple[float, float, float, float]:
        """(left, bottom, width, height) of the end-of-movement production
        picker -- one slot per `PRODUCTION_PICKER_KINDS` entry plus a
        trailing Skip slot, in a row across the bottom of the screen."""
        n_slots = len(PRODUCTION_PICKER_KINDS) + 1
        width = PRODUCTION_PICKER_MARGIN * 2 + PRODUCTION_PICKER_SLOT_BOX * n_slots
        height = PRODUCTION_PICKER_MARGIN + PRODUCTION_PICKER_HEADER_HEIGHT + PRODUCTION_PICKER_ROW_HEIGHT
        left = (self.window.width - width) / 2
        return left, PRODUCTION_PICKER_MARGIN, width, height

    def _production_picker_slot_centers(self) -> list[tuple[float, float]]:
        left, bottom, _width, _height = self._production_picker_geometry()
        n_slots = len(PRODUCTION_PICKER_KINDS) + 1
        icon_cy = bottom + PRODUCTION_PICKER_ROW_HEIGHT / 2
        return [
            (left + PRODUCTION_PICKER_MARGIN + PRODUCTION_PICKER_SLOT_BOX * (i + 0.5), icon_cy)
            for i in range(n_slots)
        ]

    def _production_picker_slot_at(self, screen_x: float, screen_y: float) -> int | None:
        """Index into `PRODUCTION_PICKER_KINDS` for the slot at this
        screen point, `len(PRODUCTION_PICKER_KINDS)` for the trailing
        Skip slot, or `None` if the point misses every slot."""
        half = PRODUCTION_PICKER_SLOT_BOX / 2
        for i, (cx, cy) in enumerate(self._production_picker_slot_centers()):
            if abs(screen_x - cx) <= half and abs(screen_y - cy) <= half:
                return i
        return None

    def _point_in_production_picker(self, screen_x: float, screen_y: float) -> bool:
        left, bottom, width, height = self._production_picker_geometry()
        return left <= screen_x <= left + width and bottom <= screen_y <= bottom + height

    def _draw_production_picker(self) -> None:
        """The modal "choose what to build" overlay -- see
        `_end_movement_phase`/`_advance_production_prompt`/
        `_resolve_production_prompt`. Shows for
        `self.pending_production_ports[0]`, one port at a time."""
        gs = self.game_state
        player = gs.current_player
        port = self.pending_production_ports[0]

        left, bottom, width, height = self._production_picker_geometry()
        top = bottom + height
        arcade.draw_lbwh_rectangle_filled(left, bottom, width, height, PRODUCTION_PICKER_BG_COLOR)
        arcade.draw_lbwh_rectangle_filled(left, top - 4, width, 4, PLAYER_COLORS[player])

        tile = gs.board.get_tile(port)
        port_label = (tile.port_name if tile is not None and tile.port_name else "Port")
        remaining = len(self.pending_production_ports) - 1
        suffix = f"   ({remaining} more port{'s' if remaining != 1 else ''} waiting)" if remaining else ""
        self._production_picker_title_text.text = f"Choose production at {port_label}{suffix}"
        self._production_picker_title_text.x = left + PRODUCTION_PICKER_MARGIN
        self._production_picker_title_text.y = top - 20
        self._production_picker_title_text.draw()

        half = PRODUCTION_PICKER_SLOT_BOX / 2
        stats = gs.config.ship_stats.stats
        mouse_x, mouse_y = self._mouse_screen_pos
        slot_centers = self._production_picker_slot_centers()
        for i, (cx, cy) in enumerate(slot_centers):
            hovered = abs(mouse_x - cx) <= half and abs(mouse_y - cy) <= half
            box_color = (160, 160, 160) if hovered else (100, 100, 100)
            arcade.draw_lbwh_rectangle_outline(
                cx - half, cy - half, PRODUCTION_PICKER_SLOT_BOX, PRODUCTION_PICKER_SLOT_BOX, box_color, 1
            )
            if i < len(PRODUCTION_PICKER_KINDS):
                kind = PRODUCTION_PICKER_KINDS[i]
                draw_ship_glyph((cx, cy + 10), PRODUCTION_PICKER_ICON_HEX_SIZE, kind, PLAYER_COLORS[player])
                cost_text = self._production_picker_cost_texts[i]
                cost_text.text = str(stats[kind].cost)
                cost_text.x = cx
                cost_text.y = cy - half + 6
                cost_text.draw()
            else:
                self._production_picker_skip_text.x = cx
                self._production_picker_skip_text.y = cy
                self._production_picker_skip_text.draw()

    def _scoreboard_geometry(self) -> tuple[float, float, float, float]:
        """(left, bottom, width, height) of the scoreboard panel in
        screen space. `_scoreboard_pos` (the draggable left/bottom
        corner) is picked here, lazily, the first time this runs --
        `self.window` isn't available yet in `__init__`, and a default
        top-right position (mirroring `tla.rendering.replay_view`'s own
        fixed combat-tally placement) needs it. Clamped to stay fully
        on-screen every call, not just once -- a resize after the panel
        was dragged near an edge must not leave it stranded off-window."""
        width = SCOREBOARD_WIDTH
        height = (
            SCOREBOARD_HEADER_HEIGHT
            if self._scoreboard_collapsed
            else SCOREBOARD_HEADER_HEIGHT + SCOREBOARD_PADDING + SCOREBOARD_LINE_HEIGHT * SCOREBOARD_ROWS
        )
        if self._scoreboard_pos is None:
            self._scoreboard_pos = (
                self.window.width - width - SCOREBOARD_MARGIN,
                self.window.height - height - SCOREBOARD_MARGIN,
            )
        left, bottom = self._scoreboard_pos
        left = min(max(left, 0.0), max(self.window.width - width, 0.0))
        bottom = min(max(bottom, 0.0), max(self.window.height - height, 0.0))
        self._scoreboard_pos = (left, bottom)
        return left, bottom, width, height

    def _point_in_scoreboard(self, screen_x: float, screen_y: float) -> bool:
        left, bottom, width, height = self._scoreboard_geometry()
        return left <= screen_x <= left + width and bottom <= screen_y <= bottom + height

    def _scoreboard_flag_rect(self) -> tuple[float, float, float, float]:
        """(left, bottom, width, height) of the clickable white-flag
        ("surrender") icon's own box, in screen space -- see
        `_draw_scoreboard_flag`/`on_mouse_press`. Lives in the header
        strip itself, just right of the "Scoreboard" title -- the
        user's own requested placement -- rather than a dedicated row of
        its own, so it stays reachable even when collapsed. Only ever
        depends on left/top (not height), so it's unaffected by
        collapsed state."""
        left, bottom, _width, height = self._scoreboard_geometry()
        top = bottom + height
        row_bottom = top - SCOREBOARD_HEADER_HEIGHT
        icon_left = left + SCOREBOARD_FLAG_LEFT_OFFSET
        icon_bottom = row_bottom + (SCOREBOARD_HEADER_HEIGHT - SCOREBOARD_FLAG_SIZE) / 2
        return icon_left, icon_bottom, SCOREBOARD_FLAG_SIZE, SCOREBOARD_FLAG_SIZE

    def _point_in_scoreboard_flag(self, screen_x: float, screen_y: float) -> bool:
        left, bottom, width, height = self._scoreboard_flag_rect()
        return left <= screen_x <= left + width and bottom <= screen_y <= bottom + height

    def _scoreboard_toggle_rect(self) -> tuple[float, float, float, float]:
        """(left, bottom, width, height) of the collapse/expand button,
        in the header strip's upper-right corner -- see
        `_draw_scoreboard_toggle`/`on_mouse_press`."""
        left, bottom, width, height = self._scoreboard_geometry()
        top = bottom + height
        row_bottom = top - SCOREBOARD_HEADER_HEIGHT
        icon_left = left + width - SCOREBOARD_PADDING - SCOREBOARD_TOGGLE_SIZE
        icon_bottom = row_bottom + (SCOREBOARD_HEADER_HEIGHT - SCOREBOARD_TOGGLE_SIZE) / 2
        return icon_left, icon_bottom, SCOREBOARD_TOGGLE_SIZE, SCOREBOARD_TOGGLE_SIZE

    def _point_in_scoreboard_toggle(self, screen_x: float, screen_y: float) -> bool:
        left, bottom, width, height = self._scoreboard_toggle_rect()
        return left <= screen_x <= left + width and bottom <= screen_y <= bottom + height

    def _scoreboard_details_button_rect(self, player: PlayerId) -> tuple[float, float, float, float]:
        """(left, bottom, width, height) of `player`'s own "View" button
        in the scoreboard's bottom "Details" row -- see
        `_draw_scoreboard`/`on_mouse_press`. Only meaningful (and only
        drawn) while the panel is expanded, same as the stat rows above
        it."""
        left, bottom, width, height = self._scoreboard_geometry()
        top = bottom + height
        header_row_top = top - SCOREBOARD_HEADER_HEIGHT
        row = 3  # right after the 3 stat rows (Ships/Lost/HP) -- see _draw_scoreboard's own stats list
        row_top = header_row_top - SCOREBOARD_LINE_HEIGHT * (row + 1)
        row_bottom = row_top - SCOREBOARD_LINE_HEIGHT
        value_col_width = (width - SCOREBOARD_LABEL_COL_WIDTH) / 2
        col_center = left + SCOREBOARD_LABEL_COL_WIDTH + value_col_width * (0.5 if player == PLAYER_A else 1.5)
        button_left = col_center - SCOREBOARD_DETAILS_BUTTON_WIDTH / 2
        button_bottom = row_bottom + (SCOREBOARD_LINE_HEIGHT - SCOREBOARD_DETAILS_BUTTON_HEIGHT) / 2
        return button_left, button_bottom, SCOREBOARD_DETAILS_BUTTON_WIDTH, SCOREBOARD_DETAILS_BUTTON_HEIGHT

    def _point_in_scoreboard_details_button(self, player: PlayerId, screen_x: float, screen_y: float) -> bool:
        left, bottom, width, height = self._scoreboard_details_button_rect(player)
        return left <= screen_x <= left + width and bottom <= screen_y <= bottom + height

    def _draw_scoreboard(self) -> None:
        """Ship count / lost / total HP, both players, full ground truth
        -- see SCOREBOARD_BG_COLOR's own comment for why neither of
        those is actually fog-of-war-hidden information in this game.
        Two columns (one per player) with a stat per row, a row-label
        column of its own on the left. Draggable: anywhere in the panel
        (see on_mouse_press) can be dragged to move it off whatever part
        of the map it's obscuring."""
        gs = self.game_state
        left, bottom, width, height = self._scoreboard_geometry()
        top = bottom + height
        value_col_width = (width - SCOREBOARD_LABEL_COL_WIDTH) / 2
        col_centers = (
            left + SCOREBOARD_LABEL_COL_WIDTH + value_col_width * 0.5,
            left + SCOREBOARD_LABEL_COL_WIDTH + value_col_width * 1.5,
        )

        arcade.draw_lbwh_rectangle_filled(left, bottom, width, height, SCOREBOARD_BG_COLOR)
        arcade.draw_lbwh_rectangle_filled(left, top - SCOREBOARD_HEADER_HEIGHT, width, SCOREBOARD_HEADER_HEIGHT, SCOREBOARD_HEADER_BG_COLOR)

        self._scoreboard_title_text.x = left + SCOREBOARD_PADDING
        self._scoreboard_title_text.y = top - SCOREBOARD_HEADER_HEIGHT / 2 - 5
        self._scoreboard_title_text.draw()
        self._draw_scoreboard_flag()
        self._draw_scoreboard_toggle()

        if self._scoreboard_collapsed:
            return

        # Row 0, below the header strip: the two players' own column
        # headers.
        header_row_top = top - SCOREBOARD_HEADER_HEIGHT
        for col_text, cx in zip(self._scoreboard_column_texts, col_centers):
            col_text.x = cx
            col_text.y = header_row_top - SCOREBOARD_LINE_HEIGHT + 5
            col_text.draw()
        arcade.draw_line(
            left, header_row_top - SCOREBOARD_LINE_HEIGHT, left + width, header_row_top - SCOREBOARD_LINE_HEIGHT,
            arcade.color.DARK_GRAY, 1,
        )

        stats = [
            [len(gs.ships_for(owner)) for owner in (PLAYER_A, PLAYER_B)],
            [self._ships_lost[owner] for owner in (PLAYER_A, PLAYER_B)],
            [sum(s.current_hp for s in gs.ships_for(owner)) for owner in (PLAYER_A, PLAYER_B)],
        ]
        for row, (row_label_text, row_values) in enumerate(zip(self._scoreboard_row_label_texts, stats)):
            row_y = header_row_top - SCOREBOARD_LINE_HEIGHT * (row + 2) + 5
            row_label_text.x = left + SCOREBOARD_PADDING
            row_label_text.y = row_y
            row_label_text.draw()
            for value_text, value, cx in zip(self._scoreboard_value_texts[row], row_values, col_centers):
                value_text.text = str(value)
                value_text.x = cx
                value_text.y = row_y
                value_text.draw()

        details_row_y = header_row_top - SCOREBOARD_LINE_HEIGHT * (len(stats) + 2) + 5
        self._scoreboard_details_label_text.x = left + SCOREBOARD_PADDING
        self._scoreboard_details_label_text.y = details_row_y
        self._scoreboard_details_label_text.draw()
        mouse_x, mouse_y = self._mouse_screen_pos
        for owner in (PLAYER_A, PLAYER_B):
            btn_left, btn_bottom, btn_width, btn_height = self._scoreboard_details_button_rect(owner)
            hovered = btn_left <= mouse_x <= btn_left + btn_width and btn_bottom <= mouse_y <= btn_bottom + btn_height
            bg = SCOREBOARD_DETAILS_BUTTON_HOVER_BG_COLOR if hovered else SCOREBOARD_DETAILS_BUTTON_BG_COLOR
            arcade.draw_lbwh_rectangle_filled(btn_left, btn_bottom, btn_width, btn_height, bg)
            text_obj = self._scoreboard_details_button_texts[owner]
            text_obj.x = btn_left + btn_width / 2
            text_obj.y = btn_bottom + btn_height / 2
            text_obj.draw()

    def _draw_scoreboard_flag(self) -> None:
        """A small white-flag icon, clickable (see `_point_in_scoreboard_
        flag`/`on_mouse_press`) to bring up the same "Surrender?"
        confirmation the Q key does (`_maybe_open_surrender_confirm`
        owns every actual precondition -- whose turn it is, whether
        that's safe right now -- so this is purely the visual/hit-test
        half). A plain gray pole plus a white triangular flag, with a
        faint highlight box behind it while the mouse is hovering, so
        it reads as a button rather than decoration."""
        left, bottom, size, _size = self._scoreboard_flag_rect()
        mouse_x, mouse_y = self._mouse_screen_pos
        if left <= mouse_x <= left + size and bottom <= mouse_y <= bottom + size:
            arcade.draw_lbwh_rectangle_filled(
                left - 3, bottom - 3, size + 6, size + 6, SCOREBOARD_FLAG_HOVER_BG_COLOR
            )
        pole_x = left + 2
        arcade.draw_line(pole_x, bottom, pole_x, bottom + size, SCOREBOARD_FLAG_POLE_COLOR, 2)
        flag_points = [
            (pole_x, bottom + size),
            (left + size, bottom + size - 3),
            (pole_x, bottom + size - 7),
        ]
        arcade.draw_polygon_filled(flag_points, SCOREBOARD_FLAG_COLOR)
        arcade.draw_polygon_outline(flag_points, SCOREBOARD_FLAG_POLE_COLOR, 1)

    def _draw_scoreboard_toggle(self) -> None:
        """A small outlined box with a minus (collapse) or plus (expand)
        glyph in the header strip's upper-right corner -- see
        `_point_in_scoreboard_toggle`/`on_mouse_press`. Hand-drawn lines
        rather than a text character, matching the flag's own
        vector-drawn style."""
        left, bottom, size, _size = self._scoreboard_toggle_rect()
        mouse_x, mouse_y = self._mouse_screen_pos
        if left <= mouse_x <= left + size and bottom <= mouse_y <= bottom + size:
            arcade.draw_lbwh_rectangle_filled(
                left - 3, bottom - 3, size + 6, size + 6, SCOREBOARD_FLAG_HOVER_BG_COLOR
            )
        arcade.draw_lbwh_rectangle_outline(left, bottom, size, size, SCOREBOARD_FLAG_POLE_COLOR, 1.5)
        cx, cy = left + size / 2, bottom + size / 2
        arm = size * 0.3
        arcade.draw_line(cx - arm, cy, cx + arm, cy, SCOREBOARD_FLAG_POLE_COLOR, 1.5)
        if self._scoreboard_collapsed:
            arcade.draw_line(cx, cy - arm, cx, cy + arm, SCOREBOARD_FLAG_POLE_COLOR, 1.5)

    def _draw_game_over_overlay(self) -> None:
        winner_label = "Player A" if self.game_state.winner == PLAYER_A else "Player B"
        arcade.draw_lbwh_rectangle_filled(
            0, 0, self.window.width, self.window.height, GAME_OVER_BG_COLOR
        )
        self._game_over_text.text = f"{winner_label} wins!"
        self._game_over_text.x = self.window.width / 2
        self._game_over_text.y = self.window.height / 2 + 20
        self._game_over_text.draw()
        # "Review game?" prompt -- see on_key_press/_open_review. Always
        # offered, regardless of --replay: self.replay_writer keeps the
        # whole game's records in memory either way.
        self._game_over_prompt_text.x = self.window.width / 2
        self._game_over_prompt_text.y = self.window.height / 2 - 20
        self._game_over_prompt_text.draw()

    def _open_review(self) -> None:
        """Answers "yes" to the game-over "Review game?" prompt (see
        on_key_press/_draw_game_over_overlay): switches this same window
        to a read-only `ReplayView` of the game that just ended, starting
        at the very first turn (`start_at_beginning=True`) with every
        ship visible -- a replay is always ground truth, fog of war never
        applies to it -- and full VCR-style step/play controls, same as
        `replay_gui.py`. Built from `self.replay_writer.records`, which
        exist whether or not --replay was passed (see that attribute's
        own init comment), so this never touches disk and always works."""
        self.window.show_view(ReplayView(self.replay_writer.records, start_at_beginning=True))

    def _draw_battle_banner(self, battle: ActiveBattle) -> None:
        attacker, defender = battle.attacker, battle.defender
        last_round = battle.rounds[-1]
        stats = self.game_state.config.ship_stats.stats

        # Announced only on the round that made contact -- the defender was
        # hidden by submerged-submarine stealth right up until this attack,
        # so this is the moment it's discovered, not an ongoing label.
        is_sub_contact = (
            len(battle.rounds) == 1
            and defender.kind == ShipKind.SUBMARINE
            and not defender.surfaced
        )

        lines = []
        if is_sub_contact:
            lines.append("SUB CONTACT!")
        # The "BATTLE -- ..." line's two ship callsigns are colored by
        # side, so it's drawn separately via _draw_text_line rather than
        # as a plain string like every other line here -- None marks its
        # position in `lines` purely to keep the vertical spacing/height
        # math below in one place.
        battle_line_index = len(lines)
        battle_line_segments = [
            ("BATTLE -- ", arcade.color.WHITE),
            (self._ship_label(attacker), self._ship_color(attacker.owner)),
            (f" ({attacker.current_hp}/{stats[attacker.kind].hp} HP)  vs  ", arcade.color.WHITE),
            (self._ship_label(defender), self._ship_color(defender.owner)),
            (f" ({defender.current_hp}/{stats[defender.kind].hp} HP)", arcade.color.WHITE),
        ]
        lines += [
            None,
            f"Round {len(battle.rounds)}: dealt {last_round.damage_to_defender}, "
            f"took {last_round.damage_to_attacker} damage",
            "[Enter] Stay and Fight        [Esc] Retreat",
        ]

        width = 560
        line_height = 24
        height = 16 + line_height * len(lines)
        left = (self.window.width - width) / 2
        top = self.window.height - 40
        accent_color = (230, 180, 40) if is_sub_contact else (200, 60, 60)

        arcade.draw_lbwh_rectangle_filled(left, top - height, width, height, (20, 20, 20, 235))
        arcade.draw_lbwh_rectangle_filled(left, top - 4, width, 4, accent_color)

        for i, line in enumerate(lines):
            y = top - 12 - (i + 1) * line_height + 6
            if i == battle_line_index:
                self._draw_text_line(battle_line_segments, self._battle_line_texts, left + 12, y)
                continue
            text_obj = self._battle_texts[i]
            text_obj.text = line
            text_obj.color = accent_color if is_sub_contact and i == 0 else arcade.color.WHITE
            text_obj.x = left + 12
            text_obj.y = y
            text_obj.draw()

    def _draw_sunk_overlay(self) -> None:
        segments = self.sunk_message + [("   (press any key to continue)", SUNK_TEXT_COLOR)]
        char_count = sum(len(text) for text, _ in segments)
        width = min(self.window.width - 40, max(360, char_count * 9 + 40))
        height = 60
        left = (self.window.width - width) / 2
        top = self.window.height - 40

        arcade.draw_lbwh_rectangle_filled(left, top - height, width, height, SUNK_BG_COLOR)
        arcade.draw_lbwh_rectangle_filled(left, top - 4, width, 4, SUNK_BORDER_COLOR)

        self._draw_text_line(segments, self._sunk_texts, self.window.width / 2, top - height / 2 - 6, center=True)

    def _draw_sub_contact_overlay(self) -> None:
        display_text = "Submerged sub encountered!   (press any key to continue)"
        width = min(self.window.width - 40, max(420, len(display_text) * 9 + 40))
        height = 60
        left = (self.window.width - width) / 2
        top = self.window.height - 40

        arcade.draw_lbwh_rectangle_filled(left, top - height, width, height, SUB_CONTACT_BG_COLOR)
        arcade.draw_lbwh_rectangle_filled(left, top - 4, width, 4, SUB_CONTACT_BORDER_COLOR)

        self._sub_contact_text.text = display_text
        self._sub_contact_text.x = self.window.width / 2
        self._sub_contact_text.y = top - height / 2 - 6
        self._sub_contact_text.draw()

    def _draw_attack_pause_overlay(self) -> None:
        segments = self.pending_attack_message + [("   (press any key to continue)", ATTACK_TEXT_COLOR)]
        char_count = sum(len(text) for text, _ in segments)
        width = min(self.window.width - 40, max(420, char_count * 9 + 40))
        height = 60
        left = (self.window.width - width) / 2
        top = self.window.height - 40

        arcade.draw_lbwh_rectangle_filled(left, top - height, width, height, ATTACK_BG_COLOR)
        arcade.draw_lbwh_rectangle_filled(left, top - 4, width, 4, ATTACK_BORDER_COLOR)

        self._draw_text_line(
            segments, self._attack_pause_texts, self.window.width / 2, top - height / 2 - 6, center=True
        )

    def _draw_training_message_overlay(self) -> None:
        """The front of `pending_training_messages`, wrapped (see
        `_wrap_tooltip_text`) across up to TRAINING_MESSAGE_MAX_LINES - 1
        lines, plus a trailing "(press any key)" footer line -- same
        gold "toast" palette as the plain, non-blocking Toast this
        replaces in training mode."""
        lines = self._wrap_tooltip_text(
            self.pending_training_messages[0], TRAINING_MESSAGE_BOX_WIDTH - 2 * TRAINING_MESSAGE_PADDING
        )
        lines.append("(press any key to continue)")
        width = TRAINING_MESSAGE_BOX_WIDTH
        height = TRAINING_MESSAGE_PADDING * 2 + TRAINING_MESSAGE_LINE_HEIGHT * len(lines)
        left = (self.window.width - width) / 2
        top = self.window.height - 40

        arcade.draw_lbwh_rectangle_filled(left, top - height, width, height, TOAST_BG_COLOR)
        arcade.draw_lbwh_rectangle_filled(left, top - 4, width, 4, TOAST_BORDER_COLOR)

        for i, line in enumerate(lines):
            text_obj = self._training_message_texts[i]
            text_obj.text = line
            text_obj.x = self.window.width / 2
            text_obj.y = top - TRAINING_MESSAGE_PADDING - (i + 1) * TRAINING_MESSAGE_LINE_HEIGHT + 6
            text_obj.draw()

    def _draw_surrender_confirm_overlay(self) -> None:
        mover_label = "Player A" if self.game_state.current_player == PLAYER_A else "Player B"
        display_text = f"{mover_label}, surrender?   [Y] Yes   (anything else cancels)"
        width = min(self.window.width - 40, max(420, len(display_text) * 9 + 40))
        height = 60
        left = (self.window.width - width) / 2
        top = self.window.height - 40

        arcade.draw_lbwh_rectangle_filled(left, top - height, width, height, SURRENDER_BG_COLOR)
        arcade.draw_lbwh_rectangle_filled(left, top - 4, width, 4, SURRENDER_BORDER_COLOR)

        self._surrender_text.text = display_text
        self._surrender_text.x = self.window.width / 2
        self._surrender_text.y = top - height / 2 - 6
        self._surrender_text.draw()

    def _draw_intro_overlay(self) -> None:
        """Training mode's welcome screen (see `intro_open`) -- same
        full-window dim-then-centered-panel look as `_draw_help_overlay`,
        just one page of wrapped welcome text and no page-switching."""
        arcade.draw_lbwh_rectangle_filled(0, 0, self.window.width, self.window.height, HELP_FADE_COLOR)

        width, height = INTRO_PANEL_WIDTH, INTRO_PANEL_HEIGHT
        left = (self.window.width - width) / 2
        top = (self.window.height + height) / 2
        bottom = top - height
        arcade.draw_lbwh_rectangle_filled(left, bottom, width, height, INTRO_PANEL_BG_COLOR)
        arcade.draw_lbwh_rectangle_filled(left, top - 4, width, 4, INTRO_PANEL_BORDER_COLOR)

        self._intro_title_text.x = self.window.width / 2
        self._intro_title_text.y = top - INTRO_PANEL_PADDING - 10
        self._intro_title_text.draw()
        self._intro_footer_text.x = self.window.width / 2
        self._intro_footer_text.y = bottom + INTRO_PANEL_PADDING - 6
        self._intro_footer_text.draw()

        self._intro_body_text.x = left + INTRO_PANEL_PADDING
        self._intro_body_text.y = top - INTRO_PANEL_PADDING - 40
        self._intro_body_text.draw()

    def _draw_help_overlay(self) -> None:
        """The help overlay (see on_key_press's `help_open` handling) --
        a full-window fade over whatever's already drawn (the normal
        frame, game-over screen included, is always fully rendered
        first; this just dims it, which is what gives the "fade the
        board" look with no change to anything drawn before it), then a
        centered panel showing whichever of the two pages `help_page`
        selects (`_draw_help_controls_page`/`_draw_help_units_page`)."""
        arcade.draw_lbwh_rectangle_filled(0, 0, self.window.width, self.window.height, HELP_FADE_COLOR)

        width, height = HELP_PANEL_WIDTH, HELP_PANEL_HEIGHT
        left = (self.window.width - width) / 2
        top = (self.window.height + height) / 2
        bottom = top - height
        arcade.draw_lbwh_rectangle_filled(left, bottom, width, height, HELP_PANEL_BG_COLOR)
        arcade.draw_lbwh_rectangle_filled(left, top - 4, width, 4, HELP_PANEL_BORDER_COLOR)

        page_title = "How to Play" if self.help_page == 0 else "Units"
        self._help_title_text.text = f"{page_title}   ({self.help_page + 1}/{HELP_PAGE_COUNT})"
        self._help_title_text.x = self.window.width / 2
        self._help_title_text.y = top - HELP_PANEL_PADDING - 10
        self._help_title_text.draw()
        self._help_footer_text.x = self.window.width / 2
        self._help_footer_text.y = bottom + HELP_PANEL_PADDING - 6
        self._help_footer_text.draw()

        content_top = top - HELP_PANEL_PADDING - 40
        if self.help_page == 0:
            self._draw_help_controls_page(left, content_top)
        else:
            self._draw_help_units_page(left, width, content_top)

    def _draw_help_controls_page(self, left: float, content_top: float) -> None:
        self._help_body_text.text = HELP_CONTROLS_TEXT
        self._help_body_text.x = left + HELP_PANEL_PADDING
        self._help_body_text.y = content_top
        self._help_body_text.draw()

    def _draw_help_units_page(self, left: float, panel_width: float, content_top: float) -> None:
        """One row per `ShipKind` -- glyph, name, then `HELP_UNITS_
        COLUMNS` read straight off the game's own current `ShipStats`
        (not a hardcoded copy), so this always matches whatever `--config`
        actually set, including a dev config that overrides them."""
        stats = self.game_state.config.ship_stats.stats
        table_left = left + HELP_PANEL_PADDING
        col_x = [table_left + HELP_UNITS_ICON_COL_WIDTH + HELP_UNITS_NAME_COL_WIDTH]
        for _ in HELP_UNITS_COLUMNS:
            col_x.append(col_x[-1] + HELP_UNITS_STAT_COL_WIDTH)

        header_y = content_top - HELP_UNITS_HEADER_HEIGHT / 2 + 4
        for header_text, x0, x1 in zip(self._help_units_header_texts, col_x, col_x[1:]):
            header_text.x = (x0 + x1) / 2
            header_text.y = header_y
            header_text.draw()
        line_y = content_top - HELP_UNITS_HEADER_HEIGHT
        arcade.draw_line(table_left, line_y, table_left + panel_width - 2 * HELP_PANEL_PADDING, line_y, arcade.color.DARK_GRAY, 1)

        for row, kind in enumerate(ShipKind):
            row_top = line_y - HELP_UNITS_ROW_HEIGHT * row
            row_mid = row_top - HELP_UNITS_ROW_HEIGHT / 2
            draw_ship_glyph(
                (table_left + HELP_UNITS_ICON_COL_WIDTH / 2, row_mid),
                HELP_UNITS_GLYPH_HEX_SIZE,
                kind,
                HELP_UNITS_GLYPH_COLOR,
            )
            name_text = self._help_units_name_texts[row]
            name_text.text = kind.value.replace("_", " ").title()
            name_text.x = table_left + HELP_UNITS_ICON_COL_WIDTH
            name_text.y = row_mid - 4
            name_text.draw()
            ship_stats = stats[kind]
            values = (ship_stats.cost, ship_stats.hp, ship_stats.damage, ship_stats.asw)
            for stat_text, value, x0, x1 in zip(self._help_units_stat_texts[row], values, col_x, col_x[1:]):
                stat_text.text = str(value)
                stat_text.x = (x0 + x1) / 2
                stat_text.y = row_mid - 4
                stat_text.draw()

        # Read live off CombatConfig (not hardcoded), same reasoning as the
        # stats table above -- stays correct under a dev config that
        # overrides these.
        combat = self.game_state.config.combat
        self._help_units_note_text.text = (
            f"Each carrier adds +{combat.ac_bonus_amount} to any friendly battle within "
            f"{combat.ac_bonus_radius} hexes (no bonus against a submerged submarine).\n"
            "ASW is the attack value used instead of Attack against a submerged submarine."
        )
        self._help_units_note_text.x = table_left
        self._help_units_note_text.y = line_y - HELP_UNITS_ROW_HEIGHT * len(ShipKind) - 20
        self._help_units_note_text.draw()

    def _draw_toasts(self) -> None:
        """Stacked, non-blocking notifications (spotted-ship or
        under-attack) in the top-right corner -- drawn every frame
        regardless of any modal overlay above (except game over, which
        returns before this is ever reached), since neither should
        interrupt whatever else is showing."""
        top = self.window.height - 60  # clears the HUD text at top-left
        right = self.window.width - TOAST_MARGIN
        left = right - TOAST_WIDTH
        shown = self._toasts[: len(self._toast_texts)]
        for i, toast in enumerate(shown):
            box_top = top - i * (TOAST_HEIGHT + 6)
            box_bottom = box_top - TOAST_HEIGHT
            arcade.draw_lbwh_rectangle_filled(left, box_bottom, TOAST_WIDTH, TOAST_HEIGHT, TOAST_BG_COLOR)
            arcade.draw_lbwh_rectangle_filled(left, box_top - 2, TOAST_WIDTH, 2, TOAST_BORDER_COLOR)
            self._draw_text_line(toast.segments, self._toast_texts[i], left + 10, box_bottom + TOAST_HEIGHT / 2 - 5)

    def _draw_turn_report(self) -> None:
        """The after-action report for the turn that just ended (both
        players' movement phases) -- HP dealt/taken and any ships lost,
        per player, covering both sides at once across the two sections.
        A sunk ship is drawn as its normal glyph with a red X over it.
        Blocks input until dismissed -- see on_key_press/on_mouse_press
        and _dismiss_turn_report."""
        gs = self.game_state
        width = TURN_REPORT_WIDTH
        height = (
            TURN_REPORT_PADDING * 2
            + TURN_REPORT_TITLE_HEIGHT
            + 2 * (TURN_REPORT_STAT_LINE_HEIGHT + TURN_REPORT_GLYPH_ROW_HEIGHT)
            + TURN_REPORT_FOOTER_HEIGHT
        )
        left = (self.window.width - width) / 2
        top = (self.window.height + height) / 2
        bottom = top - height

        arcade.draw_lbwh_rectangle_filled(left, bottom, width, height, TURN_REPORT_BG_COLOR)
        arcade.draw_lbwh_rectangle_filled(left, top - 4, width, 4, TURN_REPORT_BORDER_COLOR)

        self._turn_report_title_text.text = f"Turn {gs.turn_number} Report"
        self._turn_report_title_text.x = self.window.width / 2
        self._turn_report_title_text.y = top - TURN_REPORT_PADDING - 16
        self._turn_report_title_text.draw()

        cursor_y = top - TURN_REPORT_PADDING - TURN_REPORT_TITLE_HEIGHT
        for i, player in enumerate((PLAYER_A, PLAYER_B)):
            stats = gs.turn_stats[player]
            player_label = "Player A" if player == PLAYER_A else "Player B"

            header_text = self._turn_report_player_texts[i]
            header_text.text = f"{player_label} -- Dealt: {stats.hp_dealt}   Took: {stats.hp_taken}"
            header_text.color = PLAYER_COLORS[player]
            header_text.x = left + TURN_REPORT_PADDING
            header_text.y = cursor_y - TURN_REPORT_STAT_LINE_HEIGHT + 8
            header_text.draw()

            glyph_y = cursor_y - TURN_REPORT_STAT_LINE_HEIGHT - TURN_REPORT_GLYPH_ROW_HEIGHT / 2 + 8
            if stats.ships_lost:
                for j, kind in enumerate(stats.ships_lost):
                    cx = left + TURN_REPORT_PADDING + 30 + j * TURN_REPORT_GLYPH_SPACING
                    draw_ship_glyph((cx, glyph_y), TURN_REPORT_GLYPH_HEX_SIZE, kind, PLAYER_COLORS[player])
                    # Sized to roughly bound the largest hull (~0.5 local
                    # units * SHIP_SCALE from center) at this glyph size --
                    # a fixed multiple of hex_size, not of the individual
                    # ship's own (very different) silhouette size, so a
                    # tiny patrol boat doesn't get lost under an oversized X.
                    half = TURN_REPORT_GLYPH_HEX_SIZE * 0.55
                    arcade.draw_line(cx - half, glyph_y - half, cx + half, glyph_y + half, TURN_REPORT_SUNK_X_COLOR, 3)
                    arcade.draw_line(cx - half, glyph_y + half, cx + half, glyph_y - half, TURN_REPORT_SUNK_X_COLOR, 3)
            else:
                none_text = self._turn_report_none_texts[i]
                none_text.x = left + TURN_REPORT_PADDING
                none_text.y = glyph_y - 5
                none_text.draw()

            cursor_y -= TURN_REPORT_STAT_LINE_HEIGHT + TURN_REPORT_GLYPH_ROW_HEIGHT

        self._turn_report_footer_text.x = self.window.width / 2
        self._turn_report_footer_text.y = bottom + TURN_REPORT_FOOTER_HEIGHT / 2 - 4
        self._turn_report_footer_text.draw()

    def _training_ship_explanation(self, ship: Ship) -> str:
        """Training mode only -- a plain-language explanation appended
        under the normal ship tooltip, pulled from this ship's own live
        stats (not hardcoded numbers) so it stays accurate even under a
        custom ship_stats config."""
        all_stats = self.game_state.config.ship_stats.stats
        stats = all_stats[ship.kind]
        if ship.kind == ShipKind.SUBMARINE:
            bb_damage = all_stats[ShipKind.BATTLESHIP].damage
            punch = "same as a battleship" if stats.damage == bb_damage else f"{stats.damage} attack"
            return (
                f"Must surface or submerge at the start of its move, before it spends any "
                f"movement -- moves {stats.movement} hexes surfaced, only {stats.movement_submerged} "
                "submerged, but hidden from the enemy while submerged until it attacks or is "
                f"attacked. A heavy hitter either way ({punch}), and especially dangerous submerged "
                "against a battleship or carrier -- their own ASW is too weak to fight back at full "
                "strength."
            )
        if ship.kind == ShipKind.BATTLESHIP:
            return (
                f"Heavy hitter: {stats.damage} attack and {stats.hp} HP, but slow "
                f"(moves {stats.movement}) and costs {stats.cost} production. Only ASW "
                f"{stats.asw}, so it's an easy target for a submerged submarine."
            )
        if ship.kind == ShipKind.CARRIER:
            text = (
                f"Boosts nearby friendly ships' attack in battle. {stats.hp} HP, moves "
                f"{stats.movement}. Only ASW {stats.asw}, so it's vulnerable to a submerged "
                "submarine -- best kept behind other ships that do the actual fighting."
            )
            fow = self.game_state.config.fow
            if fow.enabled:
                text += (
                    " Spots enemy ships (other than a submerged submarine) from "
                    f"{fow.port_and_carrier_visibility_radius} hexes away, same as a friendly port."
                )
            return text
        if ship.kind == ShipKind.CRUISER:
            return (
                f"A balanced all-rounder -- {stats.damage} attack, {stats.hp} HP, moves "
                f"{stats.movement}. ASW {stats.asw} makes it moderately effective against "
                "submerged submarines."
            )
        if ship.kind == ShipKind.DESTROYER:
            sub_hp = all_stats[ShipKind.SUBMARINE].hp
            sub_punch = (
                f"can sink a submerged submarine in a single hit (ASW {stats.asw})"
                if stats.asw >= sub_hp
                else f"is very effective against submarines (ASW {stats.asw})"
            )
            return (
                f"Not as fast or as heavy a hitter as a battleship or cruiser, but costs less "
                f"({stats.cost} production) and {sub_punch}."
            )
        if ship.kind == ShipKind.PATROL_BOAT:
            return (
                f"Cheap (cost {stats.cost}) and fast (moves {stats.movement}), but very fragile "
                f"({stats.hp} HP). Good for scouting out the enemy fleet or a quick raid on an "
                "undefended port -- though a submerged submarine stays hidden even from a scout "
                "until something fights it."
            )
        return ""

    def _training_port_explanation(self, tile: Tile) -> str:
        """Training mode only -- a hovered port's plain-language
        explanation, tailored to who currently controls it relative to
        the viewer (`_display_player`) and whether it's changed hands at
        all (`Tile.port_owner`, fixed at map generation, vs. the current
        `port_display_owner`)."""
        viewer = self._display_player()
        mine = tile.port_display_owner == viewer
        captured = tile.port_display_owner != tile.port_owner
        build_repair = (
            "Ports let you repair a damaged ship or build a new one -- see the port panel "
            "for what this one is building."
        )
        if mine:
            origin = "You captured this port from the enemy." if captured else "This is one of your original ports."
            return (
                f"{origin} {build_repair} If it's captured, you won't be able to build or repair "
                "ships here anymore -- and if the enemy ends up holding every port on the map for "
                "a full turn, you lose the game."
            )
        origin = "The enemy captured this port from you." if captured else "This is one of the enemy's ports."
        return (
            f"{origin} Capture it to build and repair ships here yourself, and deny the enemy the "
            "same. Hold every port on the map for a full turn and you win the game instantly."
        )

    def _training_terrain_explanation(self, tile: Tile, coord: AxialCoord) -> str:
        """Training mode only -- same idea as `_training_ship_
        explanation`, for a hovered land/sea/port hex."""
        if tile.is_port:
            return self._training_port_explanation(tile)
        if tile.terrain == TerrainType.LAND:
            return "Land -- ships can't move onto or stop here."
        visible_hexes = self._visible_hexes()
        if visible_hexes is None or coord in visible_hexes:
            return (
                "Open sea -- ships can move, fight, and (submarines) submerge here. This hex is "
                "within sight of a friendly port or carrier, so you'd spot any enemy ship here "
                "(unless it's a submerged submarine)."
            )
        return (
            "Open sea -- ships can move, fight, and (submarines) submerge here. This hex is out "
            "of sight of any friendly port or carrier, so an enemy ship could be sitting here "
            "without you knowing."
        )

    def _wrap_tooltip_text(self, text: str, max_width: float) -> list[str]:
        """Splits `text` into lines that each fit within `max_width` --
        no cheap way to measure `arcade.Text` width before it's actually
        laid out, so this uses the same per-character estimate as
        `_draw_sunk_overlay` and friends (TOOLTIP_CHAR_WIDTH_ESTIMATE)."""
        max_chars = max(1, int(max_width / TOOLTIP_CHAR_WIDTH_ESTIMATE))
        words = text.split(" ")
        lines: list[str] = []
        current = ""
        for word in words:
            trial = f"{current} {word}" if current else word
            if current and len(trial) > max_chars:
                lines.append(current)
                current = word
            else:
                current = trial
        if current:
            lines.append(current)
        return lines

    def _draw_hover_tooltip(self, ship: Ship) -> None:
        stats = self.game_state.config.ship_stats.stats[ship.kind]
        max_movement = ship.max_movement(stats)

        lines = [
            f"{ship.kind.value.replace('_', ' ').title()} - {self._ship_label(ship)}",
            f"Movement: {ship.movement_remaining}/{max_movement}",
            f"HP: {ship.current_hp}/{stats.hp}",
            f"Damage: {stats.damage}",
        ]
        if ship.kind == ShipKind.SUBMARINE:
            lines.append("Surfaced" if ship.surfaced else "Submerged")
        else:
            lines.append(f"ASW: {stats.asw}")

        training = self.game_state.config.training.enabled
        if training:
            width = TRAINING_TOOLTIP_WIDTH
            lines.append("")
            lines.extend(self._wrap_tooltip_text(self._training_ship_explanation(ship), width - 2 * TOOLTIP_PADDING))
        else:
            width = TOOLTIP_WIDTH
        self._draw_tooltip(lines, PLAYER_COLORS[ship.owner], width)

    def _draw_port_tooltip(self, coord: AxialCoord) -> None:
        tile = self.game_state.board.get_tile(coord)
        lines = [tile.port_name or "Port"]
        training = self.game_state.config.training.enabled
        if training:
            width = TRAINING_TOOLTIP_WIDTH
            lines.append("")
            lines.extend(
                self._wrap_tooltip_text(self._training_terrain_explanation(tile, coord), width - 2 * TOOLTIP_PADDING)
            )
        else:
            width = TOOLTIP_WIDTH
        self._draw_tooltip(lines, PLAYER_COLORS[tile.port_display_owner], width)

    def _draw_terrain_tooltip(self, coord: AxialCoord) -> None:
        """Training mode only -- the land/sea counterpart to
        `_draw_port_tooltip`, for `_hovered_terrain_tile`. Neutral gray
        bar (nobody's hex), unlike a ship's or port's owner color."""
        tile = self.game_state.board.get_tile(coord)
        lines = ["Land" if tile.terrain == TerrainType.LAND else "Sea", ""]
        lines.extend(
            self._wrap_tooltip_text(
                self._training_terrain_explanation(tile, coord), TRAINING_TOOLTIP_WIDTH - 2 * TOOLTIP_PADDING
            )
        )
        self._draw_tooltip(lines, TERRAIN_TOOLTIP_BAR_COLOR, TRAINING_TOOLTIP_WIDTH)

    def _draw_tooltip(self, lines: list[str], bar_color, width: float = TOOLTIP_WIDTH) -> None:
        """Shared box/edge-flip drawing behind `_draw_hover_tooltip` (a
        hovered ship), `_draw_port_tooltip` (a hovered port), and
        `_draw_terrain_tooltip` (training mode's land/sea) -- same
        mouse-anchored, screen-edge-aware tooltip box, just different
        content, owner-colored bar, and (training mode) width."""
        height = TOOLTIP_PADDING * 2 + TOOLTIP_LINE_HEIGHT * len(lines)
        mouse_x, mouse_y = self._mouse_screen_pos

        left = mouse_x + TOOLTIP_OFFSET
        if left + width > self.window.width:
            left = mouse_x - TOOLTIP_OFFSET - width
        top = mouse_y + TOOLTIP_OFFSET + height
        if top > self.window.height:
            top = mouse_y - TOOLTIP_OFFSET

        arcade.draw_lbwh_rectangle_filled(left, top - height, width, height, TOOLTIP_BG_COLOR)
        arcade.draw_lbwh_rectangle_filled(left, top - 4, width, 4, bar_color)

        # Grow the pool rather than trust any hardcoded max line count --
        # training mode's wrapped explanation lines vary with ship stats
        # and wording, so a fixed-size pool (TOOLTIP_MAX_LINES) can't
        # safely bound them (this is what crashed before: a submarine's
        # explanation wrapped to one more line than the pool had room
        # for).
        while len(self._tooltip_texts) < len(lines):
            self._tooltip_texts.append(arcade.Text("", 0, 0, TOOLTIP_TEXT_COLOR, 12))

        for i, line in enumerate(lines):
            text_obj = self._tooltip_texts[i]
            text_obj.text = line
            text_obj.x = left + TOOLTIP_PADDING
            text_obj.y = top - TOOLTIP_PADDING - (i + 1) * TOOLTIP_LINE_HEIGHT + 4
            text_obj.draw()

    def _draw_text_line(
        self, segments: list[tuple[str, tuple]], texts: list[arcade.Text], x: float, y: float, *, center: bool = False
    ) -> None:
        """Draws `segments` (`(text, rgb color)` pairs -- see `_ship_label`/
        `_ship_color`, e.g. a colored "BB17" callsign next to plain white
        connective text) left-to-right on one line, one `arcade.Text` per
        segment abutted against the previous segment's real measured
        `content_width` (never guessed) -- `texts` must have at least
        `len(segments)` objects; any beyond that are left untouched. With
        `center=True`, `x` is the line's horizontal *center* rather than
        its left edge (used by the sunk overlay) -- requires setting every
        segment's `.text`/`.color` first to measure the total width before
        any of them can be positioned, which is why every segment gets
        `.text`/`.color` set again in the second loop even though that's
        redundant in the `center=False` case; keeping one code path for
        both is worth the trivial extra assignment."""
        if center:
            total_width = 0.0
            for (text, color), obj in zip(segments, texts):
                obj.text = text
                obj.color = color
                total_width += obj.content_width
            x -= total_width / 2
        cursor_x = x
        for (text, color), obj in zip(segments, texts):
            obj.text = text
            obj.color = color
            obj.x = cursor_x
            obj.y = y
            obj.draw()
            cursor_x += obj.content_width
