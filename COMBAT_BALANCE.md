# Combat Balance: Equal-Cost Matchup Analysis

Analytical (no map, no AI) combat simulations comparing every ship kind
against every other at matched total cost, to sanity-check whether the
`cost`/`hp`/`damage`/`asw` stats in `tla/config.py` are in line with each
other. Produced 2026-12-26; re-run after any stat change to keep this
current. The simulator lives at
`/private/tmp/claude-501/-Users-john-repos-tla/5e303436-7cdd-4992-8c61-5849100a989e/scratchpad/combat_sim.py`
(a scratch file, not part of the repo) if you want to try other fleet
mixes.

## ⚠️ Important correction, found by testing BB vs DD in a real game (2026-12-26)

The "equal-cost fleet battle" table below assumes **simultaneous
concentration of fire**: every alive ship on a side attacks every round,
pooling onto a target queue. This was a deliberate simplification for a
quick paper analysis -- but **the real engine doesn't work that way at
all**. `tla/battle.py`'s `run_battle`/`begin_engagement` only ever
resolve a strict **one attacker vs. one defender** duel -- a ship that
moves onto an enemy hex fights exactly that one ship, round after round,
until one sinks or the attacker retreats. There is no mechanic anywhere
in the engine for multiple ships to jointly focus-fire a single target
in one round.

This matters a lot in practice. Testing the fleet-simulation's headline
"DD beats BB at equal cost" claim with a real `configs/bb_vs_dd.json`
game (4 Battleships vs 10 Destroyers, both sides only ever producing
more of their own kind, driven by `NaivePolicy` on both sides, no human
involved) gave the **opposite** result, decisively and consistently
across 10 different map seeds:

| Seed | Ended by turn | BB left | DD left |
|---|---|---|---|
| 1 | 11 | 16 | 1 |
| 2 | 10 | 15 | 0 |
| 3 | 14 | 15 | 2 |
| 4 | 8 | 12 | 0 |
| 5 | 13 | 16 | 0 |
| 6 | 9 | 11 | 0 |
| 7 | 8 | 12 | 0 |
| 8 | 13 | 17 | 1 |
| 9 | 11 | 16 | 0 |
| 10 | 8 | 11 | 0 |

Battleship won every single run, usually annihilating the destroyer
fleet within 8-14 turns while losing barely any of its own ships (its
own fleet count is already higher than its starting 4 by the time each
game ends, since production kept pace throughout).

**Why**: because real combat is a sequence of individual 1-on-1 duels
(not simultaneous mass concentration), and the **1v1 reference table
below already showed Battleship cleanly beats Destroyer head-to-head**
(BB wins at 8/12 HP in 2 rounds). A real Destroyer "swarm" can't
actually gang up on one Battleship in a single round the way the
fleet-concentration model assumed -- each Destroyer has to individually
move into contact and fight its own separate duel, and Battleship wins
nearly every one of those duels outright, often with enough HP left to
immediately win its *next* one too. Positioning/movement (Battleship's
movement 4 vs Destroyer's 3) also matters here, but the dominant factor
is simply that the engine has no multi-attacker-per-round mechanic at
all, so a "concentration of fire" numbers advantage is far weaker in
practice than the idealized fleet table below suggests.

**Takeaway**: treat the "equal-cost fleet battle" table below as an
upper bound on how much a numbers advantage *could* matter under
idealized simultaneous concentration, not a prediction of real in-game
outcomes. The 1v1 reference table is the better predictor for how two
ship kinds actually fare against each other in a real game -- confirmed
here for BB vs DD, worth re-checking the same way (via a
`configs/*_by_player.json` scenario, see below) for any other matchup
before trusting the fleet table's verdict on it.

## Where's the actual balance point? (4 BB vs N DD sweep, 2026-12-26)

A human playing the Destroyer side of `configs/bb_vs_dd.json` (10 DD)
lost even while deliberately concentrating fire -- confirming the fleet
table's numbers advantage doesn't translate to real play the way it
looks on paper. Swept the Destroyer count (Battleship fixed at 4,
production restricted the same as before) across 10 map seeds per data
point, AI vs AI (`NaivePolicy` both sides), to find where it actually
balances:

| DD count | DD total cost | Cost ratio (DD:BB) | BB wins | DD wins |
|---|---|---|---|---|
| 40 | 160 | 4:1 | 10/10 | 0/10 |
| 50 | 200 | 5:1 | 10/10 | 0/10 |
| 60 | 240 | 6:1 | 8/10 | 2/10 |
| 70 | 280 | 7:1 | 7/10 | 3/10 |
| 80 | 320 | 8:1 | 6/10 | 4/10 |
| **85** | **340** | **8.5:1** | **5/10** | **5/10** |
| 90 | 360 | 9:1 | 6/10 | 4/10 |
| 95 | 380 | 9.5:1 | 4/10 | 6/10 |
| 100 | 400 | 10:1 | 4/10 | 6/10 |
| 110 | 440 | 11:1 | 3/10 | 7/10 |
| 120 | 480 | 12:1 | 4/10 | 6/10 |

**Balance point: ~85 Destroyers vs 4 Battleships (an exact 5/10 split)
-- roughly 8.5x the Battleship fleet's total cost**, not the ~1x
(10 DD) the per-cost stat arithmetic predicted. The "DD beats BB at
equal cost" claim from the idealized fleet table overstates Destroyer's
real-game effectiveness against Battleship by close to an order of
magnitude.

**Bigger finding: the outcome is heavily map-dependent, not just
DD-count-dependent.** Seeds 1, 5, and 7 stay Battleship wins all the way
out to 120 Destroyers (30x cost!), while seeds 2, 3, 4, 6, 8, 9 flip to
Destroyer wins as early as 60-70 DD. Same ships, same stats, wildly
different outcomes depending on the map. Not yet confirmed directly
(would need to compare a replay of e.g. seed 1 vs. seed 3), but the
likely mechanism, consistent with the strict-1v1-duel finding above: on
some maps the geography forces Destroyers through a narrow front and
they get picked off sequentially one at a time; on others they can
spread out and dogpile multiple Battleships in parallel. This would also
explain why concentrating fire as the human Destroyer player didn't
help -- concentration only works if the map actually lets your ships
reach the target together.

Reproduce with `scratchpad`'s `dd_sweep.py` (not part of the repo --
`PYTHONPATH=<repo root> python3 dd_sweep.py <comma-separated DD counts>
<seeds per count> <starting seed>`), or by hand via `configs/bb_vs_dd.
json` with `fleet_by_player.b.destroyer` edited to the count you want.

## Testing a matchup for real: per-player fleet/production configs

`tla/config.py`'s `FleetConfig.counts_by_player` and `ProductionConfig.
build_order_by_player` (added 2026-12-26) let a config give the two
sides genuinely different starting fleets and build orders, instead of
the engine's normal symmetric behavior -- exactly what's needed to set
up and actually play out one of this document's equal-cost matchups.
See `configs/bb_vs_dd.json` for the BB-vs-DD scenario above; launch it
with e.g.:

```
python main.py --config configs/bb_vs_dd.json --ai b   # you play Player A (BB) vs an AI Player B (DD)
python main.py --config configs/bb_vs_dd.json --ai a   # the reverse
python main.py --config configs/bb_vs_dd.json          # control both sides yourself
python main.py --config configs/bb_vs_dd.json --replay out.jsonl   # capture a log for replay_gui.py
```

JSON shape (top-level, siblings of the existing `"fleet"`/`"production"`
keys):

```json
{
  "fleet_by_player": { "a": {"battleship": 4}, "b": {"destroyer": 10} },
  "production_by_player": { "a": {"build_order": ["battleship"]}, "b": {"build_order": ["destroyer"]} }
}
```

A side with no entry in either falls back to the shared `"fleet"`/
`"production"` keys as always -- this is purely additive, every existing
config's symmetric behavior is unchanged.

## Methodology

- **Simultaneous rounds**, exactly like `tla/battle.py`'s real
  `resolve_round`: both sides compute damage from the start-of-round
  state, then it's applied all at once. A ship that's about to die this
  round still deals its own damage this round.
- **Submerged-submarine rule** (from `tla/battle.py`): attacking a
  submerged submarine uses the attacker's **ASW** stat instead of
  **Attack**. A submerged submarine's own outgoing attack is unaffected
  -- always its normal Attack stat. Submerging only changes how hard the
  sub is to hit, not what it hits with.
- **Concentration of fire**: each side walks its own fixed queue of
  enemy ships, putting just enough shots into the front (already-
  damaged, if any) ship to finish it off, then spills any remaining
  attacking ships onto the next one. Partial damage on a ship carries
  into the next round. One attacking ship only ever has ONE engagement
  per round -- its damage never splits across multiple targets, even if
  it's more than the target it hits needed.
- **No carrier air-cover bonus modeled.** That bonus (`CombatConfig.
  ac_bonus_radius`/`ac_bonus_amount`) requires map adjacency between a
  carrier and the battle hex, which this analysis deliberately has no
  concept of (no positions, ships just line up and fight). This means
  **Carrier's poor 1v1/fleet showing below should not be read as "Carrier
  is undercosted"** -- its real value is the aura it gives to nearby
  ships, which isn't exercised here at all.
- "Equal cost" fleet sizes are `lcm(costA, costB) / cost` on each side,
  so both sides spend exactly the same total cost (except where a ratio
  doesn't divide evenly, noted inline).
- A "Draw" means both sides were wiped out in the same round (mutual
  destruction) -- a legitimate possible outcome under these rules, not a
  simulation bug.

## Current ship stats (`tla/config.py`)

| Ship | Cost | HP | Attack | ASW | dmg/cost | hp/cost | asw/cost |
|---|---|---|---|---|---|---|---|
| Battleship (BB) | 10 | 12 | 4 | 1 | 0.40 | 1.20 | 0.10 |
| Carrier (CV) | 10 | 7 | 2 | 1 | 0.20 | 0.70 | 0.10 |
| Cruiser (CA) | 7 | 8 | 3 | 2 | 0.43 | 1.14 | 0.29 |
| Destroyer (DD) | 4 | 6 | 2 | 4 | 0.50 | 1.50 | 1.00 |
| Submarine (SS) | 4 | 4 | 4 | 1 | 1.00 | 1.00 | 0.25 |
| Patrol Boat (PB) | **2** | 2 | 1 | 2 | 0.50 | 1.00 | 1.00 |

Patrol Boat's cost was **changed from 1 to 2** on 2026-12-26 as a direct
result of this analysis (see "Patrol Boat cost change" below).

## 1v1 reference duels

One ship of each kind vs one of the other -- not cost-matched, just for
intuition.

| A | B | Winner | A left (HP) | B left (HP) | Rounds |
|---|---|---|---|---|---|
| BB | CV | A | 1 (8) | 0 | 2 |
| BB | CA | A | 1 (6) | 0 | 2 |
| BB | DD | A | 1 (8) | 0 | 2 |
| BB | PB | A | 1 (11) | 0 | 1 |
| BB | SS surfaced | A | 1 (8) | 0 | 1 |
| BB | SS submerged | B | 0 | 1 (1) | 3 |
| CV | CA | B | 0 | 1 (2) | 3 |
| CV | DD | A | 1 (1) | 0 | 3 |
| CV | PB | A | 1 (6) | 0 | 1 |
| CV | SS surfaced | Draw | 0 | 0 | 2 |
| CV | SS submerged | B | 0 | 1 (2) | 2 |
| CA | DD | A | 1 (4) | 0 | 2 |
| CA | PB | A | 1 (7) | 0 | 1 |
| CA | SS surfaced | Draw | 0 | 0 | 2 |
| CA | SS submerged | Draw | 0 | 0 | 2 |
| DD | PB | A | 1 (5) | 0 | 1 |
| DD | SS surfaced | Draw | 0 | 0 | 2 |
| DD | SS submerged | A | 1 (2) | 0 | 1 |
| PB | SS surfaced | B | 0 | 1 (3) | 1 |
| PB | SS submerged | B | 0 | 1 (2) | 1 |
| SS surfaced | SS submerged | B (submerged) | 0 | 1 (3) | 1 |

## Equal-cost fleet battles (the main event)

| Fleet A (cost) | Fleet B (cost) | Winner | Survivors left (HP) | Rounds |
|---|---|---|---|---|
| 1 BB (10) | 1 CV (10) | BB | 1 BB (8) | 2 |
| 7 BB (70) | 10 CA (70) | **Draw** (both wiped) | 0 / 0 | 7 |
| 2 BB (20) | 5 DD (20) | DD | 3 DD (14) | 3 |
| 1 BB (10) | 5 PB (10) | PB | 2 PB (4) | 3 |
| 2 BB (20) | 5 SS surfaced (20) | SS | 2 SS (8) | 2 |
| 2 BB (20) | 5 SS submerged (20) | SS | all 5 SS (17) | 2 |
| 7 CV (70) | 10 CA (70) | CA | 7 CA (56) | 3 |
| 2 CV (20) | 5 DD (20) | DD | 4 DD (24) | 2 |
| 1 CV (10) | 5 PB (10) | PB | 3 PB (6) | 2 |
| 2 CV (20) | 5 SS surfaced (20) | SS | 4 SS (16) | 1 |
| 2 CV (20) | 5 SS submerged (20) | SS | all 5 SS (18) | 1 |
| 4 CA (28) | 7 DD (28) | DD | 3 DD (18) | 3 |
| 2 CA (14) | 7 PB (14) | PB | 1 PB (2) | 4 |
| 4 CA (28) | 7 SS surfaced (28) | SS | 5 SS (17) | 2 |
| 4 CA (28) | 7 SS submerged (28) | SS | 5 SS (18) | 2 |
| 1 DD (4) | 2 PB (4) | DD | 1 DD (3) | 2 |
| 1 DD (4) | 1 SS surfaced (4) | **Draw** | 0 / 0 | 2 |
| 6 DD (24) | 6 SS surfaced (24) | **Draw** | 0 / 0 | 4 |
| 1 DD (4) | 1 SS submerged (4) | DD | 1 DD (2) | 1 |
| 6 DD (24) | 6 SS submerged (24) | DD | 3 DD (18) | 1 |
| 1 SS surfaced (4) | 2 PB (4) | SS | 1 SS (1) | 2 |
| 1 SS submerged (4) | 2 PB (4) | PB | 1 PB (2) | 1 |

## Patrol Boat cost change (1 → 2, 2026-12-26)

At cost 1, Patrol Boat had by far the best HP-per-cost (2.0) and
ASW-per-cost (2.0) of anything in the roster, and won every equal-cost
matchup it was in, usually with most of its fleet still standing (e.g.
4 PB vs 1 BB left 8/10 PB alive). It even beat Destroyer and both
submarine states outright.

At cost 2, PB's ratios drop to dmg/cost 0.50, hp/cost 1.00, asw/cost
1.00 -- it still beats BB/CV/CA, but far more narrowly (CA vs PB went
from 5 survivors to 1), and it now **loses** to Destroyer and to a
**surfaced** submarine (it still beats a submerged one). See the
surfaced-vs-submerged flip explained below.

### Why a surfaced submarine now beats 2 Patrol Boats, but submerged loses

```
1 SS surfaced vs 2 PB:
  Round 1: SS (dmg 4) one-shots PB#1. The 2 PB only deal dmg=1 each (SS
           not submerged) = 2 total -> SS drops to 2 HP, survives.
  Round 2: SS (dmg 4) one-shots PB#2. The 1 remaining PB deals 1 more
           -> SS at 1 HP.
  -> SS wins: 1 HP left, both PB dead.

1 SS SUBMERGED vs 2 PB:
  Round 1: SS still deals dmg 4 (submerging never changes its own
           attack), one-shots a PB. But PB now uses ASW=2 against it
           (not dmg=1) -- 2 PB x 2 ASW = 4, exactly enough to sink the
           sub in this same round.
  -> PB wins: SS dead, 1 PB survives untouched.
```

At the old cost (4 PB), this didn't matter -- PB always had spare ASW
capacity beyond what was needed to one-round-kill a submerged sub, so
the outcome (3 PB left) was identical either way. At the new cost there
are only 2 PB, with none to spare: submerging lets them land the kill in
a single round instead of two, so the sub never gets its second swing
in. Net effect: against patrol boats specifically, submerging is now the
*worse* choice for the sub.

## Findings worth a look

1. **Destroyer is the strongest cost-efficient unit in the roster.** It
   wins or draws against literally everything else at equal cost (wins
   vs BB, CV, CA, and now PB too; only *draws* with a surfaced
   submarine; beats a submerged one outright). Its dmg/cost (0.50) and
   asw/cost (1.00) now exactly tie the just-rebalanced Patrol Boat's,
   while its hp/cost (1.50) is the highest of any ship in the game --
   Destroyer weakly dominates Patrol Boat on every combat-relevant ratio
   except raw speed (movement 3 vs PB's 6). If that's not the intended
   design, Destroyer is the next thing worth tuning (a small cost bump,
   or a stat trim).
2. **Battleship, the single most expensive unit, has a losing
   record**: beats only Carrier outright, draws with Cruiser, and loses
   to Destroyer and both submarine states. Its only edge is raw HP in a
   1v1. Worth deciding whether a "flagship" unit should be expected to
   win more of its matchups, or whether losing to cheaper swarms is
   intended.
3. **Carrier's weak standalone showing is probably not a real
   problem** -- it's entirely explained by this analysis excluding the
   carrier air-cover bonus (no map/positions modeled). Don't tune
   Carrier's base stats off of this data alone; if it still looks weak
   *with* the aura bonus accounted for (e.g. via self-play /
   `tla.ai.scoring.matchup_score`, which already models the bonus), that
   would be the real signal.
4. **Cruiser is the best-balanced all-rounder observed**: an exact draw
   with Battleship at scale, a clean win over Carrier, losses to
   Destroyer and submarines -- no outcome looks lopsided in either
   direction.
