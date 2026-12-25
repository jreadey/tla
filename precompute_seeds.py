"""Finds map seeds that are playable on the very first generation attempt
for a given map/port config, and writes them into tla/seed_pools.py --
see that module's own docstring for why "first attempt" specifically (so
using a pooled seed later is just an ordinary generate_map(seed=...) call
that happens to need no retries, not a separate code path).

Run once per distinct (MapConfig, PortConfig) profile you want faster
game starts for -- e.g. the web build's own default (see web/js/main.js's
DEFAULT_CONFIG/MULTIPLAYER_CONFIG, which share one profile) or a desktop
--config file:

    python3 precompute_seeds.py --width 20 --height 12 --noise-scale 6.0 \\
        --ports-per-player 2 --min-port-spacing 2 --count 1000

    python3 precompute_seeds.py --config configs/dev.json --count 1000

Merges into tla/seed_pools.py's existing SEED_POOLS rather than
overwriting other profiles already recorded there. Safe to re-run for the
same profile (e.g. to grow the pool) -- existing seeds for that profile
are kept, new ones are appended up to --count.

Pure stdlib + this project's own package, no extra dependencies.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from tla.config import Config, MapConfig, PortConfig
from tla.mapgen import _derive_seed, _generate_map_once, _map_is_playable
from tla.seed_pools import SEED_POOLS, profile_key

SEED_POOLS_PATH = Path(__file__).resolve().parent / "tla" / "seed_pools.py"


def _is_first_attempt_playable(map_config: MapConfig, port_config: PortConfig, seed: int) -> bool:
    board = _generate_map_once(map_config, port_config, _derive_seed(seed, 0))
    return _map_is_playable(board, map_config, port_config)


def find_seeds(map_config: MapConfig, port_config: PortConfig, count: int, *, start: int = 0) -> list[int]:
    """Candidate seeds tried in order starting at `start` -- deterministic
    and reproducible, not random, so re-running finds the same seeds in
    the same order (useful for growing an existing pool without
    duplicating work already done below wherever it left off)."""
    found = []
    candidate = start
    while len(found) < count:
        if _is_first_attempt_playable(map_config, port_config, candidate):
            found.append(candidate)
        candidate += 1
    return found


def _write_seed_pools_module(pools: dict[str, list[int]]) -> None:
    pools_literal = json.dumps(pools, indent=4, sort_keys=True)
    # json's {"key": [1, 2]} is already valid Python for a str-keyed dict
    # of int lists -- no further formatting needed.
    text = SEED_POOLS_PATH.read_text()
    marker = "SEED_POOLS: dict[str, list[int]] = "
    start = text.index(marker)
    text = text[:start] + marker + pools_literal + "\n"
    SEED_POOLS_PATH.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="Config JSON file to read map/ports from (like main.py --config)")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--noise-scale", type=float)
    parser.add_argument("--ports-per-player", type=int)
    parser.add_argument("--min-port-spacing", type=int)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--start", type=int, default=0, help="First candidate seed to try (default 0)")
    args = parser.parse_args()

    if args.config:
        config = Config.from_dict(json.loads(args.config.read_text()))
    else:
        config = Config()
    overrides = {}
    for field in ("width", "height"):
        value = getattr(args, field)
        if value is not None:
            overrides[field] = value
    if args.noise_scale is not None:
        overrides["noise_scale"] = args.noise_scale
    map_config = replace(config.map, **overrides)

    port_overrides = {}
    if args.ports_per_player is not None:
        port_overrides["ports_per_player"] = args.ports_per_player
    if args.min_port_spacing is not None:
        port_overrides["min_port_spacing"] = args.min_port_spacing
    port_config = replace(config.ports, **port_overrides)

    key = profile_key(map_config, port_config)
    existing = SEED_POOLS.get(key, [])
    print(
        f"Profile {key}: {map_config.width}x{map_config.height}, "
        f"noise_scale={map_config.noise_scale}, {port_config.ports_per_player} ports/side "
        f"-- {len(existing)} seeds already pooled, finding {args.count} more"
    )
    start = time.monotonic()
    new_seeds = find_seeds(map_config, port_config, args.count, start=args.start)
    elapsed = time.monotonic() - start
    print(f"Found {len(new_seeds)} seeds in {elapsed:.1f}s ({elapsed / max(len(new_seeds), 1):.3f}s/seed)")

    merged = sorted(set(existing) | set(new_seeds))
    pools = dict(SEED_POOLS)
    pools[key] = merged
    _write_seed_pools_module(pools)
    print(f"Wrote {len(merged)} total seeds for profile {key} to {SEED_POOLS_PATH}")


if __name__ == "__main__":
    main()
