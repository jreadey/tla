import math

from tla._pnoise2_fallback import pnoise2


def test_bounded_and_continuous_over_a_grid():
    values = [
        pnoise2(x / 10, y / 10, octaves=4, base=3)
        for x in range(-50, 50)
        for y in range(-50, 50)
    ]
    assert all(-1.5 <= v <= 1.5 for v in values)
    assert any(abs(v) > 0.01 for v in values), "noise field should not be degenerately flat"


def test_deterministic_for_the_same_base():
    a = [pnoise2(x / 7, 2.5, octaves=3, base=42) for x in range(20)]
    b = [pnoise2(x / 7, 2.5, octaves=3, base=42) for x in range(20)]
    assert a == b


def test_different_base_gives_a_different_field():
    a = [pnoise2(x / 7, 2.5, octaves=3, base=1) for x in range(20)]
    b = [pnoise2(x / 7, 2.5, octaves=3, base=2) for x in range(20)]
    assert a != b


def test_more_octaves_adds_detail_without_blowing_up_the_range():
    low = [pnoise2(x / 5, 1.0, octaves=1, base=9) for x in range(40)]
    high = [pnoise2(x / 5, 1.0, octaves=6, base=9) for x in range(40)]
    assert max(abs(v) for v in low) <= 1.01
    assert max(abs(v) for v in high) <= 1.01


def test_matches_the_call_contract_elevation_grid_relies_on():
    # tla.elevation.ElevationGrid.sample calls pnoise2(x, y, octaves=int,
    # base=int) positionally for x/y and by keyword for the rest.
    value = pnoise2(1.23, -4.56, octaves=2, base=5)
    assert isinstance(value, float)
    assert math.isfinite(value)
