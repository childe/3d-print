import pytest

from foil_reflector_bracket_v3 import (
    TILT_MAX,
    YAW_MAX,
    nut_y,
    screw_lead_angle,
    tilt_turns,
    worm_lead_angle,
    yaw_turns,
)


def test_self_locking_lead_angles():
    assert worm_lead_angle() <= 6.0
    assert screw_lead_angle() <= 6.0


def test_handwheel_turns_within_20():
    assert abs(yaw_turns(YAW_MAX)) * 2 <= 20
    assert abs(tilt_turns(TILT_MAX)) <= 20


def test_nut_travel_matches_v2_geometry():
    assert nut_y(0) == pytest.approx(-7.4, abs=0.1)
    assert nut_y(40) == pytest.approx(41.2, abs=0.1)
