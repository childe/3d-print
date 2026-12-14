import numpy as np
import pytest
import trimesh

from foil_reflector_bracket_v3 import (
    TILT_MAX,
    WHEEL_PITCH_R,
    WORM_AXIS_X,
    WORM_HANDWHEEL_D,
    WORM_HANDWHEEL_T,
    WORM_JOURNAL_D,
    WORM_JOURNALS,
    WORM_LENGTH,
    WORM_MODULE,
    YAW_MAX,
    make_worm,
    make_worm_wheel,
    nut_y,
    place_worm_for_test,
    screw_lead_angle,
    tilt_turns,
    wheel_tip_r,
    wheel_tooth_tip_width,
    worm_lead_angle,
    worm_outer_r,
    worm_phase,
    yaw_turns,
)


def rot_z(deg):
    return trimesh.transformations.rotation_matrix(np.radians(deg), [0, 0, 1])


def clash_volume(a, b):
    """两件的干涉体积；交集为空时 trimesh 算质心会除以 0，屏蔽这条无关警告"""
    with np.errstate(invalid="ignore", divide="ignore"):
        return a.intersection(b).volume


def test_self_locking_lead_angles():
    assert worm_lead_angle() <= 6.0
    assert screw_lead_angle() <= 6.0


def test_handwheel_turns_within_20():
    assert abs(yaw_turns(YAW_MAX)) * 2 <= 20
    assert abs(tilt_turns(TILT_MAX)) <= 20


def test_nut_travel_matches_v2_geometry():
    assert nut_y(0) == pytest.approx(-7.4, abs=0.1)
    assert nut_y(40) == pytest.approx(41.2, abs=0.1)


@pytest.fixture(scope="module")
def wheel():
    return make_worm_wheel()


@pytest.mark.parametrize("yaw", [-50, -42.7, -7.3, 0, 13.1, 36.5, 50])
def test_worm_meshes_any_angle(wheel, yaw):
    wheel = wheel.copy().apply_transform(rot_z(yaw))
    worm = place_worm_for_test(yaw)
    assert clash_volume(wheel, worm) < 0.5  # 不干涉
    # 啮合：蜗杆螺纹外包络伸进蜗轮齿圈至少 0.8 倍模数
    assert (
        WORM_AXIS_X - worm_outer_r() < WHEEL_PITCH_R + WORM_MODULE - 0.8 * WORM_MODULE
    )
    # 蜗轮齿顶截短后，按实际齿顶圆再查一次
    assert WORM_AXIS_X - worm_outer_r() < wheel_tip_r() - 0.8 * WORM_MODULE


@pytest.mark.parametrize("yaw", [0, 13.1])
def test_worm_half_pitch_off_clashes(wheel, yaw):
    """反证：蜗杆多转半圈（错开半个轴向齿距）而蜗轮不动，必须明显干涉，
    说明上面的“不干涉”是蜗轮齿真的卡在螺纹之间，而不是两者没碰到"""
    wheel = wheel.copy().apply_transform(rot_z(yaw))
    worm = place_worm_for_test(yaw, extra_phase=np.pi)
    assert clash_volume(wheel, worm) > 1.0


def test_worm_phase_matches_turns():
    assert worm_phase(6.0) == pytest.approx(2 * np.pi * yaw_turns(6.0))


def test_wheel_and_worm_printable():
    for m in (make_worm_wheel(), make_worm()):
        assert m.is_watertight and max(m.extents) <= 180


def test_worm_layout():
    worm = make_worm()
    (x0, y0, z0), (x1, y1, z1) = worm.bounds
    assert y1 - y0 == pytest.approx(WORM_LENGTH, abs=0.01)
    assert x1 - x0 == pytest.approx(WORM_HANDWHEEL_D, abs=0.5)
    # 手轮在 −y 端：最低 WORM_HANDWHEEL_T 一段是整个手轮盘
    s = worm.section(
        plane_origin=[0, y0 + WORM_HANDWHEEL_T / 2, 0], plane_normal=[0, 1, 0]
    )
    assert np.ptp(s.vertices[:, 0]) == pytest.approx(WORM_HANDWHEEL_D, abs=0.5)
    # 轴颈是光圆柱：截面上所有点离轴 WORM_JOURNAL_D/2
    for ya, yb in WORM_JOURNALS:
        for y in np.linspace(ya + 0.3, yb - 0.3, 4):
            s = worm.section(plane_origin=[0, y, 0], plane_normal=[0, 1, 0])
            r = np.hypot(s.vertices[:, 0], s.vertices[:, 2])
            assert r == pytest.approx(WORM_JOURNAL_D / 2, abs=0.05)


def test_wheel_tooth_tip_wide_enough():
    """蜗轮平放打印，齿顶宽 ≥ 1.0 mm（0.4 喷嘴至少两条线）"""
    assert wheel_tooth_tip_width() >= 1.0


def test_worm_no_shallow_overhang_as_printed():
    """竖着打印（手轮贴平台）：朝下的面都不比 45° 更平（贴平台的手轮底面除外）"""
    m = make_worm()
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    m.apply_translation([0, 0, -m.bounds[0][2]])
    assert m.bounds[1][2] == pytest.approx(WORM_LENGTH)
    # 手轮在平台上：最低一层就是整个手轮盘
    assert np.ptp(m.vertices[m.vertices[:, 2] < 0.01][:, 0]) == pytest.approx(
        WORM_HANDWHEEL_D, abs=0.5
    )
    n = m.face_normals
    above = m.triangles[:, :, 2].min(axis=1) > 0.5
    shallow = (n[:, 2] < -np.cos(np.radians(45))) & above
    assert m.area_faces[shallow].sum() < 5.0
