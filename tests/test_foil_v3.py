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


# ===================== Task 3：新挂钩、转盘 =====================

from printcheck import (
    bed_contact_area,
    end_held_strips,
    floating_floor_area,
    floating_islands,
)  # noqa: E402

from foil_reflector_bracket_v3 import (  # noqa: E402
    CLAMP_PROTRUDE_MAX,
    make_disc_lock_pin,
    place_disc_lock_pin,
    WORM_INSERT_DIR,
    DISC_TOP,
    PROTRUDE_MAX,
    WORM_Z,
    YAW_AXIS_Y,
    YAW_STOP_DEG,
    build_clamp_check,
    build_disc,
    build_hook,
    make_disc_bolt,
    make_worm_cap,
    place_disc_bolt,
    place_worm,
    place_worm_caps,
    print_orient_cap,
    print_orient_hook,
    worm_local_to_assembly,
    yaw_matrix,
)


@pytest.fixture(scope="module")
def hook_plain():
    """不带弹性垫圈的挂钩：转盘和挂钩的干涉检查用"""
    return build_hook(with_washer=False)


@pytest.fixture(scope="module")
def hook_full():
    return build_hook()


@pytest.fixture(scope="module")
def disc():
    return build_disc()


@pytest.fixture(scope="module")
def caps():
    return place_worm_caps()


def disc_at(disc, yaw):
    return disc.copy().apply_transform(yaw_matrix(yaw))


@pytest.mark.parametrize("t", [54, 55, 57])
def test_hook_fits_bar_and_wheel_stays_inside(t):
    hook, bar, screw = build_clamp_check(t)
    assert clash_volume(hook, bar) < 1e-3
    assert clash_volume(hook, screw) < 1e-3  # 顶紧螺丝螺纹相位对齐后不干涉
    assert screw.bounds[1][1] == pytest.approx(55 - t, abs=0.05)  # 螺丝尖贴住方钢
    worm = make_worm().apply_transform(worm_local_to_assembly())
    assert worm.bounds[0][1] >= -PROTRUDE_MAX
    assert build_hook().bounds[0][1] >= -PROTRUDE_MAX


@pytest.mark.parametrize("t", [54, 55, 57])
def test_clamp_knob_within_v2_limit(t):
    """复用的 v2 顶紧旋钮全长 17.5：按 v2 已验收的 18 mm 上限检查（PROTRUDE_MAX 只管新零件）"""
    hook, bar, screw = build_clamp_check(t)
    assert screw.bounds[0][1] >= (55 - t) - CLAMP_PROTRUDE_MAX - 1e-6


def test_stack_heights(disc):
    # 蜗杆轴高 = 蜗轮齿宽中面；转盘顶面在 DISC_TOP
    assert worm_local_to_assembly()[:3, 3] == pytest.approx(
        [WORM_AXIS_X, YAW_AXIS_Y, WORM_Z]
    )
    d = disc
    assert d.bounds[1][2] == pytest.approx(DISC_TOP, abs=0.01)
    assert d.bounds[0][2] == pytest.approx(WORM_Z - 4.0, abs=0.01)


@pytest.mark.parametrize("yaw", range(-50, 51, 10))
def test_disc_turns_without_hitting_hook(hook_plain, disc, yaw):
    assert clash_volume(disc_at(disc, yaw), hook_plain) < 0.5


def test_yaw_stops_at_50(hook_plain, disc):
    assert YAW_STOP_DEG == 50
    for y in (-51.5, 51.5):
        assert clash_volume(disc_at(disc, y), hook_plain) > 1
    for y in (-49, 49):
        assert clash_volume(disc_at(disc, y), hook_plain) < 0.5


def test_end_held_strip_check_flags_old_washer_arm():
    """打印检查自证：旧垫圈悬臂（沿 y、两侧和下面都悬空、只有根部连着墙，
    打印时下表面 1.6 × 14.5）会被找出来；沿长边连着墙的窄唇不算"""
    wall = trimesh.creation.box(extents=[10, 2, 10])
    wall.apply_translation([5, 1, 5])
    arm = trimesh.creation.box(extents=[1.6, 14.5, 4])
    arm.apply_translation([4.8, 2 + 7.25 - 0.01, 7])
    old = trimesh.boolean.union([wall, arm], engine="manifold")
    assert len(end_held_strips(old)) == 1
    lip = trimesh.creation.box(extents=[10, 2, 1])
    lip.apply_translation([5, 3 - 0.01, 5.5])
    assert end_held_strips(trimesh.boolean.union([wall, lip], engine="manifold")) == []


def test_disc_retained(hook_full):
    bolt = place_disc_bolt()  # 螺丝随转盘，装配坐标
    assert clash_volume(bolt, hook_full) < 1e-3  # 螺丝头离托架底面有间隙
    assert clash_volume(bolt.copy().apply_translation([0, 0, 0.2]), hook_full) < 1e-3
    # 往上掀 0.5 mm 时螺丝头已经顶住托架底面
    assert clash_volume(bolt.copy().apply_translation([0, 0, 0.5]), hook_full) > 0.1


@pytest.mark.parametrize("yaw", [-50, 0, 37])
def test_disc_bolt_thread_fits_disc(disc, yaw):
    assert clash_volume(place_disc_bolt(yaw), disc_at(disc, yaw)) < 1e-3


def test_disc_bolt_locked_against_turning(hook_full, disc):
    """防松方销插好后螺丝不能相对转盘转（转 4° 就压到方销）；螺丝和方销随转盘 ±50° 不碰挂钩"""
    bolt, pin = place_disc_bolt(), place_disc_lock_pin()
    d0 = disc_at(disc, 0)
    assert clash_volume(pin, d0) < 1e-3
    assert clash_volume(pin, bolt) < 1e-3
    for a in (-4, 4):
        turned = bolt.copy().apply_transform(
            yaw_matrix(0) @ rot_z(a) @ np.linalg.inv(yaw_matrix(0))
        )
        assert clash_volume(turned, pin) > 0.05
    assert pin.bounds[1][2] < DISC_TOP  # 方销不高出转盘顶面
    assert bolt.bounds[1][2] < DISC_TOP
    for yaw in (-50, 0, 50):
        assert clash_volume(place_disc_bolt(yaw), hook_full) < 1e-3
        assert clash_volume(place_disc_lock_pin(yaw), hook_full) < 1e-3


def test_disc_lock_pin_printable_lying():
    pin = make_disc_lock_pin().apply_transform(
        trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    )
    pin.apply_translation(-pin.bounds[0])
    _check_print(pin, min_bed=5)


def test_washer_fingers_preload_disc(disc):
    """托架顶面的 3 片悬臂垫圈伸进装好的转盘底面一点点：有预压，但不多"""
    v = clash_volume(build_hook(), disc_at(disc, 0))
    assert 0 < v < 20


@pytest.mark.parametrize("yaw", [-50, -23.4, 0, 8.9, 50])
def test_worm_in_cradle_clears_hook_and_caps(hook_full, caps, yaw):
    worm = place_worm(yaw)
    assert clash_volume(worm, hook_full) < 1e-3
    assert clash_volume(worm, caps) < 1e-3


@pytest.mark.parametrize("yaw", [-50, -17.7, 0, 31.2, 50])
def test_worm_meshes_with_disc_in_assembly(disc, yaw):
    """装配坐标下蜗杆（含手轮）和整个转盘：只在啮合处靠近，不干涉"""
    assert clash_volume(place_worm(yaw), disc_at(disc, yaw)) < 0.5


def test_worm_thrust_taken_by_cradle_faces(hook_full):
    """蜗杆沿轴向只有约 0.2 mm 窜动：+y 由螺纹平端面顶托架，−y 由螺纹端部锥面顶托架"""
    worm = place_worm(0)
    for dy in (-0.1, 0.1):
        assert clash_volume(worm.copy().apply_translation([0, dy, 0]), hook_full) < 1e-3
    for dy in (-0.5, 0.5):
        assert clash_volume(worm.copy().apply_translation([0, dy, 0]), hook_full) > 0.05


def test_worm_installs_along_cradle_opening(hook_full):
    """托架开口朝斜上方（−x、+z 方向）：蜗杆沿这个方向放进去，一路不碰挂钩"""
    worm = place_worm(0)
    d = np.asarray(WORM_INSERT_DIR, float)
    for s in (1, 3, 8, 20):
        assert clash_volume(worm.copy().apply_translation(-s * d), hook_full) < 1e-3


def test_caps_hold_worm(caps):
    """盖上盖子后，蜗杆沿开口方向退 1 mm 就碰盖子"""
    worm = place_worm(0)
    d = np.asarray(WORM_INSERT_DIR, float)
    assert clash_volume(worm.copy().apply_translation(-1.0 * d), caps) > 0.5


def test_caps_fit_cradle_and_clear_disc(hook_full, disc, caps):
    assert clash_volume(caps, hook_full) < 1e-3
    for yaw in (-50, 0, 50):
        assert clash_volume(caps, disc_at(disc, yaw)) < 1e-3
    assert len(caps.split(only_watertight=False)) == 3  # 三处托架各一个盖子


def _caps_sorted():
    caps = place_worm_caps().split(only_watertight=False)
    return sorted(caps, key=lambda c: c.bounds[0][1])


CAP_OPEN_DIR = (+1, -1, +1)  # J1、J2、J3 的盖子分别从 +y、−y、+y 一端滑进来


def test_caps_slide_in_from_open_end(hook_full):
    """盖子沿 y 从没有托架的一端滑进燕尾槽，一路不碰蜗杆；和挂钩只有卡扣凸棱压在托架顶面上
    （模型里悬臂不弯，所以有一点重叠，实际是悬臂抬起 0.3 mm）；滑到头顶住槽封死的一端"""
    worm = place_worm(0)
    for cap, open_dir in zip(_caps_sorted(), CAP_OPEN_DIR):
        for s in (3, 10):
            moved = cap.copy().apply_translation([0, open_dir * s, 0])
            assert clash_volume(moved, hook_full) < 1.0
            assert clash_volume(moved, worm) < 1e-3
        stuck = cap.copy().apply_translation([0, -open_dir * 0.5, 0])
        assert clash_volume(stuck, hook_full) > 0.5


def test_caps_snap_latch_holds(hook_full):
    """卡扣：装到位时凸棱落在凹槽里（几乎不重叠）；往开口一端退 1 mm，凸棱就压在凹槽边上"""
    for cap, open_dir in zip(_caps_sorted(), CAP_OPEN_DIR):
        assert clash_volume(cap, hook_full) < 2.0
        out = cap.copy().apply_translation([0, open_dir * 1.0, 0])
        assert clash_volume(out, hook_full) > 0.05


def test_disc_lowers_onto_installed_worm(hook_full, caps):
    """装配顺序：先放蜗杆、盖盖子，再把转盘从上面放下来。
    蜗轮是斜齿：把齿宽向两边延长，延长的部分仍不碰蜗杆，转盘边转边落就能落到位；
    转盘落下的一路也不碰挂钩托架和盖子"""
    tall = make_worm_wheel(face=24.0)
    for yaw in (0, 13.1):
        w = tall.copy().apply_transform(rot_z(yaw))
        assert clash_volume(w, place_worm_for_test(yaw)) < 0.5
    d = build_disc()
    for dz in (3, 8, 15):
        up = d.copy().apply_translation([0, 0, dz]).apply_transform(yaw_matrix(0))
        assert clash_volume(up, hook_full) < 1e-3
        assert clash_volume(up, caps) < 1e-3


def _check_print(m, min_bed=200):
    assert m.is_watertight
    assert max(m.extents) <= 180
    assert m.bounds[0][2] == pytest.approx(0, abs=1e-6)
    assert bed_contact_area(m) > min_bed
    assert floating_floor_area(m) < 30
    assert floating_islands(m) == []
    assert end_held_strips(m) == []


def test_hook_printable_on_its_side():
    _check_print(print_orient_hook(build_hook()))


def test_disc_printable_upright():
    d = build_disc()
    d.apply_translation([0, 0, -d.bounds[0][2]])
    _check_print(d)


def test_disc_bolt_printable_head_down():
    b = make_disc_bolt()
    _check_print(b, min_bed=100)


def test_worm_cap_printable():
    _check_print(print_orient_cap(make_worm_cap()), min_bed=50)
