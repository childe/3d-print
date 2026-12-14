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
    HEAD_GAP,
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
    # 伸进屋里按实际方钢内侧面（y = 55 − t）量：方钢最薄 54 mm 时内侧面在 y = +1
    worm = make_worm().apply_transform(worm_local_to_assembly())
    assert worm.bounds[0][1] >= (55 - t) - PROTRUDE_MAX
    assert hook.bounds[0][1] >= (55 - t) - PROTRUDE_MAX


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
    assert HEAD_GAP == pytest.approx(0.2)
    assert clash_volume(bolt.copy().apply_translation([0, 0, 0.15]), hook_full) < 1e-3
    # 往上掀 0.4 mm 时螺丝头已经顶住托架底面；加上防松对槽最多倒回 0.21，总共 < 0.5
    assert clash_volume(bolt.copy().apply_translation([0, 0, 0.4]), hook_full) > 0.1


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
    """托架顶面的 4 片悬臂垫圈伸进装好的转盘底面一点点：有预压，但不多"""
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
    """托架开口朝上：蜗杆沿 WORM_INSERT_DIR 竖直往下放进去，一路不碰挂钩"""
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


# ===================== Task 4：转盘座、丝杆、螺母滑块 =====================

from foil_reflector_bracket import LUG_T, LUG_X, PIN_SHANK  # noqa: E402

from foil_reflector_bracket_v3 import (  # noqa: E402
    HINGE_Z,
    PIVOT_CHEEK_R,
    PIVOT_CHEEK_X_IN,
    PIVOT_CHEEK_X_OUT,
    PIVOT_PIN_R,
    PIVOT_Z,
    SLIDER_HALF_W,
    SCREW_LEAD,
    SCREW_Z,
    STRUT_DROP,
    TILT_HANDWHEEL_D,
    TILT_HANDWHEEL_Y,
    build_nut_slider,
    build_seat,
    make_lead_screw,
    make_nut_insert,
    make_screw_clip,
    make_seat_screw,
    place_hinge_pins,
    place_lead_screw,
    place_nut,
    place_screw_clip,
    place_seat_screws,
    print_orient_lead_screw,
    print_orient_nut_insert,
    seat_screw_matrices,
    SEAT_BASE_TOP,
    SEAT_SCREW_HOLE_R,
    SEAT_SCREW_SHOULDER_L,
    SEAT_SCREW_SLOT_DEPTH,
)


@pytest.fixture(scope="module")
def seat():
    return build_seat()


def rot_about_y_axis_through_screw(deg):
    """绕丝杆轴线（x = 0，z = SCREW_Z，沿 y）转 deg 度（转盘坐标）"""
    m = trimesh.transformations.rotation_matrix(
        np.radians(deg), [0, 1, 0], point=[0, 0, SCREW_Z]
    )
    return m


def test_stack_exports():
    assert HINGE_Z == pytest.approx(PIVOT_Z + STRUT_DROP)
    assert SCREW_Z <= PIVOT_Z
    assert TILT_HANDWHEEL_Y < 0
    assert 30 <= TILT_HANDWHEEL_D <= 40
    # 俯仰手轮整个在转盘顶面之上
    assert SCREW_Z - TILT_HANDWHEEL_D / 2 > DISC_TOP + 0.5


@pytest.mark.parametrize("tilt", [0, 7.3, 10, 20, 30, 33.3, 40])
def test_nut_rides_screw_without_clash(seat, tilt):
    screw, nut = place_lead_screw(tilt), place_nut(tilt)
    assert clash_volume(seat, nut) < 0.5
    assert clash_volume(screw, nut) < 0.5  # 螺纹有间隙
    assert clash_volume(seat, screw) < 0.5


@pytest.mark.parametrize("tilt", [0, 20])
def test_nut_off_by_half_lead_clashes(tilt):
    """反证：螺母沿 y 错开半个导程而丝杆不转，必须明显干涉（说明螺纹真的咬合）"""
    nut = place_nut(tilt).apply_translation([0, SCREW_LEAD / 2, 0])
    assert clash_volume(place_lead_screw(tilt), nut) > 1


def test_nut_cannot_spin_in_guide(seat):
    nut = place_nut(20).apply_transform(rot_about_y_axis_through_screw(5))
    assert clash_volume(seat, nut) > 1


@pytest.mark.parametrize("yaw", [-50, 50])
def test_seat_and_tilt_wheel_clear_worm(seat, yaw):
    worm = make_worm().apply_transform(worm_local_to_assembly())
    for part in (seat.copy(), place_lead_screw(40), place_lead_screw(0)):
        assert clash_volume(part.apply_transform(yaw_matrix(yaw)), worm) < 0.5


def test_seat_sweep_clears_worm_every_5deg(seat):
    worm = make_worm().apply_transform(worm_local_to_assembly())
    for yaw in range(-50, 51, 5):
        assert clash_volume(disc_at(seat, yaw), worm) < 0.5


@pytest.mark.parametrize("yaw", [-50, 0, 50])
def test_seat_and_tilt_drive_clear_hook_and_caps(seat, hook_full, caps, yaw):
    """转盘座、丝杆（含手轮）、螺母滑块在 ±50° 和俯仰两端都不碰挂钩、蜗杆托架和盖子"""
    parts = [seat, place_seat_screws(), place_screw_clip()]
    parts += [place_lead_screw(t) for t in (0, 40)]
    parts += [place_nut(t) for t in (0, 40)]
    for p in parts:
        p = disc_at(p, yaw)
        assert clash_volume(p, hook_full) < 1e-3
        assert clash_volume(p, caps) < 1e-3


def test_seat_sits_on_disc_and_covers_lock_pin(seat, disc):
    d0 = disc.copy()  # 转盘坐标
    assert clash_volume(seat, d0) < 1e-3
    to_local = np.linalg.inv(yaw_matrix(0))
    pin = place_disc_lock_pin(0).apply_transform(to_local)
    bolt = place_disc_bolt(0).apply_transform(to_local)
    assert clash_volume(seat, pin) < 1e-3
    assert clash_volume(seat, bolt) < 1e-3
    # 方销往上退 0.5 mm 就顶到转盘座底面：拔不出来
    assert clash_volume(seat, pin.apply_translation([0, 0, 0.5])) > 0.1


def test_seat_screws_fit_and_hold_seat(seat, disc):
    screws = place_seat_screws()
    assert len(screws.split(only_watertight=False)) == 2
    assert clash_volume(screws, disc) < 1e-3  # 螺纹相位对齐
    assert clash_volume(screws, seat) < 1e-3
    # 光杆端面停在转盘顶面上方 ≥ 0.25：拧紧时螺丝头先压住底板，光杆不会先顶到转盘
    shoulder_end = SEAT_BASE_TOP - SEAT_SCREW_SHOULDER_L
    assert shoulder_end - DISC_TOP >= 0.25
    full = np.pi * (SEAT_SCREW_HOLE_R - 0.15) ** 2  # 光杆截面
    for z, expect_shoulder in ((DISC_TOP + 0.15, False), (shoulder_end + 0.2, True)):
        sec = screws.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
        area = sec.to_2D(to_2D=np.eye(4))[0].area / 2  # 两颗螺丝
        if expect_shoulder:
            assert area == pytest.approx(full, rel=0.02)
        else:
            assert area < 0.9 * full  # 只有螺纹（螺旋截面），不是光杆
    # 螺丝头压住底板：头底面就在底板顶面，往上掀 0.1 mm 就压到螺丝头；转 1° 就被台阶卡住
    for sc in screws.split(only_watertight=False):
        head = sc.section(
            plane_origin=[0, 0, SEAT_BASE_TOP + 0.1], plane_normal=[0, 0, 1]
        )
        assert head.to_2D(to_2D=np.eye(4))[0].area > 80  # 头截面（光杆只有 113 / 2 颗）
    assert clash_volume(seat.copy().apply_translation([0, 0, 0.1]), screws) > 0.1
    for a in (-1, 1):
        assert clash_volume(seat.copy().apply_transform(rot_z(a)), screws) > 0.1


@pytest.mark.parametrize("blade_deg", [0, 45, 90, 135])
def test_seat_screw_slot_reachable_by_blade(seat, blade_deg):
    """螺丝头夹在导向墙和耳板之间，手指捏不住：从上面插一字螺丝刀（刃厚 1.5、宽 10，
    刀杆一起算到头顶上方 30 mm）。刀刃对准一字槽插到槽底，不碰螺丝本身；
    刀刃转到任意方向、从上往下插的一路也都不碰转盘座和耳板"""
    others = trimesh.util.concatenate([seat, place_seat_screws()])
    for m in seat_screw_matrices():
        # 螺丝局部：一字槽沿 x，槽底 z = SEAT_SCREW_SLOT_DEPTH，头外面 z = 0（倒装后朝上）
        blade = trimesh.creation.box(
            bounds=[[-5, -0.75, -30], [5, 0.75, SEAT_SCREW_SLOT_DEPTH - 0.01]]
        )
        one = make_seat_screw()
        assert clash_volume(blade, one) < 1e-3  # 刀刃在槽里
        turned = blade.copy().apply_transform(rot_z(blade_deg))
        for dz in (0.0, -5.0, -15.0):  # 局部 −z = 转盘坐标往上
            b = turned.copy().apply_translation([0, 0, dz]).apply_transform(m)
            assert clash_volume(b, seat) < 1e-3
            if blade_deg == 0:
                assert clash_volume(b, others) < 1e-3


def test_rain_drains(seat, disc):
    """导向墙之间（前轴承座到抬高的槽底那段）和滑块方槽底各有 Ø3 竖直排水孔：
    Ø2.5 的探针竖着穿过去不碰零件；排水孔在积水那段的范围里"""
    from foil_reflector_bracket_v3 import (
        DRAIN_R,
        FRONT_BLOCK_Y1,
        GUIDE_X0,
        NUT_OFFSET,
        SEAT_DRAIN_XY,
    )

    x, y = SEAT_DRAIN_XY
    assert abs(x) + DRAIN_R < GUIDE_X0 and FRONT_BLOCK_Y1 < y - DRAIN_R
    assert y + DRAIN_R < 0
    probe = trimesh.creation.cylinder(radius=1.25, segment=[[x, y, 0], [x, y, 60]])
    assert clash_volume(probe, seat) < 1e-3
    assert clash_volume(probe, disc) < 1e-3
    wide = trimesh.creation.cylinder(radius=2.5, segment=[[x, y, 0], [x, y, 60]])
    assert clash_volume(wide, seat) > 1  # 孔周围是实心底板（孔真的穿过了积水的底面）
    slider = build_nut_slider()
    probe = trimesh.creation.cylinder(
        radius=1.25, segment=[[0, NUT_OFFSET, -30], [0, NUT_OFFSET, 30]]
    )
    assert clash_volume(probe, slider) < 1e-3
    wide = trimesh.creation.cylinder(
        radius=2.5, segment=[[0, NUT_OFFSET, -30], [0, NUT_OFFSET, 30]]
    )
    assert clash_volume(wide, slider) > 1


def test_hinge_pins_thread_into_lugs(seat):
    assert PIN_SHANK >= LUG_T  # 复用的 v2 铰链销穿过整片耳板
    pins = place_hinge_pins()
    assert clash_volume(pins, seat) < 1e-3
    # 反证：销绕自身轴线转半圈（螺纹错开半个螺距）就和耳板螺纹干涉
    turned = pins.copy().apply_transform(
        trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0], point=[0, 0, HINGE_Z])
    )
    assert clash_volume(turned, seat) > 1
    # 螺杆从耳板外侧面一直伸过耳板内侧面
    for p in pins.split(only_watertight=False):
        assert np.abs(p.bounds[:, 0]).min() < LUG_X - LUG_T / 2


def _x_tube(r_in, r_out, x0, x1, c):
    """沿 x 的圆管（r_in = 0 时是实心圆柱），轴线过 c"""
    if r_in > 0:
        m = trimesh.creation.annulus(
            r_min=r_in, r_max=r_out, height=x1 - x0, sections=64
        )
    else:
        m = trimesh.creation.cylinder(radius=r_out, height=x1 - x0, sections=64)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    m.apply_translation([c[0] + (x0 + x1) / 2, c[1], c[2]])
    return m


def test_hinge_height_target():
    """控制方裁定：铰链轴不高于 95（v2 是 81.15）"""
    assert HINGE_Z <= 95
    assert PIVOT_CHEEK_X_IN > SLIDER_HALF_W


@pytest.mark.parametrize("tilt", [0, 20, 40])
def test_pivot_pins_and_fork_space(seat, tilt):
    """销轴中心在 (0, nut_y, PIVOT_Z)：两根 Ø 2·PIVOT_PIN_R 短销从叉板插进滑块两侧的盲孔；
    叉板（|x| ∈ [X_IN, X_OUT]、绕销轴半径 PIVOT_CHEEK_R 的圆盘）不碰滑块、螺母、丝杆、
    转盘座和台阶螺丝"""
    c = np.array([0, nut_y(tilt), PIVOT_Z])
    nut = place_nut(tilt)
    for sx in (-1, 1):
        x0, x1 = sorted((sx * 10.0, sx * PIVOT_CHEEK_X_OUT))
        pin = _x_tube(0, PIVOT_PIN_R, x0, x1, c)
        assert clash_volume(pin, nut) < 1e-3
        fat = _x_tube(0, PIVOT_PIN_R + 0.5, x0, x1, c)
        assert clash_volume(fat, nut) > 1  # 盲孔真的在这里
        # 盲孔不通到方槽：短销伸太深就顶到孔底
        deep = _x_tube(0, PIVOT_PIN_R, -9.0, 9.0, c)
        assert clash_volume(deep, nut) > 1
        x0, x1 = sorted((sx * PIVOT_CHEEK_X_IN, sx * PIVOT_CHEEK_X_OUT))
        cheek = _x_tube(PIVOT_PIN_R + 0.3, PIVOT_CHEEK_R, x0, x1, c)
        for other in (nut, place_lead_screw(tilt), seat, place_seat_screws()):
            assert clash_volume(cheek, other) < 1e-3


def test_screw_axially_held(seat):
    """丝杆轴向只有零点几毫米窜动：+y 由手轮轮毂顶前轴承座，−y 由卡簧顶后轴承座"""
    screw, clip = place_lead_screw(0), place_screw_clip()
    assert clash_volume(clip, seat) < 1e-3
    assert clash_volume(clip, screw) < 1e-3
    stops = trimesh.util.concatenate([seat, clip])
    for dy in (-0.1, 0.1):
        moved = screw.copy().apply_translation([0, dy, 0])
        assert clash_volume(moved, stops) < 1e-3
    for dy in (-0.6, 0.6):
        moved = screw.copy().apply_translation([0, dy, 0])
        assert clash_volume(moved, stops) > 0.05


def test_lead_screw_layout():
    s = make_lead_screw()
    (x0, y0, z0), (x1, y1, z1) = s.bounds
    assert x1 - x0 == pytest.approx(TILT_HANDWHEEL_D, abs=0.5)
    assert y1 - y0 <= 180
    # 手轮在 −y 端
    sec = s.section(plane_origin=[0, y0 + 1, 0], plane_normal=[0, 1, 0])
    assert np.ptp(sec.vertices[:, 0]) == pytest.approx(TILT_HANDWHEEL_D, abs=0.5)


def _shallow_down_area(m, max_deg=45):
    n = m.face_normals
    above = m.triangles[:, :, 2].min(axis=1) > 0.5
    shallow = (n[:, 2] < -np.cos(np.radians(max_deg))) & above
    return m.area_faces[shallow].sum()


def test_lead_screw_printable_upright():
    """丝杆竖着打印（手轮贴平台）：螺纹朝下的齿面不比 45° 更平；
    只有后轴颈卡簧槽的槽顶是 1.15 宽的一圈小平台（实测约 27.6 mm²）"""
    m = print_orient_lead_screw(make_lead_screw())
    _check_print(m, min_bed=500)
    assert _shallow_down_area(m) < 30


def test_nut_insert_printable_axis_vertical():
    m = print_orient_nut_insert(make_nut_insert())
    _check_print(m, min_bed=150)
    assert _shallow_down_area(m) < 1.0


def test_seat_printable_upright(seat):
    m = seat.copy()
    m.apply_translation([0, 0, -m.bounds[0][2]])
    _check_print(m)


def test_nut_slider_printable_upright():
    m = build_nut_slider()
    m.apply_translation([0, 0, -m.bounds[0][2]])
    _check_print(m)


def test_small_parts_printable():
    _check_print(make_screw_clip(), min_bed=50)
    # 座螺丝头贴平台那面开了一字槽（贯通，硬币也能用），贴床面积约 89 mm²，零件只高约 19 mm
    _check_print(make_seat_screw(), min_bed=80)


# ===================== Task 5：板托撑杆一体件 =====================

from shapely import affinity  # noqa: E402
from shapely.geometry import Point, Polygon  # noqa: E402

from foil_reflector_bracket import (  # noqa: E402
    BOARD_SIZE,
    BOARD_THICK,
    KNUCKLE_R,
    TRAY_T,
    screen_y,
)

from foil_reflector_bracket_v3 import (  # noqa: E402
    BOARD_SETBACK,
    CROSSBAR_R,
    PIN_SLOT_W,
    PIN_SQUEEZE,
    pivot_pin_barb_z,
    PIVOT_HOLE_R,
    STRUT_LB,
    STRUT_LEN,
    STRUT_TOP_Z,
    TRAY_BORE_R,
    board_mesh,
    build_tray_strut,
    make_pivot_pin,
    place_pivot_pins,
    place_strut,
    print_orient_pivot_pin,
    print_orient_tray_strut,
    strut_ends,
    strut_fold_angle,
    strut_matrix,
    tilt_matrix,
)

TILTS5 = [0, 10, 20, 30, 40]


@pytest.fixture(scope="module")
def tray_strut():
    return build_tray_strut()


def _placed(tilt, tray_strut):
    tray, strut = tray_strut
    return (
        tray.copy().apply_transform(tilt_matrix(tilt)),
        strut.copy().apply_transform(strut_matrix(tilt)),
    )


@pytest.mark.parametrize("tilt", TILTS5)
def test_strut_reaches_nut(tilt):
    # 撑杆上端（横梁中心）随板托转；下端叉板的销轴中心正好在滑块销轴上
    top, ring = strut_ends(tilt)  # 转盘坐标
    assert ring == pytest.approx([0, nut_y(tilt), PIVOT_Z], abs=0.05)
    assert top == pytest.approx(
        (tilt_matrix(tilt) @ [0, STRUT_LB, STRUT_TOP_Z, 1])[:3], abs=1e-9
    )
    assert np.linalg.norm(top - ring) == pytest.approx(STRUT_LEN, abs=0.05)


def test_strut_top_flush_with_board_face():
    # 横梁顶面和板托顶面（粘 KT 板那面）齐平：一体打印时横梁和板托一起贴平台
    assert STRUT_TOP_Z + CROSSBAR_R == pytest.approx(KNUCKLE_R + TRAY_T)


def test_strut_fork_captive():
    """叉板 + 两根短销（短销按进叉板）：装好不碰滑块；抬 1 mm 或左右窜 3 mm 就顶住"""
    fork = trimesh.util.concatenate([place_strut(20), place_pivot_pins(20)])
    nut = place_nut(20)
    assert clash_volume(fork, nut) < 1e-3
    up = fork.copy().apply_translation([0, 0, 1.0])
    assert clash_volume(up, nut) > 0.1
    for dx in (-3.0, 3.0):
        side = fork.copy().apply_translation([dx, 0, 0])
        assert clash_volume(side, nut) > 0.1
    # 叉板单独抬 1 mm 也被短销顶住（短销留在滑块里时）
    up = place_strut(20).apply_translation([0, 0, 1.0])
    assert clash_volume(up, place_pivot_pins(20)) > 0.1


@pytest.mark.parametrize("tilt", [0, 40])
def test_pivot_pins_snap_locked(tilt):
    """短销倒刺弹进滑块盲孔里的卡槽：装好不碰滑块和叉板；往外拔 1 mm 就被卡槽外壁挡住"""
    nut, strut = place_nut(tilt), place_strut(tilt)
    for p in place_pivot_pins(tilt).split(only_watertight=False):
        assert clash_volume(p, nut) < 1e-3
        assert clash_volume(p, strut) < 1e-3
        sx = np.sign(p.centroid[0])
        out = p.copy().apply_translation([sx * 1.0, 0, 0])
        assert clash_volume(out, nut) > 0.05
    # 反证：滑块不挖卡槽时，装好的短销倒刺就和盲孔干涉（卡槽真的在倒刺的位置）
    plain = build_nut_slider(groove=False).apply_translation([0, nut_y(tilt), PIVOT_Z])
    for p in place_pivot_pins(tilt).split(only_watertight=False):
        assert clash_volume(p, plain) > 0.05


def test_pivot_pin_barb_passes_hole():
    """倒刺顶处截面：两瓣各沿局部 y 往里弹 PIN_SQUEEZE 后，整个截面在 PIVOT_HOLE_R 圆内
    （叉板孔和滑块盲孔都是这个半径）；劈槽留得下这个弹量"""
    assert PIN_SQUEEZE < PIN_SLOT_W / 2
    pin = make_pivot_pin()
    _, z0, z1, _ = pivot_pin_barb_z()
    sec = pin.section(plane_origin=[0, 0, (z0 + z1) / 2], plane_normal=[0, 0, 1])
    polys = list(sec.to_2D(to_2D=np.eye(4))[0].polygons_full)
    assert len(polys) == 2  # 两瓣
    hole = Point(0, 0).buffer(PIVOT_HOLE_R, quad_segs=512)
    for poly in polys:
        r_max = np.linalg.norm(np.asarray(poly.exterior.coords), axis=1).max()
        assert r_max > PIVOT_HOLE_R + 0.1  # 不弹时倒刺比孔大（真有倒刺）
        dy = -np.sign(poly.centroid.y) * PIN_SQUEEZE
        moved = affinity.translate(poly, 0, dy)
        assert moved.difference(hole).area < 0.01


def test_tray_strut_fits_bed_and_turns(tray_strut):
    tray, strut = tray_strut
    both = trimesh.util.concatenate([tray, strut])
    assert max(both.extents[:2]) <= 180
    assert clash_volume(tray, strut) < 1e-3  # 一体打印后能转
    # 从打印折叠状态一路转到 40° 工作角，撑杆不碰板托
    phi_max = max(strut_fold_angle(t) for t in TILTS5)
    for phi in np.arange(0, phi_max + 2.5, 2.5):
        m = trimesh.transformations.rotation_matrix(
            np.radians(phi), [1, 0, 0], point=[0, STRUT_LB, STRUT_TOP_Z]
        )
        assert clash_volume(tray, strut.copy().apply_transform(m)) < 1e-3, phi


def test_crossbar_free_and_captive(tray_strut):
    tray, strut = tray_strut
    # 横梁在套管里径向间隙 ≥ 0.4：打完就能转
    assert TRAY_BORE_R - CROSSBAR_R >= 0.4 - 1e-9
    # 横梁往开口（粘 KT 板那面）挪 1 mm 被唇挡住；反方向挪 1 mm 被管壁挡住
    for dz in (1.0, -1.0):
        moved = strut.copy().apply_translation([0, 0, dz])
        assert clash_volume(tray, moved) > 0.1, dz
    # 横梁不能沿套管窜出来：撑杆左右挪 1 mm，腿内侧就顶到套管端面
    for dx in (-1.0, 1.0):
        moved = strut.copy().apply_translation([dx, 0, 0])
        assert clash_volume(tray, moved) > 0.1, dx


def test_board_inner_edge_at_setback():
    b = board_mesh()
    assert b.bounds[0][1] == pytest.approx(BOARD_SETBACK)
    assert b.extents == pytest.approx([BOARD_SIZE, BOARD_SIZE, BOARD_THICK])
    assert b.bounds[0][2] == pytest.approx(KNUCKLE_R + TRAY_T)


def board_screen_gap(yaw, tilt):
    """KT 板最靠屋里的点离窗纱的距离（装配坐标 y）"""
    b = board_mesh().apply_transform(tilt_matrix(tilt))
    b.apply_transform(yaw_matrix(yaw))
    return b.bounds[0][1] - screen_y()


def test_board_clears_screen():
    gaps = [
        (board_screen_gap(y, t), y, t)
        for y in range(-50, 51, 5)
        for t in range(0, 41, 5)
    ]
    worst = min(gaps)
    print("worst board-screen gap", worst)
    assert worst[0] >= 20.0


@pytest.mark.parametrize("tilt", TILTS5)
def test_tray_strut_clear_seat_and_drive(seat, tray_strut, tilt):
    """撑杆（腿、叉板、横撑）、短销、板托在全俯仰范围不碰转盘座（前后轴承座、导向墙、耳板）、
    铰链销、丝杆、卡簧、台阶螺丝；短销和板托也不碰螺母滑块"""
    tray, strut = _placed(tilt, tray_strut)
    pins = place_pivot_pins(tilt)
    others = [
        seat,
        place_hinge_pins(),
        place_lead_screw(tilt),
        place_screw_clip(),
        place_seat_screws(),
    ]
    for part in (tray, strut, pins):
        for other in others:
            assert clash_volume(part, other) < 0.5
    assert clash_volume(tray, place_nut(tilt)) < 1e-3
    assert clash_volume(strut, place_nut(tilt)) < 1e-3
    assert clash_volume(tray, pins) < 1e-3
    assert clash_volume(board_mesh().apply_transform(tilt_matrix(tilt)), strut) < 0.5


@pytest.mark.parametrize("tilt", [35, TILT_MAX])
def test_pivot_pins_insert_from_outside(seat, tilt):
    """俯仰 ≥ 35° 时短销能从外面沿 x 推进叉板：推进路径不碰转盘座（耳板）和台阶螺丝"""
    pins = place_pivot_pins(tilt)
    for p in pins.split(only_watertight=False):
        sx = np.sign(p.centroid[0])
        for d in (4.0, 8.0, 12.0):
            moved = p.copy().apply_translation([sx * d, 0, 0])
            assert clash_volume(moved, seat) < 1e-3
            assert clash_volume(moved, place_seat_screws()) < 1e-3


def test_tray_strut_printable(tray_strut):
    m = print_orient_tray_strut(*tray_strut)
    assert max(m.extents[:2]) <= 180
    _check_print(m, min_bed=2000)


def test_pivot_pin_printable():
    _check_print(print_orient_pivot_pin(make_pivot_pin()), min_bed=50)


# ===================== 整机装配与全范围检查（Task 6）=====================
import itertools  # noqa: E402

from foil_reflector_bracket_v3 import assemble  # noqa: E402

GRID = [(y, t) for y in range(-50, 51, 10) for t in range(0, 41, 10)] + [
    (-50, 40),
    (50, 40),
    (47.5, 32),
]

PARTS = {
    "hook", "bar", "worm", "worm_caps", "disc", "disc_bolt", "disc_lock_pin", "seat",
    "seat_screws", "lead_screw", "screw_clip", "nut", "tray", "strut", "pivot_pins",
    "board", "hinge_pins", "clamp_knob",
}  # fmt: skip

# 真正的配合对 → 允许的干涉体积上限（mm³）。配合对也要检查，只是上限按配合方式定：
# 螺纹、销孔、卡扣按设计都留了间隙，实测 ≈ 0，给 2 兜住网格误差；
# 蜗杆和蜗轮啮合仍按 0.5（place_worm(yaw) 已带啮合相位）；
# 挂钩和转盘之间是弹性垫圈的预压（实测约 15），上限 20，另外用不带垫圈的挂钩按 0.5 查。
MATING = {
    frozenset(("lead_screw", "nut")): 2.0,  # 梯形螺纹
    frozenset(("disc_bolt", "disc")): 2.0,  # M12 螺纹
    frozenset(("seat_screws", "disc")): 2.0,  # M12 螺纹
    frozenset(("seat_screws", "seat")): 2.0,  # 光杆穿底板
    frozenset(("hinge_pins", "seat")): 2.0,  # M12 螺纹（耳板）
    frozenset(("clamp_knob", "hook")): 2.0,  # M12 螺纹
    frozenset(("pivot_pins", "nut")): 2.0,  # 短销插滑块盲孔
    frozenset(("pivot_pins", "strut")): 2.0,  # 短销穿叉板孔
    frozenset(("disc_lock_pin", "disc")): 2.0,  # 方销插转盘方孔
    frozenset(("disc_lock_pin", "disc_bolt")): 2.0,  # 方销卡螺丝竖槽
    frozenset(("worm", "disc")): 0.5,  # 蜗杆蜗轮啮合
    frozenset(("hook", "disc")): 20.0,  # 弹性垫圈预压
    frozenset(("worm_caps", "hook")): 2.0,  # 盖子燕尾 + 卡扣
    frozenset(("screw_clip", "lead_screw")): 2.0,  # 卡簧卡在轴颈槽里
    frozenset(("screw_clip", "seat")): 2.0,  # 卡簧贴后轴承座
    frozenset(("tray", "strut")): 2.0,  # 横梁在套管里
}
CLASH_MAX = 0.5


@pytest.fixture(scope="module", params=GRID, ids=[f"yaw{y}-tilt{t}" for y, t in GRID])
def pose(request):
    """模块级参数：pytest 按姿态分组跑下面几个测试，assemble 的缓存能命中"""
    return request.param


def _aabb_overlap(a, b):
    return bool(
        np.all(a.bounds[0] <= b.bounds[1]) and np.all(b.bounds[0] <= a.bounds[1])
    )


def test_assemble_returns_every_part_as_copies():
    p = assemble(0, 20)
    assert set(p) == PARTS
    for k, m in p.items():
        assert m.is_watertight, k
    # 返回的是副本：改了不影响下一次装配
    y0 = p["board"].bounds[0][1]
    p["board"].apply_translation([0, -100, 0])
    assert assemble(0, 20)["board"].bounds[0][1] == pytest.approx(y0)


def test_full_range_no_clash(pose):
    yaw, tilt = pose
    p = assemble(yaw, tilt)
    names = [k for k in p if k != "bar"]
    bad = []
    for a, b in itertools.combinations(names, 2):
        if not _aabb_overlap(p[a], p[b]):  # 包围盒不重叠，肯定不碰
            continue
        limit = MATING.get(frozenset((a, b)), CLASH_MAX)
        v = clash_volume(p[a], p[b])
        if v >= limit:
            bad.append((yaw, tilt, a, b, round(v, 4)))
    assert bad == []


def test_full_range_disc_clears_hook_without_washer(pose, hook_plain):
    """挂钩 ↔ 转盘在配合表里只因为垫圈预压放宽到 20；去掉垫圈后必须 < 0.5"""
    yaw, tilt = pose
    assert clash_volume(assemble(yaw, tilt)["disc"], hook_plain) < CLASH_MAX


@pytest.mark.parametrize("t", [54, 55, 57])
def test_board_clears_screen_full_range(pose, t):
    yaw, tilt = pose
    p = assemble(yaw, tilt, t)
    assert p["board"].bounds[0][1] - screen_y(t) >= 20.0


def test_nothing_protrudes_past_17mm(pose):
    yaw, tilt = pose
    p = assemble(yaw, tilt)
    skip = ("bar", "board", "clamp_knob")
    lo = min(m.bounds[0][1] for k, m in p.items() if k not in skip)
    assert lo >= -PROTRUDE_MAX - 1e-6
    # 复用的 v2 顶紧旋钮按 v2 已验收的 18 mm 查（控制方裁定 9）
    assert p["clamp_knob"].bounds[0][1] >= -CLAMP_PROTRUDE_MAX - 1e-6


# ===================== 打印件导出和打印检查（Task 7）=====================

from printcheck import side_cantilevers  # noqa: E402

from foil_reflector_bracket_v3 import PRINT_COUNT, print_parts  # noqa: E402


@pytest.fixture(scope="module")
def printed():
    return print_parts()


def test_print_parts_list(printed):
    """v3 新打印的零件全在；复用的 v2 顶紧旋钮、铰链销不导出"""
    assert set(printed) == {
        "hook",
        "disc",
        "disc_bolt",
        "disc_lock_pin",
        "worm",
        "worm_cap",
        "seat",
        "seat_screw",
        "lead_screw",
        "nut_slider",
        "nut_insert",
        "screw_clip",
        "tray_strut",
        "pivot_pin",
    }
    assert PRINT_COUNT == {"worm_cap": 3, "seat_screw": 2, "pivot_pin": 2}
    assert not {"clamp_knob", "hinge_pin"} & set(printed)


def test_print_parts_fit_and_solid(printed):
    for name, m in printed.items():
        assert m.is_watertight, name
        assert max(m.extents[:2]) <= 180 and m.extents[2] <= 180, name
        assert m.bounds[0][2] == pytest.approx(0, abs=1e-6), name


def test_print_parts_no_floating(printed):
    for name, m in printed.items():
        # 丝杆后轴颈卡簧槽的槽顶是 1.15 宽的一圈小平台（实测约 27.6 mm²，靠周边连着，
        # 不用支撑），按 < 30 验收（控制方裁定 19）
        limit = 30.0 if name == "lead_screw" else 1.0
        assert floating_floor_area(m) < limit, name
        assert floating_islands(m) == [], name
        assert end_held_strips(m) == [], name


def _side_peg(peg_z):
    """8 mm 高的腿 + 一根水平 Ø6 短销从侧面伸出 9 mm，销轴高 peg_z"""
    leg = trimesh.creation.box(extents=[8, 40, 8])
    leg.apply_translation([0, 0, 4])
    peg = trimesh.creation.cylinder(
        radius=3, segment=[[0, 0, peg_z], [13, 0, peg_z]], sections=64
    )
    return trimesh.boolean.union([leg, peg], engine="manifold")


def test_side_cantilever_detects_v2_peg_bug():
    """v2 a0704f7 之前的撑杆短销：Ø6 居中在 8 mm 腿上，底面离平台 1 mm，只靠侧面连着腿。
    floating_islands 查不出（最低一层截面和腿连成一块），side_cantilevers 要报出来"""
    bad = _side_peg(4.0)
    assert floating_islands(bad) == []
    found = side_cantilevers(bad)
    assert len(found) == 1 and found[0][0] == pytest.approx(1.1, abs=0.1)
    # a0704f7 的改法：短销底面和腿齐平，贴平台
    assert side_cantilevers(_side_peg(3.0)) == []


def test_side_cantilever_ignores_bridges_and_45_overhangs():
    """两头都连着的架桥、45° 斜面不算侧向悬臂"""
    a = trimesh.creation.box(extents=[4, 10, 10])
    b = a.copy()
    a.apply_translation([-6, 0, 5])
    b.apply_translation([6, 0, 5])
    top = trimesh.creation.box(extents=[16, 10, 2])
    top.apply_translation([0, 0, 11])
    bridge = trimesh.boolean.union([a, b, top], engine="manifold")
    assert side_cantilevers(bridge) == []
    ramp = trimesh.creation.extrude_polygon(
        Polygon([(0, 0), (10, 0), (20, 10), (0, 10)]), height=10
    )
    ramp.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    ramp.apply_translation([0, 0, -ramp.bounds[0][2]])
    assert ramp.is_watertight
    assert side_cantilevers(ramp) == []


def test_no_side_cantilever(printed):
    # 逐层切片：某层截面里有一块，在它下面 2 mm 内没有材料托着，并且离平台 > 0.5 mm
    for name, m in printed.items():
        assert side_cantilevers(m) == [], name
