import numpy as np
import pytest
import trimesh
from shapely.ops import unary_union

from foil_reflector_bracket import (
    CLIP_OPEN,
    STRUT_Z,
    build_tray_strut,
    LIP_Z0,
    RACK_TOOTH,
    STRUT_BAR,
    STRUT_LB,
    PEG_TIP_X,
    PEG_TIP_GAP,
    LUG_X,
    LUG_T,
    STRUT_LEG_X,
    _rack_ends,
    STRUT_LONG_LEN,
    strut_tilt,
    BAR_MIN,
    BOARD_SETBACK,
    CLAMP_HEAD_H,
    INNER_LEG,
    INNER_LEG_Y,
    SEAT_Z0,
    SHELF_TOP,
    THREAD_PITCH,
    YAW_HOLE_DEPTH,
    make_key,
    HOOK_WIDTH,
    print_parts,
    assemble,
    screen_y,
    STRUT_LEN,
    build_strut,
    build_tray,
    make_hinge_pin,
    strut_matrix,
    _peg_local,
    tilt_matrix,
    PEG_R,
    PEG_Z,
    RAIL_W,
    RAIL_X,
    TILTS,
    _yaw_matrix,
    build_seat,
    build_yaw_disc,
    peg_s,
    CLAMP_PROTRUSION,
    build_clamp_check,
    build_hook,
    GEAR_ENGAGE,
    YAW_R_IN,
    YAW_TEETH,
    YAW_TOOTH_H,
    KNOB_H,
    make_face_gear,
    make_knob_screw,
    make_thread_hole_cutter,
    make_thread_rod,
)

HALF_TOOTH = np.radians(180 / YAW_TEETH)


def test_thread_rod_dimensions():
    rod = make_thread_rod(20)
    assert rod.is_watertight
    assert abs(rod.bounds[1][2] - 20) < 0.01
    r = np.linalg.norm(rod.vertices[:, :2], axis=1)
    r = r[r > 1.0]  # 排除封口中心点
    assert abs(r.max() - 6.0) < 0.05
    assert abs(r.min() - (6.0 - 0.6 * 2.5)) < 0.05


def test_thread_hole_has_clearance():
    rod, cutter = make_thread_rod(20), make_thread_hole_cutter(20)
    assert rod.intersection(cutter).volume == pytest.approx(rod.volume, rel=1e-3)
    assert cutter.volume > rod.volume * 1.05


def test_face_gear_meshes_with_rotated_copy():
    g = make_face_gear()
    assert g.is_watertight
    # 一半翻转后旋转半齿：两齿面贴合，相互嵌入体积很小
    mate = g.copy()
    mate.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    mate.apply_transform(trimesh.transformations.rotation_matrix(HALF_TOOTH, [0, 0, 1]))
    mate.apply_translation([0, 0, GEAR_ENGAGE])
    assert g.intersection(mate).volume < 1.0
    # 对照：不错开半齿时齿尖对齿尖，必然互相嵌入
    clash = mate.copy()
    clash.apply_transform(
        trimesh.transformations.rotation_matrix(-HALF_TOOTH, [0, 0, 1])
    )
    assert g.intersection(clash).volume > 20.0


def test_knob_screw():
    s = make_knob_screw(30)
    assert s.is_watertight
    assert s.bounds[0][2] == pytest.approx(0, abs=0.01)
    assert s.bounds[1][2] == pytest.approx(KNOB_H + 30, abs=0.01)


def test_gear_stays_locked_after_1mm_lift():
    # 旋钮松动 1 mm 时，齿仍咬住：要跳到下一格必须经过齿尖对齿尖，此时仍撞齿
    g = make_face_gear()
    tips_on_tips = g.copy()
    tips_on_tips.apply_transform(
        trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
    )
    tips_on_tips.apply_translation([0, 0, GEAR_ENGAGE + 1.0])
    assert g.intersection(tips_on_tips).volume > 5.0


def test_gear_engage_is_true_seating_distance():
    # GEAR_ENGAGE 时刚好不干涉，再压近 0.3 mm 就干涉
    g = make_face_gear()
    for dz, ok in ((0.0, True), (-0.3, False)):
        mate = g.copy()
        mate.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
        mate.apply_transform(
            trimesh.transformations.rotation_matrix(HALF_TOOTH, [0, 0, 1])
        )
        mate.apply_translation([0, 0, GEAR_ENGAGE + dz])
        v = g.intersection(mate).volume
        assert (v < 1.0) if ok else (v > 1.0)


def _bed_contact_area(m):
    n = m.face_normals
    on_bed = (n[:, 2] < -0.99) & (m.triangles[:, :, 2].max(axis=1) < 0.01)
    return m.area_faces[on_bed].sum()


MAX_CANTILEVER = 3.5


def _floating_floor_area(m):
    """最大一块悬空的水平朝下平面面积（需要支撑）；孔顶/螺纹牙顶这类小弧面不计"""
    n = m.face_normals
    floating = np.where((n[:, 2] < -0.999) & (m.triangles[:, :, 2].min(axis=1) > 0.5))[
        0
    ]
    if len(floating) == 0:
        return 0.0
    keep = set(floating)
    edges = [e for e in m.face_adjacency if e[0] in keep and e[1] in keep]
    groups = trimesh.graph.connected_components(edges, nodes=floating, min_len=1)
    areas = []
    for g in groups:
        g = list(g)
        ext = np.ptp(m.triangles[g].reshape(-1, 3)[:, :2], axis=0)
        # 窄于 3.5 mm 的长条是从墙上直接悬挑出去的唇，不用支撑
        if ext.min() > MAX_CANTILEVER:
            areas.append(m.area_faces[g].sum())
    return max(areas, default=0.0)


def _floating_islands(m, layer=0.2):
    """逐层切片，找“下面一层完全没有材料”的新区域（切片软件报的浮空区域）"""
    found, prev = [], None
    # 切片高度错开 0.013：避免正好落在孔底/面上这种退化位置（截面会算错）
    for z in np.arange(layer / 2 + 0.013, m.bounds[1][2], layer):
        s = m.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
        polys = [] if s is None else list(s.to_2D(to_2D=np.eye(4))[0].polygons_full)
        if prev is not None:
            found += [
                (round(float(z), 2), round(p.area, 3))
                for p in polys
                if p.area > 0.005 and p.intersection(prev).area < 1e-4
            ]
        prev = unary_union(polys)
    return found


def test_knob_screw_custom_head():
    s = make_knob_screw(11, knob_d=30, knob_h=5)
    assert s.is_watertight
    assert s.bounds[1][2] == pytest.approx(5 + 11, abs=0.01)


def test_yaw_gear_inner_pitch_printable():
    assert 2 * np.pi * YAW_R_IN / YAW_TEETH >= 1.9


def test_tooth_height_clears_with_1_5_turns():
    assert YAW_TOOTH_H + 0.15 <= 1.5 * 2.5 - 1.0


def test_hook_is_printable_solid():
    h = build_hook()
    assert h.is_watertight and max(h.extents) <= 180


@pytest.mark.parametrize("t", [54.0, 55.0, 57.0])
def test_clamp_fits_and_reaches(t):
    hook, bar, screw = build_clamp_check(t)
    assert hook.intersection(bar).volume < 1e-3  # 放得进
    assert hook.intersection(screw).volume < 1e-3  # 螺纹相位对齐后不干涉
    inner_face = 55.0 - t
    assert screw.bounds[1][1] == pytest.approx(inner_face, abs=0.05)  # 螺丝尖贴住方钢
    assert inner_face - screw.bounds[0][1] <= 18.0  # 旋钮头凸出 ≤ 18
    assert inner_face - hook.bounds[0][1] <= 18.0  # 挂钩凸出 ≤ 18


def _peg_probe(y, z, dx=0.0):
    """两根短销（转盘坐标），与撑杆真实短销同长；dx：两条腿各往外掰开多少"""
    pegs = []
    for sx in (-1, 1):
        x0, x1 = PEG_TIP_X + dx, RAIL_X + RAIL_W / 2 + 0.5 + dx  # 末端 → 腿内侧
        c = trimesh.creation.cylinder(radius=PEG_R, height=x1 - x0, sections=64)
        c.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
        c.apply_translation([sx * (x0 + x1) / 2, y, z])
        pegs.append(c)
    return trimesh.util.concatenate(pegs)


def test_peg_positions_spread_enough():
    s = [peg_s(t) for t in TILTS]
    assert s[0] == pytest.approx(-7.4, abs=0.1) and s[-1] == pytest.approx(
        41.2, abs=0.1
    )
    assert all(b - a >= 2 * PEG_R for a, b in zip(s, s[1:]))  # 相邻卡座放得下一根短销


@pytest.mark.parametrize(
    "yaw, meshes", [(0, True), (45, True), (-45, True), (2.5, False)]
)
def test_yaw_gear_meshes_every_5_degrees(yaw, meshes):
    disc = build_yaw_disc()
    disc.apply_transform(_yaw_matrix(yaw))
    v = build_hook().intersection(disc).volume
    assert (v < 1.0) if meshes else (v > 5.0)


def test_seat_and_disc_are_solids():
    for m in (build_yaw_disc(), build_seat()):
        assert m.is_watertight and max(m.extents) <= 180


def test_seat_sits_on_disc_keys():
    assert build_yaw_disc().intersection(build_seat()).volume < 1e-3


@pytest.mark.parametrize("tilt", TILTS)
def test_rack_seats_hold_peg(tilt):
    # 短销放在卡座：不嵌入导轨；往屋里挪 1 mm 就撞挡墙
    seat = build_seat()
    assert seat.intersection(_peg_probe(peg_s(tilt), PEG_Z)).volume < 0.5
    assert seat.intersection(_peg_probe(peg_s(tilt) - 1.0, PEG_Z)).volume > 1.0


@pytest.mark.parametrize("tilt", TILTS)
def test_strut_length_matches_rack(tilt):
    m = strut_matrix(tilt)
    top = m @ [0, 0, 0, 1]
    bot = m @ [*_peg_local(), 1]
    assert np.linalg.norm(top[:3] - bot[:3]) == pytest.approx(STRUT_LEN, abs=1e-6)
    assert bot[1] == pytest.approx(peg_s(tilt), abs=1e-6)
    assert bot[2] == pytest.approx(PEG_Z, abs=1e-6)


@pytest.mark.parametrize("tilt", TILTS)
def test_tray_strut_seat_hinge_no_clash(tilt):
    tray = build_tray()
    tray.apply_transform(tilt_matrix(tilt))
    strut = build_strut()
    strut.apply_transform(strut_matrix(tilt))
    seat = build_seat()
    assert tray.intersection(seat).volume < 1e-3
    assert strut.intersection(seat).volume < 0.5
    assert strut.intersection(tray).volume < 0.5


@pytest.mark.parametrize("name", ["tray_strut", "tray_strut_long"])
def test_strut_pegs_touch_bed(name):
    # 短销是横着的圆柱，从腿往里伸出 9 mm 多：底面不贴平台就是悬臂（切片软件报"浮空悬臂"）
    m = print_parts()[name]
    end = m.bounds[1][1] - 2 * PEG_R  # 撑杆下端那几毫米
    for x in (RAIL_X - 3, RAIL_X, RAIL_X + 3, -RAIL_X):
        s = m.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0])
        v = s.vertices[s.vertices[:, 1] > end]
        assert len(v) and v[:, 2].min() < 0.05, x


def test_tray_strut_pin_printable():
    for m in (build_tray(), build_strut(), make_hinge_pin()):
        assert m.is_watertight and max(m.extents) <= 180


GRID = [(y, t) for y in (-45, -30, 0, 30, 45) for t in TILTS]


@pytest.mark.parametrize("yaw, tilt", GRID)
def test_moving_parts_clear(yaw, tilt):
    p = assemble(yaw, tilt)
    for a in ("board", "tray", "strut"):
        for b in ("hook", "bar", "knob_yaw", "yaw_disc"):
            assert p[a].intersection(p[b]).volume < 1e-3, (a, b)
    assert p["board"].intersection(p["seat"]).volume < 1e-3
    assert p["board"].intersection(p["strut"]).volume < 1e-3


@pytest.mark.parametrize("t", [54.0, 55.0, 57.0])
@pytest.mark.parametrize("yaw, tilt", GRID)
def test_board_clears_screen(yaw, tilt, t):
    p = assemble(yaw, tilt, t)
    assert p["board"].bounds[0][1] - screen_y(t) >= 20.0


@pytest.mark.parametrize("tilt", TILTS)
def test_strut_clears_yaw_knob(tilt):
    p = assemble(0, tilt)
    assert p["strut"].intersection(p["knob_yaw"]).volume < 1e-3


def test_seat_sweep_clears_hook():
    for yaw in range(-45, 46, 5):
        p = assemble(yaw, 0)
        assert p["seat"].intersection(p["hook"]).volume < 1e-3


PRINT_SET = {
    "hook",
    "yaw_disc",
    "seat",
    "tray_strut",
    "tray_strut_long",
    "knob_yaw",
    "knob_clamp",
    "hinge_pin",
    "key",
}


def test_print_parts_set_and_fit():
    parts = print_parts()
    assert set(parts) == PRINT_SET
    for name, m in parts.items():
        assert m.is_watertight, name
        assert max(m.extents) <= 180, name
        assert m.bounds[0][2] == pytest.approx(0, abs=0.01), name


def test_print_parts_sit_flat_without_floating_floors():
    for name, m in print_parts().items():
        assert _bed_contact_area(m) > 200 or name in ("key", "hinge_pin"), name
        assert _floating_floor_area(m) < 30, name


def test_print_parts_have_no_floating_islands():
    for name, m in print_parts().items():
        assert _floating_islands(m) == [], name


def test_hook_prints_on_its_side():
    assert print_parts()["hook"].extents[2] == pytest.approx(HOOK_WIDTH, abs=0.01)


def test_rack_teeth_thick_enough():
    # 相邻卡座之间的挡齿底宽 ≥ 2 mm（≥ 5 道 0.4 线），否则打不出来或一推就断
    s = [peg_s(t) for t in TILTS]
    assert min(b - a for a, b in zip(s, s[1:])) - 2 * PEG_R >= 2.0


def test_clamp_has_travel_on_thinnest_bar():
    # 最薄的方钢：螺丝尖刚贴住时，旋钮头离内腿外面还有 ≥ 1 mm，能继续拧紧
    hook, bar, screw = build_clamp_check(BAR_MIN)
    head_inner = screw.bounds[0][1] + CLAMP_HEAD_H
    assert (INNER_LEG_Y - INNER_LEG) - head_inner >= 1.0


def test_tray_inner_edge_locates_board():
    # 板托平板内边就在 BOARD_SETBACK：KT 板对齐板托内边粘，离窗纱的余量才成立
    sec = build_tray().section(plane_origin=[0, 0, 0], plane_normal=[1, 0, 0])
    assert sec.bounds[0][1] == pytest.approx(BOARD_SETBACK, abs=0.01)


@pytest.mark.parametrize("yaw", [-45, 0, 45])
def test_screws_fit_their_threads(yaw):
    p = assemble(yaw, 20)
    assert p["knob_yaw"].intersection(p["hook"]).volume < 1e-3
    assert p["hinge_pins"].intersection(p["seat"]).volume < 1e-3
    for other in ("tray", "strut", "board"):
        assert p["hinge_pins"].intersection(p[other]).volume < 1e-3, other


def test_yaw_knob_engages_after_loosening():
    # 拧松一圈半让齿脱开后，螺杆仍有 ≥ 6 mm 拧在托架里；拧到底也不顶到盲孔底
    tip = assemble(0, 0)["knob_yaw"].bounds[0][2]
    assert tip >= SHELF_TOP - 1 - YAW_HOLE_DEPTH + 1
    assert SHELF_TOP - (tip + 1.5 * THREAD_PITCH) >= 6.0


def test_keys_fit_and_stay_engaged_when_loosened():
    p = assemble(0, 0)
    assert p["keys"].intersection(p["seat"]).volume < 1e-3
    assert p["keys"].intersection(p["yaw_disc"]).volume < 1e-3
    # 拧松一圈半、座抬起 3.75 mm，定位块仍插在座的凹坑里 ≥ 1 mm
    lift = 1.5 * THREAD_PITCH
    assert p["keys"].bounds[1][2] - (SEAT_Z0 + lift) >= 1.0


@pytest.mark.parametrize("notch", TILTS)
def test_standard_strut_tilt_equals_notch(notch):
    assert strut_tilt(notch) == pytest.approx(notch, abs=1e-6)


def test_long_strut_fills_in_between():
    # 加长撑杆落在同一档卡座，倾角比标准撑杆大约 5°，两根换着用约每 5° 一档
    for notch in TILTS:
        assert 3.5 <= strut_tilt(notch, STRUT_LONG_LEN) - notch <= 6.0, notch


@pytest.mark.parametrize("yaw", [-45, 0, 45])
@pytest.mark.parametrize("notch", TILTS)
def test_long_strut_clears_everything(yaw, notch):
    p = assemble(yaw, notch, strut_len=STRUT_LONG_LEN)
    for a in ("board", "tray", "strut"):
        for b in ("hook", "bar", "knob_yaw", "yaw_disc", "hinge_pins"):
            assert p[a].intersection(p[b]).volume < 1e-3, (a, b)
    assert p["board"].intersection(p["seat"]).volume < 1e-3
    assert p["strut"].intersection(p["seat"]).volume < 0.5
    assert p["strut"].intersection(p["tray"]).volume < 0.5
    for t in (54.0, 57.0):
        q = assemble(yaw, notch, t, strut_len=STRUT_LONG_LEN)
        assert q["board"].bounds[0][1] - screen_y(t) >= 20.0


# ===== 撑杆防脱：板托卡扣 + 导轨封顶槽道 =====
def _crossbar_probe(z):
    """撑杆上横梁（铰链坐标），从装配位置沿板的法向挪 z"""
    c = trimesh.creation.cylinder(radius=STRUT_BAR / 2, height=120, sections=64)
    c.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    c.apply_translation([0, STRUT_LB, STRUT_Z + z])
    return c


def test_tray_tube_holds_crossbar():
    tray = build_tray()
    # 横梁在套管里不碰管壁；往开口（粘 KT 板那面）挪 2 mm 被唇挡住，往反方向挪也被管底挡住
    assert tray.intersection(_crossbar_probe(0)).volume < 1e-3
    assert tray.intersection(_crossbar_probe(2.0)).volume > 5.0
    assert tray.intersection(_crossbar_probe(-1.5)).volume > 5.0
    # 开口比横梁窄，按进去要撑开卡扣唇；但每边只撑 ≤ 0.4 mm，PLA 不会裂
    assert CLIP_OPEN < STRUT_BAR
    assert (STRUT_BAR - CLIP_OPEN) / 2 <= 0.4


@pytest.mark.parametrize("tilt", TILTS)
def test_channel_lets_peg_cross_teeth_but_not_escape(tilt):
    seat = build_seat()
    s = peg_s(tilt)
    # 在槽道里抬到越过挡墙的高度，短销不碰导轨和封顶
    lifted = PEG_Z + RACK_TOOTH + 0.1
    assert seat.intersection(_peg_probe(s, lifted)).volume < 0.5
    # 再往上就顶到封顶唇：短销拔不出来
    assert seat.intersection(_peg_probe(s, lifted + 1.5)).volume > 1.0


def test_channel_open_only_at_outer_end():
    seat = build_seat()
    y0, y_end = _rack_ends()
    lifted = PEG_Z + RACK_TOOTH + 0.1
    # 从外端抬着推进去，一路能滑到最里一档
    for y in np.arange(peg_s(TILTS[0]), y_end + 6, 1.0):
        assert seat.intersection(_peg_probe(y, lifted)).volume < 0.5, y
    # 外端以外往上能拿出来（装撑杆的入口）
    assert seat.intersection(_peg_probe(y_end + 6, lifted + 10)).volume < 0.5
    # 里端封死
    assert seat.intersection(_peg_probe(y0 - 2, lifted)).volume > 1.0


@pytest.mark.parametrize("tilt", TILTS)
@pytest.mark.parametrize("splay", [0.0, 3.0, 6.0])
def test_peg_stays_under_lip_when_legs_splay(tilt, splay):
    # 腿往外掰开 splay 后，短销仍在封顶唇下面：抬到越过挡墙再高 1.5 mm 就顶住
    # （封顶唇外段是 45° 斜面，掰得越开能多抬一点，但要掰开 9 mm 以上才出得来）
    seat = build_seat()
    lifted = PEG_Z + RACK_TOOTH + 0.1
    probe = _peg_probe(peg_s(tilt), lifted + 1.5 + splay, dx=splay)
    assert seat.intersection(probe).volume > 1.0


def test_peg_reaches_well_past_rail():
    # 短销伸过导轨内侧面 ≥ 6 mm（原来只有 1 mm，被唇盖住 2.6 mm，一掰就出来）
    assert (RAIL_X - RAIL_W / 2) - PEG_TIP_X >= 6.0
    s = build_strut().section(plane_origin=_peg_local(), plane_normal=[0, 1, 0])
    xs = s.vertices[:, 0]
    assert xs[xs > 0].min() == pytest.approx(PEG_TIP_X, abs=0.05)


def test_channel_wall_merges_into_lug():
    # 内侧墙和铰链耳板之间不留窄缝（< 1 mm 的缝打印会糊住、藏丝）
    seat = build_seat()
    y0, y_end = _rack_ends()
    for x in np.arange(LUG_X + LUG_T / 2 - 0.3, PEG_TIP_X - PEG_TIP_GAP - 0.2, 0.25):
        s = seat.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0])
        v = s.vertices[(s.vertices[:, 1] > y0 + 3) & (s.vertices[:, 1] < y_end - 3)]
        assert v[:, 2].max() > LIP_Z0, x


def test_crossbar_cannot_slide_in_tube():
    # 套管两端顶到撑杆两条腿内侧，横梁沿套管最多窜 0.5 mm
    tray = build_tray()
    s = tray.section(plane_origin=[0, STRUT_LB, 0], plane_normal=[0, 1, 0])
    leg_in = STRUT_LEG_X - STRUT_BAR / 2
    assert leg_in - s.bounds[1][0] <= 0.5 + 1e-6
    assert leg_in + s.bounds[0][0] <= 0.5 + 1e-6
    assert s.bounds[1][0] < leg_in


def test_lip_height_matches_tooth():
    assert LIP_Z0 - (PEG_Z + RACK_TOOTH + PEG_R) == pytest.approx(0.6, abs=1e-6)


# ===== 板托和撑杆一体打印 =====
@pytest.mark.parametrize("length", [STRUT_LEN, STRUT_LONG_LEN])
def test_one_piece_print_has_clearance(length):
    tray, strut = build_tray_strut(length)
    # 一起打印时两者不粘：横梁四周留 ≥ 0.3 mm，其余部分不相碰
    assert tray.intersection(strut).volume < 1e-3
    c = trimesh.creation.cylinder(radius=STRUT_BAR / 2 + 0.3, height=100, sections=96)
    c.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    c.apply_translation([0, STRUT_LB, STRUT_Z])
    assert tray.intersection(c).volume < 1e-3


def test_one_piece_strut_lies_on_bed():
    # 一体件翻面打印：板面和撑杆都贴在打印平台上，撑杆不用支撑
    m = print_parts()["tray_strut"]
    parts = m.split(only_watertight=False)
    assert len(parts) == 2
    for p in parts:
        assert p.bounds[0][2] == pytest.approx(0, abs=0.01)
