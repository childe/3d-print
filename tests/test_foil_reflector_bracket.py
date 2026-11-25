import numpy as np
import pytest
import trimesh
from shapely.ops import unary_union

BAR_THICKNESS_NOMINAL = 55.0

from foil_reflector_bracket import (
    GEAR_ENGAGE,
    HOOK_WIDTH,
    TILT_MAX,
    TILT_MIN,
    YAW_MAX,
    build_bar_clamp_check,
    CLAMP_SHANK,
    CLAMP_Z,
    KNOB_H,
    TILT_AXIS_Z,
    TOOTH_HEIGHT,
    assemble,
    build_hook,
    build_tray,
    build_yaw_block,
    make_face_gear,
    make_knob_screw,
    make_thread_hole_cutter,
    make_thread_rod,
    print_parts,
)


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
    mate.apply_transform(
        trimesh.transformations.rotation_matrix(np.radians(5), [0, 0, 1])
    )
    mate.apply_translation([0, 0, GEAR_ENGAGE])
    assert g.intersection(mate).volume < 1.0
    # 对照：不错开半齿时齿尖对齿尖，必然互相嵌入
    clash = mate.copy()
    clash.apply_transform(
        trimesh.transformations.rotation_matrix(np.radians(-5), [0, 0, 1])
    )
    assert g.intersection(clash).volume > 20.0


def test_knob_screw():
    s = make_knob_screw(30)
    assert s.is_watertight
    assert s.bounds[0][2] == pytest.approx(0, abs=0.01)
    assert s.bounds[1][2] == pytest.approx(KNOB_H + 30, abs=0.01)


def test_yaw_block_and_tray_are_printable_solids():
    for part in (build_yaw_block(), build_tray()):
        assert part.is_watertight
        assert max(part.extents) <= 180


def test_tray_plate_above_yaw_block():
    # 托盘板底到俯仰轴距离 32 > 转向块耳板圆头半径 20
    tray = build_tray()
    assert tray.bounds[1][2] == pytest.approx(TILT_AXIS_Z + 32 + 4, abs=0.01)
    assert build_yaw_block().bounds[1][2] <= TILT_AXIS_Z + 20 + 0.01


@pytest.mark.parametrize("tilt, meshes", [(0, True), (30, True), (5, False)])
def test_tilt_gears_mesh_every_10_degrees(tilt, meshes):
    yaw, tray = build_yaw_block(), build_tray()
    tray.apply_transform(
        trimesh.transformations.rotation_matrix(
            np.radians(tilt), [1, 0, 0], [0, 0, TILT_AXIS_Z]
        )
    )
    overlap = yaw.intersection(tray).volume
    assert (overlap < 1.0) if meshes else (overlap > 20.0)


@pytest.mark.parametrize("t", [3.0, 6.0, 12.0, 55.0])
def test_hook_follows_bar_thickness(t):
    hook = build_hook(t)
    assert hook.is_watertight
    assert max(hook.extents) <= 180
    bar = trimesh.creation.box(extents=[50, t, 40])
    bar.apply_translation([0, t / 2, -20])
    assert hook.intersection(bar).volume < 1e-3  # 扁铁放得进开口


@pytest.mark.parametrize("t", [3.0, 12.0])
def test_clamp_screw_reaches_bar_without_hitting_hook(t):
    hook, bar, screw = build_bar_clamp_check(t, 0.0)
    assert hook.intersection(screw).volume < 1e-3


def test_angle_limits_are_reachable_notches():
    # 齿盘每 10° 一格，极限角必须落在格上
    for a in (TILT_MIN, TILT_MAX, YAW_MAX):
        assert a % 10 == 0


@pytest.mark.parametrize("yaw", [-YAW_MAX, 0, YAW_MAX])
@pytest.mark.parametrize("tilt", [TILT_MIN, 0, TILT_MAX])
def test_board_clears_everything(yaw, tilt):
    p = assemble(yaw, tilt)
    for other in ("hook", "yaw_block", "bar"):
        assert p["board"].intersection(p[other]).volume < 1e-3, other
    assert p["tray"].intersection(p["hook"]).volume < 1e-3


@pytest.mark.parametrize("yaw, meshes", [(0, True), (60, True), (5, False)])
def test_yaw_gears_mesh_every_10_degrees(yaw, meshes):
    p = assemble(yaw, 0)
    overlap = p["hook"].intersection(p["yaw_block"]).volume
    assert (overlap < 1.0) if meshes else (overlap > 20.0)


def test_print_parts_fit_a1_mini():
    parts = print_parts()
    assert set(parts) == {
        "hook",
        "yaw_block",
        "tray",
        "knob_yaw",
        "knob_tilt",
        "knob_clamp",
    }
    for name, part in parts.items():
        assert part.is_watertight, name
        assert max(part.extents) <= 180, name
        assert part.bounds[0][2] == pytest.approx(0, abs=0.01), name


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
            trimesh.transformations.rotation_matrix(np.radians(5), [0, 0, 1])
        )
        mate.apply_translation([0, 0, GEAR_ENGAGE + dz])
        v = g.intersection(mate).volume
        assert (v < 1.0) if ok else (v > 1.0)


def _bed_contact_area(m):
    n = m.face_normals
    on_bed = (n[:, 2] < -0.99) & (m.triangles[:, :, 2].max(axis=1) < 0.01)
    return m.area_faces[on_bed].sum()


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
    return max(m.area_faces[list(g)].sum() for g in groups)


def test_print_parts_sit_flat_without_floating_floors():
    for name, part in print_parts().items():
        assert _bed_contact_area(part) > 200, name
        assert _floating_floor_area(part) < 30, name


def test_hook_prints_on_its_side():
    # 侧放打印：层线平行于挂钩轮廓，顶紧时后腿不沿层线开裂
    assert print_parts()["hook"].extents[2] == pytest.approx(HOOK_WIDTH, abs=0.01)


@pytest.mark.parametrize("error", [-1.5, 0.0, 1.5])
def test_clamp_tolerates_measurement_error(error):
    # 用户量的厚度有 ±1.5 mm 误差时，扁铁仍放得进、顶紧螺丝仍够得着
    hook, bar, screw = build_bar_clamp_check(BAR_THICKNESS_NOMINAL, error)
    assert hook.intersection(bar).volume < 1e-3
    assert hook.intersection(screw).volume < 1e-3
    assert screw.bounds[0][1] <= BAR_THICKNESS_NOMINAL + error + 1e-6


def _floating_islands(m, layer=0.2):
    """逐层切片，找“下面一层完全没有材料”的新区域（切片软件报的浮空区域）"""
    found, prev = [], None
    for z in np.arange(layer / 2, m.bounds[1][2], layer):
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


def test_print_parts_have_no_floating_islands():
    for name, part in print_parts().items():
        assert _floating_islands(part) == [], name
