import numpy as np
import pytest
import trimesh

from foil_reflector_bracket import (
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
    mate.apply_translation([0, 0, 2 * TOOTH_HEIGHT - 0.3])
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


@pytest.mark.parametrize("t", [3.0, 6.0, 12.0])
def test_hook_follows_bar_thickness(t):
    hook = build_hook(t)
    assert hook.is_watertight
    assert max(hook.extents) <= 180
    bar = trimesh.creation.box(extents=[50, t, 40])
    bar.apply_translation([0, t / 2, -20])
    assert hook.intersection(bar).volume < 1e-3  # 扁铁放得进开口


@pytest.mark.parametrize("t", [3.0, 12.0])
def test_clamp_screw_reaches_bar_without_hitting_hook(t):
    hook = build_hook(t)
    screw = make_knob_screw(CLAMP_SHANK)
    screw.apply_transform(
        trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    )  # 旋钮朝外 (+y)，螺丝尖朝扁铁
    screw.apply_translation([0, t - screw.bounds[0][1], CLAMP_Z])
    assert hook.intersection(screw).volume < 1e-3


@pytest.mark.parametrize("yaw", [-60, 0, 60])
@pytest.mark.parametrize("tilt", [-30, 0, 45])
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
