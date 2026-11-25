import numpy as np
import pytest
import trimesh

from foil_reflector_bracket import (
    KNOB_H,
    TILT_AXIS_Z,
    TOOTH_HEIGHT,
    build_tray,
    build_yaw_block,
    make_face_gear,
    make_knob_screw,
    make_thread_hole_cutter,
    make_thread_rod,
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
