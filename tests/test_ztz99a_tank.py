from pathlib import Path

import trimesh

from ztz99a_tank import (
    AXLE_DIAMETER,
    BODY_HEIGHT,
    BODY_WIDTH,
    HULL_LENGTH,
    MAIN_GUN_LENGTH,
    OUTPUT_PATH,
    TOTAL_LENGTH,
    TURRET_CLEARANCE,
    WHEEL_CLEARANCE,
    WHEEL_COUNT_PER_SIDE,
    WHEEL_DIAMETER,
    WHEEL_THICKNESS,
    assemble_tank,
    build_turret,
    build_wheels,
    build_hull,
    export_tank_model,
    wheel_center_positions,
)


def test_core_dimensions_constants():
    assert TOTAL_LENGTH == 150.0
    assert HULL_LENGTH == 104.0
    assert WHEEL_COUNT_PER_SIDE == 6


def test_wheel_centers_are_six_per_side_and_evenly_spaced():
    left, right = wheel_center_positions()

    assert len(left) == 6
    assert len(right) == 6
    assert BODY_WIDTH == 48.0
    assert BODY_HEIGHT == 16.0
    assert WHEEL_DIAMETER == 9.6
    assert left[0][0] < left[-1][0]
    assert round(left[1][0] - left[0][0], 2) == round(left[2][0] - left[1][0], 2)
    assert left[0][1] == -right[0][1]


def test_wheel_centers_sit_below_hull():
    left, _ = wheel_center_positions()
    z_center = left[0][2]
    top_of_wheel = z_center + WHEEL_DIAMETER / 2

    assert top_of_wheel < BODY_HEIGHT


def test_hull_contains_turret_socket_and_twelve_axles():
    hull, metadata = build_hull()

    assert hull.is_volume
    assert round(metadata["bounds"][0], 1) == -52.0
    assert round(metadata["bounds"][1], 1) == 52.0
    assert metadata["axle_count"] == 12
    assert metadata["turret_socket_diameter"] == 20.0
    assert metadata["axle_diameter"] == AXLE_DIAMETER


def test_hull_metadata_records_skirt_cover_height():
    _, metadata = build_hull()

    assert metadata["skirt_bottom_z"] > 5.0
    assert metadata["skirt_bottom_z"] < 12.0


def test_build_wheels_returns_twelve_wheels_with_clearance_hole():
    wheels, metadata = build_wheels()

    assert len(wheels) == 12
    assert metadata["diameter"] == WHEEL_DIAMETER
    assert metadata["thickness"] == WHEEL_THICKNESS
    assert metadata["inner_hole_diameter"] == AXLE_DIAMETER + WHEEL_CLEARANCE * 2


def test_wheels_are_mirrored_across_hull_centerline():
    wheels, _ = build_wheels()
    centroids = sorted((round(mesh.centroid[0], 2), round(mesh.centroid[1], 2)) for mesh in wheels)

    assert centroids[0][1] < 0
    assert centroids[-1][1] > 0
    assert {value for _, value in centroids} == {-20.8, 20.8}


def test_build_turret_returns_snap_fit_rotating_module():
    turret, metadata = build_turret()

    assert turret.is_volume
    assert metadata["gun_length"] == MAIN_GUN_LENGTH
    assert metadata["peg_diameter"] == 20.0 - TURRET_CLEARANCE * 2
    assert metadata["snap_ring_diameter"] > metadata["peg_diameter"]
    assert round(metadata["top_z"], 1) == 33.0


def test_turret_centroid_stays_near_socket_axis():
    turret, _ = build_turret()

    assert 0.0 < turret.centroid[0] < 24.0
    assert abs(turret.centroid[1]) < 1.0


def test_assemble_tank_returns_fourteen_meshes():
    meshes, metadata = assemble_tank()

    assert len(meshes) == 14
    assert metadata["wheel_count"] == 12
    assert metadata["has_turret"] is True


def test_export_tank_model_writes_stl(tmp_path: Path):
    output = tmp_path / "ztz99a_tank.stl"

    export_tank_model(output)

    assert output.exists()
    assert output.stat().st_size > 0


def test_exported_mesh_matches_spec_bounds(tmp_path: Path):
    output = tmp_path / OUTPUT_PATH.name
    export_tank_model(output)

    mesh = trimesh.load_mesh(output, force="mesh")
    size = mesh.extents

    assert round(size[0], 1) == 150.0
    assert round(size[1], 1) == 48.0
    assert round(size[2], 1) == 33.0
