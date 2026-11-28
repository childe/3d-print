from pathlib import Path

import trimesh

from ztz99a_tank import (
    AXLE_DIAMETER,
    BODY_WIDTH,
    DRIVER_HATCH_SWING_DEGREES,
    GUN_PITCH_MAX_DEGREES,
    GUN_PITCH_MIN_DEGREES,
    HATCH_SWING_DEGREES,
    HULL_LENGTH,
    MAIN_GUN_LENGTH,
    OUTPUT_PATH,
    TOTAL_LENGTH,
    TURRET_CLEARANCE,
    WHEEL_CLEARANCE,
    WHEEL_COUNT_PER_SIDE,
    WHEEL_DIAMETER,
    assemble_tank,
    build_gun_module,
    build_hatches,
    build_hull,
    build_printability_report,
    build_turret_shell,
    build_wheels,
    export_tank_model,
)


def test_v2_motion_constants_match_spec():
    assert TOTAL_LENGTH == 150.0
    assert HULL_LENGTH == 104.0
    assert BODY_WIDTH == 48.0
    assert MAIN_GUN_LENGTH == 46.0
    assert WHEEL_COUNT_PER_SIDE == 6
    assert TURRET_CLEARANCE == 0.4
    assert GUN_PITCH_MIN_DEGREES == -5.0
    assert GUN_PITCH_MAX_DEGREES == 15.0
    assert DRIVER_HATCH_SWING_DEGREES == 120.0
    assert HATCH_SWING_DEGREES == 120.0


def test_v2_hull_is_continuous_and_not_a_plain_box():
    hull, metadata = build_hull()

    assert hull.is_volume
    assert metadata["is_continuous_body"] is True
    assert metadata["front_glacis_angle_deg"] >= 55.0
    assert metadata["engine_deck_step_height"] >= 1.0
    assert (
        metadata["turret_ring_outer_diameter"] > metadata["turret_ring_inner_diameter"]
    )
    assert metadata["engine_grille_count"] == 3
    assert metadata["side_skirt_panel_count"] == 3
    assert round(hull.extents[0], 1) == HULL_LENGTH
    assert round(hull.extents[1], 1) == BODY_WIDTH


def test_v2_wheels_keep_rotation_clearance_and_visual_layers():
    wheels, metadata = build_wheels()

    assert len(wheels) == 12
    assert metadata["count"] == 12
    assert metadata["diameter"] == WHEEL_DIAMETER
    assert metadata["inner_hole_diameter"] == AXLE_DIAMETER + WHEEL_CLEARANCE * 2
    assert metadata["has_outer_rim"] is True
    assert metadata["has_hub_boss"] is True
    assert metadata["spoke_count"] == 6


def test_v2_wheels_remain_visible_below_side_skirts():
    wheels, _ = build_wheels()
    _, hull_metadata = build_hull()

    wheel_outer_y = max(
        max(abs(mesh.bounds[0][1]), abs(mesh.bounds[1][1])) for mesh in wheels
    )

    assert wheel_outer_y > hull_metadata["side_skirt_inner_y"]
    assert hull_metadata["track_outer_y"] >= 23.5


def test_v2_turret_shell_has_wedge_form_and_launcher_details():
    turret, metadata = build_turret_shell()

    assert turret.is_volume
    assert metadata["smoke_launcher_count"] == 10
    assert metadata["has_wedge_cheeks"] is True
    assert metadata["commander_side"] == "right"
    assert metadata["rotation_peg_diameter"] < metadata["rotation_ring_diameter"]
    assert metadata["gun_cradle_width"] >= 7.0
    assert metadata["gun_cradle_height"] >= 6.0
    assert round(metadata["top_z"], 1) == 36.0


def test_v2_assembly_supports_lower_mantlet_opening():
    turret, _ = build_turret_shell()
    gun, metadata = build_gun_module()
    combined = trimesh.util.concatenate([turret, gun])
    verts = combined.vertices
    mask = (
        (verts[:, 0] >= 31.0)
        & (verts[:, 0] <= 40.0)
        & (abs(verts[:, 1]) <= 4.5)
        & (verts[:, 2] <= 21.0)
    )

    assert mask.any()
    assert metadata["lower_mantlet_support_z"] <= 21.0


def test_v2_printability_report_limits_bridge_and_overhang_risk():
    report = build_printability_report()

    assert report["mantlet_bridge_gap_mm"] <= 4.0
    assert report["critical_opening_support_z"] <= 21.0
    assert report["track_bottom_z"] == 0.0


def test_v2_printability_report_keeps_moving_part_clearances_in_fdm_range():
    report = build_printability_report()

    assert report["wheel_clearance_mm"] == 0.3
    assert report["turret_ring_clearance_mm"] == 0.4
    assert report["gun_trunnion_vertical_clearance_mm"] >= 1.8
    assert report["gun_trunnion_horizontal_clearance_mm"] >= 2.4


def test_v2_printability_report_tracks_hatch_swing_interference_clearance():
    report = build_printability_report()

    assert report["driver_hatch_swing_clearance_mm"] >= 4.0
    assert report["commander_hatch_swing_clearance_mm"] >= 2.0
    assert report["driver_hatch_is_supported"] is True
    assert report["commander_hatch_pin_engaged"] is True


def test_v2_gun_module_has_trunnions_and_pitch_limits():
    gun, metadata = build_gun_module()

    assert gun.is_volume
    assert metadata["gun_length"] == MAIN_GUN_LENGTH
    assert metadata["left_trunnion_diameter"] == metadata["right_trunnion_diameter"]
    assert metadata["pitch_limits_deg"] == (
        GUN_PITCH_MIN_DEGREES,
        GUN_PITCH_MAX_DEGREES,
    )
    assert metadata["stop_count"] == 2


def test_v2_gun_module_fits_inside_turret_cradle_window():
    _, gun_metadata = build_gun_module()
    _, turret_metadata = build_turret_shell()

    assert gun_metadata["left_trunnion_diameter"] < turret_metadata["gun_cradle_height"]
    assert gun_metadata["left_trunnion_diameter"] < turret_metadata["gun_cradle_width"]


def test_v2_hatches_support_driver_and_commander_opening():
    hatches, metadata = build_hatches()

    assert len(hatches) == 2
    assert metadata["driver_hatch_side"] == "front-left"
    assert metadata["commander_hatch_side"] == "turret-right"
    assert metadata["driver_hatch_swing_deg"] == DRIVER_HATCH_SWING_DEGREES
    assert metadata["commander_hatch_swing_deg"] == HATCH_SWING_DEGREES
    assert metadata["retained_by_loop_hinge"] is True
    assert metadata["hinge_loop_diameter"] >= 1.6
    assert metadata["driver_clearance_from_ring"] >= 2.0


def test_v2_hatches_have_matching_host_hinge_pins():
    _, hull_metadata = build_hull()
    _, turret_metadata = build_turret_shell()
    _, hatch_metadata = build_hatches()

    assert (
        hull_metadata["driver_hinge_pin_diameter"]
        < hatch_metadata["hinge_loop_diameter"]
    )
    assert (
        turret_metadata["commander_hinge_pin_diameter"]
        < hatch_metadata["hinge_loop_diameter"]
    )
    assert hatch_metadata["openable_in_place"] is True


def test_v2_driver_hatch_is_supported_by_hull_hinge_mount():
    hull, hull_metadata = build_hull()
    hatches, _ = build_hatches()
    driver_hatch = hatches[0]

    assert (
        round(
            float(driver_hatch.bounds[0][2] - hull_metadata["driver_hinge_support_z"]),
            3,
        )
        <= 0.05
    )
    assert hull.bounds[1][2] >= hull_metadata["driver_hinge_support_z"]


def test_v2_assembly_returns_all_parts():
    meshes, metadata = assemble_tank()

    assert len(meshes) == 17
    assert metadata["wheel_count"] == 12
    assert metadata["hatch_count"] == 2
    assert metadata["has_gun_module"] is True
    assert metadata["turret_rotation_enabled"] is True
    assert metadata["gun_pitch_limits_deg"] == (
        GUN_PITCH_MIN_DEGREES,
        GUN_PITCH_MAX_DEGREES,
    )


def test_v2_subassemblies_are_single_connected_meshes():
    hull, _ = build_hull()
    turret_shell, _ = build_turret_shell()
    gun_module, _ = build_gun_module()
    wheels, _ = build_wheels()
    hatches, _ = build_hatches()

    assert len(hull.split(only_watertight=False)) == 1
    assert len(turret_shell.split(only_watertight=False)) == 1
    assert len(gun_module.split(only_watertight=False)) == 1
    assert all(len(wheel.split(only_watertight=False)) == 1 for wheel in wheels)
    assert all(len(hatch.split(only_watertight=False)) == 1 for hatch in hatches)


def test_v2_exported_mesh_contains_only_expected_print_in_place_parts():
    meshes, _ = assemble_tank()
    combined = trimesh.util.concatenate(meshes)

    assert len(combined.split(only_watertight=False)) == 17


def test_v2_export_tank_model_writes_stl(tmp_path: Path):
    output = tmp_path / OUTPUT_PATH.name

    export_tank_model(output)

    assert output.exists()
    assert output.stat().st_size > 0


def test_v2_exported_mesh_matches_spec_bounds(tmp_path: Path):
    output = tmp_path / OUTPUT_PATH.name
    export_tank_model(output)

    mesh = trimesh.load_mesh(output, force="mesh")

    assert round(mesh.extents[0], 1) == 150.0
    assert round(mesh.extents[1], 1) == 48.0
    assert round(mesh.extents[2], 1) == 33.0


def test_readme_mentions_v2_movable_features():
    readme_text = Path("README.md").read_text(encoding="utf-8")

    assert "炮塔 360° 旋转" in readme_text
    assert "炮管 -5° 到 +15° 俯仰" in readme_text
    assert "12 个负重轮可转" in readme_text
    assert "驾驶员舱盖与车长舱盖可开合" in readme_text


def test_v3_turret_has_trunnion_bearing_holes():
    """Turret front box must have bearing holes so gun trunnions can rotate."""
    turret, metadata = build_turret_shell()
    assert metadata["left_bearing_hole_radius"] >= 2.0
    assert metadata["right_bearing_hole_radius"] >= 2.0
    assert metadata["bearing_hole_clearance"] >= 0.4


def test_v3_hull_has_suspension_arms():
    """Hull must have suspension arms connecting axles to hull body."""
    _, metadata = build_hull()
    assert metadata["suspension_arm_count"] == 12
    assert metadata["has_idler_wheel"] is True
    assert metadata["has_drive_sprocket"] is True
    assert metadata["track_guide_count"] >= 6


def test_v3_minimum_detail_size_for_fdm():
    """All detail features must be >= 1.5mm in smallest dimension for FDM."""
    _, hull_metadata = build_hull()
    _, turret_metadata = build_turret_shell()
    assert hull_metadata["engine_grille_height"] >= 1.5
    assert turret_metadata["smoke_launcher_diameter"] >= 3.0
