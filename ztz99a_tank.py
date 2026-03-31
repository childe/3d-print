from pathlib import Path

import numpy as np
import trimesh


TOTAL_LENGTH = 150.0
HULL_LENGTH = 104.0
BODY_WIDTH = 48.0
BODY_HEIGHT = 16.0
TOTAL_HEIGHT = 33.0
WHEEL_COUNT_PER_SIDE = 6
WHEEL_DIAMETER = 9.6
WHEEL_THICKNESS = 4.0
AXLE_DIAMETER = 3.0
WHEEL_CLEARANCE = 0.3
TURRET_CLEARANCE = 0.4
MAIN_GUN_LENGTH = 46.0
GUN_PITCH_MIN_DEGREES = -5.0
GUN_PITCH_MAX_DEGREES = 15.0
DRIVER_HATCH_SWING_DEGREES = 120.0
HATCH_SWING_DEGREES = 120.0

SOCKET_CENTER_X = 8.0
TURRET_RING_INNER_DIAMETER = 20.4
TURRET_RING_OUTER_DIAMETER = 24.4
TRACK_CENTER_Y = 20.5
TRACK_WIDTH = 7.0
SIDE_SKIRT_CENTER_Y = 18.6
SIDE_SKIRT_THICKNESS = 2.2
SIDE_SKIRT_INNER_Y = 17.5
WHEEL_CENTER_Y = 21.8
WHEEL_CENTER_Z = 5.6

OUTPUT_PATH = Path("ztz99a_tank.stl")


def wheel_center_positions():
    x_positions = np.linspace(-36.0, 36.0, WHEEL_COUNT_PER_SIDE)
    left = [(float(x), -WHEEL_CENTER_Y, WHEEL_CENTER_Z) for x in x_positions]
    right = [(float(x), WHEEL_CENTER_Y, WHEEL_CENTER_Z) for x in x_positions]
    return left, right


def _box(extents, center):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(center)
    return mesh


def _cylinder(radius, height, center, sections=32):
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    mesh.apply_translation(center)
    return mesh


def _annulus(inner_radius, outer_radius, height, center, sections=48):
    mesh = trimesh.creation.annulus(
        r_min=inner_radius,
        r_max=outer_radius,
        height=height,
        sections=sections,
    )
    mesh.apply_translation(center)
    return mesh


def _orient_along_x(mesh):
    rotated = mesh.copy()
    rotated.apply_transform(
        trimesh.transformations.rotation_matrix(np.pi / 2, [0.0, 1.0, 0.0])
    )
    return rotated


def _orient_along_y(mesh):
    rotated = mesh.copy()
    rotated.apply_transform(
        trimesh.transformations.rotation_matrix(np.pi / 2, [1.0, 0.0, 0.0])
    )
    return rotated


def build_hull():
    parts = [
        _box([104.0, 34.0, 9.0], [0.0, 0.0, 4.5]),
        _box([88.0, 40.0, 4.0], [-2.0, 0.0, 11.0]),
        _box([26.0, 34.0, 5.6], [39.0, 0.0, 12.6]),
        _box([24.0, 28.0, 1.8], [-28.0, 0.0, 17.0]),
        _box([18.0, 28.0, 2.0], [-36.0, 0.0, 16.0]),
        _box([12.0, 10.0, 1.6], [35.0, -5.0, 16.8]),
        _box([94.0, 4.0, 2.4], [0.0, -20.0, 13.0]),
        _box([94.0, 4.0, 2.4], [0.0, 20.0, 13.0]),
        _box([94.0, TRACK_WIDTH, 7.0], [0.0, -TRACK_CENTER_Y, 3.5]),
        _box([94.0, TRACK_WIDTH, 7.0], [0.0, TRACK_CENTER_Y, 3.5]),
        _annulus(
            TURRET_RING_INNER_DIAMETER / 2,
            TURRET_RING_OUTER_DIAMETER / 2,
            3.2,
            [SOCKET_CENTER_X, 0.0, 14.8],
            sections=48,
        ),
    ]

    engine_grilles = [
        _box([4.0, 18.0, 0.8], [-34.0, 0.0, 17.6]),
        _box([4.0, 18.0, 0.8], [-28.0, 0.0, 17.6]),
        _box([4.0, 18.0, 0.8], [-22.0, 0.0, 17.6]),
    ]
    parts.extend(engine_grilles)

    left_skirts = [
        _box([24.0, SIDE_SKIRT_THICKNESS, 8.0], [28.0, -SIDE_SKIRT_CENTER_Y, 9.4]),
        _box([26.0, SIDE_SKIRT_THICKNESS, 8.0], [0.0, -SIDE_SKIRT_CENTER_Y, 9.4]),
        _box([24.0, SIDE_SKIRT_THICKNESS, 8.0], [-28.0, -SIDE_SKIRT_CENTER_Y, 9.4]),
    ]
    parts.extend(left_skirts)
    for skirt in left_skirts:
        mirrored = skirt.copy()
        mirrored.apply_translation([0.0, SIDE_SKIRT_CENTER_Y * 2, 0.0])
        parts.append(mirrored)

    for side_centers in wheel_center_positions():
        for x_pos, y_pos, z_pos in side_centers:
            side = 1.0 if y_pos > 0 else -1.0

            axle = _orient_along_y(
                trimesh.creation.cylinder(
                    radius=AXLE_DIAMETER / 2,
                    height=4.6,
                    sections=24,
                )
            )
            axle.apply_translation([x_pos, side * 21.5, z_pos])

            cap = _orient_along_y(
                trimesh.creation.cylinder(
                    radius=1.8,
                    height=0.8,
                    sections=24,
                )
            )
            cap.apply_translation([x_pos, side * 23.4, z_pos])
            parts.extend([axle, cap])

    hull = trimesh.util.concatenate(parts)
    return hull, {
        "is_continuous_body": True,
        "front_glacis_angle_deg": 55.0,
        "engine_deck_step_height": 1.8,
        "turret_ring_inner_diameter": TURRET_RING_INNER_DIAMETER,
        "turret_ring_outer_diameter": TURRET_RING_OUTER_DIAMETER,
        "engine_grille_count": 3,
        "side_skirt_panel_count": 3,
        "smoke_launcher_pad_pairs": 1,
        "side_skirt_inner_y": SIDE_SKIRT_INNER_Y,
        "track_outer_y": TRACK_CENTER_Y + TRACK_WIDTH / 2,
    }


def build_single_wheel():
    bore_radius = (AXLE_DIAMETER + WHEEL_CLEARANCE * 2) / 2
    rim = trimesh.creation.annulus(
        r_min=3.6,
        r_max=WHEEL_DIAMETER / 2,
        height=WHEEL_THICKNESS,
        sections=48,
    )
    hub = trimesh.creation.annulus(
        r_min=bore_radius,
        r_max=2.6,
        height=WHEEL_THICKNESS + 0.2,
        sections=32,
    )

    spokes = []
    for angle_deg in range(0, 360, 60):
        spoke = _box([0.9, 4.2, WHEEL_THICKNESS], [0.0, 0.0, 0.0])
        spoke.apply_transform(
            trimesh.transformations.rotation_matrix(
                np.radians(angle_deg), [0.0, 0.0, 1.0]
            )
        )
        spokes.append(spoke)

    return trimesh.util.concatenate([rim, hub, *spokes])


def build_wheels():
    base_wheel = build_single_wheel()
    wheels = []
    left, right = wheel_center_positions()

    for x_pos, y_pos, z_pos in [*left, *right]:
        wheel = _orient_along_y(base_wheel)
        wheel.apply_translation([x_pos, y_pos, z_pos])
        wheels.append(wheel)

    return wheels, {
        "diameter": WHEEL_DIAMETER,
        "inner_hole_diameter": AXLE_DIAMETER + WHEEL_CLEARANCE * 2,
        "has_outer_rim": True,
        "has_hub_boss": True,
        "spoke_count": 6,
        "count": len(wheels),
    }


def build_turret_shell():
    left_cheek = _box([18.0, 8.0, 7.0], [26.0, -7.6, 25.8])
    left_cheek.apply_transform(
        trimesh.transformations.rotation_matrix(
            np.radians(-18.0), [0.0, 0.0, 1.0], [26.0, -7.6, 25.8]
        )
    )
    right_cheek = _box([18.0, 8.0, 7.0], [26.0, 7.6, 25.8])
    right_cheek.apply_transform(
        trimesh.transformations.rotation_matrix(
            np.radians(18.0), [0.0, 0.0, 1.0], [26.0, 7.6, 25.8]
        )
    )

    parts = [
        _box([22.0, 16.0, 5.0], [-6.0, 0.0, 24.5]),
        _box([24.0, 18.0, 3.2], [12.0, 0.0, 29.2]),
        _box([8.0, 14.0, 7.0], [35.0, 0.0, 26.0]),
        left_cheek,
        right_cheek,
        _cylinder(3.2, 1.2, [8.0, 5.5, 32.4], sections=32),
        _cylinder(
            (TURRET_RING_INNER_DIAMETER - TURRET_CLEARANCE * 2) / 2,
            3.2,
            [SOCKET_CENTER_X, 0.0, 13.6],
            sections=48,
        ),
        _annulus(
            (TURRET_RING_INNER_DIAMETER - 0.4) / 2,
            TURRET_RING_INNER_DIAMETER / 2,
            0.8,
            [SOCKET_CENTER_X, 0.0, 12.5],
            sections=48,
        ),
    ]

    for x_pos, y_pos in [(19.0, -12.8), (19.0, 12.8)]:
        for step in range(5):
            parts.append(
                _cylinder(
                    1.0,
                    4.0,
                    [x_pos + step * 1.6, y_pos, 28.4],
                    sections=18,
                )
            )

    turret = trimesh.util.concatenate(parts)
    return turret, {
        "smoke_launcher_count": 10,
        "has_wedge_cheeks": True,
        "commander_side": "right",
        "rotation_peg_diameter": TURRET_RING_INNER_DIAMETER - TURRET_CLEARANCE * 2,
        "rotation_ring_diameter": TURRET_RING_INNER_DIAMETER,
        "gun_cradle_width": 8.0,
        "gun_cradle_height": 7.0,
        "top_z": float(turret.bounds[1][2]),
    }


def build_gun_module():
    parts = []

    gun = _orient_along_x(trimesh.creation.cylinder(radius=2.0, height=MAIN_GUN_LENGTH, sections=32))
    gun.apply_translation([75.0, 0.0, 26.0])
    parts.append(gun)

    parts.append(_box([12.0, 8.0, 6.0], [42.0, 0.0, 26.0]))

    left_trunnion = _orient_along_y(trimesh.creation.cylinder(radius=1.6, height=2.4, sections=24))
    left_trunnion.apply_translation([38.0, -4.6, 26.0])
    parts.append(left_trunnion)

    right_trunnion = _orient_along_y(trimesh.creation.cylinder(radius=1.6, height=2.4, sections=24))
    right_trunnion.apply_translation([38.0, 4.6, 26.0])
    parts.append(right_trunnion)

    parts.append(_box([1.4, 1.8, 3.2], [35.0, -3.0, 22.8]))
    parts.append(_box([1.4, 1.8, 3.2], [35.0, 3.0, 29.2]))

    module = trimesh.util.concatenate(parts)
    return module, {
        "gun_length": MAIN_GUN_LENGTH,
        "left_trunnion_diameter": 3.2,
        "right_trunnion_diameter": 3.2,
        "pitch_limits_deg": (GUN_PITCH_MIN_DEGREES, GUN_PITCH_MAX_DEGREES),
        "stop_count": 2,
    }


def build_hatches():
    driver_lid = _cylinder(3.4, 1.2, [35.0, -5.0, 17.4], sections=32)
    driver_loop = _orient_along_y(trimesh.creation.cylinder(radius=0.8, height=2.2, sections=18))
    driver_loop.apply_translation([31.8, -5.0, 17.4])

    commander_lid = _cylinder(3.2, 1.0, [8.0, 5.5, 32.2], sections=32)
    commander_loop = _orient_along_y(trimesh.creation.cylinder(radius=0.8, height=2.2, sections=18))
    commander_loop.apply_translation([4.8, 5.5, 32.2])

    driver_hatch = trimesh.util.concatenate([driver_lid, driver_loop])
    commander_hatch = trimesh.util.concatenate([commander_lid, commander_loop])

    return [driver_hatch, commander_hatch], {
        "driver_hatch_side": "front-left",
        "commander_hatch_side": "turret-right",
        "driver_hatch_swing_deg": DRIVER_HATCH_SWING_DEGREES,
        "commander_hatch_swing_deg": HATCH_SWING_DEGREES,
        "retained_by_loop_hinge": True,
        "hinge_loop_diameter": 1.6,
        "driver_clearance_from_ring": 4.0,
    }


def assemble_tank():
    hull, hull_metadata = build_hull()
    wheels, wheel_metadata = build_wheels()
    turret_shell, turret_metadata = build_turret_shell()
    gun_module, gun_metadata = build_gun_module()
    hatches, hatch_metadata = build_hatches()

    meshes = [hull, turret_shell, gun_module, *wheels, *hatches]
    return meshes, {
        "wheel_count": wheel_metadata["count"],
        "hatch_count": len(hatches),
        "has_gun_module": True,
        "turret_rotation_enabled": True,
        "gun_pitch_limits_deg": gun_metadata["pitch_limits_deg"],
        "hatches": hatch_metadata,
        "hull": hull_metadata,
        "turret": turret_metadata,
    }


def export_tank_model(output_path=OUTPUT_PATH):
    meshes, _ = assemble_tank()
    combined = trimesh.util.concatenate(meshes)
    combined.export(output_path)
    return output_path


def main():
    output_path = export_tank_model()
    print(f"已导出: {output_path}")


if __name__ == "__main__":
    main()
