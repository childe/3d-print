from pathlib import Path

import numpy as np
import trimesh


TOTAL_LENGTH = 150.0
HULL_LENGTH = 104.0
BODY_WIDTH = 48.0
BODY_HEIGHT = 16.0
TURRET_TOP_HEIGHT = 33.0
WHEEL_COUNT_PER_SIDE = 6
WHEEL_DIAMETER = 9.6
WHEEL_THICKNESS = 4.0
AXLE_DIAMETER = 3.0
WHEEL_CLEARANCE = 0.3
TURRET_CLEARANCE = 0.4
TURRET_SOCKET_DIAMETER = 20.0
MAIN_GUN_LENGTH = 46.0
SOCKET_CENTER_X = 6.0
SOCKET_OUTER_DIAMETER = 24.0
SOCKET_DEPTH = 4.0
SKIRT_BOTTOM_Z = 10.0
OUTPUT_PATH = Path("ztz99a_tank.stl")


def wheel_center_positions():
    x_positions = np.linspace(-36.0, 36.0, WHEEL_COUNT_PER_SIDE)
    y_offset = BODY_WIDTH / 2 - WHEEL_THICKNESS / 2 - 1.2
    z_center = WHEEL_DIAMETER / 2 + 0.8
    left = [(float(x), -y_offset, z_center) for x in x_positions]
    right = [(float(x), y_offset, z_center) for x in x_positions]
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


def _orient_along_y(mesh):
    rotated = mesh.copy()
    rotated.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1.0, 0.0, 0.0]))
    return rotated


def build_hull():
    parts = [
        _box([HULL_LENGTH, BODY_WIDTH, 12.0], [0.0, 0.0, 6.0]),
        _box([38.0, BODY_WIDTH, 4.0], [33.0, 0.0, 14.0]),
        _box([42.0, BODY_WIDTH, 4.0], [-31.0, 0.0, 14.0]),
        _annulus(
            TURRET_SOCKET_DIAMETER / 2,
            SOCKET_OUTER_DIAMETER / 2,
            SOCKET_DEPTH,
            [SOCKET_CENTER_X, 0.0, 14.0],
        ),
        _box([22.0, 36.0, 4.0], [41.0, 0.0, 16.0]),
        _cylinder(3.0, 1.6, [34.0, 0.0, 16.8]),
        _box([20.0, 18.0, 1.2], [-30.0, 0.0, 16.6]),
        _box([94.0, 4.0, 7.0], [0.0, -20.0, 3.5]),
        _box([94.0, 4.0, 7.0], [0.0, 20.0, 3.5]),
        _box([90.0, 2.0, BODY_HEIGHT - SKIRT_BOTTOM_Z], [0.0, -18.5, 13.0]),
        _box([90.0, 2.0, BODY_HEIGHT - SKIRT_BOTTOM_Z], [0.0, 18.5, 13.0]),
    ]

    for side_centers in wheel_center_positions():
        for x_pos, y_pos, z_pos in side_centers:
            side = 1.0 if y_pos > 0 else -1.0

            axle = _orient_along_y(
                trimesh.creation.cylinder(
                    radius=AXLE_DIAMETER / 2,
                    height=2.6,
                    sections=24,
                )
            )
            axle.apply_translation([x_pos, side * 22.7, z_pos])

            cap = _orient_along_y(
                trimesh.creation.cylinder(
                    radius=2.1,
                    height=0.8,
                    sections=24,
                )
            )
            cap.apply_translation([x_pos, side * 23.6, z_pos])
            parts.extend([axle, cap])

    hull = trimesh.util.concatenate(parts)
    return hull, {
        "bounds": (float(hull.bounds[0][0]), float(hull.bounds[1][0])),
        "axle_count": WHEEL_COUNT_PER_SIDE * 2,
        "axle_diameter": AXLE_DIAMETER,
        "turret_socket_diameter": TURRET_SOCKET_DIAMETER,
        "skirt_bottom_z": SKIRT_BOTTOM_Z,
    }


def build_single_wheel():
    return trimesh.creation.annulus(
        r_min=(AXLE_DIAMETER + WHEEL_CLEARANCE * 2) / 2,
        r_max=WHEEL_DIAMETER / 2,
        height=WHEEL_THICKNESS,
        sections=48,
    )


def build_wheels():
    wheels = []
    left, right = wheel_center_positions()

    for x_pos, y_pos, z_pos in [*left, *right]:
        wheel = _orient_along_y(build_single_wheel())
        wheel.apply_translation([x_pos, y_pos, z_pos])
        wheels.append(wheel)

    return wheels, {
        "diameter": WHEEL_DIAMETER,
        "thickness": WHEEL_THICKNESS,
        "inner_hole_diameter": AXLE_DIAMETER + WHEEL_CLEARANCE * 2,
        "count": len(wheels),
    }


def build_turret():
    left_cheek = _box([18.0, 6.0, 6.0], [33.0, -6.5, 25.5])
    left_cheek.apply_transform(
        trimesh.transformations.rotation_matrix(
            np.radians(-18.0),
            [0.0, 0.0, 1.0],
            [33.0, -6.5, 25.5],
        )
    )
    right_cheek = _box([18.0, 6.0, 6.0], [33.0, 6.5, 25.5])
    right_cheek.apply_transform(
        trimesh.transformations.rotation_matrix(
            np.radians(18.0),
            [0.0, 0.0, 1.0],
            [33.0, 6.5, 25.5],
        )
    )

    gun = trimesh.creation.cylinder(radius=2.0, height=MAIN_GUN_LENGTH, sections=32)
    gun = _orient_along_y(gun)
    gun.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0.0, 0.0, 1.0]))
    gun.apply_translation([75.0, 0.0, 26.0])

    parts = [
        _box([16.0, 16.0, 5.0], [-4.0, 0.0, 24.5]),
        _box([20.0, 18.0, 5.0], [6.0, 0.0, 24.5]),
        _box([24.0, 20.0, 6.0], [18.0, 0.0, 25.0]),
        left_cheek,
        right_cheek,
        _box([16.0, 10.0, 5.0], [44.0, 0.0, 26.0]),
        _cylinder(2.8, 1.6, [14.0, 0.0, 32.2]),
        _cylinder((TURRET_SOCKET_DIAMETER - TURRET_CLEARANCE * 2) / 2, 3.2, [SOCKET_CENTER_X, 0.0, 13.6], sections=48),
        _annulus(9.4, 9.9, 0.8, [SOCKET_CENTER_X, 0.0, 12.4], sections=48),
        gun,
    ]

    turret = trimesh.util.concatenate(parts)
    return turret, {
        "gun_length": MAIN_GUN_LENGTH,
        "peg_diameter": TURRET_SOCKET_DIAMETER - TURRET_CLEARANCE * 2,
        "snap_ring_diameter": 19.8,
        "top_z": float(turret.bounds[1][2]),
    }


def assemble_tank():
    hull, hull_metadata = build_hull()
    turret, turret_metadata = build_turret()
    wheels, wheel_metadata = build_wheels()
    meshes = [hull, turret, *wheels]
    return meshes, {
        "wheel_count": wheel_metadata["count"],
        "has_turret": True,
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
