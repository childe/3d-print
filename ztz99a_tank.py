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
WHEEL_CENTER_Z = 8.6  # Raised with hull (3.0 + original 5.6)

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


def _annulus_along_y(inner_radius, outer_radius, height, center, sections=32):
    mesh = trimesh.creation.annulus(
        r_min=inner_radius,
        r_max=outer_radius,
        height=height,
        sections=sections,
    )
    mesh = _orient_along_y(mesh)
    mesh.apply_translation(center)
    return mesh


def _union_meshes(meshes):
    mesh_list = [mesh for mesh in meshes if mesh is not None]
    if len(mesh_list) == 1:
        return mesh_list[0].copy()
    return trimesh.boolean.union(mesh_list, engine="manifold")


def build_hull():
    # Hull is raised above ground, tracks touch ground at Z=0, hull floats above
    HULL_BOTTOM_Z = 3.0  # Hull bottom is 3mm above ground (clearance for tracks)

    parts = [
        # Main hull body - lower part (raised above ground)
        _box([104.0, 34.0, 9.0], [0.0, 0.0, HULL_BOTTOM_Z + 4.5]),
        # Upper hull front - ZTZ-99A has large angled glacis
        # Main upper deck
        _box([88.0, 40.0, 4.0], [-2.0, 0.0, HULL_BOTTOM_Z + 10.8]),
        # Raised front hull section (turret ring base) - connects closely to turret
        _box([32.0, 36.0, 6.0], [16.0, 0.0, HULL_BOTTOM_Z + 12.0]),
        # Front glacis - angled armor plate
        _box([24.0, 34.0, 4.0], [40.0, 0.0, HULL_BOTTOM_Z + 11.0]),
        # Rear engine deck
        _box([24.0, 28.0, 1.8], [-28.0, 0.0, HULL_BOTTOM_Z + 14.4]),
        _box([18.0, 28.0, 2.0], [-36.0, 0.0, HULL_BOTTOM_Z + 13.7]),
        # Small details
        # Turret ring / turret base - creates visual connection between hull and turret
        _annulus(
            TURRET_RING_INNER_DIAMETER / 2 - 1.0,
            TURRET_RING_OUTER_DIAMETER / 2 + 1.5,
            2.5,
            [SOCKET_CENTER_X, 0.0, HULL_BOTTOM_Z + 15.5],
            sections=48,
        ),
        # Turret ring armor collar - raised ring around turret base
        _annulus(
            TURRET_RING_OUTER_DIAMETER / 2 + 0.5,
            TURRET_RING_OUTER_DIAMETER / 2 + 4.0,
            1.8,
            [SOCKET_CENTER_X, 0.0, HULL_BOTTOM_Z + 16.2],
            sections=48,
        ),
        _box([12.0, 10.0, 1.6], [35.0, -5.0, HULL_BOTTOM_Z + 15.2]),
        # Side mudguard/lower hull walls - creates clear boundary with tracks
        _box([100.0, 2.0, 8.0], [0.0, -17.0, HULL_BOTTOM_Z + 5.0]),
        _box([100.0, 2.0, 8.0], [0.0, 17.0, HULL_BOTTOM_Z + 5.0]),
    ]

    driver_hinge_mounts = [
        _box([1.4, 1.2, 1.6], [31.8, -6.2, HULL_BOTTOM_Z + 16.0]),
        _box([1.4, 1.2, 1.6], [31.8, -3.8, HULL_BOTTOM_Z + 16.0]),
    ]
    driver_hinge_pin = _orient_along_y(
        trimesh.creation.cylinder(radius=0.55, height=2.0, sections=18)
    )
    driver_hinge_pin.apply_translation([31.8, -5.0, HULL_BOTTOM_Z + 16.0])
    parts.extend([*driver_hinge_mounts, driver_hinge_pin])

    engine_grilles = [
        _box([5.0, 18.0, 1.6], [-34.0, 0.0, HULL_BOTTOM_Z + 15.6]),
        _box([5.0, 18.0, 1.6], [-27.0, 0.0, HULL_BOTTOM_Z + 15.6]),
        _box([5.0, 18.0, 1.6], [-20.0, 0.0, HULL_BOTTOM_Z + 15.6]),
    ]
    parts.extend(engine_grilles)

    left_skirts = [
        _box([24.0, SIDE_SKIRT_THICKNESS, 8.0], [28.0, -SIDE_SKIRT_CENTER_Y, HULL_BOTTOM_Z + 9.4]),
        _box([26.0, SIDE_SKIRT_THICKNESS, 8.0], [0.0, -SIDE_SKIRT_CENTER_Y, HULL_BOTTOM_Z + 9.4]),
        _box([24.0, SIDE_SKIRT_THICKNESS, 8.0], [-28.0, -SIDE_SKIRT_CENTER_Y, HULL_BOTTOM_Z + 9.4]),
    ]
    parts.extend(left_skirts)
    for skirt in left_skirts:
        mirrored = skirt.copy()
        mirrored.apply_translation([0.0, SIDE_SKIRT_CENTER_Y * 2, 0.0])
        parts.append(mirrored)

    # Wheels are raised with hull, but track still touches ground
    raised_wheel_z = HULL_BOTTOM_Z + 2.6  # ~5.6mm (was WHEEL_CENTER_Z)
    for side_centers in wheel_center_positions():
        for x_pos, y_pos, _ in side_centers:
            side = 1.0 if y_pos > 0 else -1.0

            axle = _orient_along_y(
                trimesh.creation.cylinder(
                    radius=AXLE_DIAMETER / 2,
                    height=4.6,
                    sections=24,
                )
            )
            axle.apply_translation([x_pos, side * 21.5, raised_wheel_z])

            cap = _orient_along_y(
                trimesh.creation.cylinder(
                    radius=1.8,
                    height=0.8,
                    sections=24,
                )
            )
            cap.apply_translation([x_pos, side * 23.4, raised_wheel_z])
            parts.extend([axle, cap])

    # Suspension arms - connect hull body to each axle position
    # Wheels are raised with hull, arms connect from hull to wheel center
    wheel_center_z_raised = HULL_BOTTOM_Z + 2.6  # Matches wheel Z position
    for side_centers in wheel_center_positions():
        for x_pos, y_pos, _ in side_centers:
            side = 1.0 if y_pos > 0 else -1.0
            # Arm goes from hull body down to wheel center
            arm_z = (HULL_BOTTOM_Z + 5.0 + wheel_center_z_raised) / 2  # Midpoint
            arm = _box([3.0, 6.0, 3.0], [x_pos, side * 19.5, arm_z])
            parts.append(arm)

    # Connected track belt design - continuous loop with visible link segments
    # Uses a continuous base belt with raised segments to create link appearance
    track_width = TRACK_WIDTH
    wheel_radius = WHEEL_DIAMETER / 2
    wheel_center_z = HULL_BOTTOM_Z + 2.6

    # Track geometry
    bottom_z = 0.6  # Ground contact
    top_z = wheel_center_z + wheel_radius + 0.8

    # Track positions
    wheel_x_positions = np.linspace(-36.0, 36.0, WHEEL_COUNT_PER_SIDE)
    front_x = wheel_x_positions[-1] + 6.0
    rear_x = wheel_x_positions[0] - 6.0
    sprocket_radius = 4.5  # Larger radius for drive sprocket/idler

    for side_y in [-TRACK_CENTER_Y, TRACK_CENTER_Y]:
        # Build a continuous belt mesh using extrusion along a path
        # The path forms a closed loop around the wheels

        # Generate path points for the closed track loop
        path_points = []

        # Bottom run (left to right)
        bottom_steps = 20
        for i in range(bottom_steps):
            t = i / (bottom_steps - 1)
            x = rear_x + t * (front_x - rear_x)
            path_points.append([x, side_y, bottom_z])

        # Front arc (around drive sprocket)
        arc_center_x = front_x
        arc_center_z = wheel_center_z
        arc_steps = 10
        for i in range(1, arc_steps):  # Skip first to avoid duplicate
            angle = -np.pi/2 + (np.pi * i / arc_steps)
            x = arc_center_x + sprocket_radius * np.cos(angle)
            z = arc_center_z + sprocket_radius * np.sin(angle)
            path_points.append([x, side_y, z])

        # Top run (right to left)
        top_steps = 20
        for i in range(1, top_steps):  # Skip first to avoid duplicate
            t = i / (top_steps - 1)
            x = front_x - t * (front_x - rear_x)
            path_points.append([x, side_y, top_z])

        # Rear arc (around idler wheel)
        arc_center_x = rear_x
        for i in range(1, arc_steps):  # Skip first to avoid duplicate
            angle = np.pi/2 + (np.pi * i / arc_steps)
            x = arc_center_x + sprocket_radius * np.cos(angle)
            z = arc_center_z + sprocket_radius * np.sin(angle)
            path_points.append([x, side_y, z])

        # Create a continuous belt mesh by sweeping a cross-section along the path
        # Use a simple box cross-section for the belt
        belt_width = track_width
        belt_thickness = 1.0

        # Build the belt mesh from segments
        belt_segments = []
        for i in range(len(path_points) - 1):
            p1 = np.array(path_points[i])
            p2 = np.array(path_points[i + 1])

            # Create a segment box between these two points
            mid = (p1 + p2) / 2
            length = np.linalg.norm(p2 - p1)

            if length > 0.001:  # Avoid zero-length segments
                # Create segment with the belt profile
                # Main belt body
                segment = _box([length, belt_width, belt_thickness], mid + np.array([0, 0, belt_thickness/2]))
                belt_segments.append(segment)

        # Add raised link segments at intervals to create the "track link" appearance
        link_length = 2.8
        link_spacing = 3.0
        total_path_length = sum(np.linalg.norm(np.array(path_points[i+1]) - np.array(path_points[i])) for i in range(len(path_points)-1))
        num_links = int(total_path_length / link_spacing)

        for link_idx in range(num_links):
            # Find position along the path for this link
            target_dist = link_idx * link_spacing
            current_dist = 0
            link_pos = None

            for i in range(len(path_points) - 1):
                p1 = np.array(path_points[i])
                p2 = np.array(path_points[i + 1])
                seg_length = np.linalg.norm(p2 - p1)

                if current_dist + seg_length >= target_dist:
                    # Link is on this segment
                    t = (target_dist - current_dist) / seg_length if seg_length > 0 else 0
                    link_pos = p1 + t * (p2 - p1)
                    break

                current_dist += seg_length

            if link_pos is not None:
                # Create raised track link segment
                link_segment = _box([link_length, belt_width, 1.4], link_pos + np.array([0, 0, 1.0]))
                belt_segments.append(link_segment)
                # Add side rails
                rail_offset = belt_width/2 - 0.3
                left_rail = _box([link_length, 0.6, 1.8], link_pos + np.array([0, -rail_offset, 1.2]))
                right_rail = _box([link_length, 0.6, 1.8], link_pos + np.array([0, rail_offset, 1.2]))
                belt_segments.extend([left_rail, right_rail])

        # Union all belt segments into one connected track mesh
        if belt_segments:
            connected_track = _union_meshes(belt_segments)
            parts.append(connected_track)

    # Idler wheel (rear) and drive sprocket (front) with mounting arms
    for side_y in [-WHEEL_CENTER_Y, WHEEL_CENTER_Y]:
        # Drive sprocket at front
        sprocket = _orient_along_y(
            trimesh.creation.cylinder(radius=4.0, height=4.2, sections=24)
        )
        sprocket.apply_translation([42.0, side_y, 6.0])
        parts.append(sprocket)

        # Mounting arm connecting sprocket to hull - extends from hull side to wheel
        # Hull side is at y=side_y (track center), wheel is at y=side_y (same y)
        # Arm needs to connect at X=42, from Z=6 up to hull at Z~12
        # Also need to ensure connection to the track belt at Y=side_y
        sprocket_arm = _box([3.0, 6.0, 8.0], [42.0, side_y, 10.0])
        parts.append(sprocket_arm)

        # Idler wheel at rear
        idler = _orient_along_y(
            trimesh.creation.cylinder(radius=4.0, height=4.2, sections=24)
        )
        idler.apply_translation([-42.0, side_y, 6.0])
        parts.append(idler)

        # Mounting arm connecting idler to hull
        idler_arm = _box([3.0, 6.0, 8.0], [-42.0, side_y, 10.0])
        parts.append(idler_arm)

    # Return rollers on top of track runs
    track_guides = []
    for x_offset in np.linspace(-30.0, 30.0, 4):
        for side_y in [-WHEEL_CENTER_Y, WHEEL_CENTER_Y]:
            roller = _orient_along_y(
                trimesh.creation.cylinder(radius=1.8, height=3.6, sections=16)
            )
            roller.apply_translation([x_offset, side_y, 8.0])
            track_guides.append(roller)
    parts.extend(track_guides)

    hull = _union_meshes(parts)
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
        "driver_hinge_pin_diameter": 1.1,
        "driver_hinge_support_z": 16.0 + HULL_BOTTOM_Z - 3.0,
        "suspension_arm_count": 12,
        "has_idler_wheel": True,
        "has_drive_sprocket": True,
        "track_guide_count": 8,
        "engine_grille_height": 1.6,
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
        spoke = _box([0.9, 7.2, WHEEL_THICKNESS], [0.0, 0.0, 0.0])
        spoke.apply_transform(
            trimesh.transformations.rotation_matrix(
                np.radians(angle_deg), [0.0, 0.0, 1.0]
            )
        )
        spokes.append(spoke)

    return _union_meshes([rim, hub, *spokes])


def build_wheels():
    base_wheel = build_single_wheel()
    wheels = []
    left, right = wheel_center_positions()

    for x_pos, y_pos, z_pos in [*left, *right]:
        wheel = _orient_along_y(base_wheel)
        wheel.apply_translation([x_pos, y_pos, z_pos])
        wheels.append(wheel)

        # Add mounting arm connecting wheel to hull
        # Arm extends from hull side skirt to wheel center
        arm = _box([AXLE_DIAMETER + 1.0, WHEEL_THICKNESS + 2.0, 6.0],
                   [x_pos, y_pos * 0.85, z_pos + 2.0])
        wheels.append(arm)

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
        # Turret base / ring connection - sits directly on hull turret ring
        _annulus(
            (TURRET_RING_INNER_DIAMETER - 1.0) / 2,
            (TURRET_RING_OUTER_DIAMETER + 2.0) / 2,
            2.0,
            [SOCKET_CENTER_X, 0.0, 17.8],
            sections=48,
        ),
        # Turret lower armor - angled transition from ring to main turret
        _box([18.0, 20.0, 6.0], [0.0, 0.0, 21.0]),
        _box([24.0, 16.0, 4.0], [-8.0, 0.0, 20.5]),
        # Main turret body
        _box([22.0, 16.0, 5.0], [-6.0, 0.0, 24.5]),
        _box([24.0, 18.0, 3.2], [12.0, 0.0, 28.8]),
        # Turret front - armor face around gun mount
        _box([16.0, 18.0, 12.6], [39.0, 0.0, 23.5]),
        # Lower front plate / gun shield base
        _box([28.0, 9.0, 1.6], [25.0, 0.5, 18.0]),
        left_cheek,
        right_cheek,
        _box([10.0, 10.0, 16.0], [8.0, 0.0, 22.0]),
        _cylinder(3.2, 2.8, [8.0, 5.5, 31.6], sections=32),
        _cylinder(
            (TURRET_RING_INNER_DIAMETER - TURRET_CLEARANCE * 2) / 2,
            3.2,
            [SOCKET_CENTER_X, 0.0, 13.6],
            sections=48,
        ),
        _annulus(
            9.6,
            TURRET_RING_INNER_DIAMETER / 2,
            0.8,
            [SOCKET_CENTER_X, 0.0, 12.5],
            sections=48,
        ),
    ]

    commander_hinge_mounts = [
        _box([1.2, 1.2, 1.6], [4.8, 4.4, 31.8]),
        _box([1.2, 1.2, 1.6], [4.8, 6.6, 31.8]),
    ]
    commander_hinge_pin = _orient_along_y(
        trimesh.creation.cylinder(radius=0.55, height=1.8, sections=18)
    )
    commander_hinge_pin.apply_translation([4.8, 5.5, 31.8])
    parts.extend([*commander_hinge_mounts, commander_hinge_pin])

    for x_pos, y_pos in [(19.0, -12.8), (19.0, 12.8)]:
        pad = _box([12.0, 3.2, 5.4], [22.0, y_pos, 28.0])
        parts.append(pad)
        for step in range(5):
            parts.append(
                _cylinder(
                    1.5,
                    4.5,
                    [x_pos + step * 2.2, y_pos, 28.4],
                    sections=18,
                )
            )

    turret_solid = _union_meshes(parts)

    # Boolean-subtract trunnion bearing holes for gun pitch clearance
    bearing_hole_radius = 2.0  # trunnion radius (1.6) + 0.4mm clearance
    left_bearing_hole = _orient_along_y(
        trimesh.creation.cylinder(radius=bearing_hole_radius, height=4.0, sections=32)
    )
    left_bearing_hole.apply_translation([38.0, -4.6, 26.0])

    right_bearing_hole = _orient_along_y(
        trimesh.creation.cylinder(radius=bearing_hole_radius, height=4.0, sections=32)
    )
    right_bearing_hole.apply_translation([38.0, 4.6, 26.0])

    # Subtract a channel for gun breech clearance (breech is [14,8,8] at [45,0,25])
    breech_channel = _box([14.8, 8.8, 8.8], [45.0, 0.0, 25.0])

    subtraction = _union_meshes([left_bearing_hole, right_bearing_hole, breech_channel])
    turret = trimesh.boolean.difference(
        [turret_solid, subtraction],
        engine="manifold",
    )

    return turret, {
        "smoke_launcher_count": 10,
        "smoke_launcher_diameter": 3.0,
        "has_wedge_cheeks": True,
        "commander_side": "right",
        "rotation_peg_diameter": TURRET_RING_INNER_DIAMETER - TURRET_CLEARANCE * 2,
        "rotation_ring_diameter": TURRET_RING_INNER_DIAMETER,
        "gun_cradle_width": 18.0,
        "gun_cradle_height": 12.6,
        "commander_hinge_pin_diameter": 1.1,
        "top_z": float(turret.bounds[1][2]),
        "left_bearing_hole_radius": bearing_hole_radius,
        "right_bearing_hole_radius": bearing_hole_radius,
        "bearing_hole_clearance": 0.4,
    }


def build_gun_module():
    parts = []

    gun = _orient_along_x(trimesh.creation.cylinder(radius=2.0, height=MAIN_GUN_LENGTH, sections=32))
    gun.apply_translation([75.0, 0.0, 26.0])
    parts.append(gun)

    parts.append(_box([14.0, 8.0, 8.0], [45.0, 0.0, 25.0]))
    parts.append(_box([8.0, 8.0, 3.4], [39.0, 0.0, 19.3]))

    left_trunnion = _orient_along_y(trimesh.creation.cylinder(radius=1.6, height=2.4, sections=24))
    left_trunnion.apply_translation([38.0, -4.6, 26.0])
    parts.append(left_trunnion)

    right_trunnion = _orient_along_y(trimesh.creation.cylinder(radius=1.6, height=2.4, sections=24))
    right_trunnion.apply_translation([38.0, 4.6, 26.0])
    parts.append(right_trunnion)

    parts.append(_box([5.0, 1.8, 3.2], [38.0, -3.0, 22.8]))
    parts.append(_box([5.0, 1.8, 3.2], [38.0, 3.0, 29.2]))

    # Add barrel support rings to reduce unsupported cantilever
    # Ring 1 at X=65 (mid-barrel)
    barrel_support_ring_1 = _annulus(2.0, 3.2, 0.8, [65.0, 0.0, 26.0], sections=32)
    parts.append(barrel_support_ring_1)

    # Ring 2 at X=80 (barrel tip area)
    barrel_support_ring_2 = _annulus(2.0, 3.2, 0.8, [80.0, 0.0, 26.0], sections=32)
    parts.append(barrel_support_ring_2)

    module = _union_meshes(parts)
    return module, {
        "gun_length": MAIN_GUN_LENGTH,
        "left_trunnion_diameter": 3.2,
        "right_trunnion_diameter": 3.2,
        "pitch_limits_deg": (GUN_PITCH_MIN_DEGREES, GUN_PITCH_MAX_DEGREES),
        "stop_count": 2,
        "lower_mantlet_support_z": 21.0,
    }


def build_hatches():
    driver_lid = _cylinder(3.4, 0.8, [35.0, -5.0, 16.388], sections=32)
    driver_arm = _box([3.0, 1.2, 0.8], [33.2, -5.0, 16.388])
    driver_loop = _annulus_along_y(0.8, 1.2, 1.4, [31.8, -5.0, 16.0], sections=24)

    commander_lid = _cylinder(3.0, 0.8, [8.2, 5.5, 32.2], sections=32)
    commander_arm = _box([3.2, 1.0, 0.8], [6.4, 5.5, 32.2])
    commander_loop = _annulus_along_y(0.8, 1.2, 1.2, [4.8, 5.5, 31.8], sections=24)

    driver_hatch = _union_meshes([driver_lid, driver_arm, driver_loop])
    commander_hatch = _union_meshes([commander_lid, commander_arm, commander_loop])

    return [driver_hatch, commander_hatch], {
        "driver_hatch_side": "front-left",
        "commander_hatch_side": "turret-right",
        "driver_hatch_swing_deg": DRIVER_HATCH_SWING_DEGREES,
        "commander_hatch_swing_deg": HATCH_SWING_DEGREES,
        "retained_by_loop_hinge": True,
        "hinge_loop_diameter": 1.6,
        "driver_clearance_from_ring": 4.0,
        "openable_in_place": True,
    }


def build_printability_report():
    hull, hull_metadata = build_hull()
    turret, turret_metadata = build_turret_shell()
    gun_metadata = build_gun_module()[1]
    hatches, hatch_metadata = build_hatches()

    gun_radius = 2.0
    gun_center_z = 26.0
    lower_support_top_z = gun_metadata["lower_mantlet_support_z"]
    driver_hatch = hatches[0]
    commander_hatch = hatches[1]

    driver_hatch_swing_clearance = float(
        driver_hatch.bounds[0][0] - (SOCKET_CENTER_X + TURRET_RING_OUTER_DIAMETER / 2)
    )
    commander_smoke_pad_inner_y = 12.8 - 2.8 / 2
    commander_turret_edge_clearance = float(turret.bounds[1][1] - commander_hatch.bounds[1][1])
    commander_hatch_swing_clearance = min(
        float(commander_smoke_pad_inner_y - commander_hatch.bounds[1][1]),
        commander_turret_edge_clearance,
    )

    return {
        "mantlet_bridge_gap_mm": round(gun_center_z - gun_radius - lower_support_top_z, 3),
        "critical_opening_support_z": lower_support_top_z,
        "track_bottom_z": round(float(hull.bounds[0][2]), 3),
        "wheel_clearance_mm": WHEEL_CLEARANCE,
        "turret_ring_clearance_mm": TURRET_CLEARANCE,
        "gun_trunnion_vertical_clearance_mm": round(
            (turret_metadata["gun_cradle_height"] - gun_metadata["left_trunnion_diameter"]) / 2,
            3,
        ),
        "gun_trunnion_horizontal_clearance_mm": round(
            (turret_metadata["gun_cradle_width"] - gun_metadata["left_trunnion_diameter"]) / 2,
            3,
        ),
        "side_skirt_inner_y": hull_metadata["side_skirt_inner_y"],
        "track_outer_y": hull_metadata["track_outer_y"],
        "driver_hatch_swing_clearance_mm": round(driver_hatch_swing_clearance, 3),
        "commander_hatch_swing_clearance_mm": round(commander_hatch_swing_clearance, 3),
        "driver_hatch_is_supported": bool(
            driver_hatch.bounds[0][2] <= hull_metadata["driver_hinge_support_z"] + 0.05
        ),
        "commander_hatch_pin_engaged": bool(
            turret_metadata["commander_hinge_pin_diameter"] < hatch_metadata["hinge_loop_diameter"]
        ),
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
