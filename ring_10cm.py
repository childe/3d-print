import trimesh
import numpy as np

# Parameters (in mm for consistency)
outer_diameter = 100  # 10 cm = 100 mm
inner_diameter = 60  # 6 cm = 60 mm
thickness = 4  # 4 mm

# Leg parameters
leg_height = 135  # 15 cm = 150 mm
leg_diameter = 8  # 8 mm
leg_tilt_angle = 15  # 15 degrees outward
num_legs = 4

# Top platform parameters
top_platform_diameter = 12  # mm, slightly larger than leg
top_platform_thickness = 3  # mm, thin horizontal disk

outer_radius = outer_diameter / 2
inner_radius = inner_diameter / 2

# Create the outer cylinder
outer_cylinder = trimesh.creation.cylinder(
    radius=outer_radius, height=thickness, sections=128
)

# Create the inner cylinder (hole)
inner_cylinder = trimesh.creation.cylinder(
    radius=inner_radius,
    height=thickness + 1,  # slightly taller to ensure clean subtraction
    sections=128,
)

# Subtract the inner cylinder to create the hollow ring
ring = trimesh.boolean.difference([outer_cylinder, inner_cylinder])

# Create 4 legs
leg_radius = leg_diameter / 2
outer_radius = outer_diameter / 2

# Create legs at 4 positions (0°, 90°, 180°, 270°)
legs = []
for i in range(num_legs):
    angle_deg = i * (360 / num_legs)  # 0, 90, 180, 270
    angle_rad = np.radians(angle_deg)

    # Create leg cylinder
    leg = trimesh.creation.cylinder(radius=leg_radius, height=leg_height, sections=32)

    # Calculate the tilt: rotate around the tangent direction
    # For outward tilt, we rotate the leg around the axis perpendicular to both up and radial directions
    tilt_rad = np.radians(leg_tilt_angle)

    # First, tilt the leg outward (rotate around y-axis by tilt angle)
    # Actually we need to tilt toward the center axis, so rotate around the tangent
    # The tangent direction at angle_rad is (-sin(angle_rad), cos(angle_rad), 0)

    # Method: Create leg pointing up, then rotate it to tilt outward
    # Rotation axis is tangent to the ring (perpendicular to radial direction)
    # Tangent vector: (-sin(angle), cos(angle), 0)

    # Rotate leg to tilt outward by leg_tilt_angle
    # Rotate around the tangent axis (perpendicular to radial direction)
    # Positive angle for upward outward tilt (bottom closer to center, top further out)
    tangent = np.array([-np.sin(angle_rad), np.cos(angle_rad), 0])
    rotation_matrix = trimesh.transformations.rotation_matrix(
        tilt_rad, tangent, [0, 0, 0]
    )
    leg.apply_transform(rotation_matrix)

    # Position the leg so its BOTTOM EDGE touches the outer edge of the ring (on top surface)
    # After rotation by +tilt_rad around tangent (upward outward tilt):
    # - Top of leg (was at z = +height/2) moves radially OUTWARD by (height/2)*sin(tilt)
    # - Bottom of leg (was at z = -height/2) moves radially INWARD by (height/2)*sin(tilt)

    # The leg's outer surface should touch the ring's outer surface at the bottom
    # Ring outer radius = outer_radius
    # Leg bottom outer edge should be at outer_radius
    # Leg center after rotation + translation should place the outer edge correctly

    tilt_offset = (leg_height / 2) * np.sin(tilt_rad)

    # With positive rotation (upward outward tilt), bottom moves inward by tilt_offset
    # We want: leg_center_r - tilt_offset + leg_radius = outer_radius
    # So: leg_center_r = outer_radius - leg_radius + tilt_offset
    leg_center_r = outer_radius - leg_radius + tilt_offset
    leg_center_x = leg_center_r * np.cos(angle_rad)
    leg_center_y = leg_center_r * np.sin(angle_rad)

    # Z position: leg bottom should extend slightly into the ring for solid connection
    # Ring top is at z = thickness/2
    # Leg extends upward (positive z direction) from there
    # After rotation, the bottom of the leg is at z = -height/2 relative to center
    # We lower the leg by leg_ring_overlap to ensure boolean union works
    leg_ring_overlap = 3  # mm, how much leg extends into the ring
    leg_center_z = thickness / 2 + leg_height / 2 - leg_ring_overlap

    translation = trimesh.transformations.translation_matrix(
        [leg_center_x, leg_center_y, leg_center_z]
    )
    leg.apply_transform(translation)

    # Create horizontal top platform at the leg's top
    # Platform is a thin cylinder, horizontal (parallel to XY plane)
    platform = trimesh.creation.cylinder(
        radius=top_platform_diameter / 2, height=top_platform_thickness, sections=32
    )

    # Position platform at the top of the leg
    # Leg top center position
    leg_top_z = leg_center_z + leg_height / 2 * np.cos(tilt_rad)
    # The leg tilts outward, so top is further out
    leg_top_r = leg_center_r + (leg_height / 2) * np.sin(tilt_rad)
    leg_top_x = leg_top_r * np.cos(angle_rad)
    leg_top_y = leg_top_r * np.sin(angle_rad)

    # Platform center is at leg top, but sink it into the leg to ensure no gap
    # Due to tilt, the leg top is a slanted surface. We sink platform by ~1mm to ensure overlap
    # Platform sits on top of the leg, with its bottom at the leg's top center
    # The leg top is slanted due to tilt. Platform extends down into the leg material.
    # Platform bottom should be at or slightly below leg_top_z to ensure overlap
    overlap = 5  # mm, platform extends this much below leg_top_z
    platform_center_z = leg_top_z + top_platform_thickness / 2 - overlap

    platform_translation = trimesh.transformations.translation_matrix(
        [leg_top_x, leg_top_y, platform_center_z]
    )
    platform.apply_transform(platform_translation)

    legs.append(leg)
    legs.append(platform)

# Combine ring and all legs using boolean union to ensure solid connection
all_parts = [ring] + legs
final_model = trimesh.boolean.union(all_parts)

# Export to STL
final_model.export("ring_10cm.stl")
print(
    f"Created ring with outer diameter {outer_diameter}mm, inner diameter {inner_diameter}mm, thickness {thickness}mm"
)
print(f"Added {num_legs} legs, height {leg_height}mm, tilt {leg_tilt_angle}° outward")
print(f"Exported to ring_10cm.stl")

# Show mesh info
print(f"\nMesh info:")
print(f"  Vertices: {len(final_model.vertices)}")
print(f"  Faces: {len(final_model.faces)}")
print(f"  Volume: {final_model.volume:.2f} mm³")
