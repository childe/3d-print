import trimesh


def create_sofa():
    """
    Create a simple sofa model using trimesh library
    """

    # Create the main seat cushion (base)
    seat_width = 2.0
    seat_depth = 0.8
    seat_height = 0.1
    seat = trimesh.creation.box(extents=[seat_width, seat_depth, seat_height])
    seat.apply_translation([0, 0, seat_height / 2])

    # Create the backrest
    back_width = seat_width
    back_height = 0.8
    back_thickness = 0.1
    backrest = trimesh.creation.box(extents=[back_width, back_thickness, back_height])
    backrest.apply_translation(
        [0, -seat_depth / 2 + back_thickness / 2, seat_height + back_height / 2]
    )

    # Create armrests (left and right)
    arm_width = 0.1
    arm_depth = seat_depth
    arm_height = 0.6

    # Left armrest
    left_arm = trimesh.creation.box(extents=[arm_width, arm_depth, arm_height])
    left_arm.apply_translation(
        [-seat_width / 2 + arm_width / 2, 0, seat_height + arm_height / 2]
    )

    # Right armrest
    right_arm = trimesh.creation.box(extents=[arm_width, arm_depth, arm_height])
    right_arm.apply_translation(
        [seat_width / 2 - arm_width / 2, 0, seat_height + arm_height / 2]
    )

    # Create legs (4 legs)
    leg_radius = 0.03
    leg_height = 0.4
    leg_positions = [
        [-seat_width / 2 + 0.1, -seat_depth / 2 + 0.1],
        [seat_width / 2 - 0.1, -seat_depth / 2 + 0.1],
        [-seat_width / 2 + 0.1, seat_depth / 2 - 0.1],
        [seat_width / 2 - 0.1, seat_depth / 2 - 0.1],
    ]

    legs = []
    for pos in leg_positions:
        leg = trimesh.creation.cylinder(radius=leg_radius, height=leg_height)
        leg.apply_translation([pos[0], pos[1], -leg_height / 2])
        legs.append(leg)

    # Combine all parts
    sofa_parts = [seat, backrest, left_arm, right_arm] + legs
    sofa = trimesh.util.concatenate(sofa_parts)

    # Set a nice color for the sofa
    sofa.visual.face_colors = [139, 69, 19, 255]  # Brown color

    return sofa


def main():
    # Create the sofa
    sofa = create_sofa()

    # Display some information about the model
    print(f"Sofa model created successfully!")
    print(f"Number of vertices: {len(sofa.vertices)}")
    print(f"Number of faces: {len(sofa.faces)}")
    print(f"Bounding box: {sofa.bounds}")
    print(f"Volume: {sofa.volume:.4f} cubic units")

    # Save the model as STL file for 3D printing
    # sofa.export("sofa_model.stl")
    # print("Sofa model saved as 'sofa_model.stl'")

    sofa.show()


if __name__ == "__main__":
    main()
