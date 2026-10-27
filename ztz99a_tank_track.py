# Connected segmented track design - closed loop with wheel coverage
# Track links connect end-to-end forming closed ring around all wheels

def build_connected_track(parts, HULL_BOTTOM_Z):
    """Build connected segmented track forming closed loop around all wheels."""

    # Track parameters
    track_link_length = 2.8  # Length of each track link
    track_link_gap = 0.7     # Gap between links (visible separation)
    track_width = TRACK_WIDTH
    wheel_radius = WHEEL_DIAMETER / 2
    wheel_center_z = HULL_BOTTOM_Z + 2.6

    # Wheel positions
    wheel_x_positions = np.linspace(-36.0, 36.0, WHEEL_COUNT_PER_SIDE)

    # Generate track path points forming closed loop
    track_path = []

    # 1. Bottom run: left to right, ground level, between outer wheels
    bottom_y = -TRACK_CENTER_Y
    for x in np.arange(wheel_x_positions[0] - 4.0, wheel_x_positions[-1] + 4.1, track_link_length * 0.8):
        track_path.append((x, bottom_y, 0.6, 'bottom'))

    # 2. Front arc: around front drive sprocket
    front_x = wheel_x_positions[-1]
    for angle in np.linspace(-np.pi/2, np.pi/2, 12):
        x = front_x + (wheel_radius + 0.8) * np.cos(angle)
        z = wheel_center_z + (wheel_radius + 0.8) * np.sin(angle)
        track_path.append((x, bottom_y, z, 'front_arc'))

    # 3. Top run: right to left, above wheels
    for x in np.arange(wheel_x_positions[-1] + 4.0, wheel_x_positions[0] - 4.1, -track_link_length * 0.8):
        track_path.append((x, bottom_y, top_z + 0.5, 'top'))

    # 4. Rear arc: around rear idler
    rear_x = wheel_x_positions[0]
    for angle in np.linspace(np.pi/2, -np.pi/2, 12):
        x = rear_x + (wheel_radius + 0.8) * np.cos(angle)
        z = wheel_center_z + (wheel_radius + 0.8) * np.sin(angle)
        track_path.append((x, bottom_y, z, 'rear_arc'))

    # Generate track link geometry at each path point
    for i, (x, y, z, segment_type) in enumerate(track_path):
        # Skip if too close to previous
        if i > 0:
            prev_x, prev_y, prev_z, _ = track_path[i-1]
            dist = np.sqrt((x-prev_x)**2 + (z-prev_z)**2)
            if dist < track_link_length * 0.5:
                continue

        # Main track link body
        parts.append(_box([track_link_length * 0.8, track_width, 0.8],
                         [x, y, z + 0.4]))

        # Side rails
        parts.append(_box([track_link_length * 0.8, 0.5, 1.2],
                         [x, y - track_width/2 + 0.25, z + 0.6]))
        parts.append(_box([track_link_length * 0.8, 0.5, 1.2],
                         [x, y + track_width/2 - 0.25, z + 0.6]))

        # Center guide tooth
        parts.append(_box([1.0, 0.6, 0.6],
                         [x, y, z + 1.1]))

    return parts
