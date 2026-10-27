# ZTZ-99A Tank v3 Improvements Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix three issues with the ZTZ-99A tank model: (1) flat hull bottom needs suspension/track detail, (2) small details need enlarging for FDM, (3) gun barrel pitch mechanism needs working trunnion bearings.

**Architecture:** Each improvement modifies `ztz99a_tank.py` functions independently. Task 1 enriches `build_hull()` with suspension arms, track texture, and idler/drive wheels. Task 2 scales up engine grilles and smoke launchers in `build_hull()` and `build_turret_shell()`. Task 3 adds boolean-subtracted trunnion bearing holes to `build_turret_shell()` so the gun module can pitch freely.

**Tech Stack:** Python 3, trimesh (with manifold boolean engine), numpy, pytest

---

### Task 1: Fix Gun Barrel Pitch Mechanism (Trunnion Bearing Holes)

**Why first:** This is the most critical functional issue — the gun can't move at all because the turret front box at line 257 is solid with no bearing holes for the trunnions.

**Files:**
- Modify: `ztz99a_tank.py:240-312` (`build_turret_shell()`)
- Modify: `ztz99a_tank.py:315-353` (`build_gun_module()`)
- Test: `tests/test_ztz99a_tank.py`

**Root cause:** The turret front box `_box([16.0, 14.0, 12.6], [39.0, 0.0, 23.5])` at line 257 is a solid block. The gun breech box `_box([14.0, 8.0, 8.0], [45.0, 0.0, 25.0])` at line 322 spans X=[38,52] which overlaps with the turret front box X=[31,47]. During FDM printing, these fuse together, preventing gun pitch.

**Fix strategy:**
1. Boolean-subtract two trunnion bearing cylinders from the turret front box, creating clearance holes
2. Add vertical clearance gap between gun breech top and turret front box interior
3. Ensure the gun trunnions (radius=1.6) fit inside the bearing holes (radius=1.6 + 0.4mm clearance = 2.0) with FDM clearance

- [ ] **Step 1: Write failing test for trunnion bearing holes**

Add to `tests/test_ztz99a_tank.py`:

```python
def test_v3_turret_has_trunnion_bearing_holes():
    """Turret front box must have bearing holes so gun trunnions can rotate."""
    turret, metadata = build_turret_shell()
    assert metadata["left_bearing_hole_radius"] >= 2.0
    assert metadata["right_bearing_hole_radius"] >= 2.0
    assert metadata["bearing_hole_clearance"] >= 0.4
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ztz99a_tank.py::test_v3_turret_has_trunnion_bearing_holes -v`
Expected: FAIL with KeyError on `left_bearing_hole_radius`

- [ ] **Step 3: Implement trunnion bearing holes in turret**

In `build_turret_shell()`, after creating the parts list, boolean-subtract bearing hole cylinders from the turret union. The bearing holes must be at the same position as the gun trunnions (X=38.0, Y=±4.6, Z=26.0) but with clearance.

Replace lines 301-312 of `ztz99a_tank.py` with:

```python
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

    # Subtract a channel between the two bearing holes for gun breech clearance
    breech_channel = _box([10.0, 9.2, 8.8], [43.0, 0.0, 25.0])

    turret = trimesh.boolean.difference(
        turret_solid,
        _union_meshes([left_bearing_hole, right_bearing_hole, breech_channel]),
        engine="manifold",
    )

    return turret, {
        "smoke_launcher_count": 10,
        "has_wedge_cheeks": True,
        "commander_side": "right",
        "rotation_peg_diameter": TURRET_RING_INNER_DIAMETER - TURRET_CLEARANCE * 2,
        "rotation_ring_diameter": TURRET_RING_INNER_DIAMETER,
        "gun_cradle_width": 16.0,
        "gun_cradle_height": 12.6,
        "commander_hinge_pin_diameter": 1.1,
        "top_z": float(turret.bounds[1][2]),
        "left_bearing_hole_radius": bearing_hole_radius,
        "right_bearing_hole_radius": bearing_hole_radius,
        "bearing_hole_clearance": 0.4,
    }
```

- [ ] **Step 4: Adjust gun breech to avoid overlap with turret walls**

In `build_gun_module()`, shrink the breech box so it fits within the subtracted channel. Replace line 322:

```python
    # Old: parts.append(_box([14.0, 8.0, 8.0], [45.0, 0.0, 25.0]))
    # New: narrower breech that fits within the turret channel
    parts.append(_box([10.0, 8.0, 8.0], [45.0, 0.0, 25.0]))
```

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest tests/test_ztz99a_tank.py::test_v3_turret_has_trunnion_bearing_holes -v`
Expected: PASS

- [ ] **Step 6: Run full test suite to check for regressions**

Run: `uv run pytest tests/test_ztz99a_tank.py -v`
Expected: All tests PASS. Some metadata tests may need adjustment for new turret shape.

- [ ] **Step 7: Commit**

```bash
git add ztz99a_tank.py tests/test_ztz99a_tank.py
git commit -m "fix: add trunnion bearing holes to turret for gun pitch mechanism"
```

---

### Task 2: Enrich Hull Bottom with Suspension and Track Detail

**Files:**
- Modify: `ztz99a_tank.py:103-189` (`build_hull()`)
- Test: `tests/test_ztz99a_tank.py`

**Problem:** The hull bottom is a flat `_box([104.0, 34.0, 9.0], [0.0, 0.0, 4.5])` and track boxes are plain `_box([94.0, TRACK_WIDTH, 7.0], ...)` rectangles. No suspension arms, no track texture, no idler/drive wheel differentiation.

**Fix strategy:**
1. Add suspension arms connecting each wheel axle to the hull body (angled trapezoidal boxes)
2. Add track surface texture as periodic raised ridges on the track boxes
3. Add larger idler wheel at rear and drive sprocket at front
4. Add return rollers (small cylinders) on top of track runs

- [ ] **Step 1: Write failing test for suspension detail**

Add to `tests/test_ztz99a_tank.py`:

```python
def test_v3_hull_has_suspension_arms():
    """Hull must have suspension arms connecting axles to hull body."""
    _, metadata = build_hull()
    assert metadata["suspension_arm_count"] == 12
    assert metadata["has_idler_wheel"] is True
    assert metadata["has_drive_sprocket"] is True
    assert metadata["track_guide_count"] >= 6
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ztz99a_tank.py::test_v3_hull_has_suspension_arms -v`
Expected: FAIL with KeyError on `suspension_arm_count`

- [ ] **Step 3: Add suspension arms to build_hull()**

After the axle/cap creation loop (around line 173), add suspension arms. Each arm is an angled box from the hull lower body to the axle position:

```python
    # Suspension arms - angled boxes from hull body down to each axle
    suspension_arms = []
    for side_centers in wheel_center_positions():
        for x_pos, y_pos, z_pos in side_centers:
            side = 1.0 if y_pos > 0 else -1.0
            # Arm from hull body (Y=±17, Z=4.5) angled down to axle (Y=±21.5, Z=5.6)
            arm = _box([3.0, 6.0, 2.0], [x_pos, side * 19.5, 4.0])
            suspension_arms.append(arm)
    parts.extend(suspension_arms)
```

- [ ] **Step 4: Add track surface texture ridges**

Add periodic raised ridges along the track boxes for texture:

```python
    # Track texture - periodic ridges along both track runs
    track_ridges = []
    for x_offset in np.arange(-44.0, 44.0, 4.0):
        for side_y in [-TRACK_CENTER_Y, TRACK_CENTER_Y]:
            ridge = _box([1.5, TRACK_WIDTH + 0.4, 1.0], [x_offset, side_y, 0.5])
            track_ridges.append(ridge)
    parts.extend(track_ridges)
```

- [ ] **Step 5: Add idler wheel and drive sprocket**

Add larger wheel representations at front and rear of each track run:

```python
    # Idler wheel (rear) and drive sprocket (front) - larger than road wheels
    for side_y in [-WHEEL_CENTER_Y, WHEEL_CENTER_Y]:
        # Drive sprocket at front (X=42)
        sprocket = _orient_along_y(
            trimesh.creation.cylinder(radius=4.0, height=4.2, sections=24)
        )
        sprocket.apply_translation([42.0, side_y, 6.0])
        parts.append(sprocket)

        # Idler wheel at rear (X=-42)
        idler = _orient_along_y(
            trimesh.creation.cylinder(radius=4.0, height=4.2, sections=24)
        )
        idler.apply_translation([-42.0, side_y, 6.0])
        parts.append(idler)
```

- [ ] **Step 6: Add return rollers on top of tracks**

```python
    # Return rollers - small cylinders on top of track runs
    track_guides = []
    for x_offset in np.linspace(-30.0, 30.0, 4):
        for side_y in [-WHEEL_CENTER_Y, WHEEL_CENTER_Y]:
            roller = _orient_along_y(
                trimesh.creation.cylinder(radius=1.8, height=3.6, sections=16)
            )
            roller.apply_translation([x_offset, side_y, 8.0])
            track_guides.append(roller)
    parts.extend(track_guides)
```

- [ ] **Step 7: Update hull metadata**

Add to the return metadata dict:

```python
    "suspension_arm_count": 12,
    "has_idler_wheel": True,
    "has_drive_sprocket": True,
    "track_guide_count": 8,
```

- [ ] **Step 8: Run tests**

Run: `uv run pytest tests/test_ztz99a_tank.py -v`
Expected: All tests PASS including new suspension test.

- [ ] **Step 9: Commit**

```bash
git add ztz99a_tank.py tests/test_ztz99a_tank.py
git commit -m "feat: add suspension arms, track texture, idler/drive wheels to hull"
```

---

### Task 3: Enlarge Small Details for FDM Printability

**Files:**
- Modify: `ztz99a_tank.py:134-138` (engine grilles in `build_hull()`)
- Modify: `ztz99a_tank.py:288-299` (smoke launchers in `build_turret_shell()`)
- Test: `tests/test_ztz99a_tank.py`

**Problem:** Engine grilles are only 0.8mm tall (line 135-137). Smoke launcher cylinders are 2mm diameter (radius=1.0, line 293) — too small for reliable FDM printing at 0.2mm layer height.

**Fix strategy:**
1. Increase engine grille height from 0.8mm to 1.6mm and width from 4.0mm to 5.0mm
2. Increase smoke launcher radius from 1.0 to 1.5mm (diameter 3.0mm)
3. Increase smoke launcher spacing to avoid merging

- [ ] **Step 1: Write failing test for minimum detail size**

Add to `tests/test_ztz99a_tank.py`:

```python
def test_v3_minimum_detail_size_for_fdm():
    """All detail features must be >= 1.5mm in smallest dimension for FDM."""
    _, hull_metadata = build_hull()
    _, turret_metadata = build_turret_shell()
    assert hull_metadata["engine_grille_height"] >= 1.5
    assert turret_metadata["smoke_launcher_diameter"] >= 3.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ztz99a_tank.py::test_v3_minimum_detail_size_for_fdm -v`
Expected: FAIL with KeyError

- [ ] **Step 3: Enlarge engine grilles**

Replace lines 134-138 in `build_hull()`:

```python
    engine_grilles = [
        _box([5.0, 18.0, 1.6], [-34.0, 0.0, 15.6]),
        _box([5.0, 18.0, 1.6], [-27.0, 0.0, 15.6]),
        _box([5.0, 18.0, 1.6], [-20.0, 0.0, 15.6]),
    ]
    parts.extend(engine_grilles)
```

Add to hull metadata: `"engine_grille_height": 1.6,`

- [ ] **Step 4: Enlarge smoke launchers**

Replace lines 288-299 in `build_turret_shell()`:

```python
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
```

Add to turret metadata: `"smoke_launcher_diameter": 3.0,`

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_ztz99a_tank.py -v`
Expected: All tests PASS. May need to adjust some existing assertions if bounds changed slightly.

- [ ] **Step 6: Commit**

```bash
git add ztz99a_tank.py tests/test_ztz99a_tank.py
git commit -m "fix: enlarge engine grilles and smoke launchers for FDM printability"
```

---

### Task 4: Visual Verification and Final Export

**Files:**
- Modify: `ztz99a_tank.py` (if any final adjustments needed)
- Test: `tests/test_ztz99a_tank.py`

- [ ] **Step 1: Run full test suite**

Run: `uv run pytest tests/test_ztz99a_tank.py -v`
Expected: All tests PASS

- [ ] **Step 2: Generate model and verify file**

Run: `uv run python ztz99a_tank.py`
Expected: `ztz99a_tank.stl` generated successfully

- [ ] **Step 3: Run overhang/floating detection**

Run: `uv run python detect_floating.py` and `uv run python detect_overhangs.py`
Expected: No critical floating geometry, reduced overhang percentage vs previous version

- [ ] **Step 4: Final commit**

```bash
git add ztz99a_tank.py tests/test_ztz99a_tank.py
git commit -m "feat: ZTZ-99A tank v3 - enriched hull, larger details, working gun pitch"
```
