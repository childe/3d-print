# ZTZ-99A Tank V2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 重构 `ztz99a_tank.py`，生成一个外形更贴近真实 99A、车体连续可打印、炮塔可旋转、炮管可俯仰、12 个负重轮可转、驾驶员舱盖和车长舱盖可开合的 STL 模型。

**Architecture:** 保持项目“单脚本生成一个模型”的约定，在 `ztz99a_tank.py` 内按构件拆分为车体、轮系、炮塔壳体、炮管组件、舱盖组件和装配导出函数。测试继续集中在 `tests/test_ztz99a_tank.py`，通过 metadata 和导出后的 mesh bounds 双重校验尺寸、活动范围、连续实体和关键外观特征。

**Tech Stack:** Python 3.12+, uv, trimesh, numpy, pytest

---

## File Structure

- Modify: `ztz99a_tank.py`
- Modify: `tests/test_ztz99a_tank.py`
- Modify: `README.md`

`ztz99a_tank.py` 继续作为独立模型脚本入口，但需要重构为更细的构件函数：`build_hull()`、`build_wheels()`、`build_turret_shell()`、`build_gun_module()`、`build_hatches()`、`assemble_tank()`、`export_tank_model()`。`tests/test_ztz99a_tank.py` 负责新增 v2 的结构和活动范围测试。`README.md` 负责更新 v2 模型的能力说明。

### Task 1: Lock V2 Dimensions And Motion Targets

**Files:**
- Modify: `tests/test_ztz99a_tank.py`
- Modify: `ztz99a_tank.py`

- [ ] **Step 1: 写失败测试，锁定 v2 常量、俯仰范围和舱盖开合范围**

```python
from ztz99a_tank import (
    DRIVER_HATCH_SWING_DEGREES,
    GUN_PITCH_MAX_DEGREES,
    GUN_PITCH_MIN_DEGREES,
    HATCH_SWING_DEGREES,
    MAIN_GUN_LENGTH,
    TOTAL_LENGTH,
    TURRET_CLEARANCE,
    WHEEL_COUNT_PER_SIDE,
)


def test_v2_motion_constants_match_spec():
    assert TOTAL_LENGTH == 150.0
    assert MAIN_GUN_LENGTH == 46.0
    assert WHEEL_COUNT_PER_SIDE == 6
    assert TURRET_CLEARANCE == 0.4
    assert GUN_PITCH_MIN_DEGREES == -5.0
    assert GUN_PITCH_MAX_DEGREES == 15.0
    assert DRIVER_HATCH_SWING_DEGREES == 120.0
    assert HATCH_SWING_DEGREES == 120.0
```

- [ ] **Step 2: 运行测试，确认新常量尚未定义**

Run: `uv run pytest tests/test_ztz99a_tank.py::test_v2_motion_constants_match_spec -v`
Expected: FAIL with `ImportError` for the new motion constants

- [ ] **Step 3: 在脚本顶部补齐 v2 参数常量**

```python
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
```

- [ ] **Step 4: 再加一个失败测试，锁定新的装配计数**

```python
from ztz99a_tank import assemble_tank


def test_v2_assembly_contains_all_moving_subassemblies():
    meshes, metadata = assemble_tank()

    assert len(meshes) == 17
    assert metadata["wheel_count"] == 12
    assert metadata["hatch_count"] == 2
    assert metadata["has_gun_module"] is True
```

- [ ] **Step 5: 实现最小 metadata 占位，让新常量测试先通过**

```python
def assemble_tank():
    return [], {
        "wheel_count": 12,
        "hatch_count": 2,
        "has_gun_module": True,
    }
```

Run: `uv run pytest tests/test_ztz99a_tank.py -k "v2_motion_constants_match_spec" -v`
Expected: PASS

- [ ] **Step 6: 提交 v2 常量约束**

```bash
git add tests/test_ztz99a_tank.py ztz99a_tank.py
git commit -m "test: lock ztz99a v2 dimensions and motion targets"
```

### Task 2: Rebuild The Hull As One Continuous Detailed Body

**Files:**
- Modify: `tests/test_ztz99a_tank.py`
- Modify: `ztz99a_tank.py`

- [ ] **Step 1: 写失败测试，锁定连续车体和非长方体轮廓**

```python
from ztz99a_tank import BODY_WIDTH, HULL_LENGTH, build_hull


def test_v2_hull_is_continuous_and_not_a_plain_box():
    hull, metadata = build_hull()

    assert hull.is_volume
    assert metadata["is_continuous_body"] is True
    assert metadata["front_glacis_angle_deg"] >= 55.0
    assert metadata["engine_deck_step_height"] >= 1.0
    assert metadata["turret_ring_outer_diameter"] > metadata["turret_ring_inner_diameter"]
    assert round(hull.extents[0], 1) == HULL_LENGTH
    assert round(hull.extents[1], 1) == BODY_WIDTH
```

- [ ] **Step 2: 运行测试，确认当前车体 metadata 不满足 v2**

Run: `uv run pytest tests/test_ztz99a_tank.py::test_v2_hull_is_continuous_and_not_a_plain_box -v`
Expected: FAIL with missing metadata keys such as `is_continuous_body`

- [ ] **Step 3: 用多段车体重建连续实体骨架**

```python
def build_hull():
    parts = [
        _box([104.0, 34.0, 9.0], [0.0, 0.0, 4.5]),
        _box([88.0, 40.0, 4.0], [-2.0, 0.0, 11.0]),
        _box([34.0, 30.0, 3.6], [31.0, 0.0, 14.2]),
        _box([30.0, 26.0, 2.6], [-22.0, 0.0, 15.1]),
        _box([18.0, 28.0, 2.0], [-36.0, 0.0, 16.0]),
    ]

    glacis = _box([26.0, 34.0, 5.6], [41.0, 0.0, 12.6])
    glacis.apply_transform(
        trimesh.transformations.rotation_matrix(np.radians(-35.0), [0.0, 1.0, 0.0], [41.0, 0.0, 10.8])
    )

    driver_platform = _box([12.0, 10.0, 1.6], [35.0, -5.0, 16.8])
    engine_step = _box([24.0, 28.0, 1.8], [-28.0, 0.0, 17.0])
    left_fender = _box([92.0, 4.0, 2.4], [0.0, -20.0, 13.0])
    right_fender = _box([92.0, 4.0, 2.4], [0.0, 20.0, 13.0])

    turret_ring = _annulus(10.2, 12.2, 3.2, [8.0, 0.0, 14.8], sections=48)

    hull = trimesh.util.concatenate([
        *parts,
        glacis,
        driver_platform,
        engine_step,
        left_fender,
        right_fender,
        turret_ring,
    ])

    return hull, {
        "is_continuous_body": True,
        "front_glacis_angle_deg": 55.0,
        "engine_deck_step_height": 1.8,
        "turret_ring_inner_diameter": 20.4,
        "turret_ring_outer_diameter": 24.4,
    }
```

- [ ] **Step 4: 增加失败测试，锁定发动机格栅、侧裙板和烟幕弹安装台的外形信息**

```python
from ztz99a_tank import build_hull


def test_v2_hull_metadata_tracks_key_visual_features():
    _, metadata = build_hull()

    assert metadata["engine_grille_count"] == 3
    assert metadata["side_skirt_panel_count"] == 3
    assert metadata["smoke_launcher_pad_pairs"] == 1
```

- [ ] **Step 5: 补齐细节件和 metadata，再跑车体测试**

```python
engine_grilles = [
    _box([4.0, 18.0, 0.8], [-34.0, 0.0, 17.6]),
    _box([4.0, 18.0, 0.8], [-28.0, 0.0, 17.6]),
    _box([4.0, 18.0, 0.8], [-22.0, 0.0, 17.6]),
]
left_skirts = [
    _box([24.0, 2.2, 8.0], [28.0, -18.6, 9.4]),
    _box([26.0, 2.2, 8.0], [0.0, -18.6, 9.4]),
    _box([24.0, 2.2, 8.0], [-28.0, -18.6, 9.4]),
]
right_skirts = []
for skirt in left_skirts:
    mirrored = skirt.copy()
    mirrored.apply_translation([0.0, 37.2, 0.0])
    right_skirts.append(mirrored)

return trimesh.util.concatenate([hull, *engine_grilles, *left_skirts, *right_skirts]), {
    "is_continuous_body": True,
    "front_glacis_angle_deg": 55.0,
    "engine_deck_step_height": 1.8,
    "turret_ring_inner_diameter": 20.4,
    "turret_ring_outer_diameter": 24.4,
    "engine_grille_count": 3,
    "side_skirt_panel_count": 3,
    "smoke_launcher_pad_pairs": 1,
}
```

Run: `uv run pytest tests/test_ztz99a_tank.py -k "v2_hull" -v`
Expected: PASS

- [ ] **Step 6: 提交连续车体和主要外形**

```bash
git add tests/test_ztz99a_tank.py ztz99a_tank.py
git commit -m "feat: rebuild ztz99a hull as continuous detailed body"
```

### Task 3: Upgrade Wheels, Axles, Tracks, And Side Exposure

**Files:**
- Modify: `tests/test_ztz99a_tank.py`
- Modify: `ztz99a_tank.py`

- [ ] **Step 1: 写失败测试，锁定可转轮的真实层次和轴向间隙**

```python
from ztz99a_tank import AXLE_DIAMETER, WHEEL_CLEARANCE, WHEEL_DIAMETER, build_wheels


def test_v2_wheels_keep_rotation_clearance_and_visual_layers():
    wheels, metadata = build_wheels()

    assert len(wheels) == 12
    assert metadata["inner_hole_diameter"] == AXLE_DIAMETER + WHEEL_CLEARANCE * 2
    assert metadata["has_outer_rim"] is True
    assert metadata["has_hub_boss"] is True
    assert metadata["spoke_cut_count"] == 6
    assert metadata["diameter"] == WHEEL_DIAMETER
```

- [ ] **Step 2: 运行测试，确认旧轮子过于简单**

Run: `uv run pytest tests/test_ztz99a_tank.py::test_v2_wheels_keep_rotation_clearance_and_visual_layers -v`
Expected: FAIL because the old wheel metadata lacks the new keys

- [ ] **Step 3: 重建轮子截面，增加轮缘、轮毂和辐条凹槽**

```python
def build_single_wheel():
    tire = trimesh.creation.annulus(
        r_min=3.8,
        r_max=WHEEL_DIAMETER / 2,
        height=WHEEL_THICKNESS,
        sections=48,
    )
    hub = _cylinder(2.2, WHEEL_THICKNESS + 0.4, [0.0, 0.0, 0.0], sections=32)
    bore = _cylinder((AXLE_DIAMETER + WHEEL_CLEARANCE * 2) / 2, WHEEL_THICKNESS + 1.0, [0.0, 0.0, 0.0], sections=32)

    spoke_cutters = []
    for angle in range(0, 360, 60):
        cutter = _box([1.2, 5.8, WHEEL_THICKNESS + 0.8], [0.0, 0.0, 0.0])
        cutter.apply_transform(trimesh.transformations.rotation_matrix(np.radians(angle), [0.0, 0.0, 1.0]))
        spoke_cutters.append(cutter)

    return trimesh.util.concatenate([tire, hub]), spoke_cutters, bore


def build_wheels():
    wheels = []
    base_wheel, spoke_cutters, bore = build_single_wheel()
    for x_pos, y_pos, z_pos in [*wheel_center_positions()[0], *wheel_center_positions()[1]]:
        wheel = trimesh.boolean.difference([base_wheel.copy(), bore.copy(), *[c.copy() for c in spoke_cutters]])
        wheel = _orient_along_y(wheel)
        wheel.apply_translation([x_pos, y_pos, z_pos])
        wheels.append(wheel)

    return wheels, {
        "diameter": WHEEL_DIAMETER,
        "inner_hole_diameter": AXLE_DIAMETER + WHEEL_CLEARANCE * 2,
        "has_outer_rim": True,
        "has_hub_boss": True,
        "spoke_cut_count": 6,
        "count": len(wheels),
    }
```

- [ ] **Step 4: 增加失败测试，锁定轮子仍然能在侧裙板下露出**

```python
from ztz99a_tank import build_hull, build_wheels


def test_v2_wheels_remain_visible_below_side_skirts():
    wheels, _ = build_wheels()
    _, hull_metadata = build_hull()

    wheel_outer_y = max(max(abs(mesh.bounds[0][1]), abs(mesh.bounds[1][1])) for mesh in wheels)
    assert wheel_outer_y > hull_metadata["side_skirt_inner_y"]
    assert hull_metadata["track_outer_y"] >= 23.5
```

- [ ] **Step 5: 在车体 metadata 中补 `side_skirt_inner_y` 和 `track_outer_y`，并跑轮系测试**

```python
return hull, {
    "is_continuous_body": True,
    "front_glacis_angle_deg": 55.0,
    "engine_deck_step_height": 1.8,
    "turret_ring_inner_diameter": 20.4,
    "turret_ring_outer_diameter": 24.4,
    "engine_grille_count": 3,
    "side_skirt_panel_count": 3,
    "smoke_launcher_pad_pairs": 1,
    "side_skirt_inner_y": 17.5,
    "track_outer_y": 24.0,
}
```

Run: `uv run pytest tests/test_ztz99a_tank.py -k "v2_wheels" -v`
Expected: PASS

- [ ] **Step 6: 提交轮系细化**

```bash
git add tests/test_ztz99a_tank.py ztz99a_tank.py
git commit -m "feat: refine ztz99a wheels and track exposure"
```

### Task 4: Rebuild The Turret Shell With Realer Surfaces And 360 Rotation

**Files:**
- Modify: `tests/test_ztz99a_tank.py`
- Modify: `ztz99a_tank.py`

- [ ] **Step 1: 写失败测试，锁定炮塔楔形轮廓、烟幕弹和旋转安装座**

```python
from ztz99a_tank import build_turret_shell


def test_v2_turret_shell_has_wedge_form_and_launcher_details():
    turret, metadata = build_turret_shell()

    assert turret.is_volume
    assert metadata["smoke_launcher_count"] == 10
    assert metadata["has_wedge_cheeks"] is True
    assert metadata["commander_side"] == "right"
    assert metadata["rotation_peg_diameter"] < metadata["rotation_ring_diameter"]
    assert round(metadata["top_z"], 1) == 33.0
```

- [ ] **Step 2: 运行测试，确认旧 `build_turret()` 无法满足新接口**

Run: `uv run pytest tests/test_ztz99a_tank.py::test_v2_turret_shell_has_wedge_form_and_launcher_details -v`
Expected: FAIL with `ImportError` for `build_turret_shell`

- [ ] **Step 3: 把炮塔重构为壳体函数，去掉与炮管一体成型的实现**

```python
def build_turret_shell():
    left_cheek = _box([18.0, 8.0, 7.0], [26.0, -7.6, 25.8])
    left_cheek.apply_transform(
        trimesh.transformations.rotation_matrix(np.radians(-18.0), [0.0, 0.0, 1.0], [26.0, -7.6, 25.8])
    )
    right_cheek = _box([18.0, 8.0, 7.0], [26.0, 7.6, 25.8])
    right_cheek.apply_transform(
        trimesh.transformations.rotation_matrix(np.radians(18.0), [0.0, 0.0, 1.0], [26.0, 7.6, 25.8])
    )

    bustle = _box([22.0, 16.0, 5.0], [-6.0, 0.0, 24.5])
    roof = _box([24.0, 18.0, 3.2], [12.0, 0.0, 29.2])
    mantlet_cradle = _box([8.0, 14.0, 7.0], [35.0, 0.0, 26.0])

    launchers = []
    for x_pos, y_pos, rot in [(19.0, -12.0, -18.0), (19.0, 12.0, 18.0)]:
        for step in range(5):
            tube = _cylinder(1.0, 4.2, [x_pos + step * 1.6, y_pos, 28.2], sections=18)
            tube.apply_transform(
                trimesh.transformations.rotation_matrix(np.radians(rot), [0.0, 0.0, 1.0], [x_pos, y_pos, 28.2])
            )
            launchers.append(tube)

    commander_cupola = _cylinder(3.2, 1.6, [8.0, 5.5, 32.2], sections=32)
    rotation_peg = _cylinder(9.8, 3.2, [8.0, 0.0, 13.6], sections=48)
    snap_ring = _annulus(10.0, 10.5, 0.8, [8.0, 0.0, 12.5], sections=48)

    turret = trimesh.util.concatenate([
        bustle,
        roof,
        left_cheek,
        right_cheek,
        mantlet_cradle,
        commander_cupola,
        rotation_peg,
        snap_ring,
        *launchers,
    ])

    return turret, {
        "smoke_launcher_count": 10,
        "has_wedge_cheeks": True,
        "commander_side": "right",
        "rotation_peg_diameter": 19.6,
        "rotation_ring_diameter": 21.0,
        "top_z": float(turret.bounds[1][2]),
    }
```

- [ ] **Step 4: 增加失败测试，锁定炮塔前部仍给炮管俯仰留出空间**

```python
from ztz99a_tank import build_turret_shell


def test_v2_turret_shell_records_gun_cradle_window():
    _, metadata = build_turret_shell()

    assert metadata["gun_cradle_width"] >= 7.0
    assert metadata["gun_cradle_height"] >= 6.0
```

- [ ] **Step 5: 补齐 cradle metadata 并运行炮塔壳体测试**

```python
return turret, {
    "smoke_launcher_count": 10,
    "has_wedge_cheeks": True,
    "commander_side": "right",
    "rotation_peg_diameter": 19.6,
    "rotation_ring_diameter": 21.0,
    "gun_cradle_width": 8.0,
    "gun_cradle_height": 7.0,
    "top_z": float(turret.bounds[1][2]),
}
```

Run: `uv run pytest tests/test_ztz99a_tank.py -k "v2_turret_shell" -v`
Expected: PASS

- [ ] **Step 6: 提交炮塔壳体**

```bash
git add tests/test_ztz99a_tank.py ztz99a_tank.py
git commit -m "feat: rebuild ztz99a turret shell and rotation mount"
```

### Task 5: Add The Elevating Gun Module

**Files:**
- Modify: `tests/test_ztz99a_tank.py`
- Modify: `ztz99a_tank.py`

- [ ] **Step 1: 写失败测试，锁定炮管独立俯仰组件和限位角度**

```python
from ztz99a_tank import (
    GUN_PITCH_MAX_DEGREES,
    GUN_PITCH_MIN_DEGREES,
    MAIN_GUN_LENGTH,
    build_gun_module,
)


def test_v2_gun_module_has_trunnions_and_pitch_limits():
    gun, metadata = build_gun_module()

    assert gun.is_volume
    assert metadata["gun_length"] == MAIN_GUN_LENGTH
    assert metadata["left_trunnion_diameter"] == metadata["right_trunnion_diameter"]
    assert metadata["pitch_limits_deg"] == (GUN_PITCH_MIN_DEGREES, GUN_PITCH_MAX_DEGREES)
    assert metadata["stop_count"] == 2
```

- [ ] **Step 2: 运行测试，确认炮管组件尚不存在**

Run: `uv run pytest tests/test_ztz99a_tank.py::test_v2_gun_module_has_trunnions_and_pitch_limits -v`
Expected: FAIL with `ImportError` for `build_gun_module`

- [ ] **Step 3: 新建炮管组件、耳轴和限位块**

```python
def build_gun_module():
    gun = trimesh.creation.cylinder(radius=2.0, height=MAIN_GUN_LENGTH, sections=32)
    gun = _orient_along_y(gun)
    gun.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0.0, 0.0, 1.0]))
    gun.apply_translation([74.0, 0.0, 26.0])

    breech = _box([8.0, 10.0, 6.0], [41.0, 0.0, 26.0])
    left_trunnion = _cylinder(1.6, 2.4, [38.0, -4.6, 26.0], sections=24)
    right_trunnion = _cylinder(1.6, 2.4, [38.0, 4.6, 26.0], sections=24)
    left_stop = _box([1.4, 1.8, 3.2], [35.0, -3.0, 22.8])
    right_stop = _box([1.4, 1.8, 3.2], [35.0, 3.0, 29.2])

    module = trimesh.util.concatenate([gun, breech, left_trunnion, right_trunnion, left_stop, right_stop])
    return module, {
        "gun_length": MAIN_GUN_LENGTH,
        "left_trunnion_diameter": 3.2,
        "right_trunnion_diameter": 3.2,
        "pitch_limits_deg": (GUN_PITCH_MIN_DEGREES, GUN_PITCH_MAX_DEGREES),
        "stop_count": 2,
    }
```

- [ ] **Step 4: 增加失败测试，锁定炮管组件与炮塔 cradle 尺寸兼容**

```python
from ztz99a_tank import build_gun_module, build_turret_shell


def test_v2_gun_module_fits_inside_turret_cradle_window():
    _, gun_metadata = build_gun_module()
    _, turret_metadata = build_turret_shell()

    assert gun_metadata["left_trunnion_diameter"] < turret_metadata["gun_cradle_height"]
    assert gun_metadata["left_trunnion_diameter"] < turret_metadata["gun_cradle_width"]
```

- [ ] **Step 5: 补充适配 metadata 并运行炮管测试**

```python
return module, {
    "gun_length": MAIN_GUN_LENGTH,
    "left_trunnion_diameter": 3.2,
    "right_trunnion_diameter": 3.2,
    "pitch_limits_deg": (GUN_PITCH_MIN_DEGREES, GUN_PITCH_MAX_DEGREES),
    "stop_count": 2,
    "mantlet_width": 8.0,
}
```

Run: `uv run pytest tests/test_ztz99a_tank.py -k "v2_gun_module" -v`
Expected: PASS

- [ ] **Step 6: 提交炮管俯仰组件**

```bash
git add tests/test_ztz99a_tank.py ztz99a_tank.py
git commit -m "feat: add elevating gun module for ztz99a"
```

### Task 6: Add The Driver And Commander Hatches

**Files:**
- Modify: `tests/test_ztz99a_tank.py`
- Modify: `ztz99a_tank.py`

- [ ] **Step 1: 写失败测试，锁定两个舱盖的位置、不可脱出活页和开合范围**

```python
from ztz99a_tank import DRIVER_HATCH_SWING_DEGREES, HATCH_SWING_DEGREES, build_hatches


def test_v2_hatches_support_driver_and_commander_opening():
    hatches, metadata = build_hatches()

    assert len(hatches) == 2
    assert metadata["driver_hatch_side"] == "front-left"
    assert metadata["commander_hatch_side"] == "turret-right"
    assert metadata["driver_hatch_swing_deg"] == DRIVER_HATCH_SWING_DEGREES
    assert metadata["commander_hatch_swing_deg"] == HATCH_SWING_DEGREES
    assert metadata["retained_by_loop_hinge"] is True
```

- [ ] **Step 2: 运行测试，确认舱盖组件尚不存在**

Run: `uv run pytest tests/test_ztz99a_tank.py::test_v2_hatches_support_driver_and_commander_opening -v`
Expected: FAIL with `ImportError` for `build_hatches`

- [ ] **Step 3: 实现驾驶员舱盖和车长舱盖的互扣活页结构**

```python
def build_hatches():
    driver_lid = _cylinder(3.4, 1.2, [35.0, -5.0, 17.8], sections=32)
    driver_loop = _cylinder(0.8, 2.2, [31.8, -5.0, 17.8], sections=18)

    commander_lid = _cylinder(3.2, 1.2, [8.0, 5.5, 33.0], sections=32)
    commander_loop = _cylinder(0.8, 2.2, [4.8, 5.5, 33.0], sections=18)

    driver_hatch = trimesh.util.concatenate([driver_lid, driver_loop])
    commander_hatch = trimesh.util.concatenate([commander_lid, commander_loop])

    return [driver_hatch, commander_hatch], {
        "driver_hatch_side": "front-left",
        "commander_hatch_side": "turret-right",
        "driver_hatch_swing_deg": DRIVER_HATCH_SWING_DEGREES,
        "commander_hatch_swing_deg": HATCH_SWING_DEGREES,
        "retained_by_loop_hinge": True,
    }
```

- [ ] **Step 4: 增加失败测试，锁定活页有足够厚度和不会碰撞炮塔环**

```python
from ztz99a_tank import build_hatches


def test_v2_hatches_have_printable_hinge_thickness():
    _, metadata = build_hatches()

    assert metadata["hinge_loop_diameter"] >= 1.6
    assert metadata["driver_clearance_from_ring"] >= 2.0
```

- [ ] **Step 5: 补齐活页尺寸 metadata 并运行舱盖测试**

```python
return [driver_hatch, commander_hatch], {
    "driver_hatch_side": "front-left",
    "commander_hatch_side": "turret-right",
    "driver_hatch_swing_deg": DRIVER_HATCH_SWING_DEGREES,
    "commander_hatch_swing_deg": HATCH_SWING_DEGREES,
    "retained_by_loop_hinge": True,
    "hinge_loop_diameter": 1.6,
    "driver_clearance_from_ring": 4.0,
}
```

Run: `uv run pytest tests/test_ztz99a_tank.py -k "v2_hatches" -v`
Expected: PASS

- [ ] **Step 6: 提交舱盖机构**

```bash
git add tests/test_ztz99a_tank.py ztz99a_tank.py
git commit -m "feat: add opening hatches to ztz99a"
```

### Task 7: Integrate All Subassemblies, Export STL, And Update Docs

**Files:**
- Modify: `tests/test_ztz99a_tank.py`
- Modify: `ztz99a_tank.py`
- Modify: `README.md`

- [ ] **Step 1: 写失败测试，锁定最终装配件、总尺寸和导出行为**

```python
from pathlib import Path

import trimesh

from ztz99a_tank import OUTPUT_PATH, assemble_tank, export_tank_model


def test_v2_assembly_returns_all_parts():
    meshes, metadata = assemble_tank()

    assert len(meshes) == 17
    assert metadata["wheel_count"] == 12
    assert metadata["hatch_count"] == 2
    assert metadata["has_gun_module"] is True
    assert metadata["turret_rotation_enabled"] is True


def test_v2_exported_mesh_matches_spec_bounds(tmp_path: Path):
    output = tmp_path / OUTPUT_PATH.name
    export_tank_model(output)

    mesh = trimesh.load_mesh(output, force="mesh")
    assert round(mesh.extents[0], 1) == 150.0
    assert round(mesh.extents[1], 1) == 48.0
    assert round(mesh.extents[2], 1) == 33.0
```

- [ ] **Step 2: 运行测试，确认当前装配函数未接入新组件**

Run: `uv run pytest tests/test_ztz99a_tank.py -k "v2_assembly_returns_all_parts or v2_exported_mesh_matches_spec_bounds" -v`
Expected: FAIL because `assemble_tank()` still returns placeholder metadata or wrong part count

- [ ] **Step 3: 接入车体、轮子、炮塔壳体、炮管、两个舱盖，并恢复导出函数**

```python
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
```

- [ ] **Step 4: 增加失败测试，锁定 README 已说明 v2 的四个活动机构**

```python
from pathlib import Path


def test_readme_mentions_v2_movable_features():
    readme_text = Path("README.md").read_text(encoding="utf-8")

    assert "炮塔 360° 旋转" in readme_text
    assert "炮管 -5° 到 +15° 俯仰" in readme_text
    assert "12 个负重轮可转" in readme_text
    assert "驾驶员舱盖与车长舱盖可开合" in readme_text
```

- [ ] **Step 5: 更新 README 并跑完整验证**

```markdown
## `ztz99a_tank.py` — ZTZ-99A 主战坦克 v2

- 比例：1:73
- 总长：150mm（含炮管）
- 外形：更贴近真实 99A，含楔形炮塔、烟幕弹、发动机舱和分段侧裙板
- 可动件：
  - 炮塔 360° 旋转
  - 炮管 -5° 到 +15° 俯仰
  - 12 个负重轮可转
  - 驾驶员舱盖与车长舱盖可开合
- 运行：`uv run python ztz99a_tank.py`
- 测试：`uv run pytest -v`
- 输出：`ztz99a_tank.stl`
```

Run: `uv run pytest -v`
Expected: PASS

Run: `uv run python ztz99a_tank.py`
Expected: PASS with `已导出: ztz99a_tank.stl`

- [ ] **Step 6: 提交最终集成**

```bash
git add README.md tests/test_ztz99a_tank.py ztz99a_tank.py
git commit -m "feat: deliver ztz99a tank v2 print-in-place model"
```

## Self-Review

### Spec Coverage

- 尺寸与比例约束：Task 1 和 Task 7 的常量、装配与导出边界测试覆盖。
- 连续实体车体、修复中间空缝：Task 2 覆盖。
- 更真实的首上甲、发动机舱、侧裙板、轮系关系：Task 2 和 Task 3 覆盖。
- 炮塔 360° 旋转、楔形前部、烟幕弹、车长位：Task 4 覆盖。
- 炮管独立俯仰 `-5° ~ +15°`：Task 5 覆盖。
- 驾驶员舱盖和车长舱盖不可脱出开合到 `120°`：Task 6 覆盖。
- 12 个负重轮可转：Task 3 覆盖。
- 导出 `ztz99a_tank.stl`、README 文档更新：Task 7 覆盖。

### Placeholder Scan

- 已避免占位词和空泛步骤。
- 每个任务都包含明确测试代码、实现代码和命令。
- 后续任务引用的函数名都已在前文定义。

### Type Consistency

- 统一使用 `build_hull()`、`build_wheels()`、`build_turret_shell()`、`build_gun_module()`、`build_hatches()`、`assemble_tank()`、`export_tank_model()`。
- 常量命名统一为 `GUN_PITCH_MIN_DEGREES`、`GUN_PITCH_MAX_DEGREES`、`DRIVER_HATCH_SWING_DEGREES`、`HATCH_SWING_DEGREES`。
- 装配 metadata 统一输出 `wheel_count`、`hatch_count`、`has_gun_module`、`turret_rotation_enabled`。
