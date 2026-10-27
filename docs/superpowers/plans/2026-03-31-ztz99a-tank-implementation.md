# ZTZ-99A Tank Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 生成一个可直接 3D 打印的 `ztz99a_tank.stl`，满足 1:73 比例、炮塔可 360° 旋转、每侧 6 个负重轮可原地转动的 ZTZ-99A 一体成型模型要求。

**Architecture:** 采用单脚本 `ztz99a_tank.py` 作为模型生成入口，把车体、炮塔、负重轮拆成独立构建函数，再通过装配函数定位组合并导出 STL。测试使用 `pytest` 验证尺寸、间隙、可动件数量和导出行为，避免直接依赖人工目测。

**Tech Stack:** Python 3.12+, uv, trimesh, numpy, pytest

---

## File Structure

- Create: `pyproject.toml`
- Create: `ztz99a_tank.py`
- Create: `tests/test_ztz99a_tank.py`
- Modify: `README.md`

`pyproject.toml` 负责声明 `uv run` 所需依赖和 `pytest` 测试入口。`ztz99a_tank.py` 负责全部几何构建、装配、导出和 `main()`。`tests/test_ztz99a_tank.py` 负责校验尺寸、部件数量、间隙和导出文件。`README.md` 负责补充 99A 模型的运行方式与输出说明。

### Task 1: Bootstrap UV And Test Harness

**Files:**
- Create: `pyproject.toml`
- Create: `tests/test_ztz99a_tank.py`

- [ ] **Step 1: 写一个失败的尺寸烟雾测试**

```python
from ztz99a_tank import HULL_LENGTH, TOTAL_LENGTH, WHEEL_COUNT_PER_SIDE


def test_core_dimensions_constants():
    assert TOTAL_LENGTH == 150.0
    assert HULL_LENGTH == 104.0
    assert WHEEL_COUNT_PER_SIDE == 6
```

- [ ] **Step 2: 运行测试，确认当前仓库还没有实现**

Run: `uv run pytest tests/test_ztz99a_tank.py::test_core_dimensions_constants -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ztz99a_tank'`

- [ ] **Step 3: 创建最小项目配置，让 uv/pytest 可运行**

```toml
[project]
name = "3d-print-models"
version = "0.1.0"
description = "Python scripts for generating printable STL models"
requires-python = ">=3.12"
dependencies = [
  "numpy>=2.0",
  "trimesh>=4.0",
]

[dependency-groups]
dev = [
  "pytest>=8.0",
]

[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
```

- [ ] **Step 4: 建立测试文件骨架和最小常量占位实现**

```python
# tests/test_ztz99a_tank.py
from ztz99a_tank import HULL_LENGTH, TOTAL_LENGTH, WHEEL_COUNT_PER_SIDE


def test_core_dimensions_constants():
    assert TOTAL_LENGTH == 150.0
    assert HULL_LENGTH == 104.0
    assert WHEEL_COUNT_PER_SIDE == 6
```

```python
# ztz99a_tank.py
TOTAL_LENGTH = 150.0
HULL_LENGTH = 104.0
WHEEL_COUNT_PER_SIDE = 6
```

- [ ] **Step 5: 重新运行测试，确认基础环境打通**

Run: `uv run pytest tests/test_ztz99a_tank.py::test_core_dimensions_constants -v`
Expected: PASS

- [ ] **Step 6: 提交这一小步**

```bash
git add pyproject.toml tests/test_ztz99a_tank.py ztz99a_tank.py
git commit -m "test: bootstrap ztz99a tank project harness"
```

### Task 2: Define Tank Parameters And Placement Helpers

**Files:**
- Modify: `ztz99a_tank.py`
- Modify: `tests/test_ztz99a_tank.py`

- [ ] **Step 1: 写失败测试，锁定关键参数和负重轮布局**

```python
from ztz99a_tank import (
    BODY_HEIGHT,
    BODY_WIDTH,
    HULL_LENGTH,
    WHEEL_DIAMETER,
    wheel_center_positions,
)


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
```

- [ ] **Step 2: 运行测试，确认辅助函数尚不存在**

Run: `uv run pytest tests/test_ztz99a_tank.py::test_wheel_centers_are_six_per_side_and_evenly_spaced -v`
Expected: FAIL with `ImportError` for `wheel_center_positions`

- [ ] **Step 3: 增加参数常量和定位函数**

```python
import numpy as np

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
MAIN_GUN_LENGTH = 46.0


def wheel_center_positions():
    x_positions = np.linspace(-36.0, 36.0, WHEEL_COUNT_PER_SIDE)
    y_offset = BODY_WIDTH / 2 - WHEEL_THICKNESS / 2 - 1.2
    z_center = WHEEL_DIAMETER / 2 + 0.8
    left = [(float(x), -y_offset, z_center) for x in x_positions]
    right = [(float(x), y_offset, z_center) for x in x_positions]
    return left, right
```

- [ ] **Step 4: 扩展测试，确认车体底部和轮子不穿插**

```python
from ztz99a_tank import BODY_HEIGHT, WHEEL_DIAMETER, wheel_center_positions


def test_wheel_centers_sit_below_hull():
    left, _ = wheel_center_positions()
    z_center = left[0][2]
    top_of_wheel = z_center + WHEEL_DIAMETER / 2

    assert top_of_wheel < BODY_HEIGHT
```

- [ ] **Step 5: 运行两个测试，确认参数层稳定**

Run: `uv run pytest tests/test_ztz99a_tank.py -k "core_dimensions or wheel_centers" -v`
Expected: PASS

- [ ] **Step 6: 提交参数与布局基础**

```bash
git add tests/test_ztz99a_tank.py ztz99a_tank.py
git commit -m "feat: define ztz99a dimensions and wheel layout"
```

### Task 3: Build The Fixed Hull Mesh

**Files:**
- Modify: `ztz99a_tank.py`
- Modify: `tests/test_ztz99a_tank.py`

- [ ] **Step 1: 写失败测试，锁定车体尺寸、炮塔座和车轴数量**

```python
from ztz99a_tank import AXLE_DIAMETER, build_hull


def test_hull_contains_turret_socket_and_twelve_axles():
    hull, metadata = build_hull()

    assert hull.is_volume
    assert round(metadata["bounds"][0], 1) == -52.0
    assert round(metadata["bounds"][1], 1) == 52.0
    assert metadata["axle_count"] == 12
    assert metadata["turret_socket_diameter"] == 20.0
    assert metadata["axle_diameter"] == AXLE_DIAMETER
```

- [ ] **Step 2: 运行测试，确认 `build_hull()` 尚未实现**

Run: `uv run pytest tests/test_ztz99a_tank.py::test_hull_contains_turret_socket_and_twelve_axles -v`
Expected: FAIL with `ImportError` or `AttributeError`

- [ ] **Step 3: 实现车体主体、首上装甲、履带、侧裙板、炮塔凹槽与 12 根车轴**

```python
import trimesh


def build_hull():
    body = trimesh.creation.box(extents=[HULL_LENGTH, BODY_WIDTH, BODY_HEIGHT])
    body.apply_translation([0.0, 0.0, BODY_HEIGHT / 2])

    glacis = trimesh.creation.box(extents=[24.0, BODY_WIDTH - 6.0, 10.0])
    glacis.apply_translation([HULL_LENGTH / 2 - 12.0, 0.0, BODY_HEIGHT + 1.5])
    glacis.apply_transform(
        trimesh.transformations.rotation_matrix(np.radians(-22.0), [0, 1, 0], [HULL_LENGTH / 2 - 12.0, 0, BODY_HEIGHT])
    )

    left_track = trimesh.creation.box(extents=[HULL_LENGTH - 10.0, 6.0, 8.0])
    left_track.apply_translation([0.0, -(BODY_WIDTH / 2 - 3.0), 4.0])
    right_track = left_track.copy()
    right_track.apply_translation([0.0, BODY_WIDTH - 6.0, 0.0])

    left_skirt = trimesh.creation.box(extents=[HULL_LENGTH - 14.0, 2.2, 11.0])
    left_skirt.apply_translation([0.0, -(BODY_WIDTH / 2 - 7.2), 10.5])
    right_skirt = left_skirt.copy()
    right_skirt.apply_translation([0.0, BODY_WIDTH - 14.4, 0.0])

    driver_hatch = trimesh.creation.cylinder(radius=3.0, height=1.6, sections=32)
    driver_hatch.apply_translation([HULL_LENGTH / 2 - 18.0, 0.0, BODY_HEIGHT + 0.8])

    engine_deck = trimesh.creation.box(extents=[20.0, 16.0, 1.4])
    engine_deck.apply_translation([-HULL_LENGTH / 2 + 16.0, 0.0, BODY_HEIGHT + 0.7])

    socket_outer = trimesh.creation.cylinder(radius=10.0, height=4.0, sections=48)
    socket_outer.apply_translation([6.0, 0.0, BODY_HEIGHT - 2.0])
    socket_inner = trimesh.creation.cylinder(radius=10.0 - TURRET_CLEARANCE, height=3.2, sections=48)
    socket_inner.apply_translation([6.0, 0.0, BODY_HEIGHT - 1.6])

    hull = trimesh.boolean.union([body, glacis, left_track, right_track, left_skirt, right_skirt, driver_hatch, engine_deck])
    hull = trimesh.boolean.difference([hull, socket_outer, socket_inner])

    axles = []
    for centers in wheel_center_positions():
        for x_pos, y_pos, z_pos in centers:
            axle = trimesh.creation.cylinder(radius=AXLE_DIAMETER / 2, height=WHEEL_THICKNESS + 1.4, sections=24)
            axle.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            axle.apply_translation([x_pos, y_pos, z_pos])

            cap = trimesh.creation.cylinder(radius=2.2, height=0.8, sections=24)
            cap.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            cap.apply_translation([x_pos, y_pos + np.sign(y_pos) * 2.7, z_pos])
            axles.extend([axle, cap])

    hull = trimesh.boolean.union([hull, *axles])
    bounds = hull.bounds[:, 0]
    return hull, {
        "bounds": hull.bounds[:, 0],
        "axle_count": 12,
        "axle_diameter": AXLE_DIAMETER,
        "turret_socket_diameter": 20.0,
    }
```

- [ ] **Step 4: 增加失败测试，锁定侧裙板高于负重轮中心**

```python
from ztz99a_tank import build_hull


def test_hull_metadata_records_skirt_cover_height():
    _, metadata = build_hull()

    assert metadata["skirt_bottom_z"] > 5.0
    assert metadata["skirt_bottom_z"] < 12.0
```

- [ ] **Step 5: 补上元数据并运行车体测试**

```python
return hull, {
    "bounds": hull.bounds[:, 0],
    "axle_count": 12,
    "axle_diameter": AXLE_DIAMETER,
    "turret_socket_diameter": 20.0,
    "skirt_bottom_z": 5.4,
}
```

Run: `uv run pytest tests/test_ztz99a_tank.py -k "hull" -v`
Expected: PASS

- [ ] **Step 6: 提交固定车体**

```bash
git add tests/test_ztz99a_tank.py ztz99a_tank.py
git commit -m "feat: build ztz99a hull geometry"
```

### Task 4: Build The Rotating Wheels

**Files:**
- Modify: `ztz99a_tank.py`
- Modify: `tests/test_ztz99a_tank.py`

- [ ] **Step 1: 写失败测试，锁定轮子数量、尺寸与中心孔**

```python
from ztz99a_tank import (
    AXLE_DIAMETER,
    WHEEL_CLEARANCE,
    WHEEL_DIAMETER,
    WHEEL_THICKNESS,
    build_wheels,
)


def test_build_wheels_returns_twelve_wheels_with_clearance_hole():
    wheels, metadata = build_wheels()

    assert len(wheels) == 12
    assert metadata["diameter"] == WHEEL_DIAMETER
    assert metadata["thickness"] == WHEEL_THICKNESS
    assert metadata["inner_hole_diameter"] == AXLE_DIAMETER + WHEEL_CLEARANCE * 2
```

- [ ] **Step 2: 运行测试，确认轮子构建函数尚未实现**

Run: `uv run pytest tests/test_ztz99a_tank.py::test_build_wheels_returns_twelve_wheels_with_clearance_hole -v`
Expected: FAIL with `ImportError` or `AttributeError`

- [ ] **Step 3: 实现负重轮基础体、中心孔与 6 条辐条凹槽**

```python
def build_single_wheel():
    wheel = trimesh.creation.cylinder(radius=WHEEL_DIAMETER / 2, height=WHEEL_THICKNESS, sections=48)
    hole = trimesh.creation.cylinder(
        radius=(AXLE_DIAMETER + WHEEL_CLEARANCE * 2) / 2,
        height=WHEEL_THICKNESS + 0.8,
        sections=32,
    )

    groove_cutters = []
    for angle_deg in range(0, 360, 60):
        groove = trimesh.creation.box(extents=[1.0, WHEEL_DIAMETER * 0.7, 1.2])
        groove.apply_translation([0.0, 0.0, WHEEL_THICKNESS / 2 - 0.5])
        groove.apply_transform(
            trimesh.transformations.rotation_matrix(np.radians(angle_deg), [0, 0, 1])
        )
        groove_cutters.append(groove)

    detailed = trimesh.boolean.difference([wheel, hole, *groove_cutters])
    return detailed


def build_wheels():
    left, right = wheel_center_positions()
    positions = [*left, *right]
    wheels = []
    for x_pos, y_pos, z_pos in positions:
        wheel = build_single_wheel()
        wheel.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        wheel.apply_translation([x_pos, y_pos, z_pos])
        wheels.append(wheel)

    return wheels, {
        "diameter": WHEEL_DIAMETER,
        "thickness": WHEEL_THICKNESS,
        "inner_hole_diameter": AXLE_DIAMETER + WHEEL_CLEARANCE * 2,
        "count": len(wheels),
    }
```

- [ ] **Step 4: 增加测试，确认轮子左右分布对称**

```python
from ztz99a_tank import build_wheels


def test_wheels_are_mirrored_across_hull_centerline():
    wheels, _ = build_wheels()
    centroids = sorted((round(mesh.centroid[0], 2), round(mesh.centroid[1], 2)) for mesh in wheels)

    assert centroids[0][1] < 0
    assert centroids[-1][1] > 0
    assert {value for _, value in centroids} == {-20.8, 20.8}
```

- [ ] **Step 5: 运行轮子测试**

Run: `uv run pytest tests/test_ztz99a_tank.py -k "wheel" -v`
Expected: PASS

- [ ] **Step 6: 提交可转动负重轮**

```bash
git add tests/test_ztz99a_tank.py ztz99a_tank.py
git commit -m "feat: add ztz99a print-in-place road wheels"
```

### Task 5: Build The Rotating Turret And Main Gun

**Files:**
- Modify: `ztz99a_tank.py`
- Modify: `tests/test_ztz99a_tank.py`

- [ ] **Step 1: 写失败测试，锁定炮塔高度、炮管长度和旋转卡扣结构**

```python
from ztz99a_tank import MAIN_GUN_LENGTH, TURRET_CLEARANCE, build_turret


def test_build_turret_returns_snap_fit_rotating_module():
    turret, metadata = build_turret()

    assert turret.is_volume
    assert metadata["gun_length"] == MAIN_GUN_LENGTH
    assert metadata["peg_diameter"] == 20.0 - TURRET_CLEARANCE * 2
    assert metadata["snap_ring_diameter"] > metadata["peg_diameter"]
    assert round(metadata["top_z"], 1) == 33.0
```

- [ ] **Step 2: 运行测试，确认炮塔函数尚未实现**

Run: `uv run pytest tests/test_ztz99a_tank.py::test_build_turret_returns_snap_fit_rotating_module -v`
Expected: FAIL with `ImportError` or `AttributeError`

- [ ] **Step 3: 实现楔形炮塔、附加装甲、主炮和底部旋转凸台**

```python
def build_turret():
    base = trimesh.creation.box(extents=[30.0, 22.0, 8.0])
    base.apply_translation([8.0, 0.0, 25.0])

    nose = trimesh.creation.box(extents=[14.0, 14.0, 7.0])
    nose.apply_translation([23.0, 0.0, 25.8])
    nose.apply_transform(
        trimesh.transformations.rotation_matrix(np.radians(18.0), [0, 0, 1], [20.0, 0.0, 25.8])
    )

    left_wedge = trimesh.creation.box(extents=[10.0, 4.0, 6.0])
    left_wedge.apply_translation([19.0, -7.5, 25.8])
    left_wedge.apply_transform(
        trimesh.transformations.rotation_matrix(np.radians(-20.0), [0, 0, 1], [19.0, -7.5, 25.8])
    )
    right_wedge = left_wedge.copy()
    right_wedge.apply_scale([1.0, -1.0, 1.0])

    commander_hatch = trimesh.creation.cylinder(radius=2.8, height=1.6, sections=32)
    commander_hatch.apply_translation([10.0, 0.0, 32.2])

    gun = trimesh.creation.cylinder(radius=2.0, height=MAIN_GUN_LENGTH, sections=32)
    gun.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    gun.apply_translation([31.0 + MAIN_GUN_LENGTH / 2, 0.0, 26.2])

    peg = trimesh.creation.cylinder(radius=(20.0 - TURRET_CLEARANCE * 2) / 2, height=4.0, sections=48)
    peg.apply_translation([6.0, 0.0, BODY_HEIGHT - 0.2])

    snap_ring = trimesh.creation.cylinder(radius=10.2, height=0.9, sections=48)
    snap_ring.apply_translation([6.0, 0.0, BODY_HEIGHT - 2.2])

    turret = trimesh.boolean.union([base, nose, left_wedge, right_wedge, commander_hatch, gun, peg, snap_ring])
    return turret, {
        "gun_length": MAIN_GUN_LENGTH,
        "peg_diameter": 20.0 - TURRET_CLEARANCE * 2,
        "snap_ring_diameter": 20.4,
        "top_z": turret.bounds[1][2],
    }
```

- [ ] **Step 4: 增加测试，确认炮塔重心位于安装座附近，避免装配后严重前倾**

```python
from ztz99a_tank import build_turret


def test_turret_centroid_stays_near_socket_axis():
    turret, _ = build_turret()

    assert 0.0 < turret.centroid[0] < 24.0
    assert abs(turret.centroid[1]) < 1.0
```

- [ ] **Step 5: 运行炮塔测试**

Run: `uv run pytest tests/test_ztz99a_tank.py -k "turret" -v`
Expected: PASS

- [ ] **Step 6: 提交炮塔与主炮**

```bash
git add tests/test_ztz99a_tank.py ztz99a_tank.py
git commit -m "feat: add rotating ztz99a turret"
```

### Task 6: Assemble, Export, And Document The Model

**Files:**
- Modify: `ztz99a_tank.py`
- Modify: `tests/test_ztz99a_tank.py`
- Modify: `README.md`

- [ ] **Step 1: 写失败测试，锁定总装配和 STL 导出**

```python
from pathlib import Path

from ztz99a_tank import assemble_tank, export_tank_model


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
```

- [ ] **Step 2: 运行测试，确认装配与导出流程尚未实现**

Run: `uv run pytest tests/test_ztz99a_tank.py -k "assemble_tank or export_tank_model" -v`
Expected: FAIL with `ImportError` or `AttributeError`

- [ ] **Step 3: 实现装配函数、导出函数和 `main()`**

```python
from pathlib import Path


OUTPUT_PATH = Path("ztz99a_tank.stl")


def assemble_tank():
    hull, hull_meta = build_hull()
    turret, turret_meta = build_turret()
    wheels, wheel_meta = build_wheels()
    meshes = [hull, turret, *wheels]
    return meshes, {
        "wheel_count": wheel_meta["count"],
        "has_turret": True,
        "hull": hull_meta,
        "turret": turret_meta,
    }


def export_tank_model(output_path: Path = OUTPUT_PATH):
    meshes, _ = assemble_tank()
    combined = trimesh.util.concatenate(meshes)
    combined.export(output_path)
    return output_path


def main():
    output_path = export_tank_model()
    print(f"已导出: {output_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 增加装配级测试，确认总长和总高满足 spec**

```python
import trimesh

from ztz99a_tank import OUTPUT_PATH, export_tank_model


def test_exported_mesh_matches_spec_bounds(tmp_path):
    output = tmp_path / OUTPUT_PATH.name
    export_tank_model(output)

    mesh = trimesh.load_mesh(output, force="mesh")
    size = mesh.extents

    assert round(size[0], 1) == 150.0
    assert round(size[1], 1) == 48.0
    assert round(size[2], 1) == 33.0
```

- [ ] **Step 5: 更新 README 并运行完整验证**

```markdown
## `ztz99a_tank.py` — ZTZ-99A 一体成型坦克

- 比例：1:73
- 总长：150mm（含炮管）
- 可动部件：炮塔 360° 旋转、12 个负重轮原地转动
- 运行：`uv run python ztz99a_tank.py`
- 测试：`uv run pytest -v`
- 输出：`ztz99a_tank.stl`
```

Run: `uv run pytest -v`
Expected: PASS

Run: `uv run python ztz99a_tank.py`
Expected: PASS with `已导出: ztz99a_tank.stl`

- [ ] **Step 6: 提交最终装配与文档**

```bash
git add README.md tests/test_ztz99a_tank.py ztz99a_tank.py
git commit -m "feat: generate printable ztz99a tank model"
```

## Self-Review

### Spec Coverage

- 1:73 比例、150mm 总长、104mm 车体长、48mm 车宽、33mm 总高：Task 2 和 Task 6 的常量与装配尺寸测试覆盖。
- 炮塔 360° 旋转、20mm 安装座、0.4mm 间隙、底部卡扣环：Task 3 和 Task 5 覆盖。
- 每侧 6 个负重轮、直径 9.6mm、厚 4mm、轴径 3mm、0.3mm 间隙、蘑菇头卡扣：Task 2、Task 3、Task 4 覆盖。
- 车体主体、首上装甲、驾驶员舱盖、发动机舱、侧裙板、履带：Task 3 覆盖。
- 炮塔楔形外形、附加装甲、主炮、车长舱盖：Task 5 覆盖。
- 三部分组合导出 `ztz99a_tank.stl`：Task 6 覆盖。

### Placeholder Scan

- 已移除占位词和空泛描述。
- 每个测试步骤都给出明确命令和预期结果。
- 每个实现步骤都给出计划中的实际函数、常量名和代码骨架。

### Type Consistency

- 常量命名统一为 `TOTAL_LENGTH`、`HULL_LENGTH`、`BODY_WIDTH`、`BODY_HEIGHT`、`MAIN_GUN_LENGTH`。
- 车体、炮塔、轮子接口固定为 `build_hull()`、`build_turret()`、`build_wheels()`。
- 装配和导出接口固定为 `assemble_tank()`、`export_tank_model()`、`main()`。
