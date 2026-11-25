# 阳台铝箔反光板支架 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 一个 trimesh 脚本，生成挂在扁铁栏杆上、可转向 + 俯仰的反光板支架的全部可打印零件。

**Architecture:** 单文件 `foil_reflector_bracket.py`（项目惯例：一个模型一个脚本，含 `main()`）。底层是三个几何原语（螺纹杆、端面齿盘、旋钮螺丝），上层是三个零件（挂钩、转向块、托盘），最后是装配 + 干涉自检 + 导出。布尔运算用 trimesh + manifold3d。

**Tech Stack:** Python 3.12, trimesh 4.x, numpy, manifold3d, pytest。运行用 `/Users/jialiu/Projects/3d-print/.venv/bin/python`（worktree 内 `uv run` 会新建 venv，避免）。

**Spec:** `docs/superpowers/specs/2026-11-25-foil-reflector-bracket-design.md`

## Global Constraints

- 每个零件包围盒三边 ≤ 180 mm（A1 mini），导出网格 `is_watertight`。
- 所有尺寸单位 mm；常量放文件顶部，`BAR_THICKNESS = 6.0` 是用户待测值。
- 齿盘 36 齿（10°/齿）；螺纹 直径 12、螺距 2.5；俯仰 -30°～+45°；转向 ±60°。
- 中文注释；改完代码用 black 格式化。
- 零件 STL 输出到 `output/foil_bracket/`（`*.stl` 已在 .gitignore）。

## Review Focus

- 用户改 `BAR_THICKNESS`（如 3 或 12）后，挂钩开口跟着变且仍 watertight → Task 3 参数化测试。
- 螺纹配合：杆外径与孔内径之间有正间隙，否则打印后拧不进 → Task 1 测试。
- 角度极限位置 KT 板与挂钩/转向块/扁铁不干涉 → Task 4 测试。
- 齿盘两半能啮合（一半旋转半齿后与另一半齿峰对齿谷）→ Task 1 测试。
- 打印朝向：每个零件导出时已摆好打印朝向、底面在 z=0 → Task 4 测试。

---

### Task 1: 几何原语（螺纹、齿盘、旋钮螺丝）

**Files:**
- Create: `foil_reflector_bracket.py`
- Test: `tests/test_foil_reflector_bracket.py`

**Interfaces:**
- Produces:
  - `make_thread_rod(length: float, major_d: float = THREAD_MAJOR, pitch: float = THREAD_PITCH) -> trimesh.Trimesh` — 沿 +z、底面 z=0 的外螺纹杆，60° 牙型，牙深 `0.6 * pitch`，用参数化网格直接生成（半径 r(θ,z)），不用布尔。
  - `make_thread_hole_cutter(length: float) -> trimesh.Trimesh` — 用于挖内螺纹的“刀具”，= `make_thread_rod` 径向放大 `THREAD_CLEARANCE`（0.3）。
  - `make_face_gear(r_in: float = GEAR_R_IN, r_out: float = GEAR_R_OUT, teeth: int = GEAR_TEETH, height: float = TOOTH_HEIGHT) -> trimesh.Trimesh` — 位于 z∈[0, height]、朝 +z 的径向 V 齿环，齿尖削平 0.3 mm；每齿由 6 点凸包生成后合并。
  - `make_knob_screw(shank_length: float) -> trimesh.Trimesh` — 旋钮头直径 `KNOB_D=32`、高 `KNOB_H=10`，外圈 12 个半圆凹槽防滑；螺纹杆从旋钮底面向 +z 伸出；旋钮底面在 z=0（打印朝向）。
- 常量：`THREAD_MAJOR=12.0, THREAD_PITCH=2.5, THREAD_CLEARANCE=0.3, GEAR_TEETH=36, GEAR_R_IN=8.0, GEAR_R_OUT=19.0, TOOTH_HEIGHT=1.2, KNOB_D=32.0, KNOB_H=10.0`

- [ ] **Step 1: 写失败测试**

```python
def test_thread_rod_dimensions():
    rod = make_thread_rod(20)
    assert rod.is_watertight
    assert abs(rod.bounds[1][2] - 20) < 0.01
    r = np.linalg.norm(rod.vertices[:, :2], axis=1)
    assert abs(r.max() - 6.0) < 0.05
    assert abs(r.min() - (6.0 - 0.6 * 2.5)) < 0.05

def test_thread_hole_has_clearance():
    rod, cutter = make_thread_rod(20), make_thread_hole_cutter(20)
    assert rod.intersection(cutter).volume == pytest.approx(rod.volume, rel=1e-3)
    assert cutter.volume > rod.volume * 1.05

def test_face_gear_meshes_with_rotated_copy():
    g = make_face_gear()
    assert g.is_watertight
    # 一半翻转后旋转半齿：两齿面贴合，相互嵌入体积很小
    mate = g.copy()
    mate.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    mate.apply_transform(trimesh.transformations.rotation_matrix(np.radians(5), [0, 0, 1]))
    mate.apply_translation([0, 0, 2 * TOOTH_HEIGHT - 0.3])
    assert g.intersection(mate).volume < 0.05 * g.volume

def test_knob_screw():
    s = make_knob_screw(30)
    assert s.is_watertight
    assert s.bounds[0][2] == pytest.approx(0, abs=0.01)
    assert s.bounds[1][2] == pytest.approx(KNOB_H + 30, abs=0.01)
```

- [ ] **Step 2:** `.venv/bin/python -m pytest tests/test_foil_reflector_bracket.py -v` → FAIL（ImportError）
- [ ] **Step 3:** 实现上述四个函数与常量
- [ ] **Step 4:** 同一命令 → PASS
- [ ] **Step 5:** black 格式化后 commit `feat: add thread, face gear and knob screw primitives`

---

### Task 2: 转向块 + 托盘

**Files:** Modify `foil_reflector_bracket.py`；Test 同上

**Interfaces:**
- Consumes: Task 1 全部。
- Produces:
  - `build_yaw_block() -> trimesh.Trimesh` — 装配坐标：转向轴 = z 轴，底面 z=0。底座 40×40×12（中心在原点），底面挖出与齿盘对应的朝下齿（齿区 z∈[0, TOOTH_HEIGHT]），中心竖直通孔直径 `THREAD_MAJOR + 2*THREAD_CLEARANCE + 0.4`。耳板 x∈[YAW_TAB_X0, YAW_TAB_X0 + 14]、y∈[-20, 20]，轮廓 = z∈[0, TILT_AXIS_Z] 矩形 + 绕俯仰轴半径 20 的半圆；俯仰轴沿 x，位于 (y=0, z=TILT_AXIS_Z)；耳板 +x 面带俯仰齿盘，沿 x 内螺纹孔贯穿耳板。
  - `build_tray() -> trimesh.Trimesh` — 装配坐标（俯仰 0°时）：十字板臂长 `TRAY_SPAN=150`、臂宽 25、厚 4，底面在 z = TILT_AXIS_Z + TRAY_HEIGHT，中心在 (x=TILT_FACE_X + 7, y=0)；下伸耳板厚 14、x∈[TILT_FACE_X, TILT_FACE_X+14]，下端绕俯仰轴半径 20 的圆，-x 面带朝 -x 的齿盘，沿 x 通孔。
- 常量：`YAW_TAB_X0=22.0, TILT_AXIS_Z=40.0, TILT_FACE_X=YAW_TAB_X0+14+TOOTH_HEIGHT, TRAY_HEIGHT=32.0, TRAY_SPAN=150.0`

- [ ] **Step 1: 写失败测试**

```python
def test_yaw_block_and_tray_are_printable_solids():
    for part in (build_yaw_block(), build_tray()):
        assert part.is_watertight
        assert max(part.extents) <= 180

def test_tray_plate_above_yaw_block():
    # 托盘板底到俯仰轴距离 32 > 转向块耳板圆头半径 20
    tray = build_tray()
    assert tray.bounds[1][2] == pytest.approx(TILT_AXIS_Z + TRAY_HEIGHT + 4, abs=0.01)
    assert build_yaw_block().bounds[1][2] <= TILT_AXIS_Z + 20 + 0.01
```

- [ ] **Step 2:** 运行 → FAIL
- [ ] **Step 3:** 实现两个函数（齿盘用 Task 1 的 `make_face_gear` 旋转/平移后 union；朝下的齿 = 底面 union 翻转齿盘）
- [ ] **Step 4:** 运行 → PASS
- [ ] **Step 5:** black + commit `feat: add yaw block and tray`

---

### Task 3: 挂钩

**Files:** Modify `foil_reflector_bracket.py`；Test 同上

**Interfaces:**
- Produces: `build_hook(bar_thickness: float = BAR_THICKNESS) -> trimesh.Trimesh` — 侧面轮廓（y-z 平面）挤出 `HOOK_WIDTH=60`（沿 x，扁铁方向）。扁铁顶面在 z=0、后表面 y=0、开口 y∈[0, gap]，`gap = bar_thickness + GAP_CLEARANCE(1.0)`。轮廓顶点按序：
  `(-6,-50),(0,-50),(0,0),(gap,0),(gap,-50),(gap+6,-50),(gap+47,-9),(gap+50,-9),(gap+50,6),(-6,6)`。
  平台顶面 z=6 上 union 齿盘，转向轴在 `(x=0, y=gap+25)`，挖竖直内螺纹孔深 15。斜撑在 z=-25 挖水平内螺纹孔（沿 +y 方向、从斜面外侧贯穿到 y=gap），供顶紧旋钮。
  同时导出常量 `YAW_AXIS_Y(bar_thickness) -> float` 返回 `gap + 25`，供装配。

- [ ] **Step 1: 写失败测试**

```python
@pytest.mark.parametrize("t", [3.0, 6.0, 12.0])
def test_hook_follows_bar_thickness(t):
    hook = build_hook(t)
    assert hook.is_watertight
    assert max(hook.extents) <= 180
    bar = trimesh.creation.box(extents=[50, t, 40])
    bar.apply_translation([0, t / 2, -20])
    assert hook.intersection(bar).volume < 1e-3  # 扁铁放得进开口
```

- [ ] **Step 2:** 运行 → FAIL
- [ ] **Step 3:** 实现 `build_hook`（轮廓用 `trimesh.creation.extrude_polygon` + shapely Polygon，再旋转到上述坐标）
- [ ] **Step 4:** 运行 → PASS
- [ ] **Step 5:** black + commit `feat: add railing hook`

---

### Task 4: 装配、干涉自检、导出

**Files:** Modify `foil_reflector_bracket.py`；Test 同上

**Interfaces:**
- Produces:
  - `assemble(yaw_deg: float = 0, tilt_deg: float = 0, bar_thickness: float = BAR_THICKNESS) -> dict[str, trimesh.Trimesh]` — 键：`hook, yaw_block, tray, board, bar`。转向块绕自身 z 轴转 `yaw_deg` 后平移到挂钩平台 (0, YAW_AXIS_Y, 6+TOOTH_HEIGHT)；托盘先绕俯仰轴转 `tilt_deg` 再随转向块一起变换；`board` 是 300×300×5 的 KT 板，贴在托盘顶面；`bar` 是 400×bar_thickness×100 扁铁，顶面 z=0。
  - `print_parts(bar_thickness: float = BAR_THICKNESS) -> dict[str, trimesh.Trimesh]` — 键：`hook, yaw_block, tray, knob_yaw, knob_tilt, knob_clamp`，每个已摆成打印朝向、平移到 z=0、xy 居中。打印朝向：挂钩开口朝下（腿立在平台上）、转向块齿朝下、托盘板面朝下、旋钮头朝下。
  - `main()` — 导出 `print_parts()` 每个零件到 `output/foil_bracket/<name>.stl`，另导出 `assembly.stl`（yaw=0, tilt=0，不含 bar/board），打印尺寸与是否 watertight。

- [ ] **Step 1: 写失败测试**

```python
@pytest.mark.parametrize("yaw", [-60, 0, 60])
@pytest.mark.parametrize("tilt", [-30, 0, 45])
def test_board_clears_everything(yaw, tilt):
    p = assemble(yaw, tilt)
    for other in ("hook", "yaw_block", "bar"):
        assert p["board"].intersection(p[other]).volume < 1e-3, other
    assert p["tray"].intersection(p["hook"]).volume < 1e-3

def test_print_parts_fit_a1_mini():
    for name, part in print_parts().items():
        assert part.is_watertight, name
        assert max(part.extents) <= 180, name
        assert part.bounds[0][2] == pytest.approx(0, abs=0.01), name
```

- [ ] **Step 2:** 运行 → FAIL
- [ ] **Step 3:** 实现；若干涉测试失败，调大 `TRAY_HEIGHT` 或 `TILT_AXIS_Z`，不要放宽测试
- [ ] **Step 4:** 全部测试 PASS，并运行 `.venv/bin/python foil_reflector_bracket.py` 看到 7 个 STL 导出
- [ ] **Step 5:** black + commit `feat: assemble, check clearance and export foil bracket`
