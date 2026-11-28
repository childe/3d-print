# 阳台铝箔反光板支架 v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 `foil_reflector_bracket.py` 从 v1（两轴端面齿）改成 v2：转盘管左右、铰链 + 撑杆管前后，满足窗纱 20 mm 的限制。

**Architecture:** 仍是单文件脚本（项目惯例）。保留 v1 的螺纹、Hirth 齿、旋钮螺丝原语；删掉 v1 的转向块、托盘、旧挂钩和装配；新增挂钩、转向齿盘、转盘座、板托、撑杆、铰链销，以及装配、全范围干涉/窗纱检查、打印朝向和导出。

**Tech Stack:** Python 3.12, trimesh 4.11, manifold3d, shapely, numpy, pytest。运行用 `/Users/jialiu/Projects/3d-print/.venv/bin/python`（worktree 内不要用 `uv run`，会新建 venv）。下文 `PY` 指这个路径。

**Spec:** `docs/superpowers/specs/2026-11-28-foil-reflector-bracket-v2-design.md`

## Global Constraints

- 每个打印件三边 ≤ 180 mm，`is_watertight`，底面在 z=0。
- 全部零件打印，不用买的五金件。
- 螺纹：大径 12、螺距 2.5、牙深 0.6×螺距、径向间隙 0.3；水平螺纹孔用 `make_thread_hole_cutter(..., roof_dir=...)` 的泪滴顶。
- 转向齿：72 齿（5°/齿），齿圈半径 22～32 mm，外圈齿高 2.0 mm。
- 前后倾斜五档 0/10/20/30/40°；左右转向 −45°～+45°，每 5° 一格。
- 方钢厚 54～57 mm 都能装上、顶紧；顶紧旋钮头外表面离方钢内侧面 ≤ 18 mm；挂钩任何部分离方钢内侧面 ≤ 18 mm。
- KT 板 300×300×5，任一点离窗纱平面 ≥ 20 mm（窗纱在方钢内侧面往屋里 20 mm）。
- 中文注释；每次改完跑 `/Users/jialiu/Projects/3d-print/.venv/bin/black foil_reflector_bracket.py tests/test_foil_reflector_bracket.py`（没有就用 `/opt/homebrew/bin/black`）。
- STL 输出到 `output/foil_bracket/`（已 gitignore）；先清掉该目录里 v1 的旧 STL。

## 坐标约定（所有任务共用）

- **装配坐标（挂钩坐标）**：x 沿方钢长度方向；y 水平、指向室外；z 向上。方钢顶面 z=0。方钢被顶紧后贴在挂钩外腿上：外腿内面 y = `BAR_THICKNESS`（55）。厚度 T 的方钢占 y ∈ [55−T, 55]。窗纱平面 y = (55−T) − `SCREEN_GAP`。
- **转盘坐标**：原点在转向轴上（装配坐标 y = `YAW_AXIS_Y`，x=0），z 与装配坐标相同。转向角 ψ：绕 z 轴旋转后平移 `[0, YAW_AXIS_Y, 0]`。ψ>0 的方向不重要，测试两边都测。
- **铰链坐标**：原点在铰链轴上（转盘坐标 y=0, z=`HINGE_Z`），u = +y（室外），h = +z。倾角 φ（外边抬高）：绕 x 轴旋转 +φ（+y 转向 +z），再平移 `[0, 0, HINGE_Z]`。

## 关键常量（Task 1–4 依次引入，名字固定）

```python
BAR_THICKNESS = 55.0; BAR_MIN = 54.0; BAR_MAX = 57.0
HOOK_CAVITY = BAR_MAX + 1.0          # 58，内腔宽
SCREEN_GAP = 20.0                    # 方钢内侧面到窗纱
INNER_LEG = 7.0; OUTER_LEG = 6.0; LEG_DEPTH = 50.0; HOOK_WIDTH = 70.0
CLAMP_Z = -30.0; CLAMP_KNOB_D = 30.0; CLAMP_HEAD_H = 5.0
CLAMP_SHANK = INNER_LEG + (HOOK_CAVITY - BAR_MIN)   # 11 → 凸出 16
SHELF_TOP = 12.0; YAW_AXIS_Y = 110.0; YAW_HOLE_DEPTH = 14.0
YAW_TEETH = 72; YAW_R_IN = 22.0; YAW_R_OUT = 32.0; YAW_TOOTH_H = 2.0
GEAR_ENGAGE = YAW_TOOTH_H + 0.15
DISC_R = 34.0; DISC_H = 6.0          # 转向齿盘（齿朝下）
SEAT_W = 128.0; SEAT_Y0 = -16.0; SEAT_Y1 = 56.0; SEAT_T = 5.0   # 转盘座底板（x ±64）
LUG_X = 40.0; LUG_T = 10.0; LUG_R = 12.0      # 耳板中心 x=±40，厚 10
RAIL_X = 60.0; RAIL_W = 8.0; RACK_TOOTH = 4.0 # 导轨中心 x=±60
PEG_R = 4.0                          # 撑杆下端短销半径
STRUT_LB = 120.0; STRUT_LEN = 135.0; STRUT_DROP = 48.0
TILTS = (0, 10, 20, 30, 40); YAW_MAX = 45
KNUCKLE_R = 10.0; TRAY_T = 4.0; BOARD_SETBACK = 16.0
BOARD_SIZE = 300.0; BOARD_THICK = 5.0
PIN_KNOB_D = 20.0; PIN_HEAD_H = 6.0
```

派生量（在对应任务里算，不写死）：`DISC_Z0`（齿盘齿尖面高度，= `SHELF_TOP + GEAR_ENGAGE - YAW_TOOTH_H` 再加 Hirth 齿在 z=0 的偏置，按 v1 `YAW_BLOCK_Z` 的算法）、`SEAT_Z0 = DISC_Z0 + DISC_H`、`SEAT_TOP = SEAT_Z0 + SEAT_T`、`RACK_FLOOR = SEAT_TOP + 2`、`PEG_Z = RACK_FLOOR + PEG_R`、`HINGE_Z = PEG_Z + STRUT_DROP`。

`BOARD_SETBACK = 16` 的来历：KT 板顶面在铰链轴上方 `KNUCKLE_R + TRAY_T + BOARD_THICK = 19`；抬 40° 时板内边往屋里移 19·sin40 − 16·cos40 ≈ 0，转 45° 后板角在 y ≈ 110 − 106 = 4，离窗纱约 24 mm。

## Review Focus

- 方钢实际 54 mm（比标称薄）时，螺丝够不着或旋钮头凸出超过 18 mm → Task 2 `test_clamp_fits_and_reaches`（54/55/57 参数化）。
- 转到 ±45° 且抬到 40° 时，板角最靠近窗纱 → Task 5 `test_board_clears_screen` 全网格。
- 撑杆在 0°～20° 档时碰到转向旋钮头（审阅时发现过）→ Task 5 `test_strut_clears_yaw_knob`。
- 撑杆短销放进卡座后，板自重让撑杆往屋里滑出 → Task 3 卡座竖直挡墙朝屋里一侧，`test_rack_seats_hold_peg`。
- 齿盘拧松不够、齿抬不过 → Task 1 `test_tooth_height_clears_with_1_5_turns`（齿高 < 1.5 圈 = 3.75 mm − 余量 1 mm）。

---

### Task 1: 清理 v1 零件，原语改为 v2 参数

**Files:**
- Modify: `foil_reflector_bracket.py`（删 `build_yaw_block`、`build_tray`、`build_hook`、`assemble`、`build_bar_clamp_check`、`print_parts`、`_knobs_local`、`_tilt_matrix`、`YAW_AXIS_Y()` 及 v1 专用常量；`main()` 暂时只打印 "v2 WIP"；模块 docstring 改为 v2 并指向新 spec）
- Modify: `tests/test_foil_reflector_bracket.py`（删除依赖上述函数的测试和 `from` 导入，保留 `_bed_contact_area`、`_floating_floor_area`、`_floating_islands` 辅助函数）

**Interfaces:**
- Produces: `make_face_gear(r_in=YAW_R_IN, r_out=YAW_R_OUT, teeth=YAW_TEETH, height=YAW_TOOTH_H) -> Trimesh`（行为同 v1：齿朝 +z，外圈齿谷 z=0，下带 1 mm 底座）；`GEAR_ENGAGE`；`make_knob_screw(shank_length, knob_d=KNOB_D, knob_h=KNOB_H) -> Trimesh`（旋钮头 z∈[0, knob_h]）；`make_thread_rod`、`make_thread_hole_cutter` 不变。

- [ ] **Step 1: 改测试。** 保留 `test_thread_rod_dimensions`、`test_thread_hole_has_clearance`；把 `test_face_gear_meshes_with_rotated_copy`、`test_gear_stays_locked_after_1mm_lift`、`test_gear_engage_is_true_seating_distance` 的半齿角从 5° 改成 `180 / YAW_TEETH`（2.5°），其余断言不变；新增：

```python
def test_knob_screw_custom_head():
    s = make_knob_screw(11, knob_d=30, knob_h=5)
    assert s.is_watertight
    assert s.bounds[1][2] == pytest.approx(5 + 11, abs=0.01)

def test_yaw_gear_inner_pitch_printable():
    assert 2 * np.pi * YAW_R_IN / YAW_TEETH >= 1.9

def test_tooth_height_clears_with_1_5_turns():
    assert YAW_TOOTH_H + 0.15 <= 1.5 * 2.5 - 1.0
```

- [ ] **Step 2:** `PY -m pytest tests/test_foil_reflector_bracket.py -q` → 新测试 FAIL（`knob_h` 不存在 / 常量不存在）。
- [ ] **Step 3: 实现。** 换常量、给 `make_knob_screw` 加 `knob_h`、删 v1 零件代码。
- [ ] **Step 4:** 同一命令 → 全部 PASS。black 格式化。
- [ ] **Step 5: Commit** `refactor: strip v1 parts, retune primitives for 72-tooth yaw gear`

---

### Task 2: 挂钩 + 顶紧检查

**Files:** Modify `foil_reflector_bracket.py`, `tests/test_foil_reflector_bracket.py`

**Interfaces:**
- Produces: `build_hook() -> Trimesh`（装配坐标）；`build_clamp_check(actual_thickness: float) -> tuple[Trimesh, Trimesh, Trimesh]`，返回 (挂钩, 方钢, 已拧到顶住方钢的顶紧螺丝)；`CLAMP_PROTRUSION = CLAMP_SHANK + CLAMP_HEAD_H`。

几何（侧面轮廓在 y-z 平面，沿 x 挤出 `HOOK_WIDTH`，居中于 x=0）：
- 内腿 y ∈ [−3−INNER_LEG, −3]，z ∈ [−LEG_DEPTH, 0]；横梁 z ∈ [0, SHELF_TOP]，从内腿外沿到托架末端；外腿 y ∈ [55, 55+OUTER_LEG]，z ∈ [−LEG_DEPTH, 0]。
- 托架 y 到 `YAW_AXIS_Y + DISC_R + 2`，顶面 `SHELF_TOP`；下方 45° 斜撑从外腿底部到托架末端下沿（打印不加支撑，斜撑不碰托架上的竖直盲孔）。
- 托架顶面在 (0, YAW_AXIS_Y) 合并 `make_face_gear()`（齿朝上，基面 z=SHELF_TOP）；竖直螺纹盲孔深 `YAW_HOLE_DEPTH`，从齿面向下。
- 内腿在 z=`CLAMP_Z` 有沿 y 的螺纹通孔。
- 两个孔都加泪滴顶，`roof_dir` 按 Task 6 的打印朝向（挂钩侧放：x 轴竖直）取打印"上方"。

- [ ] **Step 1: 写测试**

```python
def test_hook_is_printable_solid():
    h = build_hook()
    assert h.is_watertight and max(h.extents) <= 180

@pytest.mark.parametrize("t", [54.0, 55.0, 57.0])
def test_clamp_fits_and_reaches(t):
    hook, bar, screw = build_clamp_check(t)
    assert hook.intersection(bar).volume < 1e-3          # 放得进
    assert hook.intersection(screw).volume < 1e-3        # 螺纹相位对齐后不干涉
    inner_face = 55.0 - t
    assert screw.bounds[1][1] == pytest.approx(inner_face, abs=0.05)  # 螺丝尖贴住方钢
    assert inner_face - screw.bounds[0][1] <= 18.0       # 旋钮头凸出 ≤ 18
    assert inner_face - hook.bounds[0][1] <= 18.0        # 挂钩凸出 ≤ 18

def test_clamp_protrusion_is_16():
    assert CLAMP_PROTRUSION == pytest.approx(16.0)
```

（螺丝朝向：旋钮头在 −y 一侧，螺杆指向 +y。螺纹相位对齐沿用 v1 `build_bar_clamp_check` 的做法：按拧入深度把螺丝绕自身轴转 −2π·delta/pitch。）

- [ ] **Step 2:** 跑这三个测试 → FAIL（函数不存在）。
- [ ] **Step 3: 实现** `build_hook()`、`build_clamp_check()`。
- [ ] **Step 4:** 全部测试 PASS；black。
- [ ] **Step 5: Commit** `feat: v2 hook with low-profile inner clamp`

---

### Task 3: 转向齿盘、转盘座、撑杆几何

**Files:** Modify `foil_reflector_bracket.py`, `tests/test_foil_reflector_bracket.py`

**Interfaces:**
- Consumes: `make_face_gear`, `GEAR_ENGAGE`, `make_thread_hole_cutter`, `build_hook`（测试啮合用）。
- Produces（都在转盘坐标）：
  - `peg_s(tilt_deg: float) -> float`：撑杆短销中心离转向轴的水平距离（+ 为室外），`= STRUT_LB·cosφ − sqrt(STRUT_LEN² − (STRUT_LB·sinφ + STRUT_DROP)²)`。数值约 −6.2、2.0、11.3、22.9、41.3。
  - 常量 `DISC_Z0, SEAT_Z0, SEAT_TOP, RACK_FLOOR, PEG_Z, HINGE_Z`。
  - `build_yaw_disc() -> Trimesh`：半径 `DISC_R`、厚 `DISC_H` 的盘，底面是翻转并错开半齿（2.5°）的 `make_face_gear()`；中心 `CLEAR_HOLE_D` 通孔；顶面两个定位凸台（6×6×4 mm，x=±20）。
  - `build_seat() -> Trimesh`：底板 x ±SEAT_W/2、y ∈ [SEAT_Y0, SEAT_Y1]、z ∈ [SEAT_Z0, SEAT_TOP]，底面有对应定位凹坑（单边 0.2 间隙）和中心通孔；两片耳板（x 中心 ±LUG_X，厚 LUG_T，y ∈ [−LUG_R, LUG_R]，圆头半径 LUG_R 绕 (y=0, z=HINGE_Z)），各有沿 x 的螺纹通孔；两条导轨（x 中心 ±RAIL_X，宽 RAIL_W），顶面是锯齿卡座（见下）。

锯齿卡座轮廓（y-z 平面，从屋里往外）：每档 i 的卡座底面 z=`RACK_FLOOR`，短销贴着屋里一侧的竖直挡墙 y = `peg_s(i) − PEG_R`；挡墙高 `RACK_TOOTH`；从 `peg_s(i)` 起斜坡上升到下一档挡墙顶 (`peg_s(i+1) − PEG_R`, `RACK_FLOOR + RACK_TOOTH`) 后竖直落下；第 0 档挡墙内侧和第 4 档外侧（`peg_s(4) + PEG_R + 2`）都到 `RACK_FLOOR + RACK_TOOTH`。挡墙朝屋里一侧，因为撑杆受压时把短销往屋里推；往外挪（加大倾角）顺着斜坡滑，往里挪要抬板越过挡墙。导轨从 `SEAT_TOP` 起到轮廓顶。

- [ ] **Step 1: 写测试**

```python
def test_peg_positions_spread_enough():
    s = [peg_s(t) for t in TILTS]
    assert all(b - a >= 2 * PEG_R for a, b in zip(s, s[1:]))   # 相邻卡座放得下一根短销

@pytest.mark.parametrize("yaw, meshes", [(0, True), (45, True), (-45, True), (2.5, False)])
def test_yaw_gear_meshes_every_5_degrees(yaw, meshes):
    disc = build_yaw_disc()
    disc.apply_transform(_yaw_matrix(yaw))      # Task 3 内定义的 helper
    v = build_hook().intersection(disc).volume
    assert (v < 1.0) if meshes else (v > 5.0)

def test_seat_and_disc_are_solids():
    for m in (build_yaw_disc(), build_seat()):
        assert m.is_watertight and max(m.extents) <= 180

def test_seat_sits_on_disc_keys():
    assert build_yaw_disc().intersection(build_seat()).volume < 1e-3

@pytest.mark.parametrize("tilt", TILTS)
def test_rack_seats_hold_peg(tilt):
    # 短销放在卡座：不嵌入导轨；往屋里挪 1 mm 就撞挡墙
    peg = _peg_probe(peg_s(tilt), PEG_Z)        # 沿 x 跨过两条导轨的 Ø8 圆柱，测试内 helper
    seat = build_seat()
    assert seat.intersection(peg).volume < 0.5
    assert seat.intersection(_peg_probe(peg_s(tilt) - 1.0, PEG_Z)).volume > 1.0
```

`_yaw_matrix(yaw_deg) -> np.ndarray` 是 Task 3 在模块里定义的 4×4（绕 z 转再平移到 `YAW_AXIS_Y`），Task 5 复用。

- [ ] **Step 2:** 跑 → FAIL。
- [ ] **Step 3: 实现。** 啮合高度沿用 v1 `YAW_BLOCK_Z` 的推法（齿盘翻转错半齿后，与托架齿面距离 `GEAR_ENGAGE`）。
- [ ] **Step 4:** 全部 PASS；black。
- [ ] **Step 5: Commit** `feat: yaw disc and seat with hinge lugs and ratchet rails`

---

### Task 4: 板托、撑杆、铰链销

**Files:** Modify `foil_reflector_bracket.py`, `tests/test_foil_reflector_bracket.py`

**Interfaces:**
- Consumes: `peg_s`, `HINGE_Z`, `PEG_Z`, 卡座/耳板常量。
- Produces:
  - `build_tray() -> Trimesh`（铰链坐标，u=+y、h=+z）：板 h ∈ [KNUCKLE_R, KNUCKLE_R+TRAY_T]，u ∈ [0, 150]，x ±50（可开减重孔）；耳板圆头半径 12 > 板底高度 10，所以板在耳板所在的 x 带（±[LUG_X−LUG_T/2−0.4, LUG_X+LUG_T/2+0.4]）里，离铰链轴 LUG_R+0.5 以内挖掉（圆形缺口绕铰链轴，任何倾角都不碰）；两个关节圆柱（半径 KNUCKLE_R，绕 x 轴，x ∈ ±[LUG_X−LUG_T/2−0.4−9.6, LUG_X−LUG_T/2−0.4]，中心 `CLEAR_HOLE_D` 孔）；两个撑杆鞍座在 u=STRUT_LB、x=±[40, 50]，底面开朝下的半圆槽（半径 PEG_R+0.2，圆心 h=0）。
  - `board_mesh() -> Trimesh`（铰链坐标）：u ∈ [BOARD_SETBACK, BOARD_SETBACK+BOARD_SIZE]，x ±150，h ∈ [KNUCKLE_R+TRAY_T, +BOARD_THICK]。
  - `build_strut() -> Trimesh`（局部：上横梁轴线沿 x、过原点；两腿沿 −w 方向，下端短销中心在 w=−STRUT_LEN）：横梁 Ø8、x ±(RAIL_X+RAIL_W/2+7)；两腿 8×8 方条，x 中心 ±(RAIL_X+RAIL_W/2+4)；短销 Ø8 从腿往内伸过导轨（到 x=±(RAIL_X−RAIL_W/2−1)）。
  - `strut_matrix(tilt_deg) -> np.ndarray`：把撑杆放进转盘坐标：横梁在 (y=STRUT_LB·cosφ, z=HINGE_Z+STRUT_LB·sinφ)，短销在 (peg_s(φ), PEG_Z)。
  - `tilt_matrix(tilt_deg) -> np.ndarray`：铰链坐标 → 转盘坐标。
  - `make_hinge_pin() -> Trimesh` = `make_knob_screw(PIN_SHANK, PIN_KNOB_D, PIN_HEAD_H)`，`PIN_SHANK = LUG_T + 0.4 + 9.6`。

- [ ] **Step 1: 写测试**

```python
@pytest.mark.parametrize("tilt", TILTS)
def test_strut_length_matches_rack(tilt):
    m = strut_matrix(tilt)
    top = m @ [0, 0, 0, 1]; bot = m @ [0, -STRUT_LEN, 0, 1]   # 局部 w 轴取 y
    assert np.linalg.norm(top[:3] - bot[:3]) == pytest.approx(STRUT_LEN, abs=1e-6)
    assert bot[1] == pytest.approx(peg_s(tilt), abs=1e-6)
    assert bot[2] == pytest.approx(PEG_Z, abs=1e-6)

@pytest.mark.parametrize("tilt", TILTS)
def test_tray_strut_seat_hinge_no_clash(tilt):
    tray = build_tray(); tray.apply_transform(tilt_matrix(tilt))
    strut = build_strut(); strut.apply_transform(strut_matrix(tilt))
    seat = build_seat()
    assert tray.intersection(seat).volume < 1e-3
    assert strut.intersection(seat).volume < 0.5
    assert strut.intersection(tray).volume < 0.5

def test_tray_strut_pin_printable():
    for m in (build_tray(), build_strut(), make_hinge_pin()):
        assert m.is_watertight and max(m.extents) <= 180
```

（局部 w 轴方向由实现定，测试里的 `[0, -STRUT_LEN, 0]` 按实现改成短销中心的局部坐标。）

- [ ] **Step 2:** 跑 → FAIL。
- [ ] **Step 3: 实现。**
- [ ] **Step 4:** 全部 PASS；black。
- [ ] **Step 5: Commit** `feat: tray, removable strut and hinge pins`

---

### Task 5: 装配与全范围检查

**Files:** Modify `foil_reflector_bracket.py`, `tests/test_foil_reflector_bracket.py`

**Interfaces:**
- Consumes: 前面全部 build_*、`_yaw_matrix`、`tilt_matrix`、`strut_matrix`。
- Produces: `assemble(yaw_deg=0.0, tilt_deg=0, bar_thickness=BAR_THICKNESS) -> dict[str, Trimesh]`，键：`hook, bar, yaw_disc, seat, knob_yaw, tray, board, strut`（装配坐标；方钢 y ∈ [55−T, 55]，x ±200，z ∈ [−100, 0]）；`screen_y(bar_thickness) -> float = (55 − T) − SCREEN_GAP`。`knob_yaw` = `make_knob_screw(YAW_SHANK)` 头朝上压在 `SEAT_TOP`，`YAW_SHANK = (SEAT_TOP − SHELF_TOP) + YAW_HOLE_DEPTH − 2`。

- [ ] **Step 1: 写测试**

```python
GRID = [(y, t) for y in (-45, -30, 0, 30, 45) for t in TILTS]

@pytest.mark.parametrize("yaw, tilt", GRID)
def test_moving_parts_clear(yaw, tilt):
    p = assemble(yaw, tilt)
    for a in ("board", "tray", "strut"):
        for b in ("hook", "bar", "knob_yaw", "yaw_disc"):
            assert p[a].intersection(p[b]).volume < 1e-3, (a, b)
    assert p["board"].intersection(p["seat"]).volume < 1e-3
    assert p["board"].intersection(p["strut"]).volume < 1e-3

@pytest.mark.parametrize("t", [54.0, 55.0, 57.0])
@pytest.mark.parametrize("yaw, tilt", GRID)
def test_board_clears_screen(yaw, tilt, t):
    p = assemble(yaw, tilt, t)
    assert p["board"].bounds[0][1] - screen_y(t) >= 20.0

@pytest.mark.parametrize("tilt", TILTS)
def test_strut_clears_yaw_knob(tilt):
    p = assemble(0, tilt)
    assert p["strut"].intersection(p["knob_yaw"]).volume < 1e-3

def test_seat_sweep_clears_hook():
    for yaw in range(-45, 46, 5):
        p = assemble(yaw, 0)
        assert p["seat"].intersection(p["hook"]).volume < 1e-3
```

- [ ] **Step 2:** 跑 → FAIL。
- [ ] **Step 3: 实现 `assemble`、`screen_y`。** 如果 `test_board_clears_screen` 不过，先加大 `BOARD_SETBACK`，再考虑 `YAW_AXIS_Y`，并同步更新常量注释。
- [ ] **Step 4:** 全部 PASS（这一组比较慢，约百个布尔运算）；black。
- [ ] **Step 5: Commit** `feat: assemble v2 bracket and check clearances incl. window screen`

---

### Task 6: 打印朝向、导出、清理

**Files:** Modify `foil_reflector_bracket.py`, `tests/test_foil_reflector_bracket.py`

**Interfaces:**
- Produces: `print_parts() -> dict[str, Trimesh]`，键固定为 `hook, yaw_disc, seat, tray, strut, knob_yaw, knob_clamp, hinge_pin`（hinge_pin 打印 2 个，`main()` 输出时注明 ×2）；`main()` 导出各 STL 和 `assembly.stl`（ψ=0、φ=20，含 knob、pin，不含方钢和 KT 板）。

朝向：挂钩侧放（x 轴竖直，同 v1）；齿盘齿朝上（顶面贴平台）；转盘座底板贴平台；板托板面贴平台；撑杆平放；旋钮、销头朝下。

- [ ] **Step 1: 写测试**（沿用 v1 辅助函数）

```python
def test_print_parts_set_and_fit():
    parts = print_parts()
    assert set(parts) == {"hook", "yaw_disc", "seat", "tray", "strut", "knob_yaw", "knob_clamp", "hinge_pin"}
    for name, m in parts.items():
        assert m.is_watertight, name
        assert max(m.extents) <= 180, name
        assert m.bounds[0][2] == pytest.approx(0, abs=0.01), name

def test_print_parts_sit_flat_without_floating_floors():
    for name, m in print_parts().items():
        assert _bed_contact_area(m) > 200 or name == "hinge_pin", name
        assert _floating_floor_area(m) < 30, name

def test_print_parts_have_no_floating_islands():
    for name, m in print_parts().items():
        assert _floating_islands(m) == [], name

def test_hook_prints_on_its_side():
    assert print_parts()["hook"].extents[2] == pytest.approx(HOOK_WIDTH, abs=0.01)
```

- [ ] **Step 2:** 跑 → FAIL。
- [ ] **Step 3: 实现 `print_parts`、`main`。** 浮空岛不过时：先调泪滴 `roof_dir`，再改局部形状（倒 45°），不要加支撑。
- [ ] **Step 4:** 全部 PASS；`rm -f output/foil_bracket/*.stl && PY foil_reflector_bracket.py`，确认输出 8 个零件 + assembly，尺寸行都 ≤ 180、watertight=True；black。
- [ ] **Step 5: Commit** `feat: print orientations and export for v2 bracket`
