# 反光板支架 v3（两个手轮）实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 新建 `foil_reflector_bracket_v3.py`，导出 v3 全部打印件。左右由蜗杆、蜗轮转动 ±50°，俯仰由打印丝杆和螺母滑块调 0～40°，两处都自锁。

**Architecture:** 一个模型脚本，复用 v2 的螺纹、旋钮螺丝和挂钩轮廓函数。新零件各有一个 `build_*`，`assemble(yaw, tilt)` 摆出整机，`print_parts()` 输出打印朝向。打印检查函数从 v2 测试文件挪到共享的 `tests/printcheck.py`。

**Tech Stack:** Python、trimesh（manifold 布尔）、manifold3d（`Manifold.extrude` 带 `twist_degrees`）、shapely、numpy、pytest。用 `.venv/bin/python`（uv 管理），black 格式化，代码注释写中文。

**Spec:** `docs/superpowers/specs/2026-12-14-foil-reflector-bracket-v3-handwheel-design.md`（53ca48b）

## Global Constraints

- 工作目录：`.worktrees/foil-v3`，分支 `foil-v3`。不用 xdev。不推送 GitHub。
- 提交作者为 `childe <rmself@qq.com>`。每条提交以 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` 结尾。
- `foil_reflector_bracket.py` 不改动。v2 的 206 个测试始终全部通过；`tests/test_ztz99a_tank.py` 原有的 8 个失败与本次无关。
- 坐标沿用 v2：x 沿方钢，y 往屋外，z 向上。原点在方钢内侧面与顶面的交线。窗纱在 `y = screen_y()`，等于 −20。
- 转向轴在 `YAW_AXIS_Y = 110`，从 v2 导入。转盘坐标的原点在 (0, 110, 0)。
- 每个零件 ≤ 180 mm，watertight，没有浮空岛，没有需要支撑的悬空平面。
- 左右 ±50°，俯仰 0～40°。蜗杆和丝杆的螺旋角都 ≤ 6°。两个手轮从一端转到另一端各 ≤ 20 圈。
- 支架任何部分伸进屋里不超过方钢内侧面 17 mm（y ≥ −17）。KT 板离窗纱 ≥ 20 mm。
- 复用 v2 的 `make_clamp_knob()` 和 `make_hinge_pin()`。新挂钩的顶紧孔、新耳板的铰链孔要和它们配合（M12×2.5，`make_thread_hole_cutter`）。
- 材料 PETG。风载按板中心受 10 N 推力、2 倍余量估算，结论写在代码注释里。

## Review Focus

1. **方钢实测厚度 54 / 57 mm（不是 55）**：挂钩照样放得进、顶得紧，左右手轮仍满足 y ≥ −17。测试见 Task 3 `test_hook_fits_bar_and_wheel_stays_inside`。
2. **转到 ±50° 限位，同时俯仰 40°**：这是最坏组合，板角离窗纱最近，俯仰手轮也横移得最远，不能碰到蜗杆和蜗杆托架。测试见 Task 6 `test_full_range_no_clash` 和 `test_board_clears_screen`，两者都覆盖 (±50, 40)。
3. **阵风往上掀板**：转盘不能被掀起超过 0.5 mm，撑杆下端的环不能从销轴上脱出。测试见 Task 3 `test_disc_retained` 和 Task 5 `test_strut_ring_captive`。
4. **蜗轮在两个限位之间任意角度**：不只是 5° 的整数倍。蜗杆和蜗轮在任意角度都要啮合而不干涉。测试见 Task 2 `test_worm_meshes_any_angle`，在 ±50° 之间取 7.3° 步长等非整数角。
5. **侧面连接的悬空圆柱**：例如手轮轴、销轴从侧面伸出，打印时悬空。v2 的检测漏掉过这种情况（a0704f7）。Task 7 `test_no_side_cantilever` 逐件检查：沿打印 z 方向，与平台不相连、且下面没有材料的圆柱段。

---

### Task 0: 工作区与共享打印检查

**Files:**
- Create: `tests/printcheck.py`
- Modify: `tests/test_foil_reflector_bracket.py`。把 `_bed_contact_area`、`MAX_CANTILEVER`、`_floating_floor_area`、`_floating_islands` 挪出去，改为从 `printcheck` 导入。

**Interfaces:**
- Produces: `printcheck.bed_contact_area(m) -> float`、`printcheck.floating_floor_area(m) -> float`、`printcheck.floating_islands(m, layer=0.2) -> list[tuple]`、`printcheck.MAX_CANTILEVER = 3.5`

- [ ] **Step 1:** `git worktree add .worktrees/foil-v3 -b foil-v3`。进入该目录后运行 `git config user.name` 和 `git config user.email`。预期输出 `childe` 和 `rmself@qq.com`。
- [ ] **Step 2:** 把 4 个函数原样挪到 `tests/printcheck.py`，去掉前导下划线。在 v2 测试里写 `from printcheck import ...`，用 `_floating_islands = floating_islands` 这类别名，测试体不改。`tests/` 下如果没有 conftest，pytest 的 rootdir 导入要能找到 `printcheck`，必要时加空的 `tests/conftest.py`。
- [ ] **Step 3:** 运行 `PYTHONPATH=. .venv/bin/python -m pytest tests/test_foil_reflector_bracket.py -q`。预期 `206 passed`。
- [ ] **Step 4:** black 格式化后提交：`test: move print checks to shared tests/printcheck.py`。

### Task 1: 常量和角度、圈数函数

**Files:**
- Create: `foil_reflector_bracket_v3.py`
- Create: `tests/test_foil_v3.py`

**Interfaces:**
- Produces（全部在 `foil_reflector_bracket_v3`）：
  - 常量：`YAW_MAX = 50`、`TILT_MAX = 40`、`WHEEL_TEETH = 60`、`WORM_MODULE = 1.5`、`WORM_PITCH_D = 16.0`、`WHEEL_PITCH_R = 45.0`（等于 60·1.5/2）、`WORM_AXIS_X = WHEEL_PITCH_R + WORM_PITCH_D/2`（53）、`SCREW_D = 12.0`、`SCREW_LEAD = 3.0`、`BOARD_SETBACK = 31.0`、`STRUT_LB = 120.0`、`STRUT_TOP_Z = 10.0`（撑杆上端在铰链坐标 (120, 10)）、`STRUT_DROP = 48.0`（铰链轴高出撑杆下端销轴的距离）、`STRUT_LEN = 140.0`、`PROTRUDE_MAX = 17.0`
  - `worm_lead_angle() -> float`：度，`atan(WORM_MODULE·π/(π·WORM_PITCH_D))`
  - `screw_lead_angle() -> float`：度，按螺纹中径 `SCREW_D − 0.5·SCREW_LEAD` 算
  - `nut_y(tilt_deg) -> float`：转盘坐标下螺母销轴的 y。按 v2 `peg_s` 的公式，用本文件的 `STRUT_LB`、`STRUT_TOP_Z`、`STRUT_DROP`、`STRUT_LEN` 计算
  - `yaw_turns(yaw_deg) -> float`：`yaw/(360/WHEEL_TEETH)`
  - `tilt_turns(tilt_deg) -> float`：`(nut_y(tilt) − nut_y(0))/SCREW_LEAD`

- [ ] **Step 1: 写失败的测试**

```python
def test_self_locking_lead_angles():
    assert worm_lead_angle() <= 6.0
    assert screw_lead_angle() <= 6.0

def test_handwheel_turns_within_20():
    assert abs(yaw_turns(YAW_MAX)) * 2 <= 20
    assert abs(tilt_turns(TILT_MAX)) <= 20

def test_nut_travel_matches_v2_geometry():
    assert nut_y(0) == pytest.approx(-7.4, abs=0.1)
    assert nut_y(40) == pytest.approx(41.2, abs=0.1)
```

- [ ] **Step 2:** 运行 `pytest tests/test_foil_v3.py -q`。预期失败，报 ImportError。
- [ ] **Step 3:** 实现上面的常量和 5 个函数。在文件头注释里写清楚两个范围是怎么来的：正南需要左右 41.3°、俯仰 24.3°，朝向偏 15° 需要 47.5°、32°。
- [ ] **Step 4:** 运行测试，预期 3 passed。black 格式化后提交：`feat(v3): constants, lead angles, handwheel turns`。

### Task 2: 蜗杆、蜗轮和左右手轮

**Files:** Modify `foil_reflector_bracket_v3.py`、`tests/test_foil_v3.py`

**Interfaces:**
- Produces：
  - `make_worm_wheel() -> trimesh.Trimesh`：转盘坐标下，轴为 z，齿宽中面在 z = 0。
  - `make_worm(with_wheel=True) -> trimesh.Trimesh`：蜗杆局部坐标轴为 +y。啮合段中心在 y = 0，手轮在 −y 端，轴心在 x = z = 0。
  - `WHEEL_FACE = 8.0`
  - `WORM_HANDWHEEL_D = 60.0`、`WORM_HANDWHEEL_T = 6.0`
  - `worm_phase(yaw_deg) -> float`：蜗杆绕自身轴转过的弧度，等于 `2π·yaw_turns(yaw)`，符号与蜗轮转向一致。
  - `place_worm_for_test(yaw_deg) -> trimesh.Trimesh`：返回已摆到转盘坐标的蜗杆。啮合点在 x = WORM_AXIS_X、y = 0，相位为 `worm_phase(yaw)`。

- [ ] **Step 1: 写失败的测试**

```python
@pytest.mark.parametrize("yaw", [-50, -42.7, -7.3, 0, 13.1, 36.5, 50])
def test_worm_meshes_any_angle(yaw):
    wheel = make_worm_wheel().apply_transform(rot_z(yaw))
    worm = place_worm_for_test(yaw)
    assert wheel.intersection(worm).volume < 0.5          # 不干涉
    # 啮合：蜗杆螺纹外包络伸进蜗轮齿圈至少 0.8 倍模数
    assert WORM_AXIS_X - worm_outer_r() < WHEEL_PITCH_R + WORM_MODULE - 0.8 * WORM_MODULE

def test_wheel_and_worm_printable():
    for m in (make_worm_wheel(), make_worm()):
        assert m.is_watertight and max(m.extents) <= 180
```

`rot_z(deg)` 是测试文件里的小工具。`worm_outer_r()` 返回蜗杆螺纹外半径，在实现里定义并导出。

- [ ] **Step 2:** 运行测试，预期失败。
- [ ] **Step 3:** 实现。
  - **蜗轮**：60 齿，齿形取直齿条（梯形）展成的轮廓。用 shapely 生成 2D 截面，再用 `manifold3d.Manifold.extrude(..., twist_degrees=WHEEL_FACE·tan(λ)/WHEEL_PITCH_R 换算成度)` 拉出，λ 为蜗杆螺旋角。
  - **蜗杆**：调用 v2 的 `_threaded_cylinder(length, r_major, depth, pitch)`，参数取 `pitch = π·WORM_MODULE`、`r_major = WORM_PITCH_D/2 + WORM_MODULE`、`depth = 2.25·WORM_MODULE`。
  - **手轮**：盘面带防滑凹槽，与蜗杆轴打成一体，打印时手轮盘面贴平台、蜗杆竖立。
  - 如果某个角度出现干涉，先加大齿侧隙（给 0.25 mm 起步），不要改模数。
- [ ] **Step 4:** 运行测试，预期通过。提交：`feat(v3): worm wheel, worm with handwheel`。

### Task 3: 新挂钩和转盘

**Files:** Modify `foil_reflector_bracket_v3.py`、`tests/test_foil_v3.py`

**Interfaces:**
- Consumes：Task 2 的 `make_worm_wheel`、`place_worm_for_test`、`WORM_AXIS_X`。从 v2 导入 `make_thread_hole_cutter`、`make_clamp_knob`、`CLAMP_Z`、`INNER_LEG_Y`、`INNER_LEG`、`BAR_THICKNESS`、`HOOK_CAVITY`、`SHELF_TOP`、`YAW_AXIS_Y`。
- Produces：
  - `build_hook() -> Trimesh`：装配坐标。
  - `build_disc() -> Trimesh`：转盘坐标，蜗轮在下，顶面在 `DISC_TOP`。
  - `make_disc_bolt() -> Trimesh`：从托架下面往上拧进转盘的台阶螺丝。
  - `DISC_TOP: float`
  - `WORM_Z: float`：蜗杆轴高，等于蜗轮齿宽中面的高度。
  - `worm_local_to_assembly() -> np.ndarray`：4×4 矩阵。
  - `YAW_STOP_DEG = 50`

- [ ] **Step 1: 写失败的测试**

```python
@pytest.mark.parametrize("t", [54, 55, 57])
def test_hook_fits_bar_and_wheel_stays_inside(t):
    hook, bar, screw = build_clamp_check(t)        # v3 版，签名同 v2
    assert hook.intersection(bar).volume < 1e-3
    assert screw.bounds[0][1] >= (55 - t) - PROTRUDE_MAX - 1e-6
    worm = make_worm().apply_transform(worm_local_to_assembly())
    assert worm.bounds[0][1] >= -PROTRUDE_MAX

@pytest.mark.parametrize("yaw", range(-50, 51, 10))
def test_disc_turns_without_hitting_hook(yaw):
    disc = build_disc().apply_transform(yaw_matrix(yaw))
    assert disc.intersection(build_hook()).volume < 0.5

def test_yaw_stops_at_50():
    hook = build_hook()
    for y in (-51.5, 51.5):
        assert build_disc().apply_transform(yaw_matrix(y)).intersection(hook).volume > 1
    for y in (-49, 49):
        assert build_disc().apply_transform(yaw_matrix(y)).intersection(hook).volume < 0.5

def test_disc_retained():
    lifted = build_disc().apply_translation([0, 0, 0.5]).apply_transform(yaw_matrix(0))
    bolt = place_disc_bolt()                       # 螺丝随转盘，装配坐标
    assert bolt.apply_translation([0, 0, 0.5]).intersection(build_hook()).volume > 0.1
```

`yaw_matrix` 用 v2 的 `_yaw_matrix`，在 v3 里导出为 `yaw_matrix`。`place_disc_bolt()` 返回装配坐标下的螺丝。

- [ ] **Step 2:** 运行测试，预期失败。
- [ ] **Step 3:** 实现。
  - **挂钩**：照 v2 `build_hook` 的轮廓挤出方式写，不导入它，因为它带端面齿和竖直螺纹孔。托架顶面平整，转向轴处开台阶螺丝的通孔。在 x ≈ 53 一侧加蜗杆托架，在两处托住蜗杆：一处在 y ≈ 2，一处紧挨啮合点 y ≈ 95～125。托架上有 ±50° 的限位挡块。
  - **托架的打印**：挂钩仍侧放打印。蜗杆托架上的轴孔顶部做泪滴形，或者开口朝上、用卡扣盖住，二选一。
  - **转盘**：中间凸台带 M12 内螺纹，给台阶螺丝用。螺丝头在托架下面，和托架底面留 0.3 mm 间隙。转盘上有一个凸块碰限位挡块。转盘下面的弹性垫圈直接做在托架顶面上：3 片悬臂，压缩量约 0.4 mm。
  - **`build_clamp_check(t)`**：照 v2 写一个 v3 版。
- [ ] **Step 4:** 运行测试，预期通过。提交：`feat(v3): hook with integrated worm cradle, disc with retained bolt`。

### Task 4: 转盘座、丝杆和螺母滑块

**Files:** Modify `foil_reflector_bracket_v3.py`、`tests/test_foil_v3.py`

**Interfaces:**
- Consumes：`DISC_TOP`、`nut_y`、`SCREW_D`、`SCREW_LEAD`、`worm_local_to_assembly`。从 v2 导入 `make_thread_hole_cutter`、`make_hinge_pin`、`LUG_X`、`LUG_T`。
- Produces：
  - `HINGE_Z: float`、`PIVOT_Z = HINGE_Z − STRUT_DROP`
  - `build_seat() -> Trimesh`：转盘坐标。转盘和转盘座可以合成一件，合成时 `build_disc` 返回合体件、`build_seat` 返回空 mesh，并在注释里写明。
  - `make_lead_screw() -> Trimesh`：轴为 +y，手轮在 −y 端。
  - `place_lead_screw(tilt) -> Trimesh`：转盘坐标。
  - `build_nut_slider() -> Trimesh`、`make_nut_insert() -> Trimesh`
  - `place_nut(tilt) -> Trimesh`：转盘坐标，滑块和螺母一起，销轴中心在 (0, nut_y(tilt), PIVOT_Z)。
  - `TILT_HANDWHEEL_D: float`、`TILT_HANDWHEEL_Y: float`（转盘坐标，负值）

- [ ] **Step 1: 写失败的测试**

```python
@pytest.mark.parametrize("tilt", [0, 10, 20, 30, 40])
def test_nut_rides_screw_without_clash(tilt):
    seat, screw, nut = build_seat(), place_lead_screw(tilt), place_nut(tilt)
    assert seat.intersection(nut).volume < 0.5
    assert screw.intersection(nut).volume < 0.5     # 螺纹有间隙
    assert seat.intersection(screw).volume < 0.5

def test_nut_cannot_spin_in_guide():
    nut = place_nut(20).apply_transform(rot_about_y_axis_through_screw(5))
    assert build_seat().intersection(nut).volume > 1

@pytest.mark.parametrize("yaw", [-50, 50])
def test_seat_and_tilt_wheel_clear_worm(yaw):
    worm = make_worm().apply_transform(worm_local_to_assembly())
    for part in (build_seat(), place_lead_screw(40), place_lead_screw(0)):
        assert part.apply_transform(yaw_matrix(yaw)).intersection(worm).volume < 0.5

def test_seat_sweep_clears_worm_every_5deg():
    worm = make_worm().apply_transform(worm_local_to_assembly())
    for yaw in range(-50, 51, 5):
        assert build_seat().apply_transform(yaw_matrix(yaw)).intersection(worm).volume < 0.5
```

`rot_about_y_axis_through_screw(deg)` 是测试工具：绕丝杆轴线（x = 0，z = 丝杆轴高）转。

- [ ] **Step 2:** 运行测试，预期失败。
- [ ] **Step 3:** 实现。
  - **丝杆**：调用 `_threaded_cylinder`，参数 `pitch = SCREW_LEAD`、`r_major = SCREW_D/2`、`depth = 0.5·SCREW_LEAD`。螺母内螺纹用同一函数放大 0.3 mm 径向间隙。螺母长 16 mm，做成方块，插进滑块。
  - **丝杆轴高**：在 PIVOT_Z 或它下方，由实现定。
  - **俯仰手轮**：Ø36 左右，位置 `TILT_HANDWHEEL_Y ≈ −28`。到 ±50° 时 x 约 ±21，必须让开蜗杆，蜗杆内缘在 x ≈ 43.5。
  - **转盘座**：在半径 > 42 的环带内，底面要高于蜗杆顶 `WORM_Z + worm_outer_r() + 0.5`。耳板留在 x = ±40，按 `make_hinge_pin` 开孔。
- [ ] **Step 4:** 运行测试，预期通过。提交：`feat(v3): seat, printed lead screw, replaceable nut slider`。

### Task 5: 板托撑杆一体件

**Files:** Modify `foil_reflector_bracket_v3.py`、`tests/test_foil_v3.py`

**Interfaces:**
- Consumes：`HINGE_Z`、`PIVOT_Z`、`nut_y`、`BOARD_SETBACK`、`STRUT_LB`、`STRUT_TOP_Z`、`STRUT_LEN`、`place_nut`。从 v2 导入 `KNUCKLE_R`、`TRAY_T`、`BOARD_SIZE`、`BOARD_THICK`。
- Produces：
  - `build_tray_strut() -> list[Trimesh]`：[板托, 撑杆]，铰链坐标，按打印折叠状态。
  - `tilt_matrix(tilt) -> ndarray`：铰链坐标转转盘坐标。
  - `strut_matrix(tilt) -> ndarray`：撑杆从打印折叠状态到工作状态。
  - `board_mesh() -> Trimesh`：铰链坐标，内边离铰链轴 `BOARD_SETBACK`。

- [ ] **Step 1: 写失败的测试**

```python
@pytest.mark.parametrize("tilt", [0, 10, 20, 30, 40])
def test_strut_reaches_nut(tilt):
    # 撑杆上端在板托套管里，下端的环中心正好在螺母销轴上
    top, ring = strut_ends(tilt)                    # 转盘坐标
    assert ring == pytest.approx([0, nut_y(tilt), PIVOT_Z], abs=0.05)

def test_strut_ring_captive():
    ring = place_strut(20)
    up = ring.copy().apply_translation([0, 0, 1.0])
    assert up.intersection(place_nut(20)).volume > 0.1   # 往上抬 1 mm 就顶住
    side = ring.copy().apply_translation([3.0, 0, 0])
    assert side.intersection(place_nut(20)).volume > 0.1  # 左右窜 3 mm 就顶住

def test_tray_strut_fits_bed_and_turns():
    tray, strut = build_tray_strut()
    both = trimesh.util.concatenate([tray, strut])
    assert max(both.extents[:2]) <= 180
    assert tray.intersection(strut).volume < 1e-3       # 一体打印后能转
```

`strut_ends(tilt)` 和 `place_strut(tilt)` 在实现里定义并导出。

- [ ] **Step 2:** 运行测试，预期失败。
- [ ] **Step 3:** 实现。
  - **板托**：照 v2 `build_tray` 的套管和关节写法写，关节对准 x = ±40 的耳板。
  - **撑杆**：两条腿上端在 x ≈ ±25，接套管里的横梁；往下收拢到 x = 0，下端是一个套在滑块销轴上的环，环宽约 16 mm。
  - **环的装配**：两种做法选一种。一是一体打印后从侧面把销轴插进去，销轴是独立小件，带卡扣头；二是环开口卡上去。要求满足 `test_strut_ring_captive`，在注释里写明选了哪种。
  - 板托加撑杆折叠后要放进 180 mm 平台。必要时缩短板托平板，平板只要从 31 mm 伸到 135 mm 左右就够托住套管。
- [ ] **Step 4:** 运行测试，预期通过。提交：`feat(v3): one-piece tray and A-frame strut on the nut`。

### Task 6: 整机装配与全范围检查

**Files:** Modify `foil_reflector_bracket_v3.py`、`tests/test_foil_v3.py`

**Interfaces:**
- Consumes：前面所有的 `build_*` 和 `place_*`。
- Produces：`assemble(yaw_deg=0.0, tilt_deg=20.0, bar_thickness=55.0) -> dict[str, Trimesh]`，返回装配坐标下的零件。键为：`hook`、`bar`、`worm`、`disc`、`disc_bolt`、`seat`、`lead_screw`、`nut`、`tray`、`strut`、`board`、`hinge_pins`、`clamp_knob`。

- [ ] **Step 1: 写失败的测试**

```python
GRID = [(y, t) for y in range(-50, 51, 10) for t in range(0, 41, 10)] + [(-50, 40), (50, 40), (47.5, 32)]

@pytest.mark.parametrize("yaw,tilt", GRID)
def test_full_range_no_clash(yaw, tilt):
    p = assemble(yaw, tilt)
    names = [k for k in p if k != "bar"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if (a, b) in MATING:   # 本来就接触的配合对，例如 (lead_screw, nut)
                continue
            assert p[a].intersection(p[b]).volume < 0.5, (a, b)

@pytest.mark.parametrize("yaw,tilt", GRID)
@pytest.mark.parametrize("t", [54, 55, 57])
def test_board_clears_screen(yaw, tilt, t):
    p = assemble(yaw, tilt, t)
    assert p["board"].bounds[0][1] - screen_y(t) >= 20.0

@pytest.mark.parametrize("yaw,tilt", GRID)
def test_nothing_protrudes_past_17mm(yaw, tilt):
    p = assemble(yaw, tilt)
    lo = min(m.bounds[0][1] for k, m in p.items() if k not in ("bar", "board"))
    assert lo >= -PROTRUDE_MAX - 1e-6
```

- [ ] **Step 2:** 运行测试，预期失败。
- [ ] **Step 3:** 实现 `assemble`。定义测试用的 `MATING` 集合，只放真正的配合对：螺纹配合、销轴与环、蜗杆与蜗轮（蜗杆与蜗轮已由 Task 2 单独检查）。网格测试太慢时，先用包围盒排除不相邻的零件对。
- [ ] **Step 4:** 运行测试，预期通过。如果有失败，回到对应零件的 Task 改尺寸，不要放宽测试阈值。提交：`feat(v3): assembly and full-range checks`。

### Task 7: 打印件导出和打印检查

**Files:** Modify `foil_reflector_bracket_v3.py`、`tests/test_foil_v3.py`

**Interfaces:**
- Consumes：`tests/printcheck.py`，以及前面所有零件。
- Produces：
  - `print_parts() -> dict[str, Trimesh]`：已摆好打印朝向。键为：`hook`、`disc`（如果和转盘座合体就是合体件）、`seat`（不合体时才有）、`disc_bolt`、`worm`、`lead_screw`、`nut_slider`、`nut_insert`、`tray_strut`，加上 `strut_pin`（如果 Task 5 选了插销做法）。
  - `PRINT_COUNT`
  - `main()`：导出到 `output/foil_bracket_v3/`，含 `assembly.stl`。

- [ ] **Step 1: 写失败的测试**

```python
def test_print_parts_fit_and_solid():
    for name, m in print_parts().items():
        assert m.is_watertight, name
        assert max(m.extents[:2]) <= 180 and m.extents[2] <= 180, name

def test_print_parts_no_floating():
    for name, m in print_parts().items():
        assert floating_floor_area(m) < 1.0, name
        assert floating_islands(m) == [], name

def test_no_side_cantilever():
    # 逐层切片：某层截面里有一块，在它下面 2 mm 内没有材料托着，并且离平台 > 0.5 mm
    for name, m in print_parts().items():
        assert side_cantilevers(m) == [], name
```

`side_cantilevers(m)` 写在 `tests/printcheck.py` 里。它的检查逻辑和 `floating_islands` 不同：`floating_islands` 只看相邻两层，这里要回溯 2 mm，判断一块截面下方是不是全空。用 v2 的旧 `tray_strut`（a0704f7 之前的版本）手工确认它能报出那根侧向短销：在测试里构造一根水平、居中在 8 mm 腿上的 Ø6 圆柱作为反例，断言能被检出。

- [ ] **Step 2:** 运行测试，预期失败。
- [ ] **Step 3:** 实现 `print_parts`、`PRINT_COUNT` 和 `main`。在文件头注释里写出零件清单，并注明复用 v2 的 `knob_clamp` 和 `hinge_pin` ×2，这几件不用重打。
- [ ] **Step 4:** 运行 `PYTHONPATH=. .venv/bin/python -m pytest tests/ -q`。预期 v2 和 v3 的测试全部通过，ztz99a 的 8 个原有失败不变。然后运行 `.venv/bin/python foil_reflector_bracket_v3.py`，每个零件都打印出 `watertight=True`。
- [ ] **Step 5:** 在 spec 末尾加"实现记录"一段，写明 Task 3 托架的轴孔做法、Task 4 转盘和转盘座是否合体、Task 5 环的装配方式，以及风载估算结论。在 `memory/foil-bracket-site-constraints.md` 补一行进度。提交：`feat(v3): print parts export and printability checks`。
