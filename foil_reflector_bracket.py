"""
阳台铝箔反光板支架

挂在竖直扁铁栏杆上，托住贴铝箔的 KT 板，可左右转向 + 上下俯仰。
两个转轴都用端面齿盘（每 10° 一格）+ 打印旋钮螺丝锁紧，全部零件可打印。
设计文档：docs/superpowers/specs/2026-11-25-foil-reflector-bracket-design.md
"""

import numpy as np
import trimesh

# ===== 用户参数 =====
BAR_THICKNESS = 55.0  # 栏杆横杆（方钢）前后厚度，用户实测 5.5 cm

# ===== 打印螺纹 =====
THREAD_MAJOR = 12.0  # 螺纹大径
THREAD_PITCH = 2.5  # 螺距
THREAD_DEPTH_RATIO = 0.6  # 牙深 = 0.6 × 螺距
THREAD_CLEARANCE = 0.3  # 内螺纹径向间隙
ROOF_HALF_ANGLE = 70.0  # 水平螺纹孔顶部去牙的半角（两侧各 70°，留下 220° 的牙）

# ===== 端面齿盘 =====
GEAR_TEETH = 36  # 每 10° 一齿
GEAR_R_IN = 11.0  # 内圈齿距 ≥ 1.9 mm，0.4 喷嘴打得出
GEAR_R_OUT = 19.0
TOOTH_HEIGHT = 2.6  # 外圈齿高；齿高与半径成正比（Hirth 齿），各半径齿面角相同
TOOTH_TIP_FRAC = 0.06  # 齿尖/齿谷平台各占齿距的比例

# ===== 旋钮 =====
KNOB_D = 32.0
KNOB_H = 10.0
KNOB_GRIPS = 12  # 防滑凹槽数


def _thread_profile(u):
    """单个螺距内的牙型（0~1），60° 牙型，牙顶/牙底各留平台"""
    flat = 0.155
    rise = 0.5 - flat
    u = np.mod(u, 1.0)
    f = np.zeros_like(u)
    up = (u >= flat) & (u < 0.5)
    f[up] = (u[up] - flat) / rise
    f[(u >= 0.5) & (u < 0.5 + flat)] = 1.0
    down = u >= 0.5 + flat
    f[down] = 1.0 - (u[down] - 0.5 - flat) / rise
    return f


def _threaded_cylinder(length, r_major, depth, pitch, tip_chamfer=0.0):
    """参数化生成沿 +z 的螺纹圆柱，半径 r(θ, z) 随牙型变化"""
    n_theta = 72
    n_z = max(int(np.ceil(length / (pitch / 16))), 2)
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    z = np.linspace(0, length, n_z + 1)
    tt, zz = np.meshgrid(theta, z)
    r_min = r_major - depth
    rr = r_min + depth * _thread_profile((zz - pitch * tt / (2 * np.pi)) / pitch)
    if tip_chamfer > 0:
        # 顶端倒角，方便拧入
        rr = np.minimum(rr, r_min + tip_chamfer + (length - zz))
        rr = np.maximum(rr, r_min)
    verts = np.column_stack(
        [(rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel(), zz.ravel()]
    )
    faces = []
    for i in range(n_z):
        for j in range(n_theta):
            a = i * n_theta + j
            b = i * n_theta + (j + 1) % n_theta
            c = a + n_theta
            d = b + n_theta
            faces += [[a, b, d], [a, d, c]]
    # 上下封口：中心点扇形
    bottom = len(verts)
    top = bottom + 1
    verts = np.vstack([verts, [0, 0, 0], [0, 0, length]])
    for j in range(n_theta):
        k = (j + 1) % n_theta
        faces.append([bottom, k, j])
        faces.append([top, n_z * n_theta + j, n_z * n_theta + k])
    mesh = trimesh.Trimesh(verts, np.array(faces), process=True)
    mesh.fix_normals()
    return mesh


def make_thread_rod(length, major_d=THREAD_MAJOR, pitch=THREAD_PITCH):
    """外螺纹杆，沿 +z，底面 z=0"""
    return _threaded_cylinder(
        length, major_d / 2, THREAD_DEPTH_RATIO * pitch, pitch, tip_chamfer=0.8
    )


def make_thread_hole_cutter(length, roof_dir=None):
    """挖内螺纹用的刀具：外螺纹径向放大 THREAD_CLEARANCE。

    roof_dir：孔水平打印时，刀具局部 xy 平面里朝打印“上方”的方向。
    给出时在孔顶加泪滴形屋顶，去掉顶部 2×ROOF_HALF_ANGLE 的牙，避免牙尖悬空（浮空区域）。
    """
    r = THREAD_MAJOR / 2 + THREAD_CLEARANCE
    cutter = _threaded_cylinder(
        length, r, THREAD_DEPTH_RATIO * THREAD_PITCH, THREAD_PITCH
    )
    if roof_dir is None:
        return cutter
    from shapely.geometry import Polygon

    u = np.array(roof_dir, float) / np.linalg.norm(roof_dir)
    v = np.array([-u[1], u[0]])
    # 轮廓：±ROOF_HALF_ANGLE 的整扇形 ∪ 45° 切线尖顶（标准泪滴孔，尖顶在 r·√2）
    half = np.radians(ROOF_HALF_ANGLE)

    def at(a):
        return r * (np.cos(a) * u + np.sin(a) * v)

    arc = [at(a) for a in np.linspace(half, np.pi / 4, 12)]
    arc2 = [at(-a) for a in np.linspace(np.pi / 4, half, 12)]
    roof = Polygon([(0, 0)] + arc + [r * np.sqrt(2) * u] + arc2)
    roof = trimesh.creation.extrude_polygon(roof, length)
    return trimesh.boolean.union([cutter, roof])


def make_face_gear(
    r_in=GEAR_R_IN, r_out=GEAR_R_OUT, teeth=GEAR_TEETH, height=TOOTH_HEIGHT
):
    """朝 +z 的 Hirth 端面齿环：外圈齿谷在 z=0、齿尖在 z=height。

    齿尖线和齿谷线都指向轴线上 z=height/2 的一点，齿高与半径成正比，
    所以每个半径的齿形相似、齿面角一致；两片翻转相对、错开半齿即可啮合。
    下方带 1 mm 底座便于与零件合并。
    """
    step = 2 * np.pi / teeth
    flat = TOOTH_TIP_FRAC * step / 2  # 齿尖/齿谷平台半角
    z_pitch = height / 2

    def z_at(r, sign):
        return z_pitch + sign * height / 2 * r / r_out

    eps = np.radians(0.2)  # 相邻齿在齿谷平台处略重叠，保证合并后流形
    parts = []
    for i in range(teeth):
        a0, a1 = i * step, (i + 1) * step
        am = (i + 0.5) * step

        def section(r):
            # 齿形截面（角度, z），逆时针；齿谷平台边缘与对面齿尖平台等宽才能贴合
            zv, zt = z_at(r, -1), z_at(r, +1)
            pts = [
                (a0 - eps, -1.0),
                (a1 + eps, -1.0),
                (a1 + eps, zv),
                (a1 - flat, zv),
                (am + flat, zt),
                (am - flat, zt),
                (a0 + flat, zv),
                (a0 - eps, zv),
            ]
            return [[r * np.cos(a), r * np.sin(a), z] for a, z in pts]

        parts.append(_loft(section(r_in), section(r_out)))
    return trimesh.boolean.union(parts)


def _loft(inner, outer):
    """两个顶点一一对应的凸多边形之间的直纹实体"""
    n = len(inner)
    verts = np.array(inner + outer)
    faces = []
    for j in range(n):
        k = (j + 1) % n
        faces += [[j, k, n + k], [j, n + k, n + j]]
    for j in range(1, n - 1):
        faces.append([0, j + 1, j])
        faces.append([n, n + j, n + j + 1])
    mesh = trimesh.Trimesh(verts, np.array(faces), process=True)
    mesh.fix_normals()
    return mesh


def make_knob_screw(shank_length, knob_d=KNOB_D):
    """旋钮螺丝：旋钮头在下（z∈[0, KNOB_H]），螺纹杆向 +z 伸出 shank_length"""
    knob = trimesh.creation.cylinder(radius=knob_d / 2, height=KNOB_H, sections=96)
    knob.apply_translation([0, 0, KNOB_H / 2])
    grips = []
    for i in range(KNOB_GRIPS):
        a = 2 * np.pi * i / KNOB_GRIPS
        g = trimesh.creation.cylinder(radius=3.0, height=KNOB_H + 2, sections=32)
        g.apply_translation(
            [knob_d / 2 * np.cos(a), knob_d / 2 * np.sin(a), KNOB_H / 2]
        )
        grips.append(g)
    knob = trimesh.boolean.difference([knob, trimesh.boolean.union(grips)])
    rod = make_thread_rod(shank_length + 1)
    rod.apply_translation([0, 0, KNOB_H - 1])
    return trimesh.boolean.union([knob, rod])


# ===== 转向块 / 托盘 =====
CLEAR_HOLE_D = THREAD_MAJOR + 2 * THREAD_CLEARANCE + 0.4  # 螺丝通孔
YAW_BASE = 40.0  # 转向块底座边长
YAW_BASE_H = 12.0
YAW_TAB_X0 = 22.0  # 转向块耳板起点（x）
TAB_THICK = 14.0
TAB_RADIUS = 20.0  # 耳板圆头半径
TILT_AXIS_Z = 78.0  # 俯仰轴高度（相对转向块底面）；45° 俯仰时 30×30 板的低边要高过扁铁
GEAR_ENGAGE = TOOTH_HEIGHT + 0.15  # 啮合时两齿盘安装面距离（齿面留 0.15 轴向间隙）
TILT_FACE_X = YAW_TAB_X0 + TAB_THICK + GEAR_ENGAGE  # 托盘耳板齿盘基面
TRAY_HEIGHT = 32.0  # 俯仰轴到托盘板底
TRAY_SPAN = 150.0
TRAY_ARM_W = 25.0
TRAY_THICK = 4.0

_X_TO_Z = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])  # +z → +x


def _box(x0, x1, y0, y1, z0, z1):
    b = trimesh.creation.box(extents=[x1 - x0, y1 - y0, z1 - z0])
    b.apply_translation([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])
    return b


def _x_cylinder(radius, x0, x1, z, sections=96):
    """沿 x 轴、过 (y=0, z) 的圆柱"""
    c = trimesh.creation.cylinder(radius=radius, height=x1 - x0, sections=sections)
    c.apply_transform(_X_TO_Z)
    c.apply_translation([(x0 + x1) / 2, 0, z])
    return c


def build_yaw_block():
    """转向块：底面朝下齿盘 + 竖直通孔；耳板 +x 面俯仰齿盘 + 沿 x 内螺纹孔"""
    half = YAW_BASE / 2
    x1 = YAW_TAB_X0 + TAB_THICK
    base = _box(-half, x1, -half, half, TOOTH_HEIGHT, YAW_BASE_H)
    # 底面齿：齿尖朝下，落在 z=0
    yaw_gear = make_face_gear()
    yaw_gear.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    # 错开半齿，与挂钩平台齿盘啮合
    yaw_gear.apply_transform(
        trimesh.transformations.rotation_matrix(np.pi / GEAR_TEETH, [0, 0, 1])
    )
    yaw_gear.apply_translation([0, 0, TOOTH_HEIGHT])
    # 耳板：矩形 + 绕俯仰轴的圆头
    tab = trimesh.boolean.union(
        [
            _box(YAW_TAB_X0, x1, -TAB_RADIUS, TAB_RADIUS, TOOTH_HEIGHT, TILT_AXIS_Z),
            _x_cylinder(TAB_RADIUS, YAW_TAB_X0, x1, TILT_AXIS_Z),
        ]
    )
    tilt_gear = make_face_gear()
    tilt_gear.apply_transform(_X_TO_Z)
    tilt_gear.apply_translation([x1, 0, TILT_AXIS_Z])
    block = trimesh.boolean.union([base, yaw_gear, tab, tilt_gear])
    # 竖直通孔（转向螺丝）
    hole = trimesh.creation.cylinder(
        radius=CLEAR_HOLE_D / 2, height=YAW_BASE_H * 3, sections=64
    )
    # 沿 x 内螺纹孔（俯仰螺丝）
    # 侧放打印时局部 +y 朝上
    cutter = make_thread_hole_cutter(TAB_THICK + TOOTH_HEIGHT + 4, roof_dir=(0, 1))
    cutter.apply_transform(_X_TO_Z)
    cutter.apply_translation([YAW_TAB_X0 - 2, 0, TILT_AXIS_Z])
    return trimesh.boolean.difference([block, hole, cutter])


def build_tray():
    """托盘：十字板（粘 KT 板）+ 下伸耳板，耳板 -x 面齿盘与转向块啮合"""
    x0, x1 = TILT_FACE_X, TILT_FACE_X + TAB_THICK
    cx = x0 + TAB_THICK / 2
    z_plate = TILT_AXIS_Z + TRAY_HEIGHT
    half = TRAY_SPAN / 2
    plate = trimesh.boolean.union(
        [
            _box(cx - half, cx + half, -TRAY_ARM_W / 2, TRAY_ARM_W / 2, 0, 1),
            _box(cx - TRAY_ARM_W / 2, cx + TRAY_ARM_W / 2, -half, half, 0, 1),
        ]
    )
    plate.apply_scale([1, 1, TRAY_THICK])
    plate.apply_translation([0, 0, z_plate])
    tab = trimesh.boolean.union(
        [
            _box(x0, x1, -TAB_RADIUS, TAB_RADIUS, TILT_AXIS_Z, z_plate + 1),
            _x_cylinder(TAB_RADIUS, x0, x1, TILT_AXIS_Z),
        ]
    )
    # 齿朝 -x，并错开半齿，与转向块齿盘啮合
    gear = make_face_gear()
    gear.apply_transform(_X_TO_Z)
    gear.apply_transform(
        trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1])
    )  # 翻到朝 -x
    gear.apply_transform(
        trimesh.transformations.rotation_matrix(np.pi / GEAR_TEETH, [1, 0, 0])
    )
    gear.apply_translation([x0, 0, TILT_AXIS_Z])
    tray = trimesh.boolean.union([plate, tab, gear])
    hole = _x_cylinder(CLEAR_HOLE_D / 2, x0 - 5, x1 + 5, TILT_AXIS_Z, sections=64)
    return trimesh.boolean.difference([tray, hole])


# ===== 挂钩 =====
GAP_CLEARANCE = 2.0  # 开口比扁铁厚出的余量：实测厚度偏厚 2 mm 内仍放得进
CLAMP_TOLERANCE = 2.0  # 实测厚度偏薄 2 mm 内，顶紧螺丝仍够得着
CLAMP_KNOB_D = 22.0  # 顶紧旋钮小一号，斜撑下留出更多行程
HOOK_WIDTH = 60.0  # 沿扁铁方向的宽度
HOOK_WALL = 6.0
HOOK_LEG = 50.0  # 腿向下长度
SHELF_TOP = 6.0  # 平台顶面高度（扁铁顶面 z=0）
SHELF_THICK = 15.0
YAW_HOLE_DEPTH = 15.0
CLAMP_Z = -33.0  # 顶紧螺丝高度（旋钮上沿要避开平台底面）


def YAW_AXIS_Y(bar_thickness=BAR_THICKNESS):
    """转向轴到扁铁后表面的距离"""
    return bar_thickness + GAP_CLEARANCE + 25.0


def _brace_y(gap, z):
    """45° 斜撑外表面在高度 z 处的 y"""
    return gap + HOOK_WALL + (z + HOOK_LEG)


# 顶紧螺丝长度：旋钮上沿离斜撑 1 mm 时，螺丝尖能顶到比标称薄 CLAMP_TOLERANCE 的扁铁
CLAMP_SHANK = (
    _brace_y(0, CLAMP_Z + CLAMP_KNOB_D / 2) + 1 + GAP_CLEARANCE + CLAMP_TOLERANCE
)


def _clamp_hole_len(gap):
    return _brace_y(gap, CLAMP_Z + THREAD_MAJOR / 2) - gap + 4


def _clamp_cutter_origin_y(gap):
    """顶紧螺纹孔刀具局部 z=0 所在的 y（刀具沿 -y 方向）"""
    return gap + _clamp_hole_len(gap) - 2


def build_hook(bar_thickness=BAR_THICKNESS):
    """倒 U 挂钩：扁铁顶面 z=0、后表面 y=0，沿 x 挤出；前侧平台带转向齿盘"""
    from shapely.geometry import Polygon

    g = bar_thickness + GAP_CLEARANCE
    w = HOOK_WALL
    shelf_bot = SHELF_TOP - SHELF_THICK
    shelf_end = g + 50.0
    # 45° 斜撑：从前腿底部到平台底面
    brace_top_y = _brace_y(g, shelf_bot)
    profile = Polygon(
        [
            (-w, -HOOK_LEG),
            (0, -HOOK_LEG),
            (0, 0),
            (g, 0),
            (g, -HOOK_LEG),
            (g + w, -HOOK_LEG),
            (brace_top_y, shelf_bot),
            (shelf_end, shelf_bot),
            (shelf_end, SHELF_TOP),
            (-w, SHELF_TOP),
        ]
    )
    hook = trimesh.creation.extrude_polygon(profile, HOOK_WIDTH)
    # 轮廓 (y, z) + 挤出方向 → 装配坐标 (x, y, z)
    hook.apply_transform(
        np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    )
    hook.apply_translation([-HOOK_WIDTH / 2, 0, 0])
    axis_y = YAW_AXIS_Y(bar_thickness)
    gear = make_face_gear()
    gear.apply_translation([0, axis_y, SHELF_TOP])
    hook = trimesh.boolean.union([hook, gear])
    # 转向螺丝：竖直盲孔内螺纹
    # 侧放打印时局部 +x 朝上（两个螺纹孔都是）
    yaw_cutter = make_thread_hole_cutter(
        YAW_HOLE_DEPTH + TOOTH_HEIGHT + 2, roof_dir=(1, 0)
    )
    yaw_cutter.apply_translation(
        [0, axis_y, SHELF_TOP + TOOTH_HEIGHT + 1 - yaw_cutter.bounds[1][2]]
    )
    # 顶紧螺丝：水平贯穿斜撑，沿 +y 方向（从外侧拧入）
    clamp_len = _clamp_hole_len(g)
    clamp_cutter = make_thread_hole_cutter(clamp_len, roof_dir=(1, 0))
    clamp_cutter.apply_transform(
        trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    )  # +z → -y
    clamp_cutter.apply_translation([0, _clamp_cutter_origin_y(g), CLAMP_Z])
    return trimesh.boolean.difference([hook, yaw_cutter, clamp_cutter])


# ===== 装配 / 导出 =====
TILT_MIN, TILT_MAX, YAW_MAX = -30, 40, 60  # 齿盘每 10° 一格，极限落在格上


def build_bar_clamp_check(bar_thickness, error):
    raise NotImplementedError


BOARD_SIZE = 300.0  # KT 板边长
BOARD_THICK = 5.0
SCREW_ENGAGE = 12.0  # 螺丝拧入螺纹孔的长度
# 转向块底面（齿尖）相对平台顶面的高度
YAW_BLOCK_Z = SHELF_TOP + GEAR_ENGAGE - TOOTH_HEIGHT
YAW_SHANK = YAW_BASE_H + (YAW_BLOCK_Z - SHELF_TOP) + SCREW_ENGAGE
TILT_SHANK = TAB_THICK + (TILT_FACE_X - YAW_TAB_X0 - TAB_THICK) + TAB_THICK
OUTPUT_DIR = "output/foil_bracket"


def _tilt_matrix(tilt_deg):
    return trimesh.transformations.rotation_matrix(
        np.radians(tilt_deg), [1, 0, 0], [0, 0, TILT_AXIS_Z]
    )


def _knobs_local():
    """装配预览用的旋钮（转向块局部坐标）"""
    knob_yaw = make_knob_screw(YAW_SHANK)
    knob_yaw.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    knob_yaw.apply_translation([0, 0, YAW_BASE_H + KNOB_H])
    knob_tilt = make_knob_screw(TILT_SHANK)
    knob_tilt.apply_transform(
        trimesh.transformations.rotation_matrix(-np.pi / 2, [0, 1, 0])
    )  # 螺杆朝 -x
    knob_tilt.apply_translation([TILT_FACE_X + TAB_THICK + KNOB_H, 0, TILT_AXIS_Z])
    return knob_yaw, knob_tilt


def assemble(yaw_deg=0.0, tilt_deg=0.0, bar_thickness=BAR_THICKNESS):
    """按给定转向/俯仰角装配，返回各零件（装配坐标）"""
    hook = build_hook(bar_thickness)
    yaw_block = build_yaw_block()
    tray = build_tray()
    cx = TILT_FACE_X + TAB_THICK / 2
    z_board = TILT_AXIS_Z + TRAY_HEIGHT + TRAY_THICK
    board = _box(
        cx - BOARD_SIZE / 2,
        cx + BOARD_SIZE / 2,
        -BOARD_SIZE / 2,
        BOARD_SIZE / 2,
        z_board,
        z_board + BOARD_THICK,
    )
    for m in (tray, board):
        m.apply_transform(_tilt_matrix(tilt_deg))
    yaw_tf = trimesh.transformations.rotation_matrix(np.radians(yaw_deg), [0, 0, 1])
    yaw_tf[:3, 3] = [0, YAW_AXIS_Y(bar_thickness), YAW_BLOCK_Z]
    for m in (yaw_block, tray, board):
        m.apply_transform(yaw_tf)
    bar = _box(-200, 200, 0, bar_thickness, -100, 0)
    return {
        "hook": hook,
        "yaw_block": yaw_block,
        "tray": tray,
        "board": board,
        "bar": bar,
    }


def _to_bed(mesh):
    """平移到打印平台：底面 z=0，xy 居中"""
    lo, hi = mesh.bounds
    mesh.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    return mesh


def build_bar_clamp_check(bar_thickness, error):
    """按标称厚度打印的挂钩，装在实际厚度 = 标称 + error 的扁铁上；
    顶紧螺丝拧到螺丝尖贴住扁铁。返回 (挂钩, 扁铁, 螺丝)"""
    actual = bar_thickness + error
    hook = build_hook(bar_thickness)
    bar = _box(-50, 50, 0, actual, -60, 0)
    screw = make_knob_screw(CLAMP_SHANK, CLAMP_KNOB_D)
    # 螺丝拧到这个深度时转过的角度：让螺纹相位与孔一致
    origin_y = actual + KNOB_H + CLAMP_SHANK  # 螺丝局部 z=0（旋钮底面）的 y
    delta = (
        origin_y - (KNOB_H - 1) - _clamp_cutter_origin_y(bar_thickness + GAP_CLEARANCE)
    ) % THREAD_PITCH
    screw.apply_transform(
        trimesh.transformations.rotation_matrix(
            -2 * np.pi * delta / THREAD_PITCH, [0, 0, 1]
        )
    )
    screw.apply_transform(
        trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    )  # 旋钮朝外 (+y)，螺丝尖朝扁铁
    screw.apply_translation([0, origin_y, CLAMP_Z])
    return hook, bar, screw


def print_parts(bar_thickness=BAR_THICKNESS):
    """所有零件，已摆好打印朝向"""
    tray = build_tray()
    tray.apply_transform(
        trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
    )  # 板面朝下
    parts = {
        # 侧放：轮廓贴平台，层线平行于轮廓，顶紧时后腿不沿层线开裂
        "hook": build_hook(bar_thickness).apply_transform(
            trimesh.transformations.rotation_matrix(-np.pi / 2, [0, 1, 0])
        ),
        # 侧放：y=-20 平面贴平台，两个齿盘都在竖直面上，无悬空底面
        "yaw_block": build_yaw_block().apply_transform(
            trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
        ),
        "tray": tray,
        "knob_yaw": make_knob_screw(YAW_SHANK),
        "knob_tilt": make_knob_screw(TILT_SHANK),
        "knob_clamp": make_knob_screw(CLAMP_SHANK, CLAMP_KNOB_D),
    }
    return {name: _to_bed(m) for name, m in parts.items()}


def main():
    import os

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name, part in print_parts().items():
        path = f"{OUTPUT_DIR}/{name}.stl"
        part.export(path)
        x, y, z = part.extents
        print(
            f"{name:12s} {x:6.1f} x {y:6.1f} x {z:6.1f} mm  watertight={part.is_watertight}  -> {path}"
        )
    # 装配预览（转向 0°、俯仰 0°，不含扁铁和 KT 板）
    p = assemble()
    knob_yaw, knob_tilt = _knobs_local()
    yaw_tf = np.eye(4)
    yaw_tf[:3, 3] = [0, YAW_AXIS_Y(), YAW_BLOCK_Z]
    for k in (knob_yaw, knob_tilt):
        k.apply_transform(yaw_tf)
    preview = trimesh.util.concatenate(
        [p["hook"], p["yaw_block"], p["tray"], knob_yaw, knob_tilt]
    )
    preview.export(f"{OUTPUT_DIR}/assembly.stl")
    print(f"assembly preview -> {OUTPUT_DIR}/assembly.stl")


if __name__ == "__main__":
    main()
