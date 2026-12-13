"""
阳台铝箔反光板支架 v2（转盘 + 铰链撑杆）

挂在方钢栏杆上，托住贴铝箔的 KT 板。
左右：转盘底面端面齿（每 5° 一格）+ 一颗旋钮锁住；前后：铰链 + 撑杆锯齿卡座，五档 0~40°。
屋里一侧只有一颗扁顶紧旋钮，拧紧后凸出方钢内侧面 ≤ 18 mm（窗纱在 20 mm 处）。全部零件可打印。
设计文档：docs/superpowers/specs/2026-11-28-foil-reflector-bracket-v2-design.md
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
THREAD_FLAT = 0.155  # 牙顶/牙底平台各占螺距的比例
ROOF_HALF_ANGLE = 70.0  # 水平螺纹孔顶部去牙的半角（两侧各 70°，留下 220° 的牙）

# ===== 转向端面齿 =====
YAW_TEETH = 72  # 每 5° 一齿
YAW_R_IN = 22.0  # 内圈齿距 ≥ 1.9 mm，0.4 喷嘴打得出
YAW_R_OUT = 32.0
YAW_TOOTH_H = 2.0  # 外圈齿高；拧松一圈半（3.75 mm）足够抬过齿
TOOTH_TIP_FRAC = 0.06  # 齿尖/齿谷平台各占齿距的比例
GEAR_ENGAGE = YAW_TOOTH_H + 0.15  # 啮合时两齿盘安装面距离（齿面留 0.15 轴向间隙）

# ===== 旋钮 =====
KNOB_D = 32.0
KNOB_H = 10.0
KNOB_GRIPS = 12  # 防滑凹槽数


def _thread_profile(u):
    """单个螺距内的牙型（0~1），60° 牙型，牙顶/牙底各留平台"""
    flat = THREAD_FLAT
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


def make_face_gear(r_in=YAW_R_IN, r_out=YAW_R_OUT, teeth=YAW_TEETH, height=YAW_TOOTH_H):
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


def make_knob_screw(shank_length, knob_d=KNOB_D, knob_h=KNOB_H):
    """旋钮螺丝：旋钮头在下（z∈[0, knob_h]），螺纹杆向 +z 伸出 shank_length"""
    knob = trimesh.creation.cylinder(radius=knob_d / 2, height=knob_h, sections=96)
    knob.apply_translation([0, 0, knob_h / 2])
    grips = []
    for i in range(KNOB_GRIPS):
        a = 2 * np.pi * i / KNOB_GRIPS
        g = trimesh.creation.cylinder(radius=3.0, height=knob_h + 2, sections=32)
        g.apply_translation(
            [knob_d / 2 * np.cos(a), knob_d / 2 * np.sin(a), knob_h / 2]
        )
        grips.append(g)
    knob = trimesh.boolean.difference([knob, trimesh.boolean.union(grips)])
    rod = make_thread_rod(shank_length + 1)
    rod.apply_translation([0, 0, knob_h - 1])
    return trimesh.boolean.union([knob, rod])


# ===== 通用 =====
CLEAR_HOLE_D = THREAD_MAJOR + 2 * THREAD_CLEARANCE + 0.4  # 螺丝通孔
_X_TO_Z = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])  # +z → +x
_Z_TO_Y = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])  # +z → +y


def _box(x0, x1, y0, y1, z0, z1):
    b = trimesh.creation.box(extents=[x1 - x0, y1 - y0, z1 - z0])
    b.apply_translation([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])
    return b


def _x_cylinder(radius, x0, x1, y, z, sections=96):
    """沿 x 轴、过 (y, z) 的圆柱"""
    c = trimesh.creation.cylinder(radius=radius, height=x1 - x0, sections=sections)
    c.apply_transform(_X_TO_Z)
    c.apply_translation([(x0 + x1) / 2, y, z])
    return c


# ===== 挂钩 =====
# 装配坐标：x 沿方钢，y 指向室外，z 向上；方钢顶面 z=0。
# 方钢顶紧后贴在外腿上：外腿内面 y = BAR_THICKNESS，厚 T 的方钢占 y ∈ [55-T, 55]。
BAR_MIN, BAR_MAX = 54.0, 57.0  # 方钢实际厚度在这个范围内都能装上、顶紧
HOOK_CAVITY = BAR_MAX + 1.0  # 内腔宽 58
SCREEN_GAP = 20.0  # 方钢内侧面到窗纱
INNER_LEG = 7.0  # 内腿厚（屋里一侧，越薄越不占窗纱空间）
OUTER_LEG = 6.0
LEG_DEPTH = 50.0  # 两腿向下长度
HOOK_WIDTH = 70.0  # 沿方钢方向的宽度
CLAMP_Z = -30.0  # 顶紧螺丝高度
CLAMP_KNOB_D = 30.0
CLAMP_HEAD_H = 5.0  # 扁轮旋钮头厚
# 螺杆要穿过内腿，再顶到最薄（BAR_MIN）的方钢
# 再多 1.5 mm：最薄的方钢上螺丝尖贴住时，旋钮头离内腿还有行程可以拧紧
CLAMP_SHANK = INNER_LEG + (HOOK_CAVITY - BAR_MIN) + 1.5  # 12.5
CLAMP_PROTRUSION = CLAMP_SHANK + CLAMP_HEAD_H  # 顶紧后旋钮头外表面到方钢内侧面 16 mm
SHELF_TOP = 12.0  # 托架顶面（齿盘基面）
SHELF_BOT = -6.0
YAW_AXIS_Y = 110.0  # 转向轴：方钢内侧面往外 110（离窗纱 130）
YAW_HOLE_DEPTH = 14.0
DISC_R = 34.0  # 转向齿盘半径
INNER_LEG_Y = BAR_THICKNESS - HOOK_CAVITY  # 内腿内面 y = -3
CLAMP_CUTTER_Y0 = INNER_LEG_Y - INNER_LEG - 2  # 顶紧螺纹孔刀具起点（沿 +y）


def build_hook():
    """挂钩：侧面轮廓沿 x 挤出；外侧托架顶面带转向齿圈和竖直螺纹盲孔，内腿带顶紧螺纹孔"""
    from shapely.geometry import Polygon

    y_in = INNER_LEG_Y - INNER_LEG
    y_out = BAR_THICKNESS + OUTER_LEG
    shelf_end = YAW_AXIS_Y + DISC_R + 2
    brace_y = y_out + (SHELF_BOT + LEG_DEPTH)  # 45° 斜撑与托架底面交点
    profile = Polygon(
        [
            (y_in, -LEG_DEPTH),
            (INNER_LEG_Y, -LEG_DEPTH),
            (INNER_LEG_Y, 0),
            (BAR_THICKNESS, 0),
            (BAR_THICKNESS, -LEG_DEPTH),
            (y_out, -LEG_DEPTH),
            (brace_y, SHELF_BOT),
            (shelf_end, SHELF_BOT),
            (shelf_end, SHELF_TOP),
            (y_in, SHELF_TOP),
        ]
    )
    hook = trimesh.creation.extrude_polygon(profile, HOOK_WIDTH)
    # 轮廓 (y, z) + 挤出方向 → 装配坐标 (x, y, z)
    hook.apply_transform(
        np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    )
    hook.apply_translation([-HOOK_WIDTH / 2, 0, 0])
    gear = make_face_gear()
    gear.apply_translation([0, YAW_AXIS_Y, SHELF_TOP])
    hook = trimesh.boolean.union([hook, gear])
    # 侧放打印时 +x 朝上，两个螺纹孔都按 +x 加泪滴顶
    yaw_cutter = make_thread_hole_cutter(
        YAW_HOLE_DEPTH + YAW_TOOTH_H + 2, roof_dir=(1, 0)
    )
    yaw_cutter.apply_translation(
        [0, YAW_AXIS_Y, SHELF_TOP + YAW_TOOTH_H + 1 - yaw_cutter.bounds[1][2]]
    )
    clamp_cutter = make_thread_hole_cutter(INNER_LEG + 4, roof_dir=(1, 0))
    clamp_cutter.apply_transform(_Z_TO_Y)
    clamp_cutter.apply_translation([0, CLAMP_CUTTER_Y0, CLAMP_Z])
    return trimesh.boolean.difference([hook, yaw_cutter, clamp_cutter])


def make_clamp_knob():
    """顶紧旋钮：扁轮头 + 短螺杆"""
    return make_knob_screw(CLAMP_SHANK, CLAMP_KNOB_D, CLAMP_HEAD_H)


def build_clamp_check(actual_thickness):
    """实际厚度的方钢装进挂钩，顶紧螺丝拧到螺丝尖贴住方钢。返回 (挂钩, 方钢, 螺丝)"""
    hook = build_hook()
    inner_face = BAR_THICKNESS - actual_thickness
    bar = _box(-50, 50, inner_face, BAR_THICKNESS, -60, 0)
    screw = make_clamp_knob()
    origin_y = inner_face - CLAMP_PROTRUSION  # 螺丝局部 z=0（旋钮头外表面）的 y
    # 螺纹杆从局部 z = CLAMP_HEAD_H - 1 起；转到与孔的螺纹相位一致
    delta = (origin_y + CLAMP_HEAD_H - 1 - CLAMP_CUTTER_Y0) % THREAD_PITCH
    screw.apply_transform(
        trimesh.transformations.rotation_matrix(
            2 * np.pi * delta / THREAD_PITCH, [0, 0, 1]
        )
    )
    screw.apply_transform(_Z_TO_Y)
    screw.apply_translation([0, origin_y, CLAMP_Z])
    return hook, bar, screw


# ===== 转盘 =====
# 转盘坐标：原点在转向轴上（装配坐标 y = YAW_AXIS_Y），z 与装配坐标相同，y 指向室外。
DISC_H = 6.0  # 齿盘本体厚（齿之上）
KEY = (
    5.0  # 定位块边长（单独打印，插在齿盘和转盘座的凹坑里；凹坑顶 5.4 mm 搭桥不用支撑）
)
KEY_H = 6.0  # 定位块伸进转盘座的深度：大于拧松一圈半的抬起量 3.75，座抬起时定位块不脱出
DISC_POCKET = 3.0  # 齿盘顶面凹坑深
KEY_X = 20.0
KEY_GAP = 0.2  # 凸台与凹坑单边间隙
SEAT_W = 128.0  # 转盘座底板 x ±64
SEAT_Y0, SEAT_Y1 = -16.0, 56.0
SEAT_T = 8.0  # 凹坑 6.2 深，顶上留 1.8
LUG_X, LUG_T, LUG_R = 40.0, 10.0, 12.0  # 铰链耳板中心 x=±40
RAIL_X, RAIL_W = 60.0, 8.0  # 卡座导轨中心 x=±60
RACK_TOOTH = 4.0  # 卡座挡墙高
PEG_R = 3.0  # 撑杆下端短销半径：Ø6，相邻卡座之间的挡齿底宽才 ≥ 2 mm
STRUT_LB = 120.0  # 撑杆上端离铰链轴（沿板）
STRUT_LEN = 140.0
# 加长撑杆：落在同一档卡座，倾角约多 5°（约 5/15/25/35/44°），与标准撑杆换着用
STRUT_LONG_LEN = 143.6
STRUT_DROP = 48.0  # 卡座短销中心低于铰链轴
TILTS = (0, 10, 20, 30, 40)  # 前后倾斜五档
YAW_MAX = 45  # 左右 ±45°，每 5° 一格

DISC_Z0 = SHELF_TOP + GEAR_ENGAGE - YAW_TOOTH_H  # 齿盘齿尖（翻转后外圈齿谷）高度
DISC_TOP = DISC_Z0 + YAW_TOOTH_H + DISC_H
SEAT_Z0 = DISC_TOP
SEAT_TOP = SEAT_Z0 + SEAT_T
RACK_FLOOR = SEAT_TOP + 2
PEG_Z = RACK_FLOOR + PEG_R
HINGE_Z = PEG_Z + STRUT_DROP
# 导轨封顶唇：短销在槽道里能抬到刚好越过挡墙（留 0.6），再往上就顶住，拔不出来
LIP_GAP = 0.6
LIP_Z0 = PEG_Z + RACK_TOOTH + PEG_R + LIP_GAP  # 封顶唇底面
LIP_T = 2.5  # 封顶唇厚
LIP_WALL_IN = (
    LUG_X + LUG_T / 2 - 0.5
)  # 内侧墙里面 |x|：并进铰链耳板，不留打印会糊住的细缝
PEG_IN = 7.0  # 短销伸过导轨内侧面的长度：腿往外掰开 9 mm 才会从封顶唇下面出来
PEG_TIP_X = RAIL_X - RAIL_W / 2 - PEG_IN  # 短销末端 |x|
PEG_TIP_GAP = 0.6  # 短销末端到内侧墙面
LIP_FLAT = 3.2  # 封顶唇底面先平着从墙面悬挑这么长（窄条直接悬挑打印）
LIP_REACH_X = (
    RAIL_X - RAIL_W / 2 + 2.0
)  # 封顶唇外缘 |x|：平段之后 45° 斜着伸到这里，不用支撑


def peg_s(tilt_deg):
    """倾角 tilt 时撑杆短销中心离转向轴的水平距离（+ 为室外）"""
    top = _strut_top(tilt_deg)
    return top[1] - np.sqrt(STRUT_LEN**2 - (top[2] - PEG_Z) ** 2)


def _yaw_matrix(yaw_deg):
    """转盘坐标 → 装配坐标"""
    m = trimesh.transformations.rotation_matrix(np.radians(yaw_deg), [0, 0, 1])
    m[:3, 3] = [0, YAW_AXIS_Y, 0]
    return m


def build_yaw_disc():
    """转向齿盘：底面齿朝下、错开半齿与挂钩齿圈啮合；顶面两个定位凹坑"""
    gear = make_face_gear()
    gear.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    gear.apply_transform(
        trimesh.transformations.rotation_matrix(np.pi / YAW_TEETH, [0, 0, 1])
    )
    gear.apply_translation([0, 0, DISC_Z0 + YAW_TOOTH_H])
    body = trimesh.creation.cylinder(radius=DISC_R, height=DISC_H, sections=128)
    body.apply_translation([0, 0, DISC_TOP - DISC_H / 2])
    disc = trimesh.boolean.union([gear, body])
    hole = trimesh.creation.cylinder(radius=CLEAR_HOLE_D / 2, height=100, sections=64)
    k = KEY / 2 + KEY_GAP
    pockets = [
        _box(x - k, x + k, -k, k, DISC_TOP - DISC_POCKET, DISC_TOP + 1)
        for x in (-KEY_X, KEY_X)
    ]
    return trimesh.boolean.difference([disc, hole] + pockets)


def make_key():
    """定位块：插在齿盘和转盘座的凹坑里，让两者一起转"""
    h = DISC_POCKET + KEY_H + KEY_GAP - 0.4
    return _box(-KEY / 2, KEY / 2, -KEY / 2, KEY / 2, 0, h)


def _rack_ends():
    """导轨沿 y 的里端和外端"""
    s = [peg_s(t) for t in TILTS]
    return s[0] - PEG_R - 4, s[-1] + PEG_R + 5


def _channel_lip(sx):
    """导轨内侧的墙 + 封顶唇：短销只能在槽道里滑，外端开口用来装撑杆。

    封顶唇截面 (x, z)：底面先平着悬挑 LIP_FLAT，再 45° 往外往上伸到 LIP_REACH_X，
    这样盖住短销的长度够长，又不用支撑。
    """
    from shapely.geometry import Polygon

    y0, y_end = _rack_ends()
    face = PEG_TIP_X - PEG_TIP_GAP  # 墙面（朝外）
    rise = LIP_REACH_X - face - LIP_FLAT
    top = LIP_Z0 + rise + LIP_T
    pts = [
        (LIP_WALL_IN, SEAT_TOP - 0.5),
        (face, SEAT_TOP - 0.5),
        (face, LIP_Z0),
        (face + LIP_FLAT, LIP_Z0),
        (LIP_REACH_X, LIP_Z0 + rise),
        (LIP_REACH_X, top),
        (LIP_WALL_IN, top),
    ]
    prof = Polygon([(sx * x, z) for x, z in pts])
    body = trimesh.creation.extrude_polygon(prof, y_end - y0)
    # 轮廓 (x, z) 沿 y 拉伸：局部 (u, v, w) → (u, -w, v)
    body.apply_transform(
        np.array([[1, 0, 0, 0], [0, 0, -1, y_end], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    )
    # 里端封死：端墙从导轨顶一直到封顶唇
    xa, xb = sorted((sx * LIP_WALL_IN, sx * (RAIL_X + RAIL_W / 2)))
    end = _box(xa, xb, y0, y0 + 2, SEAT_TOP - 0.5, LIP_Z0 + LIP_T)
    return [body, end]


def _rack_profile():
    """卡座导轨侧面轮廓 (y, z)：每档一个竖直挡墙朝屋里，短销靠墙落在底面"""
    from shapely.geometry import Polygon

    s = [peg_s(t) for t in TILTS]
    top = RACK_FLOOR + RACK_TOOTH
    y0, y_end = _rack_ends()
    pts = [(y0, SEAT_TOP - 0.5), (y0, top)]
    for i, si in enumerate(s):
        w = si - PEG_R
        if pts[-1] != (w, top):
            pts.append((w, top))
        pts += [(w, RACK_FLOOR), (si + PEG_R, RACK_FLOOR)]
        if i + 1 < len(s):
            # 斜坡升到下一档挡墙顶：往外挪顺着滑，往里挪要抬板越过挡墙
            pts.append((s[i + 1] - PEG_R, top))
    pts += [(s[-1] + PEG_R + 2, RACK_FLOOR), (s[-1] + PEG_R + 2, top)]
    pts += [(y_end, top), (y_end, SEAT_TOP - 0.5)]
    return Polygon(pts)


def _rail(x_center):
    rail = trimesh.creation.extrude_polygon(_rack_profile(), RAIL_W)
    rail.apply_transform(
        np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    )
    rail.apply_translation([x_center - RAIL_W / 2, 0, 0])
    return rail


def build_seat():
    """转盘座：底板 + 两片铰链耳板（沿 x 螺纹孔）+ 两条卡座导轨"""
    plate = _box(-SEAT_W / 2, SEAT_W / 2, SEAT_Y0, SEAT_Y1, SEAT_Z0, SEAT_TOP)
    parts = [plate, _rail(-RAIL_X), _rail(RAIL_X)]
    parts += _channel_lip(-1) + _channel_lip(1)
    for sx in (-1, 1):
        x0, x1 = sx * LUG_X - LUG_T / 2, sx * LUG_X + LUG_T / 2
        parts += [
            _box(x0, x1, -LUG_R, LUG_R, SEAT_TOP - 0.5, HINGE_Z),
            _x_cylinder(LUG_R, x0, x1, 0, HINGE_Z),
        ]
    seat = trimesh.boolean.union(parts)
    cuts = [trimesh.creation.cylinder(radius=CLEAR_HOLE_D / 2, height=100, sections=64)]
    k = KEY / 2 + KEY_GAP
    cuts += [
        _box(x - k, x + k, -k, k, SEAT_Z0 - 1, SEAT_Z0 + KEY_H + KEY_GAP)
        for x in (-KEY_X, KEY_X)
    ]
    # 铰链销螺纹孔：沿 x；底板朝下打印时 +z 朝上，刀具局部 -x 对应 +z
    for sx in (-1, 1):
        c = make_thread_hole_cutter(LUG_T + 2, roof_dir=(-1, 0))
        c.apply_transform(_X_TO_Z)
        c.apply_translation([sx * LUG_X - LUG_T / 2 - 1, 0, HINGE_Z])
        cuts.append(c)
    return trimesh.boolean.difference([seat] + cuts)


# ===== 板托 / 撑杆 / 铰链销 =====
# 铰链坐标：原点在铰链轴上，y 指向室外（沿板），z 向上；外边抬高 φ = 绕 x 轴转 +φ。
KNUCKLE_R = 10.0  # 板托铰链关节半径
TRAY_T = 4.0
TRAY_LEN = 135.0  # 板托沿板方向长度：撑杆折叠平放在旁边一起打印，总长要 ≤ 180
TRAY_HALF_W = 50.0
KNUCKLE_X1 = LUG_X - LUG_T / 2 - 0.4  # 关节外端面，与耳板留 0.4
KNUCKLE_X0 = KNUCKLE_X1 - 9.6
TUBE_GAP = 0.4  # 横梁与套管的径向间隙：一体打印后能转
TUBE_WALL = 2.5  # 套管壁厚
TUBE_END_GAP = 0.5  # 套管端面到撑杆腿内侧
CLIP_OPEN = 7.4  # 套管开口：比横梁 Ø8 窄，粘 KT 板之前横梁也掉不出来
BOARD_SIZE = 300.0
BOARD_THICK = 5.0
# KT 板内边相对铰链轴往外让：板顶面高出铰链轴 19，抬 40° 时内边才不往窗纱方向移
BOARD_SETBACK = 16.0
BOARD_Z0 = KNUCKLE_R + TRAY_T
STRUT_BAR = 8.0  # 撑杆腿截面边长
# 横梁中心离铰链轴的高度：横梁表面与板面齐平，一体打印时横梁躺在打印平台上
STRUT_Z = KNUCKLE_R + TRAY_T - STRUT_BAR / 2
STRUT_LEG_X = RAIL_X + RAIL_W / 2 + 0.5 + STRUT_BAR / 2  # 腿中心，与导轨外侧留 0.5
PIN_KNOB_D = 20.0
PIN_HEAD_H = 6.0
PIN_SHANK = LUG_T + 0.4 + 9.6  # 穿过关节，拧进耳板


def tilt_matrix(tilt_deg):
    """铰链坐标 → 转盘坐标"""
    m = trimesh.transformations.rotation_matrix(np.radians(tilt_deg), [1, 0, 0])
    m[:3, 3] = [0, 0, HINGE_Z]
    return m


def build_tray():
    """板托：粘 KT 板的平板 + 两个铰链关节 + 包住撑杆上横梁的整宽套管"""
    # 平板内边就在 BOARD_SETBACK：KT 板内边对齐平板内边粘，离窗纱的余量靠这个定位
    plate = _box(
        -TRAY_HALF_W,
        TRAY_HALF_W,
        BOARD_SETBACK,
        BOARD_SETBACK + TRAY_LEN,
        KNUCKLE_R,
        KNUCKLE_R + TRAY_T,
    )
    parts = [plate]
    for sx in (-1, 1):
        xa, xb = sorted((sx * KNUCKLE_X0, sx * KNUCKLE_X1))
        parts += [
            _x_cylinder(KNUCKLE_R, xa, xb, 0, 0),
            # 关节连到板；垫块顶到板面高度，板面朝下打印时关节整段落在平台上
            _box(xa, xb, -KNUCKLE_R, BOARD_SETBACK + 1, 0, KNUCKLE_R + TRAY_T),
        ]
    # 横梁套管：一直伸到撑杆两条腿内侧，包住横梁；开口朝粘 KT 板的那面，粘上 KT 板后横梁出不来
    tube_r = STRUT_BAR / 2 + TUBE_GAP + TUBE_WALL
    tube_x = (
        STRUT_LEG_X - STRUT_BAR / 2 - TUBE_END_GAP
    )  # 两端顶到撑杆腿内侧，横梁不能沿套管窜
    parts.append(
        _box(
            -tube_x,
            tube_x,
            STRUT_LB - tube_r,
            STRUT_LB + tube_r,
            STRUT_Z - tube_r,
            KNUCKLE_R + TRAY_T,
        )
    )
    tray = trimesh.boolean.union(parts)
    cuts = [_x_cylinder(CLEAR_HOLE_D / 2, -LUG_X, LUG_X, 0, 0, sections=64)]
    cuts.append(_x_cylinder(STRUT_BAR / 2 + TUBE_GAP, -100, 100, STRUT_LB, STRUT_Z, 96))
    # 开口：一体打印时横梁就躺在这条缝里的打印平台上
    cuts.append(
        _box(
            -100,
            100,
            STRUT_LB - CLIP_OPEN / 2,
            STRUT_LB + CLIP_OPEN / 2,
            STRUT_Z,
            KNUCKLE_R + TRAY_T + 1,
        )
    )
    for sx in (-1, 1):
        # 耳板圆头（半径 LUG_R）伸进板底高度，板在耳板那段挖圆形缺口
        xa, xb = sorted(
            (sx * (LUG_X - LUG_T / 2 - 0.4), sx * (LUG_X + LUG_T / 2 + 0.4))
        )
        cuts.append(_x_cylinder(LUG_R + 0.5, xa, xb, 0, 0))
    return trimesh.boolean.difference([tray] + cuts)


def board_mesh():
    """KT 板（铰链坐标），装配检查用"""
    return _box(
        -BOARD_SIZE / 2,
        BOARD_SIZE / 2,
        BOARD_SETBACK,
        BOARD_SETBACK + BOARD_SIZE,
        BOARD_Z0,
        BOARD_Z0 + BOARD_THICK,
    )


def _peg_local(length=STRUT_LEN):
    """短销中心（撑杆局部坐标）：偏向 +z 一侧，与横梁中心相距 length"""
    off = STRUT_BAR / 2 - PEG_R
    return np.array([0.0, -np.sqrt(length**2 - off**2), off])


def build_strut(length=STRUT_LEN):
    """撑杆（局部坐标）：上横梁沿 x 过原点，两腿沿 -y，下端短销中心见 _peg_local"""
    r = STRUT_BAR / 2
    x_out = STRUT_LEG_X + r
    parts = [_x_cylinder(r, -x_out, x_out, 0, 0)]
    for sx in (-1, 1):
        xa, xb = sorted((sx * (STRUT_LEG_X - r), sx * x_out))
        parts.append(_box(xa, xb, -length, 0, -r, r))
        # 短销：从腿往里伸过导轨；底面和腿齐平，一体打印时贴平台，不是悬臂
        xa, xb = sorted((sx * PEG_TIP_X, sx * x_out))
        _, py, pz = _peg_local(length)
        parts.append(_x_cylinder(PEG_R, xa, xb, py, pz))
    return trimesh.boolean.union(parts)


def _strut_top(tilt_deg):
    """倾角 tilt 时撑杆上横梁中心（转盘坐标）"""
    return (tilt_matrix(tilt_deg) @ [0, STRUT_LB, STRUT_Z, 1])[:3]


def strut_tilt(notch, length=STRUT_LEN):
    """撑杆短销落在第 notch 档卡座（按标准撑杆的倾角命名 0/10/…/40）时板的倾角"""
    peg = np.array([0, peg_s(notch), PEG_Z])
    lo, hi = -30.0, 80.0  # 倾角越大，撑杆上端离卡座越远：二分求长度刚好等于 length
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.linalg.norm(_strut_top(mid) - peg) < length:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def strut_matrix(notch, length=STRUT_LEN):
    """撑杆局部 → 转盘坐标：短销落在第 notch 档卡座，上横梁卡在板托卡扣里"""
    top = _strut_top(strut_tilt(notch, length))
    peg = np.array([0, peg_s(notch), PEG_Z])
    d = top - peg  # 短销 → 横梁；局部坐标里这个方向是 -_peg_local
    p = -_peg_local(length)
    ang = np.arctan2(d[2], d[1]) - np.arctan2(p[2], p[1])
    m = trimesh.transformations.rotation_matrix(ang, [1, 0, 0])
    m[:3, 3] = top
    return m


def build_tray_strut(length=STRUT_LEN):
    """一体打印用：板托 + 折叠平放的撑杆（铰链坐标），横梁已在套管里。返回 (板托, 撑杆)"""
    strut = build_strut(length)
    strut.apply_translation([0, STRUT_LB, STRUT_Z])  # 腿朝铰链方向，与板面平行
    return build_tray(), strut


def make_hinge_pin():
    """铰链销：小旋钮头 + 螺杆，穿过板托关节拧进耳板"""
    return make_knob_screw(PIN_SHANK, PIN_KNOB_D, PIN_HEAD_H)


# ===== 装配 =====
# 转向旋钮：头压在转盘座顶面，螺杆穿过座和齿盘，拧进挂钩托架的盲孔
YAW_SHANK = (SEAT_TOP - SHELF_TOP) + YAW_HOLE_DEPTH - 2
OUTPUT_DIR = "output/foil_bracket"


def screen_y(bar_thickness=BAR_THICKNESS):
    """窗纱平面的 y（装配坐标）"""
    return (BAR_THICKNESS - bar_thickness) - SCREEN_GAP


def make_yaw_knob():
    return make_knob_screw(YAW_SHANK)


def _yaw_knob_local(yaw_deg):
    """转向旋钮（转盘坐标）：头压在座顶面，螺纹相位与挂钩盲孔一致。

    旋钮倒装后螺纹走向反过来，相位取负，再补一个平台宽（THREAD_FLAT 圈）；
    旋钮不随转盘转，所以抵消转向角（倒装后绕 z 的转向相反，故用加号）。
    """
    rod_start = SEAT_TOP + 1  # 螺纹杆起点（旋钮局部 z = KNOB_H - 1）
    cutter_start = SHELF_TOP - 1 - YAW_HOLE_DEPTH
    turns = THREAD_FLAT - (rod_start - cutter_start) / THREAD_PITCH
    knob = make_yaw_knob()
    knob.apply_transform(
        trimesh.transformations.rotation_matrix(
            2 * np.pi * turns + np.radians(yaw_deg), [0, 0, 1]
        )
    )
    knob.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    knob.apply_translation([0, 0, SEAT_TOP + KNOB_H])
    return knob


def _hinge_pins_local():
    """两颗铰链销（转盘坐标）：头在耳板外侧，螺杆朝里，螺纹相位与耳板孔一致"""
    pins = []
    for sx in (-1, 1):
        head_x = sx * (LUG_X + LUG_T / 2 + PIN_HEAD_H)
        cutter_x0 = sx * LUG_X - LUG_T / 2 - 1
        pin = make_hinge_pin()
        pin.apply_transform(
            trimesh.transformations.rotation_matrix(
                2 * np.pi * ((head_x - cutter_x0) / THREAD_PITCH), [0, 0, 1]
            )
        )
        pin.apply_transform(
            trimesh.transformations.rotation_matrix(sx * -np.pi / 2, [0, 1, 0])
        )
        pin.apply_translation([head_x, 0, HINGE_Z])
        pins.append(pin)
    return trimesh.util.concatenate(pins)


def _keys_local():
    """两块定位块（转盘坐标），底面落在齿盘凹坑底"""
    keys = []
    for x in (-KEY_X, KEY_X):
        k = make_key()
        k.apply_translation([x, 0, DISC_TOP - DISC_POCKET])
        keys.append(k)
    return trimesh.util.concatenate(keys)


def assemble(yaw_deg=0.0, notch=0, bar_thickness=BAR_THICKNESS, strut_len=STRUT_LEN):
    """按转向角、卡座档位装配，返回各零件（装配坐标）。

    notch：撑杆短销落在哪一档卡座，按标准撑杆的倾角命名（0/10/…/40）；
    用标准撑杆时板的倾角就是 notch，用加长撑杆时由 strut_tilt 算出。
    """
    tilt = strut_tilt(notch, strut_len)
    tray, board, strut = build_tray(), board_mesh(), build_strut(strut_len)
    tray.apply_transform(tilt_matrix(tilt))
    board.apply_transform(tilt_matrix(tilt))
    strut.apply_transform(strut_matrix(notch, strut_len))
    turning = {
        "yaw_disc": build_yaw_disc(),
        "seat": build_seat(),
        "keys": _keys_local(),
        "knob_yaw": _yaw_knob_local(yaw_deg),
        "hinge_pins": _hinge_pins_local(),
        "tray": tray,
        "board": board,
        "strut": strut,
    }
    for m in turning.values():
        m.apply_transform(_yaw_matrix(yaw_deg))
    bar = _box(-200, 200, BAR_THICKNESS - bar_thickness, BAR_THICKNESS, -100, 0)
    return {"hook": build_hook(), "bar": bar, **turning}


def _to_bed(mesh):
    """平移到打印平台：底面 z=0，xy 居中"""
    lo, hi = mesh.bounds
    mesh.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    return mesh


PRINT_COUNT = {"hinge_pin": 2, "key": 2}  # 其余各打 1 个


def print_parts():
    """所有零件，已摆好打印朝向"""
    flip = trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
    parts = {
        # 侧放：轮廓贴平台，层线平行于轮廓，顶紧时腿不沿层线开裂
        "hook": build_hook().apply_transform(
            trimesh.transformations.rotation_matrix(-np.pi / 2, [0, 1, 0])
        ),
        "yaw_disc": build_yaw_disc().apply_transform(flip),  # 顶面贴平台，齿朝上
        "seat": build_seat(),  # 底板贴平台
        # 板托和撑杆一体打印：粘板的面朝下贴平台，撑杆折叠平放在旁边，横梁躺在套管开口里
        "tray_strut": trimesh.util.concatenate(build_tray_strut()).apply_transform(
            flip
        ),
        "tray_strut_long": trimesh.util.concatenate(
            build_tray_strut(STRUT_LONG_LEN)
        ).apply_transform(flip),
        "knob_yaw": make_yaw_knob(),
        "knob_clamp": make_clamp_knob(),
        "hinge_pin": make_hinge_pin(),
        "key": make_key(),
    }
    return {name: _to_bed(m) for name, m in parts.items()}


def main():
    import os

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name, part in print_parts().items():
        path = f"{OUTPUT_DIR}/{name}.stl"
        part.export(path)
        x, y, z = part.extents
        n = PRINT_COUNT.get(name, 1)
        print(
            f"{name:10s} x{n}  {x:6.1f} x {y:6.1f} x {z:6.1f} mm  "
            f"watertight={part.is_watertight}  -> {path}"
        )
    # 装配预览（转向 0°、倾角 20°，不含方钢和 KT 板）
    p = assemble(0, 20)
    keep = (
        "hook",
        "yaw_disc",
        "seat",
        "keys",
        "knob_yaw",
        "hinge_pins",
        "tray",
        "strut",
    )
    preview = trimesh.util.concatenate([p[k] for k in keep])
    preview.export(f"{OUTPUT_DIR}/assembly.stl")
    print(f"assembly preview -> {OUTPUT_DIR}/assembly.stl")


if __name__ == "__main__":
    main()
