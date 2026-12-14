"""反光板支架 v3：手轮微调版（蜗杆转左右，丝杆转俯仰）。

坐标沿用 v2：x 沿方钢，y 往屋外，z 向上；转盘坐标原点在 (0, 110, 0)。

运动范围的来源（阳台朝向待定，取两种情况的包络）：
- 阳台正对正南：反光板需要左右 ±41.3°、俯仰 24.3°
- 阳台朝向偏 15°：需要左右 ±47.5°、俯仰 32°
所以取左右 YAW_MAX = ±50°，俯仰 TILT_MAX = 0～40°，两种情况都有余量。

自锁：蜗杆和丝杆的螺旋角都 ≤ 6°（PETG 摩擦角约 10° 以上），手松开后板不会自己转。
风载：按板中心受 10 N 推力、2 倍余量估算。
"""

import manifold3d
import numpy as np
import trimesh
from shapely import affinity
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from foil_reflector_bracket import YAW_AXIS_Y

# ---- 运动范围 ----
YAW_MAX = 50  # 左右 ±50°
TILT_MAX = 40  # 俯仰 0～40°

# ---- 蜗杆蜗轮（转左右）----
WHEEL_TEETH = 60
WORM_MODULE = 1.5
WORM_PITCH_D = 16.0
WHEEL_PITCH_R = WHEEL_TEETH * WORM_MODULE / 2  # 45
WORM_AXIS_X = WHEEL_PITCH_R + WORM_PITCH_D / 2  # 53
# 蜗杆轴向截面是不对称梯形齿条。蜗杆竖着打印（手轮贴平台）时 −y 一侧的齿面朝下，
# 取 45°（离水平面 45°，不用支撑）；+y 一侧朝上，保持 20° 压力角。
WORM_FLANK_UP = 20.0  # +y 侧齿面的齿形角（打印时朝上）
WORM_FLANK_DOWN = 45.0  # −y 侧齿面的齿形角（打印时朝下，≥ 45°）
WORM_BACKLASH = 0.25  # 每侧齿面的侧隙（沿节线量），全部让在蜗轮齿上
WORM_TIP_CLEARANCE = 0.25 * WORM_MODULE  # 顶隙 0.375
# 齿高截短：45° 齿面让齿很快变尖。工作齿高 1.9（≥ 0.8 m = 1.2），
# 蜗轮齿顶宽按 WHEEL_TIP_W 名义值留够（0.4 喷嘴，打印件要求 ≥ 1.0）。
WORM_ADDENDUM = 1.1  # 蜗杆齿顶高（节圆 r = 8 以上）
WHEEL_ADDENDUM = 0.8  # 蜗轮齿顶高（节圆 R = 45 以上）
WHEEL_TIP_W = 1.2  # 蜗轮齿顶宽名义值（齿条近似），展成后实测见测试
WHEEL_FACE = 8.0  # 蜗轮齿宽，中面在转盘坐标 z = 0
WHEEL_RIM_R_IN = 36.0  # 蜗轮齿圈内半径（Task 3 和转盘合体）

# ---- 丝杆（转俯仰）----
SCREW_D = 12.0
SCREW_LEAD = 3.0

# ---- 板和撑杆（铰链坐标）----
BOARD_SETBACK = 31.0
STRUT_LB = 120.0  # 撑杆上端离铰链轴（沿板）
STRUT_TOP_Z = 10.0  # 撑杆上端在铰链坐标 (STRUT_LB, STRUT_TOP_Z)
STRUT_DROP = 48.0  # 铰链轴高出撑杆下端销轴的距离
STRUT_LEN = 140.0
PROTRUDE_MAX = 17.0  # 伸进屋里不超过方钢内侧面 17 mm

# ---- 蜗杆零件（蜗杆局部坐标：轴为 +y，啮合段中心 y = 0，手轮在 −y 端）----
WORM_THREAD_HALF = 17.0  # 螺纹段 y = ±17；蜗轮齿顶圆和蜗杆的重叠段只有 ±13
WORM_JOURNAL_D = 12.0  # 光轴（轴颈）直径，比螺纹根径 13.65 细
WORM_HANDWHEEL_D = 60.0
WORM_HANDWHEEL_T = 6.0
WORM_HANDWHEEL_GROOVES = 24  # 手轮外缘防滑凹槽数
WORM_HANDWHEEL_GROOVE_R = 1.6
# 手轮外侧面在装配坐标 y = −16.5（伸进屋里 ≤ 17），内侧面 −10.5 让开挂钩内腿外面（−10）
WORM_Y_MIN = -(PROTRUDE_MAX - 0.5) - YAW_AXIS_Y  # −126.5（啮合点在装配 y = YAW_AXIS_Y）
WORM_LENGTH = 155.5  # 整根蜗杆（含手轮）长度，≤ 180
WORM_Y_MAX = WORM_Y_MIN + WORM_LENGTH  # 29：前端轴颈伸过啮合点（装配 y = 139）
# 三段轴颈（蜗杆局部 y 范围），Task 3 的托架在这里托住蜗杆：
# 螺纹段后端、螺纹段前端、手轮后面（装配 y = −4～8，挂钩内腿内面 −3 之后）
WORM_JOURNALS = (
    (WORM_Y_MIN + 12.5, WORM_Y_MIN + 24.5),
    (-WORM_THREAD_HALF - 12.0, -WORM_THREAD_HALF),
    (WORM_THREAD_HALF, WORM_Y_MAX),
)


def worm_lead_angle():
    """蜗杆螺旋角（度）：atan(导程 / 节圆周长)，单头导程 = 模数·π"""
    return float(np.degrees(np.arctan(WORM_MODULE * np.pi / (np.pi * WORM_PITCH_D))))


def screw_lead_angle():
    """丝杆螺旋角（度）：按螺纹中径 SCREW_D − 0.5·SCREW_LEAD 算"""
    pitch_d = SCREW_D - 0.5 * SCREW_LEAD
    return float(np.degrees(np.arctan(SCREW_LEAD / (np.pi * pitch_d))))


def nut_y(tilt_deg):
    """倾角 tilt 时螺母销轴在转盘坐标下的 y（公式同 v2 的 peg_s）"""
    t = np.radians(tilt_deg)
    # 撑杆上端绕铰链轴转 tilt：铰链坐标 (STRUT_LB, STRUT_TOP_Z) → (y, z)
    top_y = STRUT_LB * np.cos(t) - STRUT_TOP_Z * np.sin(t)
    top_z = STRUT_LB * np.sin(t) + STRUT_TOP_Z * np.cos(t)
    dz = top_z + STRUT_DROP  # 螺母销轴比铰链轴低 STRUT_DROP
    return float(top_y - np.sqrt(STRUT_LEN**2 - dz**2))


def yaw_turns(yaw_deg):
    """左右转 yaw 度需要的蜗杆手轮圈数（蜗轮每齿 360/WHEEL_TEETH 度，蜗杆每圈一齿）"""
    return yaw_deg / (360 / WHEEL_TEETH)


def tilt_turns(tilt_deg):
    """俯仰到 tilt 度需要的丝杆手轮圈数"""
    return (nut_y(tilt_deg) - nut_y(0)) / SCREW_LEAD


# ===================== 蜗杆、蜗轮 =====================


def worm_outer_r():
    """蜗杆螺纹外半径（齿顶）"""
    return WORM_PITCH_D / 2 + WORM_ADDENDUM


def wheel_tip_r():
    """蜗轮齿顶圆半径（截短后）"""
    return WHEEL_PITCH_R + WHEEL_ADDENDUM


def _flank_tans():
    return np.tan(np.radians(WORM_FLANK_UP)), np.tan(np.radians(WORM_FLANK_DOWN))


def _worm_thread_thickness():
    """蜗杆螺纹在节圆处的轴向厚度：齿距减去蜗轮齿厚和两侧侧隙"""
    tan_up, tan_down = _flank_tans()
    wheel_s = WHEEL_TIP_W + WHEEL_ADDENDUM * (tan_up + tan_down)
    return _worm_pitch() - 2 * WORM_BACKLASH - wheel_s


def _worm_pitch():
    """蜗杆轴向齿距（单头，等于导程）"""
    return np.pi * WORM_MODULE


def _worm_ridge(d, flank_extra=0.0, tip_extra=0.0):
    """单条螺纹的轴向截面：离螺纹中线轴向 d（带符号，+y 为正）处的半径。

    +y 一侧是 WORM_FLANK_UP 齿面，−y 一侧是 WORM_FLANK_DOWN 齿面；齿很薄时齿顶平台
    整个偏到 +y 一侧，中线 d = 0 只是节线上的厚度中点。
    flank_extra 把每侧齿面往外推（展成蜗轮时留侧隙），tip_extra 加高齿顶（留顶隙）。
    """
    tan_up, tan_down = _flank_tans()
    d = np.asarray(d, float)
    half = _worm_thread_thickness() / 2 + flank_extra
    # 两侧齿面在节线上分别过 d = −half、+half，取两条直线的下包络
    r = WORM_PITCH_D / 2 + np.minimum((half + d) / tan_down, (half - d) / tan_up)
    return np.clip(r, _worm_root_r(), worm_outer_r() + tip_extra)


def _worm_root_r():
    """蜗杆根圆半径：蜗轮齿顶再留顶隙"""
    return WORM_PITCH_D / 2 - WHEEL_ADDENDUM - WORM_TIP_CLEARANCE


def _worm_radius(d):
    """周期齿条（单头蜗杆轴向截面）：取相邻三条螺纹的最大值"""
    p = _worm_pitch()
    d = np.mod(np.asarray(d, float) + p / 2, p) - p / 2
    return np.maximum.reduce([_worm_ridge(d + k * p) for k in (-1, 0, 1)])


def _worm_profile_breaks():
    """齿条一个齿距内的四个拐点（离螺纹中线的轴向距离）：齿根、齿顶各两个"""
    tan_up, tan_down = _flank_tans()
    half = _worm_thread_thickness() / 2
    tip = worm_outer_r() - WORM_PITCH_D / 2
    root = WORM_PITCH_D / 2 - _worm_root_r()
    return np.array(
        [
            -(half + root * tan_down),
            -half + tip * tan_down,
            half - tip * tan_up,
            half + root * tan_up,
        ]
    )


def _worm_thread(length, chamfer_r, z_ref):
    """沿 +z 的单头右旋蜗杆螺纹段，底面 z = 0。螺纹中线在 θ = 0 时过 z = z_ref。

    v2 的 _threaded_cylinder 是对称 60° 牙型（齿形角约 26° 且平台比例固定），不是蜗杆的
    不对称梯形齿条齿形；它的 (θ, z) 网格还会把齿形拐角切成比 45° 更平的小斜面。
    这里网格沿螺旋线排：顶点 (θ, u) 在 z = u + p·θ/2π，同一行 u 半径不变，
    行距里插入齿形拐点，齿面都是平整的螺旋面，朝下齿面处处正好 WORM_FLANK_DOWN。
    先造一段两端多出的螺旋管，再和底端倒角锥台（离水平面 50°）、顶面求交截齐。
    """
    p = _worm_pitch()
    n_theta = 192
    # 一个齿距内的行：均匀 48 行，再插入 4 个拐点（换算成 u 的相位）
    breaks = np.mod(_worm_profile_breaks() + z_ref, p)
    q = np.linspace(0, p, 48, endpoint=False)
    # 去掉离拐点太近的均匀行，免得出现极窄的扭曲四边形
    near = np.abs((q[:, None] - breaks[None, :] + p / 2) % p - p / 2).min(axis=1)
    q = np.sort(np.concatenate([q[near > p / 96], breaks]))
    n_per = len(q)
    periods = int(np.ceil(length / p)) + 4
    u = (np.arange(periods)[:, None] * p + q[None, :]).ravel() - 2 * p
    n_rows = len(u)
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    tt, uu = np.meshgrid(theta, u)  # 行 = u，列 = θ
    rr = _worm_radius(uu - z_ref)
    zz = uu + p * tt / (2 * np.pi)
    verts = np.column_stack(
        [(rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel(), zz.ravel()]
    )

    def vid(k, j):
        return k * n_theta + j

    k, j = np.meshgrid(np.arange(n_rows - 1), np.arange(n_theta - 1), indexing="ij")
    k, j = k.ravel(), j.ravel()
    quads = [
        np.column_stack([vid(k, j), vid(k, j + 1), vid(k + 1, j + 1), vid(k + 1, j)])
    ]
    # 接缝：θ = 2π 的第 k 行就是 θ = 0 的第 k + n_per 行
    k = np.arange(n_rows - n_per - 1)
    jl = n_theta - 1
    quads.append(
        np.column_stack(
            [vid(k, jl), vid(k + n_per, 0), vid(k + n_per + 1, 0), vid(k + 1, jl)]
        )
    )
    quads = np.vstack(quads)
    faces = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    # 两端的开口各是一圈螺旋形的边界，扇形封到轴上一点。
    # 四边形顶点顺序（θ 增、u 增）使法向朝外；扇形三角形沿边界边反向走，保持一致
    directed = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    und = np.sort(directed, axis=1)
    _, inv, counts = np.unique(und, axis=0, return_inverse=True, return_counts=True)
    open_edges = directed[counts[inv.ravel()] == 1]  # 管子面里的方向
    nxt = {int(b): int(a) for a, b in open_edges}  # 反向走：b → a
    verts = list(verts)
    fans = []
    while nxt:
        start = next(iter(nxt))
        cycle = [start]
        while nxt[cycle[-1]] != start:
            cycle.append(nxt.pop(cycle[-1]))
        nxt.pop(cycle[-1])
        c = len(verts)
        verts.append([0.0, 0.0, float(np.mean([verts[i][2] for i in cycle]))])
        fans += [[c, a, b] for a, b in zip(cycle, cycle[1:] + cycle[:1])]
    tube = trimesh.Trimesh(np.array(verts), np.vstack([faces, fans]), process=False)
    tube_m = manifold3d.Manifold(
        manifold3d.Mesh(
            vert_properties=np.asarray(tube.vertices, np.float32),
            tri_verts=np.asarray(tube.faces, np.uint32),
        )
    )
    # 底端倒角：底小顶大的锥台；顶端平切
    r_big = worm_outer_r() + 1.0
    cone_h = (r_big - chamfer_r) * np.tan(np.radians(50))
    keep = manifold3d.Manifold.cylinder(cone_h, chamfer_r, r_big, 192) + (
        manifold3d.Manifold.cylinder(length - cone_h, r_big, r_big, 192).translate(
            (0, 0, cone_h)
        )
    )
    return _manifold_to_trimesh(tube_m ^ keep)


def _wheel_gap():
    """一个齿槽：蜗杆轴向截面（加侧隙、顶隙）当齿条刀具，绕蜗轮展成的包络。

    蜗轮转 φ 时齿条沿 +y 移 R·φ；换到蜗轮坐标就是齿条平移后再转 −φ。
    """
    # 单条螺纹，只取根圆以上的梯形（再加背面），形状是凸的，相邻位置可以直接取凸包；
    # 根圆以内（x ≥ 53 − 根圆半径）在蜗轮齿顶圆之外，不切蜗轮
    tan_up, tan_down = _flank_tans()
    half = _worm_thread_thickness() / 2 + WORM_BACKLASH
    depth = WORM_PITCH_D / 2 - _worm_root_r()
    ys = np.linspace(-(half + depth * tan_down), half + depth * tan_up, 241)
    xs = WORM_AXIS_X - _worm_ridge(
        ys, flank_extra=WORM_BACKLASH, tip_extra=WORM_TIP_CLEARANCE
    )
    ridge = Polygon(
        list(zip(xs, ys)) + [(WORM_AXIS_X + 5, ys[-1]), (WORM_AXIS_X + 5, ys[0])]
    )
    shapes = []
    for phi in np.radians(np.arange(-28.0, 28.0 + 1e-9, 0.25)):
        moved = affinity.translate(ridge, 0, WHEEL_PITCH_R * phi)
        shapes.append(affinity.rotate(moved, -phi, origin=(0, 0), use_radians=True))
    hulls = [a.union(b).convex_hull for a, b in zip(shapes, shapes[1:])]
    return unary_union(hulls)


def _wheel_section():
    """蜗轮齿宽中面的截面（shapely，转盘坐标 xy）"""
    tip_r = wheel_tip_r()
    blank = (
        Point(0, 0)
        .buffer(tip_r, quad_segs=180)
        .difference(Point(0, 0).buffer(WHEEL_RIM_R_IN, quad_segs=90))
    )
    gap = _wheel_gap()
    gaps = [
        affinity.rotate(gap, 360.0 * k / WHEEL_TEETH, origin=(0, 0))
        for k in range(WHEEL_TEETH)
    ]
    return orient(blank.difference(unary_union(gaps)).simplify(0.005), 1.0)


def wheel_tooth_tip_width():
    """蜗轮中面截面上最窄的齿顶宽（mm）：齿顶圆内 0.02 mm 一圈细环里每个齿的面积 / 0.02"""
    band = 0.02
    tip = wheel_tip_r()
    ring = (
        Point(0, 0)
        .buffer(tip + 1, quad_segs=360)
        .difference(Point(0, 0).buffer(tip - band, quad_segs=360))
    )
    tips = _wheel_section().intersection(ring)
    return min(t.area for t in tips.geoms) / band


def _wheel_twist_deg():
    """斜齿扭转角：节圆上齿面走过 WHEEL_FACE·tanλ，换算成蜗轮转角（度）"""
    tan_l = np.tan(np.radians(worm_lead_angle()))
    return float(np.degrees(WHEEL_FACE * tan_l / WHEEL_PITCH_R))


def _manifold_to_trimesh(m):
    # 不让 trimesh 再合并近邻顶点：manifold 输出本身已闭合，合并反而会弄破细小三角形
    mesh = m.to_mesh64()
    return trimesh.Trimesh(
        np.asarray(mesh.vert_properties)[:, :3],
        np.asarray(mesh.tri_verts),
        process=False,
    )


def make_worm_wheel():
    """60 齿蜗轮齿圈：转盘坐标，轴为 z，齿宽中面在 z = 0。

    中面截面由齿条展成；沿 z 拉伸时扭转（斜齿），配合蜗杆螺旋角。
    蜗轮平放打印，齿都在 xy 平面内，没有悬空。
    """
    twist = _wheel_twist_deg()
    # 蜗杆右旋、轴沿 +y 在蜗轮 +x 一侧：齿面越往 +z 越往 +θ 走（右旋蜗轮）。
    # 截面先倒转半个扭转角，让 z = 0 中面正好是展成的截面
    sec = affinity.rotate(_wheel_section(), -twist / 2, origin=(0, 0))
    contours = [np.asarray(sec.exterior.coords)[:-1]]
    contours += [np.asarray(r.coords)[:-1] for r in sec.interiors]
    cs = manifold3d.CrossSection(contours)
    m = manifold3d.Manifold.extrude(cs, WHEEL_FACE, n_divisions=8, twist_degrees=twist)
    m = m.translate((0, 0, -WHEEL_FACE / 2))
    return _manifold_to_trimesh(m)


def _handwheel():
    """手轮盘：外缘一圈半圆防滑凹槽，盘面在 y = 0～WORM_HANDWHEEL_T（局部 +z 方向）"""
    r = WORM_HANDWHEEL_D / 2
    disc = Point(0, 0).buffer(r, quad_segs=64)
    grooves = [
        Point(r * np.cos(a), r * np.sin(a)).buffer(WORM_HANDWHEEL_GROOVE_R, quad_segs=8)
        for a in np.linspace(0, 2 * np.pi, WORM_HANDWHEEL_GROOVES, endpoint=False)
    ]
    poly = disc.difference(unary_union(grooves))
    wheel = trimesh.creation.extrude_polygon(poly, WORM_HANDWHEEL_T)
    # 盘面到轴的锥形加强（朝上，竖着打印不悬空）
    hub = trimesh.creation.cone(
        radius=WORM_JOURNAL_D / 2 + 4, height=8.0, sections=96
    ).slice_plane([0, 0, 4.0], [0, 0, -1], cap=True)
    hub.apply_translation([0, 0, WORM_HANDWHEEL_T])
    return [wheel, hub]


def make_worm(with_wheel=True):
    """单头蜗杆 + 左右手轮，一体打印（手轮盘面贴平台、蜗杆竖立）。

    蜗杆局部坐标：轴为 +y，啮合段中心 y = 0，手轮在 −y 端（y = WORM_Y_MIN）。
    轴是 Ø WORM_JOURNAL_D 的光圆柱，WORM_JOURNALS 三段是托架的轴承面。
    """
    # 先沿 +z 造（z = y − WORM_Y_MIN），最后把 +z 转到 +y
    shaft_z0 = WORM_HANDWHEEL_T if with_wheel else 0.0
    shaft = trimesh.creation.cylinder(
        radius=WORM_JOURNAL_D / 2,
        segment=[[0, 0, shaft_z0], [0, 0, WORM_LENGTH]],
        sections=96,
    )
    # 转到 +y 后，螺纹局部 θ = π 朝 −x（蜗轮一侧）。让 θ = π 处的螺纹中线正好在
    # 啮合段中心 y = 0（螺纹段内 z = WORM_THREAD_HALF），这样相位 0 对上蜗轮 yaw = 0 的齿槽
    p = _worm_pitch()
    thread = _worm_thread(
        2 * WORM_THREAD_HALF,
        chamfer_r=WORM_JOURNAL_D / 2 - 0.5,
        z_ref=WORM_THREAD_HALF - p / 2,
    )
    thread.apply_translation([0, 0, -WORM_THREAD_HALF - WORM_Y_MIN])
    parts = [shaft, thread] + (_handwheel() if with_wheel else [])
    worm = trimesh.boolean.union(parts, engine="manifold")
    to_y = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    worm.apply_transform(to_y)
    worm.apply_translation([0, WORM_Y_MIN, 0])
    return worm


def worm_phase(yaw_deg):
    """转盘转到 yaw 度时蜗杆转过的弧度，正方向为绕 −y 轴的右手方向。

    蜗杆右旋，人站在手轮这一侧看：手轮逆时针转 worm_phase，转盘（从上往下看）逆时针转 yaw。
    """
    return float(2 * np.pi * yaw_turns(yaw_deg))


def place_worm_for_test(yaw_deg, extra_phase=0.0):
    """把蜗杆（不带手轮，啮合检查用不到）摆到转盘坐标：轴线 x = WORM_AXIS_X、z = 0，
    沿 y，啮合段中心在 y = 0，相位 worm_phase(yaw)（extra_phase 只给反证测试用）"""
    worm = _worm_for_test().copy()
    spin = trimesh.transformations.rotation_matrix(
        worm_phase(yaw_deg) + extra_phase, [0, -1, 0]
    )
    worm.apply_transform(spin)
    worm.apply_translation([WORM_AXIS_X, 0, 0])
    return worm


_WORM_CACHE = {}


def _worm_for_test():
    if "worm" not in _WORM_CACHE:
        _WORM_CACHE["worm"] = make_worm(with_wheel=False)
    return _WORM_CACHE["worm"]
