"""反光板支架 v3：手轮微调版（蜗杆转左右，丝杆转俯仰）。

坐标沿用 v2：x 沿方钢，y 往屋外，z 向上；转盘坐标原点在 (0, 110, 0)。

运动范围的来源（阳台朝向待定，取两种情况的包络）：
- 阳台正对正南：反光板需要左右 ±41.3°、俯仰 24.3°
- 阳台朝向偏 15°：需要左右 ±47.5°、俯仰 32°
所以取左右 YAW_MAX = ±50°，俯仰 TILT_MAX = 0～40°，两种情况都有余量。

自锁：蜗杆和丝杆的螺旋角都 ≤ 6°（PETG 摩擦角约 10° 以上），手松开后板不会自己转。
风载：按板中心受 10 N 推力、2 倍余量估算。

打印件清单（PETG，Bambu A1 mini，不加支撑；main() 导出到 output/foil_bracket_v3/）：
- hook 挂钩（含蜗杆托架、限位凸块、4 片悬臂弹性垫圈）×1，侧放 +x 朝上
- worm_cap 蜗杆托架燕尾卡扣盖 ×3，截面贴平台
- disc 转盘（60 齿蜗轮齿圈 + 顶板）×1，齿圈面贴平台
- disc_bolt 转盘台阶螺丝 ×1、disc_lock_pin 防松方销 ×1
- worm 蜗杆 + 左右手轮 ×1，手轮贴平台竖着打印
- seat 转盘座（铰链耳板、丝杆轴承座、滑块导向墙）×1，底板贴平台
- seat_screw 转盘座台阶螺丝 ×2
- lead_screw 丝杆 + 俯仰手轮 ×1，手轮贴平台竖着打印；screw_clip 丝杆卡簧 ×1
- nut_slider 螺母滑块 ×1；nut_insert 可换螺母 ×1
- tray_strut 板托撑杆一体件 ×1，粘 KT 板那面贴平台
- pivot_pin 撑杆下端卡扣短销 ×2，头贴平台
复用 v2、不用重打（v3 不导出）：clamp_knob 顶紧旋钮 ×1、hinge_pin 铰链销 ×2。
"""

import functools

import manifold3d
import numpy as np
import trimesh
from shapely import affinity
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from foil_reflector_bracket import (
    BAR_THICKNESS,
    BOARD_SIZE,
    BOARD_THICK,
    CLAMP_CUTTER_Y0,
    CLEAR_HOLE_D,
    CLAMP_HEAD_H,
    CLAMP_PROTRUSION,
    CLAMP_Z,
    HOOK_WIDTH,
    INNER_LEG,
    INNER_LEG_Y,
    KNUCKLE_R,
    LEG_DEPTH,
    LUG_R,
    LUG_T,
    LUG_X,
    OUTER_LEG,
    PIN_HEAD_H,
    SHELF_BOT,
    SHELF_TOP,
    THREAD_FLAT,
    THREAD_PITCH,
    TRAY_T,
    YAW_AXIS_Y,
    _box,
    _to_bed,
    _yaw_matrix,
    _X_TO_Z,
    _Z_TO_Y,
    make_clamp_knob,
    make_hinge_pin,
    make_thread_hole_cutter,
    make_thread_rod,
)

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
PROTRUDE_MAX = 17.0  # 伸进屋里不超过方钢内侧面 17 mm（v3 新零件，含手轮）
# 复用的 v2 顶紧旋钮全长 12.5 + 5 = 17.5，螺丝尖贴住方钢时旋钮头凸出 17.5，
# 按 v2 已验收的上限 18（窗纱在 20）检查；17 只约束 v3 新做的零件
CLAMP_PROTRUDE_MAX = 18.0

# ---- 蜗杆零件（蜗杆局部坐标：轴为 +y，啮合段中心 y = 0，手轮在 −y 端）----
WORM_THREAD_HALF = 17.0  # 螺纹段 y = ±17；蜗轮齿顶圆和蜗杆的重叠段只有 ±13
WORM_JOURNAL_D = 12.0  # 光轴（轴颈）直径，比螺纹根径 13.65 细
WORM_HANDWHEEL_D = 60.0
WORM_HANDWHEEL_T = 5.0
WORM_HANDWHEEL_GROOVES = 24  # 手轮外缘防滑凹槽数
WORM_HANDWHEEL_GROOVE_R = 1.6
# 手轮外侧面在装配坐标 y = −15.5：方钢最薄 54 mm 时内侧面在 y = +1，手轮伸进屋里 16.5 ≤ 17。
# 内侧面 −10.5 让开挂钩内腿外面（−10）
WORM_Y_MIN = -(PROTRUDE_MAX - 1.5) - YAW_AXIS_Y  # −125.5（啮合点在装配 y = YAW_AXIS_Y）
WORM_LENGTH = 154.5  # 整根蜗杆（含手轮）长度，≤ 180
WORM_Y_MAX = WORM_Y_MIN + WORM_LENGTH  # 29：前端轴颈伸过啮合点（装配 y = 139）
# 三段轴颈（蜗杆局部 y 范围），Task 3 的托架在这里托住蜗杆：
# 螺纹段后端、螺纹段前端、手轮后面（装配 y = −4～8，挂钩内腿内面 −3 之后）
WORM_JOURNALS = (
    (WORM_Y_MIN + WORM_HANDWHEEL_T + 6.5, WORM_Y_MIN + WORM_HANDWHEEL_T + 18.5),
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


def _helical_tube(u0, u1, pitch, radius_fn, breaks, n_theta=192, n_rows=48):
    """沿 +z 的单头右旋螺纹“管”（manifold），两端多出两圈，调用方再求交截齐。

    radius_fn(u)：螺纹轴向截面，周期 pitch；breaks：一个周期内齿形拐点的 u。
    网格沿螺旋线排：顶点 (θ, u) 在 z = u + p·θ/2π，同一行 u 半径不变，
    行距里插入齿形拐点，齿面都是平整的螺旋面（齿形角处处与轴向截面一致）。
    （v2 的 _threaded_cylinder 用 (θ, z) 网格，会把齿形拐角切成比齿面更平的小斜面。）
    覆盖 z ∈ [u0, u1]（两端各多两个周期，端口扇形封到轴上）。
    """
    p = pitch
    breaks = np.mod(np.asarray(breaks, float), p)
    q = np.linspace(0, p, n_rows, endpoint=False)
    # 去掉离拐点太近的均匀行，免得出现极窄的扭曲四边形
    near = np.abs((q[:, None] - breaks[None, :] + p / 2) % p - p / 2).min(axis=1)
    q = np.sort(np.concatenate([q[near > p / (2 * n_rows)], breaks]))
    n_per = len(q)
    start = np.floor(u0 / p) * p - 2 * p
    periods = int(np.ceil((u1 - start) / p)) + 2
    u = (np.arange(periods)[:, None] * p + q[None, :]).ravel() + start
    n_rows = len(u)
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    tt, uu = np.meshgrid(theta, u)  # 行 = u，列 = θ
    rr = radius_fn(uu)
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
        first = next(iter(nxt))
        cycle = [first]
        while nxt[cycle[-1]] != first:
            cycle.append(nxt.pop(cycle[-1]))
        nxt.pop(cycle[-1])
        c = len(verts)
        verts.append([0.0, 0.0, float(np.mean([verts[i][2] for i in cycle]))])
        fans += [[c, a, b] for a, b in zip(cycle, cycle[1:] + cycle[:1])]
    tube = trimesh.Trimesh(np.array(verts), np.vstack([faces, fans]), process=False)
    return manifold3d.Manifold(
        manifold3d.Mesh(
            vert_properties=np.asarray(tube.vertices, np.float32),
            tri_verts=np.asarray(tube.faces, np.uint32),
        )
    )


def _worm_thread(length, chamfer_r, z_ref):
    """沿 +z 的单头右旋蜗杆螺纹段，底面 z = 0。螺纹中线在 θ = 0 时过 z = z_ref。

    v2 的 _threaded_cylinder 是对称 60° 牙型（齿形角约 26° 且平台比例固定），不是蜗杆的
    不对称梯形齿条齿形。这里用 _helical_tube，朝下齿面处处正好 WORM_FLANK_DOWN。
    先造一段两端多出的螺旋管，再和底端倒角锥台（离水平面 50°）、顶面求交截齐。
    """
    tube_m = _helical_tube(
        0.0,
        length,
        _worm_pitch(),
        lambda u: _worm_radius(u - z_ref),
        _worm_profile_breaks() + z_ref,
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


def make_worm_wheel(face=WHEEL_FACE):
    """60 齿蜗轮齿圈：转盘坐标，轴为 z，齿宽中面在 z = 0。

    中面截面由齿条展成；沿 z 拉伸时扭转（斜齿），配合蜗杆螺旋角。
    蜗轮平放打印，齿都在 xy 平面内，没有悬空。
    face：齿宽，只在检查“转盘边转边落到装好的蜗杆上”时加长（扭转率不变）。
    """
    twist = _wheel_twist_deg() * face / WHEEL_FACE
    # 蜗杆右旋、轴沿 +y 在蜗轮 +x 一侧：齿面越往 +z 越往 +θ 走（右旋蜗轮）。
    # 截面先倒转半个扭转角，让 z = 0 中面正好是展成的截面
    sec = affinity.rotate(_wheel_section(), -twist / 2, origin=(0, 0))
    contours = [np.asarray(sec.exterior.coords)[:-1]]
    contours += [np.asarray(r.coords)[:-1] for r in sec.interiors]
    cs = manifold3d.CrossSection(contours)
    n_div = max(8, int(np.ceil(face)))
    m = manifold3d.Manifold.extrude(cs, face, n_divisions=n_div, twist_degrees=twist)
    m = m.translate((0, 0, -face / 2))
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


# ===================== 新挂钩、转盘（Task 3）=====================
# 叠高（装配坐标，z 向上）：托架顶面 SHELF_TOP = 12 → 转盘底面高 DISC_GAP → 蜗轮齿圈
# （齿宽 8，在转盘最下面）→ 齿圈之上是 r = DISC_PLATE_R 的顶板，顶面 DISC_TOP。
# 蜗杆轴高 WORM_Z 就是蜗轮齿宽中面的高度。
DISC_GAP = 0.3  # 转盘底面离托架顶面
DISC_BOT = SHELF_TOP + DISC_GAP  # 12.3
WORM_Z = DISC_BOT + WHEEL_FACE / 2  # 16.3
DISC_PLATE_R = 40.0  # 齿圈之上的顶板半径：离蜗杆齿顶（x = 43.9）留 3.9
DISC_PLATE_T = 5.0
DISC_TOP = WORM_Z + WHEEL_FACE / 2 + DISC_PLATE_T  # 25.3

# ---- 左右限位：挂钩托架顶面上一个凸块，转盘底面一条弧形槽，槽两端就是 ±50° 的挡块 ----
YAW_STOP_DEG = 50
STOP_R = 26.5  # 凸块顶面中线半径，在转盘坐标 180° 方向（−x 一侧，远离蜗杆）
STOP_TOP_W = 2.5  # 凸块顶面径向宽；两侧 45° 斜面往下放宽（侧放打印不悬空）
STOP_H = 4.5  # 凸块高出托架顶面
STOP_HALF_DEG = 6.5  # 凸块角宽的一半：两个侧面是径向平面，碰槽端面
STOP_CLEAR = 0.4  # 槽与凸块的径向间隙

# ---- 台阶螺丝：从托架下面往上穿过托架，拧进转盘中心的 M12 内螺纹，随转盘转 ----
BOLT_SHOULDER_D = 16.0  # 光杆段，就是转盘的转轴
BOLT_HOLE_D = 16.4  # 托架上的通孔，径向间隙 0.2
HEAD_GAP = 0.2  # 螺丝头离托架底面
BOLT_HEAD_D = 28.0
BOLT_HEAD_H = 6.0
BOLT_SHOULDER_LEN = DISC_BOT - (SHELF_BOT - HEAD_GAP)  # 18.5：台阶顶住转盘底面
BOLT_THREAD_LEN = DISC_TOP - 0.5 - (DISC_BOT - 1)  # 螺纹段，尖端低于转盘顶面 0.5
BOLT_Z0 = SHELF_BOT - HEAD_GAP - BOLT_HEAD_H  # 螺丝头底面高度
# 防松：螺丝随转盘转，螺丝头在托架底面上蹭，摩擦力矩随左右换向，会把螺丝慢慢拧松。
# 拧紧后从转盘顶面往下插一根方销：转盘上一个方孔、螺丝尖端一圈 12 条竖槽，都骑在
# 螺纹缝 r = LOCK_R 上，方销一半在转盘里、一半在螺丝槽里，螺丝就不能相对转盘转。
# 12 条槽：拧到台阶贴住后最多倒回 30°（轴向 0.21 mm）就有一条槽对上方孔。
# 所以转盘最多被掀起 HEAD_GAP + 0.21 ≈ 0.41 mm（< 0.5）。
# 方销上面被转盘座（Task 4）压住，下面落在槽底。
LOCK_R = 6.0  # 方销中心离转轴（螺丝外螺纹大径处）
LOCK_PIN = 2.0  # 方销截面边长
LOCK_CLEAR = 0.15  # 方孔、竖槽每边间隙
LOCK_LEN = 5.0  # 方销长
LOCK_SLOTS = 12
LOCK_Z1 = DISC_TOP - 0.3  # 方销顶面（低于转盘顶面）
LOCK_Z0 = LOCK_Z1 - LOCK_LEN

# ---- 弹性垫圈：托架顶面 4 片悬臂，片尖的凸点顶住转盘底面 ----
# 转盘被垫圈往上推，直到螺丝头贴住托架底面（上移 HEAD_GAP）；这时凸点仍压进 WASHER_PRELOAD。
# 所以模型里（转盘在名义高度）凸点比转盘底面高 HEAD_GAP + WASHER_PRELOAD = 0.6。
WASHER_PRELOAD = 0.4
WASHER_PAD_TOP = DISC_BOT + HEAD_GAP + WASHER_PRELOAD  # 12.9
# 凸点中心（转盘坐标 x, y）。悬臂沿 +x 伸出，根部在 −x 端：侧放打印（+x 朝上）时悬臂
# 从根部竖直往上长，自由端在上面，不悬空。+x 一侧两片避开螺丝孔，−x 一侧两片避开限位凸块，
# 凸点都在转盘底面实心处（离转轴 < 弧形槽内径 20.65，或在弧形槽角度范围外）
WASHER_PADS = ((19.05, 11.0), (19.05, -11.0), (-14.7, 8.5), (-14.7, -8.5))
WASHER_ARM_L = 13.0  # 悬臂长（根部到凸点中心）
WASHER_ARM_W = 4.0
WASHER_ARM_T = 1.6  # 悬臂厚，下面留 1.2 的变形空间
WASHER_POCKET_DEPTH = 2.8
WASHER_PAD = 2.5  # 凸点边长
# 悬臂常态变形 0.4～0.6 mm：应变 3·t·δ/(2L²) ≤ 0.85%（PETG 可反复弯；转盘被压到托架顶面时
# 最多 0.9、约 1.3%，见整机装配一节），
# 每片推力 3EIδ/L³ ≈ 2.2 N（E ≈ 2 GPa），四片约 6～9 N，只用来消轴向晃动

# ---- 风载和手力估算（板中心受 10 N 推力，2 倍余量 → 20 N）----
# 板中心离转向轴水平约 0.18 m，转向力矩 ≤ 20 N × 0.18 m ≈ 3.6 N·m，
# 蜗轮节圆切向力（= 蜗杆轴向力）Fa ≈ 3.6 / 0.045 ≈ 80 N：
# - 轴向推力：+y 由螺纹平端面压 J3 端面（半圈环面约 35 mm²，≈ 2 MPa）；−y 由螺纹倒角锥面
#   压 J2 孔边（半圈窄环约 6 mm²，≈ 13 MPa，PETG 压缩强度约 50 MPa）。
# - 径向分离力 ≤ Fa·tan45° ≈ 80 N（45° 齿面一侧），J2、J3 各约 40 N，经孔下半边的 45° 斜面
#   一半变成向上的力，由盖子的燕尾榫承受（榫面约 10.5 × 4 mm，剪应力 ≈ 1 MPa）。
# - 限位：手在手轮边缘用 20 N 硬拧（0.6 N·m），经 60:1、效率 0.2～0.4 到转盘约 7～14 N·m，
#   凸块（r = 26.5）受 270～540 N，接触面约 28 mm²，≈ 10～19 MPa，到限位后不要硬拧。
# - 台阶螺丝：掀翻力矩约 20 N × 0.15 m = 3 N·m，由螺丝头压托架底面承受（力臂约 11 mm，
#   ≈ 270 N）；M12 螺纹在转盘里旋合 13 mm，牙根剪切面约 245 mm²，≈ 1 MPa。

# ---- 挂钩本体（照 v2 的侧面轮廓）----
HOOK_SHELF_END = YAW_AXIS_Y + 36.0  # 托架末端
BRACE_END_Y = 94.0  # 外腿斜撑和托架底面的交点：让开螺丝头（y ≥ 96）

# ---- 蜗杆托架：挂钩 +x 侧伸出一条横梁，三处托住蜗杆的轴颈 ----
# 挂钩侧放打印（+x 朝上）：托架孔的 +x 一侧是打印时的孔顶。孔上半边做不成
# （上半边的材料下面就是孔，没有东西托着），所以托架只托下半边，
# 下半边靠 +x 的地方做成 45° 斜面（泪滴）。上半边是单独打印的盖子，沿 y 滑进燕尾槽。
JOURNAL_CLEAR = 0.25  # 轴颈径向间隙
BORE_R = WORM_JOURNAL_D / 2 + JOURNAL_CLEAR  # 6.25
THRUST_CLEAR = 0.2  # 蜗杆端面到托架端面的轴向间隙
CRADLE_X0 = HOOK_WIDTH / 2  # 35：横梁贴着挂钩 +x 侧面
CRADLE_X1 = 68.0  # 托架外侧面
BEAM_TOP = WORM_Z - (WORM_PITCH_D / 2 + WORM_ADDENDUM) - 0.7  # 6.5：螺纹段下面留 0.7
# J2、J3 挨着蜗轮：齿圈（r ≤ 45.8，z ≥ DISC_BOT）在 x ≤ 42.8 处。托架高于转盘底面的部分
# 从 x = 43.3 起按 45° 往上长（侧放打印不悬空），离齿圈 ≥ 0.5
CRADLE_LEFT_X = 43.3
CRADLE_LEFT_Z = DISC_BOT - 0.5
CAP_WALL = 2.0
CAP_GAP = 0.15  # 盖子和托架、燕尾的间隙
CAP_LEN = 10.5
GROOVE_Z = 11.0  # 燕尾槽中心高（托架 +x 侧面上）
GROOVE_H = 4.0  # 槽口高
GROOVE_DEPTH = 2.0
GROOVE_UNDERCUT = 15.0  # 燕尾斜角（度）
GROOVE_END_WALL = 1.0  # 槽一端封死，盖子滑到这里停住
WORM_INSERT_DIR = (0.0, 0.0, -1.0)  # 蜗杆从上面竖直放进托架
# 盖子的卡扣：盖子盖在托架顶面（z = WORM_Z）那段做一根沿 y 的悬臂，悬臂末端底下一条
# 三角凸棱，滑到位时落进托架顶面上的三角凹槽。风吹振动也推不出来，要用手把盖子往外拉
# （悬臂抬 0.3 mm 越过凹槽边）才能取下。悬臂沿 y，盖子截面贴平台打印时悬臂竖着、根部在下
LATCH_X = (9.5, 13.5)  # 悬臂在盖子局部 dx 的范围（盖在托架顶面 x 61.84～68 那段上）
LATCH_SLOT = 0.6  # 悬臂两侧和上方的缝
LATCH_T = 1.5  # 悬臂厚（z）
LATCH_ROOT_Y = 1.5  # 悬臂根部（盖子局部 y），自由端朝 +y
LATCH_BUMP_Y = 8.75  # 凸棱中心（盖子局部 y）
LATCH_BUMP_HALF = 0.75  # 凸棱半宽（y）
LATCH_BUMP_H = 0.45  # 凸棱高：盖子底面离托架顶面 0.15，压进 0.3
LATCH_BUMP_X = (10.5, 12.5)
DIMPLE_HALF = 0.95  # 托架顶面凹槽半宽（y）
DIMPLE_DEPTH = 0.55
# 悬臂越过凹槽边时弯 0.3 mm：应变 3·t·δ/(2L²) ≈ 1%，推力约 4 N


def _thread_cone_y(r):
    """蜗杆螺纹段 −y 端倒角锥面在半径 r 处的 y（蜗杆局部坐标，见 _worm_thread）"""
    return -WORM_THREAD_HALF + (r - (WORM_JOURNAL_D / 2 - 0.5)) * np.tan(np.radians(50))


# 三处托架的 y 范围（装配坐标）：J1 在手轮后面，J2、J3 在螺纹段两端。
# 轴向推力由托架端面承受：+y 由螺纹平端面（局部 y = 17）顶 J3 的 −y 端面，
# −y 由螺纹倒角锥面顶 J2 的 +y 端面（在孔边 r = BORE_R 处接触）
CRADLES = (
    (WORM_JOURNALS[0][0] + YAW_AXIS_Y, WORM_JOURNALS[0][1] + YAW_AXIS_Y),
    (
        WORM_JOURNALS[1][0] + YAW_AXIS_Y,
        _thread_cone_y(BORE_R) - THRUST_CLEAR + YAW_AXIS_Y,
    ),
    (WORM_THREAD_HALF + THRUST_CLEAR + YAW_AXIS_Y, WORM_JOURNALS[2][1] + YAW_AXIS_Y),
)
# 燕尾槽的 y 范围：一端开口（盖子从没有托架的光轴段滑进来），另一端封死。
# J1、J3 的盖子从 +y 滑进（J3 从轴端套进），J2 的盖子从 −y 滑进
_GROOVE_SIDE = (-1, +1, -1)  # 封死的一端：−1 = −y 端，+1 = +y 端
CRADLE_TOP_Z = WORM_Z  # 托架顶面（孔中心高）
CAP_TOP_Z = WORM_Z + BORE_R + CAP_WALL  # 盖子顶面 24.55，给 Task 4 转盘座避让用


def yaw_matrix(yaw_deg):
    """转盘坐标 → 装配坐标（同 v2）"""
    return _yaw_matrix(yaw_deg)


def worm_local_to_assembly():
    """蜗杆局部坐标（轴 +y，啮合段中心 y = 0）→ 装配坐标：轴线 x = WORM_AXIS_X、z = WORM_Z，
    啮合段中心在 y = YAW_AXIS_Y"""
    m = np.eye(4)
    m[:3, 3] = [WORM_AXIS_X, YAW_AXIS_Y, WORM_Z]
    return m


def place_worm(yaw_deg=0.0):
    """整根蜗杆（含手轮），装配坐标，相位与转盘转角 yaw 啮合"""
    if "worm_full" not in _WORM_CACHE:
        _WORM_CACHE["worm_full"] = make_worm(with_wheel=True)
    worm = _WORM_CACHE["worm_full"].copy()
    worm.apply_transform(
        trimesh.transformations.rotation_matrix(worm_phase(yaw_deg), [0, -1, 0])
    )
    worm.apply_transform(worm_local_to_assembly())
    return worm


def _extrude_xz(poly, y0, y1):
    """(x, z) 截面沿 y 拉伸到 [y0, y1]"""
    m = trimesh.creation.extrude_polygon(poly, y1 - y0)
    # 局部 (u, v, w) → (u, y1 − w, v)，行列式 +1
    m.apply_transform(
        np.array([[1, 0, 0, 0], [0, 0, -1, y1], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    )
    return m


def _revolve_rz(poly, a0_deg, a1_deg, segments=360):
    """(r, z) 截面绕 z 轴从 a0 转到 a1（度），转盘坐标"""
    cs = manifold3d.CrossSection([np.asarray(orient(poly, 1.0).exterior.coords)[:-1]])
    n = max(4, int(segments * (a1_deg - a0_deg) / 360))
    m = manifold3d.Manifold.revolve(cs, n, a1_deg - a0_deg).rotate((0, 0, a0_deg))
    return _manifold_to_trimesh(m)


def _stop_section():
    """限位凸块的径向截面 (r, z)：顶面窄、两侧 45°，底部伸进托架 1 mm"""
    lo = SHELF_TOP - 1.0
    top = SHELF_TOP + STOP_H
    a, b = STOP_R - STOP_TOP_W / 2, STOP_R + STOP_TOP_W / 2
    d = top - lo
    return Polygon([(a - d, lo), (b + d, lo), (b, top), (a, top)])


def _teardrop(cx, cy, r, n=96):
    """泪滴形孔截面：圆 + 朝 +x 的 45° 尖顶（两条切线交在 (cx + r√2, cy)）"""
    a = np.radians(np.linspace(45, 315, n))
    pts = np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])
    return Polygon(np.vstack([pts, [cx + r * np.sqrt(2), cy]]))


def _bore_xz():
    """托架孔 (x, z)：圆孔 + 朝 +x 的 45° 泪滴（下半边那条斜面起作用）"""
    return _teardrop(WORM_AXIS_X, WORM_Z, BORE_R)


def _cradle_xz():
    """蜗杆托架截面 (x, z)：只托孔的下半边，顶面在孔中心高；
    左边从 (CRADLE_LEFT_X, CRADLE_LEFT_Z) 起 45° 往上，避开蜗轮齿圈"""
    box = Polygon(
        [
            (CRADLE_LEFT_X - (CRADLE_LEFT_Z - BEAM_TOP + 1), BEAM_TOP - 1),
            (CRADLE_X1, BEAM_TOP - 1),
            (CRADLE_X1, CRADLE_TOP_Z),
            (CRADLE_LEFT_X + (CRADLE_TOP_Z - CRADLE_LEFT_Z), CRADLE_TOP_Z),
        ]
    )
    return box.difference(_bore_xz())


def _groove_xz(clear=0.0):
    """托架 +x 侧面上的燕尾槽截面 (x, z)：槽口高 GROOVE_H，往里越深越宽。
    clear > 0 时往里缩，得到盖子上的燕尾榫"""
    t = np.tan(np.radians(GROOVE_UNDERCUT)) * GROOVE_DEPTH
    x1, x0 = CRADLE_X1, CRADLE_X1 - GROOVE_DEPTH
    z0, z1 = GROOVE_Z - GROOVE_H / 2, GROOVE_Z + GROOVE_H / 2
    g = Polygon(
        [
            (x1 + 0.6, z0),
            (x1 + 0.6, z1),
            (x1, z1),
            (x0, z1 + t),
            (x0, z0 - t),
            (x1, z0),
        ]
    )
    if clear > 0:
        g = g.buffer(-clear, join_style="mitre")
    return g


def _groove_y(i):
    """第 i 处托架燕尾槽的 y 范围（一端封死、一端开口）"""
    y0, y1 = CRADLES[i]
    if _GROOVE_SIDE[i] < 0:
        return y0 + GROOVE_END_WALL, y1 + 1.0
    return y0 - 1.0, y1 - GROOVE_END_WALL


def _cap_y0(i):
    """第 i 个盖子滑到位后的 y 起点：顶住燕尾槽封死的一端，留 0.1"""
    g0, g1 = _groove_y(i)
    if _GROOVE_SIDE[i] < 0:
        return g0 + 0.1
    return g1 - 0.1 - CAP_LEN


def _cap_xz():
    """盖子截面（相对蜗杆轴线的 dx, dz）：罩住轴颈上半边，往 +x 盖过托架顶面，
    再沿托架 +x 侧面往下，燕尾榫插进槽里。盖子沿 y 滑进去，到位后由悬臂卡扣
    （make_worm_cap 里加的凸棱）锁住不往回滑；蜗杆被往上推（齿面 45° 一侧的分离力经孔的
    斜面变成向上的力）时由燕尾榫承受，卡扣不受这个力"""
    ox, oz = WORM_AXIS_X, WORM_Z
    top = BORE_R + CAP_WALL
    right = CRADLE_X1 - ox  # 15
    body = Polygon(
        [
            (-top, CAP_GAP),
            (right + CAP_GAP, CAP_GAP),
            (right + CAP_GAP, GROOVE_Z - GROOVE_H / 2 - 1.2 - oz),
            (right + CAP_GAP + CAP_WALL, GROOVE_Z - GROOVE_H / 2 - 1.2 - oz),
            (right + CAP_GAP + CAP_WALL, top),
            (-top, top),
        ]
    )
    body = body.difference(Point(0, 0).buffer(BORE_R, quad_segs=64))
    tongue = affinity.translate(_groove_xz(CAP_GAP), -ox, -oz)
    return orient(body.union(tongue), 1.0)


def make_worm_cap():
    """蜗杆托架的盖子（三处通用，打印 3 个）。局部坐标：蜗杆轴线在 x = z = 0，沿 +y 长 CAP_LEN。
    截面贴平台打印（print_orient_cap），各面都是竖直的"""
    cap = _extrude_xz(_cap_xz(), 0.0, CAP_LEN)
    x0, x1 = LATCH_X
    g = LATCH_SLOT
    # 挖出悬臂周围的缝（底面和 +y 端面开口），再把悬臂和凸棱加回去
    slot = _box(x0 - g, x1 + g, LATCH_ROOT_Y, CAP_LEN + 1, -1, CAP_GAP + LATCH_T + g)
    arm = _box(x0, x1, LATCH_ROOT_Y - 0.5, CAP_LEN - 1.0, CAP_GAP, CAP_GAP + LATCH_T)
    bump = _prism_x(
        Polygon(
            [
                (LATCH_BUMP_Y - LATCH_BUMP_HALF, CAP_GAP + 0.01),
                (LATCH_BUMP_Y + LATCH_BUMP_HALF, CAP_GAP + 0.01),
                (LATCH_BUMP_Y, CAP_GAP - LATCH_BUMP_H),
            ]
        ),
        *LATCH_BUMP_X,
    )
    cap = trimesh.boolean.difference([cap, slot], engine="manifold")
    return trimesh.boolean.union([cap, arm, bump], engine="manifold")


def _prism_x(poly_yz, x0, x1):
    """(y, z) 截面沿 x 拉伸到 [x0, x1]"""
    m = trimesh.creation.extrude_polygon(orient(poly_yz, 1.0), x1 - x0)
    m.apply_transform(
        np.array([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    )
    return m


def _latch_dimples():
    """托架顶面上给盖子卡扣用的三角凹槽（装配坐标），每处托架一条，沿 x"""
    cuts = []
    for i in range(len(CRADLES)):
        yc = _cap_y0(i) + LATCH_BUMP_Y
        tri = Polygon(
            [
                (yc - DIMPLE_HALF, WORM_Z + 0.01),
                (yc + DIMPLE_HALF, WORM_Z + 0.01),
                (yc, WORM_Z - DIMPLE_DEPTH),
            ]
        )
        x0 = WORM_AXIS_X + LATCH_BUMP_X[0] - 0.5
        x1 = WORM_AXIS_X + LATCH_BUMP_X[1] + 0.5
        cuts.append(_prism_x(tri, x0, x1))
    return cuts


def place_worm_caps():
    """三个盖子滑到位后的位置（装配坐标），合成一个 mesh"""
    caps = []
    for i in range(len(CRADLES)):
        c = make_worm_cap()
        c.apply_translation([WORM_AXIS_X, _cap_y0(i), WORM_Z])
        caps.append(c)
    return trimesh.util.concatenate(caps)


def print_orient_cap(cap):
    """盖子打印朝向：截面贴平台（局部 +y 朝上）"""
    cap = cap.copy()
    cap.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    return _to_bed(cap)


def _hook_profile():
    """挂钩侧面轮廓 (y, z)：照 v2，托架顶面平整；斜撑在 BRACE_END_Y 接上托架底面"""
    y_in = INNER_LEG_Y - INNER_LEG
    y_out = BAR_THICKNESS + OUTER_LEG
    return Polygon(
        [
            (y_in, -LEG_DEPTH),
            (INNER_LEG_Y, -LEG_DEPTH),
            (INNER_LEG_Y, 0),
            (BAR_THICKNESS, 0),
            (BAR_THICKNESS, -LEG_DEPTH),
            (y_out, -LEG_DEPTH),
            (BRACE_END_Y, SHELF_BOT),
            (HOOK_SHELF_END, SHELF_BOT),
            (HOOK_SHELF_END, SHELF_TOP),
            (y_in, SHELF_TOP),
        ]
    )


def _washer_fingers():
    """4 片悬臂垫圈：返回 (要挖掉的槽, 悬臂和凸点)，装配坐标。
    悬臂沿 +x，根部在 −x 端连着槽壁；槽比悬臂宽 1.5（两侧和自由端外面），下面留 1.2"""
    pockets, arms = [], []
    h = WASHER_PAD / 2
    for px, py in WASHER_PADS:
        py += YAW_AXIS_Y
        root = px - WASHER_ARM_L
        w = WASHER_ARM_W / 2
        pockets.append(
            _box(
                root,
                px + h + 1.5,
                py - w - 1.5,
                py + w + 1.5,
                SHELF_TOP - WASHER_POCKET_DEPTH,
                SHELF_TOP + 1,
            )
        )
        arms.append(
            _box(
                root - 0.5, px + h, py - w, py + w, SHELF_TOP - WASHER_ARM_T, SHELF_TOP
            )
        )
        arms.append(
            _box(px - h, px + h, py - h, py + h, SHELF_TOP - 0.01, WASHER_PAD_TOP)
        )
    return pockets, arms


def build_hook(with_washer=True):
    """新挂钩（装配坐标）：v2 的扣方钢部分 + 平整的托架顶面（转向轴处台阶螺丝通孔、
    限位凸块、弹性垫圈）+ +x 侧的蜗杆托架（三处托住蜗杆轴颈）。
    with_washer=False 去掉弹性垫圈，转盘和挂钩的干涉检查用。"""
    hook = trimesh.creation.extrude_polygon(_hook_profile(), HOOK_WIDTH)
    hook.apply_transform(
        np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    )
    hook.apply_translation([-HOOK_WIDTH / 2, 0, 0])
    y_first, y_last = CRADLES[0][0], CRADLES[-1][1]
    beam = [
        # 横梁：方钢上方那段坐在方钢顶面（z ≥ 0），托架段往下并进托架
        _box(CRADLE_X0 - 0.5, CRADLE_X1, y_first, BAR_THICKNESS, 0, BEAM_TOP),
        _box(CRADLE_X0 - 0.5, CRADLE_X1, BAR_THICKNESS, y_last, SHELF_BOT, BEAM_TOP),
    ]
    cradles = [_extrude_xz(_cradle_xz(), y0, y1) for y0, y1 in CRADLES]
    stop = _revolve_rz(_stop_section(), 180 - STOP_HALF_DEG, 180 + STOP_HALF_DEG)
    stop.apply_translation([0, YAW_AXIS_Y, 0])
    hook = trimesh.boolean.union([hook] + beam + cradles + [stop], engine="manifold")

    cuts = [_extrude_xz(_groove_xz(), *_groove_y(i)) for i in range(len(CRADLES))]
    # 台阶螺丝通孔：侧放打印时 +x 朝上，孔顶做泪滴；转盘被蜗杆推向 −x，受力在圆的一侧
    hole = _teardrop(0, 0, BOLT_HOLE_D / 2)
    hole = trimesh.creation.extrude_polygon(hole, SHELF_TOP - SHELF_BOT + 2)
    hole.apply_translation([0, YAW_AXIS_Y, SHELF_BOT - 1])
    cuts.append(hole)
    clamp_cutter = make_thread_hole_cutter(INNER_LEG + 4, roof_dir=(1, 0))
    clamp_cutter.apply_transform(_Z_TO_Y)
    clamp_cutter.apply_translation([0, CLAMP_CUTTER_Y0, CLAMP_Z])
    cuts.append(clamp_cutter)
    cuts += _latch_dimples()
    pockets, arms = _washer_fingers()
    if with_washer:
        cuts += pockets
    hook = trimesh.boolean.difference([hook] + cuts, engine="manifold")
    if with_washer:
        hook = trimesh.boolean.union([hook] + arms, engine="manifold")
    return hook


def print_orient_hook(hook):
    """挂钩打印朝向：侧放，+x 朝上（同 v2），轮廓面贴平台"""
    hook = hook.copy()
    hook.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [0, 1, 0]))
    return _to_bed(hook)


def build_clamp_check(actual_thickness):
    """实际厚度的方钢装进新挂钩，顶紧螺丝拧到螺丝尖贴住方钢。返回 (挂钩, 方钢, 螺丝)"""
    hook = build_hook()
    inner_face = BAR_THICKNESS - actual_thickness
    bar = _box(-50, 50, inner_face, BAR_THICKNESS, -60, 0)
    screw = make_clamp_knob()
    origin_y = inner_face - CLAMP_PROTRUSION  # 螺丝局部 z=0（旋钮头外表面）的 y
    delta = (origin_y + CLAMP_HEAD_H - 1 - CLAMP_CUTTER_Y0) % THREAD_PITCH
    screw.apply_transform(
        trimesh.transformations.rotation_matrix(
            2 * np.pi * delta / THREAD_PITCH, [0, 0, 1]
        )
    )
    screw.apply_transform(_Z_TO_Y)
    screw.apply_translation([0, origin_y, CLAMP_Z])
    return hook, bar, screw


def build_disc():
    """转盘（转盘坐标，z 同装配坐标）：60 齿蜗轮齿圈在下（齿宽中面在 WORM_Z），
    上面是 r = DISC_PLATE_R 的顶板，顶面 DISC_TOP。中心 M12 内螺纹给台阶螺丝；
    底面一条弧形槽套住挂钩上的限位凸块，槽两端在 ±YAW_STOP_DEG 挡住凸块。
    顶面两个 M12 盲螺纹孔（SEAT_SCREW_XY）给转盘座的台阶螺丝（Task 4）。
    齿圈面贴平台正着打印：顶板比齿圈小，弧形槽顶是 45° 尖顶，都不悬空。"""
    wheel = make_worm_wheel()
    wheel.apply_translation([0, 0, WORM_Z])
    core = trimesh.creation.cylinder(
        radius=WHEEL_RIM_R_IN + 0.5,
        segment=[[0, 0, DISC_BOT], [0, 0, DISC_TOP]],
        sections=180,
    )
    plate = trimesh.creation.cylinder(
        radius=DISC_PLATE_R,
        segment=[[0, 0, WORM_Z + WHEEL_FACE / 2 - 0.5], [0, 0, DISC_TOP]],
        sections=180,
    )
    disc = trimesh.boolean.union([wheel, core, plate], engine="manifold")
    thread = make_thread_hole_cutter(DISC_TOP - DISC_BOT + 2)
    thread.apply_translation([0, 0, DISC_BOT - 1])
    # 弧形槽：凸块截面放大 STOP_CLEAR，顶上加 45° 尖顶；两端是径向平面
    sec = _stop_section().buffer(STOP_CLEAR, join_style="mitre")
    (x0, z0, x1, z1) = sec.bounds
    top_pts = [p for p in sec.exterior.coords if p[1] > z1 - 1e-6]
    a, b = min(p[0] for p in top_pts), max(p[0] for p in top_pts)
    roof = Polygon([(a, z1 - 0.01), (b, z1 - 0.01), ((a + b) / 2, z1 + (b - a) / 2)])
    sec = sec.union(roof)
    sec = sec.union(
        Polygon([(x0, z0 - 2), (x1, z0 - 2), (x1, z0 + 0.1), (x0, z0 + 0.1)])
    )
    half = YAW_STOP_DEG + STOP_HALF_DEG
    channel = _revolve_rz(sec, 180 - half, 180 + half)
    lock = _lock_prism(0.0, LOCK_Z0 - 0.2, DISC_TOP + 1)
    seat_holes = []
    for x, y in SEAT_SCREW_XY:
        c = make_thread_hole_cutter(SEAT_SCREW_HOLE_DEPTH + 1)
        c.apply_translation([x, y, SEAT_SCREW_HOLE_Z0])
        seat_holes.append(c)
    return trimesh.boolean.difference(
        [disc, thread, channel, lock, _seat_drain()] + seat_holes, engine="manifold"
    )


def _seat_drain():
    """导向墙之间的排水孔（转盘坐标），竖直穿过转盘座底板和转盘"""
    x, y = SEAT_DRAIN_XY
    return trimesh.creation.cylinder(
        radius=DRAIN_R, segment=[[x, y, DISC_BOT - 1], [x, y, SEAT_BASE_TOP + 1]]
    )


def _lock_prism(angle_deg, z0, z1, grow=LOCK_CLEAR):
    """骑在 r = LOCK_R 上的方柱（转盘坐标），边长 LOCK_PIN + 2·grow，径向朝 angle_deg"""
    a = LOCK_PIN / 2 + grow
    b = _box(LOCK_R - a, LOCK_R + a, -a, a, z0, z1)
    b.apply_transform(
        trimesh.transformations.rotation_matrix(np.radians(angle_deg), [0, 0, 1])
    )
    return b


def make_disc_lock_pin():
    """防松方销（局部坐标：截面中心在原点，沿 z 长 LOCK_LEN），侧面贴平台躺着打印"""
    return _box(-LOCK_PIN / 2, LOCK_PIN / 2, -LOCK_PIN / 2, LOCK_PIN / 2, 0, LOCK_LEN)


def place_disc_lock_pin(yaw_deg=0.0):
    """方销插在转盘方孔里（装配坐标）"""
    pin = make_disc_lock_pin()
    pin.apply_translation([LOCK_R, 0, LOCK_Z0])
    pin.apply_transform(yaw_matrix(yaw_deg))
    return pin


def make_disc_bolt():
    """台阶螺丝：螺丝头（带防滑凹槽）在下，z = 0 起；光杆 Ø16 是转盘的转轴；
    顶上 M12 外螺纹拧进转盘。螺丝头贴平台竖着打印。"""
    head = trimesh.creation.cylinder(
        radius=BOLT_HEAD_D / 2, segment=[[0, 0, 0], [0, 0, BOLT_HEAD_H]], sections=96
    )
    grips = []
    for i in range(12):
        a = 2 * np.pi * i / 12
        g = trimesh.creation.cylinder(radius=2.5, height=BOLT_HEAD_H + 2, sections=32)
        g.apply_translation(
            [BOLT_HEAD_D / 2 * np.cos(a), BOLT_HEAD_D / 2 * np.sin(a), BOLT_HEAD_H / 2]
        )
        grips.append(g)
    head = trimesh.boolean.difference([head] + grips, engine="manifold")
    shoulder = trimesh.creation.cylinder(
        radius=BOLT_SHOULDER_D / 2,
        segment=[[0, 0, BOLT_HEAD_H - 0.5], [0, 0, BOLT_HEAD_H + BOLT_SHOULDER_LEN]],
        sections=96,
    )
    rod = make_thread_rod(BOLT_THREAD_LEN)  # 起点已伸进光杆 1 mm，尖端在 DISC_TOP − 0.5
    rod.apply_translation([0, 0, BOLT_HEAD_H + BOLT_SHOULDER_LEN - 1])
    bolt = trimesh.boolean.union([head, shoulder, rod], engine="manifold")
    # 尖端一圈防松竖槽（螺丝局部坐标；place_disc_bolt 里螺纹相位转角为 0，
    # 拧到位时第 0 条槽正对转盘方孔）
    dz = BOLT_Z0
    slots = [
        _lock_prism(360.0 * k / LOCK_SLOTS, LOCK_Z0 - 0.2 - dz, LOCK_Z1 + 5 - dz)
        for k in range(LOCK_SLOTS)
    ]
    return trimesh.boolean.difference([bolt] + slots, engine="manifold")


def place_disc_bolt(yaw_deg=0.0):
    """台阶螺丝拧紧在转盘上（台阶顶住转盘底面），装配坐标；螺纹相位与转盘内螺纹一致"""
    bolt = make_disc_bolt()
    rod_start = BOLT_Z0 + BOLT_HEAD_H + BOLT_SHOULDER_LEN - 1
    cutter_start = DISC_BOT - 1
    delta = (rod_start - cutter_start) % THREAD_PITCH
    bolt.apply_transform(
        trimesh.transformations.rotation_matrix(
            2 * np.pi * delta / THREAD_PITCH, [0, 0, 1]
        )
    )
    bolt.apply_translation([0, 0, BOLT_Z0])
    bolt.apply_transform(yaw_matrix(yaw_deg))
    return bolt


# ===================== 转盘座、丝杆、螺母滑块（Task 4）=====================
# 叠高（转盘坐标，z 同装配坐标）：
#   转盘顶面 DISC_TOP = 25.3 → 转盘座底板（顶面 SEAT_BASE_TOP）→ 丝杆轴 SCREW_Z
#   = 螺母滑块两侧的销轴 PIVOT_Z → 铰链轴 HINGE_Z = PIVOT_Z + STRUT_DROP。
# SCREW_Z 由俯仰手轮定：手轮 Ø36 在转盘顶面上方（离转向轴 < 40），手轮最低点要高出 DISC_TOP。
# 销轴和丝杆同高（PIVOT_Z = SCREW_Z）：撑杆下端是一个叉子，两片叉板夹在滑块两侧外面，
# 各套一根沿 x 的短销（两根短销同轴，插进滑块侧板上的盲孔，不穿过丝杆）。
# 这样铰链比“环套在螺母上面的销”低 17 mm，HINGE_Z = 92.5（v2 是 81.15）。
TILT_HANDWHEEL_D = 36.0
TILT_HANDWHEEL_T = 6.0
TILT_HANDWHEEL_GROOVES = 16
TILT_HANDWHEEL_GROOVE_R = 1.4
SCREW_Z = 44.5  # 手轮最低点 26.5，比转盘顶面高 1.2
NUT_W = 18.0  # 螺母方块截面边长（x、z）
NUT_L = 16.0  # 螺母长（y）
NUT_POCKET_CLEAR = 0.15  # 螺母和滑块方槽每边间隙
PIVOT_PIN_R = 4.0  # 短销半径（Task 5 做两根 Ø8 短销，穿过叉板插进滑块侧板的盲孔）
PIVOT_HOLE_R = PIVOT_PIN_R + 0.2
PIVOT_Z = SCREW_Z  # 44.5
HINGE_Z = PIVOT_Z + STRUT_DROP  # 92.5

# ---- 梯形丝杆：单头，导程 SCREW_LEAD，牙深 0.5·导程 ----
# 丝杆竖着打印（手轮贴平台，+y 朝上）。轴向截面在一个导程里沿 +y 依次是：
# 朝下的齿面（齿根 → 齿顶，轴向走 SCREW_RUN_DOWN ≥ 牙深，离水平面 ≥ 45°）、齿顶平台、
# 朝上的齿面（陡，轴向只走 SCREW_RUN_UP）、齿根平台。
# 螺母内螺纹 = 这个截面在 (y, r) 平面里向外偏移 NUT_CLEAR（齿顶、齿根径向间隙 0.3，
# 两侧齿面法向间隙也是 0.3）；螺母倒过来竖着打印，它朝下的面就是 45° 那侧，也不悬空。
# 只按径向放大 0.3 时，陡的那侧齿面轴向只差 0.08，打印件会咬死，所以按法向偏移。
SCREW_DEPTH = 0.5 * SCREW_LEAD  # 1.5
SCREW_RUN_DOWN = 1.6  # 朝下齿面的轴向长度：atan(1.6/1.5) = 46.8°
SCREW_RUN_UP = 0.3
SCREW_CREST = 0.4
NUT_CLEAR = 0.3
SCREW_ROOT_R = SCREW_D / 2 - SCREW_DEPTH  # 4.5

# ---- 螺母滑块（滑块局部坐标：销轴中心在原点，丝杆轴在 z = SCREW_Z − PIVOT_Z）----
# 滑块是一个 U 形槽：底板 + 两片厚侧板（外面开短销盲孔）+ 两端挡板（丝杆穿过）。
# 螺母从上面放进方槽，丝杆拧进去以后螺母就出不来；换螺母时把丝杆退出来。
# 螺母中心比销轴往 −y 偏 3 mm：滑块后端离销轴近一些，后轴承座可以往前挪，
# 后轴承座底下的 45° 斜面（见 build_seat）才包得住轴承孔。
NUT_OFFSET = -3.0
SLIDER_FLOOR = 2.5
SLIDER_SIDE = 5.5  # 侧板厚：短销盲孔深 SLIDER_SIDE − PIN_HOLE_SKIN
SLIDER_END = 3.0
SLIDER_HOLE_R = SCREW_D / 2 + 0.6  # 挡板上给丝杆的过孔
NUT_HALF_POCKET = NUT_W / 2 + NUT_POCKET_CLEAR  # 9.15
SLIDER_HALF_W = NUT_HALF_POCKET + SLIDER_SIDE  # 14.65
PIN_HOLE_SKIN = 0.8  # 盲孔底到方槽内壁：方槽壁不开洞，螺母定位不受影响
# 短销卡扣（Task 5）：短销杆端劈成两瓣，端部一圈倒刺；盲孔靠孔底一段挖成大一圈的卡槽。
# 短销推到底时倒刺弹进卡槽，往外拔就被卡槽外壁挡住（正向锁，不靠摩擦）。
# |x| 都是到滑块中面的距离（转盘坐标）
PIN_GROOVE_R = PIVOT_HOLE_R + 0.5  # 4.7：卡槽半径（泪滴尖顶朝上）
PIN_GROOVE_X = (10.3, 12.2)  # 卡槽沿 |x| 的范围：孔底在 9.95
SLIDER_Y0 = NUT_OFFSET - NUT_L / 2 - NUT_POCKET_CLEAR - SLIDER_END  # −14.15
SLIDER_Y1 = NUT_OFFSET + NUT_L / 2 + NUT_POCKET_CLEAR + SLIDER_END  # 8.15
# 撑杆叉板可以占的空间（转盘坐标，绕销轴）：|x| ∈ [PIVOT_CHEEK_X_IN, PIVOT_CHEEK_X_OUT]，
# 销轴以下不超过半径 PIVOT_CHEEK_R（叉板往上、往 +y 伸出撑杆腿）。
# 下面是导向墙顶（GUIDE_TOP）和转盘座台阶螺丝头，都让开了这个空间
PIVOT_CHEEK_X_IN = SLIDER_HALF_W + 0.5  # 15.15
PIVOT_CHEEK_X_OUT = PIVOT_CHEEK_X_IN + 6.0  # 21.15
PIVOT_CHEEK_R = 7.3  # 销孔 4.3 + 壁 3
# 滑块底面后缘 45° 倒角：转盘座导向槽后段的槽底按 45° 往上抬（接住后轴承座，见 build_seat），
# 滑块走到 40° 时后缘不碰那段斜槽底
SLIDER_CHAMFER = 2.5

# ---- 转盘座 ----
SEAT_R = 42.0  # 底板贴转盘的部分最大半径；再往外按 45° 往上收（蜗杆上方、打印不悬空）
WORM_CLEAR_Z = WORM_Z + worm_outer_r() + 0.5  # 25.9：半径 > SEAT_R 处底面不低于它
SEAT_BASE_T = 4.7
SEAT_BASE_TOP = DISC_TOP + SEAT_BASE_T  # 30.0
GUIDE_CLEAR = 0.3  # 滑块侧面到导向墙
GUIDE_WALL = 4.0
GUIDE_X0 = SLIDER_HALF_W + GUIDE_CLEAR  # 14.95 导向墙内面
GUIDE_X1 = GUIDE_X0 + GUIDE_WALL  # 18.95
# 导向墙只到叉板下缘以下 0.7：滑块侧面下半截贴着墙（防转），叉板从墙顶上面过
GUIDE_TOP = PIVOT_Z - PIVOT_CHEEK_R - 0.7  # 36.5
BLOCK_T = 4.0  # 前、后轴承座厚
END_GAP = 1.0  # 俯仰到 0° / 40° 时滑块离轴承座；再多拧就顶住，是两端的硬限位
FRONT_BLOCK_Y1 = nut_y(0) + SLIDER_Y0 - END_GAP  # −22.57
FRONT_BLOCK_Y0 = FRONT_BLOCK_Y1 - BLOCK_T
REAR_BLOCK_Y0 = nut_y(TILT_MAX) + SLIDER_Y1 + END_GAP  # 50.31
REAR_BLOCK_Y1 = REAR_BLOCK_Y0 + BLOCK_T
FRONT_BLOCK_TOP = SCREW_Z + 10.5
REAR_BLOCK_TOP = SCREW_Z + 8.5
LUG_BASE_HALF = 22.0  # 耳板根部沿 y 的半宽（顶上是 LUG_R）

# ---- 丝杆各段（转盘坐标 y）----
# +y 推力：手轮轮毂端面顶前轴承座的 −y 面；−y 推力：后轴颈槽里的卡簧顶后轴承座的 +y 面。
# 丝杆从 −y 端整根穿进去（前轴承孔放得过螺纹），所以两个推力面只能一个靠轮毂、
# 一个靠装上去的卡簧。卡簧只受 −y 推力（板的重量把撑杆往下压，螺母被推向 −y，丝杆被拉向 −y）。
THRUST_GAP = 0.2
FRONT_JOURNAL_R = SCREW_D / 2 - 0.05  # 5.95：比螺纹大径略小，接口处不留朝下的台阶
FRONT_BORE_R = SCREW_D / 2 + 0.25  # 6.25：螺纹段能穿过去
REAR_JOURNAL_R = SCREW_ROOT_R - 0.1  # 4.4：能穿过螺母内孔（4.8）
REAR_BORE_R = REAR_JOURNAL_R + 0.25
HUB_R = 8.0
HUB_L = 1.0
HUB_Y1 = FRONT_BLOCK_Y0 - THRUST_GAP  # 轮毂端面
TILT_HANDWHEEL_Y = HUB_Y1 - HUB_L - TILT_HANDWHEEL_T / 2  # 手轮盘中面，约 −30.8
SCREW_Y_MIN = HUB_Y1 - HUB_L - TILT_HANDWHEEL_T
THREAD_Y0 = FRONT_BLOCK_Y1 + 0.5
THREAD_Y1 = REAR_BLOCK_Y0 - 0.7
CLIP_T = 2.0
CLIP_Y0 = REAR_BLOCK_Y1 + THRUST_GAP  # 卡簧（模型位置）贴近后轴承座的面
# 卡簧槽底半径。卡簧受的 −y 推力压在槽的 +y 侧壁上：丝杆竖着打印（+y 朝上）时这面朝下，
# 是后轴颈和槽底之间一圈宽 REAR_JOURNAL_R − GROOVE_R = 1.15 的悬空小平台（约 28 mm²，
# 打印时靠周边连着，不用支撑）。槽挖深到 1.15（原来 0.9），卡簧压在更宽的一圈上
GROOVE_R = 3.25
GROOVE_Y0 = CLIP_Y0 - 0.1
GROOVE_Y1 = CLIP_Y0 + CLIP_T + 0.1
SCREW_Y_MAX = GROOVE_Y1 + 1.5
CLIP_R_IN = GROOVE_R + 0.1
CLIP_R_OUT = 8.0
CLIP_MOUTH = 2 * GROOVE_R - 0.8  # 5.7：开口比槽底直径 6.5 窄，卡上去时两臂各撑开 0.4

# ---- 转盘座固定：两颗打印的台阶螺丝，从座顶面往下拧进转盘顶面的 M12 盲孔 ----
# 台阶（光杆 Ø12）配座上 Ø12.3 的孔：定位、防转（转 1° 就被卡住）；螺丝头压住底板：防掀。
# 放在 +x 一侧：−x 一侧转盘底下有限位弧形槽，盲孔打不深。
SEAT_SCREW_XY = ((27.5, 12.0), (27.5, -12.0))
SEAT_SCREW_HOLE_R = 6.15
SEAT_SCREW_HEAD_D = 14.0  # 头在导向墙（x 18.95）和耳板（x 35）之间
SEAT_SCREW_HEAD_H = 5.0
SEAT_SCREW_THREAD = 9.0  # 拧进转盘的螺纹长
SEAT_SCREW_HOLE_DEPTH = 10.0
SEAT_SCREW_HOLE_Z0 = DISC_TOP - SEAT_SCREW_HOLE_DEPTH  # 盲孔底
# 光杆比底板短 0.3：光杆端面停在转盘顶面上方 0.3，拧紧时是螺丝头压住底板，
# 光杆不会先顶到转盘盲孔口的牙顶（内螺纹小径 9.6 < 光杆 Ø12）
SEAT_SCREW_SHOULDER_L = SEAT_BASE_T - 0.3
# 螺丝局部（头底面 z = 0）：螺纹杆起点，在光杆端面往里 0.7。
# 倒装后在转盘坐标 z = DISC_TOP + 1，和光杆改短之前一样（螺纹相对转盘的位置不变）
_SEAT_ROD_Z0 = SEAT_SCREW_HEAD_H + SEAT_SCREW_SHOULDER_L - 0.7
# 螺丝头外面（打印时贴平台那面，装好后朝上）一字槽：硬币或一字螺丝刀拧。
# 头夹在导向墙和耳板之间、耳板底下，手指捏不住，只能从上面用工具
SEAT_SCREW_SLOT_W = 1.6
SEAT_SCREW_SLOT_DEPTH = 2.0

# ---- 排水孔：雨水会积在两道导向墙之间（前轴承座和抬高的槽底之间，转盘座底板顶面最低）
# 和螺母滑块的方槽里。各开一个 Ø3 竖孔：导向墙之间那个穿过转盘座底板和转盘（它们一起转，
# 孔一直对齐），水滴到挂钩托架顶面上流走；滑块方槽底那个在螺母正下方，水滴到导向槽槽底，
# 再流进前面那个孔。
DRAIN_R = 1.5
SEAT_DRAIN_XY = (0.0, -11.0)  # 转盘坐标；在 y −22.6～0 那段导向墙之间

# ---- 风载估算（板中心 10 N，2 倍余量 → 20 N）----
# 板中心离铰链轴约 31 + 150 = 181 mm，对铰链的力矩 ≈ 3.6 N·m。撑杆上端离铰链 120 mm，
# 撑杆和板的夹角在 0° 时约 24°、40° 时约 31°，撑杆力 F ≈ 3.6 / (0.12·sin24°) ≈ 75 N。
# - 丝杆轴向力 ≤ F·cos24° ≈ 70 N：螺母旋合 16 mm（5 圈），螺纹根部剪切面约 200 mm²，
#   < 0.5 MPa；+y 推力由轮毂端面（约 90 mm²）承受，< 1 MPa。
# - −y 推力最弱的一环是卡簧槽的 +y 侧壁（宽 1.15 的一圈，约 28 mm²，打印时是朝下的悬空小平台）：
#   70 N / 28 mm² ≈ 2.5 MPa；卡簧本身（约 140 mm²）压在后轴承座上 < 1 MPa。
# - 自锁：螺旋角 5.2°（screw_lead_angle），PETG 摩擦角约 14°，加上 45° 齿面，风推不动丝杆。
#   手拧：力矩 ≈ 70 × 5.25 × tan(5° + 19°) ≈ 0.16 N·m，手轮边缘约 9 N。
# - 两根 Ø8 短销各单剪：75 / (2 × 50 mm²) < 1 MPa；盲孔深 4.7，孔壁压应力约 2 MPa。
# - 耳板：铰链销上每侧约 40 N，耳板根部 10 × 44 mm，高 67 mm，弯曲应力约 1 MPa。
# - 转盘座台阶螺丝：掀翻力矩约 20 N × 0.2 m = 4 N·m，最坏绕座 +x 边翻，力臂约 14.5 mm，
#   两颗螺丝共受约 280 N，M12 旋合 9 mm，牙根剪切 < 1 MPa，螺杆拉应力约 2 MPa。


def _screw_profile():
    """丝杆轴向截面一个导程内的拐点 (u, r)，u 从朝下齿面的根部算起"""
    rr, rm = SCREW_ROOT_R, SCREW_D / 2
    u1 = SCREW_RUN_DOWN
    u2 = u1 + SCREW_CREST
    u3 = u2 + SCREW_RUN_UP
    return np.array([0.0, u1, u2, u3]), np.array([rr, rm, rm, rr])


def _nut_profile():
    """螺母内螺纹（刀具）的轴向截面拐点：丝杆截面在 (u, r) 平面里向外偏移 NUT_CLEAR（尖角）"""
    us, rs = _screw_profile()
    p = SCREW_LEAD
    k = np.arange(-2, 3)
    uu = (k[:, None] * p + us[None, :]).ravel()
    rr = np.tile(rs, len(k))
    poly = Polygon([(uu[0], 0.0)] + list(zip(uu, rr)) + [(uu[-1], 0.0)])
    grown = poly.buffer(NUT_CLEAR, join_style="mitre", mitre_limit=10.0)
    pts = np.asarray(grown.exterior.coords)
    top = pts[pts[:, 1] > SCREW_ROOT_R - 0.01]
    # 取中间一个导程的拐点
    sel = top[(top[:, 0] >= 0) & (top[:, 0] < p)]
    order = np.argsort(sel[:, 0])
    return sel[order, 0], sel[order, 1]


def _periodic_radius(us, rs):
    """拐点 (us, rs) 周期延拓、分段线性的截面函数 r(u)"""
    p = SCREW_LEAD
    us = np.asarray(us, float)
    xp = np.concatenate([us - p, us, us + p])
    fp = np.tile(rs, 3)

    def f(u):
        u = np.asarray(u, float)
        return np.interp(np.mod(u, p), xp, fp)

    return f


def _screw_thread_y(y0, y1, profile, n_theta=96):
    """沿 +y 的梯形螺纹实体，覆盖转盘坐标 y ∈ [y0, y1]，轴在 x = z = 0。
    螺纹相位只由 y 决定（u = y 处 θ = 0），丝杆和螺母刀具用同一个相位"""
    us, rs = profile
    tube = _helical_tube(
        y0, y1, SCREW_LEAD, _periodic_radius(us, rs), us, n_theta=n_theta, n_rows=24
    )
    keep = manifold3d.Manifold.cylinder(y1 - y0, rs.max() + 1, rs.max() + 1, 96)
    m = _manifold_to_trimesh(tube ^ keep.translate((0, 0, y0)))
    # 局部 z（= 转盘 y）转到 +y：(x, y, z) → (x, z, −y)
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    return m


def _y_cylinder(r, y0, y1, sections=96):
    """沿 y 轴（x = z = 0）从 y0 到 y1 的圆柱"""
    return trimesh.creation.cylinder(
        radius=r, segment=[[0, y0, 0], [0, y1, 0]], sections=sections
    )


def _tilt_handwheel():
    """俯仰手轮盘（沿 y，盘面 y ∈ [SCREW_Y_MIN, + T]）+ 轮毂，外缘一圈防滑凹槽"""
    r = TILT_HANDWHEEL_D / 2
    disc = Point(0, 0).buffer(r, quad_segs=64)
    grooves = [
        Point(r * np.cos(a), r * np.sin(a)).buffer(TILT_HANDWHEEL_GROOVE_R, quad_segs=8)
        for a in np.linspace(0, 2 * np.pi, TILT_HANDWHEEL_GROOVES, endpoint=False)
    ]
    wheel = trimesh.creation.extrude_polygon(
        disc.difference(unary_union(grooves)), TILT_HANDWHEEL_T
    )
    wheel.apply_transform(
        trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    )
    wheel.apply_translation([0, SCREW_Y_MIN, 0])
    hub = _y_cylinder(HUB_R, SCREW_Y_MIN + TILT_HANDWHEEL_T - 0.5, HUB_Y1)
    return [wheel, hub]


def make_lead_screw():
    """丝杆 + 俯仰手轮，一体打印（手轮贴平台竖着打印）。
    局部坐标 = 转盘坐标里 x = 0、z = 0 的那根轴：轴为 +y，手轮在 −y 端；
    y 方向的位置就是装好以后的位置（place_lead_screw 只转相位、抬到 SCREW_Z）。"""
    thread = _screw_thread_y(THREAD_Y0, THREAD_Y1, _screw_profile())
    front = _y_cylinder(FRONT_JOURNAL_R, HUB_Y1 - 0.5, THREAD_Y0 + 0.3)
    rear = _y_cylinder(REAR_JOURNAL_R, THREAD_Y1 - 0.3, SCREW_Y_MAX)
    screw = trimesh.boolean.union(
        [thread, front, rear] + _tilt_handwheel(), engine="manifold"
    )
    # 后轴颈上的卡簧槽
    groove = trimesh.creation.annulus(
        r_min=GROOVE_R,
        r_max=REAR_JOURNAL_R + 1,
        segment=[[0, GROOVE_Y0, 0], [0, GROOVE_Y1, 0]],
        sections=96,
    )
    return trimesh.boolean.difference([screw, groove], engine="manifold")


def screw_phase(tilt_deg):
    """俯仰到 tilt 时丝杆转过的弧度（绕 +y 轴右手方向）：螺母移 Δy，螺纹相位跟着移 Δy"""
    return float(-2 * np.pi * (nut_y(tilt_deg) - nut_y(0)) / SCREW_LEAD)


_SCREW_CACHE = {}


def _cached(key, fn):
    if key not in _SCREW_CACHE:
        _SCREW_CACHE[key] = fn()
    return _SCREW_CACHE[key].copy()


def place_lead_screw(tilt_deg=0.0):
    """丝杆在转盘坐标里：轴在 x = 0、z = SCREW_Z，相位与螺母位置吻合"""
    s = _cached("screw", make_lead_screw)
    s.apply_transform(
        trimesh.transformations.rotation_matrix(screw_phase(tilt_deg), [0, 1, 0])
    )
    s.apply_translation([0, 0, SCREW_Z])
    return s


def make_nut_insert():
    """可更换的螺母：NUT_W 见方、长 NUT_L 的方块，内梯形螺纹。局部坐标：中心在原点，轴为 +y。
    螺纹相位按俯仰 0° 时的位置挖（place_nut 平移过去正好和 place_lead_screw 对上）"""
    y_c = nut_y(0) + NUT_OFFSET
    h = NUT_W / 2
    block = _box(-h, h, y_c - NUT_L / 2, y_c + NUT_L / 2, -h, h)
    cutter = _screw_thread_y(y_c - NUT_L / 2 - 1, y_c + NUT_L / 2 + 1, _nut_profile())
    nut = trimesh.boolean.difference([block, cutter], engine="manifold")
    nut.apply_translation([0, -y_c, 0])
    return nut


def print_orient_nut_insert(nut):
    """螺母打印朝向：轴竖直，局部 +y 朝下（45° 那侧齿面朝下，陡的那侧朝上）"""
    nut = nut.copy()
    nut.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    return _to_bed(nut)


def print_orient_lead_screw(screw):
    """丝杆打印朝向：手轮贴平台，局部 +y 朝上"""
    screw = screw.copy()
    screw.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    return _to_bed(screw)


def _teardrop_up(cx, cz, r, n=96):
    """(x, z) 平面里的泪滴孔：圆 + 朝 +z 的 45° 尖顶（竖着打印时孔顶不悬空）"""
    return affinity.rotate(_teardrop(cx, cz, r, n), 90, origin=(cx, cz))


def build_nut_slider(groove=True):
    """螺母滑块（滑块局部坐标：销轴中心在原点，丝杆轴在 z = SCREW_Z − PIVOT_Z，沿 y）。
    U 形：底板 + 两片侧板（外面各开一个 Ø 2·PIVOT_HOLE_R 短销盲孔，轴线沿 x 过销轴中心）
    + 两端挡板。中间方槽放螺母（从上面放进去）。正着打印（底板贴平台）。"""
    zs = SCREW_Z - PIVOT_Z
    zb = zs - NUT_HALF_POCKET - SLIDER_FLOOR
    z_rim = zs + NUT_HALF_POCKET  # 方槽口（螺母顶面高 + 间隙）
    w, wi = SLIDER_HALF_W, NUT_HALF_POCKET
    parts = [_box(-w, w, SLIDER_Y0, SLIDER_Y1, zb, zs - wi)]  # 底板
    # 两端挡板：中间开丝杆过孔（泪滴尖顶朝上，正好通到挡板顶）
    for y0, y1 in (
        (SLIDER_Y0, SLIDER_Y0 + SLIDER_END),
        (SLIDER_Y1 - SLIDER_END, SLIDER_Y1),
    ):
        parts.append(_box(-wi - 0.01, wi + 0.01, y0, y1, zb, z_rim))
    for sx in (-1, 1):
        x0, x1 = sorted((sx * wi, sx * w))
        parts.append(_box(x0, x1, SLIDER_Y0, SLIDER_Y1, zb, z_rim))
    slider = trimesh.boolean.union(parts, engine="manifold")
    hole = _extrude_xz(_teardrop_up(0, zs, SLIDER_HOLE_R), SLIDER_Y0 - 1, SLIDER_Y1 + 1)
    # 两侧短销盲孔（泪滴尖顶朝上），从侧板外面开到离方槽内壁 PIN_HOLE_SKIN
    pin_sec = orient(
        affinity.rotate(_teardrop(0, zs, PIVOT_HOLE_R), 90, origin=(0, zs)), 1.0
    )
    groove_sec = orient(
        affinity.rotate(_teardrop(0, zs, PIN_GROOVE_R), 90, origin=(0, zs)), 1.0
    )
    g0, g1 = PIN_GROOVE_X
    pins = [
        _prism_x(pin_sec, wi + PIN_HOLE_SKIN, w + 1),
        _prism_x(pin_sec, -w - 1, -wi - PIN_HOLE_SKIN),
    ]
    if groove:
        pins += [_prism_x(groove_sec, g0, g1), _prism_x(groove_sec, -g1, -g0)]
    c = SLIDER_CHAMFER
    chamfer = _prism_x(
        Polygon(
            [
                (SLIDER_Y1 - c - 1, zb - 1),
                (SLIDER_Y1 + 1, zb - 1),
                (SLIDER_Y1 + 1, zb + c + 1),
            ]
        ),
        -w - 1,
        w + 1,
    )
    # 方槽底排水孔（螺母正下方）
    drain = trimesh.creation.cylinder(
        radius=DRAIN_R, segment=[[0, NUT_OFFSET, zb - 1], [0, NUT_OFFSET, zs - wi + 1]]
    )
    return trimesh.boolean.difference(
        [slider, hole, chamfer, drain] + pins, engine="manifold"
    )


def place_nut(tilt_deg=0.0):
    """滑块 + 螺母（转盘坐标）：销轴中心在 (0, nut_y(tilt), PIVOT_Z)"""
    slider = _cached("slider", build_nut_slider)
    nut = _cached("nut", make_nut_insert)
    nut.apply_translation([0, NUT_OFFSET, SCREW_Z - PIVOT_Z])
    both = trimesh.util.concatenate([slider, nut])
    both.apply_translation([0, nut_y(tilt_deg), PIVOT_Z])
    return both


def make_screw_clip():
    """丝杆后轴颈的卡簧：C 形平片，开口比槽底窄，从上往下按进卡簧槽。平放打印"""
    ring = (
        Point(0, 0)
        .buffer(CLIP_R_OUT, quad_segs=48)
        .difference(Point(0, 0).buffer(CLIP_R_IN, quad_segs=48))
    )
    mouth = Polygon(
        [
            (-CLIP_MOUTH / 2, 0),
            (CLIP_MOUTH / 2, 0),
            (CLIP_MOUTH / 2, -CLIP_R_OUT - 1),
            (-CLIP_MOUTH / 2, -CLIP_R_OUT - 1),
        ]
    )
    return trimesh.creation.extrude_polygon(orient(ring.difference(mouth), 1.0), CLIP_T)


def place_screw_clip():
    """卡簧卡在后轴颈槽里（转盘坐标），开口朝下"""
    clip = make_screw_clip()
    # 局部 xy 平面 → 转盘 xz 平面（局部 −y 开口 → −z），厚度方向局部 +z → +y
    clip.apply_transform(
        np.array(
            [[1, 0, 0, 0], [0, 0, 1, CLIP_Y0], [0, 1, 0, SCREW_Z], [0, 0, 0, 1]], float
        )
    )
    return clip


def make_seat_screw():
    """转盘座台阶螺丝：螺丝头（带防滑凹槽）在下，z = 0 起；光杆 Ø12 穿过底板；
    下端 M12 外螺纹拧进转盘顶面的盲孔。螺丝头贴平台竖着打印。
    头底面（z = 0，装好后朝上）开一条沿 x 的一字槽，槽顶是 1.6 宽的架桥，不用支撑"""
    head = trimesh.creation.cylinder(
        radius=SEAT_SCREW_HEAD_D / 2,
        segment=[[0, 0, 0], [0, 0, SEAT_SCREW_HEAD_H]],
        sections=96,
    )
    grips = []
    for i in range(10):
        a = 2 * np.pi * i / 10
        g = trimesh.creation.cylinder(
            radius=1.8, height=SEAT_SCREW_HEAD_H + 2, sections=24
        )
        g.apply_translation(
            [
                SEAT_SCREW_HEAD_D / 2 * np.cos(a),
                SEAT_SCREW_HEAD_D / 2 * np.sin(a),
                SEAT_SCREW_HEAD_H / 2,
            ]
        )
        grips.append(g)
    r = SEAT_SCREW_HEAD_D / 2 + 1
    w = SEAT_SCREW_SLOT_W / 2
    slot = _box(-r, r, -w, w, -1, SEAT_SCREW_SLOT_DEPTH)
    head = trimesh.boolean.difference([head, slot] + grips, engine="manifold")
    shoulder = trimesh.creation.cylinder(
        radius=SEAT_SCREW_HOLE_R - 0.15,
        segment=[
            [0, 0, SEAT_SCREW_HEAD_H - 0.5],
            [0, 0, SEAT_SCREW_HEAD_H + SEAT_SCREW_SHOULDER_L],
        ],
        sections=96,
    )
    rod = make_thread_rod(SEAT_SCREW_THREAD + 1)
    rod.apply_translation([0, 0, _SEAT_ROD_Z0])
    return trimesh.boolean.union([head, shoulder, rod], engine="manifold")


def seat_screw_matrices():
    """两颗台阶螺丝各自的 螺丝局部 → 转盘坐标 变换：倒过来拧在转盘上，螺丝头压在底板顶面，
    螺纹相位与盲孔一致。

    螺丝倒装后螺纹走向反过来：v2 牙型关于牙底平台中点对称，f(−u) = f(u + THREAD_FLAT)，
    所以相位取负再补一个平台宽（同 v2 的 _yaw_knob_local）。"""
    head_top = SEAT_BASE_TOP + SEAT_SCREW_HEAD_H
    rod_start = head_top - _SEAT_ROD_Z0  # 螺纹杆起点倒装后的绝对高度
    turns = THREAD_FLAT - (rod_start - SEAT_SCREW_HOLE_Z0) / THREAD_PITCH
    flip = trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
    spin = trimesh.transformations.rotation_matrix(2 * np.pi * turns, [0, 0, 1])
    mats = []
    for x, y in SEAT_SCREW_XY:
        move = trimesh.transformations.translation_matrix([x, y, head_top])
        mats.append(move @ flip @ spin)
    return mats


def place_seat_screws():
    """两颗台阶螺丝拧在转盘上（转盘坐标），合成一个 mesh"""
    screws = []
    for m in seat_screw_matrices():
        s = make_seat_screw()
        s.apply_transform(m)
        screws.append(s)
    return trimesh.util.concatenate(screws)


def place_hinge_pins():
    """两颗 v2 铰链销（转盘坐标）：头在耳板外侧，螺杆朝里，螺纹相位与耳板孔一致（同 v2）"""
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


def build_seat():
    """转盘座（转盘坐标）：底板坐在转盘顶面上，两颗台阶螺丝固定；
    中间两道导向墙夹住螺母滑块（只能沿 y 走），前后两个轴承座托丝杆；
    x = ±LUG_X 两片耳板，开 v2 铰链销的 M12 螺纹孔（轴高 HINGE_Z）。

    半径 > SEAT_R 的部分底面按 45° 往外往上收：既高出蜗杆顶 WORM_CLEAR_Z（转到 ±50°
    都扫不到蜗杆和托架盖子），正着打印（底板贴平台）时也不悬空。
    底板盖住转盘顶面的防松方销孔，方销拔不出来。"""
    base = trimesh.creation.cylinder(
        radius=SEAT_R, segment=[[0, 0, DISC_TOP], [0, 0, SEAT_BASE_TOP]], sections=180
    )
    # 底板前缘截到前轴承座：前面让给俯仰手轮
    base = trimesh.boolean.intersection(
        [
            base,
            _box(
                -SEAT_R - 1,
                SEAT_R + 1,
                FRONT_BLOCK_Y0,
                SEAT_R + 1,
                DISC_TOP - 1,
                SEAT_BASE_TOP + 1,
            ),
        ],
        engine="manifold",
    )
    parts = [base]
    # 导向槽槽底：后段被 45° 斜面截成斜坡，一直接到后轴承座底下。没有它，后轴承座最低的
    # 前下缘（x = 0）下面是空的滑块通道，打印时第一层悬空。槽底顶面离滑块底面 0.3，
    # 后段跟着滑块后缘的倒角按 45° 抬高
    slider_bot = SCREW_Z - NUT_HALF_POCKET - SLIDER_FLOOR  # 32.85
    floor_top = slider_bot - 0.3
    y_bend = nut_y(TILT_MAX) + SLIDER_Y1 - SLIDER_CHAMFER
    y_end = REAR_BLOCK_Y0 + 0.5
    floor = _prism_x(
        Polygon(
            [
                (0.0, DISC_TOP),
                (y_end, DISC_TOP),
                (y_end, floor_top + (y_end - y_bend)),
                (y_bend, floor_top),
                (0.0, floor_top),
            ]
        ),
        -GUIDE_X0 - 0.5,
        GUIDE_X0 + 0.5,
    )
    parts.append(floor)
    for sx in (-1, 1):
        x0, x1 = sorted((sx * GUIDE_X0, sx * GUIDE_X1))
        parts.append(_box(x0, x1, FRONT_BLOCK_Y0, REAR_BLOCK_Y1, DISC_TOP, GUIDE_TOP))
    parts.append(
        _box(
            -GUIDE_X1,
            GUIDE_X1,
            FRONT_BLOCK_Y0,
            FRONT_BLOCK_Y1,
            DISC_TOP,
            FRONT_BLOCK_TOP,
        )
    )
    parts.append(
        _box(
            -GUIDE_X1, GUIDE_X1, REAR_BLOCK_Y0, REAR_BLOCK_Y1, DISC_TOP, REAR_BLOCK_TOP
        )
    )
    lug = Polygon(
        [
            (-LUG_BASE_HALF, DISC_TOP),
            (LUG_BASE_HALF, DISC_TOP),
            (LUG_R, HINGE_Z),
            (-LUG_R, HINGE_Z),
        ]
    ).union(Point(0, HINGE_Z).buffer(LUG_R, quad_segs=48))
    for sx in (-1, 1):
        parts.append(
            _prism_x(orient(lug, 1.0), sx * LUG_X - LUG_T / 2, sx * LUG_X + LUG_T / 2)
        )
    seat = trimesh.boolean.union(parts, engine="manifold")

    # 半径 > SEAT_R：底面不低于 WORM_CLEAR_Z，再按 45° 往外抬
    far = 80.0
    under = _revolve_rz(
        Polygon(
            [
                (SEAT_R, DISC_TOP - 1),
                (SEAT_R + far, DISC_TOP - 1),
                (SEAT_R + far, WORM_CLEAR_Z + far),
                (SEAT_R, WORM_CLEAR_Z),
            ]
        ),
        0,
        360,
    )
    cuts = [under, _seat_drain()]
    cuts.append(
        _extrude_xz(
            _teardrop_up(0, SCREW_Z, FRONT_BORE_R),
            FRONT_BLOCK_Y0 - 1,
            FRONT_BLOCK_Y1 + 1,
        )
    )
    cuts.append(
        _extrude_xz(
            _teardrop_up(0, SCREW_Z, REAR_BORE_R), REAR_BLOCK_Y0 - 1, REAR_BLOCK_Y1 + 1
        )
    )
    for x, y in SEAT_SCREW_XY:
        c = trimesh.creation.cylinder(
            radius=SEAT_SCREW_HOLE_R,
            segment=[[x, y, DISC_TOP - 1], [x, y, SEAT_BASE_TOP + 1]],
            sections=96,
        )
        cuts.append(c)
    # 铰链销螺纹孔：沿 x；正着打印时 +z 朝上，刀具局部 −x 对应 +z（同 v2）
    for sx in (-1, 1):
        c = make_thread_hole_cutter(LUG_T + 2, roof_dir=(-1, 0))
        c.apply_transform(_X_TO_Z)
        c.apply_translation([sx * LUG_X - LUG_T / 2 - 1, 0, HINGE_Z])
        cuts.append(c)
    return trimesh.boolean.difference([seat] + cuts, engine="manifold")


# ===================== 板托撑杆一体件（Task 5）=====================
# 铰链坐标：原点在铰链轴上，y 沿板往外，z 垂直板面向上（同 v2）；外边抬高 tilt = 绕 x 轴转 +tilt。
# 板托和撑杆一起打印（粘 KT 板那面朝下贴平台），撑杆折叠平放在板托底下，横梁打在板托的整宽
# 套管里（径向间隙 0.4，打完就能转）。撑杆两条腿平行，落在叉板允许的 |x| 带
# [PIVOT_CHEEK_X_IN, PIVOT_CHEEK_X_OUT] 里，一直延伸到下端叉板；腿在这条带里全程避开转盘座
# 的导向墙、前后轴承座和台阶螺丝头（它们都在 PIVOT_Z − PIVOT_CHEEK_R 以下，或在销轴前后让开）。
# 折叠时腿正好在板托平板下面，所以平板在腿那两条带上开通槽，腿躺在槽里贴平台。
#
# 下端装配（控制方裁定 14 的叉板 + 两根短销做法）：两片叉板夹在滑块两侧外面，
# 两根 Ø 2·PIVOT_PIN_R 独立短销从外面穿过叉板孔，插进滑块侧板的盲孔。
# 叉板孔和滑块盲孔都是 0.2 间隙，撑杆绕短销转。短销杆端劈成两瓣、带一圈倒刺：
# 推到底时倒刺弹进盲孔里的卡槽（PIN_GROOVE_X），往外拔被卡槽外壁挡住，是正向轴向锁。
# 两条腿下端用一根横撑连死，叉板不能张开。
# 叉板往上抬被短销挡住，左右窜 0.5 就碰滑块侧面。
#
# 风载（板中心 10 N × 2 = 20 N，见上面的估算）：撑杆轴向力约 75 N，两条腿 6 × 8 截面，
# 两端铰接的欧拉临界力每条约 145 N，两条共约 290 N，余量约 3.9 倍（横梁和横撑把两条腿连成框，
# 实际更稳）。板托平板开槽后，铰链到套管之间只有两条侧带（各 28 × 4）传弯矩，
# 套管处弯矩约 20 N × 61 mm ≈ 1.2 N·m，每条约 0.6 N·m，弯曲应力约 8 MPa（PETG 屈服约 50 MPa）。
TRAY_END = 140.0  # 板托平板外边（铰链 y）；折叠撑杆的叉板端在 y ≈ −27，总长 ≤ 180
TRAY_HALF_W = 50.0
TRAY_TOP_Z = KNUCKLE_R + TRAY_T  # 14：板托顶面 = KT 板底面 = 打印平台
STRUT_X_IN = PIVOT_CHEEK_X_IN  # 腿和叉板内侧面 |x|
STRUT_X_OUT = PIVOT_CHEEK_X_OUT  # 腿和叉板外侧面 |x|
STRUT_LEG_T = 8.0  # 腿厚（垂直于撑杆、在撑杆所在的 y-z 平面里；打印时是腿高）
CROSSBAR_R = 4.0  # 横梁半径：横梁顶面和板托顶面齐平
TUBE_GAP = 0.4  # 横梁和套管的径向间隙
TRAY_BORE_R = CROSSBAR_R + TUBE_GAP
TUBE_WALL = 2.5
TUBE_END_GAP = 0.5  # 套管端面到腿内侧
TUBE_X = STRUT_X_IN - TUBE_END_GAP  # 14.65：套管两端顶到腿内侧，横梁不能沿套管窜
CLIP_OPEN = 7.4  # 套管开口（朝 KT 板那面），比横梁 Ø8 窄：粘板之前横梁也掉不出来
LEG_SLOT_GAP = 0.5  # 平板通槽离腿外侧
LEG_SLOT_Y1 = STRUT_LB + CROSSBAR_R + 0.5  # 通槽只开到横梁外缘再过 0.5
KNUCKLE_X1 = LUG_X - LUG_T / 2 - 0.4  # 关节外端面，离耳板 0.4（同 v2）
KNUCKLE_X0 = KNUCKLE_X1 - 9.6
# 折叠状态（打印状态）下叉板销轴中心：离平台（z = TRAY_TOP_Z）正好 PIVOT_CHEEK_R，叉板贴平台
PIVOT_FOLD_Z = TRAY_TOP_Z - PIVOT_CHEEK_R  # 6.7
PIVOT_FOLD_Y = STRUT_LB - float(
    np.sqrt(STRUT_LEN**2 - (STRUT_TOP_Z - PIVOT_FOLD_Z) ** 2)
)
BRIDGE_S = (14.0, 20.0)  # 下端横撑沿撑杆离销轴的范围：0° 时越过滑块和丝杆
BRIDGE_T = 5.0  # 横撑厚（贴平台那侧）
# 短销：头在叉板外侧，杆穿过叉板插进滑块盲孔，杆端离盲孔底 0.2
PIVOT_PIN_HEAD_R = 6.5
PIVOT_PIN_HEAD_H = 3.0
PIVOT_PIN_TIP_X = NUT_HALF_POCKET + PIN_HOLE_SKIN + 0.2  # 10.15
CHEEK_HOLE_R = PIVOT_HOLE_R  # 叉板孔：和滑块盲孔一样 0.2 间隙
# 短销卡扣：杆端沿短销局部 y 劈开成两瓣（两瓣沿局部 y 往里弹）。倒刺高出杆 PIN_BARB_H，
# 只留在两瓣的顶冠上：用两个平行于弹动方向的平面截到 |局部 x| ≤ PIN_BARB_FLAT。
# 不截的话，挨着劈槽两边的倒刺弧（局部 x ≈ ±4.4）沿 y 弹动时不往里收，过不了孔。
# 每瓣往里弹 PIN_SQUEEZE 后，倒刺截面最大半径 4.14 < 孔半径 4.2（test_pivot_pin_barb_passes_hole）。
# 根部应变：每瓣截面是 r 4、离中心 1.4 以外的弓形，外纤维离中性轴 c = 1.52；
# 劈槽一直开进头里 0.5，有效悬臂从头顶面量到倒刺顶中点 L = 9.68；
# ε = 3·δ·c / L² = 3 × 0.3 × 1.52 / 9.68² ≈ 1.46%（横跨打印层弯曲，PETG 按 ≤ 1.5% 控制）。
# 锁止面（朝头那面）和轴线成 60°：拔出方向是硬台阶，打印时只是 0.4 宽、30° 的小悬垂。
# 装好后倒刺在卡槽里径向留 0.3、轴向留 0.3，不预紧
PIN_BARB_H = 0.4
PIN_BARB_CREST = 0.4
PIN_BARB_FLAT = 2.2
PIN_SQUEEZE = 0.3
PIN_SLOT_W = 2.8


def tilt_matrix(tilt_deg):
    """铰链坐标 → 转盘坐标：绕铰链轴（x 向，y = 0，z = HINGE_Z）转 tilt"""
    m = trimesh.transformations.rotation_matrix(np.radians(tilt_deg), [1, 0, 0])
    m[:3, 3] = [0, 0, HINGE_Z]
    return m


def _teardrop_yz_down(cy, cz, r, cut=None):
    """(y, z) 截面里的泪滴孔，尖顶朝 −z（打印时板面朝下，−z 朝上）。
    cut 给出时尖顶在离圆心 cut 处截平（平顶宽 < 3.5，直接搭桥）"""
    t = affinity.rotate(_teardrop(cy, cz, r), -90, origin=(cy, cz))
    if cut is not None:
        t = t.intersection(
            Polygon(
                [
                    (cy - 2 * r, cz - cut),
                    (cy + 2 * r, cz - cut),
                    (cy + 2 * r, cz + 2 * r),
                    (cy - 2 * r, cz + 2 * r),
                ]
            )
        )
    return orient(t, 1.0)


def build_tray():
    """板托（铰链坐标）：粘 KT 板的平板（腿那两条带开通槽）+ 两个铰链关节 + 横梁套管"""
    plate = _box(
        -TRAY_HALF_W, TRAY_HALF_W, BOARD_SETBACK, TRAY_END, KNUCKLE_R, TRAY_TOP_Z
    )
    parts = [plate]
    for sx in (-1, 1):
        xa, xb = sorted((sx * KNUCKLE_X0, sx * KNUCKLE_X1))
        knuckle = trimesh.creation.cylinder(
            radius=KNUCKLE_R, height=xb - xa, sections=96
        )
        knuckle.apply_transform(_X_TO_Z)
        knuckle.apply_translation([(xa + xb) / 2, 0, 0])
        # 关节连到平板；垫块顶到板面，打印时关节整段落在平台上
        parts += [knuckle, _box(xa, xb, -KNUCKLE_R, BOARD_SETBACK + 1, 0, TRAY_TOP_Z)]
    # 套管：泪滴孔尖顶朝 −z，管底比尖顶再低 TUBE_WALL
    tube_r = TRAY_BORE_R + TUBE_WALL
    tube_z0 = STRUT_TOP_Z - TRAY_BORE_R * np.sqrt(2) - TUBE_WALL
    parts.append(
        _box(-TUBE_X, TUBE_X, STRUT_LB - tube_r, STRUT_LB + tube_r, tube_z0, TRAY_TOP_Z)
    )
    tray = trimesh.boolean.union(parts, engine="manifold")
    cuts = [
        _prism_x(
            _teardrop_yz_down(0, 0, CLEAR_HOLE_D / 2, cut=CLEAR_HOLE_D / 2 * 1.2),
            -LUG_X,
            LUG_X,
        ),
        _prism_x(
            _teardrop_yz_down(STRUT_LB, STRUT_TOP_Z, TRAY_BORE_R),
            -TUBE_X - 1,
            TUBE_X + 1,
        ),
        # 开口：朝 KT 板，横梁打印时就躺在这条缝里的平台上
        _box(
            -TUBE_X - 1,
            TUBE_X + 1,
            STRUT_LB - CLIP_OPEN / 2,
            STRUT_LB + CLIP_OPEN / 2,
            STRUT_TOP_Z,
            TRAY_TOP_Z + 1,
        ),
    ]
    for sx in (-1, 1):
        xa, xb = sorted((sx * TUBE_X, sx * (STRUT_X_OUT + LEG_SLOT_GAP)))
        cuts.append(
            _box(xa, xb, BOARD_SETBACK - 1, LEG_SLOT_Y1, KNUCKLE_R - 1, TRAY_TOP_Z + 1)
        )
    return trimesh.boolean.difference([tray] + cuts, engine="manifold")


def _cheek_hole():
    """叉板孔截面 (y, z)（折叠状态）：泪滴孔，尖顶朝打印时的上方"""
    return _teardrop_yz_down(PIVOT_FOLD_Y, PIVOT_FOLD_Z, CHEEK_HOLE_R)


def build_strut():
    """撑杆（铰链坐标，打印折叠状态）：横梁沿 x 过 (STRUT_LB, STRUT_TOP_Z)，两条腿沿 −y
    平躺在平台上（z ∈ [TRAY_TOP_Z − STRUT_LEG_T, TRAY_TOP_Z]），下端两片叉板、一根横撑"""
    cy, cz = PIVOT_FOLD_Y, PIVOT_FOLD_Z
    xo = STRUT_X_OUT
    crossbar = trimesh.creation.cylinder(radius=CROSSBAR_R, height=2 * xo, sections=96)
    crossbar.apply_transform(_X_TO_Z)
    crossbar.apply_translation([0, STRUT_LB, STRUT_TOP_Z])
    parts = [crossbar]
    leg_z0 = TRAY_TOP_Z - STRUT_LEG_T
    # 叉板：销轴周围半径 PIVOT_CHEEK_R 的圆盘，贴平台那侧、销轴外侧补成方角（打印不悬空）
    cheek = (
        Point(cy, cz)
        .buffer(PIVOT_CHEEK_R, quad_segs=48)
        .union(
            Polygon(
                [
                    (cy - PIVOT_CHEEK_R, cz),
                    (cy, cz),
                    (cy, TRAY_TOP_Z),
                    (cy - PIVOT_CHEEK_R, TRAY_TOP_Z),
                ]
            )
        )
    )
    for sx in (-1, 1):
        xa, xb = sorted((sx * STRUT_X_IN, sx * xo))
        # 腿只到横梁中心：再往外的一截转起来会翘出板面，横梁本身是圆的
        parts.append(_box(xa, xb, cy, STRUT_LB, leg_z0, TRAY_TOP_Z))
        parts.append(_prism_x(orient(cheek, 1.0), xa, xb))
    parts.append(
        _box(
            -xo,
            xo,
            cy + BRIDGE_S[0],
            cy + BRIDGE_S[1],
            TRAY_TOP_Z - BRIDGE_T,
            TRAY_TOP_Z,
        )
    )
    strut = trimesh.boolean.union(parts, engine="manifold")
    holes = [_prism_x(_cheek_hole(), -xo - 1, xo + 1)]
    return trimesh.boolean.difference([strut] + holes, engine="manifold")


def build_tray_strut():
    """一体打印件：[板托, 撑杆]，铰链坐标，撑杆在打印折叠状态（横梁已在套管里）"""
    return [build_tray(), build_strut()]


def _strut_angle(tilt_deg):
    """撑杆（销轴 → 横梁）在转盘坐标 y-z 平面里的方向角减去折叠状态的方向角"""
    top = (tilt_matrix(tilt_deg) @ [0, STRUT_LB, STRUT_TOP_Z, 1])[:3]
    d_dep = top - np.array([0, nut_y(tilt_deg), PIVOT_Z])
    d_fold = np.array([0, STRUT_LB - PIVOT_FOLD_Y, STRUT_TOP_Z - PIVOT_FOLD_Z])
    return np.arctan2(d_dep[2], d_dep[1]) - np.arctan2(d_fold[2], d_fold[1]), top


def strut_matrix(tilt_deg):
    """撑杆从打印折叠状态（铰链坐标）到工作状态（转盘坐标）：横梁中心跟着板托走，
    再绕横梁轴线转到下端销轴落在滑块销轴上"""
    ang, top = _strut_angle(tilt_deg)
    m = trimesh.transformations.rotation_matrix(ang, [1, 0, 0])
    m[:3, 3] = top - m[:3, :3] @ np.array([0, STRUT_LB, STRUT_TOP_Z])
    return m


def strut_fold_angle(tilt_deg):
    """撑杆相对板托从折叠状态转开的角度（度），绕横梁轴线"""
    return float(np.degrees(_strut_angle(tilt_deg)[0])) - tilt_deg


def strut_ends(tilt_deg):
    """(横梁中心, 下端销轴中心)，转盘坐标"""
    m = strut_matrix(tilt_deg)
    top = (m @ [0, STRUT_LB, STRUT_TOP_Z, 1])[:3]
    pivot = (m @ [0, PIVOT_FOLD_Y, PIVOT_FOLD_Z, 1])[:3]
    return top, pivot


def place_strut(tilt_deg=0.0):
    """工作状态的撑杆（转盘坐标）"""
    return _cached("strut", build_strut).apply_transform(strut_matrix(tilt_deg))


def board_mesh():
    """KT 板（铰链坐标）：内边离铰链轴 BOARD_SETBACK，粘在板托顶面上"""
    return _box(
        -BOARD_SIZE / 2,
        BOARD_SIZE / 2,
        BOARD_SETBACK,
        BOARD_SETBACK + BOARD_SIZE,
        TRAY_TOP_Z,
        TRAY_TOP_Z + BOARD_THICK,
    )


def pivot_pin_barb_z():
    """短销局部 z：(锁止面根部, 倒刺顶起点, 倒刺顶终点, 导入斜面终点)"""
    x2z = PIVOT_PIN_HEAD_H + STRUT_X_OUT  # z = x2z − 装好后的 |x|
    z_lock = x2z - (PIN_GROOVE_X[1] - 0.3)  # 锁止面根部：离卡槽外壁 0.3（装好后不碰）
    z_crest0 = z_lock + PIN_BARB_H / np.tan(np.radians(60))
    z_crest1 = z_crest0 + PIN_BARB_CREST
    return z_lock, z_crest0, z_crest1, z_crest1 + PIN_BARB_H  # 45° 导入斜面


def make_pivot_pin():
    """撑杆下端短销：头（z ∈ [0, PIVOT_PIN_HEAD_H]）+ Ø 2·PIVOT_PIN_R 杆。
    杆端劈成两瓣，端部一圈倒刺（导入斜面 45°，锁止面和轴线成 60°），杆端倒角 0.5。
    头贴平台竖着打印。z 和装好后的 |x| 对应：|x| = STRUT_X_OUT + PIVOT_PIN_HEAD_H − z"""
    h = PIVOT_PIN_HEAD_H
    tip = h + STRUT_X_OUT - PIVOT_PIN_TIP_X  # 14
    r, rb = PIVOT_PIN_R, PIVOT_PIN_R + PIN_BARB_H
    z_lock, z_crest0, z_crest1, z_lead = pivot_pin_barb_z()
    assert z_lead < tip - 0.5
    assert h + STRUT_X_OUT - PIN_GROOVE_X[0] > z_lead  # 倒刺整个在卡槽里
    head = trimesh.creation.cylinder(
        radius=PIVOT_PIN_HEAD_R, segment=[[0, 0, 0], [0, 0, h]], sections=96
    )
    shank = _revolve_rz(
        Polygon([(0, h - 0.5), (r, h - 0.5), (r, tip - 0.5), (r - 0.5, tip), (0, tip)]),
        0,
        360,
        segments=96,
    )
    barb = _revolve_rz(
        Polygon(
            [
                (r - 0.2, z_lock - 0.2),
                (r, z_lock),
                (rb, z_crest0),
                (rb, z_crest1),
                (r, z_lead),
                (r - 0.2, z_lead + 0.2),
            ]
        ),
        0,
        360,
        segments=96,
    )
    barb = trimesh.boolean.intersection(
        [
            barb,
            _box(
                -PIN_BARB_FLAT, PIN_BARB_FLAT, -rb - 1, rb + 1, z_lock - 1, z_lead + 1
            ),
        ],
        engine="manifold",
    )
    pin = trimesh.boolean.union([head, shank, barb], engine="manifold")
    # 劈槽开进头里 0.5：悬臂根部落在头顶面
    slot = _box(-rb - 1, rb + 1, -PIN_SLOT_W / 2, PIN_SLOT_W / 2, h - 0.5, tip + 1)
    return trimesh.boolean.difference([pin, slot], engine="manifold")


def place_pivot_pins(tilt_deg=0.0):
    """两根短销（转盘坐标）：头在叉板外侧，杆朝里插进滑块盲孔。
    装短销时先把俯仰摇到 ≥ 35°（滑块在 y ≥ 29.6）：再往前，耳板挡住沿 x 推进的路径"""
    pins = []
    for sx in (-1, 1):
        p = make_pivot_pin()
        # 局部 +z（杆的方向）转到 −sx·x（朝里）
        p.apply_transform(
            trimesh.transformations.rotation_matrix(-sx * np.pi / 2, [0, 1, 0])
        )
        p.apply_translation(
            [sx * (STRUT_X_OUT + PIVOT_PIN_HEAD_H), nut_y(tilt_deg), PIVOT_Z]
        )
        pins.append(p)
    return trimesh.util.concatenate(pins)


def print_orient_tray_strut(tray, strut):
    """板托 + 撑杆打印朝向：粘 KT 板那面朝下（绕 y 转 180°），合成一个 mesh"""
    m = trimesh.util.concatenate([tray, strut])
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 1, 0]))
    return _to_bed(m)


def print_orient_pivot_pin(pin):
    """短销打印朝向：头贴平台"""
    return _to_bed(pin.copy())


# ===================== 整机装配（Task 6）=====================
# 不随转向、俯仰变的零件只造一次（_cached 返回副本）。
# 挂钩用带弹性垫圈的实件；垫圈凸点和转盘底面的预压干涉由测试单独处理。
#
# 弹性垫圈推力和转动部分重量的比较（按 assemble() 的网格体积 × PETG 1.27 g/cm³，100% 填充）：
#   转盘 ≈ 90 g、转盘座 ≈ 100 g、板托 ≈ 65 g、撑杆 ≈ 22 g、丝杆 ≈ 17 g、螺母滑块 ≈ 13 g、
#   台阶螺丝 ≈ 10 g、铰链销 ≈ 7 g、座螺丝 ≈ 5 g、短销 / 卡簧 / 方销 ≈ 2 g，合计约 330 g；
#   KT 板 300 × 300 × 5 按 0.03 g/cm³ ≈ 14 g，铝箔约 4 g。总计约 350 g ≈ 3.4 N
#   （常用 15～40% 填充时实际更轻，约 2～2.5 N）。
# 垫圈推力：压进 0.4（螺丝头贴住托架底面后）时约 6 N，压进 0.6 时约 9 N，都大于 3.4 N。
# 所以转盘不是靠重力坐在托架上：垫圈把整个转动部分往上顶，直到台阶螺丝头贴住托架底面，
# 转盘底面离托架顶面 DISC_GAP + HEAD_GAP = 0.5。往上掀（风从下往上吹）直接由螺丝头顶住，没有间隙；
# 往下压超过约 6 − 3.4 ≈ 2.6 N 时垫圈再被压 0.5，转盘底面就落到托架顶面上，上下晃动最多 0.5 mm
# （这时悬臂变形 0.9，应变约 1.3%，仍在槽底 1.2 的变形空间内）。
# 就算垫圈蠕变失去预压，转盘也只是靠重力坐在托架顶面上，往上的晃动仍被螺丝头限制在 0.5 mm 以内
# （防松方销对槽时倒回的 0.21 mm 另算）。
# 结论：垫圈推力和重量的关系没有问题，不用改。


@functools.lru_cache(maxsize=8)
def _turning_parts(yaw_deg, tilt_deg):
    """随转盘转的零件 + 蜗杆（装配坐标），按 (yaw, tilt) 缓存；只读，assemble 返回副本"""
    ym = yaw_matrix(yaw_deg)
    tm = tilt_matrix(tilt_deg)
    turning = {
        "disc": _cached("disc", build_disc),
        "seat": _cached("seat", build_seat),
        "seat_screws": place_seat_screws(),
        "lead_screw": place_lead_screw(tilt_deg),
        "screw_clip": place_screw_clip(),
        "nut": place_nut(tilt_deg),
        "tray": _cached("tray", build_tray).apply_transform(tm),
        "strut": place_strut(tilt_deg),
        "pivot_pins": place_pivot_pins(tilt_deg),
        "board": board_mesh().apply_transform(tm),
        "hinge_pins": place_hinge_pins(),
    }
    for m in turning.values():
        m.apply_transform(ym)
    return {
        "worm": place_worm(yaw_deg),
        "disc_bolt": place_disc_bolt(yaw_deg),
        "disc_lock_pin": place_disc_lock_pin(yaw_deg),
        **turning,
    }


@functools.lru_cache(maxsize=4)
def _fixed_parts(bar_thickness):
    """挂在方钢上不动的零件（装配坐标）：挂钩、方钢、顶紧旋钮、蜗杆托架盖子"""
    hook = _cached("hook", build_hook)
    _, _, knob = build_clamp_check(bar_thickness)
    bar = _box(-200, 200, BAR_THICKNESS - bar_thickness, BAR_THICKNESS, -100, 0)
    return {
        "hook": hook,
        "bar": bar,
        "clamp_knob": knob,
        "worm_caps": _cached("worm_caps", place_worm_caps),
    }


def assemble(yaw_deg=0.0, tilt_deg=20.0, bar_thickness=BAR_THICKNESS):
    """整机装配：左右转 yaw_deg、俯仰 tilt_deg、方钢实际厚 bar_thickness，
    返回 {零件名: Trimesh}（装配坐标，每次调用都是新副本）。
    nut 是螺母滑块和螺母合在一起；seat_screws、hinge_pins、pivot_pins、worm_caps 各是几件合成一个 mesh。
    """
    parts = {
        **_fixed_parts(float(bar_thickness)),
        **_turning_parts(float(yaw_deg), float(tilt_deg)),
    }
    return {k: m.copy() for k, m in parts.items()}


# ===================== 打印件导出（Task 7）=====================
OUTPUT_DIR = "output/foil_bracket_v3"
PRINT_COUNT = {"worm_cap": 3, "seat_screw": 2, "pivot_pin": 2}  # 其余各打 1 个
REUSED_V2 = "clamp_knob ×1、hinge_pin ×2（v2 已打印，直接复用，不重打）"


def print_parts():
    """v3 新打印的所有零件，已摆好打印朝向（和各自的打印检查测试用的朝向一致）。
    复用的 v2 零件（clamp_knob、hinge_pin ×2）不在这里。"""
    lie_y_up = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    parts = {
        # 侧放，+x 朝上，轮廓贴平台（层线平行于轮廓，顶紧时腿不沿层线开裂）
        "hook": print_orient_hook(build_hook()),
        # 齿圈面贴平台正着打印
        "disc": build_disc(),
        # 头贴平台
        "disc_bolt": make_disc_bolt(),
        # 方销躺平打印
        "disc_lock_pin": make_disc_lock_pin().apply_transform(lie_y_up),
        # 手轮盘面贴平台，蜗杆竖立（45° 齿面朝下）
        "worm": make_worm().apply_transform(lie_y_up),
        "worm_cap": print_orient_cap(make_worm_cap()),
        # 底板贴平台
        "seat": build_seat(),
        # 头贴平台
        "seat_screw": make_seat_screw(),
        # 手轮贴平台竖着打印
        "lead_screw": print_orient_lead_screw(make_lead_screw()),
        # 底板贴平台
        "nut_slider": build_nut_slider(),
        # 轴竖直，45° 齿面朝下
        "nut_insert": print_orient_nut_insert(make_nut_insert()),
        # 平放
        "screw_clip": make_screw_clip(),
        # 板托和撑杆一体打印：粘 KT 板那面贴平台，撑杆折叠、横梁已在套管里
        "tray_strut": print_orient_tray_strut(*build_tray_strut()),
        # 头贴平台
        "pivot_pin": print_orient_pivot_pin(make_pivot_pin()),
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
            f"{name:14s} x{n}  {x:6.1f} x {y:6.1f} x {z:6.1f} mm  "
            f"watertight={part.is_watertight}  -> {path}"
        )
    print(f"复用 v2 零件：{REUSED_V2}")
    # 装配预览（左右 0°、俯仰 20°，不含方钢和 KT 板）
    p = assemble(0, 20)
    preview = trimesh.util.concatenate(
        [m for k, m in p.items() if k not in ("bar", "board")]
    )
    preview.export(f"{OUTPUT_DIR}/assembly.stl")
    print(f"assembly preview -> {OUTPUT_DIR}/assembly.stl")


if __name__ == "__main__":
    main()
