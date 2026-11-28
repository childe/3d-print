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


def main():
    print("v2 WIP")


if __name__ == "__main__":
    main()
