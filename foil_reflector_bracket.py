"""
阳台铝箔反光板支架

挂在竖直扁铁栏杆上，托住贴铝箔的 KT 板，可左右转向 + 上下俯仰。
两个转轴都用端面齿盘（每 10° 一格）+ 打印旋钮螺丝锁紧，全部零件可打印。
设计文档：docs/superpowers/specs/2026-11-25-foil-reflector-bracket-design.md
"""

import numpy as np
import trimesh

# ===== 用户参数 =====
BAR_THICKNESS = 6.0  # 扁铁厚度（待用户测量）

# ===== 打印螺纹 =====
THREAD_MAJOR = 12.0  # 螺纹大径
THREAD_PITCH = 2.5  # 螺距
THREAD_DEPTH_RATIO = 0.6  # 牙深 = 0.6 × 螺距
THREAD_CLEARANCE = 0.3  # 内螺纹径向间隙

# ===== 端面齿盘 =====
GEAR_TEETH = 36  # 每 10° 一齿
GEAR_R_IN = 8.0
GEAR_R_OUT = 19.0
TOOTH_HEIGHT = 1.6
TOOTH_TIP_FLAT = 0.3  # 齿尖削平宽度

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


def make_thread_hole_cutter(length):
    """挖内螺纹用的刀具：外螺纹径向放大 THREAD_CLEARANCE"""
    return _threaded_cylinder(
        length,
        THREAD_MAJOR / 2 + THREAD_CLEARANCE,
        THREAD_DEPTH_RATIO * THREAD_PITCH,
        THREAD_PITCH,
    )


def make_face_gear(
    r_in=GEAR_R_IN, r_out=GEAR_R_OUT, teeth=GEAR_TEETH, height=TOOTH_HEIGHT
):
    """朝 +z 的径向 V 齿环，齿位于 z∈[0, height]，下方带 1 mm 底环便于与零件合并"""
    step = 2 * np.pi / teeth
    tip_half = {r: TOOTH_TIP_FLAT / 2 / r for r in (r_in, r_out)}
    pad = np.radians(0.5)  # 相邻齿底部略重叠，保证合并后流形
    parts = [trimesh.creation.annulus(r_in, r_out, height=1.0, sections=teeth * 4)]
    parts[0].apply_translation([0, 0, -0.5])
    for i in range(teeth):
        a0, a1 = i * step - pad, (i + 1) * step + pad
        am = (i + 0.5) * step
        pts = []
        for r in (r_in, r_out):
            for a in (a0, a1):
                pts.append([r * np.cos(a), r * np.sin(a), 0.0])
            for a in (am - tip_half[r], am + tip_half[r]):
                pts.append([r * np.cos(a), r * np.sin(a), height])
        parts.append(trimesh.convex.convex_hull(np.array(pts)))
    return trimesh.boolean.union(parts)


def make_knob_screw(shank_length):
    """旋钮螺丝：旋钮头在下（z∈[0, KNOB_H]），螺纹杆向 +z 伸出 shank_length"""
    knob = trimesh.creation.cylinder(radius=KNOB_D / 2, height=KNOB_H, sections=96)
    knob.apply_translation([0, 0, KNOB_H / 2])
    grips = []
    for i in range(KNOB_GRIPS):
        a = 2 * np.pi * i / KNOB_GRIPS
        g = trimesh.creation.cylinder(radius=3.0, height=KNOB_H + 2, sections=32)
        g.apply_translation(
            [KNOB_D / 2 * np.cos(a), KNOB_D / 2 * np.sin(a), KNOB_H / 2]
        )
        grips.append(g)
    knob = trimesh.boolean.difference([knob, trimesh.boolean.union(grips)])
    rod = make_thread_rod(shank_length + 1)
    rod.apply_translation([0, 0, KNOB_H - 1])
    return trimesh.boolean.union([knob, rod])


def main():
    pass


if __name__ == "__main__":
    main()
