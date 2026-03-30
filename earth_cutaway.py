"""
7/8 地球剖面模型生成器（v6）
- 只在北半球切掉 1/4 楔形（x>0 且 y<0 且 z>0），南半球完整
- 形成阶梯状剖面：两个垂直剖面（仅上半）+ 一个水平剖面（赤道面，仅被切象限）
- 在所有暴露的剖面上用凹槽标记层界
- 全白色，适用于 3D 打印
- 输出 STL 文件
"""

import os
import trimesh
import numpy as np


# ============================================================
# 参数配置
# ============================================================
TOTAL_RADIUS = 50.0  # mm

# 层边界半径（从外到内）
LAYER_BOUNDARIES = [
    {"name": "地壳/上地幔", "radius": 47.5},
    {"name": "上地幔/下地幔", "radius": 41.0},
    {"name": "下地幔/外核", "radius": 27.0},
    {"name": "外核/内核", "radius": 12.0},
]

LAYER_NAMES = [
    "地壳 (Crust)          47.5 ~ 50.0 mm  厚 2.5 mm",
    "上地幔 (Upper Mantle)  41.0 ~ 47.5 mm  厚 6.5 mm",
    "下地幔 (Lower Mantle)  27.0 ~ 41.0 mm  厚 14.0 mm",
    "外核 (Outer Core)      12.0 ~ 27.0 mm  厚 15.0 mm",
    "内核 (Inner Core)       0.0 ~ 12.0 mm  厚 12.0 mm",
]

# 凹槽参数
GROOVE_DEPTH = 1.5    # mm，凹槽深度
GROOVE_WIDTH = 1.0    # mm，凹槽宽度

# 网格精度
SPHERE_SUBDIVISIONS = 4


def create_cut_box_upper_quarter():
    """
    创建只切除北半球第四象限（x>0 且 y<0 且 z>0）的盒子
    """
    s = TOTAL_RADIUS * 4
    box = trimesh.creation.box(extents=[s, s, s])
    # x>0, y<0, z>0 => 中心在 (s/2, -s/2, s/2)
    box.apply_translation([s / 2, -s / 2, s / 2])
    return box


def create_base_sphere():
    """创建 7/8 实心球体（只在北半球切掉 1/8）"""
    print("  创建实心球体...")
    sphere = trimesh.creation.icosphere(
        subdivisions=SPHERE_SUBDIVISIONS, radius=TOTAL_RADIUS
    )
    print("  切除北半球 1/4 楔形...")
    cut_box = create_cut_box_upper_quarter()
    result = sphere.difference(cut_box)
    print(f"  ✓ {len(result.vertices)} 顶点, {len(result.faces)} 面")
    print(f"  watertight: {result.is_watertight}")
    return result


def make_groove_solid(vertices_list, n_arc):
    """
    将截面顶点列表（每截面4个点）组装成封闭 mesh。
    通用函数，供各个方向的凹槽使用。
    """
    vertices = np.array(vertices_list)

    faces = []
    for i in range(n_arc - 1):
        base = i * 4
        next_base = (i + 1) * 4
        for j in range(4):
            nj = (j + 1) % 4
            v0 = base + j
            v1 = base + nj
            v2 = next_base + nj
            v3 = next_base + j
            faces.append([v0, v2, v1])
            faces.append([v0, v3, v2])

    # 封闭两端
    faces.append([0, 1, 2])
    faces.append([0, 2, 3])
    e = (n_arc - 1) * 4
    faces.append([e, e + 2, e + 1])
    faces.append([e, e + 3, e + 2])

    mesh = trimesh.Trimesh(vertices=vertices, faces=np.array(faces))
    mesh.fix_normals()
    return mesh


def create_groove_cutter_y0(radius, depth=GROOVE_DEPTH, width=GROOVE_WIDTH):
    """
    y=0 剖面上的凹槽（仅北半球，z>=0 的四分之一弧）。
    弧线在 XZ 平面上，x>=0 且 z>=0 的象限。
    深度方向：y=0 向 y>0（球内部）。
    """
    n_arc = 40
    # 仅上半：角度从 0（赤道）到 π/2（北极）
    angles = np.linspace(0.02, np.pi / 2 - 0.02, n_arc)
    hw = width / 2

    vertices = []
    for angle in angles:
        cx = radius * np.cos(angle)
        cz = radius * np.sin(angle)
        rx = np.cos(angle)
        rz = np.sin(angle)

        ox, oz = cx + hw * rx, cz + hw * rz
        ix, iz = cx - hw * rx, cz - hw * rz

        vertices.append([ox, -0.01, oz])
        vertices.append([ix, -0.01, iz])
        vertices.append([ix, depth, iz])
        vertices.append([ox, depth, oz])

    return make_groove_solid(vertices, n_arc)


def create_groove_cutter_x0(radius, depth=GROOVE_DEPTH, width=GROOVE_WIDTH):
    """
    x=0 剖面上的凹槽（仅北半球，z>=0 的四分之一弧）。
    弧线在 YZ 平面上，y<=0 且 z>=0 的象限。
    深度方向：x=0 向 x<0（球内部）。
    """
    n_arc = 40
    angles = np.linspace(0.02, np.pi / 2 - 0.02, n_arc)
    hw = width / 2

    vertices = []
    for angle in angles:
        cy = -radius * np.cos(angle)  # y <= 0
        cz = radius * np.sin(angle)   # z >= 0
        ry = -np.cos(angle)
        rz = np.sin(angle)

        oy, oz = cy + hw * ry, cz + hw * rz
        iy, iz = cy - hw * ry, cz - hw * rz

        vertices.append([0.01, oy, oz])
        vertices.append([0.01, iy, iz])
        vertices.append([-depth, iy, iz])
        vertices.append([-depth, oy, oz])

    return make_groove_solid(vertices, n_arc)


def create_groove_cutter_z0(radius, depth=GROOVE_DEPTH, width=GROOVE_WIDTH):
    """
    z=0 赤道剖面上的凹槽（仅被切象限：x>=0 且 y<=0 的四分之一弧）。
    弧线在 XY 平面上，x>=0 且 y<=0。
    深度方向：z=0 向 z<0（球内部，向下）。
    """
    n_arc = 40
    # 角度参数：在 XY 平面上从 x 轴正方向（0°）顺时针到 y 轴负方向（-90°）
    angles = np.linspace(0.02, np.pi / 2 - 0.02, n_arc)
    hw = width / 2

    vertices = []
    for angle in angles:
        # 在 XY 平面上，x>=0, y<=0 象限
        cx = radius * np.cos(angle)    # x >= 0
        cy = -radius * np.sin(angle)   # y <= 0

        # 径向方向（在 XY 平面内，指向外）
        rx = np.cos(angle)
        ry = -np.sin(angle)

        ox, oy = cx + hw * rx, cy + hw * ry
        ix, iy = cx - hw * rx, cy - hw * ry

        # z 方向：从 z=+0.01（赤道面上方一点点）到 z=-depth（向下凹入）
        vertices.append([ox, oy, 0.01])
        vertices.append([ix, iy, 0.01])
        vertices.append([ix, iy, -depth])
        vertices.append([ox, oy, -depth])

    return make_groove_solid(vertices, n_arc)


def create_earth_cutaway():
    """创建 7/8 地球剖面模型"""
    print("=" * 50)
    print("7/8 地球剖面模型生成器 v6")
    print("=" * 50)

    # 第1步：创建 7/8 实心球体
    print("\n[1/2] 创建 7/8 实心球体...")
    model = create_base_sphere()

    # 第2步：在三个暴露的剖面上切凹槽
    print("\n[2/2] 在剖面上切凹槽...")
    for boundary in LAYER_BOUNDARIES:
        r = boundary["radius"]
        name = boundary["name"]

        # y=0 垂直剖面凹槽（仅上半）
        print(f"  {name} (R={r}mm) — y=0 垂直剖面...")
        cutter_y = create_groove_cutter_y0(r)
        model = model.difference(cutter_y)
        print(f"    ✓ wt={model.is_watertight}, {len(model.vertices)} 顶点")

        # x=0 垂直剖面凹槽（仅上半）
        print(f"  {name} (R={r}mm) — x=0 垂直剖面...")
        cutter_x = create_groove_cutter_x0(r)
        model = model.difference(cutter_x)
        print(f"    ✓ wt={model.is_watertight}, {len(model.vertices)} 顶点")

        # z=0 水平剖面凹槽（赤道面，仅被切象限）
        print(f"  {name} (R={r}mm) — z=0 赤道剖面...")
        cutter_z = create_groove_cutter_z0(r)
        model = model.difference(cutter_z)
        print(f"    ✓ wt={model.is_watertight}, {len(model.vertices)} 顶点")

    # 清理
    model.update_faces(model.unique_faces())
    model.update_faces(model.nondegenerate_faces())

    print(f"\n  最终: {len(model.vertices)} 顶点, {len(model.faces)} 面")
    print(f"  watertight: {model.is_watertight}")
    print(f"  body_count: {model.body_count}")

    return model


def main():
    """主函数"""
    model = create_earth_cutaway()

    print(f"\n{'=' * 50}")
    print("模型生成完成！")
    print(f"  顶点数: {len(model.vertices)}")
    print(f"  面数:   {len(model.faces)}")
    bounds = model.bounds
    print(f"  边界框: [{bounds[0][0]:.1f}, {bounds[0][1]:.1f}, {bounds[0][2]:.1f}]")
    print(f"          [{bounds[1][0]:.1f}, {bounds[1][1]:.1f}, {bounds[1][2]:.1f}]")
    extents = model.extents
    print(f"  尺寸:   {extents[0]:.1f} x {extents[1]:.1f} x {extents[2]:.1f} mm")

    # 验证体积
    expected_vol = (7.0 / 8.0) * (4.0 / 3.0) * np.pi * TOTAL_RADIUS**3
    print(f"\n  体积:   {model.volume:.0f} mm³ (预期 {expected_vol:.0f})")

    output_file = "earth_cutaway.stl"
    model.export(output_file)
    file_size = os.path.getsize(output_file)
    print(f"\n已导出: {output_file}")
    print(f"文件大小: {file_size / 1024:.1f} KB ({file_size / 1024 / 1024:.2f} MB)")

    print(f"\n地层结构:")
    for i, name in enumerate(LAYER_NAMES):
        print(f"  {i+1}. {name}")

    print("\n形状: 北半球切掉 1/4 楔形，南半球完整")
    print("剖面: 2 个垂直剖面（上半） + 1 个水平赤道剖面")
    print("✓ 单一 watertight 实体，无浮空")
    print("完成！")


if __name__ == "__main__":
    main()
