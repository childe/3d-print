import trimesh
import numpy as np


def create_hollow_sphere_with_lines():
    """
    创建一个带有经纬线的镂空球体
    9条纬线，8条经线
    """

    # 球体基本参数
    radius = 1.0  # 球体半径
    tube_radius = 0.02  # 线条的粗细半径

    # 经纬线参数
    num_latitude_lines = 9  # 纬线数量
    num_longitude_lines = 8  # 经线数量

    all_meshes = []

    # 创建纬线（水平圆圈）
    print("正在创建纬线...")
    for i in range(num_latitude_lines):
        # 计算纬度角度（从-90度到90度）
        latitude_angle = np.pi * (i / (num_latitude_lines - 1) - 0.5)

        # 计算该纬度的圆圈半径
        circle_radius = radius * np.cos(latitude_angle)

        # 如果圆圈半径太小，跳过（避免在极点创建过小的圆）
        if circle_radius < 0.1:
            continue

        # 计算纬线的Z坐标（高度）
        z_height = radius * np.sin(latitude_angle)

        # 创建纬线圆环
        latitude_line = trimesh.creation.annulus(
            r_min=circle_radius - tube_radius,
            r_max=circle_radius + tube_radius,
            height=tube_radius * 2
        )

        # 将纬线移动到正确的高度
        latitude_line.apply_translation([0, 0, z_height])
        all_meshes.append(latitude_line)

    # 创建经线（从北极到南极的半圆）
    print("正在创建经线...")
    for i in range(num_longitude_lines):
        # 计算经度角度
        longitude_angle = 2 * np.pi * i / num_longitude_lines

        # 创建经线路径点（半圆从北极到南极）
        num_points = 50  # 经线上的点数
        theta = np.linspace(0, np.pi, num_points)  # 从0到π（北极到南极）

        # 计算经线上各点的坐标
        x = radius * np.sin(theta) * np.cos(longitude_angle)
        y = radius * np.sin(theta) * np.sin(longitude_angle)
        z = radius * np.cos(theta)

        # 将点组合成路径
        points = np.column_stack([x, y, z])

        # 创建经线的圆柱体管道
        longitude_line = create_tube_from_path(points, tube_radius)
        all_meshes.append(longitude_line)

    # 合并所有网格
    print("正在合并所有部件...")
    hollow_sphere = trimesh.util.concatenate(all_meshes)

    # 设置颜色（金色）
    hollow_sphere.visual.face_colors = [255, 215, 0, 255]  # 金色

    return hollow_sphere


def create_tube_from_path(points, radius):
    """
    根据路径点创建管状几何体
    """
    # 计算路径的方向向量
    segments = []

    for i in range(len(points) - 1):
        # 获取当前点和下一个点
        p1 = points[i]
        p2 = points[i + 1]

        # 计算方向向量和长度
        direction = p2 - p1
        length = np.linalg.norm(direction)

        if length < 1e-6:  # 避免零长度段
            continue

        # 创建圆柱体段
        cylinder = trimesh.creation.cylinder(
            radius=radius,
            height=length
        )

        # 计算旋转矩阵以对齐圆柱体
        # 默认圆柱体沿Z轴，需要旋转到direction方向
        z_axis = np.array([0, 0, 1])
        direction_normalized = direction / length

        # 如果方向向量不是Z轴，则需要旋转
        if not np.allclose(direction_normalized, z_axis):
            if np.allclose(direction_normalized, -z_axis):
                # 如果方向是负Z轴，旋转180度
                rotation_matrix = trimesh.transformations.rotation_matrix(
                    np.pi, [1, 0, 0]
                )
            else:
                # 计算旋转轴（叉积）
                rotation_axis = np.cross(z_axis, direction_normalized)
                rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)

                # 计算旋转角度
                rotation_angle = np.arccos(np.clip(
                    np.dot(z_axis, direction_normalized), -1, 1
                ))

                # 创建旋转矩阵
                rotation_matrix = trimesh.transformations.rotation_matrix(
                    rotation_angle, rotation_axis
                )

            # 应用旋转
            cylinder.apply_transform(rotation_matrix)

        # 移动到正确位置（段的中点）
        center = (p1 + p2) / 2
        cylinder.apply_translation(center)

        segments.append(cylinder)

    # 合并所有段
    if segments:
        return trimesh.util.concatenate(segments)
    else:
        # 如果没有段，返回一个空的网格
        return trimesh.Trimesh()


def main():
    """主函数"""
    print("开始创建镂空球体...")

    # 创建镂空球体
    hollow_sphere = create_hollow_sphere_with_lines()

    # 显示模型信息
    print(f"\n镂空球体创建成功！")
    print(f"顶点数量: {len(hollow_sphere.vertices)}")
    print(f"面数量: {len(hollow_sphere.faces)}")
    print(f"边界框: {hollow_sphere.bounds}")
    print(f"体积: {hollow_sphere.volume:.4f} 立方单位")

    # 保存为STL文件用于3D打印
    hollow_sphere.export("hollow_sphere.stl")
    print("镂空球体已保存为 'hollow_sphere.stl'")

    # 尝试保存为OBJ文件
    try:
        hollow_sphere.export("hollow_sphere.obj")
        print("镂空球体已保存为 'hollow_sphere.obj'")
    except Exception as e:
        print(f"无法导出OBJ文件: {e}")
        print("STL导出成功 - 可用于3D打印")

    print("镂空球体文件创建完成！")


if __name__ == "__main__":
    main()