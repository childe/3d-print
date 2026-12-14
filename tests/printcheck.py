"""共享的打印可行性检查：贴床面积、悬空平面、逐层浮空岛"""

import numpy as np
import trimesh
from shapely.ops import unary_union


def bed_contact_area(m):
    n = m.face_normals
    on_bed = (n[:, 2] < -0.99) & (m.triangles[:, :, 2].max(axis=1) < 0.01)
    return m.area_faces[on_bed].sum()


MAX_CANTILEVER = 3.5


def floating_floor_area(m):
    """最大一块悬空的水平朝下平面面积（需要支撑）；孔顶/螺纹牙顶这类小弧面不计"""
    n = m.face_normals
    floating = np.where((n[:, 2] < -0.999) & (m.triangles[:, :, 2].min(axis=1) > 0.5))[
        0
    ]
    if len(floating) == 0:
        return 0.0
    keep = set(floating)
    edges = [e for e in m.face_adjacency if e[0] in keep and e[1] in keep]
    groups = trimesh.graph.connected_components(edges, nodes=floating, min_len=1)
    areas = []
    for g in groups:
        g = list(g)
        ext = np.ptp(m.triangles[g].reshape(-1, 3)[:, :2], axis=0)
        # 窄于 3.5 mm 的长条是从墙上直接悬挑出去的唇，不用支撑
        if ext.min() > MAX_CANTILEVER:
            areas.append(m.area_faces[g].sum())
    return max(areas, default=0.0)


def floating_islands(m, layer=0.2):
    """逐层切片，找“下面一层完全没有材料”的新区域（切片软件报的浮空区域）"""
    found, prev = [], None
    # 切片高度错开 0.013：避免正好落在孔底/面上这种退化位置（截面会算错）
    for z in np.arange(layer / 2 + 0.013, m.bounds[1][2], layer):
        s = m.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
        polys = [] if s is None else list(s.to_2D(to_2D=np.eye(4))[0].polygons_full)
        if prev is not None:
            found += [
                (round(float(z), 2), round(p.area, 3))
                for p in polys
                if p.area > 0.005 and p.intersection(prev).area < 1e-4
            ]
        prev = unary_union(polys)
    return found
