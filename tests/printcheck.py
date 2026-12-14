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


def end_held_strips(m, min_len=5.0, max_ratio=0.25):
    """找“只靠一端托着”的朝下水平窄条（悬臂片的下表面）。

    floating_floor_area 跳过窄于 MAX_CANTILEVER 的长条，因为从墙上直接悬挑的唇沿长边连着墙；
    但沿 y 伸出、两侧悬空、只有根部连着墙的悬臂片，下表面也是窄条，打印时会下垂。
    判据：窄条边界上，相邻面往下延伸（下面有材料托着）的边总长 < max_ratio × 窄条长度。
    返回 [(打印 z, 长度, 被托住的边长)]
    """
    n = m.face_normals
    down = np.where((n[:, 2] < -0.999) & (m.triangles[:, :, 2].min(axis=1) > 0.5))[0]
    if len(down) == 0:
        return []
    keep = set(down)
    adj = m.face_adjacency
    edges = [e for e in adj if e[0] in keep and e[1] in keep]
    groups = trimesh.graph.connected_components(edges, nodes=down, min_len=1)
    found = []
    for g in groups:
        g = set(int(f) for f in g)
        pts = m.triangles[list(g)].reshape(-1, 3)
        ext = np.ptp(pts[:, :2], axis=0)
        if ext.min() > MAX_CANTILEVER or ext.max() < min_len:
            continue
        z = float(pts[:, 2].mean())
        held = 0.0
        for (f0, f1), (v0, v1) in zip(adj, m.face_adjacency_edges):
            if (f0 in g) == (f1 in g):
                continue
            other = f1 if f0 in g else f0
            if m.triangles[other][:, 2].min() < z - 0.05:
                held += float(np.linalg.norm(m.vertices[v0] - m.vertices[v1]))
        if held < max_ratio * ext.max():
            found.append((round(z, 2), round(float(ext.max()), 2), round(held, 2)))
    return found


def side_cantilevers(m, layer=0.2, lookback=2.0, tol=0.3, min_area=0.3, max_ratio=0.25):
    """找“只靠侧面一端连着”的悬臂块（切片软件报的浮空悬臂）。

    floating_islands 只比相邻两层、按整块截面判断：一根水平圆柱从侧面接在竖腿上时，
    圆柱最低那层截面和腿的截面连成一块，所以查不出来。这里改成看“新长出来的区域”：
    本层截面减去下面 lookback 毫米内所有层的并集（外扩 tol，≥ 34° 的斜面每层只多长 0.2，
    被外扩吃掉），剩下的就是下面 2 mm 内完全没有材料托着的区域。
    这块区域的边界里，挨着下面材料的那段长度 < max_ratio × 区域长度，就是只靠一端托着的悬臂；
    两边都挨着材料的是架桥（孔顶），不报。离平台 ≤ 0.5 mm 的层不查。
    返回 [(z, 面积, 长度, 被托住的边长)]
    """
    found, below = [], []
    keep = max(1, int(round(lookback / layer)))
    for z in np.arange(layer / 2 + 0.013, m.bounds[1][2], layer):
        s = m.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
        polys = [] if s is None else list(s.to_2D(to_2D=np.eye(4))[0].polygons_full)
        cur = unary_union(polys)
        if z > m.bounds[0][2] + 0.5 and not cur.is_empty:
            support = unary_union(below).buffer(tol) if below else None
            new = cur if support is None else cur.difference(support)
            parts = getattr(new, "geoms", [new])
            for p in parts:
                if p.geom_type != "Polygon" or p.area < min_area:
                    continue
                length = float(max(np.ptp(np.asarray(p.exterior.coords), axis=0)))
                held = (
                    0.0
                    if support is None
                    else p.boundary.intersection(support.buffer(0.05)).length
                )
                if held < max_ratio * length:
                    found.append(
                        (
                            round(float(z), 2),
                            round(p.area, 3),
                            round(length, 2),
                            round(held, 2),
                        )
                    )
        below = (below + [cur])[-keep:]
    return found
