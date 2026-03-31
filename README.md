# 3D Print Models

用 Python 脚本生成 3D 打印模型（STL 文件）的工具集。

## 依赖

- Python 3.12+
- [trimesh](https://trimesh.org/) — 三角网格处理库
- [NumPy](https://numpy.org/)
- [uv](https://docs.astral.sh/uv/) — 依赖和虚拟环境管理

```bash
uv sync
```

## 脚本说明

### `earth_cutaway.py` — 7/8 地球剖面模型

生成一个用于 3D 打印的地球内部结构剖面模型。模型保留了地球的 7/8，在**北半球切除 1/4 楔形**（x>0, y<0, z>0 象限），暴露出地球的内部分层结构。

**模型特征：**

- 保留南半球完整球体 + 北半球 3/4，形成 7/8 球体
- 切口处形成三个暴露剖面：2 个垂直剖面（y=0 和 x=0）+ 1 个水平赤道剖面（z=0）
- 在所有暴露剖面上用**凹槽**标记地层边界，便于直观辨认各层
- 输出单一 watertight 实体 STL，可直接切片打印

**地层结构（由外到内）：**

| 层 | 半径范围 (mm) | 厚度 (mm) |
|---|---|---|
| 地壳 (Crust) | 47.5 ~ 50.0 | 2.5 |
| 上地幔 (Upper Mantle) | 41.0 ~ 47.5 | 6.5 |
| 下地幔 (Lower Mantle) | 27.0 ~ 41.0 | 14.0 |
| 外核 (Outer Core) | 12.0 ~ 27.0 | 15.0 |
| 内核 (Inner Core) | 0.0 ~ 12.0 | 12.0 |

**可调参数：**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `TOTAL_RADIUS` | 50.0 mm | 地球总半径 |
| `GROOVE_DEPTH` | 1.5 mm | 层界凹槽深度 |
| `GROOVE_WIDTH` | 1.0 mm | 层界凹槽宽度 |
| `SPHERE_SUBDIVISIONS` | 4 | 球体网格细分级别（越大越光滑） |

**使用方法：**

```bash
uv run python earth_cutaway.py
```

运行后在当前目录生成 `earth_cutaway.stl`。

---

### `ztz99a_tank.py` — ZTZ-99A 主战坦克 v2

生成 1:73 比例的 ZTZ-99A（99A 式主战坦克）3D 打印模型，输出单个 `ztz99a_tank.stl`。

**模型特征：**

- 总长 150mm（含炮管）
- 车体长 104mm，车宽 48mm，车高 33mm
- 更贴近真实 99A 的楔形炮塔、烟幕弹、发动机舱和分段侧裙板
- 炮塔 360° 旋转
- 炮管 -5° 到 +15° 俯仰
- 12 个负重轮可转
- 驾驶员舱盖与车长舱盖可开合
- 适合 FDM 打印的 print-in-place 一体成型布局，允许少量支撑

**使用方法：**

```bash
uv run python ztz99a_tank.py
```

运行后在当前目录生成 `ztz99a_tank.stl`。

**测试：**

```bash
uv run pytest -v
```

---

> 其他脚本（`cube_display.py`、`hollow_sphere.py`、`ring_10cm.py`、`sofa_model.py`）都是一些测试玩的Demo，不做介绍了。但个人随意的项目，代码也放了上来。
