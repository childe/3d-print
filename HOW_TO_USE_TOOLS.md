# 浮空检测工具使用指南

## 工具简介

### 1. `detect_overhangs.py` - 悬臂角度检测
**作用**: 分析模型中每个面的悬臂角度，找出陡峭的悬出

**输出内容**:
- 总悬臂面数和百分比
- 最大悬臂角度
- 极端悬臂位置（>60°的面）

**何时使用**: 想了解模型哪些部分有陡峭的悬出

---

### 2. `detect_floating.py` - 浮空几何检测
**作用**: 检测真正的"浮空"几何（没有下层支撑的结构）

**输出内容**:
- 按层级分析（Z轴方向）
- 找出可能缺少支撑的Z高度

**何时使用**: 检查是否有真正悬空的部分

---

## 使用步骤

### 前提条件

确保已安装必要的Python库：

```bash
pip install trimesh numpy
```

### 方法1: 直接运行（推荐）

进入项目目录，运行工具：

```bash
cd /Users/jialiu/Projects/3d-print

# 运行悬臂检测
python3 detect_overhangs.py

# 或者运行浮空检测
python3 detect_floating.py

# 或者都运行
python3 detect_overhangs.py && python3 detect_floating.py
```

### 方法2: 在Python脚本中使用

创建自己的分析脚本：

```python
#!/usr/bin/env python3
import sys
sys.path.insert(0, '/Users/jialiu/Projects/3d-print')

from detect_overhangs import analyze_overhangs
import trimesh

# 加载模型
mesh = trimesh.load('ztz99a_tank.stl')

# 分析悬臂（45度阈值）
result = analyze_overhangs(mesh, angle_threshold=45.0)

print(f"悬臂面数: {result['overhang_count']}")
print(f"最大悬臂角度: {result['max_overhang_angle']:.1f}°")

# 改变阈值再试一次（比如30度）
result30 = analyze_overhangs(mesh, angle_threshold=30.0)
print(f"30度以上的悬臂: {result30['overhang_count']} 面")
```

### 方法3: 导出详细报告

修改工具添加报告导出功能：

```bash
# 运行工具并保存输出
python3 detect_overhangs.py > overhang_report.txt
python3 detect_floating.py >> overhang_report.txt

# 查看报告
cat overhang_report.txt
```

---

## 理解输出结果

### 示例输出（detect_overhangs.py）

```
============================================================
3D OVERHANG AND FLOATING GEOMETRY ANALYSIS
============================================================

OVERALL MESH ANALYSIS:
  File: ztz99a_tank.stl
  Vertices: 7785
  Faces: 16346

CONNECTED COMPONENTS:
  Number of separate parts: 17
    Part 0: 743 verts, Z[0.00, 16.80]    ← 车体
    Part 1: 688 verts, Z[12.00, 33.00]   ← 炮塔
    Part 2: 375 verts, Z[17.60, 30.80]   ← 炮管
    Part 3-14: ... ← 轮子们
    Part 15: 158 verts, Z[14.80, 17.20]  ← 驾驶员舱盖
    Part 16: 169 verts, Z[30.60, 33.00]  ← 车长舱盖

OVERHANG ANALYSIS (45° threshold):
  Total overhang faces: 11497 (70.3%)
  Max overhang angle: 90.0°
  ⚠️  EXTREME overhangs (>60.0°): 10293 faces
      Face 0: angle=90.0°, center=(-48.7, -17.0, 2.3)
```

**如何理解**:
- `CONNECTED COMPONENTS` 列出了所有独立部件 ✓
- `70.3%` 的面是悬臂（轮子的侧面就是90°，这是正常的）
- `90.0°` 的极端悬臂是垂直的面（轮子、炮塔侧面）- 这是**正常的**

### 示例输出（detect_floating.py）

```
Layer-by-layer analysis (step=0.2mm):

✅ No obvious floating layers detected

SUMMARY:
No critical floating geometry issues detected!
```

**如何理解**:
- ✅ 没有检测到真正的浮空 - 模型设计是**可以打印的**
- 拓竹的警告很可能只是关于悬臂角度的警告

---

## 根据结果采取行动

### 如果输出显示 "No floating layers detected" ✅

→ 模型本身没问题，在拓竹中尝试：
1. 切换到 Arachne 壁生成器
2. 启用"为悬臂减速"
3. 使用 Tree 支撑

### 如果输出显示 "floating geometry detected" ⚠️

→ 需要修改模型：
1. 记下浮空出现在哪个Z高度
2. 在那个位置添加支撑结构
3. 重新生成STL并测试

### 如果输出显示大量 "90.0° overhangs" （如轮子）

→ 这是**正常的**，不需要修改
- 轮子本身就有垂直的侧面（90°）
- FDM可以打印垂直面
- 拓竹会自动添加支撑

---

## 高级用法

### 修改悬臂检测角度

编辑 `detect_overhangs.py` 的最后部分：

```python
# 改变这里的阈值
overhangs = analyze_overhangs(mesh, angle_threshold=30.0)  # 改为30°
```

然后重新运行，看30°以上有多少悬臂。

### 自定义层高分析

编辑 `detect_floating.py` 的最后部分：

```python
# 改变这里的步长（层高）
problematic = analyze_layer_support(mesh, step=0.1)  # 改为0.1mm（超精细层）
```

---

## 常见问题

**Q: 为什么轮子显示76%的悬臂？**
A: 因为轮子是圆环，侧面都是垂直的（90°法向量）。这是正常的！

**Q: 如果detect_floating.py说没有浮空，为什么拓竹还警告？**
A: 拓竹的警告是关于悬臂（overhang），不是浮空（floating）。这是两个不同的概念。

**Q: 我可以修改工具吗？**
A: 可以！这些都是Python脚本，你可以根据需要修改参数和输出。

---

## 完整示例流程

```bash
# 1. 进入项目目录
cd /Users/jialiu/Projects/3d-print

# 2. 生成最新的STL
python3 ztz99a_tank.py

# 3. 运行两个检测工具
echo "=== 悬臂分析 ===" 
python3 detect_overhangs.py

echo ""
echo "=== 浮空检测 ==="
python3 detect_floating.py

# 4. 保存结果
python3 detect_overhangs.py > analysis.txt 2>&1
python3 detect_floating.py >> analysis.txt 2>&1

# 5. 查看结果
cat analysis.txt

# 6. 根据结果决定下一步
# - 如果说没有浮空 → 在拓竹中调整设置
# - 如果说有浮空 → 修改模型代码添加支撑
```

