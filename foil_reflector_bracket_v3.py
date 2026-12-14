"""反光板支架 v3：手轮微调版（蜗杆转左右，丝杆转俯仰）。

坐标沿用 v2：x 沿方钢，y 往屋外，z 向上；转盘坐标原点在 (0, 110, 0)。

运动范围的来源（阳台朝向待定，取两种情况的包络）：
- 阳台正对正南：反光板需要左右 ±41.3°、俯仰 24.3°
- 阳台朝向偏 15°：需要左右 ±47.5°、俯仰 32°
所以取左右 YAW_MAX = ±50°，俯仰 TILT_MAX = 0～40°，两种情况都有余量。

自锁：蜗杆和丝杆的螺旋角都 ≤ 6°（PETG 摩擦角约 10° 以上），手松开后板不会自己转。
风载：按板中心受 10 N 推力、2 倍余量估算。
"""

import numpy as np

# ---- 运动范围 ----
YAW_MAX = 50  # 左右 ±50°
TILT_MAX = 40  # 俯仰 0～40°

# ---- 蜗杆蜗轮（转左右）----
WHEEL_TEETH = 60
WORM_MODULE = 1.5
WORM_PITCH_D = 16.0
WHEEL_PITCH_R = WHEEL_TEETH * WORM_MODULE / 2  # 45
WORM_AXIS_X = WHEEL_PITCH_R + WORM_PITCH_D / 2  # 53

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
