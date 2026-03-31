#!/bin/bash
# 一键运行所有浮空检测工具

set -e  # 任何错误就退出

echo "🔍 坦克模型浮空检测工具"
echo "========================"
echo ""

# 检查Python
if ! command -v python3 &> /dev/null; then
    echo "❌ 错误: 未找到python3"
    exit 1
fi

# 检查必要的库
echo "📦 检查Python库..."
python3 -c "import trimesh; import numpy" 2>/dev/null || {
    echo "❌ 缺少必要库，正在安装..."
    pip install trimesh numpy
}
echo "✅ 库检查完成"
echo ""

# 生成最新的STL
echo "🏗️  生成最新的STL模型..."
python3 ztz99a_tank.py > /dev/null
echo "✅ STL生成完成"
echo ""

# 运行分析
echo "📊 开始分析..."
echo ""

echo "▶️  运行悬臂角度检测..."
echo "─────────────────────────────────────────"
python3 detect_overhangs.py
echo ""

echo "▶️  运行浮空几何检测..."
echo "─────────────────────────────────────────"
python3 detect_floating.py
echo ""

# 保存报告
echo "💾 保存分析报告..."
python3 detect_overhangs.py > analysis_report.txt 2>&1
python3 detect_floating.py >> analysis_report.txt 2>&1
echo "✅ 报告已保存到: analysis_report.txt"
echo ""

echo "🎯 分析完成！"
echo ""
echo "📋 建议的后续步骤:"
echo "  1. 如果浮空检测说'No floating detected' → 在拓竹中调整设置"
echo "  2. 如果浮空检测说'Found floating geometry' → 需要修改模型"
echo ""
echo "💡 查看完整报告:"
echo "  cat analysis_report.txt"
echo ""
