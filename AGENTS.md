# 3D Print Models Project

## Project Overview

使用 Python + trimesh 库生成 3D 打印模型的项目。每个 `.py` 文件是一个独立的模型生成脚本，运行后导出 `.stl` 文件。

## Environment Management

- **使用 uv 管理 Python 依赖和虚拟环境**
- 虚拟环境位于 `.venv/`
- 运行脚本时使用 `uv run python <script>.py`
- 安装依赖使用 `uv pip install <package>`

## Tech Stack

- Python 3
- trimesh (3D 网格生成和操作)
- numpy (数值计算)

## Conventions

- 模型脚本放在项目根目录
- 导出文件格式: `.stl` (3D 打印用), `.obj` (可选)
- 所有模型脚本包含 `main()` 函数作为入口
- 中文注释
