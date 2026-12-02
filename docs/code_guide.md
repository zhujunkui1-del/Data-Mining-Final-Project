# 代码说明文档

本文件用于整理各源码模块的职责、输入输出及核心算法实现，待开发完成后补全细节。

## 1. 运行环境

- Python 3.10 及以上
- 依赖列表见根目录 `requirements.txt` 与 `pyproject.toml`

## 2. 模块划分

| 目录 | 职责说明 | 输入路径 | 输出路径 |
| :--- | :--- | :--- | :--- |
| `src/etl/` | 原始日志质量审计、宏观指标汇总与用户特征宽表构建 | `data/raw/*.csv` | `data/processed/*` |
| `src/models/` | 特征缩放变换、多算法聚类评估对比与报告静态图表导出 | `data/processed/user_features.csv` | `models/*.joblib`、`reports/*` |
| `src/dashboard/` | 基于 Streamlit 的交互式用户画像可视化看板 | `data/processed/*`、`models/*`、`reports/*` | 本地 Web 页面 |

## 3. 核心实现说明

待各模块代码定稿后，在此补充主要脚本的运行参数、核心函数以及聚类算法调参记录。
