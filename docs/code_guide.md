# 代码说明文档

本文件用于整理各源码模块的职责、输入输出及核心实现，供清洗、建模、看板和文档成员对接使用。

## 1. 运行环境

- Python 3.10 及以上
- 依赖列表见根目录 `requirements.txt` 与 `pyproject.toml`

## 2. 模块划分

| 目录 | 职责说明 | 输入路径 | 输出路径 |
| :--- | :--- | :--- | :--- |
| `src/etl/` | 原始日志审计、宏观统计、用户特征构建和数据摘要图生成 | `RAW_USER_CSV` 或 `淘宝应用上的用户行为数据/tianchi_mobile_recommend_train_user.csv` | `data/processed/*`、`reports/figures/*` |
| `src/models/` | 特征缩放变换、多算法聚类评估对比与报告静态图表导出 | `data/processed/user_features.csv` | `models/*.joblib`、`reports/*` |
| `src/dashboard/` | 基于 Streamlit 的交互式用户画像可视化看板 | `data/processed/*`、`models/*`、`reports/*` | 本地 Web 页面 |

## 3. ETL 脚本说明

以下脚本均从项目根目录运行。大文件按 200,000 行分块读取；路径默认来自 `src/config.py`，本机原始 CSV 可通过环境变量 `RAW_USER_CSV` 指定。

| 脚本 | 作用 | 主要输出 |
| :--- | :--- | :--- |
| `src/etl/01_audit_clean.py` | 审计字段缺失、行为编码、时间范围、用户/商品/类目数量、重复键和用户活跃度；只标记，不删除或改写原始记录。重复键审计用临时 SQLite 数据库跨分块统计，运行结束后清理。 | `data/processed/cleaning_report.json` |
| `src/etl/02_build_macro_stats.py` | 按日、小时汇总事件量和 UV，并计算同一时期内的行为共现率。 | `daily_stats.csv`、`hourly_stats.csv`、`funnel_stats.csv` |
| `src/etl/03_build_user_features.py` | 每用户构造行为次数、活跃日期、近期活跃、商品/类目探索、时间段和定位特征；保留事件重复次数，按契约计算用户级字段。 | `data/processed/user_features.csv` |
| `src/etl/04_plot_data_summaries.py` | 根据宏观统计 CSV 生成报告用的日趋势、小时分布和用户行为覆盖图。 | `reports/figures/daily_behavior_trends.png`、`hourly_behavior_patterns.png`、`monthly_user_behavior_coverage.png` |

## 4. 关键口径

- `daily_stats.pv_to_buy_rate` 为当日购买 UV / 浏览 UV；`funnel_stats.rate_from_pv` 为同一时期步骤 UV / PV UV。
- 漏斗描述同一时期的用户行为共现。数据时间精度为小时，且没有订单号或会话 ID，不能据此解释为严格的事件顺序或因果转化。
- `user_features.pv_to_buy_rate` 和 `intent_to_buy_rate` 是带平滑项的事件次数比值，不是概率，可能大于 1。
- 原始 CSV 只读；清洗和统计脚本不生成大型明细副本。审计报告仅记录源文件名，不记录个人机器的绝对路径。
