# 代码说明文档

本文件用于整理各源码模块的职责、输入输出及核心实现，供清洗、建模、看板和文档成员对接使用。

## 1. 运行环境

- Python 3.10 及以上
- 依赖列表见根目录 `requirements.txt` 与 `pyproject.toml`

## 2. 模块划分

| 目录 | 职责说明 | 输入路径 | 输出路径 |
| :--- | :--- | :--- | :--- |
| `src/etl/` | 原始日志审计、宏观统计、用户特征构建和数据摘要图生成 | `RAW_USER_CSV` 或 `淘宝应用上的用户行为数据/tianchi_mobile_recommend_train_user.csv` | `data/processed/*`、`reports/figures/*` |
| `src/models/` | 特征变换、K-means/GMM 聚类比较、画像统计和评估图导出 | `data/processed/user_features.csv` | `models/*.joblib`、`reports/tables/*`、`reports/figures/*` |
| `src/models/behavior_mix_features.py` | 单一来源的16维行为构成特征构造，供模型导出、稳定性复核和看板推理共用 | `data/processed/user_features.csv` | 标准列序的特征 DataFrame |
| `src/dashboard/` | 基于 Streamlit 的交互式用户画像可视化看板 | `data/processed/*`、`models/*`、`reports/*` | 本地 Web 页面 |

`src/models/behavior_mix_features.py` 统一实现行为构成型16维特征，模型导出、稳定性复核和看板在线预测共用同一函数，避免离线与在线特征口径漂移。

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

## 5. 聚类比较基线

`src/models/01_compare_clustering.py` 从 `user_features.csv` 读取 10,000 个用户的特征，排除 `user_id`、`total_events`、`avg_daily_events` 和 `has_buy`，对计数特征及可能大于 1 的 `intent_to_buy_rate` 做 `log1p`，再用 `StandardScaler` 标准化。脚本以固定 `RANDOM_STATE` 比较 K-means 和对角协方差 Gaussian Mixture，候选 K 为 2 到 8。

每个候选结果包含抽样轮廓系数（最多 1,000 个样本）、Calinski-Harabasz 指数、Davies-Bouldin 指数、簇大小；K-means 另有 inertia，Gaussian Mixture 另有 AIC/BIC。簇编号按平均购买次数从高到低重排，方便多次运行后保持编号可解释。指标用于比较，不由脚本自动选定最终模型。

运行命令：

```bash
python src/models/01_compare_clustering.py
```

输出 `reports/tables/cluster_metrics.csv`、`cluster_profiles.csv`、`cluster_assignments.csv`、`reports/figures/cluster_metric_comparison.png` 和 `models/cluster_candidates.joblib`。

`src/models/02_feature_sensitivity.py` 比较体量型特征与行为构成型特征两种输入方案，仍以 K-means 和 Gaussian Mixture、K=2 至 8 评估。它用于检查分群结果是否主要由行为量大小驱动；不能替代对最终簇画像和业务问题的人工判断。画像表还记录簇用户数/占比、购买用户占比、原始行为均值及用户平均行为构成占比。脚本计算同 K 下不同特征方案、不同算法的调整兰德指数（ARI），用于量化标签分配的一致程度；ARI 衡量一致性，不是模型质量分数。

该脚本输出 `reports/tables/feature_sensitivity_metrics.csv`、`feature_sensitivity_profiles.csv`、`feature_sensitivity_assignments.csv`、`feature_sensitivity_agreement.csv`、`reports/figures/cluster_feature_set_sensitivity.png`、`behavior_mix_kmeans_k3_profile.png` 和 `models/feature_sensitivity_candidates.joblib`。K=3 行为构成候选图展示簇内平均行为占比及购买用户占比，仅作画像辅助。

`src/models/03_export_recommended_segmentation.py` 使用保存的行为构成型 K-means K=3 候选模型和标准化器，为 10,000 个用户重新计算标签，并核对其与敏感性分析保存的候选标签一致后，导出 `reports/tables/recommended_segment_assignments.csv`、具名画像 `recommended_segment_profiles.csv` 和 `models/recommended_user_segmenter.joblib`。脚本将候选模型固化为当前建议模型，不改变候选比较表。

`src/models/04_cluster_seed_stability.py` 在同一行为构成型特征和标准化器下，以 10 个随机种子分别重复拟合 K-means K=2、K=3，比较两两 ARI、与已保存候选标签的 ARI、抽样轮廓系数和簇画像变化。运行该脚本前先运行脚本 03，生成推荐模型包。结果写入 `reports/tables/cluster_seed_stability_runs.csv`、`cluster_seed_stability_summary.csv` 和 `cluster_seed_stability_profiles.csv`。

## 6. 交互式可视化看板模块

看板位于 `src/dashboard/`，基于 Streamlit 与 Plotly 实现，直接读取 `data/processed/`、`reports/tables/` 与 `models/recommended_user_segmenter.joblib`，不直接访问 508 MB 原始日志。

| 文件 | 作用 | 主要依赖与说明 |
| :--- | :--- | :--- |
| `.streamlit/config.toml` | 配置客户端视图模式与关闭统计上报 | 设置 `gatherUsageStats = false` 与 `toolbarMode = "viewer"`，隐藏开发按钮的同时保留主题切换入口 |
| `src/dashboard/data_loader.py` | 缓存数据加载、2D PCA 投影与单用户在线推理 | 调用共享的 `src/models/behavior_mix_features.py` 构造16维模型特征；使用 `@st.cache_data` 与 `@st.cache_resource` 缓存数据与模型，提供 `predict_single_user()` 计算分群标签、质心欧氏距离、相对贴近度与 PCA 坐标 |
| `src/dashboard/app.py` | 四页面交互看板主入口 | 使用原生 `st.navigation` 与 `st.Page` 管理 `/macro`、`/modeling`、`/persona`、`/lookup` 四个路由；通过 `@st.cache_data` 缓存常用 Plotly 图表，固定表格与图表高度减少切换抖动，并通过 CSS 主题变量自适应深浅双主题 |

### 核心函数与接口

- `build_behavior_mix_features(user_features)`：按推荐模型口径构造 16 维行为构成特征，保证在线模拟预测与离线聚类完全一致。
- `src/models/behavior_mix_features.py`：统一维护离线模型导出、种子稳定性分析与看板预测共用的特征列和公式，避免多份特征实现逐渐不一致。
- `load_user_workspace()`：合并用户特征表、K=3 推荐分群标签与 K=2 对照标签，并在标准化后的 16 维行为构成空间上拟合固定种子的二维 PCA 坐标供散点图与落点定位使用。
- `predict_single_user(raw_input, artifact, pca)`：对单名模拟用户执行缺失值中位数填充、标准化、K-Means 预测、簇编号映射以及到各簇质心的欧氏距离计算。

### 启动命令

```bash
streamlit run src/dashboard/app.py
```

详细操作步骤见 [docs/user_manual.md](user_manual.md)。
