# 淘宝用户行为分群建模结果（初稿）

## 1. 建模目标

本阶段使用一行一用户的 `data/processed/user_features.csv`，探索移动端用户在活跃程度、行为构成和购买参与方面的差异。数据没有人工用户类别，因此本分析属于无监督分群；内部指标只能比较候选方案，不能证明某一群体天然存在或给出因果结论。

## 2. 特征与候选模型

基线脚本 `src/models/01_compare_clustering.py` 使用 20 个用户级行为特征，不把 `user_id`、总行为数、日均行为数或是否购买作为聚类输入。偏斜的计数特征和 `intent_to_buy_rate` 经 `log1p` 转换后用 `StandardScaler` 标准化。

敏感性脚本 `src/models/02_feature_sensitivity.py` 进一步比较两种特征口径：

- **体量型（volume_profile）**：包含浏览、收藏、加购、购买次数，活跃天数、购买天数、商品/类目探索量、近期活跃和行为比例等特征。
- **行为构成型（behavior_mix）**：不直接输入原始四类行为总次数或总事件数，改用收藏/加购/购买占比、活跃天数比例、购买天数与活跃天数之比、近期行为、商品/类目探索广度（`log1p`）以及时间、类目和定位比例。它降低了原始事件量的直接影响，但仍保留探索广度和近期行为信息。

对两种特征方案分别拟合 K-means 和对角协方差 Gaussian Mixture（GMM），比较 K=2 至 8。轮廓系数在固定随机种子下抽取 1,000 名用户估计；同时查看 Calinski-Harabasz、Davies-Bouldin、簇规模、K-means inertia 和 GMM AIC/BIC。另用调整兰德指数（ARI）检查相同用户在不同候选标签下是否被分到相近群体。ARI 衡量标签一致程度，不是聚类质量分数。

## 3. 候选指标

| 特征方案 | 算法 | K | 抽样轮廓系数 | CH 指数 | DB 指数 | 最小群体占比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 体量型 | K-means | 2 | 0.2659 | 3164.47 | 1.6550 | 33.96% |
| 行为构成型 | K-means | 2 | 0.2561 | 2300.83 | 1.8990 | 30.80% |
| 行为构成型 | K-means | 3 | 0.2092 | 1680.17 | 2.1430 | 20.09% |

在四种“特征方案 × 算法”组合中，K=2 的抽样轮廓系数均为本轮 K=2 至 8 范围内最高。就内部指标而言，K=2 的分离度较好；K=3 指标下降，但所有群体仍有约两成或以上用户，未出现很小的簇。完整候选指标见 `reports/tables/feature_sensitivity_metrics.csv`。

## 4. 行为构成型 K-means K=3 画像

下面的行为构成数值为“先按用户计算行为次数占该用户总事件数的比例，再在群内取平均”，不是将全群次数简单相除。购买用户占比表示该群中 `buy_cnt > 0` 的用户比例。

| 簇 | 暂定描述 | 用户数（占比） | 购买用户占比 | 平均总事件数 | 平均购买次数 | 平均行为占比：浏览 / 收藏 / 加购 / 购买 |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 0 | 高活跃、高购买频次 | 5,947（59.47%） | 99.88% | 1,827.9 | 17.28 | 94.3% / 1.8% / 2.8% / 1.2% |
| 1 | 活跃量较低、购买占比相对高 | 2,044（20.44%） | 100.00% | 299.1 | 7.63 | 92.1% / 1.2% / 3.5% / 3.2% |
| 2 | 浏览为主、购买参与较低 | 2,009（20.09%） | 44.90% | 385.9 | 0.92 | 96.3% / 1.4% / 1.8% / 0.4% |

三组的购买次数、购买用户比例和行为占比有明显描述性差异。暂定描述仅用于解释候选分群，不能据此称用户有确定的购买意图，也不能推断某类行为导致购买。

## 5. 标签一致性复核

- K-means 在 K=2 时，体量型与行为构成型标签 ARI=0.8159，说明粗粒度两群分配较接近。
- K-means 在 K=3 时，两种特征方案间 ARI=0.4064，细分标签对特征口径较敏感。
- 行为构成型 K=3 下，K-means 与 GMM 标签 ARI=0.3896；K-means 和 GMM 对这一细分候选的成员分配并不高度一致。

因此，K=2 可作为稳健、简洁的对照分群；K=3 的解释价值更贴近“购买行为差异”问题，但其成员划分依赖模型选择。完整 28 组 ARI 对照见 `reports/tables/feature_sensitivity_agreement.csv`。

### 随机初始化稳定性

为区分“模型/特征口径敏感”与“K-means 随机初始化不稳定”，对行为构成型 K-means 的 K=2、K=3 各用 10 个随机种子重复拟合（每次 `n_init=20`），并比较标签 ARI、轮廓系数和群体画像。

| K | 两两标签 ARI 均值 / 最小值 | 相对已保存候选标签 ARI 均值 / 最小值 | 轮廓系数均值（范围） | 各次拟合最小簇占比 |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.9986 / 0.9955 | 0.9991 / 0.9955 | 0.2561（0.2561–0.2561） | 最低 30.69% |
| 3 | 0.9996 / 0.9980 | 0.9998 / 0.9985 | 0.2092（0.2091–0.2092） | 最低 20.08% |

K=3 三个簇的用户数在重复拟合中的变化范围分别为 5,943–5,948、2,044–2,047、2,008–2,010；平均购买次数约为 17.28、7.63–7.65、0.92，主要画像保持一致。由此可见，当前 K-means 结果对随机初始化稳定；此前观察到的差异主要来自更换特征方案或聚类算法，而不是随机种子。

## 6. 当前方案建议

**建议把“行为构成型 K-means K=3”作为报告中的解释性主方案，并把 K=2 作为主要对照。** 这样能区分购买频次高、购买行为占比相对高以及浏览为主且购买参与较低的群体，直接回应行为差异问题。随机初始化复核显示 K=3 标签稳定，但跨特征方案、跨算法的标签一致性一般；内部指标仍偏向 K=2。因此应把 K=3 表述为更有解释力的方案，而不是指标上的唯一最优解。

如果课程评价更强调内部指标和标签稳定性，而不是细分画像，则可改用行为构成型 K-means K=2 作为主模型。当前没有外部真实用户标签，无法用分类准确率验证分群；最终报告应保留候选比较和上述限制。

## 7. 可复现输出

```bash
python src/models/01_compare_clustering.py
python src/models/02_feature_sensitivity.py
python src/models/03_export_recommended_segmentation.py
python src/models/04_cluster_seed_stability.py
```

主要结果文件：`reports/tables/cluster_metrics.csv`、`cluster_profiles.csv`、`cluster_assignments.csv`、`feature_sensitivity_metrics.csv`、`feature_sensitivity_profiles.csv`、`feature_sensitivity_assignments.csv`、`feature_sensitivity_agreement.csv`、`recommended_segment_assignments.csv`、`recommended_segment_profiles.csv` 和 `cluster_seed_stability_*.csv`；图表为 `reports/figures/cluster_metric_comparison.png`、`cluster_feature_set_sensitivity.png`、`behavior_mix_kmeans_k3_profile.png`。候选模型保存在 `models/cluster_candidates.joblib` 和 `models/feature_sensitivity_candidates.joblib`，建议方案模型保存在 `models/recommended_user_segmenter.joblib`。

## 8. 数据解释边界

原始日志覆盖 31 天，时间精度为小时；没有订单号、成交金额、会话 ID 或用户人口属性。复合键重复记录约占 49.31%，因小时级时间无法证明这些记录都是错误重复，ETL 阶段予以保留。因此，本文描述的是该日志观察窗内的行为记录和用户级特征，不把行为占比叫作真实订单转化率，也不据此估算销售额、长期用户价值或因果效应。
