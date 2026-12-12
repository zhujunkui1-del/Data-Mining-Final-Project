# 基于社交互动与商品特征的购买转化预测

本项目使用 2025 年发布的天池「社交电商数据集」，分析商品、互动和用户属性能否区分样本的购买标签。

## 打开看板

Windows 下双击 [start-dashboard.cmd](start-dashboard.cmd)。首次配置独立 Python 环境需要联网。仓库已提供汇总结果，仅演示看板无需另取原始 CSV。按启动窗口中的 Ctrl+C 停止。

## 数据与复现

从[天池数据页](https://tianchi.aliyun.com/dataset/215680)取得 CSV，放到项目根目录的 `社交电商数据集/社交电商数据集.csv`。在 PowerShell 依次执行：

```powershell
py -3.12 -m venv .venv-social
$python = (Resolve-Path '.venv-social/Scripts/python.exe').Path
& $python -m pip install -r requirements.txt
& $python -m src.social_commerce.clean
& $python -m src.social_commerce.train
& $python -m src.social_commerce.feature_stability
& $python -m src.social_commerce.explore
& $python -m src.social_commerce.decision_study
& $python -m streamlit run src/social_commerce/dashboard.py
```

## 代码说明

运行顺序为清洗 → 模型训练 → 特征对照 → 全字段探索 → 稳健性与名额实验 → 看板。具体命令见上方「数据与复现」。源码默认从项目根目录解析路径。

| 文件 | 输入与职责 | 输出 |
|---|---|---|
| [config.py](src/social_commerce/config.py) | 集中定义数据路径、随机种子和特征字段。供其他模块导入。 | 公共配置 |
| [clean.py](src/social_commerce/clean.py) | 读取原始 CSV，校验标签、缺失和重复记录，统计商品编号跨类目情况。 | `data/processed/social_commerce_clean.csv` 和 `social_commerce_audit.json` |
| [train.py](src/social_commerce/train.py) | 使用清洗表，按商品编号切分，比较候选模型并评估入选模型。 | `model_metrics.json`、`validation_comparison.csv` 和模型包 |
| [feature_stability.py](src/social_commerce/feature_stability.py) | 在开发数据上做商品分组五折对照，拆解关注关系与互动次数。 | `feature_cv_*.csv`、`feature_follow_by_category.csv` |
| [explore.py](src/social_commerce/explore.py) | 读取原始 CSV，生成逐字段统计、业务组合与 Spearman 相关结果。 | `exploration_*` |
| [decision_study.py](src/social_commerce/decision_study.py) | 使用清洗表比较用户属性、固定名额排序和类目冲突口径。 | `decision_*.csv` |
| [dashboard.py](src/social_commerce/dashboard.py)、[ui.py](src/social_commerce/ui.py) | 加载审计和实验汇总，渲染看板。 | 本地网页 |
| [start-dashboard.cmd](start-dashboard.cmd)、[start-dashboard.ps1](start-dashboard.ps1) | 检查 Python 环境和必要结果，启动 Streamlit。 | 浏览器中的看板 |

除清洗产物外，表中的实验结果默认位于 `reports/social_commerce/`。

## 系统操作说明

1. 将项目完整解压，保留原目录结构。Windows 上双击 `start-dashboard.cmd`。首次配置环境需要联网。
2. 浏览器打开后，从左侧选择页面。图表可悬停查看数值。切换指标或分组后，页面会用已有结果更新。
3. 演示结束后，在启动窗口按 Ctrl+C 停止服务。

| 看板页面 | 如何操作和阅读 |
|---|---|
| 研究发现 | 先看仅商品、加互动次数、加关注关系和加全部社交字段的 AP 对比。 |
| 样本与数据质量 | 查看购买标签分布、样本量及商品类目冲突。购买占比的分母是本数据集样本。 |
| 拆解社交信号 | 切换主要特征组、去类目或拆分社交特征，再选择 AP 或 ROC-AUC。向下可按类目筛选。 |
| 业务关联与服务场景 | 切换业务组合或单个字段。读图时同时看购买占比和样本数。 |
| 预测价值与稳健性 | 在三个页签中查看用户属性对照、前 5%／10%／20% 名额模拟和商品类目冲突对照。名额命中衡量样本排序。 |
| 模型与误判 | 查看独立测试集 AP、ROC-AUC，以及 0.5 阈值下的混淆矩阵。 |

**常见问题**

- 双击后未打开浏览器时，查看启动窗口有无报错。若已显示本地网址，可手动在浏览器打开。
- 缺少分析结果时，将原始 CSV 放在「数据与复现」指定的位置，再启动或按顺序执行复现命令。
- 若只有「业务关联与服务场景」或「预测价值与稳健性」提示缺少结果，分别运行 `src.social_commerce.explore` 或 `src.social_commerce.decision_study`，然后刷新页面。完整命令见「数据与复现」。

## 主要结果

- 清洗后共 100,000 条样本，其中 44,983 条购买。22,641 个商品编号跨类目，分析报告保留这一质量限制。
- 商品分组五折对照中，商品特征的平均 AP 为 0.4797，加入社交特征为 0.5304。用户属性的额外增益主要来自用户等级。
- 梯度提升树在原独立测试集的 ROC-AUC 为 0.6170，AP 为 0.5637。开发集固定名额实验用于评估排序命中，无法估计实际触达的新增购买量。
- 原始字段没有事件日期。购买占比、关注差异和用券关联描述本数据样本。解释实际预测和运营用途时，需要确认字段在决策时已经可用。

## 文件入口

- [源代码](src/social_commerce/)
- [数据审计](data/processed/social_commerce_audit.json)
- [汇总图表数据](reports/social_commerce/)
- [操作日志](社交电商操作日志.txt)
- [答辩 PPT 修改稿](<社交电商购买转化预测 · 小组汇报修改稿.pptx>)

新增项目的原始及逐行清洗 CSV、模型二进制、虚拟环境和缓存保留在本地。旧淘宝 CSV 继续由 Git LFS 管理。若仅查看看板，可以跳过 Git LFS 大文件下载。
