# 淘宝移动端用户行为分群与画像分析

本项目为数据挖掘课程设计，题目为《基于淘宝移动端用户行为日志的用户分群与行为转化特征分析》。

## 数据来源与项目目标

数据集来自阿里巴巴移动推荐挑战赛，由阿里巴巴集团提供。原下载压缩包为 `tianchi_mobile_recommend_train_user.zip`（天池数据集页面记录日期 2018-04-02，压缩包约 108.99 MB）。[数据集](https://tianchi.aliyun.com/dataset/46) · [原赛题](https://tianchi.aliyun.com/competition/entrance/1/information)

项目分析淘宝移动端用户 31 天内的浏览、收藏、加购和购买行为，完成日志清洗、用户特征构建、行为与转化特征分析、聚类模型比较，并通过本地 Streamlit 看板展示用户群体画像和运营建议。以 K-means 为主线，比较多种聚类方法；时间允许时，可用 Apriori 补充同一用户同一天的商品类别共现分析。由于数据没有订单号，类别共现不解释为同一订单的购物篮。

### 数据概况

数据覆盖 10,000 名用户，日期为 2014-11-18 至 2014-12-18，共 31 天，包含双十二周期。本地 CSV 文件约 532 MB，共 12,256,906 条记录，包含以下 6 个字段：

`user_id`、`item_id`、`behavior_type`、`user_geohash`、`item_category`、`time`。

行为编码为 1 浏览、2 收藏、3 加购、4 购买；时间精确到小时，地理位置字段可以为空。当前数据扫描统计的行为占比约为：浏览 94.24%、收藏 1.98%、加购 2.80%、购买 0.98%；`user_geohash` 约 68% 为空。分析应保留这些边界：时间不能区分同一小时内事件先后，数据也不包含商品金额或订单编号。

## 团队分工

| 角色 | 负责目录 | 主要工作 |
| :--- | :--- | :--- |
| 数据清洗 | `src/etl/`、`data/processed/` | 原始日志质量审计、宏观统计汇总、提取用户级特征宽表 |
| 建模与软件 | `src/models/`、`src/dashboard/`、`models/`、`reports/` | 聚类模型比较与评估、导出报告图表、开发 Streamlit 交互看板 |
| 文档与汇报 | `docs/` 及协作文档 | 撰写课程论文、整理答辩 PPT、核对分工与自评 |

## 目录说明

```text
Data-Mining-Final-Project/
├── data/
│   ├── raw/                 # 其他本地原始输入（忽略，不提交）
│   └── processed/           # 清洗与聚合后的轻表，总大小控制在 2 MB 以内
├── src/
│   ├── config.py            # 公共路径、时间口径、随机种子与字体配置
│   ├── etl/                 # 数据清洗、宏观统计与特征提取脚本
│   ├── models/              # 特征预处理、聚类评估与静态图表脚本
│   └── dashboard/           # Streamlit 可视化看板源码
├── models/                  # 标准化器与聚类模型
├── reports/
│   ├── figures/             # 论文和 PPT 用图
│   └── tables/              # 评估指标与分群统计表
├── docs/                    # 数据契约、代码规范、代码说明与操作手册
├── 淘宝应用上的用户行为数据/
│   └── tianchi_mobile_recommend_train_user.csv  # 获准共享的数据，使用 Git LFS
├── dist/                    # 软件打包与最终交付目录
├── 模板和要求/               # 课程模板与作业要求
├── 样例/                    # 往届参考样例
├── .gitattributes
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

项目共享数据位于 `淘宝应用上的用户行为数据/tianchi_mobile_recommend_train_user.csv`，由 Git LFS 跟踪。克隆后如未自动下载 LFS 对象，可运行 `git lfs install` 和 `git lfs pull`。其他本机数据可放入被忽略的 `data/raw/`，并通过 `RAW_USER_CSV` 指定。所有原始数据保持只读；处理时使用流式或分块读取，避免生成额外的大型中间明细文件。

## 环境搭建

项目需要 Python 3.10 及以上。建议在项目目录使用独立虚拟环境。

使用 `uv`：

```bash
uv venv .venv
uv pip install -r requirements.txt
```

使用 Python 自带 `venv`：

```bash
python -m venv .venv
```

Windows PowerShell 激活环境：

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 运行顺序

1. 确认 Git LFS 已下载 `淘宝应用上的用户行为数据/tianchi_mobile_recommend_train_user.csv`；如存放在其他位置，通过 `RAW_USER_CSV` 覆盖路径。
2. 按 [数据契约](docs/data_contract.md) 运行 `src/etl/` 中的脚本，生成清洗报告、用户特征表和宏观统计表。
3. 运行 `python src/models/01_compare_clustering.py` 比较 K-means 与 Gaussian Mixture 的候选分群，再运行 `python src/models/02_feature_sensitivity.py` 检查体量型与行为构成型特征的敏感性及候选标签一致性。
4. 当前建议方案为行为构成型 K-means K=3。运行 `python src/models/03_export_recommended_segmentation.py` 导出具名用户标签、群体画像和模型包；模型选择依据见 [建模结果初稿](docs/modeling_results_draft.md)。该方案仍需如实报告 K=2 指标更高、K=3 对特征/算法较敏感。
5. 运行 `python src/models/04_cluster_seed_stability.py`，用 10 个随机种子复核 K=2、K=3 的标签和画像稳定性，结果写入 `reports/tables/cluster_seed_stability_*.csv`。
6. 启动本地交互看板：

```bash
streamlit run src/dashboard/app.py
```

## 协作与规范

- 代码与跨平台协作约定见 [代码规范](docs/coding_standards.md)。
- 清洗结果与特征表接口见 [数据契约](docs/data_contract.md)。
- 课程论文整合稿见 `reports/数据挖掘大作业报告_整合稿.docx` 和同名 PDF；工作交接内容见 `docs/handoff_summary.md`，过程记录见 `数据集清洗日志.txt`。
- 原始数据、`.venv/`、缓存和 `dist/` 输出不提交到仓库。
- 建议分支：`feat/etl`、`feat/modeling`、`feat/dashboard`、`docs/report`。
