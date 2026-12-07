# 淘宝移动端用户行为分群与画像分析

本项目为数据挖掘课程设计，题目为《基于淘宝移动端用户行为日志的用户分群与行为转化特征分析》。

## 数据来源与项目目标

数据集来自阿里巴巴移动推荐挑战赛，由阿里巴巴集团提供。原下载压缩包为 `tianchi_mobile_recommend_train_user.zip`（天池数据集页面记录日期 2018-04-02，压缩包约 108.99 MB）。[数据集](https://tianchi.aliyun.com/dataset/46) · [原赛题](https://tianchi.aliyun.com/competition/entrance/1/information)

项目分析淘宝移动端抽样用户在 31 天内的浏览、收藏、加购和购买行为，完成数据审计、用户特征构建、K-means 与高斯混合模型（GMM）比较，以及分群稳定性分析。Streamlit 看板展示宏观趋势、模型对比、用户画像和单用户分群。画像采用行为构成型 K-means 的 K=3 方案，K=2 作为对照。

## 快速打开看板

Windows 用户下载或克隆本仓库的 `main` 分支后，双击 [start-dashboard.cmd](start-dashboard.cmd)。脚本会检查 64 位 Python 3.12 和项目虚拟环境，补齐依赖，待看板就绪后打开默认浏览器。首次安装需要联网。如果没有 Python，脚本会尝试通过 WinGet 安装。电脑没有 WinGet 时，请先安装 64 位 Python 3.12。

看板使用仓库内已生成的统计表、用户特征和模型，只查看看板可以跳过原始 CSV 下载。使用 Git 下载时可在 PowerShell 执行：

```powershell
$env:GIT_LFS_SKIP_SMUDGE = '1'
try {
    git clone --branch main https://github.com/zhujunkui1-del/Data-Mining-Final-Project.git
    if ($LASTEXITCODE -ne 0) { throw '克隆失败' }
} finally {
    Remove-Item Env:GIT_LFS_SKIP_SMUDGE
}
Set-Location .\Data-Mining-Final-Project
.\start-dashboard.cmd
```

按 Ctrl+C 停止看板。功能与操作详见[看板操作手册](docs/user_manual.md)。


## 数据概况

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

## 从原始数据复现

完整环境配置、检查方法和源码见[大作业完整复现手册](大作业完整复现手册.md)。下面是 Windows PowerShell 的执行顺序。请在项目根目录运行，单步报错时先处理再继续。重新生成会覆盖同名输出，建议在独立副本复现。

```powershell
git lfs install
git lfs pull
py -3.12 -m venv .venv
$python = (Resolve-Path '.venv\Scripts\python.exe').Path
& $python -m pip install -r requirements.txt

& $python src/etl/01_audit_clean.py
& $python src/etl/02_build_macro_stats.py
& $python src/etl/03_build_user_features.py
& $python src/etl/04_plot_data_summaries.py

& $python src/models/01_compare_clustering.py
& $python src/models/02_feature_sensitivity.py
& $python src/models/03_export_recommended_segmentation.py
& $python src/models/04_cluster_seed_stability.py

& $python -m streamlit run src/dashboard/app.py
```

处理后数据写入 `data/processed/`，指标表和图写入 `reports/`，聚类模型写入 `models/`。本项目使用用户行为日志，原赛题的候选商品子集 `tianchi_mobile_recommend_train_item.csv` 无需下载。字段和统计口径见[数据契约](docs/data_contract.md)，模型选择依据见[建模结果](docs/modeling_results_draft.md)。


## 协作与规范

- 代码与跨平台协作约定见 [代码规范](docs/coding_standards.md)。
- 清洗结果与特征表接口见 [数据契约](docs/data_contract.md)。
- [课程论文整合稿（Word）](reports/数据挖掘大作业报告_整合稿.docx) · [PDF](reports/数据挖掘大作业报告_整合稿.pdf) · [工作交接摘要](docs/数据挖掘大作业工作交接摘要.md) · [清洗日志](数据集清洗日志.txt)。
- 仓库共享的原始 CSV 由 Git LFS 管理。其他本机原始数据、`.venv/`、缓存和 `dist/` 输出不提交。
- 建议分支：`feat/etl`、`feat/modeling`、`feat/dashboard`、`docs/report`。
