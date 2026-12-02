# 淘宝移动端用户行为分群与画像分析

本项目为数据挖掘课程设计，选用阿里云天池的**阿里移动推荐算法数据集**。数据覆盖 10,000 名淘宝移动端用户从 `2014-11-18` 到 `2014-12-18` 共 31 天的 1,225 万条行为记录，包含双十二大促周期。

项目整体围绕用户行为数据展开，依次完成数据清洗、特征构建、多算法聚类对比，并最终通过本地网页看板呈现各用户群体的特征画像与运营建议。

## 团队分工

| 角色 | 负责目录 | 主要工作 |
| :--- | :--- | :--- |
| 数据清洗 | `src/etl/`、`data/processed/` | 原始日志质量审计、宏观统计汇总、提取用户级特征宽表 |
| 建模与软件 | `src/models/`、`src/dashboard/`、`models/`、`reports/` | 聚类模型对比与评估、导出报告图表、开发 Streamlit 交互看板 |
| 文档与汇报 | `docs/` 及协作文档 | 撰写课程论文、整理答辩 PPT、核对分工与自评 |

## 目录说明

```text
Data-Mining-Final-Project/
├── data/
│   ├── raw/                 # 原始 CSV 与压缩包，已加入 .gitignore，不提交至仓库
│   └── processed/           # 清洗与聚合后的轻表，总大小控制在 2MB 以内
├── src/
│   ├── config.py            # 公共路径、时间口径、随机种子与字体配置
│   ├── etl/                 # 数据清洗、宏观统计与特征提取脚本
│   ├── models/              # 特征预处理、聚类对比评估与静态出图脚本
│   └── dashboard/           # Streamlit 可视化看板源码
├── models/                  # 保存训练好的标准化器与聚类模型
├── reports/
│   ├── figures/             # 高清静态图，供论文和 PPT 直接插入
│   └── tables/              # 评估指标与分群统计表，供报告引用
├── docs/                    # 接口规范、代码规范、代码说明文档与操作手册
├── dist/                    # 软件打包与最终交付目录，不提交至仓库
├── 模板和要求/               # 课程模板与作业要求
├── 样例/                    # 往届参考样例
├── .gitattributes
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 环境搭建

建议使用独立虚拟环境安装依赖，避免影响系统自带的 Python 环境。

使用 `uv`：

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

使用 Python 自带 `venv`：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows 下激活虚拟环境请改用 `.venv\Scripts\activate`。

## 运行顺序

1. 将解压后的 `tianchi_mobile_recommend_train_user.csv` 放入 `data/raw/`。
2. 按 [docs/data_contract.md](docs/data_contract.md) 的约定运行 `src/etl/` 中的清洗脚本，在 `data/processed/` 下生成特征宽表与宏观统计表。
3. 运行 `src/models/` 中的建模脚本，保存模型至 `models/`，同时将图表和统计表导出至 `reports/`。
4. 启动本地交互看板：

```bash
streamlit run src/dashboard/app.py
```

## 协作与规范

- 代码与跨平台协作约定见 [docs/coding_standards.md](docs/coding_standards.md)
- 数据清洗与特征表接口见 [docs/data_contract.md](docs/data_contract.md)

分支命名建议：

- `main`：主分支，保持随时可运行
- `feat/etl`：数据清洗与特征提取
- `feat/modeling`：聚类建模与图表导出
- `feat/dashboard`：可视化看板开发
- `docs/report`：文档整理与归档
