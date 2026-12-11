# 基于社交互动与商品特征的购买转化预测

本项目使用 2025 年发布的天池「社交电商数据集」，分析商品、互动和用户属性能否区分样本的购买标签。原淘宝移动端行为分群课题保存在[已废弃](已废弃/README.md)。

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
