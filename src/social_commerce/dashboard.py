"""Present the data audit, feature comparison and held-out evaluation."""

import json

import altair as alt
import pandas as pd
import streamlit as st
from src.social_commerce.ui import chrome, heading, note, story_chart

from src.social_commerce.config import PROCESSED, RESULTS


DESIGNS = {
    "product": "仅商品",
    "product_social": "商品＋社交",
    "product_social_profile": "商品＋社交＋用户属性",
    "product_no_category": "仅商品（去类目）",
    "product_social_no_category": "商品＋社交（去类目）",
    "product_social_profile_no_category": "商品＋社交＋用户属性（去类目）",
    "product_follow_only": "商品＋是否关注作者",
    "product_interaction_counts": "商品＋点赞、评论、分享、收藏",
}
MODELS = {
    "prior_baseline": "先验基线",
    "product_logistic": "逻辑回归 · 商品",
    "product_social_logistic": "逻辑回归 · 商品＋社交",
    "full_logistic": "逻辑回归 · 全部特征组",
    "full_gradient_boosting": "梯度提升树 · 全部特征组",
}


def show_column_chart(data, label, value, series=None):
    """Keep columns vertical and category text horizontal."""
    chart = alt.Chart(data).mark_bar().encode(
        x=alt.X(f"{label}:N", sort=data[label].drop_duplicates().tolist(),
                axis=alt.Axis(title=None, labelAngle=0, labelLimit=0)),
        y=alt.Y(f"{value}:Q", title=value),
        tooltip=[label, value] if series is None else [label, series, value],
    )
    if series:
        chart = chart.encode(xOffset=f"{series}:N", color=f"{series}:N")
    st.altair_chart(chart.properties(height=350), use_container_width=True)


def main():
    chrome("社交电商购买研究", "#238779")
    audit_path = PROCESSED / "social_commerce_audit.json"
    folds_path = RESULTS / "feature_cv_folds.csv"
    metrics_path = RESULTS / "model_metrics.json"
    missing = [file.name for file in (audit_path, folds_path, metrics_path) if not file.is_file()]
    if missing:
        st.error("缺少分析结果文件：" + "、".join(missing) + "。请按 README 生成结果。")
        st.stop()

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    evaluation = json.loads(metrics_path.read_text(encoding="utf-8"))
    folds = pd.read_csv(folds_path)

    def page_overview():
        heading("先看样本从哪里来", "购买比例以表中样本为分母。检查商品编号与类目是否一致，再解释模型结果。", "样本与数据质量")
        positive = audit["label_counts"]["1"]
        c1, c2, c3 = st.columns(3)
        c1.metric("有效记录", f"{audit['clean_rows']:,}")
        c2.metric("购买样本", f"{positive:,}")
        c3.metric("购买样本占比", f"{positive / audit['clean_rows']:.2%}")
        st.subheader("购买标签分布")
        show_column_chart(pd.DataFrame({
            "购买标签": ["未购买", "购买"],
            "样本数": [audit["label_counts"]["0"], positive],
        }), "购买标签", "样本数")
        st.write(
            f"原始表共 {audit['raw_columns']} 列。"
            f"{audit['items_with_multiple_categories']:,} 个商品编号对应多个类目，"
            "清洗时保留各条记录的原类目。"
        )


    def page_features():
        heading("哪些社交信息带来了增益？", "切换对照组，比较同一批商品分组五折下的表现。方案使用相同的逻辑回归。", "拆解社交信号")
        st.subheader("相同逻辑回归下的五折对照")
        views = ["主要特征组", "去掉商品类目", "拆分社交特征"]
        view = st.radio("比较范围", views, horizontal=True)
        designs = {
            "主要特征组": ["product", "product_social", "product_social_profile"],
            "去掉商品类目": ["product_no_category", "product_social_no_category",
                           "product_social_profile_no_category"],
            "拆分社交特征": ["product", "product_interaction_counts",
                            "product_follow_only", "product_social"],
        }[view]
        measure = st.selectbox("评价指标", ["average_precision", "roc_auc"],
                               format_func={"average_precision": "平均精确率（AP）",
                                            "roc_auc": "ROC-AUC"}.get)
        chosen = folds.loc[folds["design"].isin(designs)].copy()
        chosen["方案"] = chosen["design"].map(DESIGNS)
        summary = chosen.groupby("方案")[measure].agg(["mean", "std"]).reindex(
            [DESIGNS[name] for name in designs]
        )
        show_column_chart(summary["mean"].rename("五折平均分").reset_index(), "方案", "五折平均分")
        st.dataframe(summary.rename(columns={"mean": "五折平均分", "std": "折间标准差"}).round(4))
        with st.expander("逐折数据"):
            st.dataframe(chosen.pivot(index="fold", columns="方案", values=measure).round(4))
        st.caption("每组共享同一商品分组划分。字段统计时点会影响实际预测用途。")
        category_path = RESULTS / "feature_cv_categories.csv"
        follow_path = RESULTS / "feature_follow_by_category.csv"
        if category_path.is_file() and follow_path.is_file():
            st.subheader("各商品类目的社交特征增益")
            category = pd.read_csv(category_path)
            selected = st.multiselect("筛选商品类目", category["category"].tolist(),
                                      default=category["category"].tolist())
            selected_rows = category[category["category"].isin(selected)]
            if not selected_rows.empty:
                comparison = selected_rows.rename(columns={
                    "category": "类目", "counts_gain": "仅四项互动",
                    "social_gain": "全部社交特征", "rows": "样本数",
                    "purchase_share": "购买样本占比",
                }).set_index("类目")
                bars = comparison[["仅四项互动", "全部社交特征"]].reset_index().melt(
                    id_vars="类目", var_name="特征组", value_name="AP 增益",
                )
                show_column_chart(bars, "类目", "AP 增益", series="特征组")
                st.dataframe(comparison[["样本数", "购买样本占比"]].round(4))
            st.caption("增益是相对仅商品模型的平均 AP 差值，在各折的同类目样本内比较。")
            with st.expander("同类目内，关注与未关注的购买样本占比"):
                follow = pd.read_csv(follow_path)
                follow = follow[follow["category"].isin(selected)].copy()
                follow["is_follow_author"] = follow["is_follow_author"].map({0: "未关注", 1: "关注"})
                follow["purchase_share"] *= 100
                st.dataframe(follow.rename(columns={
                    "category": "商品类目", "is_follow_author": "关注状态",
                    "rows": "样本数", "purchase_share": "购买样本占比（%）",
                }).round(2), hide_index=True)

    def page_model():
        heading("模型错在哪里？", "先看独立测试集相对基线的增益，再看 0.5 阈值下漏掉了多少购买样本。", "模型与误判")
        selected = evaluation["test_selected"]
        baseline = evaluation["test_prior_baseline"]
        st.subheader(f"独立测试集 · {MODELS.get(evaluation['selected_model'], evaluation['selected_model'])}")
        c1, c2, c3 = st.columns(3)
        c1.metric("测试 ROC-AUC", f"{selected['roc_auc']:.4f}")
        c2.metric("测试 AP", f"{selected['average_precision']:.4f}")
        c3.metric("测试先验基线 AP", f"{baseline['average_precision']:.4f}")
        st.write(f"测试样本 {evaluation['splits']['test']['rows']:,} 条，分类阈值 {evaluation['threshold']:.2f}。")
        st.dataframe(pd.DataFrame(
            selected["confusion_matrix"], index=["实际未购买", "实际购买"],
            columns=["预测未购买", "预测购买"],
        ))
        st.caption(
            f"该阈值下，精确率 {selected['precision_at_0_5']:.2%}，"
            f"召回率 {selected['recall_at_0_5']:.2%}，F1 {selected['f1_at_0_5']:.4f}。"
        )
        st.subheader("验证集候选模型")
        st.dataframe(pd.DataFrame([
            {"模型": MODELS.get(row["model"], row["model"]),
             "AP": round(row["average_precision"], 4), "ROC-AUC": round(row["roc_auc"], 4)}
            for row in evaluation["validation"]
        ]), hide_index=True)


    def home():
        means = folds.groupby("design")["average_precision"].mean()
        base = means["product"]
        social = means["product_social"]
        follow = means["product_follow_only"]
        heading("最有区分力的社交信号是关注关系",
                "比较同一种模型在不同输入下的结果，看看互动次数和关注关系分别贡献了多少。",
                "天池社交电商 · 实验总览")
        left, right = st.columns([1.65, 1])
        with left:
            st.subheader("同一五折验证下的平均 AP")
            keys = ["product", "product_interaction_counts", "product_follow_only", "product_social"]
            labels = ["仅商品", "加互动次数", "加关注关系", "加全部社交"]
            plot = pd.DataFrame({"特征方案": labels, "平均 AP": means.reindex(keys).to_numpy()}).dropna()
            story_chart(plot, "特征方案", "平均 AP", "#238779")
        with right:
            st.metric("全部社交相对商品", f"+{(social - base):.3f} AP")
            st.metric("只加关注关系", f"+{(follow - base):.3f} AP")
            note("关注字段在这份表上区分购买标签的能力较强。若要用于购买前预测，需要确认它在什么时候记录。")
        st.caption("AP 越高表示模型越能把购买样本排在前面。此图来自开发数据，独立测试结果见模型与误判页。")

    def page_explore():
        heading("哪些关系值得用于运营实验？",
                "先看同类样本如何不同，再决定要验证商品表达、关注关系还是购物流程。",
                "全字段探索")
        summary_path = RESULTS / "exploration_summary.json"
        if not summary_path.is_file():
            st.info("尚未生成全字段结果。按 README 运行探索脚本后刷新。")
            return
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        a, b, c = st.columns(3)
        a.metric("纳入样本", f"{summary['rows']:,}")
        b.metric("同类条件下关注差距", f"{summary['follow_weighted_gap'] * 100:.2f} 个百分点")
        c.metric("差距为正的可比较分层",
                 f"{summary['follow_positive_gap_strata']} / {summary['follow_comparable_strata']}")
        note("分层同时匹配商品类目、用户等级和价格区间；每层关注与未关注各至少 30 条，以较小组人数加权。结果是样本关联。")
        scenario_tab, band_tab, audit_tab = st.tabs(["业务组合", "逐字段比较", "冗余与质量"])
        with scenario_tab:
            pairs = pd.read_csv(RESULTS / "exploration_scenarios.csv")
            choice = st.selectbox("选择业务组合", pairs["scenario"].drop_duplicates().tolist())
            view = pairs.loc[pairs["scenario"].eq(choice)].copy()
            left_field, right_field = choice.split(" × ")
            view["组合"] = view["left"].astype(str) + " / " + view["right"].astype(str)
            view["购买样本占比"] = view["share"]
            chart = alt.Chart(view).mark_rect().encode(
                x=alt.X("left:N", title=left_field, axis=alt.Axis(labelAngle=0, labelLimit=0)),
                y=alt.Y("right:N", title=right_field, axis=alt.Axis(labelAngle=0, labelLimit=0)),
                color=alt.Color("share:Q", title="购买样本占比",
                                scale=alt.Scale(domain=[0, 1], scheme="tealblues"),
                                legend=alt.Legend(format=".0%")),
                tooltip=[alt.Tooltip("left:N", title=left_field), alt.Tooltip("right:N", title=right_field),
                         alt.Tooltip("n:Q", title="样本数"), alt.Tooltip("buyers:Q", title="购买数"),
                         alt.Tooltip("share:Q", title="购买样本占比", format=".2%")],
            )
            st.altair_chart(chart.properties(height=260), use_container_width=True)
            view["购买样本占比"] = view["share"].map(lambda x: f"{x:.2%}")
            st.dataframe(view[["left", "right", "n", "buyers", "购买样本占比"]].rename(
                columns={"left": left_field, "right": right_field, "n": "样本数", "buyers": "购买数"}
            ), hide_index=True)
            st.caption("编号字段未参与关系打分；热图以当前样本为分母，空白组合表示没有记录。")
        with band_tab:
            ranks = pd.read_csv(RESULTS / "exploration_feature_ranking.csv")
            bands = pd.read_csv(RESULTS / "exploration_feature_bands.csv")
            feature = st.selectbox("查看字段", ranks["field"].tolist(),
                                   index=ranks["field"].tolist().index("discount_rate"))
            view = bands.loc[bands["field"].eq(feature)].copy()
            view["购买样本占比"] = view["share"]
            story_chart(view.rename(columns={"band": "取值或区间"}), "取值或区间",
                        "购买样本占比", "#238779", percent=True)
            st.dataframe(view[["band", "n", "buyers", "share"]].rename(columns={
                "band": "取值或区间", "n": "样本数", "buyers": "购买数", "share": "购买样本占比",
            }), hide_index=True)
            st.caption("连续值按分位数分组。购买意向、用券等字段时点未确认，图中只描述关联。")
        with audit_tab:
            correlations = pd.read_csv(RESULTS / "exploration_correlations.csv")
            st.subheader("容易重复计算的信号")
            st.dataframe(correlations.head(20), hide_index=True)
            st.caption("Spearman 衡量排序关系。接近 ±1 时先核实字段公式，再考虑是否一起输入模型。")
            st.subheader("32 列审计")
            st.dataframe(pd.read_csv(RESULTS / "exploration_field_audit.csv"), hide_index=True)

        st.subheader("从结果到服务实验")
        left, middle, right = st.columns(3)
        with left:
            st.markdown("**内容推荐**")
            st.write("比较关注关系和互动次数。在用户已关注的作者内容里做小流量推荐实验，观察购买、负反馈和重复曝光。")
        with middle:
            st.markdown("**优惠可用性**")
            st.write("领券本身的差异较小。优先测试更清楚的用券条件与自动算价提示，同时观察成交、优惠成本和客诉。")
        with right:
            st.markdown("**购物支持**")
            st.write("按关注与加购状态区分服务场景。对已加购未购的客户，可测试补充到手价、配送和退换信息是否有帮助。")


    def page_decisions():
        heading("哪些信息和筛选规则真正有用？",
                "在同一批五折留出样本上比较特征和服务名额，再检查商品类目冲突。",
                "预测价值与稳健性")
        names = ["decision_features", "decision_feature_deltas", "decision_budget", "decision_categories"]
        paths = [RESULTS / f"{name}.csv" for name in names]
        if not all(path.is_file() for path in paths):
            st.info("缺少对照结果。请按 README 运行决策对照脚本。")
            return
        feature, deltas, budget, categories = [pd.read_csv(path) for path in paths]
        feature_tab, quota_tab, check_tab = st.tabs(["等级与年龄性别", "服务名额", "商品类目稳健性"])
        with feature_tab:
            base = float(feature.loc[feature["design"].eq("social"), "ap"].iloc[0])
            a, b = st.columns(2)
            a.metric("单加用户等级", f"{deltas['level_increment'].mean() * 100:+.2f} 个百分点")
            b.metric("单加年龄与性别", f"{deltas['demographics_increment'].mean() * 100:+.2f} 个百分点")
            labels = {"product": "仅商品", "social": "商品＋社交", "level": "再加等级",
                      "demographics": "再加年龄性别", "full": "加全部用户属性"}
            view = feature.set_index("design").reindex(labels).reset_index()
            view["方案"] = view["design"].map(labels)
            view["平均 AP"] = view["ap"]
            story_chart(view, "方案", "平均 AP", "#238779")
            st.caption(f"两项增量都以商品＋社交方案为基准（AP {base:.4f}）。"
                       "相同逻辑回归、相同五折。")
            with st.expander("查看逐折差值"):
                st.dataframe(deltas.round(5), hide_index=True)
        with quota_tab:
            fraction = st.radio("每折优先筛选比例", [.05, .10, .20],
                                format_func=lambda value: f"前 {value:.0%}", horizontal=True)
            view = budget.loc[budget["fraction"].eq(fraction)].copy()
            view["排序方法"] = view["method"].map({
                "model": "梯度提升排序", "follow": "关注优先", "random": "随机选择",
            })
            view["入选购买比例"] = view["precision"]
            story_chart(view, "排序方法", "入选购买比例", "#238779", percent=True)
            table = view[["排序方法", "budget", "hits", "precision", "recall"]].copy()
            for name in ("precision", "recall"):
                table[name] = table[name].map(lambda value: f"{value:.2%}")
            st.dataframe(table.rename(columns={"budget": "入选样本数", "hits": "命中购买样本（期望）",
                                               "precision": "入选购买比例", "recall": "覆盖全部购买样本"}),
                         hide_index=True)
            note("关注规则先选关注用户；规则同分及随机基线按随机打破同分的精确期望计算。"
                 "命中表示选中已有购买标签，无法据此估计触达带来的新增购买。")
        with check_tab:
            groups = {"all": "全量评估", "consistent_repeat": "只评估类目一致的重复商品",
                      "consistent_refit": "在一致的重复商品内训练与评估"}
            cohort = st.selectbox("比较样本口径", list(groups), format_func=groups.get)
            view = categories.loc[categories["cohort"].eq(cohort)].copy()
            view["方案"] = view["design"].map({"full": "使用商品类目", "no_category": "移除商品类目"})
            view["平均 AP"] = view["ap"]
            story_chart(view, "方案", "平均 AP", "#238779")
            st.dataframe(view[["方案", "rows", "positive_share", "ap", "auc", "folds"]].rename(
                columns={"rows": "样本数", "positive_share": "正例比例", "ap": "平均 AP",
                         "auc": "平均 ROC-AUC", "folds": "折数"}).round(5), hide_index=True)
            st.caption("全量评估与只评估子集使用同批模型。第三项仅用类目一致的重复商品重训。"
                       "跨样本口径的绝对分数会受样本构成影响，重点看各口径内去掉类目前后的差值。")


    page = st.navigation([
        st.Page(home, title="研究发现", default=True),
        st.Page(page_overview, title="样本与数据质量", url_path="sample"),
        st.Page(page_features, title="拆解社交信号", url_path="signals"),
        st.Page(page_explore, title="业务关联与服务场景", url_path="explore"),
        st.Page(page_decisions, title="预测价值与稳健性", url_path="decisions"),
        st.Page(page_model, title="模型与误判", url_path="evaluation"),
    ], position="sidebar")
    with st.sidebar:
        st.divider()
        st.caption("天池社交电商 · 购买标签分析")
    page.run()



if __name__ == "__main__":
    main()
