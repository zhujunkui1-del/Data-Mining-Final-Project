"""Describe feature relationships and customer scenarios without fitting a predictor."""

import json

import numpy as np
import pandas as pd

from .config import RAW, RESULTS


JOINT = {
    "关注 × 加购": ("is_follow_author", "add2cart"),
    "领券 × 用券": ("coupon_received", "coupon_used"),
    "商品价格 × 折扣率": ("price", "discount_rate"),
    "用户等级 × 关注": ("user_level", "is_follow_author"),
    "近7天浏览 × 加购": ("pv_count", "add2cart"),
    "商品类目 × 视频": ("category", "has_video"),
    "年龄段 × 用户等级": ("age", "user_level"),
}
BINARY = ["gender", "has_video", "is_follow_author", "add2cart", "coupon_received", "coupon_used"]
RANGES = {"age": (18, 65), "user_level": (1, 7), "discount_rate": (0, 1), "title_emo_score": (0, 1)}


def bucket(series):
    if pd.api.types.is_numeric_dtype(series) and series.nunique() > 8:
        return pd.qcut(series, q=5, duplicates="drop").astype("string").fillna("缺失")
    return series.astype("string").fillna("缺失")


def rates(frame, groups):
    result = frame.groupby(groups, sort=True, observed=True)["label"].agg(n="size", buyers="sum").reset_index()
    result["share"] = result["buyers"] / result["n"]
    return result


def main():
    raw = pd.read_csv(RAW, encoding="utf-8-sig")
    frame = raw.loc[raw["label"].isin([0, 1])].copy()
    if frame.empty:
        raise ValueError("No records with binary purchase labels.")
    raw_audit = []
    for name in raw:
        column = raw[name]
        invalid = 0
        if name in RANGES:
            a, b = RANGES[name]
            invalid = int((column.notna() & ~column.between(a, b)).sum())
        elif name in [*BINARY, "label"]:
            invalid = int((column.notna() & ~column.isin([0, 1])).sum())
        raw_audit.append({"field": name, "missing": int(column.isna().sum()),
                          "unique": int(column.nunique()), "outside_documented_range": invalid})

    groups = pd.DataFrame({
        name: bucket(frame[name]) for name in frame if name not in {"label", "user_id", "item_id"}
    })
    groups["age"] = pd.cut(frame["age"], [17, 24, 34, 44, 54, 65],
                          labels=["18–24", "25–34", "35–44", "45–54", "55–65"]).astype("string").fillna("范围外或缺失")
    groups["label"] = frame["label"]
    details = []
    for name in groups.columns.drop("label"):
        result = rates(groups, [name]).rename(columns={name: "band"})
        details.append(result.assign(field=name))
    one = pd.concat(details, ignore_index=True)
    supported = one.loc[one["n"].ge(200)]
    ranking = supported.groupby("field")["share"].agg(["min", "max"])
    ranking["gap"] = ranking["max"] - ranking["min"]

    cross = []
    for name, (a, b) in JOINT.items():
        result = rates(groups, [a, b]).rename(columns={a: "left", b: "right"})
        cross.append(result.assign(scenario=name))

    # Compare within like-for-like observed strata, weighted by their shared sample sizes.
    strata = groups[["category", "user_level", "price", "label"]].copy()
    strata["followed"] = frame["is_follow_author"]
    cells = rates(strata, ["category", "user_level", "price", "followed"])
    sizes = cells.pivot(index=["category", "user_level", "price"], columns="followed", values="n")
    outcomes = cells.pivot(index=sizes.index.names, columns="followed", values="share")
    eligible = sizes[0].ge(30) & sizes[1].ge(30)
    bins = sizes.loc[eligible]
    weights = bins.min(axis=1)
    gaps = (outcomes[1] - outcomes[0]).loc[eligible]

    numeric = frame.drop(columns=["user_id", "item_id"]).select_dtypes("number")
    corr = numeric.corr(method="spearman")
    pairs = [
        {"left": a, "right": b, "spearman": float(corr.loc[a, b])}
        for i, a in enumerate(corr) for b in corr.columns[i + 1:]
        if pd.notna(corr.loc[a, b])
    ]
    correlations = pd.DataFrame(pairs)
    correlations = correlations.reindex(correlations["spearman"].abs().sort_values(ascending=False).index)
    report = {
        "rows": len(frame), "columns": len(raw.columns), "sample_purchase_share": float(frame["label"].mean()),
        "follow_comparable_strata": len(gaps),
        "follow_positive_gap_strata": int(gaps.gt(0).sum()),
        "follow_weighted_gap": float(np.average(gaps, weights=weights)) if len(gaps) else None,
        "coupon_used_without_receipt": int((frame["coupon_used"].eq(1) & frame["coupon_received"].eq(0)).sum()),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "exploration_field_audit": pd.DataFrame(raw_audit),
        "exploration_feature_bands": one,
        "exploration_feature_ranking": ranking.sort_values("gap", ascending=False).reset_index(),
        "exploration_scenarios": pd.concat(cross, ignore_index=True),
        "exploration_correlations": correlations,
    }.items():
        table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.6f")
    (RESULTS / "exploration_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)
    print(ranking.sort_values("gap", ascending=False).head(12).round(4))
    print(correlations.head(12).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
