from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "社交电商数据集" / "社交电商数据集.csv"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "reports" / "social_commerce"
SEED = 42

PRODUCT = ["price", "discount_rate", "title_length", "title_emo_score", "img_count", "has_video"]
SOCIAL = ["like_num", "comment_num", "share_num", "collect_num", "is_follow_author"]
PROFILE = ["age", "gender", "user_level"]
GROUP = "item_id"
TARGET = "label"
FEATURES = PRODUCT + SOCIAL + PROFILE + ["category"]
# Keep downstream and undocumented derived signals outside the model inputs.
EXCLUDED = [
    "add2cart", "coupon_received", "coupon_used", "purchase_intent", "interaction_rate",
    "social_influence", "freshness_score", "last_click_gap", "pv_count", "purchase_freq",
    "total_spend", "register_days", "follow_num", "fans_num",
]
