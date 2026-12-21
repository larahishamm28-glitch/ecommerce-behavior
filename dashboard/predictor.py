"""
Purchase-prediction helper shared by notebook 04 (export) and the Streamlit dashboard (scoring).

* export_random_forest(): run in the notebook. Converts the Spark MLlib Random Forest into plain arrays (JSON).
* PurchaseModel: used by the dashboard. Scores new sessions with numpy only (no Spark / Java needed).
* events_to_sessions(): turns NEW raw events (same columns as the Kaggle file) into session features,
  using exactly the same rules as notebooks 02 and 04.
"""
import json

import numpy as np
import pandas as pd

FEATURES = ["n_views", "n_products", "n_categories", "n_brands", "avg_price",
            "max_price", "min_price", "duration_sec", "hour", "is_weekend", "views_per_product"]


# ----------------------------------------------------------------------------- export (notebook)
def _flatten(node, feat, thr, left, right, p):
    """Depth-first flattening of a Spark tree node into parallel lists. Returns the node's index."""
    i = len(feat)
    feat.append(-1); thr.append(0.0); left.append(-1); right.append(-1); p.append(0.0)
    if node.getClass().getSimpleName() == "InternalNode":
        split = node.split()
        feat[i] = int(split.featureIndex())
        thr[i] = float(split.threshold())
        left[i] = _flatten(node.leftChild(), feat, thr, left, right, p)
        right[i] = _flatten(node.rightChild(), feat, thr, left, right, p)
    else:
        stats = [float(s) for s in node.impurityStats().stats()]
        total = sum(stats)
        p[i] = stats[1] / total if total > 0 else 0.0
    return i


def export_random_forest(rf_model, feature_names, w_pos, base_rate, path, ranges=None, metrics=None, scale=1.0):
    """Save a trained pyspark RandomForestClassificationModel as JSON."""
    trees = []
    for t in rf_model.trees:
        feat, thr, left, right, p = [], [], [], [], []
        _flatten(t._call_java("rootNode"), feat, thr, left, right, p)
        trees.append({"feat": feat, "thr": thr, "left": left, "right": right, "p": p})
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"features": list(feature_names), "w_pos": float(w_pos), "base_rate": float(base_rate),
                   "scale": float(scale), "ranges": ranges or {}, "metrics": metrics or {}, "trees": trees}, f)
    return len(trees)


# ----------------------------------------------------------------------------- scoring (dashboard)
class PurchaseModel:
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        self.features = d["features"]
        self.w_pos = d["w_pos"]
        self.base_rate = d["base_rate"]
        self.scale = d.get("scale", 1.0)
        self.ranges = d.get("ranges", {})
        self.metrics = d.get("metrics", {})
        self.trees = [{"feat": np.array(t["feat"], dtype=np.int64), "thr": np.array(t["thr"]),
                       "left": np.array(t["left"], dtype=np.int64), "right": np.array(t["right"], dtype=np.int64),
                       "p": np.array(t["p"])} for t in d["trees"]]

    @staticmethod
    def _tree_predict(t, X):
        n = X.shape[0]
        rows = np.arange(n)
        idx = np.zeros(n, dtype=np.int64)
        for _ in range(128):
            f = t["feat"][idx]
            leaf = f < 0
            if leaf.all():
                break
            fx = X[rows, np.where(leaf, 0, f)]
            nxt = np.where(fx <= t["thr"][idx], t["left"][idx], t["right"][idx])
            idx = np.where(leaf, idx, nxt)
        return t["p"][idx]

    def predict_weighted(self, df):
        """Probability exactly as Spark's `probability` column (inflated by the class weights)."""
        X = df[self.features].to_numpy(dtype=float)
        return np.mean([self._tree_predict(t, X) for t in self.trees], axis=0)

    def predict_proba(self, df):
        """Calibrated probability: removes the positive-class weight used in training, then rescales so the
        average prediction on held-out sessions equals the real purchase rate."""
        pw = self.predict_weighted(df)
        return np.clip(pw / (pw + self.w_pos * (1.0 - pw)) * self.scale, 0.0, 1.0)


# ----------------------------------------------------------------------------- new raw events -> sessions
def events_to_sessions(ev):
    """Same rules as notebooks 02/04: valid prices, no duplicates, views before the first purchase only."""
    need = ["event_time", "event_type", "product_id", "price", "user_session"]
    miss = [c for c in need if c not in ev.columns]
    if miss:
        raise ValueError(f"Missing columns: {', '.join(miss)}")
    d = ev.copy()
    d["event_time"] = pd.to_datetime(d["event_time"].astype(str).str.replace(r" UTC$", "", regex=True), errors="coerce")
    d["price"] = pd.to_numeric(d["price"], errors="coerce")
    d = d.dropna(subset=["event_time", "price", "user_session"])
    d = d[d["price"] > 0].drop_duplicates()
    for c in ("category_code", "brand"):
        if c not in d.columns:
            d[c] = np.nan
        d[c] = d[c].astype("object").where(d[c].notna() & (d[c].astype(str).str.strip() != ""), "unknown")
    d["main_category"] = d["category_code"].astype(str).str.split(".").str[0]
    d["hour"] = d["event_time"].dt.hour
    d["is_weekend"] = (d["event_time"].dt.weekday >= 5).astype(int)

    first_purchase = (d[d["event_type"] == "purchase"].groupby("user_session")["event_time"].min()
                      .rename("purchase_time"))
    v = d[d["event_type"] == "view"].merge(first_purchase, on="user_session", how="left")
    v = v[v["purchase_time"].isna() | (v["event_time"] < v["purchase_time"])]
    if v.empty:
        return pd.DataFrame(columns=["user_session"] + FEATURES + ["purchased"])

    s = v.groupby("user_session").agg(
        n_views=("event_type", "size"), n_products=("product_id", "nunique"),
        n_categories=("main_category", "nunique"), n_brands=("brand", "nunique"),
        avg_price=("price", "mean"), max_price=("price", "max"), min_price=("price", "min"),
        t_min=("event_time", "min"), t_max=("event_time", "max"),
        hour=("hour", "min"), is_weekend=("is_weekend", "max")).reset_index()
    s["duration_sec"] = (s["t_max"] - s["t_min"]).dt.total_seconds()
    s["views_per_product"] = s["n_views"] / s["n_products"]
    s["purchased"] = s["user_session"].isin(first_purchase.index).astype(int)
    return s[["user_session"] + FEATURES + ["purchased"]]


def prepare_sessions(df):
    """Accepts NEW raw events or ready session features. Returns (sessions, kind)."""
    cols = set(df.columns)
    if {"event_type", "user_session"} <= cols:
        return events_to_sessions(df), "raw events"
    base = [c for c in FEATURES if c != "views_per_product"]
    miss = [c for c in base if c not in cols]
    if miss:
        raise ValueError("Missing columns: " + ", ".join(miss))
    s = df.copy()
    if "views_per_product" not in s.columns:
        s["views_per_product"] = s["n_views"] / s["n_products"].clip(lower=1)
    s = s.dropna(subset=FEATURES)
    if "user_session" not in s.columns:
        s.insert(0, "user_session", range(1, len(s) + 1))
    return s, "session features"


def auc_score(y, p):
    """ROC-AUC by the rank (Mann-Whitney) formula; None if only one class is present."""
    y = np.asarray(y); p = np.asarray(p)
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return None
    ranks = pd.Series(p).rank().to_numpy()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
