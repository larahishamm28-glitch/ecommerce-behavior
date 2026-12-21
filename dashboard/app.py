"""
Interactive dashboard: Understanding Customer Shopping Behavior (Product Views -> Purchases)

Heavy processing (cleaning, aggregation, ML) is done with PySpark in the notebooks.
Spark also pre-aggregates a compact "data cube" (date x hour x category x price range) so that
EVERY sidebar filter recomputes the KPIs and charts here. Run:  streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="E-commerce Shopping Behavior", page_icon="🛍️", layout="wide")

# ------------------------------------------------------------------ data loading
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from forecast import daily_sales, forecast, validation_error  # noqa: E402
from predictor import FEATURES, PurchaseModel, auc_score, prepare_sessions  # noqa: E402
CANDIDATES = [BASE.parent / "data" / "results", BASE / "results"]
RESULTS = next((p for p in CANDIDATES if p.exists()), CANDIDATES[0])

FILES = ["cube_main", "cube_brand", "session_funnel", "products", "ml_metrics",
         "feature_importance", "kmeans_silhouette", "segment_profile", "user_segments_sample"]
missing = [f"{f}.csv" for f in FILES if not (RESULTS / f"{f}.csv").exists()]
if missing:
    st.error(f"Missing result files in `{RESULTS}`: {', '.join(missing)}. "
             "Run notebooks 03 (including the 'dashboard data cube' section) and 04 first (see README).")
    st.stop()


@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"{name}.csv")


cube, bcube = load("cube_main"), load("cube_brand")
sfunnel, prod = load("session_funnel"), load("products")
metrics, imp, sil = load("ml_metrics"), load("feature_importance"), load("kmeans_silhouette")
prof, seg = load("segment_profile"), load("user_segments_sample")
cube["date"] = pd.to_datetime(cube["date"])


@st.cache_resource
def _load_model(path: str, mtime: float):
    return PurchaseModel(path)


def get_model():
    """Return the exported model, or None. A missing file is never cached, so the model appears as soon as it exists."""
    p = RESULTS / "purchase_model.json"
    return _load_model(str(p), p.stat().st_mtime) if p.exists() else None


PRICE_ORDER = ["1) <50", "2) 50-100", "3) 100-200", "4) 200-500", "5) 500-1000", "6) 1000+"]
prod["price_range"] = pd.cut(prod["avg_price"], [0, 50, 100, 200, 500, 1000, float("inf")],
                             labels=PRICE_ORDER, right=False).astype(str)
SEG_NAMES = {0: "Casual Browsers", 1: "Loyal High-Value Customers",
             2: "Engaged Window Shoppers", 3: "Occasional Buyers"}
for d in (prof, seg):
    d["segment_name"] = d["segment"].map(SEG_NAMES).fillna(d["segment"].astype(str))
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def add_conv(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["conversion_pct"] = np.where(d["views"] > 0, d["purchases"] / d["views"] * 100, 0).round(2)
    return d


SUM = ["views", "carts", "purchases", "revenue"]

# ------------------------------------------------------------------ sidebar filters (GLOBAL)
st.sidebar.header("🔎 Filters")
st.sidebar.caption("These filters recompute the KPIs and all charts (except the ML tabs, which are fixed models).")

dmin, dmax = cube["date"].min().date(), cube["date"].max().date()
dr = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
if isinstance(dr, (tuple, list)):
    d0, d1 = (dr[0], dr[1]) if len(dr) == 2 else (dr[0], dmax)
else:
    d0, d1 = dr, dmax

all_cats = sorted(cube["main_category"].dropna().unique())
sel_cats = st.sidebar.multiselect("Product categories", all_cats, default=all_cats)
sel_prices = st.sidebar.multiselect("Price ranges", PRICE_ORDER, default=PRICE_ORDER)
hr = st.sidebar.slider("Hour of day (UTC)", 0, 23, (0, 23))
st.sidebar.caption("Dataset: REES46 eCommerce behavior data (Kaggle), October 2019, 20% user sample.")

# ------------------------------------------------------------------ apply filters
c = cube[(cube["date"].dt.date >= d0) & (cube["date"].dt.date <= d1)
         & (cube["main_category"].isin(sel_cats)) & (cube["price_range"].isin(sel_prices))
         & (cube["hour"].between(hr[0], hr[1]))]

# ------------------------------------------------------------------ header
st.title("🛍️ Understanding Customer Shopping Behavior")
st.markdown("**From product views to purchases:** analysis of ~8.4M e-commerce events processed with PySpark: "
            "conversion funnel, categories and brands, time and price patterns, purchase prediction and customer segments.")

if c.empty:
    st.warning("No data matches the current filters. Widen the date range, categories, price ranges or hours.")
    st.stop()

views, carts, purchases = int(c["views"].sum()), int(c["carts"].sum()), int(c["purchases"].sum())
revenue = float(c["revenue"].sum())
conv = purchases / views * 100 if views else 0
aov = revenue / purchases if purchases else 0
share = views / cube["views"].sum() * 100

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Product views", f"{views:,}")
k2.metric("Purchases", f"{purchases:,}")
k3.metric("Revenue", f"{revenue:,.0f}")
k4.metric("Conversion rate", f"{conv:.2f}%")
k5.metric("Avg. order value", f"{aov:,.2f}")
st.caption(f"Filtered view: {share:.1f}% of all product views | {d0} to {d1} | hours {hr[0]}-{hr[1]} | "
           f"{len(sel_cats)} categories | {len(sel_prices)} price ranges.")

tabs = st.tabs(["📈 Overview", "🏷️ Categories & Brands", "⏰ Time & Price",
                "📦 Products", "🤖 ML Models", "🔮 Predict Purchase", "👥 Customer Segments", "💡 Key Findings", "📊 Sales Forecast"])

# ------------------------------------------------------------------ 1. overview
with tabs[0]:
    c1, c2 = st.columns([3, 2])
    with c1:
        m = st.selectbox("Daily trend metric", ["views", "purchases", "revenue"], key="trend_m")
        t = c.groupby("date", as_index=False)[SUM].sum()
        st.plotly_chart(px.line(t, x="date", y=m, markers=True, title=f"Daily {m}"), width="stretch")
    with c2:
        fig = go.Figure(go.Funnel(y=["Views", "Added to cart", "Purchases"], x=[views, carts, purchases],
                                  textinfo="value+percent initial"))
        fig.update_layout(title="Event funnel (filtered)")
        st.plotly_chart(fig, width="stretch")
        st.caption("Event counts. Many purchases are logged without a cart event, so the funnel is not strictly nested.")
    with st.expander("Whole-month session funnel (distinct sessions, not affected by filters)"):
        order = {"viewed": "Viewed", "viewed_and_carted": "Viewed + added to cart",
                 "viewed_carted_purchased": "Viewed + cart + purchased"}
        f = sfunnel[sfunnel["stage"].isin(order)].set_index("stage").loc[list(order)].reset_index()
        fig = go.Figure(go.Funnel(y=[order[s] for s in f["stage"]], x=f["sessions"], textinfo="value+percent initial"))
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ 2. categories & brands
with tabs[1]:
    st.subheader("Categories")
    cf = add_conv(c.groupby("main_category", as_index=False)[SUM].sum())
    a, b = st.columns(2)
    metric = a.selectbox("Rank categories by", ["views", "purchases", "revenue", "conversion_pct"], key="cat_m")
    topn = b.slider("Number of categories", 1, 20, 10, key="cat_n")
    top = cf.sort_values(metric, ascending=False).head(topn)
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(top.sort_values(metric), x=metric, y="main_category", orientation="h",
                           title=f"Top categories by {metric}"), width="stretch")
    c2.plotly_chart(px.scatter(cf[cf["views"] > 0], x="views", y="conversion_pct", size="revenue",
                               color="main_category", log_x=True,
                               title="Views vs conversion (bubble = revenue)"), width="stretch")

    st.subheader("Brands")
    st.caption("Top 300 brands by views. Responds to the category and price-range filters (not to date/hour).")
    bf = bcube[bcube["main_category"].isin(sel_cats) & bcube["price_range"].isin(sel_prices)]
    bf = add_conv(bf.groupby("brand", as_index=False)[SUM].sum())
    bf = bf[bf["views"] >= 100]
    a, b = st.columns(2)
    bm = a.selectbox("Rank brands by", ["purchases", "revenue", "views", "conversion_pct"], key="brand_m")
    bn = b.slider("Number of brands", 5, 30, 15, key="brand_n")
    bt = bf.sort_values(bm, ascending=False).head(bn)
    st.plotly_chart(px.bar(bt.sort_values(bm), x=bm, y="brand", orientation="h", title=f"Top brands by {bm}"),
                    width="stretch")
    with st.expander("Show brand table"):
        st.dataframe(bf.sort_values("purchases", ascending=False), width="stretch", hide_index=True)

# ------------------------------------------------------------------ 3. time & price
with tabs[2]:
    c1, c2 = st.columns(2)
    with c1:
        h = add_conv(c.groupby("hour", as_index=False)[SUM].sum())
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=h["hour"], y=h["views"], name="Views", opacity=0.6), secondary_y=False)
        fig.add_trace(go.Scatter(x=h["hour"], y=h["conversion_pct"], name="Conversion %", mode="lines+markers"),
                      secondary_y=True)
        fig.update_layout(title="Activity and conversion by hour (UTC)")
        fig.update_xaxes(title="Hour of day")
        fig.update_yaxes(title_text="Views", secondary_y=False)
        fig.update_yaxes(title_text="Conversion %", secondary_y=True)
        st.plotly_chart(fig, width="stretch")
    with c2:
        w = c.assign(weekday=c["date"].dt.dayofweek).groupby("weekday", as_index=False)[SUM].sum()
        w = add_conv(w)
        w["day"] = w["weekday"].map(dict(enumerate(DAYS)))
        dm = st.selectbox("Weekday metric", ["conversion_pct", "views", "purchases"], key="day_m")
        st.plotly_chart(px.bar(w, x="day", y=dm, title=f"{dm} by day of week"), width="stretch")

    st.subheader("Price range vs conversion")
    p = add_conv(c.groupby("price_range", as_index=False)[SUM].sum()).sort_values("price_range")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=p["price_range"], y=p["views"], name="Views", opacity=0.6), secondary_y=False)
    fig.add_trace(go.Scatter(x=p["price_range"], y=p["conversion_pct"], name="Conversion %",
                             mode="lines+markers"), secondary_y=True)
    fig.update_yaxes(title_text="Views", secondary_y=False)
    fig.update_yaxes(title_text="Conversion %", secondary_y=True)
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ 4. products
with tabs[3]:
    st.subheader("Products with high views but low purchases")
    st.caption("Products with at least 500 views over the whole month. Responds to the category and price-range filters.")
    pf = prod[prod["main_category"].isin(sel_cats) & prod["price_range"].isin(sel_prices)]
    min_views = st.slider("Minimum views", int(prod["views"].min()), int(prod["views"].max()),
                          int(prod["views"].min()), key="prod_views")
    pf = pf[pf["views"] >= min_views]
    st.caption(f"{len(pf):,} products match the filters.")
    if len(pf):
        low = pf.sort_values(["purchases", "views"], ascending=[True, False]).head(20)
        st.dataframe(low, width="stretch", hide_index=True)
        st.plotly_chart(px.scatter(pf, x="views", y="conversion_pct", color="main_category",
                                   hover_data=["product_id", "brand", "avg_price"], log_x=True,
                                   title="Product views vs conversion"), width="stretch")

# ------------------------------------------------------------------ 5. ML
with tabs[4]:
    st.subheader("Purchase prediction (Spark MLlib)")
    st.caption("Models were trained offline in Spark, so these results do not change with the sidebar filters.")
    st.markdown("Task: predict whether a session ends in a purchase using only browsing behaviour **before** the first "
                "purchase (no data leakage). Purchases are rare (~6.9% of sessions), so ROC-AUC, PR-AUC, precision and "
                "recall are used instead of accuracy.")
    st.dataframe(metrics, width="stretch", hide_index=True)
    mm = metrics.melt(id_vars="model", var_name="metric", value_name="value")
    st.plotly_chart(px.bar(mm, x="metric", y="value", color="model", barmode="group",
                           title="Model comparison"), width="stretch")
    st.caption("Random baseline PR-AUC is about the positive rate (~0.07). The models rank sessions better than chance, "
               "but browsing behaviour alone is a weak-to-moderate signal.")
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h",
                           title="Random Forest feature importance"), width="stretch")
    c2.plotly_chart(px.line(sil, x="k", y="silhouette", markers=True,
                            title="K-Means: silhouette score by k"), width="stretch")

# ------------------------------------------------------------------ 5b. prediction
with tabs[5]:
    st.subheader("🔮 Predict whether a browsing session will end in a purchase")
    st.markdown("This session predictor requires the exported Spark Random Forest. For daily estimates, open **Sales Forecast**. "
                "Input: what a visitor did *before buying*. Output: the probability that the session ends in a purchase.")
    model = get_model()
    if model is None:
        st.info("Model file not found. Run notebook 04 (section A5, *Export the model for the dashboard*) "
                "to create `data/results/purchase_model.json`, then refresh this page.")
    else:
        base = model.base_rate
        rg = model.ranges

        def dflt(f, d):
            return float(rg[f][1]) if f in rg else d

        def verdict(p):
            lift = p / base if base else 0
            if lift >= 2:
                return "High purchase intent", lift
            return ("Above-average intent", lift) if lift >= 1 else ("Below-average intent", lift)

        mode = st.radio("Choose how to give the model data", ["Single session (form)", "Score new data (upload a CSV)"],
                        horizontal=True, key="pred_mode")

        if mode.startswith("Single"):
            c1, c2, c3 = st.columns(3)
            n_views = int(c1.number_input("Product views in the session", 1, 1000, int(max(1, round(dflt("n_views", 5)))), key="p_views"))
            n_products = int(c1.number_input("Distinct products viewed", 1, 1000, int(max(1, round(dflt("n_products", 3)))), key="p_prod"))
            n_cat = int(c1.number_input("Distinct categories viewed", 1, 50, int(max(1, round(dflt("n_categories", 1)))), key="p_cat"))
            n_brands = int(c2.number_input("Distinct brands viewed", 1, 100, int(max(1, round(dflt("n_brands", 2)))), key="p_brand"))
            min_p = float(c2.number_input("Lowest price viewed", 0.0, 100000.0, round(dflt("min_price", 50.0), 2), key="p_min"))
            avg_p = float(c2.number_input("Average price viewed", 0.0, 100000.0, round(dflt("avg_price", 200.0), 2), key="p_avg"))
            max_p = float(c3.number_input("Highest price viewed", 0.0, 100000.0, round(dflt("max_price", 400.0), 2), key="p_max"))
            minutes = float(c3.number_input("Session length (minutes)", 0.0, 600.0, round(dflt("duration_sec", 300.0) / 60, 1), key="p_dur"))
            hour = int(c3.slider("Start hour (UTC)", 0, 23, int(round(dflt("hour", 12))), key="p_hour"))
            weekend = c3.checkbox("Weekend session", key="p_wk")

            n_products = min(n_products, n_views)
            n_cat, n_brands = min(n_cat, n_products), min(n_brands, n_products)
            max_p = max(max_p, min_p)
            avg_p = float(np.clip(avg_p, min_p, max_p))
            row = {"n_views": n_views, "n_products": n_products, "n_categories": n_cat, "n_brands": n_brands,
                   "avg_price": avg_p, "max_price": max_p, "min_price": min_p, "duration_sec": minutes * 60,
                   "hour": hour, "is_weekend": int(weekend), "views_per_product": n_views / n_products}
            p = float(model.predict_proba(pd.DataFrame([row]))[0])
            label, lift = verdict(p)

            g, m = st.columns([2, 1])
            top = 50 if p < 0.5 else 100
            fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".1f"},
                                         title={"text": "Predicted purchase probability"},
                                         gauge={"axis": {"range": [0, top]},
                                                "threshold": {"line": {"width": 4}, "value": base * 100}}))
            g.plotly_chart(fig, width="stretch")
            m.metric("Purchase probability", f"{p:.1%}")
            m.metric("Compared with the average session", f"{lift:.1f}x")
            m.markdown(f"**{label}**")
            m.caption(f"Black line = average purchase rate of sessions ({base:.1%}).")

            st.markdown("**What-if: how do more views change the prediction?** (other inputs fixed)")
            sweep = pd.DataFrame([{**row, "n_views": v, "n_products": min(n_products, v),
                                   "n_categories": min(n_cat, min(n_products, v)), "n_brands": min(n_brands, min(n_products, v)),
                                   "views_per_product": v / min(n_products, v)} for v in range(1, 61)])
            sweep["probability"] = model.predict_proba(sweep)
            st.plotly_chart(px.line(sweep, x="n_views", y="probability", labels={"n_views": "Views in the session",
                                    "probability": "Purchase probability"}), width="stretch")
        else:
            st.markdown("Upload **new raw events** (same columns as the Kaggle file: `event_time`, `event_type`, `product_id`, "
                        "`category_code`, `brand`, `price`, `user_id`, `user_session`) or **session features** "
                        f"(`{'`, `'.join(c for c in FEATURES if c != 'views_per_product')}`). "
                        "Raw events are converted to sessions with the same cleaning rules used in Spark.")
            tmpl = pd.DataFrame([[3, 3, 1, 2, 120, 200, 60, 180, 10, 0], [25, 6, 2, 3, 350, 900, 90, 1500, 9, 1]],
                                columns=[c for c in FEATURES if c != "views_per_product"])
            st.download_button("Download a session-features template", tmpl.to_csv(index=False), "sessions_template.csv")
            up = st.file_uploader("CSV file", type="csv")
            if up is not None:
                try:
                    sess, kind = prepare_sessions(pd.read_csv(up))
                except Exception as e:  # noqa: BLE001
                    st.error(f"Could not read this file: {e}")
                    st.stop()
                if sess.empty:
                    st.warning("No scorable sessions found (a session needs at least one view before any purchase).")
                    st.stop()
                sess["purchase_probability"] = model.predict_proba(sess)
                sess["vs_average"] = (sess["purchase_probability"] / base).round(2)
                sess["intent"] = np.where(sess["vs_average"] >= 2, "High", np.where(sess["vs_average"] >= 1, "Above average", "Below average"))
                k1, k2, k3 = st.columns(3)
                k1.metric(f"Sessions scored ({kind})", f"{len(sess):,}")
                k2.metric("Average predicted probability", f"{sess['purchase_probability'].mean():.1%}")
                k3.metric("High-intent sessions", f"{int((sess['intent'] == 'High').sum()):,}")
                if "purchased" in sess.columns:
                    auc = auc_score(sess["purchased"], sess["purchase_probability"])
                    st.success(f"Evaluation on this new data: {int(sess['purchased'].sum()):,} sessions really purchased"
                               + (f", ROC-AUC = {auc:.3f}." if auc is not None else "."))
                st.plotly_chart(px.histogram(sess, x="purchase_probability", nbins=40, title="Distribution of predicted probabilities"),
                                width="stretch")
                out = sess.sort_values("purchase_probability", ascending=False)
                st.dataframe(out.head(50), width="stretch", hide_index=True)
                st.download_button("Download all predictions (CSV)", out.to_csv(index=False), "predictions.csv")
        st.caption("Model: Random Forest (50 trees), trained in Spark MLlib on 1.85M sessions; test ROC-AUC about 0.65. "
                   "Browsing behaviour is a weak-to-moderate signal, so treat the output as a ranking of purchase intent.")

# ------------------------------------------------------------------ 6. segments
with tabs[6]:
    st.subheader("Customer segments (K-Means, k = 4)")
    all_segs = list(prof.sort_values("users", ascending=False)["segment_name"])
    sel_segs = st.multiselect("Segments to show", all_segs, default=all_segs) or all_segs
    pf = prof[prof["segment_name"].isin(sel_segs)]
    c1, c2 = st.columns([2, 3])
    c1.plotly_chart(px.pie(pf, names="segment_name", values="users", hole=0.45, title="Share of users"),
                    width="stretch")
    sm = c2.selectbox("Compare segments by (average per user)",
                      ["avg_sessions", "avg_views", "avg_carts", "avg_purchases", "avg_total_spent"], key="seg_m")
    c2.plotly_chart(px.bar(pf, x="segment_name", y=sm, color="segment_name", title=sm), width="stretch")
    st.dataframe(pf[["segment", "segment_name", "users", "share_pct", "avg_sessions", "avg_views", "avg_carts",
                     "avg_purchases", "avg_price_viewed", "avg_total_spent"]], width="stretch", hide_index=True)

    st.subheader("Explore users (random sample)")
    s = seg[seg["segment_name"].isin(sel_segs)]
    s = s.sample(min(len(s), 10000), random_state=42) if len(s) else s
    num = ["n_views", "n_sessions", "n_carts", "n_purchases", "avg_price", "total_spent"]
    a, b = st.columns(2)
    xa = a.selectbox("X axis", num, index=0, key="seg_x")
    ya = b.selectbox("Y axis", num, index=5, key="seg_y")
    st.plotly_chart(px.scatter(s, x=xa, y=ya, color="segment_name", opacity=0.5, log_x=True,
                               title="User sample by segment"), width="stretch")

# ------------------------------------------------------------------ 7. findings
with tabs[7]:
    st.subheader("Key findings")
    st.markdown("""
* **Funnel:** about 11% of viewers add to cart and about 11.6% purchase; overall view-to-purchase conversion is about 1.85%. Many purchases skip the cart (direct buy).
* **Categories & brands:** Electronics dominates views, purchases and revenue. Samsung, Apple and Xiaomi lead in volume; Apple has the highest conversion (3.89%).
* **Time:** views peak at 15:00-16:00 UTC, but conversion peaks in the morning (05:00-10:00, about 2.5%) and is lowest in the evening (about 1.2%). Weekday has little effect.
* **Price:** conversion is lowest for the 50-100 band (1.43%) and highest for 1000+ (2.23%) and 100-200 (2.15%).
* **Products:** several products with 1,000+ views have zero purchases, making them candidates for price or listing review.
* **Prediction:** Random Forest reaches ROC-AUC 0.645 and PR-AUC 0.115 (baseline about 0.07). Repeated viewing of the same product is the strongest purchase-intent signal.
* **Segments:** 63% Casual Browsers, 25% Engaged Window Shoppers (browse a lot, never buy: the main conversion opportunity), 8% Occasional Buyers, and 3.5% Loyal High-Value Customers who generate most of the revenue.

**Limitations:** one month, 20% user sample; 31.8% of category codes and 14.3% of brands are missing; cart events are incomplete for some categories.
""")

st.divider()
st.caption("Data: REES46 Marketing Platform, 'eCommerce behavior data from multi-category store' (Kaggle, mkechinov). "
           "Processing: Apache Spark / PySpark. Visualisation: Streamlit + Plotly.")

with tabs[8]:
    st.subheader("Sales forecast")
    history = daily_sales(c, d0, d1)
    if len(history) < 14:
        st.info("Select at least 14 calendar days to forecast sales.")
    else:
        days = st.slider("Days to forecast", 1, 7, 7)
        future = forecast(history, days)
        st.caption(f"Estimates for {future.index[0]:%d %b %Y} through {future.index[-1]:%d %b %Y} "
                   "use the last two matching weekdays in the filtered sample. "
                   "Dates without matching events count as zero. Promotions and holidays are excluded from the model.")
        left, right = st.columns(2)
        left.metric("Expected purchases", f"{future.purchases.sum():,.0f}")
        right.metric("Expected revenue", f"{future.revenue.sum():,.2f}")
        metric = st.radio("Chart metric", ["purchases", "revenue"], horizontal=True)
        chart = go.Figure()
        chart.add_scatter(x=history.index, y=history[metric], name="Observed", mode="lines+markers")
        chart.add_scatter(x=future.index, y=future[metric], name="Forecast",
                          mode="lines+markers", line=dict(dash="dot"))
        chart.update_layout(yaxis_title=metric.title(), hovermode="x unified")
        st.plotly_chart(chart, width="stretch")
        error = validation_error(history)
        if error is None:
            st.caption("Select at least 21 days to check accuracy on the final week.")
        else:
            st.caption(f"With the last seven days held out, the forecast missed by an average of "
                       f"{error.purchases:,.1f} purchases and {error.revenue:,.2f} in revenue per day "
                       "(mean absolute error).")
        table = future.round(2).reset_index()
        table["date"] = table["date"].dt.date
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download sales forecast", table.to_csv(index=False),
                           "sales_forecast.csv", mime="text/csv")
