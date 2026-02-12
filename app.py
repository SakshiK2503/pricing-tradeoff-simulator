import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

import sys
sys.path.append(".")

from src.genai_insights import generate_insight
from src.data_cleaning import load_and_clean
from src.feature_engineering import build_features
from src.sensitivity import build_price_curve


# ---------- load ----------
@st.cache_data
def load_all():
    df = load_and_clean("data/pricing_dataset.csv")
    df = build_features(df)
    return df


df = load_all()
model = joblib.load("models/demand_model.pkl")

st.title("📈 AI Pricing Trade-off Simulator")
st.write("Explore how price changes affect demand and margin trade-offs")

# ---------- product selector ----------
product_name = st.selectbox(
    "Select Product",
    df["product_name"].unique()[:500]   # limit for speed
)

row = df[df["product_name"] == product_name].iloc[0]

# ---------- slider ----------
price_change = st.slider(
    "Price Change %",
    min_value=-40,
    max_value=40,
    value=0,
    step=5
)

# ---------- simulate ----------
sim_row = row.copy()
sim_row["discounted_price"] *= (1 + price_change / 100)
sim_row["price_gap"] = sim_row["actual_price"] - sim_row["discounted_price"]
sim_row["discount_frac"] = sim_row["price_gap"] / sim_row["actual_price"]

pred = model.predict(pd.DataFrame([sim_row]))[0]
base_pred = model.predict(pd.DataFrame([row]))[0]

# ---------- metrics ----------
col1, col2, col3 = st.columns(3)

col1.metric("Base Demand Score", f"{base_pred:.2f}")
col2.metric("New Demand Score", f"{pred:.2f}")
col3.metric(
    "Demand Change %",
    f"{(pred-base_pred)/base_pred*100:.1f}%"
)

# ---------- GenAI Insight ----------
st.subheader("🧠 AI Business Insight")

insight = generate_insight(
    base_demand=base_pred,
    new_demand=pred,
    price_change_pct=price_change,
    category=row["category_main"]
)

st.write(insight)



# ---------- curve ----------
st.subheader("Price Sensitivity Curve")

curve = build_price_curve(row)

fig, ax = plt.subplots()
ax.plot(curve["price_change_pct"], curve["predicted_demand"])
ax.set_xlabel("Price Change %")
ax.set_ylabel("Predicted Demand Score")

st.pyplot(fig)

# ---------- product info ----------
st.subheader("Product Snapshot")
st.write({
    "Category": row["category_main"],
    "Actual Price": row["actual_price"],
    "Current Price": row["discounted_price"],
    "Rating": row["rating"],
    "Rating Count": int(row["rating_count"])
})

# ---------- Category Strategy Panel ----------

st.subheader("📦 Category Strategy Insights")

cat_df = df.groupby("category_main").agg({
    "demand_proxy": "mean",
    "discount_frac": "mean",
    "rating": "mean",
    "rating_count": "mean"
}).reset_index()

top_cats = cat_df.sort_values(
    "demand_proxy",
    ascending=False
).head(8)

st.write("Top Categories by Demand Strength")
st.dataframe(top_cats)

# ----- simple strategy logic -----

best_cat = top_cats.iloc[0]["category_main"]
best_discount = top_cats.iloc[0]["discount_frac"]

if best_discount > 0.5:
    strat = "High discount driven demand — promo-led strategy works best"
elif best_discount > 0.25:
    strat = "Balanced discount-response — optimize mid-range pricing"
else:
    strat = "Low discount dependency — premium positioning viable"

st.info(f"""
🏷 Strategy Signal:

Category **{best_cat}** shows the strongest demand proxy.

Pattern: {strat}
""")
