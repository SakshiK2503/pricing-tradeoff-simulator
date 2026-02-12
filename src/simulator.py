import pandas as pd
import numpy as np
import joblib

#from data_cleaning import load_and_clean
#from feature_engineering import build_features
from src.data_cleaning import load_and_clean
from src.feature_engineering import build_features



# ---------- load model ----------
pipe = joblib.load("models/demand_model.pkl")


# ---------- helper ----------

def recompute_fields(row):
    row["price_gap"] = row["actual_price"] - row["discounted_price"]
    row["discount_frac"] = row["price_gap"] / row["actual_price"]
    return row


# ---------- core simulator ----------

def simulate_price_change(row, price_change_pct):

    base = row.copy()

    # baseline prediction
    base_df = pd.DataFrame([base])
    base_pred = pipe.predict(base_df)[0]

    # apply price change
    new = row.copy()
    new["discounted_price"] *= (1 + price_change_pct / 100)

    new = recompute_fields(new)

    new_df = pd.DataFrame([new])
    new_pred = pipe.predict(new_df)[0]

    # margin proxy
    base_margin = base["discounted_price"]
    new_margin = new["discounted_price"]

    result = {
        "base_demand": base_pred,
        "new_demand": new_pred,
        "demand_change_pct": 100 * (new_pred - base_pred) / base_pred,
        "price_change_pct": price_change_pct,
        "margin_change_pct": 100 * (new_margin - base_margin) / base_margin
    }

    return result


# ---------- quick test ----------

if __name__ == "__main__":

    df = load_and_clean("data/pricing_dataset.csv")
    df = build_features(df)

    sample = df.iloc[0]

    out = simulate_price_change(sample, price_change_pct=10)

    print("\nSimulation Result:")
    for k, v in out.items():
        print(k, ":", round(v, 2))
