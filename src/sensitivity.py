import pandas as pd
import numpy as np
import joblib

#from data_cleaning import load_and_clean
#from feature_engineering import build_features
from src.data_cleaning import load_and_clean
from src.feature_engineering import build_features



# ---------- load model ----------
pipe = joblib.load("models/demand_model.pkl")


def recompute(row):
    row["price_gap"] = row["actual_price"] - row["discounted_price"]
    row["discount_frac"] = row["price_gap"] / row["actual_price"]
    return row


# ---------- curve builder ----------

def build_price_curve(row, steps=(-30, -20, -10, 0, 10, 20, 30)):

    results = []

    for pct in steps:
        r = row.copy()

        r["discounted_price"] *= (1 + pct / 100)
        r = recompute(r)

        pred = pipe.predict(pd.DataFrame([r]))[0]

        results.append({
            "price_change_pct": pct,
            "predicted_demand": pred,
            "new_price": r["discounted_price"]
        })

    return pd.DataFrame(results)


# ---------- quick test ----------

if __name__ == "__main__":

    df = load_and_clean("data/pricing_dataset.csv")
    df = build_features(df)

    sample = df.iloc[0]

    curve = build_price_curve(sample)

    print("\nSensitivity Curve Data:")
    print(curve)
