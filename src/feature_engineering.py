import pandas as pd
import numpy as np


# ---------- feature builder ----------

def build_features(df):

    # ----- category main (top level only) -----
    df["category_main"] = (
        df["category"]
        .astype(str)
        .str.split("|")
        .str[0]
    )

    # ----- price features -----
    df["price_gap"] = df["actual_price"] - df["discounted_price"]

    df["price_ratio"] = (
        df["discounted_price"] / df["actual_price"]
    )

    # recompute clean discount fraction (safer than raw column)
    df["discount_frac"] = df["price_gap"] / df["actual_price"]

    # ----- engagement features -----
    df["log_rating_count"] = np.log1p(df["rating_count"])

    # review length proxy (if text exists)
    if "review_content" in df.columns:
        df["review_len"] = (
            df["review_content"]
            .astype(str)
            .str.len()
        )
    else:
        df["review_len"] = 0

    # ----- DEMAND PROXY (Hackathon Core Idea) -----
    # uses engagement × quality × discount lift
    df["demand_proxy"] = (
        df["log_rating_count"]
        * df["rating"]
        * (1 + df["discount_frac"])
    )

    return df


# ---------- quick test run ----------

if __name__ == "__main__":

    from src.data_cleaning import load_and_clean

    from src.data_cleaning import load_and_clean


    df = load_and_clean("data/pricing_dataset.csv")

    df = build_features(df)

    print("\nFeature columns added:")
    print(df[[
        "category_main",
        "price_gap",
        "price_ratio",
        "discount_frac",
        "log_rating_count",
        "demand_proxy"
    ]].head())
