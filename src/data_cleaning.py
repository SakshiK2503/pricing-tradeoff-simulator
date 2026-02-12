import pandas as pd
import numpy as np


# ---------- helpers ----------

def clean_price(col):
    return (
        col.astype(str)
        .str.replace("₹", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .replace("nan", np.nan)
        .astype(float)
    )


def clean_percent(col):
    return (
        col.astype(str)
        .str.replace("%", "", regex=False)
        .str.strip()
        .replace("nan", np.nan)
        .astype(float)
    )


def clean_count(col):
    return (
        col.astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
        .replace("nan", np.nan)
        .astype(float)
    )


# ---------- main cleaning ----------

def load_and_clean(path):
    df = pd.read_csv(path)

    print("Original shape:", df.shape)

    # price columns
    df["actual_price"] = clean_price(df["actual_price"])
    df["discounted_price"] = clean_price(df["discounted_price"])

    # discount %
    df["discount_percentage"] = clean_percent(df["discount_percentage"])

    # rating count
    df["rating_count"] = clean_count(df["rating_count"])

    # rating numeric
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    # drop rows without price
    df = df.dropna(subset=["actual_price", "discounted_price"])

    # fill others
    df["rating_count"] = df["rating_count"].fillna(0)
    df["rating"] = df["rating"].fillna(df["rating"].median())

    print("Cleaned shape:", df.shape)
    print(df[[
        "actual_price",
        "discounted_price",
        "discount_percentage",
        "rating",
        "rating_count"
    ]].head())

    return df


if __name__ == "__main__":
    df = load_and_clean("data/pricing_dataset.csv")
