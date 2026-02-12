import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error

#from data_cleaning import load_and_clean
#from feature_engineering import build_features
from src.data_cleaning import load_and_clean
from src.feature_engineering import build_features



# ---------- load + features ----------

df = load_and_clean("data/pricing_dataset.csv")
df = build_features(df)

# ---------- select features ----------

feature_cols = [
    "discounted_price",
    "actual_price",
    "discount_frac",
    "rating",
    "rating_count",
    "category_main"
]

target_col = "demand_proxy"

X = df[feature_cols]
y = df[target_col]

# ---------- preprocess ----------

cat_cols = ["category_main"]
num_cols = [
    "discounted_price",
    "actual_price",
    "discount_frac",
    "rating",
    "rating_count"
]

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", "passthrough", num_cols)
])

# ---------- model ----------

model = RandomForestRegressor(
    n_estimators=120,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

pipe = Pipeline([
    ("prep", preprocess),
    ("model", model)
])

# ---------- split ----------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# ---------- train ----------

pipe.fit(X_train, y_train)

# ---------- evaluate ----------

pred = pipe.predict(X_test)

print("\nModel Performance")
print("R2:", r2_score(y_test, pred))
print("MAE:", mean_absolute_error(y_test, pred))

# ---------- save ----------

joblib.dump(pipe, "models/demand_model.pkl")

print("\nSaved → models/demand_model.pkl")
