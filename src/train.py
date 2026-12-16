from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from features import clean, make_xy

ROOT = Path(__file__).resolve().parents[1]

raw = pd.read_csv(ROOT / "data/raw/taxi_trips.csv", parse_dates=["pickup", "dropoff"])
trips = clean(raw)
(ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
trips.to_csv(ROOT / "data/processed/taxi_trips_clean.csv", index=False)

X, y = make_xy(trips)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression().fit(X_train, y_train)
print("Test R2:", round(model.score(X_test, y_test), 3))

(ROOT / "models").mkdir(exist_ok=True)
joblib.dump({"model": model, "columns": list(X.columns)}, ROOT / "models/taxi_model.pkl")
