import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
sys.path.append(str(Path(__file__).parent / "src"))
from features import clean, make_xy

st.set_page_config(page_title="Taxi Fare Prediction", page_icon="🚕", layout="centered")

st.title("🚕 Taxi Fare Prediction")
st.write("Enter trip details to estimate the fare. "
         "This demo mirrors the feature engineering used during training.")

MODEL_PATH = Path(__file__).parent / "models" / "taxi_model.pkl"

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}. "
             "Run the last cell of the notebook to save it.")
    st.stop()

artifact = joblib.load(MODEL_PATH)
model, FEATURES = artifact["model"], artifact["columns"]


@st.cache_data
def test_errors(model_time):
    """Predictions and absolute errors on the test trips (same split as the notebook)."""
    raw = pd.read_csv(Path(__file__).parent / "data" / "raw" / "taxi_trips.csv",
                      parse_dates=["pickup", "dropoff"])
    X, y = make_xy(clean(raw))
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pred = model.predict(X_test[FEATURES])
    return pd.DataFrame({"pred": pred, "error": abs(y_test - pred)})


def boroughs(prefix):
    return [c.removeprefix(prefix) for c in FEATURES if c.startswith(prefix)]


with st.expander("ℹ️ Model & Features Info", expanded=False):
    st.write("**Loaded model:**", type(model[-1] if hasattr(model, "steps") else model).__name__)
    st.write("**Expected features (order matters):**")
    st.code(", ".join(FEATURES))

st.subheader("Trip Inputs")
col1, col2 = st.columns(2)

with col1:
    pickup = st.selectbox("Pickup borough", boroughs("pickup_borough_"))
    dropoff = st.selectbox("Dropoff borough", boroughs("dropoff_borough_"))

with col2:
    distance = st.slider("Estimated distance (miles)", 0.1, 40.0, 2.0, 0.1)
    duration = st.slider("Estimated duration (minutes)", 1, 120, 12)

row = dict.fromkeys(FEATURES, 0)
row.update({
    "distance": distance,
    "time_delta": duration,
    "within_borough": int(pickup == dropoff),
    f"pickup_borough_{pickup}": 1,
    f"dropoff_borough_{dropoff}": 1,
})
X_input = pd.DataFrame([row])[FEATURES]

st.subheader("Prediction")

if st.button("Predict Fare"):
    fare = max(float(model.predict(X_input)[0]), 0.0)
    errors = test_errors(MODEL_PATH.stat().st_mtime)
    
    # average error of the 100 test trips with the closest predicted fare (similar to MAE, but locally)
    nearest = (errors["pred"] - fare).abs().nsmallest(100).index
    error = errors.loc[nearest, "error"].mean()
    st.metric("Estimated fare", f"${fare:.2f}")
    st.write(f"Typical error: about ± ${error:.2f}")
    if fare > errors["pred"].quantile(0.99):
        st.warning("Few test trips are this expensive, so the error is less reliable.")

st.markdown("---")
st.caption("Trained on taxi trip features: distance, duration, borough crossing, "
           "and one-hot pickup and dropoff boroughs.")