# Taxi Fare Prediction 🚕

Predict the fare of a taxi trip using EDA, feature engineering and several ML models. Includes a Streamlit app so you can try predictions live.

## 🔗 Quick links
- 🌐 Live demo: https://taxi-trips.streamlit.app/
- 📓 Notebook: [revised.ipynb](notebooks/revised.ipynb)
- 🧠 Model code: [pipeline.py](src/pipeline.py)
- 🧩 Features: [features.py](src/features.py)

## 📊 Dataset
NYC taxi trips from 2019: 6,433 rows, 6,331 after cleaning.
- **Source:** [NYC Taxi & Limousine Commission (TLC) Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- **Core features used:** distance, trip duration (`time_delta`), `within_borough`, and one-hot pickup and dropoff borough
- **Target:** `fare` (USD)
- **Not used:** `total`, `tip`, `tolls` and `payment`, which are not known before a trip (data leakage)

## ⚙️ Workflow
1. Explore the data and check for missing and unreasonable values.
2. Remove trips with 0 passengers or no positive duration. Missing boroughs become all zeros when encoded.
3. Engineer `time_delta`, `within_borough` and `hour` (exploration only).
4. Split into training (80%) and test (20%) sets.
5. Compare models with 5-fold cross-validation on the training set only.
6. Evaluate the chosen model on the test set.
7. Save the model and use it in the Streamlit app.

## 🔎 EDA highlights
- Fare rises roughly linearly with distance and trip duration.
- Average fares differ between pickup boroughs.
- Trips within one borough differ in fare from trips between boroughs.
- Color, hour and passenger count show no clear pattern.
- Some trips have very high fares despite almost zero distance. They are kept.

## 🤖 Models compared
- Dummy regressor (baseline: always the mean fare)
- Linear regression
- Decision tree (max depth 3, 5, 10, unlimited)
- K-nearest neighbors (k = 3, 5, 15, 30; scaled)
- Neural network, MLP (layers (10,), (60,), (60, 20); scaled)

## 📈 Cross-validation results (training set, 5-fold)
Best setting of each model type:

| Model | R² (mean) | R² (std) | MAE (USD) |
|---|---|---|---|
| Linear regression | 0.907 | 0.030 | 0.91 |
| MLP (60,) | 0.907 | 0.035 | 0.91 |
| KNN (k=5) | 0.882 | 0.036 | 0.90 |
| Decision tree (depth 5) | 0.880 | 0.033 | 1.49 |
| Dummy | -0.002 | 0.002 | 7.62 |

## ✅ Conclusion
- Distance, trip duration and dropoff borough are the most important features.
- Linear regression tied with the best MLP in cross-validation (R² 0.907) and was chosen because it is simpler to explain.
- On the test set, the average error is low (about $0.93), but R² is lower (0.844), possibly because of a few large errors.
- Limition: Actual distance and duration are unknown before a trip, so real predictions are likely less accurate.
- Next step: check the taxi fare rules and investigate the high fares with little or no distance and time before deciding whether to remove them.

## ▶️ Run it
```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```
Run all cells in `notebooks/revised.ipynb` to create `models/taxi_model.pkl`, then start the app:
```bash
streamlit run app.py
```