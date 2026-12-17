import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


def get_model_zoo(random_state=42):
    models = {
        "Dummy (always mean fare)": DummyRegressor(strategy="mean"),
        "Linear regression": LinearRegression(),
    }
    for depth in [3, 5, 10, None]:
        models[f"Tree max_depth={depth}"] = DecisionTreeRegressor(
            max_depth=depth, random_state=random_state)
    for k in [3, 5, 15, 30]:
        models[f"KNN k={k}"] = make_pipeline(
            StandardScaler(), KNeighborsRegressor(n_neighbors=k))
    for layers in [(10,), (60,), (60, 20)]:
        models[f"MLP {layers}"] = make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=layers, max_iter=500,
                         early_stopping=True, random_state=random_state))
    return models

# Cross validation only on the training data, then evaluate on the test set once on the chosen model(Important!)
# The cross validaiton is splitted on the training data only at first  
def evaluate_models_KFold(models, X, y, n_splits=5, random_state=42):
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows = []
    for name, model in models.items():
        s = cross_validate(model, X, y, cv=cv, return_train_score=True,
                           scoring=("r2", "neg_mean_absolute_error"))
        train_r2 = s["train_r2"].mean()
        test_r2 = s["test_r2"].mean()
        rows.append({
            "model": name,
            "train R2": train_r2,
            "val R2": test_r2,
            "val R2 std": s["test_r2"].std(),
            "gap (train - val)": train_r2 - test_r2,
            "val MAE ($)": -s["test_neg_mean_absolute_error"].mean(),
        })
    return pd.DataFrame(rows).sort_values("val R2", ascending=False).round(3)