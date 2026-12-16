import pandas as pd


def clean(df):
    """Same cleaning rules as in notebooks/01_eda.ipynb."""
    df = df[df["passengers"] != 0]
    df = df[df["dropoff"] - df["pickup"] > pd.Timedelta(0)].copy()
    df["time_delta"] = (df["dropoff"] - df["pickup"]) / pd.Timedelta(minutes=1)
    df["within_borough"] = df["pickup_borough"] == df["dropoff_borough"]
    return df


def make_xy(df):
    boroughs = ["pickup_borough", "dropoff_borough"]
    X = df[["distance", "time_delta", "within_borough"] + boroughs]
    return pd.get_dummies(X, columns=boroughs, dtype=int), df["fare"]
