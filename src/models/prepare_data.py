import pandas as pd


def prepare_training_data(df: pd.DataFrame):
    """
    Prepare features and target for model training.
    """

    df = df.dropna().copy()

    feature_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Daily_Return",
        "Lag_1",
        "Lag_3",
        "Lag_5",
        "Lag_10",
        "MA_10",
        "MA_20",
        "MA_50",
        "Volatility_10",
    ]

    X = df[feature_columns]

    y = df["Close"].shift(-1)

    X = X.iloc[:-1]
    y = y.iloc[:-1]

    return X, y