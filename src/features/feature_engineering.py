import pandas as pd


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create basic features for stock forecasting.
    """

    # Daily Return
    df["Daily_Return"] = df["Close"].pct_change()

    # Lag Features
    df["Lag_1"] = df["Close"].shift(1)
    df["Lag_3"] = df["Close"].shift(3)
    df["Lag_5"] = df["Close"].shift(5)
    df["Lag_10"] = df["Close"].shift(10)

    # Moving Averages
    df["MA_10"] = df["Close"].rolling(10).mean()
    df["MA_20"] = df["Close"].rolling(20).mean()
    df["MA_50"] = df["Close"].rolling(50).mean()

    # Rolling Volatility
    df["Volatility_10"] = df["Daily_Return"].rolling(10).std()

    return df