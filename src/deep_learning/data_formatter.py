import pandas as pd


class TFTDataFormatter:
    """
    Converts stock market data into the format required by
    PyTorch Forecasting's TimeSeriesDataSet.
    """

    def __init__(self, ticker="AAPL"):
        self.ticker = ticker

    def format(self, df: pd.DataFrame):

        data = df.copy()

        data = data.reset_index()

        # Create continuous time index
        data["time_idx"] = range(len(data))

        # Single stock identifier
        data["group_id"] = self.ticker

        # Target variable
        data["target"] = data["Close"]

        return data