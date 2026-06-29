import numpy as np


class WindowGenerator:

    def __init__(self, window_size=30, forecast_horizon=1):
        self.window_size = window_size
        self.forecast_horizon = forecast_horizon

    def create_windows(self, X, y):

        X_windows = []
        y_windows = []

        for i in range(len(X) - self.window_size - self.forecast_horizon + 1):

            X_windows.append(
                X.iloc[i:i + self.window_size].values
            )

            y_windows.append(
                y.iloc[
                    i + self.window_size + self.forecast_horizon - 1
                ]
            )

        return (
            np.array(X_windows),
            np.array(y_windows),
        )