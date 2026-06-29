import pandas as pd

from src.data.scaler import DataScaler
from src.data.window_generator import WindowGenerator
from src.data.sequence_dataset import create_dataloader


class DataModule:

    def __init__(
        self,
        window_size=30,
        forecast_horizon=1,
        batch_size=32,
        test_size=0.2,
    ):

        self.scaler = DataScaler()

        self.window_generator = WindowGenerator(
            window_size=window_size,
            forecast_horizon=forecast_horizon,
        )

        self.batch_size = batch_size
        self.test_size = test_size

    def prepare_data(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ):

        X_scaled = self.scaler.fit_transform(X)

        X_scaled = pd.DataFrame(
            X_scaled,
            columns=X.columns,
        )

        X_windows, y_windows = self.window_generator.create_windows(
            X_scaled,
            y,
        )

        split_index = int(
            len(X_windows) * (1 - self.test_size)
        )

        X_train = X_windows[:split_index]
        X_test = X_windows[split_index:]

        y_train = y_windows[:split_index]
        y_test = y_windows[split_index:]

        train_loader = create_dataloader(
            X_train,
            y_train,
            batch_size=self.batch_size,
            shuffle=True,
        )

        test_loader = create_dataloader(
            X_test,
            y_test,
            batch_size=self.batch_size,
            shuffle=False,
        )

        return (
            train_loader,
            test_loader,
        )