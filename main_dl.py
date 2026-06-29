from src.utils.config import load_config
from src.data.download_data import download_stock_data
from src.data.preprocess_data import load_data
from src.features.feature_engineering import create_features
from src.models.prepare_data import prepare_training_data
from src.data.data_module import DataModule


def main():

    config = load_config()

    ticker = config["data"]["ticker"]

    download_stock_data(
        ticker=ticker,
        start_date=config["data"]["start_date"],
        end_date=config["data"]["end_date"],
        interval=config["data"]["interval"],
    )

    df = load_data(f"data/raw/{ticker}.csv")

    df = create_features(df)

    X, y = prepare_training_data(df)

    data_module = DataModule()

    train_loader, test_loader = data_module.prepare_data(
        X,
        y,
    )

    print("Deep Learning pipeline created successfully.")

    print(f"Training batches: {len(train_loader)}")
    print(f"Testing batches: {len(test_loader)}")


if __name__ == "__main__":
    main()