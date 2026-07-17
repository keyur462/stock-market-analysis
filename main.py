from sklearn.model_selection import train_test_split

from src.utils.config import load_config
from src.data.download_data import download_stock_data
from src.data.preprocess_data import load_data, save_processed_data
from src.features.feature_engineering import create_features
from src.models.prepare_data import prepare_training_data
from src.models.benchmark_ml import benchmark_models  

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

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["model"]["test_size"],
        shuffle=False,
    )

    results = benchmark_models(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    print("\nModel Comparison")
    print(results)

    save_processed_data(df, ticker)

if __name__ == "__main__":
    main()
