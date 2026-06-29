import yfinance as yf
import pandas as pd
from pathlib import Path


def download_stock_data(
    ticker: str,
    start_date: str,
    end_date: str,
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Download historical stock data from Yahoo Finance.
    """

    data = yf.download(
        tickers=ticker,
        start=start_date,
        end=end_date,
        interval=interval,
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError(f"No data found for ticker: {ticker}")

    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{ticker}.csv"
    data.columns = data.columns.get_level_values(0)
    data.to_csv(output_file, index_label="Date")

    print(f"Data saved to: {output_file}")

    return data