import argparse
from pathlib import Path

from data import RAW_DIR, fetch_prices


def main() -> None:
    parser = argparse.ArgumentParser(description="Download price series and save them to data/raw/.")
    parser.add_argument("tickers", nargs="+")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--out", type=Path, default=RAW_DIR)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for ticker in args.tickers:
        df = fetch_prices(ticker, args.start, args.end, args.interval)
        path = args.out / f"{ticker.replace('^', '')}_{args.interval}.csv"
        df.to_csv(path)
        print(f"{ticker}: {len(df)} rows -> {path}")


if __name__ == "__main__":
    main()
