import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import yaml
from etl.fetch_data import init_db, fetch_klines, fetch_gdelt_news


def fetch_yf_symbol(conn, ticker: str, days: int):
    """Optional loader for US Stocks (NVDA) / Forex (EURUSD=X) / Gold (GC=F) via yfinance."""
    import yfinance as yf
    end_dt = datetime.now(timezone.utc)
    for yf_int, db_int, lookback in [("1d", "1d", days + 220), ("1h", "4h", min(days + 40, 700)), ("1h", "5m", min(days, 700))]:
        df = yf.download(ticker, start=end_dt - timedelta(days=lookback), end=end_dt, interval=yf_int, progress=False)
        if df.empty:
            continue
        if hasattr(df.columns, "levels"):  # Flatten MultiIndex in newer yfinance
            df.columns = df.columns.get_level_values(0)
        step_ms = 86_400_000 if db_int == "1d" else 3_600_000
        records = []
        for ts, row in df.iterrows():
            ot = int(ts.timestamp() * 1000)
            records.append((
                ticker, db_int, ot, ot + step_ms - 1,
                float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"]), float(row.get("Volume", 0.0))
            ))
        conn.executemany("INSERT OR REPLACE INTO candles VALUES (?,?,?,?,?,?,?,?,?)", records)
        conn.commit()
    print(f"[yfinance] Saved {ticker} into data/market.db")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--yf", nargs="*", default=[], help="Optional yfinance tickers, e.g. --yf NVDA EURUSD=X")
    p.add_argument("--with-news", action="store_true")
    args = p.parse_args()

    cfg = yaml.safe_load(Path("config.yaml").read_text())
    symbols = cfg["market"].get("symbols", [cfg["market"]["symbol"]])
    conn = init_db()
    end_dt = datetime.now(timezone.utc)

    for sym in symbols:
        print(f"\n=== Fetching {sym} ({args.days}d) ===")
        fetch_klines(conn, sym, "1d", int((end_dt - timedelta(days=args.days + 220)).timestamp() * 1000), int(end_dt.timestamp() * 1000))
        fetch_klines(conn, sym, "4h", int((end_dt - timedelta(days=args.days + 40)).timestamp() * 1000), int(end_dt.timestamp() * 1000))
        fetch_klines(conn, sym, "5m", int((end_dt - timedelta(days=args.days)).timestamp() * 1000), int(end_dt.timestamp() * 1000))

    for ticker in args.yf:
        fetch_yf_symbol(conn, ticker, args.days)

    if args.with_news:
        fetch_gdelt_news(conn, end_dt - timedelta(days=min(args.days, 85)), end_dt)

    conn.close()
    print("\nAll markets synced into data/market.db!")


if __name__ == "__main__":
    main()