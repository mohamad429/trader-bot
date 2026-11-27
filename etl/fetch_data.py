import argparse
import os
import re
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import feedparser
import requests
from tqdm import tqdm
import math

INTERVAL_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}

DB_PATH = Path("data/market.db")
BINANCE_KLINES = "https://data-api.binance.vision/api/v3/klines"
GDELT_DOC = "https://api.gdeltproject.org/api/v2/doc/doc"
LIVE_RSS_FEEDS = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
    "https://decrypt.co/feed",
]


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS candles (
            symbol TEXT NOT NULL,
            interval TEXT NOT NULL,
            open_time INTEGER NOT NULL,
            close_time INTEGER NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume REAL NOT NULL,
            PRIMARY KEY (symbol, interval, open_time)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS news (
            published_ms INTEGER NOT NULL,
            title_norm TEXT NOT NULL,
            title TEXT NOT NULL,
            source TEXT,
            PRIMARY KEY (published_ms, title_norm)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_candles_close ON candles(symbol, interval, close_time)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_news_pub ON news(published_ms)")
    conn.commit()
    return conn


def _get_with_retry(
    session: requests.Session,
    url: str,
    params: dict,
    pbar: tqdm | None = None,
    max_retries: int = 6,
) -> requests.Response:
    """GET with exponential backoff on transient network/timeout/rate-limit errors."""
    for attempt in range(max_retries):
        try:
            r = session.get(url, params=params, timeout=(10, 30))
            if r.status_code == 429 or 500 <= r.status_code < 600:
                retry_after = float(r.headers.get("Retry-After", 0) or 0)
                wait = max(retry_after, min(30.0, 1.5 * (2**attempt)))
                if pbar is not None:
                    pbar.write(f"[retry {attempt + 1}/{max_retries}] HTTP {r.status_code}, waiting {wait:.1f}s...")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if attempt == max_retries - 1:
                raise
            wait = min(30.0, 1.5 * (2**attempt))
            if pbar is not None:
                pbar.write(f"[retry {attempt + 1}/{max_retries}] {type(e).__name__}, waiting {wait:.1f}s...")
            time.sleep(wait)
    raise RuntimeError("Unreachable retry loop exit")


def fetch_klines(conn: sqlite3.Connection, symbol: str, interval: str, start_ms: int, end_ms: int) -> int:
    cursor = start_ms
    total = 0
    step_ms = INTERVAL_MS.get(interval, 300_000)

    # Resume past any already-cached contiguous prefix from start_ms
    cached = conn.execute(
        "SELECT open_time FROM candles WHERE symbol=? AND interval=? AND open_time>=? AND open_time<=? ORDER BY open_time ASC",
        (symbol, interval, start_ms, end_ms),
    ).fetchall()
    if cached and cached[0][0] <= start_ms + step_ms * 5:
        prev = cached[0][0]
        for (ot,) in cached[1:]:
            if ot - prev > step_ms * 5:
                break
            prev = ot
        cursor = prev + 1

    expected = max(1, (end_ms - cursor) // step_ms)
    if cursor >= end_ms:
        return 0

    with requests.Session() as session, tqdm(total=expected, desc=f"{symbol} {interval:>3}", unit="bar") as pbar:
        while cursor < end_ms:
            params = {
                "symbol": symbol,
                "interval": interval,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 1000,
            }
            r = _get_with_retry(session, BINANCE_KLINES, params=params, pbar=pbar)
            rows = r.json()
            if not rows:
                break
            records = [
                (
                    symbol, interval, int(k[0]), int(k[6]),
                    float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])
                )
                for k in rows
            ]
            conn.executemany("INSERT OR REPLACE INTO candles VALUES (?,?,?,?,?,?,?,?,?)", records)
            conn.commit()
            total += len(records)
            pbar.update(len(records))
            cursor = int(rows[-1][0]) + 1
            if len(rows) < 1000:
                break
            time.sleep(0.15)
    return total


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()[:120]


def fetch_gdelt_news(conn: sqlite3.Connection, start_dt: datetime, end_dt: datetime) -> int:
    """Fetches timestamped crypto/macro headlines in 2-day chunks with a progress bar."""
    query = '(bitcoin OR crypto OR "federal reserve" OR "interest rate" OR inflation OR CPI) sourcelang:eng'
    cur = start_dt
    total = 0
    total_chunks = max(1, math.ceil((end_dt - start_dt).total_seconds() / (2 * 86400)))

    with tqdm(total=total_chunks, desc="GDELT News ", unit="chunk") as pbar:
        while cur < end_dt:
            nxt = min(cur + timedelta(days=2), end_dt)
            params = {
                "query": query,
                "mode": "ArtList",
                "maxrecords": 150,
                "format": "json",
                "startdatetime": cur.strftime("%Y%m%d%H%M%S"),
                "enddatetime": nxt.strftime("%Y%m%d%H%M%S"),
            }
            try:
                r = requests.get(GDELT_DOC, params=params, timeout=20)
                if r.status_code == 200 and r.text.strip().startswith("{"):
                    articles = r.json().get("articles", [])
                    records = []
                    for a in articles:
                        title = (a.get("title") or "").strip()
                        seen = a.get("seendate", "")
                        if not title or len(seen) < 15:
                            continue
                        dt = datetime.strptime(seen[:15], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
                        records.append((int(dt.timestamp() * 1000), _norm_title(title), title, a.get("domain", "")))
                    conn.executemany("INSERT OR IGNORE INTO news VALUES (?,?,?,?)", records)
                    conn.commit()
                    total += len(records)
            except Exception as e:
                pbar.write(f"[GDELT warn] {cur.date()}: {e}")
            pbar.set_postfix(articles=total)
            pbar.update(1)
            cur = nxt
            time.sleep(1.2)
    return total

def fetch_live_rss(conn: sqlite3.Connection) -> int:
    """Pulls live crypto news into the same SQLite table for Live Paper Mode."""
    records = []
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    for url in LIVE_RSS_FEEDS:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:25]:
                title = (entry.get("title") or "").strip()
                if not title:
                    continue
                if getattr(entry, "published_parsed", None):
                    dt = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
                    pub_ms = int(dt.timestamp() * 1000)
                else:
                    pub_ms = now_ms
                records.append((pub_ms, _norm_title(title), title, feed.feed.get("title", "rss")))
        except Exception as e:
            print(f"[RSS warn] {url}: {e}")
    conn.executemany("INSERT OR IGNORE INTO news VALUES (?,?,?,?)", records)
    conn.commit()
    return len(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--days", type=int, default=45, help="Days of history to download")
    parser.add_argument("--skip-news", action="store_true")
    args = parser.parse_args()

    conn = init_db()
    end_dt = datetime.now(timezone.utc)
    # Extra 220 days of 1d candles so EMA200 is always warmed up from day 1 of replay
    start_1d = end_dt - timedelta(days=args.days + 220)
    start_4h = end_dt - timedelta(days=args.days + 40)
    start_5m = end_dt - timedelta(days=args.days)

    print(f"Downloading {args.symbol} candles into {DB_PATH}...")
    n1d = fetch_klines(conn, args.symbol, "1d", int(start_1d.timestamp() * 1000), int(end_dt.timestamp() * 1000))
    n4h = fetch_klines(conn, args.symbol, "4h", int(start_4h.timestamp() * 1000), int(end_dt.timestamp() * 1000))
    n5m = fetch_klines(conn, args.symbol, "5m", int(start_5m.timestamp() * 1000), int(end_dt.timestamp() * 1000))
    print(f"Saved candles -> 1d: {n1d}, 4h: {n4h}, 5m: {n5m}")

    if not args.skip_news:
        news_days = min(args.days, 85)
        print(f"Downloading last {news_days} days of GDELT headlines...")
        nn = fetch_gdelt_news(conn, end_dt - timedelta(days=news_days), end_dt)
        print(f"Saved {nn} raw news headlines.")


if __name__ == "__main__":
    main()