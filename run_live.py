import asyncio
import time
from datetime import datetime, timezone
from pathlib import Path
import requests
import yaml

from etl.fetch_data import init_db, fetch_klines, fetch_live_rss
from core.preprocessor import build_trader_dossier
from core.broker import PaperBroker
from agents.adk_team import ADKTradingTeam
from run_replay import apply_decision

LIVE_TICKER = "https://data-api.binance.vision/api/v3/ticker/price"


def get_live_price(symbol: str) -> float:
    r = requests.get(LIVE_TICKER, params={"symbol": symbol}, timeout=10)
    r.raise_for_status()
    return float(r.json()["price"])


async def main():
    cfg = yaml.safe_load(Path("config.yaml").read_text())
    symbol = cfg["market"]["symbol"]
    max_calls = cfg["live"]["max_daily_llm_calls"]
    spike_pct = cfg["live"]["spike_trigger_pct"]

    mconn = init_db()
    broker = PaperBroker(Path("data/live_ledger.db"), cfg["market"]["starting_balance"], cfg["risk"], reset=False)
    team = ADKTradingTeam(cfg["llm"])

    last_4h_bucket = -1
    calls_today = 0
    current_day = datetime.now(timezone.utc).date()
    ref_price = get_live_price(symbol)
    last_atr = 0.0

    print(f"=== LIVE PAPER DAEMON STARTED ({symbol}) | Max LLM calls/day: {max_calls} ===")

    while True:
        try:
            now = datetime.now(timezone.utc)
            now_ms = int(now.timestamp() * 1000)

            if now.date() != current_day:
                current_day = now.date()
                calls_today = 0

            px = get_live_price(symbol)
            # 1. Pure Python 60s watchdog for SL/TP/Trailing (0 LLM calls)
            broker.step_bar(px, px, px, now_ms, last_atr)

            bucket_4h = now_ms // (4 * 3600 * 1000)
            is_4h_close = bucket_4h != last_4h_bucket
            is_spike = abs(px - ref_price) / max(ref_price, 1e-9) >= spike_pct

            if (is_4h_close or is_spike) and (calls_today + 2) <= max_calls:
                reason = "4H_CLOSE" if is_4h_close else "VOLATILITY_SPIKE"
                # Refresh recent candles + live RSS news
                fetch_klines(mconn, symbol, "1d", now_ms - 5 * 86400_000, now_ms)
                fetch_klines(mconn, symbol, "4h", now_ms - 3 * 86400_000, now_ms)
                fetch_live_rss(mconn)

                pkg = build_trader_dossier(
                    mconn, symbol, now_ms,
                    broker.get_open_position(),
                    broker.get_recent_trades(5),
                    broker.get_equity(px),
                    anonymize=False,
                    price_scale=1.0,
                )
                last_atr = pkg["raw_atr"]
                broker.log_equity(now_ms, px)

                dec_obj, digest = await team.decide(pkg["ta_dossier"], pkg["headlines"])
                calls_today += 2
                dec = dec_obj.model_dump()
                status = apply_decision(broker, symbol, dec, px, last_atr, now_ms)
                print(f"[{now.strftime('%Y-%m-%d %H:%M')} | {reason}] px={px:.1f} | eq=${broker.get_equity(px):.2f} | calls={calls_today}/{max_calls} | {status}")

                last_4h_bucket = bucket_4h
                ref_price = px

        except Exception as e:
            print(f"[Loop error] {e}")

        await asyncio.sleep(60)


if __name__ == "__main__":
    asyncio.run(main())