import argparse
import asyncio
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
import httpx

from agents.decision_gate import GeminiDecisionGate, STOP_ATR_MAP
from agents.llm_router import LLMRouter
from core.portfolio_broker import PortfolioBroker, fmt_px
from core.preprocessor import build_trader_dossier
from core.settings import load_config, to_legacy_cfg_dict
from etl.fetch_data import BINANCE_KLINES, fetch_klines, fetch_live_rss, init_db

LIVE_DB = Path("data/live_portfolio.db")
BINANCE_TICKER = "https://data-api.binance.vision/api/v3/ticker/price"
KRAKEN_OHLC = "https://api.kraken.com/0/public/OHLC"
KRAKEN_TICKER = "https://api.kraken.com/0/public/Ticker"
XT_FAPI_KLINE = "https://fapi.xt.com/future/market/v1/public/q/kline"
XT_FAPI_TICKER = "https://fapi.xt.com/future/market/v1/public/q/ticker"
KRAKEN_SYMBOLS = {"GBPUSD", "USDJPY", "AUDUSD", "EURUSD", "USDCAD", "USDCHF"}
XT_PUBLIC_SYMBOLS = {"XAGUSDT", "XAUUSDT"}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def fmt_ts(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def symbol_venue(sym: str) -> str:
    s = sym.upper()
    if s in KRAKEN_SYMBOLS:
        return "kraken"
    if s in XT_PUBLIC_SYMBOLS:
        return "xt"
    return "binance"

def is_yahoo_symbol(sym: str) -> bool:
    return symbol_venue(sym) != "binance"


# ---------- Persistent Daemon State (survives stateless CI runs) ----------

def init_live_state(broker: PortfolioBroker):
    broker.conn.execute("""
        CREATE TABLE IF NOT EXISTS live_state (
            key TEXT PRIMARY KEY,
            val TEXT NOT NULL
        )
    """)
    broker.conn.commit()


def get_state(broker: PortfolioBroker, key: str, default: str = "") -> str:
    row = broker.conn.execute("SELECT val FROM live_state WHERE key = ?", (key,)).fetchone()
    return row[0] if row else default


def set_state(broker: PortfolioBroker, key: str, val: str):
    broker.conn.execute("INSERT OR REPLACE INTO live_state VALUES (?, ?)", (key, str(val)))
    broker.conn.commit()


# ---------- Optional Discord / Slack / Telegram Alerts ----------

async def send_alert(webhook_url: str, title: str, body: str):
    async with httpx.AsyncClient(timeout=10.0) as client:
        if webhook_url:
            text = f"**{title}**\n{body}"
            payload = {"content": text} if "discord.com" in webhook_url else {"text": text}
            try:
                await client.post(webhook_url, json=payload)
            except Exception as e:
                print(f"  [webhook warn] {e}", flush=True)

        tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        if tg_token and tg_chat:
            try:
                msg_text = f"{title}\n{body}".strip()
                if len(msg_text) > 3900:
                    msg_text = msg_text[:3885] + "\n...(truncated)"
                resp = await client.post(
                    f"https://api.telegram.org/bot{tg_token}/sendMessage",
                    json={"chat_id": tg_chat, "text": msg_text},
                )
                if resp.status_code != 200:
                    print(f"  [telegram error] {resp.status_code}: {resp.text}", flush=True)
                else:
                    print("  [telegram ok] Alert sent!", flush=True)
            except Exception as e:
                print(f"  [telegram warn] {e}", flush=True)


# ---------- Live Multi-Venue Data (Binance Vision + Kraken Forex + XT.com Public, 0 API keys!) ----------

KRAKEN_IV_MAP = {"5m": (5, 300_000), "15m": (15, 900_000), "1h": (60, 3_600_000), "4h": (240, 14_400_000), "1d": (1440, 86_400_000)}
STEP_MS_MAP = {"5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}


def _to_xt_symbol(symbol: str) -> str:
    s = symbol.lower()
    return s if "_" in s else s.replace("usdt", "_usdt")


async def fetch_live_prices(client: httpx.AsyncClient, symbols: list[str]) -> dict[str, float]:
    prices: dict[str, float] = {}
    bn_syms = [s for s in symbols if symbol_venue(s) == "binance"]
    kr_syms = [s for s in symbols if symbol_venue(s) == "kraken"]
    xt_syms = [s for s in symbols if symbol_venue(s) == "xt"]

    if bn_syms:
        try:
            r = await client.get(
                BINANCE_TICKER,
                params={"symbols": json.dumps(bn_syms, separators=(",", ":"))},
                timeout=10.0,
            )
            if r.status_code == 200:
                for item in r.json():
                    prices[item["symbol"]] = float(item["price"])
        except Exception:
            pass
        for sym in bn_syms:
            if sym in prices:
                continue
            try:
                r = await client.get(BINANCE_TICKER, params={"symbol": sym}, timeout=10.0)
                if r.status_code == 200:
                    prices[sym] = float(r.json()["price"])
            except Exception as e:
                print(f"  [binance price warn] {sym}: {e}", flush=True)

    for sym in kr_syms:
        try:
            r = await client.get(KRAKEN_TICKER, params={"pair": sym}, timeout=10.0)
            if r.status_code == 200:
                res = r.json().get("result") or {}
                if res:
                    first_val = next(iter(res.values()))
                    prices[sym] = float(first_val["c"][0])
        except Exception as e:
            print(f"  [kraken price warn] {sym}: {e}", flush=True)

    for sym in xt_syms:
        try:
            r = await client.get(XT_FAPI_TICKER, params={"symbol": _to_xt_symbol(sym)}, timeout=10.0)
            if r.status_code == 200:
                res = r.json().get("result") or {}
                if isinstance(res, dict) and res.get("c"):
                    prices[sym] = float(res["c"])
        except Exception as e:
            print(f"  [xt price warn] {sym}: {e}", flush=True)

    return prices


async def refresh_closed_klines(
    client: httpx.AsyncClient,
    mconn: sqlite3.Connection,
    symbol: str,
    interval: str,
    limit: int,
    now_ms: int,
) -> int:
    """Fetches latest finalized closed candles from Binance Vision, Kraken (Forex), or XT.com Public Futures."""
    venue = symbol_venue(symbol)
    if venue == "kraken":
        return await _refresh_kraken_klines(client, mconn, symbol, interval, now_ms)
    if venue == "xt":
        return await _refresh_xt_klines(client, mconn, symbol, interval, limit, now_ms)

    r = await client.get(
        BINANCE_KLINES,
        params={"symbol": symbol, "interval": interval, "limit": limit},
        timeout=15.0,
    )
    r.raise_for_status()
    records = []
    for k in r.json():
        close_time = int(k[6])
        if close_time <= now_ms:
            records.append((
                symbol, interval, int(k[0]), close_time,
                float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]),
            ))
    if records:
        mconn.executemany("INSERT OR REPLACE INTO candles VALUES (?,?,?,?,?,?,?,?,?)", records)
        mconn.commit()
    return len(records)


async def _refresh_kraken_klines(
    client: httpx.AsyncClient,
    mconn: sqlite3.Connection,
    symbol: str,
    interval: str,
    now_ms: int,
) -> int:
    k_iv, step_ms = KRAKEN_IV_MAP.get(interval, (60, 3_600_000))
    r = await client.get(KRAKEN_OHLC, params={"pair": symbol, "interval": k_iv}, timeout=15.0)
    if r.status_code != 200:
        print(f"  [kraken warn] {symbol} {interval}: HTTP {r.status_code}", flush=True)
        return 0
    payload = r.json()
    if payload.get("error"):
        print(f"  [kraken warn] {symbol} {interval}: {payload['error']}", flush=True)
        return 0
    res = payload.get("result") or {}
    bars = next((v for k, v in res.items() if k != "last" and isinstance(v, list)), [])
    records = []
    for row in bars:
        ot = int(row[0]) * 1000
        ct = ot + step_ms - 1
        if ct <= now_ms:
            records.append((
                symbol, interval, ot, ct,
                float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[6]),
            ))
    if records:
        mconn.executemany("INSERT OR REPLACE INTO candles VALUES (?,?,?,?,?,?,?,?,?)", records)
        mconn.commit()
    return len(records)


async def _refresh_xt_klines(
    client: httpx.AsyncClient,
    mconn: sqlite3.Connection,
    symbol: str,
    interval: str,
    limit: int,
    now_ms: int,
) -> int:
    step_ms = STEP_MS_MAP.get(interval, 3_600_000)
    r = await client.get(
        XT_FAPI_KLINE,
        params={"symbol": _to_xt_symbol(symbol), "interval": interval, "limit": min(limit, 500)},
        timeout=15.0,
    )
    if r.status_code != 200:
        print(f"  [xt warn] {symbol} {interval}: HTTP {r.status_code}", flush=True)
        return 0
    payload = r.json()
    bars = payload.get("result") or []
    records = []
    for row in bars:
        t_raw = int(row["t"])
        ot = t_raw if t_raw > 10_000_000_000 else t_raw * 1000
        ct = ot + step_ms - 1
        if ct <= now_ms:
            records.append((
                symbol, interval, ot, ct,
                float(row["o"]), float(row["h"]), float(row["l"]), float(row["c"]), float(row.get("a", 0.0)),
            ))
    if records:
        mconn.executemany("INSERT OR REPLACE INTO candles VALUES (?,?,?,?,?,?,?,?,?)", records)
        mconn.commit()
    return len(records)


def ensure_warmup_history(mconn: sqlite3.Connection, symbols: list[str]):
    end_dt = utc_now()
    end_ms = int(end_dt.timestamp() * 1000)
    for sym in symbols:
        if is_yahoo_symbol(sym):
            continue
        c1d = mconn.execute("SELECT COUNT(*) FROM candles WHERE symbol=? AND interval='1d'", (sym,)).fetchone()[0]
        c4h = mconn.execute("SELECT COUNT(*) FROM candles WHERE symbol=? AND interval='4h'", (sym,)).fetchone()[0]
        if c1d < 210:
            print(f"[warmup] Fetching 260d of 1d candles for {sym}...", flush=True)
            fetch_klines(mconn, sym, "1d", int((end_dt - timedelta(days=260)).timestamp() * 1000), end_ms)
        if c4h < 170:
            print(f"[warmup] Fetching 50d of 4h candles for {sym}...", flush=True)
            fetch_klines(mconn, sym, "4h", int((end_dt - timedelta(days=50)).timestamp() * 1000), end_ms)


def _fetch_rss_threadsafe() -> int:
    conn = init_db()
    try:
        return fetch_live_rss(conn)
    finally:
        conn.close()


async def fetch_futures_context(client: httpx.AsyncClient, symbol: str) -> dict:
    """Public Binance Perp funding rate & 24h OI change (Crypto USDT pairs only)."""
    if is_yahoo_symbol(symbol) or PortfolioBroker.asset_class(symbol) != "crypto":
        return {}
    out: dict = {}
    try:
        r = await client.get("https://fapi.binance.com/fapi/v1/premiumIndex", params={"symbol": symbol}, timeout=5.0)
        if r.status_code == 200:
            d = r.json()
            out["funding_rate_pct"] = round(float(d.get("lastFundingRate", 0.0)) * 100.0, 4)
    except Exception:
        pass
    try:
        r = await client.get(
            "https://fapi.binance.com/futures/data/openInterestHist",
            params={"symbol": symbol, "period": "4h", "limit": 7},
            timeout=5.0,
        )
        if r.status_code == 200:
            rows = r.json()
            if len(rows) >= 2:
                oi_now = float(rows[-1]["sumOpenInterestValue"])
                oi_prev = float(rows[0]["sumOpenInterestValue"])
                out["oi_change_24h_pct"] = round((oi_now - oi_prev) / max(oi_prev, 1e-9) * 100.0, 2)
    except Exception:
        pass
    return out


# ---------- Status Viewer (--status) ----------

async def print_status():
    app_cfg = load_config()
    symbols = app_cfg.market.symbols
    start_bal = app_cfg.market.starting_balance

    if not LIVE_DB.exists():
        print("No live paper ledger yet (data/live_portfolio.db). Start the daemon first!")
        return

    broker = PortfolioBroker(LIVE_DB, start_bal, app_cfg.risk.model_dump(), reset=False)
    async with httpx.AsyncClient() as client:
        prices = await fetch_live_prices(client, symbols)

    eq = broker.get_equity(prices)
    ret_pct = (eq - start_bal) / start_bal * 100.0
    m = broker.get_metrics(start_bal, prices)
    positions = broker.get_open_positions()
    trades = broker.get_recent_trades(15)

    print(f"\n=== LIVE PAPER PORTFOLIO ({utc_now().strftime('%Y-%m-%d %H:%M UTC')}) ===")
    print(f"Equity : ${eq:,.2f} ({ret_pct:+.2f}%) | Cash: ${broker.get_cash():,.2f} | Heat: ${broker.current_open_risk_usd():.1f}")
    print(f"Stats  : {m['trades']} trades | WR={m['win_rate_pct']}% | PF={m['profit_factor']} | MaxDD={m['max_drawdown_pct']}%")

    print("\n--- OPEN POSITIONS ---")
    if not positions:
        print("  (none)")
    else:
        for sym, p in positions.items():
            px = prices.get(sym, p["last_price"])
            mult = 1.0 if p["side"] == "LONG" else -1.0
            unrl = (px - p["entry_price"]) * p["qty"] * mult + p["realized_partial_pnl"]
            print(
                f"  {sym:<10} {p['side']:<5} entry={fmt_px(p['entry_price'])} mark={fmt_px(px)} "
                f"SL={fmt_px(p['stop_loss'])} TP={fmt_px(p['take_profit'])} part={'Y' if p['partial_taken'] else 'N'} PnL={unrl:+.2f}"
            )

    print("\n--- RECENT CLOSED TRADES ---")
    if not trades:
        print("  (none)")
    else:
        for t in trades[-10:]:
            print(
                f"  {fmt_ts(t['close_time'])} | {t['symbol']:<10} {t['side']:<5} "
                f"{t['pnl_usd']:+7.2f} | {t['exit_reason']:<12} | {(t['thesis'] or '')[:70]}"
            )
    broker.close()


# ---------- Core Two-Stage D1 + Long-Context Batch Desk Cycle ----------

async def run_decision_cycle(
    client: httpx.AsyncClient,
    mconn: sqlite3.Connection,
    broker: PortfolioBroker,
    prices: dict[str, float],
    last_atrs: dict[str, float],
    now_ms: int,
    reason: str,
    decisions_only: bool,
    max_daily_llm: int,
    flat_risk: bool,
    webhook_url: str,
    exec_interval: str = "1h",
    skip_kline_refresh: bool = False,
    d1_fallback_min_qual: float = 0.0,
) -> str:
    app_cfg = load_config()
    legacy_cfg = to_legacy_cfg_dict(app_cfg)
    symbols = app_cfg.market.symbols
    risk_cfg = legacy_cfg["risk"]
    broker.cfg = risk_cfg

    today_str = utc_now().strftime("%Y-%m-%d")
    if get_state(broker, "llm_day") != today_str:
        set_state(broker, "llm_day", today_str)
        set_state(broker, "llm_calls_today", "0")
    llm_today = int(get_state(broker, "llm_calls_today", "0"))

    # 1. Refresh closed candles (parallel) + live RSS headlines
    if not skip_kline_refresh:
        sem = asyncio.Semaphore(8)

        async def _rf(s, iv, lim):
            async with sem:
                try:
                    await refresh_closed_klines(client, mconn, s, iv, lim, now_ms)
                except Exception as e:
                    print(f"  [kline warn] {s} {iv}: {e}", flush=True)

        jobs = []
        for sym in symbols:
            jobs.append(_rf(sym, "1d", 10))
            jobs.append(_rf(sym, "4h", 16))
            if exec_interval != "4h":
                jobs.append(_rf(sym, exec_interval, 36))
        await asyncio.gather(*jobs)

    try:
        rss_n = await asyncio.to_thread(_fetch_rss_threadsafe)
    except Exception as e:
        rss_n = 0
        print(f"  [rss warn] {e}", flush=True)

    # 2. Build dossiers + filter stale/closed weekend markets + build Relative Strength Matrix
    pkgs = {}
    closed_markets: list[str] = []
    rs_rows: list[dict] = []
    stale_limit_ms = 5 * 3_600_000  # >5h old bar => TradFi weekend/holiday closure

    for sym in symbols:
        try:
            pkg = build_trader_dossier(
                mconn, sym, now_ms,
                broker.get_open_position(sym),
                broker.get_recent_trades(5, symbol=sym),
                broker.get_equity(prices),
                anonymize=False,
                price_scale=1.0,
                exec_interval=exec_interval,
            )
            if (now_ms - pkg["last_bar_close_ms"]) > stale_limit_ms and not broker.get_open_position(sym):
                closed_markets.append(sym)
                continue
            pkgs[sym] = pkg
            last_atrs[sym] = pkg["raw_atr"]
            ex = pkg["ta_dossier"]["four_hour_context"]
            rs_rows.append({
                "sym": sym,
                "cls": PortfolioBroker.asset_class(sym),
                "1h%": ex.get("ret_1h_pct", 0.0),
                "4h%": ex.get("ret_4h_pct", 0.0),
                "24h%": ex.get("ret_24h_pct", 0.0),
                "adx": ex["adx14"],
                "rsi": ex["rsi14"],
                "volX": ex.get("vol_ratio", 1.0),
                "phase": ex.get("trend_phase", ""),
            })
        except ValueError as e:
            print(f"  [dossier skip] {sym}: {e}", flush=True)

    rs_rows.sort(key=lambda r: r["24h%"], reverse=True)

    eq = broker.get_equity(prices)
    broker.log_equity(now_ms, prices)
    dt_str = fmt_ts(now_ms)
    max_open_pos = int(risk_cfg.get("max_open_positions", 4))
    max_heat_usd = eq * float(risk_cfg.get("max_portfolio_risk_pct", 0.09))
    print(
        f"\n[{dt_str} | {reason}] eq=${eq:,.2f} | open={len(broker.get_open_positions())}/{max_open_pos} "
        f"| heat=${broker.current_open_risk_usd():.1f}/${max_heat_usd:.0f} | markets={len(pkgs)} (closed={len(closed_markets)}) "
        f"| rss={rss_n} | llm_today={llm_today}/{max_daily_llm}",
        flush=True,
    )

    btc_context = None
    if "BTCUSDT" in pkgs:
        bd1 = pkgs["BTCUSDT"]["ta_dossier"]["daily_context"]
        bex = pkgs["BTCUSDT"]["ta_dossier"]["four_hour_context"]
        b4h = pkgs["BTCUSDT"]["ta_dossier"].get("htf_4h_context") or {}
        btc_context = {
            "1d_regime": bd1["regime"],
            "1d_vs_ema50_pct": bd1["dist_from_ema50_pct"],
            "4h_regime": b4h.get("regime", bex["regime"]),
            "exec_trend_phase": bex.get("trend_phase", bex["regime"]),
            "ret_24h_pct": bex.get("ret_24h_pct", 0.0),
            "exec_adx": bex["adx14"],
        }

    gate = GeminiDecisionGate(
        legacy_cfg["decisions"],
        log_cb=lambda m: print(f"  [D1] {m}", flush=True),
        use_cache=False,
    )
    team = None if decisions_only else LLMRouter(
        app_cfg,
        log_cb=lambda m: print(f"  [LLM] {m}", flush=True),
    )
    if team is not None:
        try:
            saved_cd = json.loads(get_state(broker, "llm_cooldowns", "{}") or "{}")
            team.load_cooldowns(saved_cd)
        except Exception:
            pass

    open_positions = broker.get_open_positions()
    slots_full = len(open_positions) >= max_open_pos
    heat_full = (max_heat_usd - broker.current_open_risk_usd()) < eq * 0.008

    skipped_notes: list[str] = []
    d1_notes: list[str] = []
    llm_notes: list[str] = []
    action_notes: list[str] = []

    # 3. Pre-filter flat symbols & run Stage-1 Wide Radar if >8 eligible flat markets
    flat_eligible: list[tuple[str, dict]] = []
    for sym, pkg in pkgs.items():
        if sym in open_positions:
            continue
        ex = pkg["ta_dossier"]["four_hour_context"]
        adx = float(ex.get("adx14", 25.0))
        rsi = float(ex.get("rsi14", 50.0))
        dist_ema20_atr = abs(float(ex.get("dist_from_ema20_atr", 0.0)))
        if (
            adx < gate.adx_min
            or broker.in_cooldown(sym, now_ms)
            or slots_full
            or heat_full
            or (rsi > 86.0 or rsi < 14.0)
            or dist_ema20_atr > 3.2
        ):
            skipped_notes.append(f"{sym.replace('USDT','')}(ADX {adx:.0f})")
            continue
        flat_eligible.append((sym, pkg))

    stage1_shortlist: list[tuple[str, dict]] = []
    if len(flat_eligible) > 8 and gate.enabled:
        radar_scored = []
        for sym, pkg in flat_eligible:
            try:
                q = await asyncio.to_thread(gate.quick_scan, pkg["ta_dossier"])
                sc1 = float(q["score"])
                if sc1 >= 0.20:
                    radar_scored.append((sc1, sym, pkg))
            except Exception as e:
                print(f"  [D1-S1 warn] {sym}: {e}", flush=True)
        radar_scored.sort(key=lambda x: x[0], reverse=True)
        stage1_shortlist = [(sym, pkg) for _, sym, pkg in radar_scored[:6]]
        print(
            f"  [D1 Stage-1 Radar] {len(flat_eligible)} eligible -> {len(stage1_shortlist)} shortlisted: "
            + ", ".join(f"{s}({sc:.2f})" for sc, s, _ in radar_scored[:8]),
            flush=True,
        )
    else:
        stage1_shortlist = flat_eligible

    # 4. Stage-2 Deep Decomposed D1 Evaluation on ALL open positions + Stage-1 shortlist
    stage2_syms = list(open_positions.keys()) + [s for s, _ in stage1_shortlist]
    open_for_batch: list[dict] = []
    candidates_ranked: list[tuple[float, str, dict, dict, float]] = []
    shared_headlines: list[str] = []

    for sym in stage2_syms:
        pkg = pkgs.get(sym)
        if not pkg:
            continue
        open_pos = open_positions.get(sym)
        live_px = prices.get(sym, pkg["raw_price"])
        ex = pkg["ta_dossier"]["four_hour_context"]
        adx = float(ex.get("adx14", 25.0))

        g = await asyncio.to_thread(gate.evaluate, pkg["ta_dossier"], pkg["headlines"], live_px, pkg["raw_atr"])
        sc = g["scorecard"]
        choice = sc.get("d1_choice", "hold")
        conf = float(sc.get("d1_conf", 0.0))
        s_qual = float(sc.get("setup_quality", 0.0))
        chase = float(sc.get("chase_risk", 0.0))
        playbook = sc.get("playbook", "unknown")

        for hl in g["filtered_headlines"]:
            if hl not in shared_headlines:
                shared_headlines.append(hl)

        print(
            f"  [D1-S2] {sym:<10} px={fmt_px(live_px)} -> {choice:<10} conf={conf:.2f} qual={s_qual:.2f} "
            f"chase={chase:.1f} pb={playbook}",
            flush=True,
        )
        d1_notes.append(f"• {sym}: {choice} (c={conf:.2f}, q={s_qual:.2f}, ch={chase:.1f})")

        if open_pos:
            # Always include open positions in the single batch desk review so Gemini manages the whole book!
            fut = await fetch_futures_context(client, sym)
            open_for_batch.append({
                "symbol": sym,
                "asset_class": PortfolioBroker.asset_class(sym),
                "position": pkg["ta_dossier"]["portfolio"]["open_position"],
                "ta_dossier": pkg["ta_dossier"],
                "decision_1_scorecard": sc,
                "perp_microstructure": fut,
                "exec_ohlcv_csv": pkg["exec_ohlcv_csv"],
                "htf4_ohlcv_csv": pkg["htf4_ohlcv_csv"],
            })
            # In pure D1-only mode, allow immediate D1 close/tighten
            if decisions_only:
                if choice == "close_position" and conf >= 0.76:
                    pnl = broker.close_position(sym, live_px, now_ms, "D1_CLOSE")
                    msg = f"CLOSED {sym} by D1 @ {fmt_px(live_px)} | PnL=${pnl:+.2f}"
                    action_notes.append(f"• {msg}")
                    await send_alert(webhook_url, f"D1 Early Exit: {sym}", msg)
                elif float(sc.get("tighten_stop", 0.0)) >= 0.70 and pkg["raw_atr"] > 0:
                    side = open_pos["side"]
                    new_sl = live_px - 0.9 * pkg["raw_atr"] if side == "LONG" else live_px + 0.9 * pkg["raw_atr"]
                    if broker.move_stop_loss(sym, new_sl, live_px):
                        action_notes.append(f"• [D1] Tightened SL {sym} -> {fmt_px(new_sl)}")
            continue

        if choice in ("open_long", "open_short") and sc.get("passes_confluence"):
            rank_score = conf * (1.0 + s_qual / 3.0) * (1.0 + min(adx, 50.0) / 50.0) / (1.0 + 0.35 * chase)
            candidates_ranked.append((rank_score, sym, pkg, g, adx))

    candidates_ranked.sort(key=lambda x: x[0], reverse=True)
    top_candidates = candidates_ranked[:8]

    # 5. Smart Wake-Up Gate: only spend an LLM request when actionable (saves 50%+ RPD!)
    last_llm_ms = int(get_state(broker, "last_llm_batch_ms", "0") or "0")
    open_needs_llm = any(
        op["decision_1_scorecard"].get("d1_choice") == "close_position"
        or float(op["decision_1_scorecard"].get("tighten_stop", 0.0)) >= 0.65
        or float(op["decision_1_scorecard"].get("event_risk_0_to_3", 0.0)) >= 2.0
        for op in open_for_batch
    )
    periodic_h = 2 if exec_interval == "15m" else 4
    open_periodic_due = bool(open_for_batch) and ((now_ms - last_llm_ms) >= periodic_h * 3_600_000)
    new_setup_ready = bool(top_candidates) and (not slots_full) and (not heat_full)
    should_call_llm = new_setup_ready or open_needs_llm or open_periodic_due

    if not decisions_only and team is not None and (top_candidates or open_for_batch) and not should_call_llm:
        llm_notes.append("• Skipped LLM (slots full or 0 new setups & open trades calm per D1; saving RPD).")
    elif not decisions_only and team is not None and should_call_llm:
        if llm_today >= max_daily_llm:
            llm_notes.append(f"• Daily LLM cap reached ({llm_today}/{max_daily_llm}); skipping batch call (fail-closed).")
        else:
            cand_packets = []
            for _, sym, pkg, g, _ in top_candidates:
                fut = await fetch_futures_context(client, sym)
                cand_packets.append({
                    "symbol": sym,
                    "asset_class": PortfolioBroker.asset_class(sym),
                    "ta_dossier": pkg["ta_dossier"],
                    "decision_1_scorecard": g["scorecard"],
                    "perp_microstructure": fut,
                    "exec_ohlcv_csv": pkg["exec_ohlcv_csv"],
                    "htf4_ohlcv_csv": pkg["htf4_ohlcv_csv"],
                })

            recent_journal = [
                {
                    "sym": t["symbol"],
                    "side": t["side"],
                    "pnl$": round(t["pnl_usd"], 2),
                    "reason": t["exit_reason"],
                    "thesis": (t["thesis"] or "")[:110],
                }
                for t in broker.get_recent_trades(15)
            ]
            avail_slots = max(0, max_open_pos - len(open_positions))

            decisions_map, all_failed = await team.decide_batch(
                candidates=cand_packets,
                headlines=shared_headlines,
                btc_context=btc_context,
                open_positions=open_for_batch,
                avail_slots=avail_slots,
                relative_strength=rs_rows,
                recent_trades=recent_journal,
            )
            set_state(broker, "llm_cooldowns", json.dumps(team.export_cooldowns()))

            if all_failed:
                # FAIL-CLOSED: never auto-execute raw D1 entries on LLM outage!
                err_str = "; ".join(team.last_errors)[:160]
                print(f"  [LLM BATCH FAILED -> FAIL-CLOSED HOLD] {err_str}", flush=True)
                llm_notes.append(f"• BATCH FAILED (fail-closed HOLD): {err_str}")
                # Still allow high-confidence D1 emergency close to protect open capital
                for op in open_for_batch:
                    sc_o = op["decision_1_scorecard"]
                    if sc_o.get("d1_choice") == "close_position" and float(sc_o.get("d1_conf", 0.0)) >= 0.78:
                        s_op = op["symbol"]
                        px_op = prices.get(s_op, pkgs[s_op]["raw_price"])
                        pnl = broker.close_position(s_op, px_op, now_ms, "D1_EMERG_CLOSE")
                        msg = f"EMERGENCY CLOSED {s_op} by D1 @ {fmt_px(px_op)} | PnL=${pnl:+.2f}"
                        action_notes.append(f"• {msg}")
                        await send_alert(webhook_url, f"D1 Emergency Exit: {s_op}", msg)
                # Optional high-bar A+ D1 fallback during global AI Studio 503 outages (disabled when 0.0)
                if d1_fallback_min_qual > 0.0:
                    for _, sym, pkg, g, adx in top_candidates[:2]:
                        if len(broker.get_open_positions()) >= max_open_pos:
                            break
                        sc_fb = g["scorecard"]
                        if (
                            float(sc_fb.get("setup_quality", 0.0)) >= d1_fallback_min_qual
                            and float(sc_fb.get("d1_conf", 0.0)) >= 0.72
                            and float(sc_fb.get("chase_risk", 3.0)) < 1.2
                        ):
                            live_px = prices.get(sym, pkg["raw_price"])
                            raw_atr = pkg["raw_atr"]
                            is_long = sc_fb["d1_choice"] == "open_long"
                            act = "OPEN_LONG" if is_long else "OPEN_SHORT"
                            sl_mult = float(sc_fb.get("sl_atr_mult", STOP_ATR_MAP.get(sc_fb["stop_style"], 1.7)))
                            sl_dist = sl_mult * raw_atr
                            rr_mult = 1.9 if sc_fb.get("playbook") == "liquidity_sweep" else 2.2
                            sl = live_px - sl_dist if is_long else live_px + sl_dist
                            tp = live_px + sl_dist * rr_mult if is_long else live_px - sl_dist * rr_mult
                            thesis = f"D1-A+ Fallback [{sc_fb.get('playbook')}] (c={sc_fb['d1_conf']:.2f}, q={sc_fb['setup_quality']:.2f}, ch={sc_fb['chase_risk']:.1f})"
                            ok, msg = broker.open_position(sym, act, live_px, sl, tp, int(sc_fb["d1_conf"] * 100), raw_atr, now_ms, thesis, prices, high_conviction=False)
                            action_notes.append(f"• [D1-A+] {msg}")
                            if ok:
                                await send_alert(webhook_url, f"OPEN {sym} (D1-A+ Fallback)", f"{msg}\nThesis: {thesis}")
            else:
                llm_today += 1
                set_state(broker, "llm_calls_today", str(llm_today))
                set_state(broker, "last_llm_batch_ms", str(now_ms))
                meta = getattr(team, "last_meta", {}) or {}
                m_tag = meta.get("model", "LLM")[:20]
                in_tok = meta.get("input_tokens", 0)
                fb_note = f" [fb: {'; '.join(team.last_errors)[:90]}]" if getattr(team, "last_errors", None) else ""
                llm_notes.append(f"• Desk Model: {m_tag} ({in_tok:,} in-tok, {meta.get('latency_ms', 0)}ms){fb_note}")

                # 5A. Process OPEN position management FIRST (frees slots & heat!)
                for op in open_for_batch:
                    sym = op["symbol"]
                    dec = decisions_map.get(sym)
                    if not dec:
                        continue
                    live_px = prices.get(sym, pkgs[sym]["raw_price"])
                    llm_notes.append(f"• {sym} [OPEN]: {dec.action} ({dec.confidence}%) — {dec.thesis[:180]}")
                    if dec.action == "CLOSE":
                        pnl = broker.close_position(sym, live_px, now_ms, "LLM_CLOSE")
                        msg = f"CLOSED {sym} by {m_tag} @ {fmt_px(live_px)} | PnL=${pnl:+.2f}\n{dec.thesis}"
                        print(f"  >>> {msg}", flush=True)
                        action_notes.append(f"• CLOSED {sym} @ {fmt_px(live_px)} (${pnl:+.2f})")
                        await send_alert(webhook_url, f"LLM Exit: {sym}", msg)
                    elif dec.action == "MOVE_SL" and dec.stop_loss:
                        if broker.move_stop_loss(sym, dec.stop_loss, live_px):
                            msg = f"SL tightened {sym} -> {fmt_px(dec.stop_loss)} ({m_tag})\n{dec.thesis}"
                            print(f"  >>> {msg}", flush=True)
                            action_notes.append(f"• SL moved {sym} -> {fmt_px(dec.stop_loss)}")
                            await send_alert(webhook_url, f"SL Moved: {sym}", msg)

                # 5B. Process NEW candidate approvals (sorted by LLM confidence!)
                new_picks = []
                for _, sym, pkg, g, _ in top_candidates:
                    dec = decisions_map.get(sym)
                    if not dec:
                        continue
                    llm_notes.append(f"• {sym} [NEW]: {dec.action} ({dec.confidence}%) — {dec.thesis[:180]}")
                    if dec.action in ("OPEN_LONG", "OPEN_SHORT"):
                        new_picks.append((dec.confidence, sym, pkg, dec))

                new_picks.sort(key=lambda x: x[0], reverse=True)
                for _, sym, pkg, dec in new_picks:
                    if len(broker.get_open_positions()) >= max_open_pos:
                        break
                    live_px = prices.get(sym, pkg["raw_price"])
                    raw_atr = pkg["raw_atr"]
                    thesis = f"{m_tag}: {dec.thesis}"
                    # Only bump to high-conv risk on genuinely high conviction (>=82)
                    high_conv = (not flat_risk) and (dec.confidence >= 82)
                    ok, msg = broker.open_position(
                        sym, dec.action, live_px, dec.stop_loss, dec.take_profit,
                        dec.confidence, raw_atr, now_ms, thesis, prices, high_conviction=high_conv
                    )
                    print(f"  [LLM({m_tag})] {msg}", flush=True)
                    action_notes.append(f"• [{m_tag}] {msg}")
                    if ok:
                        await send_alert(webhook_url, f"OPEN {sym} ({m_tag})", f"{msg}\nThesis: {thesis}")

    elif decisions_only:
        for _, sym, pkg, g, adx in top_candidates:
            if len(broker.get_open_positions()) >= max_open_pos:
                break
            sc = g["scorecard"]
            live_px = prices.get(sym, pkg["raw_price"])
            raw_atr = pkg["raw_atr"]
            is_long = sc["d1_choice"] == "open_long"
            act = "OPEN_LONG" if is_long else "OPEN_SHORT"
            sl_mult = float(sc.get("sl_atr_mult", STOP_ATR_MAP.get(sc["stop_style"], 1.7)))
            sl_dist = sl_mult * raw_atr
            rr_mult = 1.9 if sc.get("playbook") == "liquidity_sweep" else (2.8 if adx >= 26.0 else 2.2)
            sl = live_px - sl_dist if is_long else live_px + sl_dist
            tp = live_px + sl_dist * rr_mult if is_long else live_px - sl_dist * rr_mult
            conf_int = int(sc["d1_conf"] * 100)
            thesis = f"D1 {act} [{sc.get('playbook')}] (conf={sc['d1_conf']:.2f}, qual={sc.get('setup_quality', 0):.2f}, SL={sl_mult:.1f}ATR, {rr_mult}R)"
            ok, msg = broker.open_position(sym, act, live_px, sl, tp, conf_int, raw_atr, now_ms, thesis, prices, high_conviction=False)
            print(f"  [D1] {msg}", flush=True)
            action_notes.append(f"• [D1] {msg}")
            if ok:
                await send_alert(webhook_url, f"OPEN {sym} (D1)", f"{msg}\nThesis: {thesis}")

    eq_after = broker.get_equity(prices)
    ret_after = (eq_after - app_cfg.market.starting_balance) / max(app_cfg.market.starting_balance, 1e-9) * 100.0
    parts = [
        f"Eq: ${eq_after:,.2f} ({ret_after:+.2f}%) | Open: {len(broker.get_open_positions())}/{max_open_pos} | Heat: ${broker.current_open_risk_usd():.1f} | LLM: {llm_today}/{max_daily_llm}",
        "",
        "Actions:",
        *(action_notes if action_notes else ["• No trades opened or closed."]),
        "",
        "Portfolio Desk (Batch LLM):",
        *(llm_notes if llm_notes else ["• No setups reached LLM (all filtered by 2-stage D1 & chop filter)."]),
        "",
        f"D1 Stage-2 ({len(d1_notes)} deep-scanned, {len(skipped_notes)} pre-filtered, {len(closed_markets)} weekend-closed):",
        *(d1_notes[:10] if d1_notes else ["• None."]),
    ]
    if closed_markets:
        parts.append(f"Closed Markets: {', '.join(closed_markets)}")
    return "\n".join(parts)


# ---------- Status Dashboard Markdown ----------

def write_status_markdown(broker: PortfolioBroker, prices: dict[str, float], start_bal: float, out_path: Path = Path("LIVE_STATUS.md")):
    eq = broker.get_equity(prices)
    ret = (eq - start_bal) / max(start_bal, 1e-9) * 100.0
    m = broker.get_metrics(start_bal, prices)
    positions = broker.get_open_positions()
    trades = broker.get_recent_trades(20)[::-1]

    lines = [
        "# Live Paper Portfolio Status",
        f"**Updated:** `{utc_now().strftime('%Y-%m-%d %H:%M UTC')}`",
        "",
        "| Equity | Return | Cash | Open Heat | Trades | Win Rate | Profit Factor | Max DD |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **${eq:,.2f}** | **{ret:+.2f}%** | ${broker.get_cash():,.2f} | ${broker.current_open_risk_usd():.1f} | {m['trades']} | {m['win_rate_pct']}% | {m['profit_factor']} | {m['max_drawdown_pct']}% |",
        "",
        "## Open Positions",
    ]
    if not positions:
        lines.append("_No open positions._")
    else:
        lines += [
            "| Symbol | Class | Side | Entry | Mark | SL | TP | Partial | PnL $ |",
            "|---|---|---|---:|---:|---:|---:|:---:|---:|",
        ]
        for sym, p in positions.items():
            px = prices.get(sym, p["last_price"])
            mult = 1.0 if p["side"] == "LONG" else -1.0
            unrl = (px - p["entry_price"]) * p["qty"] * mult + p["realized_partial_pnl"]
            lines.append(
                f"| `{sym}` | {PortfolioBroker.asset_class(sym)} | **{p['side']}** | {fmt_px(p['entry_price'])} | {fmt_px(px)} | "
                f"{fmt_px(p['stop_loss'])} | {fmt_px(p['take_profit'])} | {'✅' if p['partial_taken'] else '—'} | **{unrl:+.2f}** |"
            )

    lines += ["", "## Recent Closed Trades"]
    if not trades:
        lines.append("_No closed trades yet._")
    else:
        lines += [
            "| Closed (UTC) | Symbol | Side | Entry | Exit | PnL $ | Reason | Thesis |",
            "|---|---|---|---:|---:|---:|---|---|",
        ]
        for t in trades:
            th = (t["thesis"] or "").replace("|", "/").replace("\n", " ")[:95]
            lines.append(
                f"| {fmt_ts(t['close_time'])} | `{t['symbol']}` | {t['side']} | {fmt_px(t['entry_price'])} | "
                f"{fmt_px(t['exit_price'])} | **{t['pnl_usd']:+.2f}** | `{t['exit_reason']}` | {th} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------- Stateless CI Tick (GitHub Actions / cron-job.org) ----------

async def run_ci_tick(args):
    app_cfg = load_config()
    legacy_cfg = to_legacy_cfg_dict(app_cfg)
    symbols = app_cfg.market.symbols
    mconn = init_db()
    broker = PortfolioBroker(LIVE_DB, app_cfg.market.starting_balance, app_cfg.risk.model_dump(), reset=args.reset)
    init_live_state(broker)

    webhook_url = args.webhook_url or os.environ.get("TRADER_WEBHOOK_URL", "").strip()
    interval_ms = (args.interval_minutes * 60_000) if args.interval_minutes else (args.interval_hours * 3_600_000)
    exec_iv = "15m" if interval_ms <= 900_000 else ("1h" if interval_ms <= 3_600_000 else "4h")
    now_ms = int(utc_now().timestamp() * 1000)

    row = broker.conn.execute("SELECT COALESCE(MAX(id), 0) FROM trades").fetchone()
    last_trade_id = int(row[0])
    known_partials = {s: bool(p["partial_taken"]) for s, p in broker.get_open_positions().items()}
    last_watchdog_ms = int(get_state(broker, "last_watchdog_ms", str(now_ms - 6 * 3600 * 1000)))
    last_bucket = int(get_state(broker, "last_eval_bucket", "-1"))

    async with httpx.AsyncClient() as client:
        prices = await fetch_live_prices(client, symbols)
        last_atrs: dict[str, float] = {}

        cur_bucket = now_ms // interval_ms
        is_scan = args.force or (cur_bucket != last_bucket)
        open_syms = list(broker.get_open_positions().keys())
        fetch_syms = list(dict.fromkeys((symbols if is_scan else []) + open_syms))

        sem = asyncio.Semaphore(8)

        async def _boot_rf(s, iv, lim):
            async with sem:
                try:
                    await refresh_closed_klines(client, mconn, s, iv, lim, now_ms)
                except Exception as e:
                    print(f"  [boot warn] {s} {iv}: {e}", flush=True)

        boot_jobs = []
        for sym in fetch_syms:
            boot_jobs.append(_boot_rf(sym, "1d", 260))
            boot_jobs.append(_boot_rf(sym, "4h", 220))
            if exec_iv != "4h":
                boot_jobs.append(_boot_rf(sym, exec_iv, 220))
        for sym in open_syms:
            boot_jobs.append(_boot_rf(sym, "5m", 150))
        if boot_jobs:
            await asyncio.gather(*boot_jobs)

        open_pkgs = {}
        for sym in fetch_syms:
            try:
                pkg = build_trader_dossier(
                    mconn, sym, now_ms, broker.get_open_position(sym),
                    broker.get_recent_trades(5, symbol=sym), broker.get_equity(prices),
                    exec_interval=exec_iv,
                )
                last_atrs[sym] = pkg["raw_atr"]
                if sym in open_syms:
                    open_pkgs[sym] = pkg
            except ValueError:
                last_atrs[sym] = 0.0

        # 1. Replay every closed 5m bar since previous CI run for exact SL/TP/partial fills
        if broker.get_open_positions():
            for sym in list(broker.get_open_positions().keys()):
                bars = mconn.execute(
                    """
                    SELECT close_time, open, high, low, close FROM candles
                    WHERE symbol=? AND interval='5m' AND close_time > ? AND close_time <= ?
                    ORDER BY close_time ASC
                    """,
                    (sym, last_watchdog_ms, now_ms),
                ).fetchall()
                for bt, bo, bh, bl, bc in bars:
                    broker.step_bar(sym, bo, bh, bl, bc, bt, last_atrs.get(sym, 0.0))
                px = prices.get(sym)
                if px is not None:
                    broker.step_bar(sym, px, px, px, px, now_ms, last_atrs.get(sym, 0.0))

            for sym, pos in broker.get_open_positions().items():
                if pos["partial_taken"] and not known_partials.get(sym, False):
                    msg = f"{sym} {pos['side']} hit PARTIAL TP! SL -> {fmt_px(pos['stop_loss'])}"
                    print(f"  [PARTIAL] {msg}", flush=True)
                    await send_alert(webhook_url, f"Partial TP: {sym}", msg)

            cur = broker.conn.execute("SELECT * FROM trades WHERE id > ? ORDER BY id ASC", (last_trade_id,))
            cols = [d[0] for d in cur.description]
            for r in cur.fetchall():
                tr = dict(zip(cols, r))
                msg = (
                    f"EXIT {tr['symbol']} {tr['side']} ({tr['exit_reason']}) "
                    f"@ {fmt_px(tr['exit_price'])} | PnL=${tr['pnl_usd']:+.2f} | Eq=${broker.get_equity(prices):,.2f}"
                )
                print(f"  [CLOSE] {msg}", flush=True)
                await send_alert(webhook_url, f"Trade Closed: {tr['symbol']}", msg)

        set_state(broker, "last_watchdog_ms", str(now_ms))

        # 2. Full Scan OR Active D1 Watchdog on open positions
        cadence_label = f"{args.interval_minutes}m" if args.interval_minutes else f"{args.interval_hours}H"
        if is_scan:
            cycle_summary = await run_decision_cycle(
                client, mconn, broker, prices, last_atrs, now_ms,
                reason=f"CI_{cadence_label}",
                decisions_only=args.decisions_only,
                max_daily_llm=args.max_daily_llm,
                flat_risk=args.flat_risk,
                webhook_url=webhook_url,
                exec_interval=exec_iv,
                skip_kline_refresh=True,
                d1_fallback_min_qual=args.d1_fallback_min_qual,
            )
            set_state(broker, "last_eval_bucket", str(cur_bucket))
            summary_title = f"TraderBot {cadence_label} Desk ({fmt_ts(now_ms)})"
            summary_body = cycle_summary
        else:
            # Free D1 active watchdog on open positions between main scans!
            wd_actions: list[str] = []
            open_pos_now = broker.get_open_positions()
            if open_pos_now and legacy_cfg["decisions"].get("enabled", True):
                try:
                    wd_gate = GeminiDecisionGate(legacy_cfg["decisions"], log_cb=lambda m: print(f"  [WD-D1] {m}", flush=True), use_cache=False)
                    for sym, pos in list(open_pos_now.items()):
                        pkg = open_pkgs.get(sym)
                        if not pkg:
                            continue
                        px = prices.get(sym, pkg["raw_price"])
                        g = await asyncio.to_thread(wd_gate.evaluate, pkg["ta_dossier"], pkg["headlines"], px, pkg["raw_atr"])
                        sc = g["scorecard"]
                        if sc.get("d1_choice") == "close_position" and float(sc.get("d1_conf", 0.0)) >= 0.78:
                            pnl = broker.close_position(sym, px, now_ms, "WD_D1_CLOSE")
                            wd_actions.append(f"• [WD-D1] CLOSED {sym} @ {fmt_px(px)} (${pnl:+.2f})")
                        elif float(sc.get("tighten_stop", 0.0)) >= 0.72 and pkg["raw_atr"] > 0:
                            mult = 1.0 if pos["side"] == "LONG" else -1.0
                            r_gain = (px - pos["entry_price"]) * mult / max(pos["r_dist"], 1e-9)
                            if r_gain >= 0.6:
                                new_sl = px - 0.9 * pkg["raw_atr"] if pos["side"] == "LONG" else px + 0.9 * pkg["raw_atr"]
                                if broker.move_stop_loss(sym, new_sl, px):
                                    wd_actions.append(f"• [WD-D1] Tightened SL {sym} -> {fmt_px(new_sl)}")
                except Exception as e:
                    print(f"  [WD-D1 warn] {e}", flush=True)

            broker.log_equity(now_ms, prices)
            eq_now = broker.get_equity(prices)
            ret_now = (eq_now - app_cfg.market.starting_balance) / max(app_cfg.market.starting_balance, 1e-9) * 100.0
            open_pos_now = broker.get_open_positions()
            pos_lines = []
            for s, pos in open_pos_now.items():
                px = prices.get(s, pos["last_price"])
                mult = 1.0 if pos["side"] == "LONG" else -1.0
                unrl = (px - pos["entry_price"]) * pos["qty"] * mult + pos["realized_partial_pnl"]
                pos_lines.append(f"• {s} {pos['side']} @ {fmt_px(pos['entry_price'])} (mark {fmt_px(px)}, PnL {unrl:+.2f})")
            next_ms = (cur_bucket + 1) * interval_ms
            summary_title = f"TraderBot Watchdog ({fmt_ts(now_ms)})"
            summary_body = "\n".join([
                f"Eq: ${eq_now:,.2f} ({ret_now:+.2f}%) | Open: {len(open_pos_now)}/{app_cfg.risk.max_open_positions} | Heat: ${broker.current_open_risk_usd():.1f}",
                *(wd_actions if wd_actions else []),
                *(pos_lines if pos_lines else ["• No open positions."]),
                f"Next {cadence_label} AI scan after {fmt_ts(next_ms)}.",
            ])

        write_status_markdown(broker, prices, app_cfg.market.starting_balance)
        await send_alert(webhook_url, summary_title, summary_body)

    broker.close()
    mconn.close()


# ---------- Persistent Local Daemon ----------

async def run_daemon(args):
    app_cfg = load_config()
    symbols = app_cfg.market.symbols
    mconn = init_db()
    ensure_warmup_history(mconn, symbols)

    broker = PortfolioBroker(LIVE_DB, app_cfg.market.starting_balance, app_cfg.risk.model_dump(), reset=args.reset)
    init_live_state(broker)

    webhook_url = args.webhook_url or os.environ.get("TRADER_WEBHOOK_URL", "").strip()
    interval_ms = (args.interval_minutes * 60_000) if args.interval_minutes else (args.interval_hours * 3_600_000)
    exec_iv = "15m" if interval_ms <= 900_000 else ("1h" if interval_ms <= 3_600_000 else "4h")
    last_atrs: dict[str, float] = {sym: 0.0 for sym in symbols}

    row = broker.conn.execute("SELECT COALESCE(MAX(id), 0) FROM trades").fetchone()
    last_trade_id = int(row[0])
    known_partials = {s: bool(p["partial_taken"]) for s, p in broker.get_open_positions().items()}

    async with httpx.AsyncClient() as client:
        now_ms = int(utc_now().timestamp() * 1000)
        prices = await fetch_live_prices(client, symbols)

        for sym in symbols:
            try:
                await refresh_closed_klines(client, mconn, sym, exec_iv, 120, now_ms)
                await refresh_closed_klines(client, mconn, sym, "4h", 120, now_ms)
                await refresh_closed_klines(client, mconn, sym, "1d", 220, now_ms)
                pkg = build_trader_dossier(
                    mconn, sym, now_ms, broker.get_open_position(sym),
                    broker.get_recent_trades(5, symbol=sym), broker.get_equity(prices),
                    exec_interval=exec_iv,
                )
                last_atrs[sym] = pkg["raw_atr"]
            except Exception:
                pass

        ref_prices = dict(prices)
        last_bucket = int(get_state(broker, "last_eval_bucket", "-1"))
        last_watchdog_ms = int(get_state(broker, "last_watchdog_ms", str(now_ms)))

        print(f"=== LIVE PORTFOLIO DAEMON STARTED ({len(symbols)} markets, exec={exec_iv}) ===", flush=True)

        if args.run_now:
            await run_decision_cycle(
                client, mconn, broker, prices, last_atrs, now_ms,
                reason="STARTUP", decisions_only=args.decisions_only,
                max_daily_llm=args.max_daily_llm, flat_risk=args.flat_risk,
                webhook_url=webhook_url, exec_interval=exec_iv,
            )
            last_bucket = now_ms // interval_ms
            set_state(broker, "last_eval_bucket", str(last_bucket))
            if args.once:
                broker.close()
                mconn.close()
                return

        try:
            while True:
                now_ms = int(utc_now().timestamp() * 1000)
                try:
                    app_cfg = load_config()
                    symbols = app_cfg.market.symbols
                    prices = await fetch_live_prices(client, symbols)

                    open_pos = broker.get_open_positions()
                    if open_pos:
                        for sym in list(open_pos.keys()):
                            await refresh_closed_klines(client, mconn, sym, "5m", 30, now_ms)
                            bars = mconn.execute(
                                "SELECT close_time, open, high, low, close FROM candles WHERE symbol=? AND interval='5m' AND close_time > ? AND close_time <= ? ORDER BY close_time ASC",
                                (sym, last_watchdog_ms, now_ms),
                            ).fetchall()
                            for bt, bo, bh, bl, bc in bars:
                                broker.step_bar(sym, bo, bh, bl, bc, bt, last_atrs.get(sym, 0.0))
                            px = prices.get(sym)
                            if px is not None:
                                broker.step_bar(sym, px, px, px, px, now_ms, last_atrs.get(sym, 0.0))

                        for sym, pos in broker.get_open_positions().items():
                            if pos["partial_taken"] and not known_partials.get(sym, False):
                                known_partials[sym] = True
                                await send_alert(webhook_url, f"Partial TP: {sym}", f"{sym} {pos['side']} hit PARTIAL TP! SL -> {fmt_px(pos['stop_loss'])}")

                        cur = broker.conn.execute("SELECT * FROM trades WHERE id > ? ORDER BY id ASC", (last_trade_id,))
                        cols = [d[0] for d in cur.description]
                        for r in cur.fetchall():
                            tr = dict(zip(cols, r))
                            last_trade_id = tr["id"]
                            known_partials.pop(tr["symbol"], None)
                            await send_alert(
                                webhook_url,
                                f"Trade Closed: {tr['symbol']}",
                                f"EXIT {tr['symbol']} {tr['side']} ({tr['exit_reason']}) @ {fmt_px(tr['exit_price'])} | PnL=${tr['pnl_usd']:+.2f}",
                            )

                    last_watchdog_ms = now_ms
                    set_state(broker, "last_watchdog_ms", str(last_watchdog_ms))

                    cur_bucket = now_ms // interval_ms
                    secs_into_bucket = (now_ms % interval_ms) / 1000.0
                    is_candle_close = (cur_bucket != last_bucket) and (secs_into_bucket >= 25.0)
                    is_spike = any(
                        abs(prices.get(sym, ref_prices.get(sym, 0)) - ref_prices.get(sym, prices.get(sym, 1)))
                        / max(ref_prices.get(sym, 1.0), 1e-9) >= args.spike_pct
                        for sym in broker.get_open_positions().keys()
                    )

                    if is_candle_close or is_spike:
                        await run_decision_cycle(
                            client, mconn, broker, prices, last_atrs, now_ms,
                            reason="CLOSE" if is_candle_close else "SPIKE",
                            decisions_only=args.decisions_only,
                            max_daily_llm=args.max_daily_llm,
                            flat_risk=args.flat_risk,
                            webhook_url=webhook_url,
                            exec_interval=exec_iv,
                        )
                        ref_prices = dict(prices)
                        known_partials = {s: bool(p["partial_taken"]) for s, p in broker.get_open_positions().items()}
                        if is_candle_close:
                            last_bucket = cur_bucket
                            set_state(broker, "last_eval_bucket", str(last_bucket))
                except Exception as e:
                    print(f"[{fmt_ts(now_ms)} | loop error] {type(e).__name__}: {e}", flush=True)
                await asyncio.sleep(args.poll_sec)
        except (KeyboardInterrupt, asyncio.CancelledError):
            print("\nShutting down live paper daemon cleanly...", flush=True)
        finally:
            broker.close()
            mconn.close()


def main():
    p = argparse.ArgumentParser(description="Real-time Multi-Asset Paper Trading Daemon (Crypto + Forex + Metals)")
    p.add_argument("--status", action="store_true")
    p.add_argument("--run-now", action="store_true")
    p.add_argument("--once", action="store_true")
    p.add_argument("--reset", action="store_true")
    p.add_argument("--interval-hours", type=int, default=1, help="Decision cadence in hours (default: 1)")
    p.add_argument("--interval-minutes", type=int, default=0, help="Optional cadence in minutes (e.g. 15 or 30; overrides --interval-hours)")
    p.add_argument("--poll-sec", type=int, default=60)
    p.add_argument("--spike-pct", type=float, default=0.025)
    p.add_argument("--max-daily-llm", type=int, default=24)
    p.add_argument("--decisions-only", action="store_true")
    p.add_argument("--d1-fallback-min-qual", type=float, default=0.0, help="If >0, allow A+ D1 setups (qual>=val, conf>=0.72, chase<1.2) during global LLM 503 storms")
    p.add_argument("--flat-risk", action="store_true", default=False)
    p.add_argument("--webhook-url", default="")
    p.add_argument("--ci-tick", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--test-alert", action="store_true")
    args = p.parse_args()

    if args.test_alert:
        asyncio.run(send_alert(args.webhook_url or os.environ.get("TRADER_WEBHOOK_URL", "").strip(), "TraderBot Test", "Telegram connection is working!"))
    elif args.status:
        asyncio.run(print_status())
    elif args.ci_tick:
        asyncio.run(run_ci_tick(args))
    else:
        asyncio.run(run_daemon(args))


if __name__ == "__main__":
    main()
