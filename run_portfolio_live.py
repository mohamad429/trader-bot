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
from core.portfolio_broker import PortfolioBroker
from core.preprocessor import build_trader_dossier
from core.settings import load_config, to_legacy_cfg_dict
from etl.fetch_data import BINANCE_KLINES, fetch_klines, fetch_live_rss, init_db

LIVE_DB = Path("data/live_portfolio.db")
BINANCE_TICKER = "https://data-api.binance.vision/api/v3/ticker/price"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def fmt_ts(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


# ---------- Persistent Daemon State (survives restarts) ----------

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


# ---------- Optional Discord / Slack Webhook Alerts ----------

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


# ---------- Live Binance Data Helpers (closed candles only!) ----------

async def fetch_live_prices(client: httpx.AsyncClient, symbols: list[str]) -> dict[str, float]:
    prices: dict[str, float] = {}
    try:
        r = await client.get(
            BINANCE_TICKER,
            params={"symbols": json.dumps(symbols, separators=(",", ":"))},
            timeout=10.0,
        )
        if r.status_code == 200:
            for item in r.json():
                prices[item["symbol"]] = float(item["price"])
            if len(prices) == len(symbols):
                return prices
    except Exception:
        pass

    for sym in symbols:
        if sym in prices:
            continue
        r = await client.get(BINANCE_TICKER, params={"symbol": sym}, timeout=10.0)
        r.raise_for_status()
        prices[sym] = float(r.json()["price"])
    return prices


async def refresh_closed_klines(
    client: httpx.AsyncClient,
    mconn: sqlite3.Connection,
    symbol: str,
    interval: str,
    limit: int,
    now_ms: int,
) -> int:
    """Fetches latest bars from Binance and writes ONLY finalized closed candles."""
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


def ensure_warmup_history(mconn: sqlite3.Connection, symbols: list[str]):
    """Makes sure market.db has enough 1d/4h/5m history for EMA200 & ATR warmup."""
    end_dt = utc_now()
    end_ms = int(end_dt.timestamp() * 1000)
    for sym in symbols:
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
                f"  {sym:<9} {p['side']:<5} entry={p['entry_price']:.2f} mark={px:.2f} "
                f"SL={p['stop_loss']:.2f} TP={p['take_profit']:.2f} part={'Y' if p['partial_taken'] else 'N'} PnL={unrl:+.2f}"
            )

    print("\n--- RECENT CLOSED TRADES ---")
    if not trades:
        print("  (none)")
    else:
        for t in trades[-10:]:
            print(
                f"  {fmt_ts(t['close_time'])} | {t['symbol']:<9} {t['side']:<5} "
                f"{t['pnl_usd']:+7.2f} | {t['exit_reason']:<12} | {(t['thesis'] or '')[:70]}"
            )
    broker.close()



async def fetch_futures_context(client: httpx.AsyncClient, symbol: str) -> dict:
    """Fetches public Binance Perp funding rate & open interest (best-effort, 0 API key)."""
    out: dict = {}
    try:
        r = await client.get("https://fapi.binance.com/fapi/v1/premiumIndex", params={"symbol": symbol}, timeout=6.0)
        if r.status_code == 200:
            d = r.json()
            out["funding_rate_pct"] = round(float(d.get("lastFundingRate", 0.0)) * 100.0, 4)
    except Exception:
        pass
    try:
        r = await client.get(
            "https://fapi.binance.com/futures/data/openInterestHist",
            params={"symbol": symbol, "period": "4h", "limit": 7},
            timeout=6.0,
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


# ---------- Core 4H Evaluation Pass ----------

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
    exec_interval: str = "4h",
    skip_kline_refresh: bool = False,
):
    # Hot-reload app_config.json every cycle so UI model/risk edits apply live!
    app_cfg = load_config()
    legacy_cfg = to_legacy_cfg_dict(app_cfg)
    symbols = app_cfg.market.symbols
    risk_cfg = legacy_cfg["risk"]
    broker.cfg = risk_cfg

    # Daily LLM counter reset
    today_str = utc_now().strftime("%Y-%m-%d")
    if get_state(broker, "llm_day") != today_str:
        set_state(broker, "llm_day", today_str)
        set_state(broker, "llm_calls_today", "0")
    llm_today = int(get_state(broker, "llm_calls_today", "0"))

    # 1. Refresh closed 1d & 4h candles (parallel) + live RSS headlines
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
            jobs.append(_rf(sym, "1d", 5))
            jobs.append(_rf(sym, "4h", 12))
            if exec_interval != "4h":
                jobs.append(_rf(sym, exec_interval, 24))
        await asyncio.gather(*jobs)

    try:
        rss_n = await asyncio.to_thread(_fetch_rss_threadsafe)
    except Exception as e:
        rss_n = 0
        print(f"  [rss warn] {e}", flush=True)

    # 2. Build TA dossiers for all symbols
    pkgs = {}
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
            pkgs[sym] = pkg
            last_atrs[sym] = pkg["raw_atr"]
        except ValueError as e:
            print(f"  [dossier skip] {sym}: {e}", flush=True)

    eq = broker.get_equity(prices)
    broker.log_equity(now_ms, prices)
    dt_str = fmt_ts(now_ms)
    print(
        f"\n[{dt_str} | {reason}] eq=${eq:,.2f} | open={len(broker.get_open_positions())}/{risk_cfg['max_open_positions']} "
        f"| heat=${broker.current_open_risk_usd():.1f} | rss={rss_n} | llm_today={llm_today}/{max_daily_llm}",
        flush=True,
    )

    # Build BTC leader snapshot so altcoin LLM decisions know what BTC is doing
    btc_context = None
    if "BTCUSDT" in pkgs:
        bd1 = pkgs["BTCUSDT"]["ta_dossier"]["daily_context"]
        bh4 = pkgs["BTCUSDT"]["ta_dossier"]["four_hour_context"]
        btc_context = {
            "1d_regime": bd1["regime"],
            "1d_vs_ema50_pct": bd1["dist_from_ema50_pct"],
            "4h_trend_phase": bh4.get("trend_phase", bh4["regime"]),
            "4h_ret_24h_atr": bh4.get("ret_24h_atr", 0.0),
            "4h_adx": bh4["adx14"],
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

    max_open_pos = int(risk_cfg.get("max_open_positions", 3))
    max_heat_usd = eq * float(risk_cfg.get("max_portfolio_risk_pct", 0.06))
    open_positions = broker.get_open_positions()
    slots_full = len(open_positions) >= max_open_pos
    heat_full = (max_heat_usd - broker.current_open_risk_usd()) < eq * 0.008
    min_qual = float(getattr(gate, "min_setup_quality", 1.35))

    skipped_notes: list[str] = []
    d1_notes: list[str] = []
    llm_notes: list[str] = []
    action_notes: list[str] = []
    candidates = []
    for sym, pkg in pkgs.items():
        h4 = pkg["ta_dossier"]["four_hour_context"]
        d1_ctx = pkg["ta_dossier"]["daily_context"]
        adx = float(h4.get("adx14", 25.0))
        rsi = float(h4.get("rsi14", 50.0))
        px_s = float(pkg["ta_dossier"]["current_price"])
        ema20_s, ema50_s = float(h4["ema20"]), float(h4["ema50"])
        dist_ema20_atr = abs(float(h4.get("dist_from_ema20_atr", 0.0)))
        htf_bull = bool(pkg["ta_dossier"].get("htf_4h_context", {}).get("ema20_above_ema50", True))
        near_1d_sup = bool(d1_ctx.get("major_supports")) and float(d1_ctx["major_supports"][0]["dist_atr"]) <= 1.2
        near_1d_res = bool(d1_ctx.get("major_resistances")) and float(d1_ctx["major_resistances"][0]["dist_atr"]) <= 1.2
        near_loc_sup = bool(h4.get("local_supports")) and float(h4["local_supports"][0]["dist_atr"]) <= 1.2
        near_loc_res = bool(h4.get("local_resistances")) and float(h4["local_resistances"][0]["dist_atr"]) <= 1.2
        can_long = (px_s >= ema20_s or px_s >= ema50_s or htf_bull or near_1d_sup or near_loc_sup or rsi <= 32.0)
        can_short = (px_s <= ema20_s or px_s <= ema50_s or (not htf_bull) or near_1d_res or near_loc_res or rsi >= 68.0)
        open_pos = open_positions.get(sym)
        crypto_both_capped = (
            sym in broker.CRYPTO_CLUSTER
            and broker.has_active_crypto_risk("LONG")
            and broker.has_active_crypto_risk("SHORT")
        )

        if not open_pos and (
            adx < gate.adx_min
            or broker.in_cooldown(sym, now_ms)
            or slots_full
            or heat_full
            or crypto_both_capped
            or (rsi > 88.0 or rsi < 12.0)
            or dist_ema20_atr > 3.5
            or not (can_long or can_short)
        ):
            print(
                f"  [skip] {sym:<9} px={prices.get(sym, px_s):.2f} adx={adx:.1f} rsi={rsi:.1f} "
                f"phase={h4.get('trend_phase', h4['regime'])}",
                flush=True,
            )
            skipped_notes.append(f"{sym.replace('USDT','')}(ADX {adx:.0f})")
            continue

        # Evaluate both flat setups and open positions (for active MOVE_SL/CLOSE)

        live_px = prices.get(sym, pkg["raw_price"])
        g = await asyncio.to_thread(gate.evaluate, pkg["ta_dossier"], pkg["headlines"], live_px, pkg["raw_atr"])
        sc = g["scorecard"]
        choice = sc.get("d1_choice", "hold")
        conf = float(sc.get("d1_conf", 0.0))
        s_qual = float(sc.get("setup_quality", 0.0))

        print(
            f"  [D1  ] {sym:<9} px={live_px:.2f} -> {choice:<10} conf={conf:.2f} qual={s_qual:.2f} "
            f"phase={h4.get('trend_phase', h4['regime'])}",
            flush=True,
        )
        d1_notes.append(f"• {sym}: {choice} (c={conf:.2f}, q={s_qual:.2f})")

        if open_pos:
            if choice == "close_position" and conf >= 0.72:
                pnl = broker.close_position(sym, live_px, now_ms, "D1_CLOSE")
                msg = f"CLOSED {sym} by D1 @ {live_px:.2f} | PnL=${pnl:+.2f}"
                print(f"  >>> {msg}", flush=True)
                action_notes.append(f"• {msg}")
                await send_alert(webhook_url, f"D1 Early Exit: {sym}", msg)
                continue
            pos_view = pkg["ta_dossier"]["portfolio"]["open_position"] or {}
            unrl_pct = abs(float(pos_view.get("unrealized_pnl_pct", 0.0)))
            held_h = int((now_ms - open_pos["open_time"]) // 3_600_000)
            need_open_llm = (
                float(sc.get("event_risk_0_to_3", 0.0)) >= 1.5
                or choice == "close_position"
                or unrl_pct >= 1.2
                or (held_h > 0 and held_h % 3 == 0)
            )
            if need_open_llm and (not decisions_only) and (team is not None) and (llm_today < max_daily_llm):
                sc_open = dict(sc)
                if btc_context and sym != "BTCUSDT":
                    sc_open["btc_leader_context"] = btc_context
                fut = await fetch_futures_context(client, sym)
                if fut:
                    sc_open["perp_microstructure"] = fut
                dec_obj, _ = await team.decide(pkg["ta_dossier"], g["filtered_headlines"], scorecard=sc_open)
                if not dec_obj.thesis.startswith("LLM fallback after retries:"):
                    llm_today += 1
                    set_state(broker, "llm_calls_today", str(llm_today))
                    m_tag = (getattr(team, "last_meta", {}) or {}).get("model", "LLM")[:18]
                    llm_notes.append(f"• {sym} [OPEN] ({m_tag}): {dec_obj.action} ({dec_obj.confidence}%) — {dec_obj.thesis[:220]}")
                    if dec_obj.action == "CLOSE":
                        pnl = broker.close_position(sym, live_px, now_ms, "LLM_CLOSE")
                        msg = f"CLOSED {sym} by {m_tag} @ {live_px:.2f} | PnL=${pnl:+.2f}\n{dec_obj.thesis}"
                        print(f"  >>> {msg}", flush=True)
                        action_notes.append(f"• CLOSED {sym} @ {live_px:.2f} ({pnl:+.2f})")
                        await send_alert(webhook_url, f"LLM Exit: {sym}", msg)
                    elif dec_obj.action == "MOVE_SL" and dec_obj.stop_loss:
                        if broker.move_stop_loss(sym, dec_obj.stop_loss, live_px):
                            msg = f"SL tightened on {sym} -> {dec_obj.stop_loss:.2f} ({m_tag})\n{dec_obj.thesis}"
                            print(f"  >>> {msg}", flush=True)
                            action_notes.append(f"• SL moved {sym} -> {dec_obj.stop_loss:.2f}")
                            await send_alert(webhook_url, f"SL Moved: {sym}", msg)
                else:
                    llm_notes.append(f"• {sym} [OPEN]: LLM error ({dec_obj.thesis[:120]})")
            continue

        if not open_pos and choice in ("open_long", "open_short"):
            if (choice == "open_long" and not can_long) or (choice == "open_short" and not can_short):
                print(f"  [guard] {sym} {choice} blocked by intraday guard", flush=True)
                continue
            if sym in broker.CRYPTO_CLUSTER and broker.has_active_crypto_risk("LONG" if choice == "open_long" else "SHORT"):
                print(f"  [cluster] {sym} {choice} capped by max_crypto_same_side", flush=True)
                continue

            passes_gate = (conf >= gate.entry_conf_min and s_qual >= min_qual) or (conf >= 0.72 and s_qual >= 0.50)
            if passes_gate:
                rank_score = conf * (1.0 + s_qual / 3.0) * (1.0 + min(adx, 50.0) / 50.0)
                candidates.append((rank_score, sym, pkg, g, adx))

    # 3. Escalate best candidates to Senior LLM (in live mode, quota is tiny so vet all passing setups up to daily cap)
    candidates.sort(key=lambda x: x[0], reverse=True)
    llm_new_this_cycle = 0
    max_new_per_cycle = 3 if exec_interval == "1h" else 4
    for _, sym, pkg, g, adx in candidates:
        if len(broker.get_open_positions()) >= max_open_pos:
            break
        sc = dict(g["scorecard"])
        cand_side = "LONG" if sc["d1_choice"] == "open_long" else "SHORT"
        if sym in broker.CRYPTO_CLUSTER and broker.has_active_crypto_risk(cand_side):
            continue
        if btc_context and sym != "BTCUSDT":
            sc["btc_leader_context"] = btc_context
        fut = await fetch_futures_context(client, sym)
        if fut:
            sc["perp_microstructure"] = fut

        live_px = prices.get(sym, pkg["raw_price"])
        raw_atr = pkg["raw_atr"]
        if (not decisions_only) and (team is not None) and (llm_new_this_cycle >= max_new_per_cycle):
            break
        use_llm = (not decisions_only) and (team is not None) and (llm_today < max_daily_llm)

        if use_llm:
            dec_obj, _ = await team.decide(pkg["ta_dossier"], g["filtered_headlines"], scorecard=sc)
            if dec_obj.thesis.startswith("LLM fallback after retries:"):
                print(f"  [LLM UNAVAIL] {sym} -> falling back to D1 ({dec_obj.thesis[:80]})", flush=True)
                use_llm = False
            else:
                llm_today += 1
                llm_new_this_cycle += 1
                set_state(broker, "llm_calls_today", str(llm_today))
                meta = getattr(team, "last_meta", {}) or {}
                m_tag = meta.get("model", "LLM")[:18]
                act = dec_obj.action
                sl = dec_obj.stop_loss
                tp = dec_obj.take_profit
                conf_int = dec_obj.confidence
                thesis = f"{m_tag}: {dec_obj.thesis}"
                high_conv = (not flat_risk) and (conf_int >= 74)
                tag = f"LLM({m_tag})"
                if act == "HOLD":
                    print(f"  [{tag} VETO] {sym}: {dec_obj.thesis}", flush=True)
                fb_note = f" [fb: {'; '.join(team.last_errors)[:120]}]" if getattr(team, "last_errors", None) else ""
                llm_notes.append(f"• {sym} [NEW] ({m_tag}{fb_note}): {act} ({conf_int}%) — {dec_obj.thesis[:200]}")

        if not use_llm:
            is_long = sc["d1_choice"] == "open_long"
            act = "OPEN_LONG" if is_long else "OPEN_SHORT"
            sl_mult = float(sc.get("sl_atr_mult", STOP_ATR_MAP.get(sc["stop_style"], 1.7)))
            sl_dist = sl_mult * raw_atr
            rr_mult = 2.6 if adx >= 26.0 else 2.0
            sl = live_px - sl_dist if is_long else live_px + sl_dist
            tp = live_px + sl_dist * rr_mult if is_long else live_px - sl_dist * rr_mult
            conf_int = int(sc["d1_conf"] * 100)
            thesis = f"D1 {act} (conf={sc['d1_conf']:.2f}, qual={sc.get('setup_quality', 0):.2f}, SL={sl_mult:.1f}ATR, {rr_mult}R)"
            high_conv = False
            tag = "D1"

        if act in ("OPEN_LONG", "OPEN_SHORT"):
            ok, msg = broker.open_position(
                sym, act, live_px, sl, tp, conf_int, raw_atr, now_ms, thesis, prices, high_conviction=high_conv
            )
            print(f"  [{tag}] {msg}", flush=True)
            action_notes.append(f"• [{tag}] {msg}")
            if ok:
                await send_alert(webhook_url, f"OPEN {sym} ({tag})", f"{msg}\nThesis: {thesis}")

    eq_after = broker.get_equity(prices)
    ret_after = (eq_after - app_cfg.market.starting_balance) / max(app_cfg.market.starting_balance, 1e-9) * 100.0
    parts = [
        f"Eq: ${eq_after:,.2f} ({ret_after:+.2f}%) | Open: {len(broker.get_open_positions())}/{max_open_pos} | Heat: ${broker.current_open_risk_usd():.1f} | LLM: {llm_today}/{max_daily_llm}",
        "",
        "Actions:",
        *(action_notes if action_notes else ["• No trades opened or closed."]),
        "",
        "Model Thoughts:",
        *(llm_notes if llm_notes else ["• No setups reached LLM (all filtered/held by D1 & chop filter)."]),
        "",
        f"D1 Gate ({len(d1_notes)} scanned, {len(skipped_notes)} skipped):",
        *(d1_notes[:8] if d1_notes else ["• None (all markets in chop/guard filter)."]),
    ]
    if skipped_notes:
        parts.append(f"Skipped: {', '.join(skipped_notes)}")
    return "\n".join(parts)


# ---------- Main Live Loop ----------

async def run_daemon(args):
    app_cfg = load_config()
    symbols = app_cfg.market.symbols
    mconn = init_db()
    ensure_warmup_history(mconn, symbols)

    broker = PortfolioBroker(LIVE_DB, app_cfg.market.starting_balance, app_cfg.risk.model_dump(), reset=args.reset)
    init_live_state(broker)

    webhook_url = args.webhook_url or os.environ.get("TRADER_WEBHOOK_URL", "").strip()
    interval_ms = args.interval_hours * 3600 * 1000
    last_atrs: dict[str, float] = {sym: 0.0 for sym in symbols}

    # Track last logged trade id & partial-TP state so watchdog emits clean alerts
    row = broker.conn.execute("SELECT COALESCE(MAX(id), 0) FROM trades").fetchone()
    last_trade_id = int(row[0])
    known_partials = {s: bool(p["partial_taken"]) for s, p in broker.get_open_positions().items()}

    async with httpx.AsyncClient() as client:
        now_ms = int(utc_now().timestamp() * 1000)
        prices = await fetch_live_prices(client, symbols)

        # Warm up current ATRs immediately so watchdog trailing stops work from second 1
        for sym in symbols:
            await refresh_closed_klines(client, mconn, sym, "4h", 12, now_ms)
            try:
                pkg = build_trader_dossier(
                    mconn, sym, now_ms, broker.get_open_position(sym),
                    broker.get_recent_trades(5, symbol=sym), broker.get_equity(prices),
                )
                last_atrs[sym] = pkg["raw_atr"]
            except ValueError:
                pass

        ref_prices = dict(prices)
        last_bucket = int(get_state(broker, "last_eval_bucket", "-1"))
        last_watchdog_ms = int(get_state(broker, "last_watchdog_ms", str(now_ms)))

        chain_str = "D1-Only" if args.decisions_only else " -> ".join(
            f"{s.provider_id}/{s.model}" for s in app_cfg.model_chain
        )
        print(
            f"=== LIVE PORTFOLIO PAPER DAEMON STARTED ===\n"
            f"Markets  : {', '.join(symbols)}\n"
            f"Models   : {chain_str}\n"
            f"Cadence  : every {args.interval_hours}h close + 60s SL/TP/Trailing watchdog\n"
            f"Ledger   : {LIVE_DB} (Equity=${broker.get_equity(prices):,.2f})\n"
            f"Flat 2%  : {args.flat_risk} | Max LLM/day: {args.max_daily_llm}",
            flush=True,
        )

        if args.run_now:
            await run_decision_cycle(
                client, mconn, broker, prices, last_atrs, now_ms,
                reason="STARTUP", decisions_only=args.decisions_only,
                max_daily_llm=args.max_daily_llm, flat_risk=args.flat_risk,
                webhook_url=webhook_url,
            )
            last_bucket = now_ms // interval_ms
            set_state(broker, "last_eval_bucket", str(last_bucket))
            if args.once:
                broker.close()
                mconn.close()
                return

        try:
            while True:
                now = utc_now()
                now_ms = int(now.timestamp() * 1000)

                try:
                    app_cfg = load_config()
                    symbols = app_cfg.market.symbols
                    prices = await fetch_live_prices(client, symbols)

                    # 1. Watchdog: replay any missed 5m bars + live tick for ALL open positions
                    open_pos = broker.get_open_positions()
                    if open_pos:
                        for sym in list(open_pos.keys()):
                            await refresh_closed_klines(client, mconn, sym, "5m", 30, now_ms)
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

                        # Alert on newly hit partial TPs
                        for sym, pos in broker.get_open_positions().items():
                            if pos["partial_taken"] and not known_partials.get(sym, False):
                                known_partials[sym] = True
                                msg = f"{sym} {pos['side']} hit PARTIAL TP! SL shifted to {pos['stop_loss']:.2f}"
                                print(f"  [PARTIAL] {msg}", flush=True)
                                await send_alert(webhook_url, f"Partial TP: {sym}", msg)

                        # Alert on any newly closed trades
                        cur = broker.conn.execute("SELECT * FROM trades WHERE id > ? ORDER BY id ASC", (last_trade_id,))
                        cols = [d[0] for d in cur.description]
                        for r in cur.fetchall():
                            tr = dict(zip(cols, r))
                            last_trade_id = tr["id"]
                            known_partials.pop(tr["symbol"], None)
                            msg = (
                                f"EXIT {tr['symbol']} {tr['side']} ({tr['exit_reason']}) "
                                f"@ {tr['exit_price']:.2f} | PnL=${tr['pnl_usd']:+.2f} | Eq=${broker.get_equity(prices):,.2f}"
                            )
                            print(f"  [{fmt_ts(now_ms)}] {msg}", flush=True)
                            await send_alert(webhook_url, f"Trade Closed: {tr['symbol']}", msg)

                    last_watchdog_ms = now_ms
                    set_state(broker, "last_watchdog_ms", str(last_watchdog_ms))

                    # 2. Check 4H close (wait 25s past boundary so Binance finalizes the candle)
                    cur_bucket = now_ms // interval_ms
                    secs_into_bucket = (now_ms % interval_ms) / 1000.0
                    is_candle_close = (cur_bucket != last_bucket) and (secs_into_bucket >= 25.0)

                    # 3. Emergency spike check ONLY if holding an open trade
                    is_spike = any(
                        abs(prices.get(sym, ref_prices.get(sym, 0)) - ref_prices.get(sym, prices.get(sym, 1)))
                        / max(ref_prices.get(sym, 1.0), 1e-9) >= args.spike_pct
                        for sym in broker.get_open_positions().keys()
                    )

                    if is_candle_close or is_spike:
                        reason = f"{args.interval_hours}H_CLOSE" if is_candle_close else "SPIKE"
                        await run_decision_cycle(
                            client, mconn, broker, prices, last_atrs, now_ms,
                            reason=reason, decisions_only=args.decisions_only,
                            max_daily_llm=args.max_daily_llm, flat_risk=args.flat_risk,
                            webhook_url=webhook_url,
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
            "| Symbol | Side | Entry | Mark | SL | TP | Partial | PnL $ |",
            "|---|---|---:|---:|---:|---:|:---:|---:|",
        ]
        for sym, p in positions.items():
            px = prices.get(sym, p["last_price"])
            mult = 1.0 if p["side"] == "LONG" else -1.0
            unrl = (px - p["entry_price"]) * p["qty"] * mult + p["realized_partial_pnl"]
            lines.append(
                f"| `{sym}` | **{p['side']}** | {p['entry_price']:.2f} | {px:.2f} | {p['stop_loss']:.2f} | "
                f"{p['take_profit']:.2f} | {'✅' if p['partial_taken'] else '—'} | **{unrl:+.2f}** |"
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
            th = (t["thesis"] or "").replace("|", "/").replace("\n", " ")[:90]
            lines.append(
                f"| {fmt_ts(t['close_time'])} | `{t['symbol']}` | {t['side']} | {t['entry_price']:.2f} | "
                f"{t['exit_price']:.2f} | **{t['pnl_usd']:+.2f}** | `{t['exit_reason']}` | {th} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def run_ci_tick(args):
    """Stateless 1-shot run for GitHub Actions: syncs closed candles, replays missed 5m bars, runs 4H cycle."""
    app_cfg = load_config()
    symbols = app_cfg.market.symbols
    mconn = init_db()
    broker = PortfolioBroker(LIVE_DB, app_cfg.market.starting_balance, app_cfg.risk.model_dump(), reset=args.reset)
    init_live_state(broker)

    webhook_url = args.webhook_url or os.environ.get("TRADER_WEBHOOK_URL", "").strip()
    interval_ms = args.interval_hours * 3600 * 1000
    now_ms = int(utc_now().timestamp() * 1000)

    row = broker.conn.execute("SELECT COALESCE(MAX(id), 0) FROM trades").fetchone()
    last_trade_id = int(row[0])
    known_partials = {s: bool(p["partial_taken"]) for s, p in broker.get_open_positions().items()}
    last_watchdog_ms = int(get_state(broker, "last_watchdog_ms", str(now_ms - 6 * 3600 * 1000)))
    last_bucket = int(get_state(broker, "last_eval_bucket", "-1"))

    async with httpx.AsyncClient() as client:
        prices = await fetch_live_prices(client, symbols)
        last_atrs: dict[str, float] = {}

        # Fast parallel cloud bootstrap: on watchdog ticks, only fetch open positions!
        cur_bucket = now_ms // interval_ms
        is_scan = args.force or (cur_bucket != last_bucket)
        open_syms = list(broker.get_open_positions().keys())
        exec_iv = "1h" if args.interval_hours == 1 else "4h"
        fetch_syms = symbols if is_scan else open_syms

        sem = asyncio.Semaphore(8)
        async def _boot_rf(s, iv, lim):
            async with sem:
                await refresh_closed_klines(client, mconn, s, iv, lim, now_ms)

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

        for sym in fetch_syms:
            try:
                pkg = build_trader_dossier(
                    mconn, sym, now_ms, broker.get_open_position(sym),
                    broker.get_recent_trades(5, symbol=sym), broker.get_equity(prices),
                    exec_interval=exec_iv,
                )
                last_atrs[sym] = pkg["raw_atr"]
            except ValueError:
                last_atrs[sym] = 0.0

        # 1. Replay every closed 5m bar since previous CI run to catch exact SL/TP/partial fills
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
                    msg = f"{sym} {pos['side']} hit PARTIAL TP! SL -> {pos['stop_loss']:.2f}"
                    print(f"  [PARTIAL] {msg}", flush=True)
                    await send_alert(webhook_url, f"Partial TP: {sym}", msg)

            cur = broker.conn.execute("SELECT * FROM trades WHERE id > ? ORDER BY id ASC", (last_trade_id,))
            cols = [d[0] for d in cur.description]
            for r in cur.fetchall():
                tr = dict(zip(cols, r))
                msg = (
                    f"EXIT {tr['symbol']} {tr['side']} ({tr['exit_reason']}) "
                    f"@ {tr['exit_price']:.2f} | PnL=${tr['pnl_usd']:+.2f} | Eq=${broker.get_equity(prices):,.2f}"
                )
                print(f"  [CLOSE] {msg}", flush=True)
                await send_alert(webhook_url, f"Trade Closed: {tr['symbol']}", msg)

        set_state(broker, "last_watchdog_ms", str(now_ms))

        # 2. Run decision cycle (D1 + Senior LLM)
        if is_scan:
            cycle_summary = await run_decision_cycle(
                client, mconn, broker, prices, last_atrs, now_ms,
                reason=f"CI_{args.interval_hours}H",
                decisions_only=args.decisions_only,
                max_daily_llm=args.max_daily_llm,
                flat_risk=args.flat_risk,
                webhook_url=webhook_url,
                exec_interval=exec_iv,
                skip_kline_refresh=True,
            )
            set_state(broker, "last_eval_bucket", str(cur_bucket))
            summary_title = f"TraderBot {args.interval_hours}H Scan ({fmt_ts(now_ms)})"
            summary_body = cycle_summary
        else:
            broker.log_equity(now_ms, prices)
            print(f"[{fmt_ts(now_ms)}] Same {args.interval_hours}h bucket already evaluated; watchdog updated.", flush=True)
            eq_now = broker.get_equity(prices)
            ret_now = (eq_now - app_cfg.market.starting_balance) / max(app_cfg.market.starting_balance, 1e-9) * 100.0
            open_pos_now = broker.get_open_positions()
            pos_lines = []
            for s, pos in open_pos_now.items():
                px = prices.get(s, pos["last_price"])
                mult = 1.0 if pos["side"] == "LONG" else -1.0
                unrl = (px - pos["entry_price"]) * pos["qty"] * mult + pos["realized_partial_pnl"]
                pos_lines.append(f"• {s} {pos['side']} @ {pos['entry_price']:.2f} (mark {px:.2f}, PnL {unrl:+.2f})")
            next_ms = (cur_bucket + 1) * interval_ms
            summary_title = f"TraderBot Watchdog ({fmt_ts(now_ms)})"
            summary_body = "\n".join([
                f"Eq: ${eq_now:,.2f} ({ret_now:+.2f}%) | Open: {len(open_pos_now)}/{app_cfg.risk.max_open_positions} | Heat: ${broker.current_open_risk_usd():.1f}",
                *(pos_lines if pos_lines else ["• No open positions."]),
                f"Next {args.interval_hours}H AI scan after {fmt_ts(next_ms)}.",
            ])

        write_status_markdown(broker, prices, app_cfg.market.starting_balance)
        await send_alert(webhook_url, summary_title, summary_body)

    broker.close()
    mconn.close()


def main():
    p = argparse.ArgumentParser(description="Real-time Multi-Asset Paper Trading Daemon")
    p.add_argument("--status", action="store_true", help="Print live equity, open positions, and closed trades, then exit")
    p.add_argument("--run-now", action="store_true", help="Run a full D1+LLM evaluation immediately on startup")
    p.add_argument("--once", action="store_true", help="Exit after the --run-now check (great for smoke testing)")
    p.add_argument("--reset", action="store_true", help="Wipe data/live_portfolio.db and start fresh at starting_balance")
    p.add_argument("--interval-hours", type=int, default=4, help="Decision cadence in hours (default: 4)")
    p.add_argument("--poll-sec", type=int, default=60, help="Watchdog price check interval in seconds (default: 60)")
    p.add_argument("--spike-pct", type=float, default=0.025, help="Open-position emergency re-eval move threshold (default: 2.5%)")
    p.add_argument("--max-daily-llm", type=int, default=60, help="Safety cap on Senior LLM calls per UTC day")
    p.add_argument("--decisions-only", action="store_true", help="Run Decision-1 only (no Senior LLM)")
    p.add_argument("--flat-risk", action="store_true", default=False, help="Keep risk flat (disables high-conv 4.5% bump)")
    p.add_argument("--webhook-url", default="", help="Optional Discord or Slack webhook URL for trade alerts")
    p.add_argument("--ci-tick", action="store_true", help="Stateless one-shot mode for GitHub Actions cron")
    p.add_argument("--force", action="store_true", help="Force 4H decision pass even if same bucket (with --ci-tick)")
    p.add_argument("--test-alert", action="store_true", help="Send a test Telegram/webhook ping and exit")
    args = p.parse_args()

    if args.test_alert:
        asyncio.run(send_alert(args.webhook_url or os.environ.get("TRADER_WEBHOOK_URL", "").strip(), "TraderBot Test", "Telegram connection from GitHub Actions is working!"))
    elif args.status:
        asyncio.run(print_status())
    elif args.ci_tick:
        asyncio.run(run_ci_tick(args))
    else:
        asyncio.run(run_daemon(args))


if __name__ == "__main__":
    main()