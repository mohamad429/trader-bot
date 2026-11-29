import argparse
import asyncio
import random
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from tqdm import tqdm

from core.preprocessor import build_trader_dossier
from core.portfolio_broker import PortfolioBroker
from core.baseline import dumb_baseline_decision
from agents.decision_gate import GeminiDecisionGate, STOP_ATR_MAP

MARKET_DB = Path("data/market.db")


def get_5m_bars(conn: sqlite3.Connection, symbol: str, start_ms: int, end_ms: int):
    return conn.execute(
        """
        SELECT close_time, open, high, low, close
        FROM candles
        WHERE symbol = ? AND interval = '5m' AND close_time > ? AND close_time <= ?
        ORDER BY close_time ASC
        """,
        (symbol, start_ms, end_ms),
    ).fetchall()


def pick_episodes(conn: sqlite3.Connection, symbols: list[str], days: int, n_episodes: int, mode: str, seed: int):
    mins, maxs = [], []
    for sym in symbols:
        row = conn.execute(
            "SELECT MIN(open_time), MAX(close_time) FROM candles WHERE symbol = ? AND interval = '5m'",
            (sym,),
        ).fetchone()
        if not row or not row[0]:
            raise RuntimeError(f"Missing 5m candles for {sym}. Run `uv run etl/fetch_multi.py --days 365` first!")
        mins.append(int(row[0]))
        maxs.append(int(row[1]))

    min_ts, max_ts = max(mins), min(maxs)
    win_ms = days * 24 * 3600 * 1000
    if mode == "latest":
        return [(max_ts - win_ms, max_ts, "latest")]

    candidates = []
    cur = min_ts
    while cur + win_ms <= max_ts:
        swings = []
        for sym in symbols:
            r = conn.execute(
                "SELECT MIN(low), MAX(high) FROM candles WHERE symbol=? AND interval='4h' AND open_time>=? AND close_time<=?",
                (sym, cur, cur + win_ms),
            ).fetchone()
            if r and r[0] and r[1]:
                swings.append((float(r[1]) - float(r[0])) / float(r[0]) * 100.0)
        if swings:
            candidates.append((cur, cur + win_ms, sum(swings) / len(swings)))
        cur += win_ms

    if not candidates:
        return [(max_ts - win_ms, max_ts, "latest")]

    if mode == "volatile":
        top = sorted(candidates, key=lambda x: x[2], reverse=True)[:n_episodes]
        return [(s, e, f"avg_swing_{sw:.1f}%") for s, e, sw in sorted(top)]

    rng = random.Random(seed)
    chosen = rng.sample(candidates, k=min(n_episodes, len(candidates)))
    return [(s, e, f"rand_swing_{sw:.1f}%") for s, e, sw in sorted(chosen)]


def _snapshot_positions(broker: PortfolioBroker, mark_prices: dict[str, float]) -> list[dict]:
    out = []
    for sym, pos in broker.get_open_positions().items():
        px = mark_prices.get(sym, pos["last_price"])
        mult = 1.0 if pos["side"] == "LONG" else -1.0
        unrl_usd = (px - pos["entry_price"]) * pos["qty"] * mult
        unrl_pct = ((px - pos["entry_price"]) / pos["entry_price"] * 100.0) * mult
        risk_usd = (
            max(0.0, (pos["entry_price"] - pos["stop_loss"]) * pos["qty"])
            if pos["side"] == "LONG"
            else max(0.0, (pos["stop_loss"] - pos["entry_price"]) * pos["qty"])
        )
        out.append({
            "symbol": sym,
            "side": pos["side"],
            "entry": pos["entry_price"],
            "mark": px,
            "sl": pos["stop_loss"],
            "tp": pos["take_profit"],
            "pnl_usd": unrl_usd + pos["realized_partial_pnl"],
            "pnl_pct": unrl_pct,
            "partial": bool(pos["partial_taken"]),
            "heat_usd": risk_usd,
        })
    return out


async def run_episode(
    mconn,
    cfg,
    symbols: list[str],
    start_ms: int,
    end_ms: int,
    label: str,
    step_hours: int,
    anonymize: bool,
    decisions_only: bool,
    max_llm: int,
    seed: int,
    gate: GeminiDecisionGate,
    team: Any,
    llm_budget: list[int],
    ep_index: int = 1,
    ep_total: int = 1,
    poll_open_without_news: bool = False,
    on_event: Optional[Callable[[dict], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    exec_interval: str = "4h",
) -> dict:
    start_bal = cfg["market"]["starting_balance"]
    risk_cfg = cfg["risk"]
    max_open_pos = int(risk_cfg.get("max_open_positions", 3))
    max_heat_pct = float(risk_cfg.get("max_portfolio_risk_pct", 0.06))
    step_ms = step_hours * 3600 * 1000
    total_steps = max(1, (end_ms - start_ms) // step_ms + 1)

    scales = {
        sym: (random.Random(seed + start_ms + i).uniform(0.18, 0.72) if anonymize else 1.0)
        for i, sym in enumerate(symbols)
    }

    ai_broker = PortfolioBroker(Path("data/port_ai.db"), start_bal, risk_cfg, reset=True)
    base_broker = PortfolioBroker(Path("data/port_base.db"), start_bal, risk_cfg, reset=True)

    s_dt = datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    e_dt = datetime.fromtimestamp(end_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")

    def emit(ev: dict):
        if on_event:
            on_event(ev)

    pbar = None
    if on_event is None:
        print(f"\n=== PORTFOLIO EPISODE [{label}]: {s_dt} -> {e_dt} | {len(symbols)} markets | step={step_hours}h ===")
        pbar = tqdm(total=total_steps, desc=f"Episode [{label}]", unit="step")
    else:
        emit({
            "type": "episode_start",
            "ep_index": ep_index,
            "ep_total": ep_total,
            "label": label,
            "start_dt": s_dt,
            "end_dt": e_dt,
            "total_steps": total_steps,
            "symbols": symbols,
        })

    def log_line(msg: str, level: str = "info"):
        if on_event:
            emit({"type": "log", "level": level, "msg": msg})
        elif pbar is not None:
            pbar.write(msg)
        else:
            print(msg)

    ts, prev_ts = start_ms, start_ms
    first_prices, last_prices, last_atrs = {}, {}, {sym: 0.0 for sym in symbols}
    d1_calls, llm_calls, skipped_calls = 0, 0, 0
    last_trade_id = 0
    step_idx = 0
    cancelled = False

    def flush_new_closed_trades():
        nonlocal last_trade_id
        cur = ai_broker.conn.execute("SELECT * FROM trades WHERE id > ? ORDER BY id ASC", (last_trade_id,))
        cols = [d[0] for d in cur.description]
        for row in cur.fetchall():
            tr = dict(zip(cols, row))
            last_trade_id = tr["id"]
            c_dt = datetime.fromtimestamp(tr["close_time"] / 1000, tz=timezone.utc).strftime("%m-%d %H:%M")
            emit({"type": "trade_close", "trade": tr, "dt": c_dt})
            sign = "+" if tr["pnl_usd"] >= 0 else ""
            log_line(
                f"[{c_dt}] EXIT {tr['symbol']} {tr['side']} ({tr['exit_reason']}) "
                f"@ {tr['exit_price']:.2f} | PnL={sign}${tr['pnl_usd']:.2f}",
                level="win" if tr["pnl_usd"] >= 0 else "loss",
            )

    try:
        while ts <= end_ms:
            if cancel_event and cancel_event.is_set():
                cancelled = True
                break

            # 1. Step 5m sub-candles for ALL open positions
            if ts > prev_ts:
                for sym in symbols:
                    if ai_broker.get_open_position(sym) or base_broker.get_open_position(sym):
                        for b_t, b_o, b_h, b_l, b_c in get_5m_bars(mconn, sym, prev_ts, ts):
                            ai_broker.step_bar(sym, b_o, b_h, b_l, b_c, b_t, last_atrs[sym])
                            base_broker.step_bar(sym, b_o, b_h, b_l, b_c, b_t, last_atrs[sym])
                flush_new_closed_trades()

            # 2. Build TA dossiers for all symbols (pure Python, 0 API calls)
            pkgs = {}
            for sym in symbols:
                try:
                    pkg = build_trader_dossier(
                        mconn, sym, ts,
                        ai_broker.get_open_position(sym),
                        ai_broker.get_recent_trades(5, symbol=sym),
                        ai_broker.get_equity(last_prices) if last_prices else start_bal,
                        anonymize=anonymize,
                        price_scale=scales[sym],
                        exec_interval=exec_interval,
                    )
                    pkgs[sym] = pkg
                    last_prices[sym] = pkg["raw_price"]
                    last_atrs[sym] = pkg["raw_atr"]
                    first_prices.setdefault(sym, pkg["raw_price"])
                except ValueError:
                    continue

            ai_eq = ai_broker.get_equity(last_prices) if last_prices else start_bal
            ai_broker.log_equity(ts, last_prices)
            base_broker.log_equity(ts, last_prices)

            # 3. Smart Decision-1 scan (pre-filter BEFORE spending TPM!)
            candidates = []
            dt_str = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
            open_positions = ai_broker.get_open_positions()
            slots_full = len(open_positions) >= max_open_pos
            max_heat_usd = ai_eq * max_heat_pct
            heat_full = (max_heat_usd - ai_broker.current_open_risk_usd()) < ai_eq * 0.008

            for sym, pkg in pkgs.items():
                if cancel_event and cancel_event.is_set():
                    cancelled = True
                    break

                h4 = pkg["ta_dossier"]["four_hour_context"]
                adx = float(h4.get("adx14", 25.0))
                rsi = float(h4.get("rsi14", 50.0))
                px_s = float(pkg["ta_dossier"]["current_price"])
                ema20_s, ema50_s = float(h4["ema20"]), float(h4["ema50"])
                d1_vs_ema50 = float(pkg["ta_dossier"]["daily_context"]["dist_from_ema50_pct"])
                dist_ema20_atr = abs(float(h4.get("dist_from_ema20_atr", 0.0)))
                can_long = (not (px_s < ema20_s and px_s < ema50_s)) and (d1_vs_ema50 >= -1.0)
                can_short = (not (px_s > ema20_s and px_s > ema50_s)) and (d1_vs_ema50 <= 1.0)
                open_pos = open_positions.get(sym)

                # Skip open trades unless there are fresh headlines (or --poll-open enabled)
                if open_pos and not poll_open_without_news and not pkg["headlines"]:
                    skipped_calls += 1
                    continue

                # Skip flat markets BEFORE calling D1 if chop, cooldown, full slots/heat, overextended, or no valid direction
                if not open_pos and (
                    adx < gate.adx_min
                    or ai_broker.in_cooldown(sym, ts)
                    or slots_full
                    or heat_full
                    or (sym in ai_broker.CRYPTO_CLUSTER and ai_broker.has_active_crypto_risk())
                    or (rsi > 84.0 or rsi < 16.0)
                    or dist_ema20_atr > 2.8
                    or not (can_long or can_short)
                ):
                    skipped_calls += 1
                    continue

                g = await asyncio.to_thread(
                    gate.evaluate, pkg["ta_dossier"], pkg["headlines"], pkg["raw_price"], pkg["raw_atr"]
                )
                if g.get("api_called", True):
                    d1_calls += 1
                else:
                    skipped_calls += 1

                sc = g["scorecard"]
                choice = sc.get("d1_choice", "hold")
                conf = float(sc.get("d1_conf", 0.0))
                s_qual = float(sc.get("setup_quality", 0.0))

                if open_pos and choice == "close_position" and conf >= 0.72:
                    ai_broker.close_position(sym, pkg["raw_price"], ts, "D1_CLOSE")
                    flush_new_closed_trades()
                    continue

                if not open_pos and choice in ("open_long", "open_short"):
                    if choice == "open_long" and not can_long:
                        log_line(f"[{dt_str}] GUARD skip {sym} LONG (4H/1D macro mismatch)", level="dim")
                        continue
                    if choice == "open_short" and not can_short:
                        log_line(f"[{dt_str}] GUARD skip {sym} SHORT (4H/1D macro mismatch)", level="dim")
                        continue

                    # Room-to-run guard: only skip if slamming directly into a MAJOR Daily S/R level (< 0.6 ATR)
                    d1_ctx = pkg["ta_dossier"]["daily_context"]
                    if choice == "open_long" and d1_ctx.get("major_resistances") and float(d1_ctx["major_resistances"][0]["dist_atr"]) < 0.6:
                        log_line(f"[{dt_str}] 1D-S/R skip {sym} LONG (major 1D resistance {d1_ctx['major_resistances'][0]['dist_atr']} ATR away)", level="dim")
                        continue
                    if choice == "open_short" and d1_ctx.get("major_supports") and float(d1_ctx["major_supports"][0]["dist_atr"]) < 0.6:
                        log_line(f"[{dt_str}] 1D-S/R skip {sym} SHORT (major 1D support {d1_ctx['major_supports'][0]['dist_atr']} ATR away)", level="dim")
                        continue

                    if conf >= gate.entry_conf_min and s_qual >= gate.min_setup_quality:
                        rank_score = conf * (1.0 + s_qual / 3.0) * (1.0 + min(adx, 50.0) / 50.0)
                        candidates.append((rank_score, sym, pkg, g, adx))
                    else:
                        log_line(
                            f"[{dt_str}] D1 filter skip {sym} {choice} (conf={conf:.2f}/{gate.entry_conf_min:.2f}, qual={s_qual:.2f}/{gate.min_setup_quality:.2f})",
                            level="dim",
                        )

            if cancelled:
                break

            # 4. Sort best candidates; escalate ONLY #1 to Senior LLM in hybrid mode
            candidates.sort(key=lambda x: x[0], reverse=True)
            for idx, (_, sym, pkg, g, adx) in enumerate(candidates):
                if cancel_event and cancel_event.is_set():
                    cancelled = True
                    break

                sc = g["scorecard"]
                raw_px, raw_atr = pkg["raw_price"], pkg["raw_atr"]
                use_llm = (not decisions_only) and (team is not None) and (idx == 0) and (llm_budget[0] < max_llm)

                if use_llm:
                    dec_obj, _ = await team.decide(pkg["ta_dossier"], g["filtered_headlines"], scorecard=sc)
                    if dec_obj.thesis.startswith("LLM fallback after retries:"):
                        log_line(f"[{dt_str}] LLM UNAVAIL {sym} -> fallback D1 ({dec_obj.thesis[:80]})", level="warn")
                        use_llm = False
                    else:
                        llm_calls += 1
                        llm_budget[0] += 1
                        meta = getattr(team, "last_meta", {}) or {}
                        m_tag = meta.get("model", "LLM")[:14]
                        s = scales[sym]
                        act = dec_obj.action
                        sl = dec_obj.stop_loss / s if dec_obj.stop_loss else 0.0
                        tp = dec_obj.take_profit / s if dec_obj.take_profit else 0.0
                        conf_int = dec_obj.confidence
                        thesis = f"{m_tag}: {dec_obj.thesis}"
                        high_conv = conf_int >= 75
                        tag = f"LLM({m_tag})"
                        if act == "HOLD":
                            log_line(f"[{dt_str}] {tag} VETO {sym} | {dec_obj.thesis[:100]}", level="dim")

                if not use_llm:
                    is_long = sc["d1_choice"] == "open_long"
                    act = "OPEN_LONG" if is_long else "OPEN_SHORT"
                    sl_mult = float(sc.get("sl_atr_mult", STOP_ATR_MAP.get(sc["stop_style"], 2.0)))
                    sl_dist = sl_mult * raw_atr
                    rr_mult = 3.5 if adx >= 28.0 else 2.6
                    sl = raw_px - sl_dist if is_long else raw_px + sl_dist
                    tp = raw_px + sl_dist * rr_mult if is_long else raw_px - sl_dist * rr_mult
                    conf_int = int(sc["d1_conf"] * 100)
                    thesis = (
                        f"D1 {act} (conf={sc['d1_conf']:.2f}, qual={sc.get('setup_quality', 0):.1f}, "
                        f"SL={sl_mult:.1f}ATR, {rr_mult}R)"
                    )
                    high_conv = False  # Reserve 3% risk strictly for Senior LLM confirmation
                    tag = "D1  "

                if act in ("OPEN_LONG", "OPEN_SHORT"):
                    ok, msg = ai_broker.open_position(
                        sym, act, raw_px, sl, tp, conf_int, raw_atr, ts, thesis, last_prices, high_conviction=high_conv
                    )
                    if ok:
                        log_line(
                            f"[{dt_str}] {tag} | eq=${ai_broker.get_equity(last_prices):.2f} | "
                            f"heat=${ai_broker.current_open_risk_usd():.1f} | {msg}",
                            level="open",
                        )
                    else:
                        log_line(f"[{dt_str}] {tag} REJECT {sym} | {msg}", level="warn" if use_llm else "dim")

            # 5. Dumb multi-asset baseline on exact same bar
            for sym, pkg in pkgs.items():
                b_pkg = build_trader_dossier(
                    mconn, sym, ts, base_broker.get_open_position(sym),
                    base_broker.get_recent_trades(5, symbol=sym), base_broker.get_equity(last_prices),
                    anonymize=False, price_scale=1.0,
                )
                b_dec = dumb_baseline_decision(b_pkg["ta_dossier"], pkg["raw_price"], pkg["raw_atr"])
                if b_dec["action"] in ("OPEN_LONG", "OPEN_SHORT"):
                    base_broker.open_position(
                        sym, b_dec["action"], pkg["raw_price"], b_dec["stop_loss"], b_dec["take_profit"],
                        b_dec["confidence"], pkg["raw_atr"], ts, b_dec["thesis"], last_prices
                    )

            step_idx += 1
            cur_eq = ai_broker.get_equity(last_prices) if last_prices else start_bal
            bh_now = (
                sum((last_prices[s] - first_prices[s]) / first_prices[s] * 100 for s in first_prices)
                / max(len(first_prices), 1)
                if first_prices else 0.0
            )
            base_now = (base_broker.get_equity(last_prices) - start_bal) / start_bal * 100.0 if last_prices else 0.0
            ai_now = (cur_eq - start_bal) / start_bal * 100.0

            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(dt=dt_str, eq=f"${cur_eq:.0f}", d1=d1_calls, skip=skipped_calls, llm=f"{llm_budget[0]}/{max_llm}")

            emit({
                "type": "tick",
                "step": step_idx,
                "total_steps": total_steps,
                "dt": dt_str,
                "equity": cur_eq,
                "start_bal": start_bal,
                "ai_pct": ai_now,
                "bh_pct": bh_now,
                "base_pct": base_now,
                "heat_usd": ai_broker.current_open_risk_usd(),
                "max_heat_usd": cur_eq * max_heat_pct,
                "max_positions": max_open_pos,
                "positions": _snapshot_positions(ai_broker, last_prices),
                "d1_calls": d1_calls,
                "skipped_calls": skipped_calls,
                "llm_calls": llm_budget[0],
                "max_llm": max_llm,
            })

            prev_ts = ts
            ts += step_ms

        # Close remaining positions at episode end
        for sym in list(ai_broker.get_open_positions().keys()):
            ai_broker.close_position(sym, last_prices[sym], min(ts, end_ms), "EPISODE_END")
        flush_new_closed_trades()
        for sym in list(base_broker.get_open_positions().keys()):
            base_broker.close_position(sym, last_prices[sym], min(ts, end_ms), "EPISODE_END")

        bh_basket = (
            sum((last_prices[s] - first_prices[s]) / first_prices[s] * 100 for s in first_prices)
            / max(len(first_prices), 1)
            if first_prices else 0.0
        )
        ai_m = ai_broker.get_metrics(start_bal, last_prices)
        base_m = base_broker.get_metrics(start_bal, last_prices)

        summary = {
            "label": label,
            "dates": f"{s_dt}..{e_dt}",
            "bh": round(bh_basket, 2),
            "base": base_m["return_pct"],
            "ai": ai_m["return_pct"],
            "trades": ai_m["trades"],
            "wr": ai_m["win_rate_pct"],
            "pf": ai_m["profit_factor"],
            "dd": ai_m["max_drawdown_pct"],
            "d1": d1_calls,
            "skipped": skipped_calls,
            "llm": llm_calls,
            "cancelled": cancelled,
        }

        if pbar is not None:
            pbar.close()
            print(
                f"-> Summary [{s_dt}..{e_dt}] | Basket B&H: {bh_basket:+.2f}% | Baseline: {base_m['return_pct']:+.2f}% ({base_m['trades']}t) | "
                f"AI: {ai_m['return_pct']:+.2f}% ({ai_m['trades']}t, WR={ai_m['win_rate_pct']}%, PF={ai_m['profit_factor']}, MaxDD={ai_m['max_drawdown_pct']}%) | "
                f"Calls: D1={d1_calls} (skipped {skipped_calls}), LLM={llm_calls}"
            )
        else:
            emit({"type": "episode_end", "summary": summary})

        return summary
    except InterruptedError:
        if pbar is not None:
            pbar.close()
        emit({"type": "log", "level": "warn", "msg": "Episode interrupted by user."})
        return {
            "label": label, "dates": f"{s_dt}..{e_dt}",
            "bh": 0.0, "base": 0.0, "ai": 0.0, "trades": 0, "wr": 0.0, "pf": 0.0, "dd": 0.0,
            "d1": d1_calls, "skipped": skipped_calls, "llm": llm_calls, "cancelled": True,
        }
    finally:
        ai_broker.close()
        base_broker.close()


async def main():
    from core.settings import load_config, to_legacy_cfg_dict
    from agents.llm_router import LLMRouter

    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=14)
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--mode", choices=["latest", "random", "volatile"], default="random")
    p.add_argument("--step-hours", type=int, default=12)
    p.add_argument("--anonymize", action="store_true")
    p.add_argument("--decisions-only", action="store_true")
    p.add_argument("--poll-open", action="store_true", help="Also poll D1 on open positions even without headlines")
    p.add_argument("--max-llm-calls", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exec-interval", choices=["15m", "1h", "4h"], default="4h")
    args = p.parse_args()

    app_cfg = load_config()
    cfg = to_legacy_cfg_dict(app_cfg)
    symbols = app_cfg.market.symbols
    mconn = sqlite3.connect(MARKET_DB)
    episodes = pick_episodes(mconn, symbols, args.days, args.episodes, args.mode, args.seed)

    gate = GeminiDecisionGate(cfg["decisions"])
    team = None if args.decisions_only else LLMRouter(app_cfg)
    llm_budget = [0]

    results = []
    for idx, (s_ms, e_ms, label) in enumerate(episodes, start=1):
        res = await run_episode(
            mconn, cfg, symbols, s_ms, e_ms, label, args.step_hours, args.anonymize,
            args.decisions_only, args.max_llm_calls, args.seed, gate, team, llm_budget,
            ep_index=idx, ep_total=len(episodes), poll_open_without_news=args.poll_open,
            exec_interval=args.exec_interval,
        )
        results.append(res)

    mconn.close()
    print("\n================ MULTI-ASSET PORTFOLIO AGGREGATE ================")
    print(f"Markets          : {', '.join(symbols)}")
    print(f"Episodes Tested  : {len(results)} x {args.days}d ({args.mode}, step={args.step_hours}h)")
    print(f"Avg Basket B&H   : {sum(r['bh'] for r in results)/len(results):+.2f}%")
    print(f"Avg Dumb Baseline: {sum(r['base'] for r in results)/len(results):+.2f}%")
    print(f"Avg AI Portfolio : {sum(r['ai'] for r in results)/len(results):+.2f}% | Total Trades={sum(r['trades'] for r in results)} | Avg MaxDD={sum(r['dd'] for r in results)/len(results):.2f}%")
    print(f"Total API Usage  : Decision-1 = {sum(r['d1'] for r in results)} (skipped {sum(r['skipped'] for r in results)}) | LLM = {sum(r['llm'] for r in results)} (cap={args.max_llm_calls})")


if __name__ == "__main__":
    asyncio.run(main())