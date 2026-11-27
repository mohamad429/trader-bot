import argparse
import asyncio
import json
import random
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
import yaml

from core.preprocessor import build_trader_dossier
from core.broker import PaperBroker
from core.baseline import dumb_baseline_decision
from agents.decision_gate import GeminiDecisionGate
from agents.adk_team import ADKTradingTeam

MARKET_DB = Path("data/market.db")


def get_5m_bars(conn: sqlite3.Connection, symbol: str, start_ms: int, end_ms: int):
    return conn.execute(
        """
        SELECT close_time, high, low, close
        FROM candles
        WHERE symbol = ? AND interval = '5m' AND close_time > ? AND close_time <= ?
        ORDER BY close_time ASC
        """,
        (symbol, start_ms, end_ms),
    ).fetchall()


def pick_episodes(conn: sqlite3.Connection, symbol: str, days: int, n_episodes: int, mode: str, seed: int) -> list[tuple[int, int, str]]:
    """Picks contiguous multi-day episodes: 'latest', 'random', or 'volatile' (top movers across the year)."""
    row = conn.execute(
        "SELECT MIN(open_time), MAX(close_time) FROM candles WHERE symbol = ? AND interval = '5m'",
        (symbol,),
    ).fetchone()
    if not row or not row[0]:
        raise RuntimeError("No 5m candles found. Run `uv run etl/fetch_data.py --symbol BTCUSDT --days 365 --skip-news` first!")

    min_5m, max_5m = int(row[0]), int(row[1])
    win_ms = days * 24 * 3600 * 1000
    if mode == "latest":
        return [(max_5m - win_ms, max_5m, "latest")]

    # Build non-overlapping candidate windows across the full archive
    candidates = []
    cur = min_5m
    while cur + win_ms <= max_5m:
        pxs = conn.execute(
            "SELECT MIN(low), MAX(high), open, close FROM candles WHERE symbol=? AND interval='4h' AND open_time>=? AND close_time<=?",
            (symbol, cur, cur + win_ms),
        ).fetchone()
        if pxs and pxs[0] and pxs[1]:
            lo, hi = float(pxs[0]), float(pxs[1])
            swing_pct = (hi - lo) / lo * 100.0
            candidates.append((cur, cur + win_ms, swing_pct))
        cur += win_ms

    if not candidates:
        return [(max_5m - win_ms, max_5m, "latest")]

    if mode == "volatile":
        # Pick the highest-swing windows across the archive!
        top = sorted(candidates, key=lambda x: x[2], reverse=True)[:n_episodes]
        return [(s, e, f"volatile_swing_{sw:.1f}%") for s, e, sw in sorted(top)]

    rng = random.Random(seed)
    chosen = rng.sample(candidates, k=min(n_episodes, len(candidates)))
    return [(s, e, f"random_swing_{sw:.1f}%") for s, e, sw in sorted(chosen)]


def apply_decision(broker: PaperBroker, symbol: str, dec: dict, raw_price: float, raw_atr: float, ts: int) -> str:
    act = dec["action"]
    if act in ("OPEN_LONG", "OPEN_SHORT"):
        _, msg = broker.open_position(
            symbol, act, raw_price, dec["stop_loss"], dec["take_profit"],
            dec["confidence"], raw_atr, ts, dec["thesis"]
        )
        return msg
    if act == "CLOSE":
        pnl = broker.close_position(raw_price, ts, "AI_CLOSE")
        return f"CLOSED by AI (PnL=${pnl:.2f})" if pnl is not None else "HOLD (no open pos)"
    if act == "MOVE_SL":
        ok = broker.move_stop_loss(dec["stop_loss"], raw_price)
        return f"SL tightened -> {dec['stop_loss']:.2f}" if ok else "MOVE_SL ignored"
    return f"HOLD ({dec['thesis'][:85]})"


async def run_episode(
    mconn, cfg, start_ms: int, end_ms: int, label: str,
    step_hours: int, anonymize: bool, decisions_only: bool, max_neon: int, seed: int,
    gate: GeminiDecisionGate, team: ADKTradingTeam | None, neon_budget: list[int]
) -> dict:
    symbol = cfg["market"]["symbol"]
    start_bal = cfg["market"]["starting_balance"]
    step_ms = step_hours * 3600 * 1000
    scale = random.Random(seed + start_ms).uniform(0.18, 0.72) if anonymize else 1.0

    ai_broker = PaperBroker(Path("data/replay_ai.db"), start_bal, cfg["risk"], reset=True)
    base_broker = PaperBroker(Path("data/replay_base.db"), start_bal, cfg["risk"], reset=True)

    s_dt = datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    e_dt = datetime.fromtimestamp(end_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    print(f"\n=== EPISODE [{label}]: {s_dt} -> {e_dt} | step={step_hours}h | mode={'DECISIONS-ONLY' if decisions_only else 'HYBRID(D1+NEON)'} ===")

    ts, prev_ts = start_ms, start_ms
    first_price, last_price, last_atr = None, None, 0.0
    d1_calls, neon_calls = 0, 0

    while ts <= end_ms:
        if ts > prev_ts:
            for b_time, b_hi, b_lo, b_close in get_5m_bars(mconn, symbol, prev_ts, ts):
                ai_broker.step_bar(b_hi, b_lo, b_close, b_time, last_atr)
                base_broker.step_bar(b_hi, b_lo, b_close, b_time, last_atr)

        pkg = build_trader_dossier(
            mconn, symbol, ts,
            ai_broker.get_open_position(),
            ai_broker.get_recent_trades(5),
            ai_broker.get_equity(last_price) if last_price else start_bal,
            anonymize=anonymize,
            price_scale=scale,
        )
        raw_price, last_atr = pkg["raw_price"], pkg["raw_atr"]
        first_price = first_price or raw_price
        last_price = raw_price
        ai_broker.log_equity(ts, raw_price)
        base_broker.log_equity(ts, raw_price)

        # 1. Free System-1 Decision pass (10k/day free!)
        g = gate.evaluate(pkg["ta_dossier"], pkg["headlines"], raw_price, last_atr)
        d1_calls += 1

        if decisions_only or not g["should_escalate"] or neon_budget[0] >= max_neon or team is None:
            ai_dec = g["standalone_decision"]
            tag = "D1  "
        else:
            # Escalate ONLY top setups to Neon (while respecting hard --max-neon-calls ceiling)
            dec_obj, _ = await team.decide(pkg["ta_dossier"], g["filtered_headlines"])
            neon_calls += 1
            neon_budget[0] += 1
            ai_dec = {
                "action": dec_obj.action,
                "stop_loss": dec_obj.stop_loss / scale if dec_obj.stop_loss else 0.0,
                "take_profit": dec_obj.take_profit / scale if dec_obj.take_profit else 0.0,
                "confidence": dec_obj.confidence,
                "thesis": dec_obj.thesis,
            }
            tag = "NEON"

        status = apply_decision(ai_broker, symbol, ai_dec, raw_price, last_atr, ts)

        # 2. Dumb baseline on exact same bar
        base_pkg = build_trader_dossier(
            mconn, symbol, ts, base_broker.get_open_position(),
            base_broker.get_recent_trades(5), base_broker.get_equity(raw_price),
            anonymize=False, price_scale=1.0,
        )
        apply_decision(base_broker, symbol, dumb_baseline_decision(base_pkg["ta_dossier"], raw_price, last_atr), raw_price, last_atr, ts)

        dt_str = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        print(f"[{dt_str}] {tag} | px={raw_price:.1f} | eq=${ai_broker.get_equity(raw_price):.2f} | {status}")

        prev_ts = ts
        ts += step_ms

    # Close any lingering open trade at episode end so realized metrics include it
    ai_broker.close_position(last_price, end_ms, "EPISODE_END")
    base_broker.close_position(last_price, end_ms, "EPISODE_END")

    bh_ret = (last_price - first_price) / first_price * 100
    ai_m = ai_broker.get_metrics(start_bal, last_price)
    base_m = base_broker.get_metrics(start_bal, last_price)
    
    print(f"-> Summary [{s_dt}..{e_dt}] | B&H: {bh_ret:+.2f}% | Baseline: {base_m['return_pct']:+.2f}% ({base_m['trades']}t) | AI: {ai_m['return_pct']:+.2f}% ({ai_m['trades']}t, WR={ai_m['win_rate_pct']}%, MaxDD={ai_m['max_drawdown_pct']}%) | Calls: D1={d1_calls}, Neon={neon_calls}")
    ai_broker.conn.close()
    base_broker.conn.close()
    return {"bh": bh_ret, "base": base_m["return_pct"], "ai": ai_m["return_pct"], "trades": ai_m["trades"], "d1": d1_calls, "neon": neon_calls}

async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=14)
    p.add_argument("--episodes", type=int, default=4, help="Number of windows to sample")
    p.add_argument("--mode", choices=["latest", "random", "volatile"], default="volatile")
    p.add_argument("--step-hours", type=int, default=12)
    p.add_argument("--anonymize", action="store_true")
    p.add_argument("--decisions-only", action="store_true", help="0 Neon calls! Uses only free gemini-decision-1")
    p.add_argument("--max-neon-calls", type=int, default=12, help="Hard cap on Neon calls across entire run")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = yaml.safe_load(Path("config.yaml").read_text())
    if not MARKET_DB.exists():
        raise RuntimeError("data/market.db missing! Run `uv run etl/fetch_data.py --symbol BTCUSDT --days 365 --skip-news` first.")

    mconn = sqlite3.connect(MARKET_DB)
    episodes = pick_episodes(mconn, cfg["market"]["symbol"], args.days, args.episodes, args.mode, args.seed)
    gate = GeminiDecisionGate(cfg["decisions"])
    team = None if args.decisions_only else ADKTradingTeam(cfg["llm"])
    neon_budget = [0]

    results = []
    for s_ms, e_ms, label in episodes:
        res = await run_episode(
            mconn, cfg, s_ms, e_ms, label, args.step_hours, args.anonymize,
            args.decisions_only, args.max_neon_calls, args.seed, gate, team, neon_budget
        )
        results.append(res)

    print("\n================ AGGREGATE ACROSS ALL EPISODES ================")
    print(f"Episodes Tested  : {len(results)} x {args.days}d ({args.mode})")
    print(f"Avg Buy & Hold   : {sum(r['bh'] for r in results)/len(results):+.2f}%")
    print(f"Avg Dumb Baseline: {sum(r['base'] for r in results)/len(results):+.2f}%")
    print(f"Avg AI Trader    : {sum(r['ai'] for r in results)/len(results):+.2f}% (Total Trades={sum(r['trades'] for r in results)})")
    print(f"Total API Usage  : Decision-1 = {sum(r['d1'] for r in results)} (FREE) | Neon = {sum(r['neon'] for r in results)} (cap={args.max_neon_calls})")


if __name__ == "__main__":
    asyncio.run(main())