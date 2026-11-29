import re
import sqlite3
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

DATE_PATTERNS = [
    re.compile(r"\b(19|20)\d{2}\b"),
    re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}\b", re.I),
    re.compile(r"\b\d{1,2}\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b", re.I),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
]
PRICE_DOLLAR_RE = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?\s?[kKmMbB]?")


def sanitize_headline(text: str, anonymize: bool = False) -> str:
    cleaned = text
    for pat in DATE_PATTERNS:
        cleaned = pat.sub("[DATE]", cleaned)
    if anonymize:
        cleaned = re.sub(r"\b(bitcoin|btc)\b", "ASSET_A", cleaned, flags=re.I)
        cleaned = PRICE_DOLLAR_RE.sub("$[PRICE]", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def load_closed_candles(
    conn: sqlite3.Connection, symbol: str, interval: str, sim_now_ms: int, limit: int = 250
) -> pd.DataFrame:
    rows = conn.execute(
        """
        SELECT open_time, close_time, open, high, low, close, volume
        FROM candles
        WHERE symbol = ? AND interval = ? AND close_time <= ?
        ORDER BY open_time DESC
        LIMIT ?
        """,
        (symbol, interval, sim_now_ms, limit),
    ).fetchall()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows[::-1], columns=["open_time", "close_time", "open", "high", "low", "close", "volume"])
    return df


def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi14"] = 100.0 - (100.0 / (1.0 + gain / loss.replace(0, 1e-9)))

    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    plus_di = 100.0 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / df["atr14"].replace(0, 1e-9)
    minus_di = 100.0 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / df["atr14"].replace(0, 1e-9)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-9)
    df["adx14"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
    df["vol_avg20"] = df["volume"].rolling(20).mean()
    return df


def _find_levels(df: pd.DataFrame, current_price: float, window: int = 3) -> tuple[list[float], list[float]]:
    highs, lows = df["high"].values, df["low"].values
    piv_hi, piv_lo = [], []
    for i in range(window, len(df) - window):
        if highs[i] == max(highs[i - window : i + window + 1]):
            piv_hi.append(float(highs[i]))
        if lows[i] == min(lows[i - window : i + window + 1]):
            piv_lo.append(float(lows[i]))

    supports = sorted([p for p in piv_lo if p < current_price], reverse=True)
    resistances = sorted([p for p in piv_hi if p > current_price])

    # Cluster levels within 0.8% of each other
    def cluster(levels):
        out = []
        for lv in levels:
            if not out or abs(lv - out[-1]) / max(current_price, 1e-9) > 0.008:
                out.append(lv)
        return out[:3]

    return cluster(supports), cluster(resistances)


def _px_dec(ref_px: float) -> int:
    p = abs(ref_px)
    return 2 if p >= 100.0 else (4 if p >= 1.0 else 5)


def _describe_candle(row: pd.Series, vol_avg: float, scale: float) -> str:
    o, h, l, c = row["open"] * scale, row["high"] * scale, row["low"] * scale, row["close"] * scale
    d = _px_dec(c)
    rng = max(h - l, 1e-9)
    body = abs(c - o)
    upper_wick = (h - max(o, c)) / rng
    lower_wick = (min(o, c) - l) / rng
    direction = "GREEN" if c >= o else "RED"
    vol_ratio = row["volume"] / max(vol_avg, 1e-9)
    tags = []
    if lower_wick > 0.45:
        tags.append("long_lower_rejection_wick")
    if upper_wick > 0.45:
        tags.append("long_upper_rejection_wick")
    if body / rng > 0.65:
        tags.append("strong_body")
    if vol_ratio > 1.6:
        tags.append(f"high_vol({vol_ratio:.1f}x)")
    tag_str = f" [{', '.join(tags)}]" if tags else ""
    return f"{direction} O={o:.{d}f} H={h:.{d}f} L={l:.{d}f} C={c:.{d}f} vol={vol_ratio:.2f}x{tag_str}"


def _describe_candle_atr(row: pd.Series, prev_row: Optional[pd.Series], vol_avg: float, atr: float) -> str:
    a = max(atr, 1e-9)
    o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
    body_atr = (c - o) / a
    up_wick_atr = (h - max(o, c)) / a
    lo_wick_atr = (min(o, c) - l) / a
    rng = max(h - l, 1e-9)
    vol_ratio = float(row["volume"]) / max(vol_avg, 1e-9)
    direction = "GREEN" if c >= o else "RED"
    tags = []
    if (min(o, c) - l) / rng > 0.45:
        tags.append("lower_rejection_wick")
    if (h - max(o, c)) / rng > 0.45:
        tags.append("upper_rejection_wick")
    if abs(c - o) / rng > 0.65:
        tags.append("strong_body")
    if vol_ratio > 1.5:
        tags.append("high_vol")
    if prev_row is not None:
        if c > float(prev_row["high"]):
            tags.append("broke_prev_high")
        elif c < float(prev_row["low"]):
            tags.append("broke_prev_low")
    tag_str = f" [{', '.join(tags)}]" if tags else ""
    return f"{direction} body={body_atr:+.2f}ATR upW={up_wick_atr:.2f}ATR loW={lo_wick_atr:.2f}ATR vol={vol_ratio:.2f}x{tag_str}"


def _detect_structure(df: pd.DataFrame, window: int = 2) -> str:
    highs, lows = df["high"].values, df["low"].values
    piv_hi, piv_lo = [], []
    for i in range(window, len(df) - window):
        if highs[i] == max(highs[i - window : i + window + 1]):
            piv_hi.append(float(highs[i]))
        if lows[i] == min(lows[i - window : i + window + 1]):
            piv_lo.append(float(lows[i]))
    if len(piv_hi) < 2 or len(piv_lo) < 2:
        return "INSUFFICIENT_SWINGS"
    hh, hl = piv_hi[-1] > piv_hi[-2], piv_lo[-1] > piv_lo[-2]
    if hh and hl:
        return "HH_HL_BULLISH"
    if (not hh) and (not hl):
        return "LH_LL_BEARISH"
    return "CONTRACTING_RANGE" if (not hh and hl) else "EXPANDING_CHOP"


def build_trader_dossier(
    conn: sqlite3.Connection,
    symbol: str,
    sim_now_ms: int,
    open_position: Optional[dict],
    recent_trades: list[dict],
    equity: float,
    anonymize: bool = False,
    price_scale: float = 1.0,
    exec_interval: str = "4h",
) -> dict:
    """Builds a zero-leakage, relative-time TA + News package for the ADK agents."""
    df_1d = _add_indicators(load_closed_candles(conn, symbol, "1d", sim_now_ms, 220))
    df_htf4 = _add_indicators(load_closed_candles(conn, symbol, "4h", sim_now_ms, 180))
    df_4h = _add_indicators(load_closed_candles(conn, symbol, exec_interval, sim_now_ms, 180)) if exec_interval != "4h" else df_htf4
    if len(df_1d) < 50 or len(df_4h) < 50:
        raise ValueError("Not enough historical candles before sim_now_ms.")

    last_4h = df_4h.iloc[-1]
    last_1d = df_1d.iloc[-1]
    raw_price = float(last_4h["close"])
    raw_atr = float(last_4h["atr14"])
    s = price_scale
    price = raw_price * s
    atr = raw_atr * s
    px_d = _px_dec(price)
    atr_d = max(px_d, 4)

    def trend_label(row):
        if row["close"] > row["ema50"] > row["ema200"]:
            return "STRONG_UPTREND"
        if row["close"] < row["ema50"] < row["ema200"]:
            return "STRONG_DOWNTREND"
        if row["close"] > row["ema50"]:
            return "MILD_BULLISH_OR_BOUNCE"
        return "MILD_BEARISH_OR_PULLBACK"

    sup_4h, res_4h = _find_levels(df_4h.tail(120), raw_price)
    sup_1d, res_1d = _find_levels(df_1d.tail(90), raw_price)

    def fmt_levels(levels):
        return [
            {
                "price": round(lv * s, px_d),
                "dist_pct": round((lv - raw_price) / raw_price * 100, 2),
                "dist_atr": round(abs(lv - raw_price) / max(raw_atr, 1e-9), 2),
            }
            for lv in levels
        ]

    # Recent 6 closed 4H candles (relative labels only: Bar -5 ... Bar 0)
    last_6 = []
    tail6 = df_4h.tail(6)
    for idx, (_, row) in enumerate(tail6.iterrows()):
        rel = idx - (len(tail6) - 1)
        last_6.append(f"Bar {rel}: {_describe_candle(row, float(row['vol_avg20'] or 1.0), s)}")

    # Dimensionless ATR-normalized candles for System-1 Decision-1
    last_4_atr = []
    tail5 = df_4h.tail(5)
    for idx in range(1, len(tail5)):
        row, prev_row = tail5.iloc[idx], tail5.iloc[idx - 1]
        rel = idx - (len(tail5) - 1)
        last_4_atr.append(f"Bar {rel}: {_describe_candle_atr(row, prev_row, float(row['vol_avg20'] or 1.0), raw_atr)}")

    # Archived news strictly in (sim_now - 24h, sim_now] with ALL DATES STRIPPED
    since_ms = sim_now_ms - 24 * 3600 * 1000
    news_rows = conn.execute(
        """
        SELECT published_ms, title, source
        FROM news
        WHERE published_ms > ? AND published_ms <= ?
        ORDER BY published_ms DESC
        LIMIT 30
        """,
        (since_ms, sim_now_ms),
    ).fetchall()

    headlines = []
    seen = set()
    is_gold = symbol.upper().startswith("PAXG")
    for pub_ms, title, source in news_rows:
        if is_gold and not re.search(r"\b(fed|federal reserve|inflation|cpi|rate|treasury|dollar|gold|recession|tariff|war)\b", title, re.I):
            continue
        clean = sanitize_headline(title, anonymize=anonymize)
        key = clean.lower()[:60]
        if key in seen:
            continue
        seen.add(key)
        age_h = max(0.1, (sim_now_ms - pub_ms) / 3600_000)
        headlines.append(f"[{age_h:.1f}h ago | {source}] {clean}")
        if len(headlines) >= 20:
            break

    pos_view = None
    if open_position:
        side = open_position["side"]
        entry_s = open_position["entry_price"] * s
        pnl_pct = ((raw_price - open_position["entry_price"]) / open_position["entry_price"] * 100) * (1 if side == "LONG" else -1)
        pos_view = {
            "side": side,
            "entry_price": round(entry_s, px_d),
            "stop_loss": round(open_position["stop_loss"] * s, px_d),
            "take_profit": round(open_position["take_profit"] * s, px_d),
            "unrealized_pnl_pct": round(pnl_pct, 2),
            "partial_taken": bool(open_position["partial_taken"]),
            "bars_held_4h": round((sim_now_ms - open_position["open_time"]) / (4 * 3600_000), 1),
            "hours_held": round((sim_now_ms - open_position["open_time"]) / 3600_000, 1),
        }

    recent_summary = [
        {
            "side": t["side"],
            "pnl_usd": round(t["pnl_usd"], 2),
            "exit_reason": t["exit_reason"],
            "thesis": (t["thesis"] or "")[:120],
        }
        for t in recent_trades[-5:]
    ]

    raw_atr_1d = max(float(last_1d["atr14"]), 1e-9)
    raw_atr_4h = max(raw_atr, 1e-9)
    rng30_lo = float(df_4h["low"].tail(30).min())
    rng30_hi = float(df_4h["high"].tail(30).max())
    pos_in_rng = round((raw_price - rng30_lo) / max(rng30_hi - rng30_lo, 1e-9) * 100.0, 1)

    htf4_last = df_htf4.iloc[-1] if len(df_htf4) else last_4h
    d1_vs50_pct = (float(last_1d["close"]) - float(last_1d["ema50"])) / max(float(last_1d["ema50"]), 1e-9) * 100.0
    h4_e20_gt_e50 = bool(last_4h["ema20"] > last_4h["ema50"])
    h4_d20_atr = (float(last_4h["close"]) - float(last_4h["ema20"])) / raw_atr_4h
    h4_adx = float(last_4h["adx14"])
    if exec_interval != "4h":
        htf_bull = bool(htf4_last["ema20"] >= htf4_last["ema50"] or htf4_last["close"] >= htf4_last["ema50"])
        htf_bear = bool(htf4_last["ema20"] <= htf4_last["ema50"] or htf4_last["close"] <= htf4_last["ema50"])
    else:
        htf_bull = d1_vs50_pct >= -1.0
        htf_bear = d1_vs50_pct <= 1.0

    if abs(h4_d20_atr) > 3.2:
        trend_phase = "OVEREXTENDED"
    elif htf_bull and h4_e20_gt_e50:
        if -1.2 <= h4_d20_atr <= 0.7:
            trend_phase = "PULLBACK_IN_UPTREND"
        elif h4_d20_atr > 0.7 and h4_adx >= 18.0:
            trend_phase = "CONTINUATION_UPTREND"
        else:
            trend_phase = "UPTREND_DRIFT"
    elif htf_bear and (not h4_e20_gt_e50):
        if -0.7 <= h4_d20_atr <= 1.2:
            trend_phase = "BOUNCE_IN_DOWNTREND"
        elif h4_d20_atr < -0.7 and h4_adx >= 18.0:
            trend_phase = "CONTINUATION_DOWNTREND"
        else:
            trend_phase = "DOWNTREND_DRIFT"
    else:
        trend_phase = "MIXED_OR_TRANSITION"
    ta_dossier = {
        "asset": "ASSET_A" if anonymize else symbol,
        "exec_timeframe": exec_interval,
        "htf_4h_context": {
            "regime": trend_label(htf4_last),
            "ema20_above_ema50": bool(htf4_last["ema20"] > htf4_last["ema50"]),
            "adx14": round(float(htf4_last["adx14"]), 1),
            "rsi14": round(float(htf4_last["rsi14"]), 1),
        },
        "current_price": round(price, px_d),
        "atr_4h": round(atr, atr_d),
        "atr_4h_pct": round(raw_atr / raw_price * 100, 2),
        "daily_context": {
            "regime": trend_label(last_1d),
            "dist_from_ema50_pct": round((last_1d["close"] - last_1d["ema50"]) / last_1d["ema50"] * 100, 2),
            "dist_from_ema50_atr": round((last_1d["close"] - last_1d["ema50"]) / raw_atr_1d, 2),
            "dist_from_ema200_pct": round((last_1d["close"] - last_1d["ema200"]) / last_1d["ema200"] * 100, 2),
            "ema50_slope_5d_atr": round((last_1d["ema50"] - df_1d["ema50"].iloc[-6]) / raw_atr_1d, 2),
            "ret_5d_atr": round((last_1d["close"] - df_1d["close"].iloc[-6]) / raw_atr_1d, 2),
            "rsi14": round(float(last_1d["rsi14"]), 1),
            "major_supports": fmt_levels(sup_1d),
            "major_resistances": fmt_levels(res_1d),
        },
        "four_hour_context": {
            "regime": trend_label(last_4h),
            "trend_phase": trend_phase,
            "structure": _detect_structure(df_4h.tail(40)),
            "ema20": round(float(last_4h["ema20"]) * s, px_d),
            "ema20_above_ema50": bool(last_4h["ema20"] > last_4h["ema50"]),
            "ema20_vs_ema50_atr": round((last_4h["ema20"] - last_4h["ema50"]) / raw_atr_4h, 2),
            "dist_from_ema20_pct": round((last_4h["close"] - last_4h["ema20"]) / last_4h["ema20"] * 100, 2),
            "dist_from_ema20_atr": round((last_4h["close"] - last_4h["ema20"]) / raw_atr_4h, 2),
            "ema50": round(float(last_4h["ema50"]) * s, px_d),
            "dist_from_ema50_atr": round((last_4h["close"] - last_4h["ema50"]) / raw_atr_4h, 2),
            "ema20_slope_3bars_atr": round((last_4h["ema20"] - df_4h["ema20"].iloc[-4]) / raw_atr_4h, 2),
            "ret_24h_atr": round((last_4h["close"] - df_4h["close"].iloc[-7]) / raw_atr_4h, 2),
            "rsi14": round(float(last_4h["rsi14"]), 1),
            "rsi_slope_3bars": round(float(last_4h["rsi14"] - df_4h["rsi14"].iloc[-4]), 1),
            "local_supports": fmt_levels(sup_4h),
            "local_resistances": fmt_levels(res_4h),
            "range_30bars_low": round(rng30_lo * s, px_d),
            "range_30bars_high": round(rng30_hi * s, px_d),
            "pos_in_30bar_range_pct": pos_in_rng,
            "last_6_closed_candles": last_6,
            "last_4_candles_atr": last_4_atr,
            "adx14": round(float(last_4h["adx14"]), 1),
            "trend_strength": "STRONG_TREND" if last_4h["adx14"] >= 28 else ("TRENDING" if last_4h["adx14"] >= 22 else "CHOP_NO_TREND"),
        },
        "portfolio": {
            "equity_usd": round(equity, 2),
            "open_position": pos_view,
            "last_5_closed_trades": recent_summary,
        },
    }
    return {
        "raw_price": raw_price,
        "raw_atr": raw_atr,
        "ta_dossier": ta_dossier,
        "headlines": headlines,
    }