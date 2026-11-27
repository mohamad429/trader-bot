import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Optional
import requests

# Wider stops so 4H noise doesn't constantly wick out trades
STOP_ATR_MAP = {"tight": 1.6, "normal": 2.0, "wide": 2.6}
CACHE_DB = Path("data/d1_cache.sqlite")


class GeminiDecisionGate:
    """
    System-1 engine via POST /v1beta/decisions (0 output tokens, 10k/day).
    Includes decomposed multi-question confluence, rolling 60s TPM pacing,
    and a strictly causal content-addressed disk cache.
    """

    def __init__(
        self,
        dec_cfg: dict,
        log_cb: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        use_cache: bool = True,
    ):
        self.enabled = dec_cfg.get("enabled", True)
        self.endpoint = dec_cfg["endpoint"]
        self.log_cb = log_cb or print
        self.cancel_event = cancel_event
        self.use_cache = use_cache

        if dec_cfg.get("api_key"):
            self.api_key = str(dec_cfg["api_key"]).strip()
        else:
            raw_ref = str(dec_cfg.get("api_key_env", "GEMINI_DECISIONS_API_KEY")).strip()
            if raw_ref.startswith(("AIza", "AQ.")):
                self.api_key = raw_ref
            else:
                self.api_key = (
                    os.environ.get(raw_ref)
                    or os.environ.get("GEMINI_DECISIONS_API_KEY")
                    or os.environ.get("GEMINI_API_KEY")
                    or ""
                )

        if self.enabled and not self.api_key:
            key_hint = dec_cfg.get("api_key_env", "GEMINI_DECISIONS_API_KEY")
            raise RuntimeError(f"Decision API key is EMPTY! Set Google AI Studio key in Providers & Models (or $env:{key_hint}).")

        self.model = dec_cfg.get("model", "gemini-decision-1")
        self.adx_min = float(dec_cfg.get("adx_min", 22.0))
        self.entry_conf_min = float(dec_cfg.get("entry_conf_min", 0.66))
        self.min_setup_quality = float(dec_cfg.get("min_setup_quality", 1.8))
        self.escalate_threshold = float(dec_cfg.get("escalate_threshold", 0.70))
        self.headline_min = float(dec_cfg.get("headline_relevance_min", 0.55))

        self.min_delay_sec = float(dec_cfg.get("min_delay_sec", 1.0))
        self.max_tpm = int(dec_cfg.get("max_tpm", 42_000))
        self._last_call_ts = 0.0
        self._token_window: deque[tuple[float, int]] = deque()
        self._session = requests.Session()
        self._cache_lock = threading.Lock()
        self._init_cache()

    def _init_cache(self):
        if not self.use_cache:
            return
        CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(CACHE_DB) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS d1_cache (key TEXT PRIMARY KEY, response TEXT NOT NULL)")
            conn.commit()

    def _cache_get(self, key: str) -> Optional[dict]:
        if not self.use_cache:
            return None
        with self._cache_lock, sqlite3.connect(CACHE_DB) as conn:
            row = conn.execute("SELECT response FROM d1_cache WHERE key = ?", (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def _cache_put(self, key: str, data: dict):
        if not self.use_cache:
            return
        with self._cache_lock, sqlite3.connect(CACHE_DB) as conn:
            conn.execute("INSERT OR REPLACE INTO d1_cache VALUES (?,?)", (key, json.dumps(data, separators=(",", ":"))))
            conn.commit()

    def _sleep(self, seconds: float):
        if seconds <= 0:
            return
        if self.cancel_event is None:
            time.sleep(seconds)
            return
        deadline = time.monotonic() + seconds
        while True:
            if self.cancel_event.is_set():
                raise InterruptedError("Cancelled by user")
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            self.cancel_event.wait(min(0.25, rem))

    def _pace_before_call(self, est_tokens: int):
        if self.cancel_event and self.cancel_event.is_set():
            raise InterruptedError("Cancelled by user")

        now = time.monotonic()
        gap = now - self._last_call_ts
        if self._last_call_ts > 0 and gap < self.min_delay_sec:
            self._sleep(self.min_delay_sec - gap)

        while True:
            now = time.monotonic()
            while self._token_window and (now - self._token_window[0][0]) >= 61.0:
                self._token_window.popleft()

            used_tokens = sum(tok for _, tok in self._token_window)
            if used_tokens + est_tokens <= self.max_tpm or not self._token_window:
                break

            wait_s = 61.5 - (now - self._token_window[0][0])
            if wait_s > 0:
                self.log_cb(f"[TPM pacer] {used_tokens:,}/{self.max_tpm:,} tok/60s -> sleeping {wait_s:.1f}s")
                self._sleep(wait_s)

    def _post_with_retry(self, payload: dict, est_tokens: int) -> dict:
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        for attempt in range(6):
            self._pace_before_call(est_tokens)
            self._last_call_ts = time.monotonic()
            try:
                resp = self._session.post(self.endpoint, headers=headers, json=payload, timeout=25)
            except requests.RequestException as e:
                wait_s = min(30, 5 * (attempt + 1))
                self.log_cb(f"[Network drop: {type(e).__name__}] retrying in {wait_s}s ({attempt + 1}/6)")
                self._sleep(wait_s)
                continue

            if resp.status_code == 200:
                data = resp.json()
                actual_tokens = int(data.get("usage", {}).get("total_input_tokens", est_tokens))
                self._token_window.append((time.monotonic(), actual_tokens))
                return data

            if resp.status_code == 429:
                m = re.search(r"retry in (\d+)s", resp.text)
                wait_s = int(m.group(1)) + 3 if m else 40
                self.log_cb(f"[429 rate limit] sleeping {wait_s}s ({attempt + 1}/6)")
                self._token_window.clear()
                self._sleep(wait_s)
                continue

            if resp.status_code in (500, 502, 503, 504):
                wait_s = min(30, 5 * (attempt + 1))
                self.log_cb(f"[HTTP {resp.status_code}] retrying in {wait_s}s ({attempt + 1}/6)")
                self._sleep(wait_s)
                continue

            raise RuntimeError(f"Decisions API {resp.status_code}: {resp.text}")
        raise RuntimeError("Decisions API failed after 6 retries.")

    @staticmethod
    def _compact_d1_input(ta_dossier: dict, headlines: list[str]) -> str:
        """Dimensionless, ATR-normalized snapshot (no raw prices) so 0-CoT D1 needs zero arithmetic."""
        d1 = ta_dossier["daily_context"]
        h4 = ta_dossier["four_hour_context"]
        pos = ta_dossier["portfolio"]["open_position"]
        d1_sup = d1["major_supports"][0]["dist_atr"] if d1.get("major_supports") else None
        d1_res = d1["major_resistances"][0]["dist_atr"] if d1.get("major_resistances") else None
        h4_sup = h4["local_supports"][0]["dist_atr"] if h4.get("local_supports") else None
        h4_res = h4["local_resistances"][0]["dist_atr"] if h4.get("local_resistances") else None

        compact: dict = {
            "atr4h_pct": ta_dossier["atr_4h_pct"],
            "1d": {
                "regime": d1["regime"],
                "dist_ema50_atr": d1.get("dist_from_ema50_atr", 0.0),
                "vs_ema50_pct": d1["dist_from_ema50_pct"],
                "ema50_slope_5d_atr": d1.get("ema50_slope_5d_atr", 0.0),
                "ret_5d_atr": d1.get("ret_5d_atr", 0.0),
                "rsi": d1["rsi14"],
                "nearest_sup_atr": d1_sup,
                "nearest_res_atr": d1_res,
            },
            "4h": {
                "regime": h4["regime"],
                "trend_phase": h4.get("trend_phase", "UNKNOWN"),
                "structure": h4.get("structure", "UNKNOWN"),
                "ema20_above_ema50": h4.get("ema20_above_ema50", h4["ema20"] > h4["ema50"]),
                "ema20_vs_ema50_atr": h4.get("ema20_vs_ema50_atr", 0.0),
                "dist_ema20_atr": h4.get("dist_from_ema20_atr", 0.0),
                "dist_ema50_atr": h4.get("dist_from_ema50_atr", 0.0),
                "ema20_slope_3bars_atr": h4.get("ema20_slope_3bars_atr", 0.0),
                "pos_in_30bar_range_pct": h4.get("pos_in_30bar_range_pct", 50.0),
                "ret_24h_atr": h4.get("ret_24h_atr", 0.0),
                "rsi": h4["rsi14"],
                "rsi_slope_3bars": h4.get("rsi_slope_3bars", 0.0),
                "adx": h4["adx14"],
                "trend_strength": h4.get("trend_strength", "TRENDING"),
                "nearest_sup_atr": h4_sup,
                "nearest_res_atr": h4_res,
                "bars_atr": h4.get("last_4_candles_atr", h4["last_6_closed_candles"][-4:]),
            },
        }
        if pos is not None:
            compact["open_pos"] = {
                "side": pos["side"],
                "unrealized_pnl_pct": pos["unrealized_pnl_pct"],
                "partial_taken": pos["partial_taken"],
                "bars_held_4h": pos["bars_held_4h"],
            }
        if headlines:
            compact["headlines"] = [f"[H{i}] {h}" for i, h in enumerate(headlines)]
        return json.dumps(compact, separators=(",", ":"))

    def evaluate(self, ta_dossier: dict, headlines: list[str], raw_price: float, raw_atr: float) -> dict:
        if not self.enabled:
            return {
                "api_called": False, "should_escalate": True, "filtered_headlines": headlines,
                "scorecard": {"gate": "disabled", "d1_choice": "hold", "d1_conf": 0.0, "stop_style": "normal", "trend_aligned": 0.0, "setup_quality": 0.0, "passes_confluence": False, "news_sentiment": "none", "event_risk_0_to_3": 0.0},
                "standalone_decision": None,
            }

        has_open = ta_dossier["portfolio"]["open_position"] is not None
        h4 = ta_dossier["four_hour_context"]
        d1 = ta_dossier["daily_context"]
        adx = float(h4.get("adx14", 25.0))
        if not has_open and adx < self.adx_min:
            return {
                "api_called": False, "should_escalate": False, "filtered_headlines": [],
                "scorecard": {"gate": "chop_filter", "adx14": round(adx, 2), "d1_choice": "hold", "d1_conf": 0.0, "stop_style": "normal", "trend_aligned": 0.0, "setup_quality": 0.0, "passes_confluence": False, "news_sentiment": "none", "event_risk_0_to_3": 0.0},
                "standalone_decision": {"action": "HOLD", "stop_loss": 0.0, "take_profit": 0.0, "confidence": 0, "thesis": f"CHOP_FILTER (ADX={adx:.1f})"},
            }

        shared_input = self._compact_d1_input(ta_dossier, headlines)
        if not has_open:
            questions: dict = {
                "trade_action": {
                    "type": "choice",
                    "instructions": (
                        "Pick the best swing trading action right now using trend_phase and the 1D/4H ATR metrics. "
                        "PULLBACK_IN_UPTREND or CONTINUATION_UPTREND favors open_long; BOUNCE_IN_DOWNTREND or "
                        "CONTINUATION_DOWNTREND favors open_short. IMPORTANT: (1) A 1-3 bar green bounce inside a "
                        "downtrend (or red dip inside an uptrend) is a textbook pullback entry, NOT mixed structure; "
                        "(2) Strong ADX trends stay near 30-bar range extremes and stay oversold/overbought for days, "
                        "so do NOT skip trend continuations purely due to low/high RSI or range position. "
                        "Choose hold only in MIXED_OR_TRANSITION, OVEREXTENDED, or flat sideways chop."
                    ),
                    "criteria": {
                        "open_long": "PULLBACK_IN_UPTREND or CONTINUATION_UPTREND with aligned 1D/4H bullish momentum.",
                        "open_short": "BOUNCE_IN_DOWNTREND or CONTINUATION_DOWNTREND with aligned 1D/4H bearish momentum.",
                        "hold": "MIXED_OR_TRANSITION, OVEREXTENDED, flat chop, or strong adverse structure.",
                    },
                },
                "setup_quality": {
                    "type": "score",
                    "instructions": "Strictly rate entry location, trend alignment, and R:R room right now.",
                    "criteria": [
                        "0 - Poor: choppy, counter-trend, overextended, or right into S/R.",
                        "1 - Fair: right direction but mediocre entry location or weak confirmation.",
                        "2 - Good: clean trend-aligned pullback to EMA20/50 or volume breakout with room to run.",
                        "3 - A+: textbook 1D+4H alignment, clean HH/HL or LH/LL structure, ideal EMA pullback + rejection/volume confirmation.",
                    ],
                },
                "stop_distance": {
                    "type": "choice",
                    "instructions": "Appropriate stop width based on volatility and nearby structure.",
                    "criteria": {
                        "tight": "Clean nearby swing structure (1.6x ATR).",
                        "normal": "Standard swing stop (2.0x ATR).",
                        "wide": "High volatility / wide structure (2.6x ATR).",
                    },
                },
            }
        else:
            questions = {
                "trade_action": {
                    "type": "choice",
                    "instructions": "Manage the existing open position. Default to hold unless structure or headlines clearly invalidate the thesis.",
                    "criteria": {
                        "hold": "Thesis remains intact; let stop loss and trailing stop manage the trade.",
                        "close_position": "Trend structure or major adverse news clearly invalidated the trade thesis.",
                    },
                },
            }

        if headlines:
            questions["news_sentiment"] = {
                "type": "choice",
                "instructions": "Aggregate 24-48h sentiment from headlines.",
                "criteria": {"bullish": "Net positive.", "bearish": "Net negative.", "neutral": "Noise or balanced."},
            }
            questions["event_risk"] = {
                "type": "score",
                "instructions": "Rate 24h headline volatility hazard.",
                "criteria": ["Calm", "Mild", "Elevated", "Extreme"],
            }
            for i in range(len(headlines)):
                questions[f"hl_{i}"] = {"type": "noul", "instructions": f"Is [H{i}] materially relevant to short-term price?"}

        payload = {"model": self.model, "input": shared_input, "questions": questions}
        cache_key = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

        cached = self._cache_get(cache_key)
        api_called = False
        if cached is not None:
            data = cached
        else:
            est_tokens = max(350, (len(shared_input) + len(json.dumps(questions))) // 3)
            data = self._post_with_retry(payload, est_tokens)
            self._cache_put(cache_key, data)
            api_called = True

        answers = data.get("answers", {})
        filtered_headlines = [
            headlines[i] for i in range(len(headlines))
            if answers.get(f"hl_{i}", {}).get("noul", 0.0) >= self.headline_min
        ]

        act_ans = answers.get("trade_action", {})
        act_choice = act_ans.get("choice", "hold")
        act_conf = float(act_ans.get("confidence", 0.0))
        setup_quality = float(answers.get("setup_quality", {}).get("score", 0.0)) if not has_open else 0.0
        stop_key = answers.get("stop_distance", {}).get("choice", "normal") if not has_open else "normal"
        sent = answers.get("news_sentiment", {}).get("choice", "neutral") if headlines else "none"
        ev_risk = float(answers.get("event_risk", {}).get("score", 0.0)) if headlines else 0.0

        d1_bull = float(d1["dist_from_ema50_pct"]) >= 0.0
        h4_bull = bool(h4.get("ema20_above_ema50", h4["ema20"] > h4["ema50"]))
        if act_choice == "open_long":
            trend_aligned = 1.0 if (d1_bull and h4_bull) else 0.0
        elif act_choice == "open_short":
            trend_aligned = 1.0 if ((not d1_bull) and (not h4_bull)) else 0.0
        else:
            trend_aligned = 0.0

        # Structure-aware stop distance: snap behind nearby 4H S/R if reasonable, else ATR map
        base_mult = STOP_ATR_MAP.get(stop_key, 2.0)
        if act_choice == "open_long" and h4.get("local_supports"):
            d_atr = float(h4["local_supports"][0]["dist_atr"]) + 0.35
            sl_mult = max(1.6, min(2.8, d_atr)) if 0.8 <= d_atr <= 3.2 else base_mult
        elif act_choice == "open_short" and h4.get("local_resistances"):
            d_atr = float(h4["local_resistances"][0]["dist_atr"]) + 0.35
            sl_mult = max(1.6, min(2.8, d_atr)) if 0.8 <= d_atr <= 3.2 else base_mult
        else:
            sl_mult = base_mult

        sl_dist = sl_mult * raw_atr
        rr_mult = 3.2 if adx >= 28.0 else 2.5

        # Real multi-question confluence: require BOTH confidence AND setup_quality!
        passes_confluence = (act_conf >= self.entry_conf_min) and (setup_quality >= self.min_setup_quality)

        standalone = {
            "action": "HOLD", "stop_loss": 0.0, "take_profit": 0.0,
            "confidence": int(act_conf * 100),
            "thesis": f"D1 HOLD (choice={act_choice}, conf={act_conf:.2f}, align={trend_aligned:.1f}, qual={setup_quality:.2f})",
        }

        if not has_open and act_choice in ("open_long", "open_short") and passes_confluence:
            is_long = act_choice == "open_long"
            standalone = {
                "action": "OPEN_LONG" if is_long else "OPEN_SHORT",
                "stop_loss": raw_price - sl_dist if is_long else raw_price + sl_dist,
                "take_profit": raw_price + sl_dist * rr_mult if is_long else raw_price - sl_dist * rr_mult,
                "confidence": int(act_conf * 100),
                "thesis": f"D1 {act_choice.upper()} (conf={act_conf:.2f}, align={trend_aligned:.1f}, qual={setup_quality:.2f}, SL={sl_mult:.1f}ATR, {rr_mult}R)",
            }
        elif has_open and act_choice == "close_position" and act_conf >= 0.72:
            standalone = {
                "action": "CLOSE", "stop_loss": 0.0, "take_profit": 0.0,
                "confidence": int(act_conf * 100),
                "thesis": f"D1 early exit (conf={act_conf:.2f}, ev_risk={ev_risk:.2f})",
            }

        should_escalate = (
            (act_choice in ("open_long", "open_short") and passes_confluence and act_conf >= self.escalate_threshold)
            or (has_open and ev_risk >= 2.0)
        )

        scorecard = {
            "d1_choice": act_choice,
            "d1_conf": round(act_conf, 3),
            "trend_aligned": round(trend_aligned, 3),
            "setup_quality": round(setup_quality, 2),
            "passes_confluence": passes_confluence,
            "stop_style": stop_key,
            "sl_atr_mult": round(sl_mult, 2),
            "news_sentiment": sent,
            "event_risk_0_to_3": round(ev_risk, 2),
            "kept_headlines": f"{len(filtered_headlines)}/{len(headlines)}",
            "cached": not api_called,
        }
        return {
            "api_called": api_called,
            "should_escalate": should_escalate,
            "filtered_headlines": filtered_headlines,
            "scorecard": scorecard,
            "standalone_decision": standalone,
        }