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

STOP_ATR_MAP = {"tight": 1.3, "normal": 1.7, "wide": 2.2}
CACHE_DB = Path("data/d1_cache.sqlite")


class GeminiDecisionGate:
    """
    System-1 engine via POST /v1beta/decisions (0 output tokens, 10k/day).
    Supports Stage-1 ultra-lightweight wide radar (quick_scan) and Stage-2 decomposed
    multi-question confluence (evaluate), with rolling 60s TPM pacing & disk cache.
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
        self.adx_min = float(dec_cfg.get("adx_min", 18.0))
        self.entry_conf_min = float(dec_cfg.get("entry_conf_min", 0.58))
        self.min_setup_quality = float(dec_cfg.get("min_setup_quality", 1.25))
        self.escalate_threshold = float(dec_cfg.get("escalate_threshold", 0.58))
        self.headline_min = float(dec_cfg.get("headline_relevance_min", 0.55))

        self.min_delay_sec = float(dec_cfg.get("min_delay_sec", 0.6))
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
        """Dimensionless, ATR-normalized snapshot so 0-CoT D1 needs zero raw-price arithmetic."""
        d1 = ta_dossier["daily_context"]
        ex = ta_dossier["four_hour_context"]
        htf4 = ta_dossier.get("htf_4h_context")
        pos = ta_dossier["portfolio"]["open_position"]
        d1_sup = d1["major_supports"][0]["dist_atr"] if d1.get("major_supports") else None
        d1_res = d1["major_resistances"][0]["dist_atr"] if d1.get("major_resistances") else None
        ex_sup = ex["local_supports"][0]["dist_atr"] if ex.get("local_supports") else None
        ex_res = ex["local_resistances"][0]["dist_atr"] if ex.get("local_resistances") else None

        compact: dict = {
            "exec_tf": ta_dossier.get("exec_timeframe", "4h"),
            "atr_exec_pct": ta_dossier["atr_4h_pct"],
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
            "exec": {
                "tf": ex.get("timeframe", ta_dossier.get("exec_timeframe", "4h")),
                "regime": ex["regime"],
                "trend_phase": ex.get("trend_phase", "UNKNOWN"),
                "structure": ex.get("structure", "UNKNOWN"),
                "ema20_above_ema50": ex.get("ema20_above_ema50", ex["ema20"] > ex["ema50"]),
                "ema20_vs_ema50_atr": ex.get("ema20_vs_ema50_atr", 0.0),
                "dist_ema20_atr": ex.get("dist_from_ema20_atr", 0.0),
                "dist_ema50_atr": ex.get("dist_from_ema50_atr", 0.0),
                "ema20_slope_3bars_atr": ex.get("ema20_slope_3bars_atr", 0.0),
                "pos_in_30bar_range_pct": ex.get("pos_in_30bar_range_pct", 50.0),
                "ret_24h_atr": ex.get("ret_24h_atr", 0.0),
                "rsi": ex["rsi14"],
                "rsi_slope_3bars": ex.get("rsi_slope_3bars", 0.0),
                "adx": ex["adx14"],
                "trend_strength": ex.get("trend_strength", "TRENDING"),
                "nearest_sup_atr": ex_sup,
                "nearest_res_atr": ex_res,
                "bars_atr": ex.get("last_4_candles_atr", ex["last_6_closed_candles"][-4:]),
            },
        }
        if htf4 and ta_dossier.get("exec_timeframe", "4h") != "4h":
            compact["htf_4h"] = htf4
        if pos is not None:
            compact["open_pos"] = {
                "side": pos["side"],
                "unrealized_pnl_pct": pos["unrealized_pnl_pct"],
                "partial_taken": pos["partial_taken"],
                "hours_held": pos.get("hours_held", pos.get("bars_held_4h", 0) * 4),
            }
        if headlines:
            compact["headlines"] = [f"[H{i}] {h}" for i, h in enumerate(headlines)]
        return json.dumps(compact, separators=(",", ":"))

    def quick_scan(self, ta_dossier: dict) -> dict:
        """Stage-1 wide radar (~220 tokens, 1 noul question) to filter 25-50 markets safely under 45k TPM."""
        if not self.enabled:
            return {"score": 1.0, "api_called": False}

        d1 = ta_dossier["daily_context"]
        ex = ta_dossier["four_hour_context"]
        htf4 = ta_dossier.get("htf_4h_context") or {}
        tiny = {
            "tf": ta_dossier.get("exec_timeframe", "4h"),
            "1d": d1["regime"],
            "4h": htf4.get("regime", ex["regime"]),
            "phase": ex.get("trend_phase"),
            "struct": ex.get("structure"),
            "adx": ex["adx14"],
            "rsi": ex["rsi14"],
            "d20_atr": ex.get("dist_from_ema20_atr", 0.0),
            "ret24_atr": ex.get("ret_24h_atr", 0.0),
            "rng_pct": ex.get("pos_in_30bar_range_pct", 50.0),
            "bars": ex.get("last_4_candles_atr", [])[-2:],
        }
        shared_input = json.dumps(tiny, separators=(",", ":"))
        questions = {
            "actionable": {
                "type": "noul",
                "instructions": (
                    "Is this asset showing an actionable intraday setup right now "
                    "(clean trend pullback, fresh high-vol breakout, or sharp S/R rejection wick) "
                    "WITHOUT dead chop or late climax overextension?"
                ),
            }
        }
        payload = {"model": self.model, "input": shared_input, "questions": questions}
        cache_key = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        cached = self._cache_get(cache_key)
        if cached is not None:
            return {"score": float(cached.get("answers", {}).get("actionable", {}).get("noul", 0.0)), "api_called": False}

        est_tokens = max(180, (len(shared_input) + len(json.dumps(questions))) // 3)
        data = self._post_with_retry(payload, est_tokens)
        self._cache_put(cache_key, data)
        score = float(data.get("answers", {}).get("actionable", {}).get("noul", 0.0))
        return {"score": round(score, 3), "api_called": True}

    def evaluate(self, ta_dossier: dict, headlines: list[str], raw_price: float, raw_atr: float) -> dict:
        if not self.enabled:
            return {
                "api_called": False, "should_escalate": True, "filtered_headlines": headlines,
                "scorecard": {
                    "gate": "disabled", "d1_choice": "hold", "d1_conf": 0.0, "stop_style": "normal",
                    "trend_aligned": 0.0, "setup_quality": 0.0, "chase_risk": 0.0, "playbook": "unknown",
                    "tighten_stop": 0.0, "passes_confluence": False, "news_sentiment": "none", "event_risk_0_to_3": 0.0,
                },
                "standalone_decision": None,
            }

        has_open = ta_dossier["portfolio"]["open_position"] is not None
        ex = ta_dossier["four_hour_context"]
        d1 = ta_dossier["daily_context"]
        adx = float(ex.get("adx14", 25.0))
        if not has_open and adx < self.adx_min:
            return {
                "api_called": False, "should_escalate": False, "filtered_headlines": [],
                "scorecard": {
                    "gate": "chop_filter", "adx14": round(adx, 2), "d1_choice": "hold", "d1_conf": 0.0,
                    "stop_style": "normal", "trend_aligned": 0.0, "setup_quality": 0.0, "chase_risk": 0.0,
                    "playbook": "dead_chop", "tighten_stop": 0.0, "passes_confluence": False,
                    "news_sentiment": "none", "event_risk_0_to_3": 0.0,
                },
                "standalone_decision": {"action": "HOLD", "stop_loss": 0.0, "take_profit": 0.0, "confidence": 0, "thesis": f"CHOP_FILTER (ADX={adx:.1f})"},
            }

        shared_input = self._compact_d1_input(ta_dossier, headlines)
        if not has_open:
            questions: dict = {
                "trade_action": {
                    "type": "choice",
                    "instructions": (
                        "Pick the best disciplined intraday action using trend_phase, structure, HTF alignment, and ATR metrics. "
                        "PULLBACK_IN_UPTREND or clean fresh breakout favors open_long; "
                        "BOUNCE_IN_DOWNTREND or clean fresh breakdown favors open_short. "
                        "Choose hold in dead sideways chop OR after an already-exhausted climax candle (>1.8 ATR move away from EMA20)."
                    ),
                    "criteria": {
                        "open_long": "Clean bullish pullback to EMA/support, fresh breakout, or sharp support rejection wick.",
                        "open_short": "Clean bearish bounce to EMA/resistance, fresh breakdown, or sharp resistance rejection wick.",
                        "hold": "Sideways chop, conflicting structure, or late overextended chasing entry.",
                    },
                },
                "setup_quality": {
                    "type": "score",
                    "instructions": "Rate intraday tradeability (confluence, clean entry timing, and R:R room). Use the full 0-3 scale strictly.",
                    "criteria": [
                        "0 - Dead chop, messy structure, or chasing an exhausted spike.",
                        "1 - Marginal directional edge with limited room or weak confirmation.",
                        "2 - Clean pullback to EMA20/50, fresh breakout, or rejection wick with clear R:R.",
                        "3 - A+ multi-timeframe alignment with structure + volume confirmation and clean risk point.",
                    ],
                },
                "chase_risk": {
                    "type": "score",
                    "instructions": "Rate the risk that price is already overextended / chasing a climax candle where immediate mean-reversion or stop-hunt is likely.",
                    "criteria": [
                        "0 - Fresh entry right at EMA/support/resistance or early breakout.",
                        "1 - Moderate extension, still reasonable entry.",
                        "2 - Stretched candle (>1.5 ATR from EMA20), high pullback/fakeout risk.",
                        "3 - Parabolic/climax candle directly into opposite S/R; classic retail trap.",
                    ],
                },
                "playbook_type": {
                    "type": "choice",
                    "instructions": "Classify the primary setup playbook.",
                    "criteria": {
                        "trend_pullback": "Pullback/bounce to EMA20/50 inside an established trend.",
                        "momentum_breakout": "Fresh structural breakout/breakdown with momentum expansion.",
                        "liquidity_sweep": "Sharp rejection wick sweeping key support/resistance for counter-move.",
                        "dead_chop": "No clean playbook / mid-range chop.",
                    },
                },
                "stop_distance": {
                    "type": "choice",
                    "instructions": "Appropriate intraday stop width based on volatility and nearby structure.",
                    "criteria": {
                        "tight": "Clean nearby intraday swing/wick structure (1.3x ATR).",
                        "normal": "Standard intraday stop (1.7x ATR).",
                        "wide": "High volatility / wide structure (2.2x ATR).",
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
                "tighten_stop": {
                    "type": "noul",
                    "instructions": "Has price printed a sharp favorable spike or stalling rejection wick where tightening the stop loss closer to mark price is smart to protect unrealized gains?",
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
            est_tokens = max(380, (len(shared_input) + len(json.dumps(questions))) // 3)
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
        chase_risk = float(answers.get("chase_risk", {}).get("score", 0.0)) if not has_open else 0.0
        playbook = answers.get("playbook_type", {}).get("choice", "trend_pullback") if not has_open else "open_mgmt"
        tighten_stop = float(answers.get("tighten_stop", {}).get("noul", 0.0)) if has_open else 0.0
        stop_key = answers.get("stop_distance", {}).get("choice", "normal") if not has_open else "normal"
        sent = answers.get("news_sentiment", {}).get("choice", "neutral") if headlines else "none"
        ev_risk = float(answers.get("event_risk", {}).get("score", 0.0)) if headlines else 0.0

        d1_bull = float(d1["dist_from_ema50_pct"]) >= 0.0
        ex_bull = bool(ex.get("ema20_above_ema50", ex["ema20"] > ex["ema50"]))
        if act_choice == "open_long":
            trend_aligned = 1.0 if (d1_bull and ex_bull) else 0.0
        elif act_choice == "open_short":
            trend_aligned = 1.0 if ((not d1_bull) and (not ex_bull)) else 0.0
        else:
            trend_aligned = 0.0

        base_mult = STOP_ATR_MAP.get(stop_key, 1.7)
        if act_choice == "open_long" and ex.get("local_supports"):
            d_atr = float(ex["local_supports"][0]["dist_atr"]) + 0.25
            sl_mult = max(1.2, min(2.4, d_atr)) if 0.6 <= d_atr <= 2.8 else base_mult
        elif act_choice == "open_short" and ex.get("local_resistances"):
            d_atr = float(ex["local_resistances"][0]["dist_atr"]) + 0.25
            sl_mult = max(1.2, min(2.4, d_atr)) if 0.6 <= d_atr <= 2.8 else base_mult
        else:
            sl_mult = base_mult

        sl_dist = sl_mult * raw_atr
        if playbook == "liquidity_sweep":
            rr_mult = 1.9
        else:
            rr_mult = 2.8 if adx >= 26.0 else 2.2

        passes_confluence = (
            chase_risk < 2.2
            and playbook != "dead_chop"
            and (
                (act_conf >= self.entry_conf_min and setup_quality >= self.min_setup_quality)
                or (act_conf >= 0.78 and setup_quality >= 0.90)
            )
        )

        standalone = {
            "action": "HOLD", "stop_loss": 0.0, "take_profit": 0.0,
            "confidence": int(act_conf * 100),
            "thesis": f"D1 HOLD (choice={act_choice}, conf={act_conf:.2f}, qual={setup_quality:.2f}, chase={chase_risk:.1f})",
        }

        if not has_open and act_choice in ("open_long", "open_short") and passes_confluence:
            is_long = act_choice == "open_long"
            standalone = {
                "action": "OPEN_LONG" if is_long else "OPEN_SHORT",
                "stop_loss": raw_price - sl_dist if is_long else raw_price + sl_dist,
                "take_profit": raw_price + sl_dist * rr_mult if is_long else raw_price - sl_dist * rr_mult,
                "confidence": int(act_conf * 100),
                "thesis": f"D1 {act_choice.upper()} [{playbook}] (conf={act_conf:.2f}, qual={setup_quality:.2f}, chase={chase_risk:.1f}, SL={sl_mult:.1f}ATR, {rr_mult}R)",
            }
        elif has_open and act_choice == "close_position" and act_conf >= 0.76:
            standalone = {
                "action": "CLOSE", "stop_loss": 0.0, "take_profit": 0.0,
                "confidence": int(act_conf * 100),
                "thesis": f"D1 early exit (conf={act_conf:.2f}, ev_risk={ev_risk:.2f})",
            }

        should_escalate = (
            (act_choice in ("open_long", "open_short") and passes_confluence and act_conf >= self.escalate_threshold)
            or (has_open and (ev_risk >= 2.0 or act_choice == "close_position" or tighten_stop >= 0.65))
        )

        scorecard = {
            "d1_choice": act_choice,
            "d1_conf": round(act_conf, 3),
            "trend_aligned": round(trend_aligned, 3),
            "setup_quality": round(setup_quality, 2),
            "chase_risk": round(chase_risk, 2),
            "playbook": playbook,
            "tighten_stop": round(tighten_stop, 2),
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
