def dumb_baseline_decision(dossier: dict, raw_price: float, raw_atr: float) -> dict:
    """Pure rule-based EMA + RSI trend pullback baseline (0 LLM calls)."""
    d1 = dossier["daily_context"]
    h4 = dossier["four_hour_context"]
    pos = dossier["portfolio"]["open_position"]

    if pos is not None:
        return {"action": "HOLD", "stop_loss": 0.0, "take_profit": 0.0, "confidence": 0, "thesis": "holding"}

    if d1["regime"] == "STRONG_UPTREND" and 40 <= h4["rsi14"] <= 60:
        return {
            "action": "OPEN_LONG",
            "stop_loss": raw_price - 1.8 * raw_atr,
            "take_profit": raw_price + 4.5 * raw_atr,
            "confidence": 80,
            "thesis": "baseline_daily_uptrend_long",
        }
    if d1["regime"] == "STRONG_DOWNTREND" and 40 <= h4["rsi14"] <= 60:
        return {
            "action": "OPEN_SHORT",
            "stop_loss": raw_price + 1.8 * raw_atr,
            "take_profit": raw_price - 4.5 * raw_atr,
            "confidence": 80,
            "thesis": "baseline_daily_downtrend_short",
        }
    return {"action": "HOLD", "stop_loss": 0.0, "take_profit": 0.0, "confidence": 0, "thesis": "no_setup"}