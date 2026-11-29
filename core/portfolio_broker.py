import sqlite3
from pathlib import Path
from typing import Optional


def fmt_px(px: float) -> str:
    p = abs(float(px))
    if p >= 100.0:
        return f"{px:.2f}"
    if p >= 1.0:
        return f"{px:.4f}"
    return f"{px:.5f}"


class PortfolioBroker:
    CRYPTO_CLUSTER = {
        "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "AVAXUSDT",
        "DOGEUSDT", "LINKUSDT", "SUIUSDT", "ADAUSDT", "LTCUSDT", "NEARUSDT",
        "APTUSDT", "ARBUSDT", "OPUSDT", "TONUSDT", "PEPEUSDT", "WIFUSDT",
        "AAVEUSDT", "UNIUSDT", "RENDERUSDT", "TAOUSDT", "INJUSDT", "FILUSDT",
        "ATOMUSDT", "HBARUSDT", "TRXUSDT", "BCHUSDT",
    }
    METALS_CLUSTER = {"PAXGUSDT", "XAUUSDT", "XAGUSDT", "GC=F", "SI=F"}
    FOREX_CLUSTER = {"EURUSDT", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "EURJPY", "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X"}

    def __init__(self, db_path: Path, starting_balance: float, risk_cfg: dict, reset: bool = False):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        if reset and db_path.exists():
            db_path.unlink()
        self.conn = sqlite3.connect(db_path)
        self.cfg = risk_cfg
        self._init_tables(starting_balance)

    def close(self):
        self.conn.close()

    @classmethod
    def asset_class(cls, symbol: str) -> str:
        s = symbol.upper()
        if s in cls.FOREX_CLUSTER or s.endswith("=X"):
            return "forex"
        if s in cls.METALS_CLUSTER or s in ("GC=F", "SI=F"):
            return "metals"
        return "crypto"

    def _init_tables(self, starting_balance: float):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS account (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                cash REAL NOT NULL
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS positions (
                symbol TEXT PRIMARY KEY,
                side TEXT,
                entry_price REAL,
                qty REAL,
                stop_loss REAL,
                take_profit REAL,
                r_dist REAL,
                partial_taken INTEGER,
                realized_partial_pnl REAL,
                open_time INTEGER,
                last_price REAL,
                thesis TEXT
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS cooldowns (
                symbol TEXT PRIMARY KEY,
                last_loss_time INTEGER
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT,
                side TEXT,
                entry_price REAL,
                exit_price REAL,
                open_time INTEGER,
                close_time INTEGER,
                pnl_usd REAL,
                exit_reason TEXT,
                thesis TEXT
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS equity_log (
                ts INTEGER PRIMARY KEY,
                equity REAL
            )
        """)
        if not self.conn.execute("SELECT 1 FROM account WHERE id = 1").fetchone():
            self.conn.execute("INSERT INTO account VALUES (1, ?)", (starting_balance,))
        self.conn.commit()

    def get_cash(self) -> float:
        return float(self.conn.execute("SELECT cash FROM account WHERE id = 1").fetchone()[0])

    def get_open_positions(self) -> dict[str, dict]:
        cur = self.conn.execute("SELECT * FROM positions")
        cols = [d[0] for d in cur.description]
        return {r[0]: dict(zip(cols, r)) for r in cur.fetchall()}

    def get_open_position(self, symbol: str) -> Optional[dict]:
        return self.get_open_positions().get(symbol)

    def get_recent_trades(self, limit: int = 10, symbol: Optional[str] = None) -> list[dict]:
        if symbol:
            cur = self.conn.execute("SELECT * FROM trades WHERE symbol = ? ORDER BY id DESC LIMIT ?", (symbol, limit))
        else:
            cur = self.conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,))
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()][::-1]

    def get_equity(self, mark_prices: dict[str, float]) -> float:
        eq = self.get_cash()
        for sym, pos in self.get_open_positions().items():
            px = mark_prices.get(sym, pos["last_price"])
            mult = 1.0 if pos["side"] == "LONG" else -1.0
            eq += (px - pos["entry_price"]) * pos["qty"] * mult
        return eq

    def current_open_risk_usd(self) -> float:
        """Live dollar risk across all open positions. Breakeven/trailing winners contribute $0."""
        total = 0.0
        for pos in self.get_open_positions().values():
            if pos["side"] == "LONG":
                risk = max(0.0, (pos["entry_price"] - pos["stop_loss"]) * pos["qty"])
            else:
                risk = max(0.0, (pos["stop_loss"] - pos["entry_price"]) * pos["qty"])
            total += risk
        return total

    def active_crypto_risk_count(self, side: Optional[str] = None) -> int:
        n = 0
        for sym, pos in self.get_open_positions().items():
            if self.asset_class(sym) == "crypto" and not pos["partial_taken"]:
                if side is None or pos["side"] == side:
                    n += 1
        return n

    def has_active_crypto_risk(self, side: Optional[str] = None) -> bool:
        cap = int(self.cfg.get("max_crypto_same_side", 2))
        return self.active_crypto_risk_count(side) >= cap

    def has_opposite_crypto_position(self, side: str) -> bool:
        opp = "SHORT" if side == "LONG" else "LONG"
        return any(
            self.asset_class(sym) == "crypto" and pos["side"] == opp and not pos["partial_taken"]
            for sym, pos in self.get_open_positions().items()
        )

    def current_total_notional(self, mark_prices: dict[str, float]) -> float:
        return sum(
            pos["qty"] * mark_prices.get(sym, pos["last_price"])
            for sym, pos in self.get_open_positions().items()
        )

    def in_cooldown(self, symbol: str, now_ms: int) -> bool:
        row = self.conn.execute("SELECT last_loss_time FROM cooldowns WHERE symbol = ?", (symbol,)).fetchone()
        if not row:
            return False
        return (now_ms - int(row[0])) < self.cfg["cooldown_hours_after_loss"] * 3600 * 1000

    def _daily_loss_hit(self, now_ms: int, eq: float) -> bool:
        row = self.conn.execute(
            "SELECT equity FROM equity_log WHERE ts <= ? ORDER BY ts DESC LIMIT 1",
            (now_ms - 86_400_000,),
        ).fetchone()
        if not row:
            return False
        ref = float(row[0])
        return (ref - eq) / max(ref, 1e-9) >= self.cfg["daily_loss_limit_pct"]

    def _effective_rates(self, symbol: str) -> tuple[float, float]:
        ac = self.asset_class(symbol)
        if ac == "forex":
            # TradFi FX perpetuals have tighter spread/fee profile than altcoins
            return min(self.cfg["fee_rate"], 0.0002), min(self.cfg["slippage_rate"], 0.0001)
        if ac == "metals":
            return min(self.cfg["fee_rate"], 0.0003), min(self.cfg["slippage_rate"], 0.0002)
        return float(self.cfg["fee_rate"]), float(self.cfg["slippage_rate"])

    def open_position(
        self, symbol: str, action: str, price: float, sl: float, tp: float,
        confidence: int, atr: float, now_ms: int, thesis: str,
        mark_prices: dict[str, float], high_conviction: bool = False
    ) -> tuple[bool, str]:
        positions = self.get_open_positions()
        if symbol in positions:
            return False, "REJECT: symbol already open"
        if len(positions) >= self.cfg.get("max_open_positions", 4):
            return False, "REJECT: max open positions reached"
        if self.in_cooldown(symbol, now_ms):
            return False, "REJECT: symbol cooldown active"

        is_long = action == "OPEN_LONG"
        side = "LONG" if is_long else "SHORT"
        ac = self.asset_class(symbol)

        if ac == "crypto":
            if self.has_active_crypto_risk(side):
                return False, f"REJECT: correlated crypto {side} already at risk (wait for breakeven)"
            if not self.cfg.get("allow_hedged_crypto", False) and self.has_opposite_crypto_position(side):
                return False, f"REJECT: contradictory crypto {side} while opposite crypto trade is at risk"

        eq = self.get_equity(mark_prices)
        if self._daily_loss_hit(now_ms, eq):
            return False, "REJECT: daily loss circuit breaker"
        if confidence < self.cfg["min_confidence"]:
            return False, f"REJECT: conf {confidence} < {self.cfg['min_confidence']}"

        sl_dist = (price - sl) if is_long else (sl - price)
        tp_dist = (tp - price) if is_long else (price - tp)
        if sl_dist <= 0 or tp_dist <= 0:
            return False, "REJECT: invalid SL/TP side"

        rr = tp_dist / sl_dist
        if rr < self.cfg["min_rr"]:
            return False, f"REJECT: R:R {rr:.2f} < {self.cfg['min_rr']}"

        sl_atr = sl_dist / max(atr, 1e-9)
        if sl_atr < self.cfg["min_sl_atr_mult"] or sl_atr > self.cfg["max_sl_atr_mult"]:
            return False, f"REJECT: SL {sl_atr:.2f} ATR outside bounds"

        fee_rate, slip_rate = self._effective_rates(symbol)
        rt_friction_pct = 2.0 * (fee_rate + slip_rate)
        if (sl_dist / price) < (rt_friction_pct / 0.35):
            return False, f"REJECT: SL {(sl_dist / price) * 100:.3f}% too small vs friction ({rt_friction_pct * 100:.3f}%)"

        target_risk_pct = self.cfg.get("high_conv_risk_pct", 0.03) if high_conviction else self.cfg["risk_per_trade_pct"]
        max_heat_usd = eq * self.cfg.get("max_portfolio_risk_pct", 0.09)
        remaining_heat = max_heat_usd - self.current_open_risk_usd()
        if remaining_heat < eq * 0.008:
            return False, f"REJECT: portfolio heat full (${self.current_open_risk_usd():.1f}/${max_heat_usd:.1f})"

        risk_usd = min(eq * target_risk_pct, remaining_heat)
        eff_sl_dist = sl_dist + price * rt_friction_pct
        qty = risk_usd / eff_sl_dist

        # Forex & Metals have lower daily volatility than altcoins; allow higher notional cap while keeping $ risk capped
        base_lev = float(self.cfg["max_leverage"])
        asset_max_lev = max(base_lev, 15.0) if ac == "forex" else (max(base_lev, 8.0) if ac == "metals" else base_lev)
        total_max_lev = max(float(self.cfg.get("max_total_leverage", 10.0)), asset_max_lev)

        max_pos_notional = eq * asset_max_lev
        rem_total_notional = max(0.0, eq * total_max_lev - self.current_total_notional(mark_prices))
        cap_notional = min(max_pos_notional, rem_total_notional)
        if cap_notional < eq * 0.05:
            return False, "REJECT: total portfolio leverage cap reached"
        if qty * price > cap_notional:
            qty = cap_notional / price

        fill = price * (1 + slip_rate) if is_long else price * (1 - slip_rate)
        fee = fill * qty * fee_rate
        r_dist = abs(fill - sl)

        self.conn.execute("UPDATE account SET cash = cash - ? WHERE id = 1", (fee,))
        self.conn.execute(
            "INSERT INTO positions VALUES (?,?,?,?,?,?,?,0,?,?,?,?)",
            (symbol, side, fill, qty, sl, tp, r_dist, -fee, now_ms, fill, thesis),
        )
        self.conn.commit()
        return True, (
            f"FILLED {symbol} {side} {qty:.4f} @ {fmt_px(fill)} "
            f"(risk=${risk_usd:.1f}, R:R={rr:.2f}, SL={fmt_px(sl)}, TP={fmt_px(tp)})"
        )

    def close_position(self, symbol: str, price: float, now_ms: int, reason: str) -> Optional[float]:
        pos = self.get_open_position(symbol)
        if not pos:
            return None
        side = pos["side"]
        fee_rate, slip_rate = self._effective_rates(symbol)
        fill = price * (1 - slip_rate) if side == "LONG" else price * (1 + slip_rate)
        mult = 1.0 if side == "LONG" else -1.0
        fee = fill * pos["qty"] * fee_rate
        leg_pnl = (fill - pos["entry_price"]) * pos["qty"] * mult - fee
        total_pnl = pos["realized_partial_pnl"] + leg_pnl

        self.conn.execute("UPDATE account SET cash = cash + ? WHERE id = 1", (leg_pnl,))
        if total_pnl < 0:
            self.conn.execute("INSERT OR REPLACE INTO cooldowns VALUES (?,?)", (symbol, now_ms))
        self.conn.execute(
            "INSERT INTO trades (symbol, side, entry_price, exit_price, open_time, close_time, pnl_usd, exit_reason, thesis) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (symbol, side, pos["entry_price"], fill, pos["open_time"], now_ms, total_pnl, reason, pos["thesis"]),
        )
        self.conn.execute("DELETE FROM positions WHERE symbol = ?", (symbol,))
        self.conn.commit()
        return total_pnl

    def move_stop_loss(self, symbol: str, new_sl: float, mark_price: float) -> bool:
        pos = self.get_open_position(symbol)
        if not pos or not new_sl:
            return False
        if pos["side"] == "LONG" and pos["stop_loss"] < new_sl < mark_price:
            self.conn.execute("UPDATE positions SET stop_loss = ? WHERE symbol = ?", (new_sl, symbol))
            self.conn.commit()
            return True
        if pos["side"] == "SHORT" and mark_price < new_sl < pos["stop_loss"]:
            self.conn.execute("UPDATE positions SET stop_loss = ? WHERE symbol = ?", (new_sl, symbol))
            self.conn.commit()
            return True
        return False

    def step_bar(self, symbol: str, bar_open: float, bar_high: float, bar_low: float, bar_close: float, bar_time: int, atr: float):
        pos = self.get_open_position(symbol)
        if not pos:
            return
        self.conn.execute("UPDATE positions SET last_price = ? WHERE symbol = ?", (bar_close, symbol))

        side = pos["side"]
        mult = 1.0 if side == "LONG" else -1.0
        sl, tp, r_dist = pos["stop_loss"], pos["take_profit"], pos["r_dist"]
        fee_rate, slip_rate = self._effective_rates(symbol)

        max_stale_h = self.cfg.get("max_stale_hours", 36)
        unrl_pnl = (bar_close - pos["entry_price"]) * pos["qty"] * mult
        if not pos["partial_taken"] and unrl_pnl <= 0 and (bar_time - pos["open_time"]) >= max_stale_h * 3600 * 1000:
            self.close_position(symbol, bar_close, bar_time, "TIME_STOP")
            return

        if side == "LONG" and bar_low <= sl:
            fill_px = min(bar_open, sl)
            self.close_position(symbol, fill_px, bar_time, "TRAILING_SL" if pos["partial_taken"] else "STOP_LOSS")
            return
        if side == "SHORT" and bar_high >= sl:
            fill_px = max(bar_open, sl)
            self.close_position(symbol, fill_px, bar_time, "TRAILING_SL" if pos["partial_taken"] else "STOP_LOSS")
            return

        if (side == "LONG" and bar_high >= tp) or (side == "SHORT" and bar_low <= tp):
            self.close_position(symbol, tp, bar_time, "TAKE_PROFIT")
            return

        partial_lvl = pos["entry_price"] + self.cfg["partial_tp_r"] * r_dist if side == "LONG" else pos["entry_price"] - self.cfg["partial_tp_r"] * r_dist
        if not pos["partial_taken"]:
            if (side == "LONG" and bar_high >= partial_lvl) or (side == "SHORT" and bar_low <= partial_lvl):
                part_frac = float(self.cfg.get("partial_tp_frac", 0.30))
                part_qty = pos["qty"] * part_frac
                fee = partial_lvl * part_qty * fee_rate
                part_pnl = (partial_lvl - pos["entry_price"]) * part_qty * mult - fee
                be_buf = 2.0 * (fee_rate + slip_rate) + 0.0005
                be_sl = pos["entry_price"] * (1.0 + be_buf if side == "LONG" else 1.0 - be_buf)
                self.conn.execute("UPDATE account SET cash = cash + ? WHERE id = 1", (part_pnl,))
                self.conn.execute(
                    "UPDATE positions SET qty = ?, stop_loss = ?, partial_taken = 1, realized_partial_pnl = realized_partial_pnl + ? WHERE symbol = ?",
                    (pos["qty"] - part_qty, be_sl, part_pnl, symbol),
                )
                self.conn.commit()
                pos = self.get_open_position(symbol)

        if pos and pos["partial_taken"] and atr > 0:
            trail = self.cfg["trail_atr_mult"] * atr
            if side == "LONG":
                new_sl = bar_close - trail
                if new_sl > pos["stop_loss"]:
                    self.conn.execute("UPDATE positions SET stop_loss = ? WHERE symbol = ?", (new_sl, symbol))
            else:
                new_sl = bar_close + trail
                if new_sl < pos["stop_loss"]:
                    self.conn.execute("UPDATE positions SET stop_loss = ? WHERE symbol = ?", (new_sl, symbol))
        self.conn.commit()

    def log_equity(self, ts: int, mark_prices: dict[str, float]):
        eq = self.get_equity(mark_prices)
        self.conn.execute("INSERT OR REPLACE INTO equity_log VALUES (?,?)", (ts, eq))
        self.conn.commit()

    def get_metrics(self, starting_balance: float, mark_prices: dict[str, float]) -> dict:
        eq = self.get_equity(mark_prices)
        trades = self.get_recent_trades(10_000)
        wins = [t["pnl_usd"] for t in trades if t["pnl_usd"] > 0]
        losses = [t["pnl_usd"] for t in trades if t["pnl_usd"] <= 0]
        gross_win, gross_loss = sum(wins), abs(sum(losses))

        curve = [r[0] for r in self.conn.execute("SELECT equity FROM equity_log ORDER BY ts").fetchall()]
        peak, max_dd = starting_balance, 0.0
        for v in curve:
            peak = max(peak, v)
            max_dd = max(max_dd, (peak - v) / max(peak, 1e-9))

        return {
            "final_equity": round(eq, 2),
            "return_pct": round((eq - starting_balance) / starting_balance * 100, 2),
            "trades": len(trades),
            "win_rate_pct": round(len(wins) / len(trades) * 100, 1) if trades else 0.0,
            "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else (999.0 if gross_win > 0 else 0.0),
            "max_drawdown_pct": round(max_dd * 100, 2),
        }
