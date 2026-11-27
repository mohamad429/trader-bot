import sqlite3
from pathlib import Path
from typing import Optional


class RiskGuard:
    """Deterministic Python risk engine. Zero AI discretion allowed here."""

    def __init__(self, risk_cfg: dict):
        self.cfg = risk_cfg

    def validate_and_size(
        self,
        action: str,
        entry: float,
        stop_loss: float,
        take_profit: float,
        confidence: int,
        atr: float,
        equity: float,
        has_open_position: bool,
        in_cooldown: bool,
        daily_loss_hit: bool,
    ) -> tuple[bool, str, float]:
        if action not in ("OPEN_LONG", "OPEN_SHORT"):
            return True, "ok", 0.0
        if has_open_position:
            return False, "REJECT: already holding an open position", 0.0
        if daily_loss_hit:
            return False, "REJECT: daily max drawdown kill switch active", 0.0
        if in_cooldown:
            return False, "REJECT: post-loss cooldown active", 0.0
        if confidence < self.cfg["min_confidence"]:
            return False, f"REJECT: confidence {confidence} < {self.cfg['min_confidence']}", 0.0

        is_long = action == "OPEN_LONG"
        sl_dist = (entry - stop_loss) if is_long else (stop_loss - entry)
        tp_dist = (take_profit - entry) if is_long else (entry - take_profit)

        if sl_dist <= 0 or tp_dist <= 0:
            return False, "REJECT: SL or TP on wrong side of entry", 0.0

        rr = tp_dist / sl_dist
        if rr < self.cfg["min_rr"]:
            return False, f"REJECT: R:R {rr:.2f} < {self.cfg['min_rr']}", 0.0

        sl_atr = sl_dist / max(atr, 1e-9)
        if sl_atr < self.cfg["min_sl_atr_mult"]:
            return False, f"REJECT: SL too tight ({sl_atr:.2f} ATR < {self.cfg['min_sl_atr_mult']})", 0.0
        if sl_atr > self.cfg["max_sl_atr_mult"]:
            return False, f"REJECT: SL too wide ({sl_atr:.2f} ATR > {self.cfg['max_sl_atr_mult']})", 0.0

        risk_usd = equity * self.cfg["risk_per_trade_pct"]
        qty = risk_usd / sl_dist
        max_notional = equity * self.cfg["max_leverage"]
        if qty * entry > max_notional:
            qty = max_notional / entry

        return True, f"APPROVED (R:R={rr:.2f}, SL={sl_atr:.2f} ATR, risk=${risk_usd:.2f})", qty


class PaperBroker:
    def __init__(self, db_path: Path, starting_balance: float, risk_cfg: dict, reset: bool = False):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        if reset and db_path.exists():
            db_path.unlink()
        self.conn = sqlite3.connect(db_path)
        self.cfg = risk_cfg
        self.guard = RiskGuard(risk_cfg)
        self._init_tables(starting_balance)

    def _init_tables(self, starting_balance: float):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS account (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                cash REAL NOT NULL,
                peak_equity REAL NOT NULL,
                last_loss_time INTEGER DEFAULT 0
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS position (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                symbol TEXT,
                side TEXT,
                entry_price REAL,
                qty REAL,
                initial_qty REAL,
                stop_loss REAL,
                take_profit REAL,
                r_dist REAL,
                partial_taken INTEGER,
                realized_partial_pnl REAL,
                open_time INTEGER,
                thesis TEXT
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
            self.conn.execute(
                "INSERT INTO account (id, cash, peak_equity, last_loss_time) VALUES (1, ?, ?, 0)",
                (starting_balance, starting_balance),
            )
        self.conn.commit()

    def get_cash(self) -> float:
        return float(self.conn.execute("SELECT cash FROM account WHERE id = 1").fetchone()[0])

    def get_open_position(self) -> Optional[dict]:
        row = self.conn.execute("SELECT * FROM position WHERE id = 1").fetchone()
        if not row:
            return None
        cols = [d[0] for d in self.conn.execute("SELECT * FROM position LIMIT 0").description]
        return dict(zip(cols, row))

    def get_recent_trades(self, limit: int = 10) -> list[dict]:
        cur = self.conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,))
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()][::-1]

    def get_equity(self, mark_price: float) -> float:
        cash = self.get_cash()
        pos = self.get_open_position()
        if not pos:
            return cash
        mult = 1.0 if pos["side"] == "LONG" else -1.0
        unrealized = (mark_price - pos["entry_price"]) * pos["qty"] * mult
        return cash + unrealized

    def _check_daily_loss_hit(self, now_ms: int, current_equity: float) -> bool:
        day_ago = now_ms - 24 * 3600 * 1000
        row = self.conn.execute(
            "SELECT equity FROM equity_log WHERE ts <= ? ORDER BY ts DESC LIMIT 1", (day_ago,)
        ).fetchone()
        if not row:
            return False
        ref_eq = float(row[0])
        return (ref_eq - current_equity) / max(ref_eq, 1e-9) >= self.cfg["daily_loss_limit_pct"]

    def open_position(
        self, symbol: str, action: str, price: float, sl: float, tp: float,
        confidence: int, atr: float, now_ms: int, thesis: str
    ) -> tuple[bool, str]:
        equity = self.get_equity(price)
        last_loss = int(self.conn.execute("SELECT last_loss_time FROM account WHERE id = 1").fetchone()[0])
        in_cooldown = (now_ms - last_loss) < self.cfg["cooldown_hours_after_loss"] * 3600 * 1000
        daily_hit = self._check_daily_loss_hit(now_ms, equity)

        ok, msg, qty = self.guard.validate_and_size(
            action, price, sl, tp, confidence, atr, equity,
            self.get_open_position() is not None, in_cooldown, daily_hit
        )
        if not ok:
            return False, msg

        side = "LONG" if action == "OPEN_LONG" else "SHORT"
        fill = price * (1 + self.cfg["slippage_rate"]) if side == "LONG" else price * (1 - self.cfg["slippage_rate"])
        fee = fill * qty * self.cfg["fee_rate"]
        r_dist = abs(fill - sl)

        self.conn.execute("UPDATE account SET cash = cash - ? WHERE id = 1", (fee,))
        self.conn.execute(
            "INSERT INTO position VALUES (1,?,?,?,?,?,?,?,?,0,?,?,?)",
            (symbol, side, fill, qty, qty, sl, tp, r_dist, -fee, now_ms, thesis),
        )
        self.conn.commit()
        return True, f"{msg} | FILLED {side} {qty:.5f} @ {fill:.2f} (SL={sl:.2f}, TP={tp:.2f})"

    def close_position(self, price: float, now_ms: int, reason: str) -> Optional[float]:
        pos = self.get_open_position()
        if not pos:
            return None
        side = pos["side"]
        fill = price * (1 - self.cfg["slippage_rate"]) if side == "LONG" else price * (1 + self.cfg["slippage_rate"])
        mult = 1.0 if side == "LONG" else -1.0
        fee = fill * pos["qty"] * self.cfg["fee_rate"]
        leg_pnl = (fill - pos["entry_price"]) * pos["qty"] * mult - fee
        total_pnl = pos["realized_partial_pnl"] + leg_pnl

        self.conn.execute("UPDATE account SET cash = cash + ? WHERE id = 1", (leg_pnl,))
        if total_pnl < 0:
            self.conn.execute("UPDATE account SET last_loss_time = ? WHERE id = 1", (now_ms,))
        self.conn.execute(
            "INSERT INTO trades (symbol, side, entry_price, exit_price, open_time, close_time, pnl_usd, exit_reason, thesis) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (pos["symbol"], side, pos["entry_price"], fill, pos["open_time"], now_ms, total_pnl, reason, pos["thesis"]),
        )
        self.conn.execute("DELETE FROM position WHERE id = 1")
        self.conn.commit()
        return total_pnl

    def move_stop_loss(self, new_sl: float, mark_price: float) -> bool:
        pos = self.get_open_position()
        if not pos:
            return False
        # Only allow tightening stop loss (never widen risk!)
        if pos["side"] == "LONG" and pos["stop_loss"] < new_sl < mark_price:
            self.conn.execute("UPDATE position SET stop_loss = ? WHERE id = 1", (new_sl,))
            self.conn.commit()
            return True
        if pos["side"] == "SHORT" and mark_price < new_sl < pos["stop_loss"]:
            self.conn.execute("UPDATE position SET stop_loss = ? WHERE id = 1", (new_sl,))
            self.conn.commit()
            return True
        return False

    def step_bar(self, bar_high: float, bar_low: float, bar_close: float, bar_time: int, atr: float):
        """Processes a 5m bar (or live tick) for SL, TP, partial profit & ATR trailing."""
        pos = self.get_open_position()
        if not pos:
            return
        # 0. Time-stop: if trade sits dead for >96h without hitting partial profit, free the capital
        max_stale_h = self.cfg.get("max_stale_hours", 96)
        if not pos["partial_taken"] and (bar_time - pos["open_time"]) >= max_stale_h * 3600 * 1000:
            self.close_position(bar_close, bar_time, "TIME_STOP")
            return
        side = pos["side"]
        sl, tp, r_dist = pos["stop_loss"], pos["take_profit"], pos["r_dist"]

        # 1. Conservative check: if SL touched inside bar, stop out first
        if (side == "LONG" and bar_low <= sl) or (side == "SHORT" and bar_high >= sl):
            reason = "TRAILING_SL" if pos["partial_taken"] else "STOP_LOSS"
            self.close_position(sl, bar_time, reason)
            return

        # 2. Check full Take Profit
        if (side == "LONG" and bar_high >= tp) or (side == "SHORT" and bar_low <= tp):
            self.close_position(tp, bar_time, "TAKE_PROFIT")
            return

        # 3. Partial TP at +1.5R -> close 50% & shift SL to breakeven
        partial_lvl = pos["entry_price"] + self.cfg["partial_tp_r"] * r_dist if side == "LONG" else pos["entry_price"] - self.cfg["partial_tp_r"] * r_dist
        if not pos["partial_taken"]:
            hit_partial = (side == "LONG" and bar_high >= partial_lvl) or (side == "SHORT" and bar_low <= partial_lvl)
            if hit_partial:
                half_qty = pos["qty"] * 0.5
                mult = 1.0 if side == "LONG" else -1.0
                fee = partial_lvl * half_qty * self.cfg["fee_rate"]
                part_pnl = (partial_lvl - pos["entry_price"]) * half_qty * mult - fee
                be_sl = pos["entry_price"] * (1.0025 if side == "LONG" else 0.9975)
                self.conn.execute("UPDATE account SET cash = cash + ? WHERE id = 1", (part_pnl,))
                self.conn.execute(
                    "UPDATE position SET qty = ?, stop_loss = ?, partial_taken = 1, realized_partial_pnl = realized_partial_pnl + ? WHERE id = 1",
                    (pos["qty"] - half_qty, be_sl, part_pnl),
                )
                self.conn.commit()
                pos = self.get_open_position()

        # 4. Once partial is taken, trail remaining 50% behind ATR
        if pos and pos["partial_taken"] and atr > 0:
            trail_dist = self.cfg["trail_atr_mult"] * atr
            if side == "LONG":
                new_sl = bar_close - trail_dist
                if new_sl > pos["stop_loss"]:
                    self.conn.execute("UPDATE position SET stop_loss = ? WHERE id = 1", (new_sl,))
                    self.conn.commit()
            else:
                new_sl = bar_close + trail_dist
                if new_sl < pos["stop_loss"]:
                    self.conn.execute("UPDATE position SET stop_loss = ? WHERE id = 1", (new_sl,))
                    self.conn.commit()

    def log_equity(self, ts: int, mark_price: float):
        eq = self.get_equity(mark_price)
        self.conn.execute("INSERT OR REPLACE INTO equity_log VALUES (?,?)", (ts, eq))
        self.conn.commit()

    def get_metrics(self, starting_balance: float, final_price: float) -> dict:
        eq = self.get_equity(final_price)
        trades = self.get_recent_trades(10_000)
        wins = [t["pnl_usd"] for t in trades if t["pnl_usd"] > 0]
        losses = [t["pnl_usd"] for t in trades if t["pnl_usd"] <= 0]
        gross_win = sum(wins)
        gross_loss = abs(sum(losses))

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