import sqlite3
import threading
from pathlib import Path
import yaml
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button,
    Checkbox,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    ProgressBar,
    RichLog,
    Select,
    Static,
    TabbedContent,
    TabPane,
)

from agents.adk_team import ADKTradingTeam
from agents.decision_gate import GeminiDecisionGate
from run_portfolio_replay import MARKET_DB, pick_episodes, run_episode


class MetricCard(Static):
    def __init__(self, title: str, value: str = "—", sub: str = "", **kwargs):
        super().__init__(**kwargs)
        self.card_title = title
        self._value = value
        self._sub = sub

    def compose(self) -> ComposeResult:
        yield Label(self.card_title, classes="card-title")
        yield Static(self._value, id=f"{self.id}-val", classes="card-val")
        yield Static(self._sub, id=f"{self.id}-sub", classes="card-sub")

    def set_metric(self, value: str, sub: str = "", color: str = "white"):
        self.query_one(f"#{self.id}-val", Static).update(Text.from_markup(f"[bold {color}]{value}[/]"))
        self.query_one(f"#{self.id}-sub", Static).update(Text.from_markup(sub))


class ADKTraderTUI(App):
    TITLE = "ADK TRADER // Multi-Asset Portfolio Desk"
    SUB_TITLE = "Decision-1 System-1 + Hydrogen Senior Trader"

    BINDINGS = [
        ("f5", "start_run", "Run Replay"),
        ("f6", "stop_run", "Stop"),
        ("f7", "clear_log", "Clear Log"),
        ("ctrl+q", "quit", "Quit"),
    ]

    CSS = """
    Screen {
        background: #0d1117;
        color: #e6edf3;
    }
    #body {
        height: 1fr;
    }
    #sidebar {
        width: 28;
        height: 1fr;
        background: #161b22;
        border-right: solid #30363d;
        padding: 1 1;
    }
    .sec-title {
        color: #58a6ff;
        text-style: bold;
        margin-bottom: 1;
    }
    .field-label {
        color: #8b949e;
        margin-top: 1;
    }
    #sidebar Input {
        width: 100%;
        padding: 0 1;
    }
    #sidebar Select {
        width: 100%;
    }
    #sidebar Checkbox {
        width: 100%;
        margin-top: 1;
        background: transparent;
        border: none;
        padding: 0;
    }
    #btn-run {
        width: 100%;
        margin-top: 1;
    }
    #btn-stop {
        width: 100%;
        margin-top: 1;
    }
    #main-desk {
        width: 1fr;
        height: 1fr;
        padding: 0 1;
    }
    #metrics-row {
        height: 6;
        margin-top: 1;
    }
    MetricCard {
        width: 1fr;
        height: 5;
        background: #161b22;
        border: round #30363d;
        padding: 0 1;
        margin-right: 1;
    }
    .card-title {
        color: #8b949e;
        text-style: bold;
    }
    .card-sub {
        color: #8b949e;
    }
    #progress-row {
        height: 2;
        padding: 0 1;
        align: left middle;
    }
    #ep-status {
        width: 40;
        color: #58a6ff;
    }
    #ep-progress {
        width: 1fr;
    }
    #tables-pane {
        height: 1fr;
        min-height: 10;
    }
    #log-pane {
        height: 12;
        border: round #30363d;
        background: #0d1117;
        margin-top: 1;
    }
    #log-title {
        background: #161b22;
        color: #58a6ff;
        padding: 0 1;
        text-style: bold;
    }
    #event-log {
        height: 1fr;
        padding: 0 1;
    }
    DataTable {
        height: 1fr;
    }
    """

    def __init__(self):
        super().__init__()
        self._cancel_event: threading.Event | None = None
        self.replay_active = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)

        with Horizontal(id="body"):
            with VerticalScroll(id="sidebar"):
                yield Label("REPLAY SETTINGS", classes="sec-title")

                yield Label("Episode Mode", classes="field-label")
                yield Select(
                    [("Volatile", "volatile"), ("Random", "random"), ("Latest", "latest")],
                    value="volatile",
                    allow_blank=False,
                    id="mode-select",
                )

                yield Label("Episodes", classes="field-label")
                yield Input(value="4", restrict=r"[0-9]*", id="eps-input")

                yield Label("Days per Episode", classes="field-label")
                yield Input(value="14", restrict=r"[0-9]*", id="days-input")

                yield Label("Step Interval (Hours)", classes="field-label")
                yield Input(value="8", restrict=r"[0-9]*", id="step-input")

                yield Label("Max Hydrogen Calls", classes="field-label")
                yield Input(value="20", restrict=r"[0-9]*", id="llm-input")

                yield Checkbox("Anonymize Prices", value=True, id="anon-check")
                yield Checkbox("Decision-1 Only", value=False, id="d1only-check")

                yield Button("▶ Run Replay (F5)", variant="success", id="btn-run")
                yield Button("■ Stop (F6)", variant="error", id="btn-stop", disabled=True)

            with Vertical(id="main-desk"):
                with Horizontal(id="metrics-row"):
                    yield MetricCard("PORTFOLIO EQUITY", "$1,000.00", "Idle", id="card-eq")
                    yield MetricCard("PORTFOLIO HEAT", "$0.0 / $60.0", "0 / 3 positions", id="card-heat")
                    yield MetricCard("VS BENCHMARKS", "—", "B&H: — | Base: —", id="card-bench")
                    yield MetricCard("API QUOTA", "D1: 0 | Hydr: 0", "Skipped: 0", id="card-api")

                with Horizontal(id="progress-row"):
                    yield Static("Ready — edit settings on left, press F5", id="ep-status")
                    yield ProgressBar(total=100, show_eta=True, id="ep-progress")

                with Vertical(id="tables-pane"):
                    with TabbedContent(initial="tab-pos"):
                        with TabPane("Open Positions", id="tab-pos"):
                            yield DataTable(id="tbl-positions")
                        with TabPane("Closed Trades", id="tab-trades"):
                            yield DataTable(id="tbl-trades")
                        with TabPane("Episodes Summary", id="tab-episodes"):
                            yield DataTable(id="tbl-episodes")

                with Vertical(id="log-pane"):
                    yield Static("LIVE EXECUTION & AI LOG", id="log-title")
                    yield RichLog(id="event-log", highlight=True, markup=True, max_lines=500)

        yield Footer()

    def on_mount(self):
        pos_tbl = self.query_one("#tbl-positions", DataTable)
        pos_tbl.cursor_type = "row"
        pos_tbl.add_columns("Symbol", "Side", "Entry", "Mark", "SL", "TP", "PnL $", "PnL %", "Part?", "Heat")

        tr_tbl = self.query_one("#tbl-trades", DataTable)
        tr_tbl.cursor_type = "row"
        tr_tbl.add_columns("Closed", "Symbol", "Side", "Entry", "Exit", "PnL $", "Reason", "Thesis")

        ep_tbl = self.query_one("#tbl-episodes", DataTable)
        ep_tbl.cursor_type = "row"
        ep_tbl.add_columns("Episode", "Dates", "B&H", "Base", "AI", "Trades", "WR%", "PF", "MaxDD", "D1/Skip", "Hydr")

        self._write_log(
            "[bold cyan]ADK Trader Desk ready.[/] Click any field on the left to edit, then press [bold green]▶ Run Replay[/] (or [bold]F5[/])."
        )

    def _write_log(self, text: str):
        self.query_one("#event-log", RichLog).write(text)

    def _set_running(self, running: bool):
        self.replay_active = running
        self.query_one("#btn-run", Button).disabled = running
        self.query_one("#btn-stop", Button).disabled = not running
        for wid in ("#mode-select", "#eps-input", "#days-input", "#step-input", "#llm-input", "#anon-check", "#d1only-check"):
            self.query_one(wid).disabled = running

    def on_button_pressed(self, event: Button.Pressed):
        if event.button.id == "btn-run":
            self.action_start_run()
        elif event.button.id == "btn-stop":
            self.action_stop_run()

    def action_clear_log(self):
        self.query_one("#event-log", RichLog).clear()

    def action_stop_run(self):
        if self._cancel_event and self.replay_active:
            self._cancel_event.set()
            self._write_log("[bold yellow]Stopping replay cleanly...[/]")

    def action_start_run(self):
        if self.replay_active:
            return
        try:
            mode = str(self.query_one("#mode-select", Select).value)
            episodes = max(1, int(self.query_one("#eps-input", Input).value.strip() or "1"))
            days = max(1, int(self.query_one("#days-input", Input).value.strip() or "14"))
            step_h = max(1, int(self.query_one("#step-input", Input).value.strip() or "8"))
            max_llm = max(0, int(self.query_one("#llm-input", Input).value.strip() or "0"))
            anonymize = bool(self.query_one("#anon-check", Checkbox).value)
            d1_only = bool(self.query_one("#d1only-check", Checkbox).value)
        except ValueError:
            self._write_log("[bold red]Invalid numeric setting in sidebar.[/]")
            return

        self.query_one("#tbl-positions", DataTable).clear()
        self.query_one("#tbl-trades", DataTable).clear()
        self.query_one("#tbl-episodes", DataTable).clear()
        self.query_one("#ep-status", Static).update("Initializing market.db & agents...")
        self._cancel_event = threading.Event()
        self._set_running(True)
        self._run_replay_worker(mode, episodes, days, step_h, max_llm, anonymize, d1_only)

    def _handle_event(self, ev: dict):
        etype = ev["type"]

        if etype == "episode_start":
            self.query_one("#tbl-positions", DataTable).clear()
            self.query_one("#ep-progress", ProgressBar).update(total=ev["total_steps"], progress=0)
            self.query_one("#ep-status", Static).update(
                f"Ep {ev['ep_index']}/{ev['ep_total']} [{ev['label']}] {ev['start_dt']}→{ev['end_dt']}"
            )
            self._write_log(
                f"\n[bold cyan]=== EPISODE {ev['ep_index']}/{ev['ep_total']} [{ev['label']}] "
                f"{ev['start_dt']} → {ev['end_dt']} ({', '.join(ev['symbols'])}) ===[/]"
            )

        elif etype == "tick":
            eq = ev["equity"]
            ai_pct = ev["ai_pct"]
            eq_col = "green" if ai_pct >= 0 else "red"
            self.query_one("#card-eq", MetricCard).set_metric(
                f"${eq:,.2f}", f"Return: [{eq_col}]{ai_pct:+.2f}%[/] | {ev['dt']}", color=eq_col
            )

            heat = ev["heat_usd"]
            max_h = ev["max_heat_usd"]
            heat_col = "yellow" if heat > max_h * 0.75 else "cyan"
            self.query_one("#card-heat", MetricCard).set_metric(
                f"${heat:.1f} / ${max_h:.1f}",
                f"{len(ev['positions'])} / {ev['max_positions']} open positions",
                color=heat_col,
            )

            alpha = ai_pct - ev["bh_pct"]
            a_col = "green" if alpha >= 0 else "red"
            self.query_one("#card-bench", MetricCard).set_metric(
                f"α {alpha:+.2f}%",
                f"B&H: {ev['bh_pct']:+.2f}% | Base: {ev['base_pct']:+.2f}%",
                color=a_col,
            )

            self.query_one("#card-api", MetricCard).set_metric(
                f"D1: {ev['d1_calls']} | Hydr: {ev['llm_calls']}/{ev['max_llm']}",
                f"Skipped (free): {ev['skipped_calls']}",
                color="magenta",
            )

            self.query_one("#ep-progress", ProgressBar).update(total=ev["total_steps"], progress=ev["step"])

            pos_tbl = self.query_one("#tbl-positions", DataTable)
            pos_tbl.clear()
            for p in ev["positions"]:
                s_col = "green" if p["side"] == "LONG" else "red"
                p_col = "green" if p["pnl_usd"] >= 0 else "red"
                pos_tbl.add_row(
                    p["symbol"],
                    Text.from_markup(f"[bold {s_col}]{p['side']}[/]"),
                    f"{p['entry']:.2f}",
                    f"{p['mark']:.2f}",
                    f"{p['sl']:.2f}",
                    f"{p['tp']:.2f}",
                    Text.from_markup(f"[{p_col}]{p['pnl_usd']:+.2f}[/]"),
                    Text.from_markup(f"[{p_col}]{p['pnl_pct']:+.2f}%[/]"),
                    "YES" if p["partial"] else "no",
                    f"${p['heat_usd']:.1f}",
                )

        elif etype == "trade_close":
            tr = ev["trade"]
            pnl = tr["pnl_usd"]
            col = "green" if pnl >= 0 else "red"
            tr_tbl = self.query_one("#tbl-trades", DataTable)
            tr_tbl.add_row(
                ev["dt"],
                tr["symbol"],
                tr["side"],
                f"{tr['entry_price']:.2f}",
                f"{tr['exit_price']:.2f}",
                Text.from_markup(f"[bold {col}]{pnl:+.2f}[/]"),
                tr["exit_reason"],
                (tr["thesis"] or "")[:55],
            )

        elif etype == "log":
            lvl = ev.get("level", "info")
            msg = ev["msg"]
            styles = {
                "open": f"[bold cyan]{msg}[/]",
                "win": f"[bold green]{msg}[/]",
                "loss": f"[bold red]{msg}[/]",
                "warn": f"[yellow]{msg}[/]",
                "dim": f"[dim]{msg}[/]",
                "info": msg,
            }
            self._write_log(styles.get(lvl, msg))

        elif etype == "episode_end":
            s = ev["summary"]
            ai_col = "green" if s["ai"] >= 0 else "red"
            ep_tbl = self.query_one("#tbl-episodes", DataTable)
            ep_tbl.add_row(
                s["label"],
                s["dates"],
                f"{s['bh']:+.2f}%",
                f"{s['base']:+.2f}%",
                Text.from_markup(f"[bold {ai_col}]{s['ai']:+.2f}%[/]"),
                str(s["trades"]),
                f"{s['wr']:.1f}%",
                str(s["pf"]),
                f"{s['dd']:.2f}%",
                f"{s['d1']}/{s['skipped']}",
                str(s["llm"]),
            )
            self._write_log(
                f"[bold white]Summary [{s['dates']}][/] B&H={s['bh']:+.2f}% | Base={s['base']:+.2f}% | "
                f"[bold {ai_col}]AI={s['ai']:+.2f}%[/] ({s['trades']}t, WR={s['wr']}%, DD={s['dd']}%) | "
                f"D1={s['d1']} (skip {s['skipped']}), Hydr={s['llm']}"
            )

    @work(exclusive=True)
    async def _run_replay_worker(
        self, mode: str, n_episodes: int, days: int, step_hours: int, max_llm: int, anonymize: bool, d1_only: bool
    ):
        mconn = None
        try:
            cfg = yaml.safe_load(Path("config.yaml").read_text())
            symbols = cfg["market"].get("symbols", [cfg["market"]["symbol"]])
            if not MARKET_DB.exists():
                raise RuntimeError("data/market.db missing! Run `uv run etl/fetch_multi.py --days 365` first.")

            mconn = sqlite3.connect(MARKET_DB)
            episodes = pick_episodes(mconn, symbols, days, n_episodes, mode, seed=42)

            gate = GeminiDecisionGate(
                cfg["decisions"],
                log_cb=lambda m: self.call_from_thread(self._write_log, f"[yellow]{m}[/]"),
                cancel_event=self._cancel_event,
            )
            team = None if d1_only else ADKTradingTeam(cfg["llm"])
            llm_budget = [0]

            results = []
            for idx, (s_ms, e_ms, label) in enumerate(episodes, start=1):
                if self._cancel_event and self._cancel_event.is_set():
                    break
                res = await run_episode(
                    mconn, cfg, symbols, s_ms, e_ms, label, step_hours, anonymize,
                    d1_only, max_llm, seed=42, gate=gate, team=team, llm_budget=llm_budget,
                    ep_index=idx, ep_total=len(episodes),
                    on_event=self._handle_event,
                    cancel_event=self._cancel_event,
                )
                results.append(res)
                if res.get("cancelled"):
                    break

            if results:
                n = len(results)
                avg_bh = sum(r["bh"] for r in results) / n
                avg_base = sum(r["base"] for r in results) / n
                avg_ai = sum(r["ai"] for r in results) / n
                avg_dd = sum(r["dd"] for r in results) / n
                tot_t = sum(r["trades"] for r in results)
                tot_d1 = sum(r["d1"] for r in results)
                tot_skip = sum(r["skipped"] for r in results)
                tot_llm = sum(r["llm"] for r in results)
                col = "green" if avg_ai >= 0 else "red"
                self._write_log(
                    f"\n[bold magenta]=== AGGREGATE ({n} ep × {days}d, {mode}) ===[/]\n"
                    f"  Avg B&H: {avg_bh:+.2f}% | Avg Base: {avg_base:+.2f}% | "
                    f"[bold {col}]Avg AI: {avg_ai:+.2f}%[/] ({tot_t} trades, Avg MaxDD {avg_dd:.2f}%)\n"
                    f"  API Calls: Decision-1 = {tot_d1} (skipped {tot_skip}) | Hydrogen = {tot_llm}/{max_llm}"
                )
            self.query_one("#ep-status", Static).update("Completed — press F5 to run again")
        except Exception as e:
            self._write_log(f"[bold red]ERROR: {e}[/]")
            self.query_one("#ep-status", Static).update("Error — check log")
        finally:
            if mconn is not None:
                mconn.close()
            self._set_running(False)


if __name__ == "__main__":
    ADKTraderTUI().run()