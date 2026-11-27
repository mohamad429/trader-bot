import asyncio
import json
import math
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from agents.decision_gate import GeminiDecisionGate
from agents.llm_router import LLMRouter, discover_provider_models, test_provider_connection
from core.settings import (
    AppConfig, ModelSlot, load_config, load_secrets, resolve_api_key, save_config, save_secrets, to_legacy_cfg_dict
)
from etl.fetch_data import fetch_klines, fetch_gdelt_news, init_db
from run_portfolio_replay import MARKET_DB, pick_episodes, run_episode
import httpx

RUNS_FILE = Path("data/runs.json")
STATIC_INDEX = Path("web/static/index.html")

app = FastAPI(title="TraderBot Management Desk")


class ReplayRequest(BaseModel):
    mode: str = "volatile"
    episodes: int = 4
    days: int = 14
    step_hours: int = 8
    max_llm_calls: int = 20
    anonymize: bool = True
    decisions_only: bool = False
    seed: int = 42


class SecretUpdate(BaseModel):
    provider_id: str
    api_key: str


class SyncRequest(BaseModel):
    days: int = 365
    with_news: bool = False


class State:
    clients: set[WebSocket] = set()
    replay_task: asyncio.Task | None = None
    cancel_event: threading.Event | None = None
    running: bool = False
    syncing: bool = False


state = State()


async def broadcast(ev: dict[str, Any]):
    dead = []
    for ws in list(state.clients):
        try:
            await ws.send_json(ev)
        except Exception:
            dead.append(ws)
    for ws in dead:
        state.clients.discard(ws)


def broadcast_sync(loop: asyncio.AbstractEventLoop, ev: dict[str, Any]):
    loop.call_soon_threadsafe(asyncio.create_task, broadcast(ev))


def _sanitize_json(obj):
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return 999.0 if obj > 0 else 0.0
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def load_runs() -> list[dict]:
    if not RUNS_FILE.exists():
        return []
    return _sanitize_json(json.loads(RUNS_FILE.read_text(encoding="utf-8")))


def save_run(record: dict):
    runs = load_runs()
    runs.insert(0, _sanitize_json(record))
    RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RUNS_FILE.write_text(json.dumps(runs[:50], indent=2, allow_nan=False), encoding="utf-8")

@app.get("/", response_class=HTMLResponse)
async def index():
    return STATIC_INDEX.read_text(encoding="utf-8")


@app.get("/api/config")
async def get_config():
    return load_config().model_dump()


@app.put("/api/config")
async def update_config(cfg: AppConfig):
    save_config(cfg)
    return load_config().model_dump()


@app.post("/api/secrets")
async def update_secret(req: SecretUpdate):
    sec = load_secrets()
    if req.api_key.strip():
        sec[req.provider_id] = req.api_key.strip()
    else:
        sec.pop(req.provider_id, None)
    save_secrets(sec)
    return {"ok": True, "has_key": bool(sec.get(req.provider_id))}


@app.get("/api/providers/{provider_id}/models")
async def list_models(provider_id: str):
    cfg = load_config()
    p = cfg.get_provider(provider_id)
    if not p:
        raise HTTPException(404, "Provider not found")
    key = resolve_api_key(p)
    try:
        models = await discover_provider_models(p, key)
        return {"models": models}
    except Exception as e:
        raise HTTPException(400, f"Discovery failed: {e}")


@app.get("/api/data/status")
async def data_status():
    if not MARKET_DB.exists():
        return {"symbols": [], "news_count": 0}
    conn = sqlite3.connect(MARKET_DB)
    rows = conn.execute("""
        SELECT symbol, interval, COUNT(*), MIN(open_time), MAX(close_time)
        FROM candles GROUP BY symbol, interval ORDER BY symbol, interval
    """).fetchall()
    news_n = conn.execute("SELECT COUNT(*) FROM news").fetchone()[0]
    conn.close()
    grouped: dict[str, dict] = {}
    for sym, iv, cnt, mn, mx in rows:
        grouped.setdefault(sym, {})[iv] = {
            "count": cnt,
            "start": datetime.fromtimestamp(mn / 1000, tz=timezone.utc).strftime("%Y-%m-%d"),
            "end": datetime.fromtimestamp(mx / 1000, tz=timezone.utc).strftime("%Y-%m-%d"),
        }
    return {"symbols": grouped, "news_count": news_n}


@app.post("/api/data/sync")
async def sync_data(req: SyncRequest):
    if state.syncing:
        raise HTTPException(409, "Sync already running")
    cfg = load_config()
    loop = asyncio.get_running_loop()

    def _job():
        state.syncing = True
        try:
            conn = init_db()
            end_dt = datetime.now(timezone.utc)
            end_ms = int(end_dt.timestamp() * 1000)
            for sym in cfg.market.symbols:
                broadcast_sync(loop, {"type": "log", "level": "info", "msg": f"[Sync] Fetching {sym} ({req.days}d)..."})
                fetch_klines(conn, sym, "1d", end_ms - (req.days + 220) * 86_400_000, end_ms)
                fetch_klines(conn, sym, "4h", end_ms - (req.days + 40) * 86_400_000, end_ms)
                fetch_klines(conn, sym, "5m", end_ms - req.days * 86_400_000, end_ms)
            if req.with_news:
                from datetime import timedelta
                broadcast_sync(loop, {"type": "log", "level": "info", "msg": "[Sync] Fetching GDELT headlines..."})
                fetch_gdelt_news(conn, end_dt - timedelta(days=min(req.days, 85)), end_dt)
            conn.close()
            broadcast_sync(loop, {"type": "sync_done"})
        except Exception as e:
            broadcast_sync(loop, {"type": "log", "level": "loss", "msg": f"[Sync error] {e}"})
        finally:
            state.syncing = False

    threading.Thread(target=_job, daemon=True).start()
    return {"ok": True}


@app.get("/api/runs")
async def get_runs():
    return {"runs": load_runs()}


@app.post("/api/replay/start")
async def start_replay(req: ReplayRequest):
    if state.running:
        raise HTTPException(409, "Replay already running")
    if not MARKET_DB.exists():
        raise HTTPException(400, "data/market.db missing. Sync market data first.")

    cfg = load_config()
    legacy_cfg = to_legacy_cfg_dict(cfg)
    loop = asyncio.get_running_loop()
    state.cancel_event = threading.Event()
    state.running = True

    async def _runner():
        mconn = None
        ev_queue: asyncio.Queue = asyncio.Queue()

        async def _drain():
            while True:
                ev = await ev_queue.get()
                if ev is None:
                    ev_queue.task_done()
                    break
                await broadcast(ev)
                ev_queue.task_done()

        drain_task = asyncio.create_task(_drain())
        try:
            mconn = sqlite3.connect(MARKET_DB)
            symbols = cfg.market.symbols
            episodes = pick_episodes(mconn, symbols, req.days, req.episodes, req.mode, req.seed)
            gate = GeminiDecisionGate(
                legacy_cfg["decisions"],
                log_cb=lambda m: loop.call_soon_threadsafe(
                    ev_queue.put_nowait, {"type": "log", "level": "warn", "msg": m}
                ),
                cancel_event=state.cancel_event,
            )
            team = None if req.decisions_only else LLMRouter(
                cfg,
                log_cb=lambda m: loop.call_soon_threadsafe(
                    ev_queue.put_nowait, {"type": "log", "level": "warn", "msg": m}
                ),
            )
            llm_budget = [0]
            results = []

            for idx, (s_ms, e_ms, label) in enumerate(episodes, start=1):
                if state.cancel_event.is_set():
                    break
                res = await run_episode(
                    mconn, legacy_cfg, symbols, s_ms, e_ms, label,
                    req.step_hours, req.anonymize, req.decisions_only,
                    req.max_llm_calls, req.seed, gate, team, llm_budget,
                    ep_index=idx, ep_total=len(episodes),
                    on_event=ev_queue.put_nowait, cancel_event=state.cancel_event,
                )
                results.append(res)
                if res.get("cancelled"):
                    break

            await ev_queue.join()  # flush every FILLED / EXIT / episode_end BEFORE run_complete!

            if results:
                n = len(results)
                agg = {
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                    "mode": f"{req.mode} ({n}×{req.days}d, {req.step_hours}h)",
                    "models": "D1-Only" if req.decisions_only else " → ".join(
                        f"{s.provider_id}/{s.model}" for s in cfg.model_chain
                    ),
                    "symbols": symbols,
                    "avg_bh": round(sum(r["bh"] for r in results) / n, 2),
                    "avg_base": round(sum(r["base"] for r in results) / n, 2),
                    "avg_ai": round(sum(r["ai"] for r in results) / n, 2),
                    "avg_dd": round(sum(r["dd"] for r in results) / n, 2),
                    "trades": sum(r["trades"] for r in results),
                    "d1_calls": sum(r["d1"] for r in results),
                    "llm_calls": sum(r["llm"] for r in results),
                    "episodes": results,
                }
                save_run(agg)
                ev_queue.put_nowait({"type": "run_complete", "aggregate": agg})
                await ev_queue.join()
        except Exception as e:
            ev_queue.put_nowait({"type": "log", "level": "loss", "msg": f"ERROR: {e}"})
            ev_queue.put_nowait({"type": "run_error", "error": str(e)})
            await ev_queue.join()
        finally:
            ev_queue.put_nowait(None)
            await drain_task
            if mconn:
                mconn.close()
            state.running = False
            await broadcast({"type": "status", "running": False})
    state.replay_task = asyncio.create_task(_runner())
    await broadcast({"type": "status", "running": True})
    return {"ok": True}


@app.post("/api/replay/stop")
async def stop_replay():
    if state.cancel_event:
        state.cancel_event.set()
    return {"ok": True}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    state.clients.add(ws)
    await ws.send_json({"type": "status", "running": state.running})
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        state.clients.discard(ws)

class ProviderTestRequest(BaseModel):
    test_model: str = ""


@app.post("/api/providers/{provider_id}/test")
async def test_provider(provider_id: str, req: ProviderTestRequest = ProviderTestRequest()):
    cfg = load_config()
    p = cfg.get_provider(provider_id)
    if not p:
        raise HTTPException(404, "Provider not found — click Save Settings first")
    key = resolve_api_key(p)
    try:
        return await test_provider_connection(p, key, test_model=req.test_model)
    except Exception as e:
        raise HTTPException(400, str(e))


@app.delete("/api/providers/{provider_id}")
async def delete_provider(provider_id: str):
    if provider_id == "google_ai_studio":
        raise HTTPException(400, "Keep Google AI Studio for Decision-1 Gate")
    cfg = load_config()
    cfg.providers = [p for p in cfg.providers if p.id != provider_id]
    cfg.model_chain = [s for s in cfg.model_chain if s.provider_id != provider_id]
    save_config(cfg)
    sec = load_secrets()
    sec.pop(provider_id, None)
    save_secrets(sec)
    return load_config().model_dump()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web.server:app", host="127.0.0.1", port=8080, reload=False)