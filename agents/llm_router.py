import asyncio
import json
import random
import re
import time
from typing import Callable, Literal, Optional
import httpx
from pydantic import BaseModel, Field, field_validator

from core.settings import AppConfig, ModelSlot, ProviderConfig, load_secrets, resolve_api_key


class TradeDecision(BaseModel):
    action: Literal["HOLD", "OPEN_LONG", "OPEN_SHORT", "CLOSE", "MOVE_SL"] = "HOLD"
    stop_loss: float = Field(default=0.0)
    take_profit: float = Field(default=0.0)
    confidence: int = Field(default=0, ge=0, le=100)
    thesis: str = Field(default="")

    @field_validator("confidence", mode="before")
    @classmethod
    def _coerce_confidence(cls, v):
        if isinstance(v, float):
            return int(round(v * 100)) if 0.0 < v <= 1.0 else int(round(v))
        return v


def extract_json(text: str) -> dict:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.S)
    if fence:
        cleaned = fence.group(1).strip()
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", cleaned):
        try:
            obj, _ = decoder.raw_decode(cleaned, m.start())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return json.loads(cleaned)


class ProviderHTTPError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


def _build_headers(provider: ProviderConfig, api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key and provider.auth_type != "none":
        if provider.auth_type == "bearer":
            headers["Authorization"] = f"Bearer {api_key}"
        elif provider.auth_type == "x-api-key":
            headers["x-api-key"] = api_key
        elif provider.auth_type == "x-goog-api-key":
            headers["x-goog-api-key"] = api_key
    if provider.kind == "openrouter":
        headers.setdefault("HTTP-Referer", "http://localhost:8080")
        headers.setdefault("X-Title", "TraderBot Desk")
    if provider.kind == "anthropic":
        headers.setdefault("anthropic-version", "2023-06-01")
    for k, v in (provider.extra_headers or {}).items():
        if k.strip():
            headers[k.strip()] = str(v)
    return headers


def _resolve_chat_url(provider: ProviderConfig) -> str:
    u = provider.base_url.strip().rstrip("/")
    if provider.kind == "anthropic":
        return u if u.endswith("/messages") else f"{u}/messages"
    if u.endswith("/chat/completions"):
        return u
    if provider.kind == "ollama" and not u.endswith("/v1"):
        return f"{u}/v1/chat/completions"
    return f"{u}/chat/completions"


def _resolve_models_url(provider: ProviderConfig) -> str:
    u = provider.base_url.strip().rstrip("/")
    if provider.kind == "ollama":
        return f"{u.removesuffix('/v1')}/api/tags"
    if u.endswith("/chat/completions"):
        u = u.removesuffix("/chat/completions")
    elif u.endswith("/messages"):
        u = u.removesuffix("/messages")
    return u if u.endswith("/models") else f"{u}/models"


async def call_provider_chat(
    provider: ProviderConfig,
    api_key: str,
    slot: ModelSlot,
    system_prompt: str,
    user_payload: str,
    max_tokens: Optional[int] = None,
) -> tuple[str, dict]:
    headers = _build_headers(provider, api_key)

    async with httpx.AsyncClient(verify=provider.verify_ssl) as client:
        if provider.kind == "google_ai_studio":
            base = (provider.base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
            model = slot.model.removeprefix("models/")
            url = f"{base}/models/{model}:generateContent"
            gen_cfg: dict = {"responseMimeType": "application/json"}
            if slot.temperature is not None:
                gen_cfg["temperature"] = slot.temperature
            if max_tokens:
                gen_cfg["maxOutputTokens"] = max_tokens
                gen_cfg.pop("responseMimeType", None)

            body = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_payload}]}],
                "generationConfig": gen_cfg,
            }
            resp = await client.post(url, headers=headers, json=body, timeout=slot.timeout_sec)
            if resp.status_code == 400 and any(w in resp.text.lower() for w in ("system", "json", "mime", "temperature")):
                gen_cfg.pop("responseMimeType", None)
                if "temperature" in resp.text.lower():
                    gen_cfg.pop("temperature", None)
                body = {
                    "contents": [{"role": "user", "parts": [{"text": f"{system_prompt}\n\n{user_payload}"}]}],
                    "generationConfig": gen_cfg,
                }
                resp = await client.post(url, headers=headers, json=body, timeout=slot.timeout_sec)
            if resp.status_code != 200:
                raise ProviderHTTPError(resp.status_code, resp.text[:300])
            data = resp.json()
            parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if not p.get("thought", False))
            usage = data.get("usageMetadata", {})
            return text, {"input_tokens": usage.get("promptTokenCount", 0), "output_tokens": usage.get("candidatesTokenCount", 0)}

        if provider.kind == "anthropic":
            url = _resolve_chat_url(provider)
            body = {
                "model": slot.model,
                "max_tokens": max_tokens or 2048,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_payload}],
            }
            if slot.temperature is not None:
                body["temperature"] = slot.temperature
            resp = await client.post(url, headers=headers, json=body, timeout=slot.timeout_sec)
            if resp.status_code != 200:
                raise ProviderHTTPError(resp.status_code, resp.text[:300])
            data = resp.json()
            text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
            usage = data.get("usage", {})
            return text, {"input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0)}

        url = _resolve_chat_url(provider)
        body = {
            "model": slot.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload},
            ],
        }
        if slot.temperature is not None:
            body["temperature"] = slot.temperature
        if max_tokens:
            body["max_tokens"] = max_tokens

        resp = await client.post(url, headers=headers, json=body, timeout=slot.timeout_sec)
        if resp.status_code != 200:
            raise ProviderHTTPError(resp.status_code, resp.text[:300])
        data = resp.json()
        choices = data.get("choices") or []
        msg = choices[0].get("message", {}) if choices else {}
        content = msg.get("content")
        if isinstance(content, list):
            text = "".join(b.get("text", "") for b in content if isinstance(b, dict))
        else:
            text = content or ""
        usage = data.get("usage", {})
        return text, {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)}


async def discover_provider_models(provider: ProviderConfig, api_key: str) -> list[str]:
    headers = _build_headers(provider, api_key)
    remote: list[str] = []

    async with httpx.AsyncClient(timeout=15.0, verify=provider.verify_ssl) as client:
        if provider.kind == "google_ai_studio":
            base = (provider.base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
            r = await client.get(f"{base}/models", headers=headers)
            r.raise_for_status()
            remote = [
                m["name"].removeprefix("models/")
                for m in r.json().get("models", [])
                if "generateContent" in m.get("supportedGenerationMethods", [])
            ]
        elif provider.kind == "ollama":
            r = await client.get(_resolve_models_url(provider), headers=headers)
            r.raise_for_status()
            remote = [m["name"] for m in r.json().get("models", [])]
        else:
            r = await client.get(_resolve_models_url(provider), headers=headers)
            r.raise_for_status()
            payload = r.json()
            items = payload.get("data", payload if isinstance(payload, list) else [])
            remote = [m["id"] if isinstance(m, dict) else str(m) for m in items if (isinstance(m, str) or "id" in m)]

    return list(dict.fromkeys([*provider.custom_models, *sorted(remote)]))


async def test_provider_connection(provider: ProviderConfig, api_key: str, test_model: str = "") -> dict:
    t0 = time.perf_counter()
    if test_model.strip():
        slot = ModelSlot(provider_id=provider.id, model=test_model.strip(), temperature=None, timeout_sec=25)
        reply, _ = await call_provider_chat(provider, api_key, slot, "You are a connectivity test.", "Reply with: OK", max_tokens=12)
        return {
            "ok": True,
            "mode": "chat_ping",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "reply": reply.strip()[:80],
        }

    try:
        models = await discover_provider_models(provider, api_key)
        return {
            "ok": True,
            "mode": "models_list",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "model_count": len(models),
            "models": models,
        }
    except Exception as models_err:
        if provider.custom_models:
            slot = ModelSlot(provider_id=provider.id, model=provider.custom_models[0], temperature=None, timeout_sec=25)
            reply, _ = await call_provider_chat(provider, api_key, slot, "Connectivity test.", "Reply with: OK", max_tokens=12)
            return {
                "ok": True,
                "mode": "chat_ping_fallback",
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "reply": reply.strip()[:80],
                "note": f"/models unavailable ({type(models_err).__name__}), verified via chat ping",
            }
        raise


def _one_line(err: Exception, limit: int = 80) -> str:
    return " ".join(str(err).split())[:limit]


class LLMRouter:
    """Multi-provider Senior Trader router with epoch-persisted cooldowns and long-context batch desk."""

    def __init__(self, cfg: AppConfig, log_cb: Optional[Callable[[str], None]] = None):
        self.cfg = cfg
        self.secrets = load_secrets()
        self.log_cb = log_cb or (lambda m: print(m, flush=True))
        self._cooldown_until: dict[str, float] = {}
        self.last_meta: dict = {}
        self.last_errors: list[str] = []

    def load_cooldowns(self, data: dict[str, float]):
        now = time.time()
        self._cooldown_until = {k: float(v) for k, v in (data or {}).items() if float(v) > now}

    def export_cooldowns(self) -> dict[str, float]:
        now = time.time()
        return {k: round(v, 1) for k, v in self._cooldown_until.items() if v > now}

    async def decide(
        self,
        ta_dossier: dict,
        headlines: list[str],
        scorecard: Optional[dict] = None,
    ) -> tuple[TradeDecision, str]:
        packet: dict = {"ta_dossier": ta_dossier}
        if scorecard:
            packet["decision_1_scorecard"] = scorecard
        if headlines:
            packet["relevant_headlines"] = headlines
        payload = json.dumps(packet, separators=(",", ":"))

        last_err: Optional[Exception] = None
        self.last_errors = []
        now = time.time()

        for idx, slot in enumerate(self.cfg.model_chain):
            slot_key = f"{slot.provider_id}:{slot.model}"
            if now < self._cooldown_until.get(slot_key, 0.0):
                self.last_errors.append(f"{slot.model}: cooldown")
                continue

            provider = self.cfg.get_provider(slot.provider_id)
            if not provider or not provider.enabled:
                continue

            api_key = resolve_api_key(provider, self.secrets)
            if provider.auth_type != "none" and not api_key and provider.kind in ("google_ai_studio", "openrouter"):
                self.log_cb(f"[LLM skip] {slot_key}: missing API key")
                continue

            max_attempts = 2 if idx == 0 else 1
            for attempt in range(max_attempts):
                t0 = time.perf_counter()
                try:
                    raw, usage = await call_provider_chat(provider, api_key, slot, self.cfg.system_prompt, payload)
                    latency_ms = int((time.perf_counter() - t0) * 1000)
                    dec = TradeDecision(**extract_json(raw))
                    self.last_meta = {
                        "provider": slot.provider_id,
                        "model": slot.model,
                        "latency_ms": latency_ms,
                        "fallback_used": idx > 0,
                        **usage,
                    }
                    if idx > 0:
                        self.log_cb(f"[LLM fallback ok] {slot_key} ({latency_ms}ms)")
                    return dec, raw

                except ProviderHTTPError as e:
                    last_err = e
                    if e.status_code == 401:
                        self.last_errors.append(f"{slot.model}: 401")
                        self._cooldown_until[slot_key] = time.time() + 3600
                        break
                    elif e.status_code == 404:
                        self.last_errors.append(f"{slot.model}: 404")
                        self._cooldown_until[slot_key] = time.time() + 3600
                        break
                    elif e.status_code == 429:
                        is_daily = any(w in str(e).lower() for w in ("perday", "daily", "rpd"))
                        cd_sec = 14400 if is_daily else 900
                        self.last_errors.append(f"{slot.model}: 429({'day' if is_daily else 'min'})")
                        self._cooldown_until[slot_key] = time.time() + cd_sec
                        break
                    elif e.status_code in (500, 502, 503, 504):
                        if attempt + 1 < max_attempts:
                            wait_s = 3 * (attempt + 1)
                            self.log_cb(f"[LLM {e.status_code}] {slot_key} busy -> retry in {wait_s}s")
                            await asyncio.sleep(wait_s)
                            continue
                        self.last_errors.append(f"{slot.model}: {e.status_code}")
                        self._cooldown_until[slot_key] = time.time() + 600
                        break
                    else:
                        self.last_errors.append(f"{slot.model}: {_one_line(e)}")
                        break
                except (httpx.TimeoutException, asyncio.TimeoutError) as e:
                    last_err = e
                    self.last_errors.append(f"{slot.model}: timeout>{slot.timeout_sec}s")
                    self._cooldown_until[slot_key] = time.time() + 300
                    break
                except Exception as e:
                    last_err = e
                    self.last_errors.append(f"{slot.model}: {type(e).__name__}: {_one_line(e, 55)}")
                    break

        return TradeDecision(action="HOLD", confidence=0, thesis=f"LLM fallback after retries: {last_err}"), ""

    async def decide_batch(
        self,
        candidates: list[dict],
        headlines: list[str],
        btc_context: Optional[dict],
        open_positions: list[dict],
        avail_slots: int,
        relative_strength: Optional[list[dict]] = None,
        recent_trades: Optional[list[dict]] = None,
    ) -> tuple[dict[str, TradeDecision], bool]:
        """
        Long-context Hedge Fund Desk call with 2-round jittered retry on 503/timeouts.
        Evaluates ALL open positions AND all Stage-2 candidates side-by-side in ONE request.
        """
        batch_prompt = (
            self.cfg.system_prompt
            + "

PORTFOLIO BATCH DESK MODE (SINGLE ATOMIC REVIEW):
"
            + f"- You are reviewing {len(open_positions)} OPEN position(s) and {len(candidates)} NEW candidate(s) simultaneously.
"
            + f"- Currently available new portfolio slots: {avail_slots} (plus any slot you free via CLOSE).
"
            + "- For OPEN positions, return HOLD, MOVE_SL (to tighten SL and lock profit), or CLOSE (if structure broke).
"
            + "- For NEW candidates, compare their 32-bar exec_ohlcv_csv, 16-bar htf4_ohlcv_csv, D1 chase_risk, funding/OI, and the cross-market relative_strength_table.
"
            + "- Pick ONLY the cleanest leader(s) for longs / weakest laggard(s) for shorts. Do NOT open opposite-direction correlated crypto trades at the same time!
"
            + "- Check recent_closed_trades to adapt to the current session.
"
            + 'Respond ONLY with valid JSON mapping each reviewed symbol to its decision:
'
            + '{"decisions": {"SYMBOL": {"action": "HOLD|OPEN_LONG|OPEN_SHORT|CLOSE|MOVE_SL", '
            + '"stop_loss": 0.0, "take_profit": 0.0, "confidence": 0, "thesis": "2 concise sentences"}}}'
        )
        packet = {
            "available_slots": avail_slots,
            "btc_leader_context": btc_context,
            "relative_strength_table": relative_strength or [],
            "recent_closed_trades": recent_trades or [],
            "relevant_headlines": headlines[:14],
            "open_positions": open_positions,
            "candidates": candidates,
        }
        payload = json.dumps(packet, separators=(",", ":"))
        valid_syms = {c["symbol"] for c in candidates} | {p["symbol"] for p in open_positions}

        self.last_errors = []

        # Up to 2 full rounds across the chain so brief global 503 storms recover cleanly
        for round_idx in range(2):
            now = time.time()
            transient_keys: list[str] = []

            for idx, slot in enumerate(self.cfg.model_chain):
                slot_key = f"{slot.provider_id}:{slot.model}"
                if now < self._cooldown_until.get(slot_key, 0.0):
                    if round_idx == 0:
                        self.last_errors.append(f"{slot.model}: cooldown")
                    continue

                provider = self.cfg.get_provider(slot.provider_id)
                if not provider or not provider.enabled:
                    continue

                api_key = resolve_api_key(provider, self.secrets)
                if provider.auth_type != "none" and not api_key and provider.kind in ("google_ai_studio", "openrouter"):
                    continue

                # Give every model retries on transient 503/504 spikes
                max_attempts = 3 if idx == 0 else 2
                for attempt in range(max_attempts):
                    t0 = time.perf_counter()
                    try:
                        raw, usage = await call_provider_chat(provider, api_key, slot, batch_prompt, payload)
                        latency_ms = int((time.perf_counter() - t0) * 1000)
                        parsed = extract_json(raw)
                        dec_map = parsed.get("decisions") if isinstance(parsed.get("decisions"), dict) else parsed
                        out: dict[str, TradeDecision] = {}
                        for sym, val in (dec_map or {}).items():
                            if sym in valid_syms and isinstance(val, dict):
                                out[sym] = TradeDecision(**val)
                        if not out:
                            raise ValueError("Batch JSON returned 0 matching symbols")

                        self.last_meta = {
                            "provider": slot.provider_id,
                            "model": slot.model,
                            "latency_ms": latency_ms,
                            "fallback_used": idx > 0 or round_idx > 0,
                            **usage,
                        }
                        if idx > 0 or round_idx > 0:
                            self.log_cb(f"[LLM batch ok R{round_idx+1}] {slot_key} ({latency_ms}ms)")
                        return out, False

                    except ProviderHTTPError as e:
                        if e.status_code in (401, 404):
                            self.last_errors.append(f"{slot.model}: {e.status_code}")
                            self._cooldown_until[slot_key] = time.time() + 3600
                            break
                        elif e.status_code == 429:
                            is_daily = any(w in str(e).lower() for w in ("perday", "daily", "rpd"))
                            cd_sec = 14400 if is_daily else 900
                            self.last_errors.append(f"{slot.model}: 429({'day' if is_daily else 'min'})")
                            self._cooldown_until[slot_key] = time.time() + cd_sec
                            break
                        elif e.status_code in (500, 502, 503, 504):
                            if attempt + 1 < max_attempts:
                                wait_s = 3.0 * (attempt + 1) + random.uniform(0.5, 2.0)
                                self.log_cb(f"[LLM {e.status_code}] {slot_key} busy -> retry in {wait_s:.1f}s")
                                await asyncio.sleep(wait_s)
                                continue
                            self.last_errors.append(f"{slot.model}: {e.status_code}")
                            self._cooldown_until[slot_key] = time.time() + 120
                            transient_keys.append(slot_key)
                            break
                        else:
                            self.last_errors.append(f"{slot.model}: {_one_line(e)}")
                            break
                    except (httpx.TimeoutException, asyncio.TimeoutError):
                        if attempt + 1 < max_attempts:
                            wait_s = 2.0 + random.uniform(0.5, 1.5)
                            self.log_cb(f"[LLM timeout] {slot_key} >{slot.timeout_sec}s -> retry in {wait_s:.1f}s")
                            await asyncio.sleep(wait_s)
                            continue
                        self.last_errors.append(f"{slot.model}: timeout>{slot.timeout_sec}s")
                        self._cooldown_until[slot_key] = time.time() + 120
                        transient_keys.append(slot_key)
                        break
                    except Exception as e:
                        self.last_errors.append(f"{slot.model}: {type(e).__name__}: {_one_line(e, 55)}")
                        break

            # If at least one model failed purely on transient 503/timeout, pause & run Round 2!
            if round_idx == 0 and transient_keys:
                pause_s = 10.0 + random.uniform(1.0, 3.0)
                self.log_cb(f"[LLM Round-1 503/timeout storm] waiting {pause_s:.1f}s before Round 2...")
                await asyncio.sleep(pause_s)
                for k in transient_keys:
                    self._cooldown_until.pop(k, None)
            else:
                break

        return {}, True
