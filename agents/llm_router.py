import asyncio
import json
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
    # Custom user headers always win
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
                "max_tokens": max_tokens or 1024,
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

        # OpenAI-compatible (Magpie, OpenRouter, Ollama, LM Studio, vLLM, LiteLLM, Groq, etc.)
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
        # Some proxies return content as list of blocks
        if isinstance(content, list):
            text = "".join(b.get("text", "") for b in content if isinstance(b, dict))
        else:
            text = content or ""
        usage = data.get("usage", {})
        return text, {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)}


async def discover_provider_models(provider: ProviderConfig, api_key: str) -> list[str]:
    """Queries /models (or Ollama /api/tags) and merges with any manually saved custom_models."""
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

    merged = list(dict.fromkeys([*provider.custom_models, *sorted(remote)]))
    return merged


async def test_provider_connection(provider: ProviderConfig, api_key: str, test_model: str = "") -> dict:
    """
    If test_model is provided, runs a real tiny chat completion ping (works even when proxy disables /models).
    Otherwise tries /models first, and falls back to a chat ping if custom_models is non-empty.
    """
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


class LLMRouter:
    """Multi-provider Senior Trader router with per-slot cooldown."""

    def __init__(self, cfg: AppConfig, log_cb: Optional[Callable[[str], None]] = None):
        self.cfg = cfg
        self.secrets = load_secrets()
        self.log_cb = log_cb or (lambda m: print(m, flush=True))
        self._cooldown_until: dict[str, float] = {}
        self.last_meta: dict = {}
        self.last_errors: list[str] = []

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
        now = time.monotonic()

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

            max_attempts = 3 if idx == 0 else 2
            for attempt in range(max_attempts):
                t0 = time.perf_counter()
                try:
                    raw, usage = await call_provider_chat(
                        provider, api_key, slot, self.cfg.system_prompt, payload
                    )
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
                        self._cooldown_until[slot_key] = time.monotonic() + 3600
                        break
                    elif e.status_code == 429:
                        self.last_errors.append(f"{slot.model}: 429 quota")
                        self._cooldown_until[slot_key] = time.monotonic() + 300
                        break
                    elif e.status_code in (500, 502, 503, 504):
                        if attempt + 1 < max_attempts:
                            wait_s = 3 * (attempt + 1)
                            self.log_cb(f"[LLM {e.status_code}] {slot_key} busy -> retry in {wait_s}s")
                            await asyncio.sleep(wait_s)
                            continue
                        self.last_errors.append(f"{slot.model}: HTTP {e.status_code} (3x)")
                        break
                    else:
                        self.last_errors.append(f"{slot.model}: {str(e)[:80]}")
                        break
                except (httpx.TimeoutException, asyncio.TimeoutError) as e:
                    last_err = e
                    if attempt + 1 < max_attempts:
                        await asyncio.sleep(2)
                        continue
                    self.last_errors.append(f"{slot.model}: timeout>{slot.timeout_sec}s")
                    break
                except Exception as e:
                    last_err = e
                    self.last_errors.append(f"{slot.model}: {type(e).__name__}: {str(e)[:60]}")
                    break

        return (
            TradeDecision(action="HOLD", confidence=0, thesis=f"LLM fallback after retries: {last_err}"),
            "",
        )
    async def decide_batch(
        self,
        candidates: list[dict],
        headlines: list[str],
        btc_context: Optional[dict],
        open_positions: list[dict],
        avail_slots: int,
    ) -> tuple[dict[str, TradeDecision], bool]:
        """Evaluates all passing setups in ONE single LLM call. Returns (decisions_by_sym, all_failed)."""
        batch_prompt = (
            self.cfg.system_prompt
            + "\n\nPORTFOLIO BATCH MODE:\n"
            + f"You are evaluating {len(candidates)} candidate setups simultaneously with {avail_slots} open portfolio slot(s) available.\n"
            + "Compare them side-by-side and approve ONLY the best non-redundant setup(s) (or HOLD on weak ones).\n"
            + 'Respond ONLY with valid JSON mapping each candidate symbol to its decision:\n'
            + '{"decisions": {"SYMBOL": {"action": "HOLD|OPEN_LONG|OPEN_SHORT", '
            + '"stop_loss": 0.0, "take_profit": 0.0, "confidence": 0, "thesis": "..."}}}'
        )
        packet = {
            "available_slots": avail_slots,
            "btc_leader_context": btc_context,
            "open_positions": open_positions,
            "relevant_headlines": headlines,
            "candidates": candidates,
        }
        payload = json.dumps(packet, separators=(",", ":"))
        cand_syms = {c["symbol"] for c in candidates}

        last_err: Optional[Exception] = None
        self.last_errors = []
        now = time.monotonic()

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
                continue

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
                        if sym in cand_syms and isinstance(val, dict):
                            out[sym] = TradeDecision(**val)
                    if not out:
                        raise ValueError("Batch JSON returned 0 matching candidate symbols")

                    self.last_meta = {
                        "provider": slot.provider_id,
                        "model": slot.model,
                        "latency_ms": latency_ms,
                        "fallback_used": idx > 0,
                        **usage,
                    }
                    if idx > 0:
                        self.log_cb(f"[LLM batch fallback ok] {slot_key} ({latency_ms}ms)")
                    return out, False

                except ProviderHTTPError as e:
                    last_err = e
                    if e.status_code == 401:
                        self.last_errors.append(f"{slot.model}: 401")
                        self._cooldown_until[slot_key] = time.monotonic() + 3600
                        break
                    elif e.status_code == 429:
                        self.last_errors.append(f"{slot.model}: 429 quota")
                        self._cooldown_until[slot_key] = time.monotonic() + 300
                        break
                    elif e.status_code in (500, 502, 503, 504):
                        if attempt + 1 < max_attempts:
                            wait_s = 3 * (attempt + 1)
                            self.log_cb(f"[LLM {e.status_code}] {slot_key} busy -> retry in {wait_s}s")
                            await asyncio.sleep(wait_s)
                            continue
                        self.last_errors.append(f"{slot.model}: HTTP {e.status_code} (3x)")
                        break
                    else:
                        self.last_errors.append(f"{slot.model}: {str(e)[:80]}")
                        break
                except (httpx.TimeoutException, asyncio.TimeoutError) as e:
                    last_err = e
                    if attempt + 1 < max_attempts:
                        await asyncio.sleep(2)
                        continue
                    self.last_errors.append(f"{slot.model}: timeout>{slot.timeout_sec}s")
                    break
                except Exception as e:
                    last_err = e
                    self.last_errors.append(f"{slot.model}: {type(e).__name__}: {str(e)[:60]}")
                    break

        return {}, True
