import asyncio
import json
import logging
import os
import re
import uuid
from typing import Literal, Optional
import litellm
from pydantic import BaseModel, Field, field_validator
from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

litellm.suppress_debug_info = True
logging.getLogger("LiteLLM").setLevel(logging.CRITICAL)
logging.getLogger("google.adk").setLevel(logging.CRITICAL)
logging.getLogger("google_adk").setLevel(logging.CRITICAL)


class TradeDecision(BaseModel):
    action: Literal["HOLD", "OPEN_LONG", "OPEN_SHORT", "CLOSE", "MOVE_SL"] = "HOLD"
    stop_loss: float = Field(default=0.0, description="Exact invalidation price (0 if HOLD/CLOSE)")
    take_profit: float = Field(default=0.0, description="Target exit price (0 if HOLD/CLOSE/MOVE_SL)")
    confidence: int = Field(default=0, ge=0, le=100)
    thesis: str = Field(default="", description="2-3 concise sentences explaining the setup")

    @field_validator("confidence", mode="before")
    @classmethod
    def _coerce_confidence(cls, v):
        if isinstance(v, float):
            if 0.0 < v <= 1.0:
                return int(round(v * 100))
            return int(round(v))
        return v


def _extract_json(text: str) -> dict:
    """Safely extracts the first valid JSON object even with fences or trailing text."""
    cleaned = text.strip()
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


class ADKTradingTeam:
    """Single-call Senior Trader ADK agent (Decision-1 handles gating & headline filtering)."""

    def __init__(self, llm_cfg: dict):
        provider = str(llm_cfg.get("provider", "")).strip().lower()
        api_base = llm_cfg.get("api_base")
        if llm_cfg.get("api_key"):
            api_key = str(llm_cfg["api_key"]).strip()
        else:
            raw_ref = str(llm_cfg.get("api_key_env", "GEMINI_DECISIONS_API_KEY")).strip()
            if raw_ref.startswith(("sk-", "AIza", "AQ.")):
                api_key = raw_ref
            else:
                api_key = (
                    os.environ.get(raw_ref)
                    or os.environ.get("GEMINI_DECISIONS_API_KEY")
                    or os.environ.get("GEMINI_API_KEY")
                    or os.environ.get("GOOGLE_API_KEY")
                    or os.environ.get("OPENROUTER_API_KEY")
                    or os.environ.get("OPENAI_API_KEY")
                    or ""
                ).strip()

        if not api_key:
            env_hint = llm_cfg.get("api_key_env", "GEMINI_DECISIONS_API_KEY")
            raise RuntimeError(
                f"LLM API key is EMPTY! Set $env:{env_hint}='...' in PowerShell "
                "(or put api_key in config.yaml)."
            )

        model_names = [llm_cfg["trader_model"]] + list(llm_cfg.get("fallback_models", []))
        seen_models: set[str] = set()
        unique_models = [m for m in model_names if not (m in seen_models or seen_models.add(m))]

        instruction = (
            "You are an active, disciplined swing trader managing a multi-asset paper account.\n"
            "All math, 2-3% dynamic sizing, partial take-profits (+1.2R), breakeven shifts, and ATR trailing stops "
            "are handled automatically by Python. Because downside is strictly capped per trade, you do NOT need "
            "95% certainty—a clean ~55-65% directional edge with >= 1:2.0 R:R is strongly profitable over time.\n\n"
            "VALID ENTRY PLAYBOOKS (take the trade if ONE of these clearly sets up):\n"
            "1. TREND PULLBACK (Preferred): Daily and 4H regimes agree (both bullish or both bearish), AND "
            "price has bounced/dipped back closer to EMA20/EMA50 or prior structure. A 1-3 candle bounce "
            "inside a strong downtrend is NOT 'conflicting'—it is a textbook SHORT entry!\n"
            "2. MOMENTUM BREAKDOWN / BREAKOUT: Trend and news align AND price breaks a key support "
            "or resistance zone on elevated volume (>= 1.3x avg). Do NOT skip purely because RSI is low (<30) "
            "or high (>70)—strong trends stay oversold/overbought for days.\n"
            "3. SUPPORT / RESISTANCE REJECTION: Price hits a major Daily support/resistance level and prints "
            "a clear rejection wick on high volume -> counter-trend bounce with tight SL behind the wick.\n\n"
            "WHEN TO HOLD:\n"
            "- Truly flat sideways chop right in the middle of a range with no catalyst.\n"
            "- Strong news directly contradicting the technical direction.\n\n"
            "EXECUTION CONSTRAINTS:\n"
            "- Stop Loss must sit logically beyond structure (1.0x to 3.5x ATR from current_price).\n"
            "- Take Profit must be at least 2.0x farther from current_price than Stop Loss (prefer 2.5-4.5R in strong ADX trends).\n"
            "- If already in an open trade: HOLD unless thesis clearly broke (CLOSE) or profit can be locked (MOVE_SL).\n"
            "- Never assume calendar dates or external events outside the provided packet.\n\n"
            "Respond ONLY with valid JSON:\n"
            '{"action": "HOLD|OPEN_LONG|OPEN_SHORT|CLOSE|MOVE_SL", '
            '"stop_loss": 0.0, "take_profit": 0.0, "confidence": 0, "thesis": "..."}'
        )

        self.session_service = InMemorySessionService()
        self.runners: list[tuple[str, Runner]] = []
        for idx, m_name in enumerate(unique_models):
            use_google_ai = provider in ("google", "google_ai_studio", "ai_studio", "gemini") or (
                not api_base and not str(m_name).startswith(("openai/", "openrouter/"))
            )
            if use_google_ai:
                clean_model = str(m_name).removeprefix("models/")
                llm = Gemini(
                    model=clean_model,
                    client_kwargs={"api_key": api_key},
                    retry_options=types.HttpRetryOptions(attempts=2),
                )
            else:
                llm = LiteLlm(model=m_name, api_base=api_base, api_key=api_key, timeout=45)
            agent = LlmAgent(
                name=f"senior_trader_agent_{idx}" if idx else "senior_trader_agent",
                model=llm,
                instruction=instruction,
                output_key="trade_decision_raw",
            )
            self.runners.append(
                (
                    m_name,
                    Runner(
                        agent=agent,
                        app_name="adk_trader",
                        session_service=self.session_service,
                    ),
                )
            )
        self.trader_agent = self.runners[0][1].agent
        self.runner = self.runners[0][1]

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

        async def _run_once(runner: Runner) -> str:
            session_id = f"tick-{uuid.uuid4().hex[:10]}"
            await self.session_service.create_session(
                app_name="adk_trader", user_id="trader", session_id=session_id
            )
            msg = types.Content(role="user", parts=[types.Part(text=payload)])
            text = ""
            async for event in runner.run_async(
                user_id="trader", session_id=session_id, new_message=msg
            ):
                if event.is_final_response() and event.content and event.content.parts:
                    text = "".join(
                        p.text
                        for p in event.content.parts
                        if p.text and not getattr(p, "thought", False)
                    )
            return text

        final_text = ""
        last_err: Optional[Exception] = None
        for m_idx, (m_name, runner) in enumerate(self.runners):
            attempts = 2 if m_idx == 0 else 1
            for attempt in range(attempts):
                try:
                    final_text = await asyncio.wait_for(_run_once(runner), timeout=75.0)
                    last_err = None
                    break
                except asyncio.TimeoutError as e:
                    last_err = e
                    print(f"  [LLM timeout] {m_name} >75s", flush=True)
                except Exception as e:
                    last_err = e
                    msg_low = str(e).lower()
                    if "401" in msg_low or "authentication" in msg_low or "unauthorized" in msg_low or "api_key_invalid" in msg_low:
                        raise
                    short_err = str(e).splitlines()[-1][:140]
                    print(f"  [LLM {type(e).__name__}] {m_name}: {short_err}", flush=True)
                if attempt + 1 < attempts:
                    await asyncio.sleep(3)
            if last_err is None:
                if m_idx > 0:
                    print(f"  [LLM fallback ok] used {m_name}", flush=True)
                break

        if last_err is not None:
            return TradeDecision(action="HOLD", confidence=0, thesis=f"LLM fallback after retries: {last_err}"), ""

        try:
            decision = TradeDecision(**_extract_json(final_text))
        except Exception as e:
            decision = TradeDecision(action="HOLD", confidence=0, thesis=f"JSON parse fallback: {e}")

        return decision, final_text