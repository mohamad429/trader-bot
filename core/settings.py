import json
import os
from pathlib import Path
from typing import Literal, Optional
import yaml
from pydantic import BaseModel, Field

CONFIG_PATH = Path("data/app_config.json")
SECRETS_PATH = Path("data/secrets.json")
LEGACY_YAML = Path("config.yaml")

DEFAULT_SYSTEM_PROMPT = (
    "You are an active, disciplined swing trader managing a multi-asset paper account.\n"
    "All math, 2-3% dynamic sizing, partial take-profits (+1.2R), breakeven shifts, and ATR trailing stops "
    "are handled automatically by Python. Because downside is strictly capped per trade, you do NOT need "
    "95% certainty—a clean ~55-65% directional edge with >= 1:2.0 R:R is strongly profitable over time.\n\n"
    "VALID ENTRY PLAYBOOKS (take the trade if ONE of these clearly sets up):\n"
    "1. TREND PULLBACK (Preferred): Daily and 4H regimes agree (both bullish or both bearish), AND "
    "price has bounced/dipped back closer to EMA20/EMA50 or prior structure.\n"
    "2. MOMENTUM BREAKDOWN / BREAKOUT: Trend and news align AND price breaks a key support "
    "or resistance zone on elevated volume (>= 1.3x avg).\n"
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


class ProviderConfig(BaseModel):
    id: str
    name: str
    kind: Literal["openai_compatible", "google_ai_studio", "openrouter", "ollama", "anthropic"] = "openai_compatible"
    enabled: bool = True
    base_url: str = ""
    auth_type: Literal["bearer", "x-api-key", "x-goog-api-key", "none"] = "bearer"
    extra_headers: dict[str, str] = Field(default_factory=dict)
    custom_models: list[str] = Field(default_factory=list)  # Manual models if proxy hides /models
    verify_ssl: bool = True
    api_key_env: str = ""
    has_key: bool = False  # computed for UI only


class ModelSlot(BaseModel):
    provider_id: str
    model: str
    temperature: Optional[float] = 0.2  # set None/blank for reasoning models that reject temperature
    timeout_sec: int = 60


class DecisionGateConfig(BaseModel):
    enabled: bool = True
    provider_id: str = "google_ai_studio"
    endpoint: str = "https://generativelanguage.googleapis.com/v1beta/decisions"
    model: str = "gemini-decision-1"
    adx_min: float = 14.0
    entry_conf_min: float = 0.48
    min_setup_quality: float = 0.65
    escalate_threshold: float = 0.50
    headline_relevance_min: float = 0.55
    min_delay_sec: float = 1.2
    max_tpm: int = 42000


class MarketConfig(BaseModel):
    symbols: list[str] = Field(default_factory=lambda: ["BTCUSDT", "ETHUSDT", "SOLUSDT", "PAXGUSDT"])
    starting_balance: float = 1000.0


class RiskConfig(BaseModel):
    risk_per_trade_pct: float = 0.03
    high_conv_risk_pct: float = 0.045
    max_portfolio_risk_pct: float = 0.12
    max_open_positions: int = 4
    max_crypto_same_side: int = 2
    allow_hedged_crypto: bool = False
    min_rr: float = 1.6
    min_confidence: int = 52
    min_sl_atr_mult: float = 0.8
    max_sl_atr_mult: float = 4.0
    max_leverage: float = 5.0
    max_total_leverage: float = 10.0
    fee_rate: float = 0.0005
    slippage_rate: float = 0.0003
    daily_loss_limit_pct: float = 0.10
    cooldown_hours_after_loss: int = 3
    partial_tp_r: float = 1.0
    partial_tp_frac: float = 0.40
    trail_atr_mult: float = 1.5
    max_stale_hours: int = 36


class AppConfig(BaseModel):
    providers: list[ProviderConfig] = Field(default_factory=lambda: [
        ProviderConfig(
            id="google_ai_studio",
            name="Google AI Studio",
            kind="google_ai_studio",
            base_url="https://generativelanguage.googleapis.com/v1beta",
            auth_type="x-goog-api-key",
            api_key_env="GEMINI_DECISIONS_API_KEY",
        ),
        ProviderConfig(
            id="openrouter",
            name="OpenRouter",
            kind="openrouter",
            base_url="https://openrouter.ai/api/v1",
            auth_type="bearer",
            api_key_env="OPENROUTER_API_KEY",
        ),
        ProviderConfig(
            id="ollama",
            name="Ollama (Local)",
            kind="ollama",
            base_url="http://localhost:11434/v1",
            auth_type="none",
        ),
        ProviderConfig(
            id="lmstudio",
            name="LM Studio (Local)",
            kind="openai_compatible",
            base_url="http://localhost:1234/v1",
            auth_type="none",
        ),
    ])
    model_chain: list[ModelSlot] = Field(default_factory=lambda: [
        ModelSlot(provider_id="google_ai_studio", model="gemini-4-hydrogen", timeout_sec=60),
    ])
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    decisions: DecisionGateConfig = Field(default_factory=DecisionGateConfig)
    market: MarketConfig = Field(default_factory=MarketConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)

    def get_provider(self, provider_id: str) -> Optional[ProviderConfig]:
        return next((p for p in self.providers if p.id == provider_id), None)


def load_secrets() -> dict[str, str]:
    if not SECRETS_PATH.exists():
        return {}
    return json.loads(SECRETS_PATH.read_text(encoding="utf-8"))


def save_secrets(secrets: dict[str, str]):
    SECRETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SECRETS_PATH.write_text(json.dumps(secrets, indent=2), encoding="utf-8")


def resolve_api_key(provider: ProviderConfig, secrets: Optional[dict[str, str]] = None) -> str:
    # 1. Explicit environment variables ALWAYS win (safe for CI & local overrides)
    if provider.api_key_env and os.environ.get(provider.api_key_env):
        return os.environ[provider.api_key_env].strip()
    if provider.kind == "google_ai_studio":
        env_key = (
            os.environ.get("GEMINI_DECISIONS_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        ).strip()
        if env_key:
            return env_key
    # 2. Local secrets.json (set via Web UI)
    sec = secrets if secrets is not None else load_secrets()
    if sec.get(provider.id):
        return sec[provider.id].strip()
    # 3. Fallback to local config.yaml if present for quick local testing
    if provider.kind == "google_ai_studio" and LEGACY_YAML.exists():
        try:
            raw = yaml.safe_load(LEGACY_YAML.read_text(encoding="utf-8")) or {}
            ykey = str((raw.get("decisions") or {}).get("api_key") or (raw.get("llm") or {}).get("api_key") or "").strip()
            if ykey:
                return ykey
        except Exception:
            pass
    return ""


def load_config() -> AppConfig:
    if CONFIG_PATH.exists():
        cfg = AppConfig.model_validate_json(CONFIG_PATH.read_text(encoding="utf-8"))
    else:
        cfg = AppConfig()
        if LEGACY_YAML.exists():
            raw = yaml.safe_load(LEGACY_YAML.read_text(encoding="utf-8")) or {}
            if "market" in raw:
                syms = raw["market"].get("symbols") or [raw["market"].get("symbol", "BTCUSDT")]
                cfg.market = MarketConfig(
                    symbols=syms,
                    starting_balance=float(raw["market"].get("starting_balance", 1000.0)),
                )
            if "risk" in raw:
                cfg.risk = RiskConfig(**{k: v for k, v in raw["risk"].items() if k in RiskConfig.model_fields})
            if "decisions" in raw:
                d = raw["decisions"]
                cfg.decisions = DecisionGateConfig(**{k: v for k, v in d.items() if k in DecisionGateConfig.model_fields})
                if d.get("api_key"):
                    sec = load_secrets()
                    sec.setdefault("google_ai_studio", str(d["api_key"]).strip())
                    save_secrets(sec)
            if "llm" in raw:
                l = raw["llm"]
                models = [l["trader_model"]] + list(l.get("fallback_models", []))
                cfg.model_chain = [ModelSlot(provider_id="google_ai_studio", model=m) for m in models if m]
        save_config(cfg)

    sec = load_secrets()
    for p in cfg.providers:
        p.has_key = bool(resolve_api_key(p, sec))
    return cfg


def save_config(cfg: AppConfig):
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    dump = cfg.model_dump()
    for p in dump["providers"]:
        p["has_key"] = False
    CONFIG_PATH.write_text(json.dumps(dump, indent=2), encoding="utf-8")


# In core/settings.py -> to_legacy_cfg_dict(cfg: AppConfig)
def to_legacy_cfg_dict(cfg: AppConfig) -> dict:
    sec = load_secrets()
    ai_studio = cfg.get_provider(cfg.decisions.provider_id) or cfg.get_provider("google_ai_studio")
    dec_dict = cfg.decisions.model_dump()
    if ai_studio:
        dec_dict["api_key"] = resolve_api_key(ai_studio, sec)
        if ai_studio.base_url:
            dec_dict["endpoint"] = f"{ai_studio.base_url.rstrip('/')}/decisions"
    else:
        dec_dict["api_key"] = ""
    return {
        "decisions": dec_dict,
        "market": {
            "symbol": cfg.market.symbols[0] if cfg.market.symbols else "BTCUSDT",
            "symbols": cfg.market.symbols,
            "starting_balance": cfg.market.starting_balance,
        },
        "risk": cfg.risk.model_dump(),
    }