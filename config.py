"""
config.py — loads .env once, exposes typed settings to all modules.

Every other file imports from here:
    from config import cfg
    print(cfg.pulse_capital)
"""

import os
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Load .env manually — no python-dotenv dependency needed
# ---------------------------------------------------------------------------
def _load_env(path: str = ".env"):
    env_path = Path(path)
    if not env_path.exists():
        print(f"[Config] No .env found at {env_path.resolve()} — using environment variables / defaults")
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip()
            # Don't override vars already set in the shell environment
            if key not in os.environ:
                os.environ[key] = val

_load_env()


def _str(key: str, default: str) -> str:
    return os.environ.get(key, default)

def _float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (ValueError, TypeError):
        return default

def _int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (ValueError, TypeError):
        return default


@dataclass
class Config:
    # ── Capital ──────────────────────────────────────────────────────────
    pulse_capital:     float = 0.0
    narrative_capital: float = 0.0
    options_capital:   float = 0.0

    # ── Server ───────────────────────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000

    # ── Models ───────────────────────────────────────────────────────────
    pulse_model:     str = "ProsusAI/finbert"
    narrative_model: str = "mistralai/Mistral-7B-Instruct-v0.3"
    pulse_device:    str = "cpu"
    narrative_device:str = "cuda"

    # ── Pulse trading ────────────────────────────────────────────────────
    pulse_signal_threshold:  float = 1.5
    pulse_vol_ratio:         float = 2.0
    pulse_stop_loss:         float = 0.02
    pulse_profit_target:     float = 0.05
    pulse_max_positions:     int   = 4
    pulse_max_position_pct:  float = 0.25
    pulse_cooldown_minutes:  float = 30.0
    pulse_max_hold_hours:    float = 4.0
    pulse_half_life_minutes: float = 6.0

    # ── Narrative trading ────────────────────────────────────────────────
    narrative_signal_threshold:   float = 1.0
    narrative_vol_ratio:          float = 1.5
    narrative_stop_loss:          float = 0.15
    narrative_profit_target:      float = 0.50
    narrative_max_positions:      int   = 6
    narrative_max_position_pct:   float = 0.20
    narrative_max_sector_pct:     float = 0.30
    narrative_trend_windows:      int   = 2
    narrative_sentiment_dead_hrs: float = 24.0

    # ── Options trading ──────────────────────────────────────────────────
    options_signal_threshold:   float = 1.0
    options_vol_ratio:          float = 1.5
    options_stop_loss:          float = 0.50     # 50% of option premium
    options_profit_target:      float = 2.00     # 200% of option premium
    options_max_positions:      int   = 6
    options_max_position_pct:   float = 0.15     # 15% per position
    options_max_sector_pct:     float = 0.25     # 25% per sector
    options_trend_windows:      int   = 2
    options_sentiment_dead_hrs: float = 24.0
    options_min_iv:             float = 0.30     # Min implied volatility
    options_max_iv:             float = 1.50     # Max implied volatility
    options_target_delta:       float = 0.30     # Target ~30 delta
    options_dte_min:            int   = 20       # Min days to expiry
    options_dte_max:            int   = 45       # Max days to expiry
    options_min_volume:         int   = 10       # Min option volume
    options_min_oi:             int   = 50       # Min open interest

    # ── Reddit ───────────────────────────────────────────────────────────
    reddit_user_agent:       str   = "HypeTrader/1.0 (paper trading bot)"
    reddit_request_delay:    float = 2.0
    reddit_cache_ttl_pulse:  int   = 60
    reddit_cache_ttl_narrative: int = 360
    stocktwits_api_key:      str   = ""
    stocktwits_auth_header:  str   = ""
    stocktwits_api_user:     str   = ""
    stocktwits_api_password: str   = ""
    stocktwits_api_base:     str   = "https://api-gw-prd.stocktwits.com"

    # ── Cycle intervals ──────────────────────────────────────────────────
    pulse_cycle_seconds:     int = 300
    narrative_cycle_seconds: int = 21600
    options_cycle_seconds:   int = 21600    # Same as narrative
    price_refresh_seconds:   int = 30


def _build() -> Config:
    return Config(
        pulse_capital            = _float("PULSE_CAPITAL",     5000),
        narrative_capital        = _float("NARRATIVE_CAPITAL", 5000),
        options_capital          = _float("OPTIONS_CAPITAL",   5000),

        host                     = _str("HOST", "0.0.0.0"),
        port                     = _int("PORT", 8000),

        pulse_model              = _str("PULSE_MODEL",     "ProsusAI/finbert"),
        narrative_model          = _str("NARRATIVE_MODEL", "mistralai/Mistral-7B-Instruct-v0.3"),
        pulse_device             = _str("PULSE_DEVICE",     "cpu"),
        narrative_device         = _str("NARRATIVE_DEVICE", "cuda"),

        pulse_signal_threshold   = _float("PULSE_SIGNAL_THRESHOLD",  1.5),
        pulse_vol_ratio          = _float("PULSE_VOL_RATIO",         2.0),
        pulse_stop_loss          = _float("PULSE_STOP_LOSS",         0.02),
        pulse_profit_target      = _float("PULSE_PROFIT_TARGET",     0.05),
        pulse_max_positions      = _int(  "PULSE_MAX_POSITIONS",     4),
        pulse_max_position_pct   = _float("PULSE_MAX_POSITION_PCT",  0.25),
        pulse_cooldown_minutes   = _float("PULSE_COOLDOWN_MINUTES",  30.0),
        pulse_max_hold_hours     = _float("PULSE_MAX_HOLD_HOURS",    4.0),
        pulse_half_life_minutes  = _float("PULSE_HALF_LIFE_MINUTES", 6.0),

        narrative_signal_threshold   = _float("NARRATIVE_SIGNAL_THRESHOLD",    1.0),
        narrative_vol_ratio          = _float("NARRATIVE_VOL_RATIO",           1.5),
        narrative_stop_loss          = _float("NARRATIVE_STOP_LOSS",           0.15),
        narrative_profit_target      = _float("NARRATIVE_PROFIT_TARGET",       0.50),
        narrative_max_positions      = _int(  "NARRATIVE_MAX_POSITIONS",       6),
        narrative_max_position_pct   = _float("NARRATIVE_MAX_POSITION_PCT",    0.20),
        narrative_max_sector_pct     = _float("NARRATIVE_MAX_SECTOR_PCT",      0.30),
        narrative_trend_windows      = _int(  "NARRATIVE_TREND_WINDOWS",       2),
        narrative_sentiment_dead_hrs = _float("NARRATIVE_SENTIMENT_DEAD_HOURS",24.0),

        options_signal_threshold   = _float("OPTIONS_SIGNAL_THRESHOLD",    1.0),
        options_vol_ratio          = _float("OPTIONS_VOL_RATIO",           1.5),
        options_stop_loss          = _float("OPTIONS_STOP_LOSS",           0.50),
        options_profit_target      = _float("OPTIONS_PROFIT_TARGET",       2.00),
        options_max_positions      = _int(  "OPTIONS_MAX_POSITIONS",       6),
        options_max_position_pct   = _float("OPTIONS_MAX_POSITION_PCT",    0.15),
        options_max_sector_pct     = _float("OPTIONS_MAX_SECTOR_PCT",      0.25),
        options_trend_windows      = _int(  "OPTIONS_TREND_WINDOWS",       2),
        options_sentiment_dead_hrs = _float("OPTIONS_SENTIMENT_DEAD_HOURS",24.0),
        options_min_iv             = _float("OPTIONS_MIN_IV",              0.30),
        options_max_iv             = _float("OPTIONS_MAX_IV",              1.50),
        options_target_delta       = _float("OPTIONS_TARGET_DELTA",        0.30),
        options_dte_min            = _int(  "OPTIONS_DTE_MIN",             20),
        options_dte_max            = _int(  "OPTIONS_DTE_MAX",             45),
        options_min_volume         = _int(  "OPTIONS_MIN_VOLUME",          10),
        options_min_oi             = _int(  "OPTIONS_MIN_OI",              50),

        reddit_user_agent        = _str(  "REDDIT_USER_AGENT",          "HypeTrader/1.0 (paper trading bot)"),
        reddit_request_delay     = _float("REDDIT_REQUEST_DELAY",       2.0),
        reddit_cache_ttl_pulse   = _int(  "REDDIT_CACHE_TTL_PULSE",     60),
        reddit_cache_ttl_narrative = _int("REDDIT_CACHE_TTL_NARRATIVE", 360),
        stocktwits_api_key       = _str(  "STOCKTWITS_API_KEY",         ""),
        stocktwits_auth_header   = _str(  "STOCKTWITS_AUTH_HEADER",     ""),
        stocktwits_api_user      = _str(  "STOCKTWITS_API_USER",        ""),
        stocktwits_api_password  = _str(  "STOCKTWITS_API_PASSWORD",    ""),
        stocktwits_api_base      = _str(  "STOCKTWITS_API_BASE",        "https://api-gw-prd.stocktwits.com"),

        pulse_cycle_seconds      = _int("PULSE_CYCLE_SECONDS",     300),
        narrative_cycle_seconds  = _int("NARRATIVE_CYCLE_SECONDS", 21600),
        options_cycle_seconds    = _int("OPTIONS_CYCLE_SECONDS",   21600),
        price_refresh_seconds    = _int("PRICE_REFRESH_SECONDS",   30),
    )


# Single instance imported everywhere
cfg = _build()
