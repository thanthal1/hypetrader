"""
main.py — HypeTrader FastAPI backend.
Three bots: Pulse (day), Narrative (swing), Options (swing via options).
Reddit + sentiment run synchronously in a ThreadPoolExecutor.
Sentiment models are module-level singletons (no pickling).

Discovery system auto-adds new hype tickers via Stocktwits, Finviz,
Unusual Whales, Yahoo screeners, and SEC filings — no Reddit required.

Key upgrades vs previous version
──────────────────────────────────
1. Z-score baseline layer  — signals fire on *deviation* from each ticker's
   own historical mean, not on absolute sentiment.
2. Short-selling safeguards — HTB blacklist, estimated borrow-cost deduction,
   short-only-on-whitelist policy.
3. Confidence-tiered sizing — position size derived from Φ(|z|) confidence
   bands rather than equal-weight splits.
4. Full state persistence  — baseline rolling stats saved/loaded with state.
5. Watchlist system        — discovery runs freely off-hours, pre-warms
   baselines on top candidates, only trades a capped set during market hours.

Start: uvicorn main:app --host 0.0.0.0 --port 8000
"""

import asyncio
import json
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, time as dt_time, timedelta
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from config import cfg
from reddit import HybridScraper, TICKER_SUBREDDITS
from sentiment import run_pulse_sentiment, run_narrative_sentiment
from discovery import DiscoveryEngine, DiscoveryStore

executor = ThreadPoolExecutor(max_workers=1)

# ── Data source selection ─────────────────────────────────────────────────
PRICE_SOURCE  = os.getenv("PRICE_SOURCE", "yahoo").lower()
ALPACA_KEY    = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET = os.getenv("ALPACA_SECRET_KEY", "")

DISCOVERY_CYCLE_SECONDS = int(os.getenv("DISCOVERY_CYCLE_SECONDS", "3600"))

# ── Z-score configuration ─────────────────────────────────────────────────
ZSCORE_WINDOW      = int(os.getenv("ZSCORE_WINDOW", "50"))
ZSCORE_MIN_SAMPLES = int(os.getenv("ZSCORE_MIN_SAMPLES", "10"))
ZSCORE_THRESHOLD   = float(os.getenv("ZSCORE_THRESHOLD", "1.5"))

# ── Watchlist configuration ───────────────────────────────────────────────
WATCHLIST_MAX         = int(os.getenv("WATCHLIST_MAX", "50"))
WATCHLIST_MIN_SAMPLES = int(os.getenv("WATCHLIST_MIN_SAMPLES", "15"))
WATCHLIST_MIN_SCORE   = float(os.getenv("WATCHLIST_MIN_SCORE", "0.35"))

# ── Short-selling policy ──────────────────────────────────────────────────
SHORT_WHITELIST: set = {
    "PLTR", "SMCI", "HOOD", "SOFI", "UPST", "RIVN", "LCID", "CVNA",
}

BORROW_COST_APR: Dict[str, float] = {
    "ASTS":  2.00,
    "MSTR":  1.00,
    "CVNA":  0.80,
    "SOUN":  0.60,
    "IONQ":  0.50,
    "BBAI":  0.50,
    "SERV":  0.60,
    "HIMS":  0.40,
    "RKLB":  0.40,
    "QS":    0.35,
    "OPEN":  0.30,
}
BORROW_COST_DEFAULT = 0.05

HTB_BLACKLIST: set = {
    "APPH", "ASTR", "CRKN", "SPCE", "DNA", "BEAM", "RIG",
}

# ── Persistence ───────────────────────────────────────────────────────────
STATE_FILE = Path("state.json")


# ── Z-score baseline engine ───────────────────────────────────────────────

class SentimentBaseline:
    def __init__(self, window: int = ZSCORE_WINDOW):
        self.window: int = window
        self._history: Dict[str, deque] = {}

    def update(self, ticker: str, raw: float) -> Tuple[float, float, float]:
        if ticker not in self._history:
            self._history[ticker] = deque(maxlen=self.window)
        self._history[ticker].append(raw)
        return self._compute(ticker)

    def get(self, ticker: str) -> Tuple[float, float, float]:
        return self._compute(ticker)

    def _compute(self, ticker: str) -> Tuple[float, float, float]:
        dq = self._history.get(ticker, deque())
        n  = len(dq)
        if n < ZSCORE_MIN_SAMPLES:
            raw = dq[-1] if dq else 0.0
            return raw, 0.0, n
        vals = list(dq)
        mu   = sum(vals) / n
        var  = sum((v - mu) ** 2 for v in vals) / n
        sig  = math.sqrt(var) if var > 1e-9 else 1e-4
        z    = (vals[-1] - mu) / sig
        conf = _normal_cdf(abs(z))
        return round(z, 4), round(conf, 4), n

    def to_dict(self) -> Dict:
        return {ticker: list(dq) for ticker, dq in self._history.items()}

    def load_dict(self, data: Dict):
        for ticker, vals in data.items():
            self._history[ticker] = deque(vals[-self.window:], maxlen=self.window)


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2)))


pulse_baseline     = SentimentBaseline()
narrative_baseline = SentimentBaseline()
options_baseline   = SentimentBaseline()


# ── Short-selling helpers ─────────────────────────────────────────────────

def can_short(ticker: str) -> bool:
    return ticker in SHORT_WHITELIST and ticker not in HTB_BLACKLIST

def daily_borrow_cost_pct(ticker: str) -> float:
    return BORROW_COST_APR.get(ticker, BORROW_COST_DEFAULT) / 365.0

def accrue_borrow_cost(pos: Dict, now: float) -> float:
    if pos["direction"] != "short":
        return 0.0
    days_held  = (now - pos["opened_at"]) / 86400.0
    daily_rate = daily_borrow_cost_pct(pos["ticker"])
    return round(daily_rate * days_held * pos["cost_basis"], 4)


# ── Confidence-tiered position sizing ────────────────────────────────────

def _alloc_from_confidence(conf: float, bot: str) -> float:
    if bot == "pulse":
        if conf >= 0.90: return 0.50
        if conf >= 0.75: return 0.35
        if conf >= 0.60: return 0.25
        return 0.15
    elif bot == "narrative":
        if conf >= 0.90: return 0.40
        if conf >= 0.75: return 0.30
        if conf >= 0.60: return 0.20
        return 0.15
    else:
        if conf >= 0.90: return 0.35
        if conf >= 0.75: return 0.25
        if conf >= 0.60: return 0.20
        return 0.15


# ── Reference data ────────────────────────────────────────────────────────

MARKET_CAP: Dict[str, float] = {
    "RKLB": 4,  "ASTS": 3,  "MSTR": 8,   "CVNA": 12, "PLTR": 40,
    "SOFI": 6,  "RIVN": 10, "LCID": 3,   "IONQ": 2,  "RIG":  4,
    "DNA":  2,  "BEAM": 2,  "APPH": 0.1, "QS":   2,  "SPCE": 0.4,
    "ASTR": 0.2,"SMCI": 18, "BBAI": 0.8, "SOUN": 1.8,"SERV": 0.6,
    "HIMS": 4,  "UPST": 2,  "HOOD": 6,   "OPEN": 1.2,"CRKN": 0.05,
}

SECTOR: Dict[str, str] = {
    "RKLB":"space",  "ASTS":"space",  "SPCE":"space",  "ASTR":"space",
    "MSTR":"crypto", "SOFI":"fintech","HOOD":"fintech", "UPST":"fintech",
    "RIVN":"ev",     "LCID":"ev",
    "IONQ":"quantum","QS":"battery",
    "CVNA":"ecommerce","OPEN":"proptech",
    "PLTR":"ai",     "SMCI":"ai",     "BBAI":"ai",     "SOUN":"ai",
    "DNA":"biotech", "BEAM":"biotech",
    "RIG":"energy",  "APPH":"agtech", "SERV":"robotics",
    "HIMS":"health", "CRKN":"micro",
}

SECTOR_BONUS: Dict[str, float] = {
    "ai": 0.3, "crypto": 0.2, "quantum": 0.2, "space": 0.2,
}

OPTIONS_SKIP: set = {"APPH", "ASTR", "CRKN", "SPCE"}
SKIP_PRICE:   set = {"APPH", "ASTR", "CRKN"}


# ── Market-cap multipliers ────────────────────────────────────────────────

def pulse_mcap_mult(ticker: str) -> float:
    cap   = MARKET_CAP.get(ticker, 5)
    bonus = SECTOR_BONUS.get(SECTOR.get(ticker, ""), 0.0)
    if cap < 1:    base = 0.7
    elif cap < 5:  base = 1.0
    elif cap < 15: base = 1.3
    elif cap < 50: base = 0.8
    else:          base = 0.4
    return base + bonus

def narrative_mcap_mult(ticker: str) -> float:
    cap   = MARKET_CAP.get(ticker, 5)
    bonus = SECTOR_BONUS.get(SECTOR.get(ticker, ""), 0.0)
    if cap < 1:    base = 0.5
    elif cap < 5:  base = 1.0
    elif cap < 15: base = 1.4
    elif cap < 50: base = 0.7
    else:          base = 0.3
    return base + bonus

def options_mcap_mult(ticker: str) -> float:
    cap   = MARKET_CAP.get(ticker, 5)
    bonus = SECTOR_BONUS.get(SECTOR.get(ticker, ""), 0.0)
    if cap < 1:    base = 0.3
    elif cap < 5:  base = 1.2
    elif cap < 15: base = 1.0
    elif cap < 50: base = 0.6
    else:          base = 0.2
    return base + bonus


# ── Price feeds ───────────────────────────────────────────────────────────

YF_URL             = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=5m&range=1d"
ALPACA_SNAP_URL    = "https://data.alpaca.markets/v2/stocks/{ticker}/snapshot"
ALPACA_OPTIONS_URL = "https://data.alpaca.markets/v1beta1/options/snapshots/{ticker}"

async def _fetch_yahoo(ticker: str, client: httpx.AsyncClient) -> Optional[Dict]:
    try:
        r = await client.get(
            YF_URL.format(ticker=ticker),
            timeout=8.0,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        data   = r.json()
        result = (data.get("chart") or {}).get("result")
        if not result:
            return None
        meta   = result[0].get("meta", {})
        price  = meta.get("regularMarketPrice") or meta.get("previousClose")
        if not price:
            return None
        volume = meta.get("regularMarketVolume", 0)
        avg_v  = meta.get("averageDailyVolume10Day") or volume or 1
        prev   = meta.get("previousClose", price)

        vol_ratio_20m = 1.0
        volumes = (result[0].get("indicators", {})
                   .get("quote", [{}])[0].get("volume", []))
        timestamps = result[0].get("timestamp", [])
        if len(volumes) >= 4 and len(timestamps) >= 4:
            recent_vol = sum(v for v in volumes[-4:] if v is not None)
            if recent_vol > 0:
                vol_ratio_20m = round(volume / (recent_vol / 4), 2)

        return {
            "price":         round(float(price), 4),
            "volume":        int(volume),
            "avg_volume":    int(avg_v),
            "prev_close":    round(float(prev), 4),
            "vol_ratio":     round(volume / avg_v, 2) if avg_v else 1.0,
            "vol_ratio_20m": vol_ratio_20m,
            "pct_change":    round((price - prev) / prev * 100, 2) if prev else 0.0,
            "source":        "yahoo",
            "delay_ms":      900000,
        }
    except Exception as e:
        print(f"[Yahoo] {ticker} error: {e}")
        return None

async def _fetch_alpaca(ticker: str, client: httpx.AsyncClient) -> Optional[Dict]:
    if not ALPACA_KEY or not ALPACA_SECRET:
        return None
    try:
        r = await client.get(
            ALPACA_SNAP_URL.format(ticker=ticker),
            headers={
                "APCA-API-KEY-ID":     ALPACA_KEY,
                "APCA-API-SECRET-KEY": ALPACA_SECRET,
            },
            timeout=5.0,
        )
        if r.status_code in (404, 403):
            return None
        r.raise_for_status()
        snap  = r.json()
        quote = snap.get("latestQuote", {})
        daily = snap.get("dailyBar", {})
        prev  = snap.get("prevDailyBar", {})

        bid = quote.get("bp")
        ask = quote.get("ap")
        if bid is None or ask is None:
            return None

        price      = round((bid + ask) / 2, 4)
        volume     = daily.get("v", 0)
        prev_close = prev.get("c", price)
        avg_v      = prev.get("v", volume) or volume or 1

        session_hours    = max(1, (datetime.now(ZoneInfo("America/New_York")).hour - 9))
        est_full_day_vol = volume / session_hours * 6.5
        vol_ratio_20m    = round(est_full_day_vol / (avg_v / 6.5 / 13), 2) if avg_v else 1.0

        return {
            "price":         price,
            "bid":           round(bid, 4),
            "ask":           round(ask, 4),
            "spread":        round(ask - bid, 4),
            "volume":        int(volume),
            "avg_volume":    int(avg_v),
            "prev_close":    round(float(prev_close), 4),
            "vol_ratio":     round(volume / avg_v, 2) if avg_v else 1.0,
            "vol_ratio_20m": vol_ratio_20m,
            "pct_change":    round((price - prev_close) / prev_close * 100, 2) if prev_close else 0.0,
            "source":        "alpaca",
            "delay_ms":      100,
        }
    except Exception as e:
        print(f"[Alpaca] {ticker} error: {e}")
        return None

async def fetch_price(ticker: str, client: httpx.AsyncClient) -> Optional[Dict]:
    if ticker in SKIP_PRICE:
        return None
    if PRICE_SOURCE == "alpaca":
        data = await _fetch_alpaca(ticker, client)
        return data if data else await _fetch_yahoo(ticker, client)
    elif PRICE_SOURCE == "yahoo":
        return await _fetch_yahoo(ticker, client)
    else:
        data = await _fetch_alpaca(ticker, client)
        return data if data else await _fetch_yahoo(ticker, client)


# ── Options chain fetch ───────────────────────────────────────────────────

async def fetch_options_chain(ticker: str, client: httpx.AsyncClient) -> Optional[Dict]:
    if not ALPACA_KEY or not ALPACA_SECRET:
        return None
    try:
        r = await client.get(
            ALPACA_OPTIONS_URL.format(ticker=ticker),
            headers={
                "APCA-API-KEY-ID":     ALPACA_KEY,
                "APCA-API-SECRET-KEY": ALPACA_SECRET,
            },
            timeout=10.0,
        )
        if r.status_code in (404, 403):
            return None
        r.raise_for_status()
        data      = r.json()
        snapshots = data.get("snapshots", {})
        if not snapshots:
            return None

        price = state["prices"].get(ticker, {}).get("price", 0)
        if not price:
            return None

        target_dte     = 35
        best_call      = None
        best_put       = None
        best_call_diff = float("inf")
        best_put_diff  = float("inf")
        now            = datetime.now(ZoneInfo("America/New_York"))

        for symbol, snap in snapshots.items():
            parts = symbol.split("_")
            if len(parts) < 3:
                continue
            expiry_str = parts[1]
            cp         = parts[2][0].upper()
            try:
                expiry = datetime.strptime(expiry_str, "%y%m%d").replace(
                    tzinfo=ZoneInfo("America/New_York")
                )
                dte = (expiry - now).days
            except Exception:
                continue

            if dte < 20 or dte > 60:
                continue

            quote = snap.get("latestQuote", {})
            if not quote:
                continue

            strike = snap.get("greeks", {}).get("strike_price")
            if not strike:
                try:
                    strike = float(parts[2][1:]) if len(parts[2]) > 1 else price
                except Exception:
                    strike = price

            dte_diff    = abs(dte - target_dte)
            strike_diff = abs(strike - price)

            option_data = {
                "symbol": symbol,
                "strike": strike,
                "expiry": expiry_str,
                "dte":    dte,
                "bid":    quote.get("bp", 0),
                "ask":    quote.get("ap", 0),
                "iv":     snap.get("impliedVolatility", 0),
                "delta":  snap.get("greeks", {}).get("delta", 0),
                "gamma":  snap.get("greeks", {}).get("gamma", 0),
                "theta":  snap.get("greeks", {}).get("theta", 0),
                "vega":   snap.get("greeks", {}).get("vega", 0),
                "volume": snap.get("dailyVolume", 0),
                "oi":     snap.get("openInterest", 0),
            }

            if cp == "C":
                if dte_diff < best_call_diff or (
                    dte_diff == best_call_diff
                    and strike_diff < abs(best_call["strike"] - price) if best_call else float("inf")
                ):
                    best_call      = option_data
                    best_call_diff = dte_diff
            elif cp == "P":
                if dte_diff < best_put_diff or (
                    dte_diff == best_put_diff
                    and strike_diff < abs(best_put["strike"] - price) if best_put else float("inf")
                ):
                    best_put      = option_data
                    best_put_diff = dte_diff

        if not best_call or not best_put:
            return None

        return {
            "call":             best_call,
            "put":              best_put,
            "underlying_price": price,
        }
    except Exception as e:
        print(f"[Options] Chain fetch error for {ticker}: {e}")
        return None


# ── Bot state ─────────────────────────────────────────────────────────────

def _init_bot(capital: float) -> Dict:
    return {
        "capital":    capital,
        "cash":       capital,
        "positions":  {},
        "trades":     [],
        "sentiment":  {},
        "cooldowns":  {},
        "scores":     {},
        "adj_scores": {},
        "zscores":    {},
        "equity":     capital,
        "pnl":        0.0,
        "win_rate":   0.0,
        "last_cycle": None,
    }

state = {
    "pulse":       _init_bot(cfg.pulse_capital),
    "narrative":   _init_bot(cfg.narrative_capital),
    "options":     _init_bot(cfg.options_capital),
    "prices":      {},
    "watchlist":   {},   # ticker → {source_score, sector, market_cap, qualified_at, baseline_samples, last_raw}
    "market_open": False,
    "last_update": None,
}

scraper = HybridScraper()
tickers = list(TICKER_SUBREDDITS.keys())

# ── Discovery ─────────────────────────────────────────────────────────────

discovery_store  = DiscoveryStore()
discovery_engine = DiscoveryEngine(discovery_store, known_tickers=set(tickers))


# ── Persistence ───────────────────────────────────────────────────────────

def _save_state():
    try:
        payload = {
            "pulse": {
                k: v for k, v in state["pulse"].items()
                if k not in ("sentiment",)
            },
            "narrative": {
                k: v for k, v in state["narrative"].items()
                if k not in ("sentiment",)
            },
            "options": {
                k: v for k, v in state["options"].items()
                if k not in ("sentiment",)
            },
            "watchlist": state.get("watchlist", {}),
            "baselines": {
                "pulse":     pulse_baseline.to_dict(),
                "narrative": narrative_baseline.to_dict(),
                "options":   options_baseline.to_dict(),
            },
        }
        with open(STATE_FILE, "w") as f:
            json.dump(payload, f, default=str, indent=2)
    except Exception as e:
        print(f"[State] Save error: {e}")

def _load_state():
    if not STATE_FILE.exists():
        return
    try:
        with open(STATE_FILE) as f:
            saved = json.load(f)
        for bot in ("pulse", "narrative", "options"):
            if bot in saved:
                for k, v in saved[bot].items():
                    if k in state.get(bot, {}):
                        state[bot][k] = v
        if "watchlist" in saved:
            state["watchlist"] = saved["watchlist"]
        bl = saved.get("baselines", {})
        if "pulse"     in bl: pulse_baseline.load_dict(bl["pulse"])
        if "narrative" in bl: narrative_baseline.load_dict(bl["narrative"])
        if "options"   in bl: options_baseline.load_dict(bl["options"])
        print(f"[State] Loaded from {STATE_FILE}")
    except Exception as e:
        print(f"[State] Load error: {e}")


# ── Helpers ───────────────────────────────────────────────────────────────

def is_market_open() -> bool:
    et = datetime.now(ZoneInfo("America/New_York"))
    if et.weekday() >= 5:
        return False
    t = et.time()
    return dt_time(9, 30) <= t <= dt_time(16, 0)

def new_position(ticker, direction, entry_price, shares, bot, signal_score, **extra):
    pos = {
        "ticker":         ticker,
        "direction":      direction,
        "entry_price":    entry_price,
        "shares":         shares,
        "cost_basis":     round(entry_price * shares, 2),
        "current_price":  entry_price,
        "unrealized_pnl": 0.0,
        "pnl_pct":        0.0,
        "bot":            bot,
        "signal_score":   signal_score,
        "opened_at":      time.time(),
        "sector":         SECTOR.get(ticker, "other"),
    }
    pos.update(extra)
    return pos

def new_trade(ticker, direction, entry, exit_p, shares, pnl, reason, bot, **extra):
    tr = {
        "ticker":    ticker,
        "direction": direction,
        "entry":     entry,
        "exit":      exit_p,
        "shares":    shares,
        "pnl":       round(pnl, 2),
        "reason":    reason,
        "bot":       bot,
        "closed_at": datetime.utcnow().isoformat(),
    }
    tr.update(extra)
    return tr

def _update_equity(bot_state: Dict):
    unrealized = sum(p["unrealized_pnl"] for p in bot_state["positions"].values())
    cost_basis = sum(p["cost_basis"]     for p in bot_state["positions"].values())
    bot_state["equity"] = round(bot_state["cash"] + cost_basis + unrealized, 2)
    bot_state["pnl"]    = round(bot_state["equity"] - bot_state["capital"], 2)

def _update_win_rate(bot_state: Dict):
    trades = bot_state["trades"]
    if trades:
        bot_state["win_rate"] = round(
            sum(1 for t in trades if t["pnl"] > 0) / len(trades) * 100, 1
        )

def _drawdown_pct(bot_state: Dict) -> float:
    peak = bot_state.get("_peak_equity", bot_state["capital"])
    eq   = bot_state["equity"]
    if eq > peak:
        bot_state["_peak_equity"] = eq
        return 0.0
    return round((peak - eq) / peak * 100, 2) if peak else 0.0

def _sector_used_pct(sector: str, bot_key: str = "narrative") -> float:
    n     = state[bot_key]
    basis = sum(
        pos["cost_basis"] for pos in n["positions"].values()
        if pos["sector"] == sector
    )
    return basis / n["capital"] if n["capital"] else 0.0


# ── Watchlist management ──────────────────────────────────────────────────

def _rebuild_watchlist():
    """
    Promote top-scored graduated tickers into the watchlist (cap: WATCHLIST_MAX).
    Demote anything no longer graduated or below score floor.
    Core tickers from TICKER_SUBREDDITS are always kept regardless of score.
    """
    now       = time.time()
    graduated = discovery_store.graduated()
    core      = set(TICKER_SUBREDDITS.keys())

    # Demote expired/low-score discovered tickers (never demote core)
    for ticker in list(state["watchlist"].keys()):
        if ticker in core:
            continue
        g = graduated.get(ticker)
        if not g or g.source_score < WATCHLIST_MIN_SCORE:
            del state["watchlist"][ticker]
            print(f"[Watchlist] Demoted {ticker}")

    # Always ensure core tickers are present
    for ticker in core:
        if ticker not in state["watchlist"]:
            state["watchlist"][ticker] = {
                "source_score":     1.0,
                "sector":           SECTOR.get(ticker, "other"),
                "market_cap":       MARKET_CAP.get(ticker, 1.0),
                "qualified_at":     now,
                "baseline_samples": 0,
                "last_raw":         0.0,
                "is_core":          True,
            }

    # Promote top discovered graduates up to cap
    ranked = sorted(
        graduated.values(),
        key=lambda g: g.source_score,
        reverse=True,
    )
    for g in ranked:
        if len(state["watchlist"]) >= WATCHLIST_MAX:
            break
        ticker = g.ticker
        if ticker in state["watchlist"]:
            state["watchlist"][ticker]["source_score"] = g.source_score
            continue
        MARKET_CAP.setdefault(ticker, g.market_cap)
        SECTOR.setdefault(ticker, g.sector)
        if ticker not in TICKER_SUBREDDITS:
            TICKER_SUBREDDITS[ticker] = ["wallstreetbets", "stocks"]
        state["watchlist"][ticker] = {
            "source_score":     g.source_score,
            "sector":           g.sector,
            "market_cap":       g.market_cap,
            "qualified_at":     now,
            "baseline_samples": 0,
            "last_raw":         0.0,
            "is_core":          False,
        }
        print(f"[Watchlist] Promoted {ticker} score={g.source_score:.2f} sector={g.sector}")


def _trade_universe() -> List[str]:
    """
    Tickers the bots run sentiment on each cycle.
    Market hours  → watchlist tickers with enough baseline samples + all core tickers.
    Empty watchlist → fall back to original hardcoded set.
    """
    if state["watchlist"]:
        core    = set(TICKER_SUBREDDITS.keys())
        warmed  = [
            t for t, v in state["watchlist"].items()
            if v["baseline_samples"] >= WATCHLIST_MIN_SAMPLES or t in core
        ]
        # de-dup, warmed first
        return list(dict.fromkeys(warmed))
    return list(TICKER_SUBREDDITS.keys())


async def watchlist_warmup_cycle():
    """
    Off-hours only. Runs FinBERT on every watchlist ticker to pre-warm
    z-score baselines so signals are ready at market open.
    Also fetches prices so vol_ratio is available immediately.
    """
    if is_market_open():
        return

    _rebuild_watchlist()
    loop = asyncio.get_event_loop()

    async with httpx.AsyncClient() as client:
        for ticker in list(state["watchlist"].keys()):
            # Pre-fetch price
            pd = await fetch_price(ticker, client)
            if pd:
                state["prices"][ticker] = pd

            # Warm all three baselines with FinBERT (fast)
            try:
                result = await loop.run_in_executor(
                    executor, _pulse_sentiment_worker, ticker
                )
                if result:
                    raw = round(result.score, 3)
                    z, conf, n = pulse_baseline.update(ticker, raw)
                    narrative_baseline.update(ticker, raw)
                    options_baseline.update(ticker, raw)
                    state["watchlist"][ticker]["baseline_samples"] = n
                    state["watchlist"][ticker]["last_raw"]         = raw
            except Exception as e:
                print(f"[Warmup] {ticker}: {e}")

            await asyncio.sleep(0.5)

    ready = sum(
        1 for v in state["watchlist"].values()
        if v["baseline_samples"] >= WATCHLIST_MIN_SAMPLES
    )
    print(
        f"[Watchlist] Warmup done. {len(state['watchlist'])} tracked, "
        f"{ready} ready to trade."
    )
    _save_state()


# ── Blocking workers ──────────────────────────────────────────────────────

def _pulse_sentiment_worker(ticker: str):
    posts = scraper.fetch_posts(ticker, 100, 2.0, cfg.reddit_cache_ttl_pulse)
    return run_pulse_sentiment(posts)

def _narrative_sentiment_worker(ticker: str):
    posts = scraper.fetch_posts(ticker, 250, 168.0, cfg.reddit_cache_ttl_narrative)
    return run_narrative_sentiment(posts)


# ── Pulse cycle ───────────────────────────────────────────────────────────

PULSE_COOLDOWN_SECS = int(cfg.pulse_cooldown_minutes * 60)
PULSE_MAX_HOLD_SECS = int(cfg.pulse_max_hold_hours * 3600)

async def pulse_cycle():
    now  = time.time()
    p    = state["pulse"]
    loop = asyncio.get_event_loop()

    if _drawdown_pct(p) > 10.0:
        print("[Pulse] CIRCUIT BREAKER — drawdown >10%, skipping cycle")
        return

    # ── Close open positions ──────────────────────────────────────────────
    to_close = []
    for ticker, pos in list(p["positions"].items()):
        pd = state["prices"].get(ticker)
        if not pd:
            continue
        current = pd["price"]
        pos["current_price"] = current

        pnl_pct = (current - pos["entry_price"]) / pos["entry_price"]
        if pos["direction"] == "short":
            pnl_pct = -pnl_pct
            pnl_pct -= accrue_borrow_cost(pos, now) / max(pos["cost_basis"], 1)

        pos["pnl_pct"]        = round(pnl_pct * 100, 2)
        pos["unrealized_pnl"] = round(pnl_pct * pos["cost_basis"], 2)

        z_now, _, _ = pulse_baseline.get(ticker)
        reason      = None
        if   pnl_pct <= -cfg.pulse_stop_loss:               reason = "stop_loss"
        elif pnl_pct >= cfg.pulse_profit_target:            reason = "profit_target"
        elif now - pos["opened_at"] >= PULSE_MAX_HOLD_SECS: reason = "max_hold"
        elif abs(z_now) < 0.3 and pos.get("n_samples", 0) >= ZSCORE_MIN_SAMPLES:
            reason = "zscore_neutral"
        elif not state["market_open"]:                       reason = "market_close"
        if reason:
            to_close.append((ticker, reason, current, pnl_pct))

    for ticker, reason, exit_price, pnl_pct in to_close:
        pos = p["positions"].pop(ticker)
        pnl = pnl_pct * pos["cost_basis"]
        p["cash"] += pos["cost_basis"] + pnl
        p["trades"].append(new_trade(
            ticker, pos["direction"], pos["entry_price"],
            exit_price, pos["shares"], pnl, reason, "pulse"
        ))
        p["cooldowns"][ticker] = now + PULSE_COOLDOWN_SECS
        print(f"[Pulse] CLOSE {ticker} {reason}  pnl={pnl:+.2f}")

    # ── Update sentiment + z-scores ───────────────────────────────────────
    for ticker in _trade_universe():
        result = await loop.run_in_executor(executor, _pulse_sentiment_worker, ticker)
        if not result:
            continue
        p["sentiment"][ticker]  = result.__dict__
        raw                     = round(result.score, 3)
        z, conf, n              = pulse_baseline.update(ticker, raw)
        adj                     = round(raw * pulse_mcap_mult(ticker), 3)
        p["scores"][ticker]     = raw
        p["adj_scores"][ticker] = adj
        p["zscores"][ticker]    = {"z": z, "confidence": conf, "n": n}
        # Keep watchlist baseline_samples in sync
        if ticker in state["watchlist"]:
            state["watchlist"][ticker]["baseline_samples"] = n
            state["watchlist"][ticker]["last_raw"]         = raw

    # ── Find candidates ───────────────────────────────────────────────────
    candidates = []
    for ticker, raw in p["scores"].items():
        if ticker in p["positions"]:
            continue
        if ticker in p["cooldowns"]:
            if now < p["cooldowns"][ticker]:
                continue
            del p["cooldowns"][ticker]

        z_data = p["zscores"].get(ticker, {})
        z      = z_data.get("z", raw)
        conf   = z_data.get("confidence", 0.0)
        n      = z_data.get("n", 0)

        if n >= ZSCORE_MIN_SAMPLES:
            if abs(z) < ZSCORE_THRESHOLD:
                continue
        else:
            if abs(raw) < cfg.pulse_signal_threshold:
                continue

        pd = state["prices"].get(ticker)
        if not pd:
            continue
        if pd.get("vol_ratio_20m", pd["vol_ratio"]) < cfg.pulse_vol_ratio:
            continue

        direction = "long" if (z if n >= ZSCORE_MIN_SAMPLES else raw) > 0 else "short"
        if direction == "short" and not can_short(ticker):
            continue

        candidates.append({
            "ticker": ticker, "raw": raw, "z": z, "conf": conf, "n": n,
            "direction": direction,
        })

    candidates.sort(key=lambda x: abs(x["z"]), reverse=True)
    slots = cfg.pulse_max_positions - len(p["positions"])

    for cand in candidates[:slots]:
        if not state["market_open"]:
            break
        ticker    = cand["ticker"]
        raw       = cand["raw"]
        conf      = cand["conf"]
        price     = state["prices"][ticker]["price"]
        direction = cand["direction"]
        alloc_pct = _alloc_from_confidence(conf, "pulse")
        capital   = min(alloc_pct * p["cash"], cfg.pulse_max_position_pct * p["capital"])
        shares    = int(capital / price)
        if shares == 0 or capital > p["cash"]:
            continue
        p["cash"] -= shares * price
        p["positions"][ticker] = new_position(
            ticker, direction, price, shares, "pulse",
            p["adj_scores"].get(ticker, 0),
            z=cand["z"], confidence=conf, n_samples=cand["n"],
        )
        print(
            f"[Pulse] OPEN {direction} {ticker} x{shares} @ ${price:.2f} "
            f"z={cand['z']:.2f} conf={conf:.2%} raw={raw:.2f}"
        )
    _update_equity(p)
    _update_win_rate(p)
    p["last_cycle"] = datetime.utcnow().isoformat()
    _save_state()


# ── Narrative cycle ───────────────────────────────────────────────────────

async def narrative_cycle():
    now  = time.time()
    n    = state["narrative"]
    loop = asyncio.get_event_loop()

    if _drawdown_pct(n) > 15.0:
        print("[Narrative] CIRCUIT BREAKER — drawdown >15%, skipping cycle")
        return

    # ── Close open positions ──────────────────────────────────────────────
    to_close = []
    for ticker, pos in list(n["positions"].items()):
        pd = state["prices"].get(ticker)
        if not pd:
            continue
        current = pd["price"]
        pos["current_price"] = current

        pnl_pct = (current - pos["entry_price"]) / pos["entry_price"]
        if pos["direction"] == "short":
            pnl_pct = -pnl_pct
            pnl_pct -= accrue_borrow_cost(pos, now) / max(pos["cost_basis"], 1)

        pos["pnl_pct"]        = round(pnl_pct * 100, 2)
        pos["unrealized_pnl"] = round(pnl_pct * pos["cost_basis"], 2)

        score_data = n["scores"].get(ticker, {})
        raw_score  = score_data.get("raw", 0)
        neg_hours  = score_data.get("neg_hours", 0)
        adj_score  = score_data.get("score", 0)
        prev_adj   = score_data.get("prev_score", adj_score)

        z_data = n["zscores"].get(ticker, {})
        z_now  = z_data.get("z", raw_score)
        z_n    = z_data.get("n", 0)

        if (prev_adj >= 1.5 and 0.5 <= adj_score < 1.5 and not pos.get("trimmed")):
            trim = int(pos["shares"] * 0.25)
            if trim > 0:
                pos["shares"]    -= trim
                pos["cost_basis"] = round(pos["shares"] * pos["entry_price"], 2)
                n["cash"] += trim * current
                pos["trimmed"] = True
                print(f"[Narrative] TRIM {ticker} -25% ({prev_adj:.1f}→{adj_score:.1f})")

        reason = None
        if   pnl_pct <= -cfg.narrative_stop_loss:               reason = "stop_loss"
        elif pnl_pct >= cfg.narrative_profit_target:            reason = "profit_target"
        elif raw_score == 0:                                     reason = "sentiment_neutral"
        elif raw_score < 0 and neg_hours >= cfg.narrative_sentiment_dead_hrs:
            reason = "narrative_dead"
        elif (now - pos["opened_at"]) / 86400 > 42:             reason = "max_hold_6w"
        elif z_n >= ZSCORE_MIN_SAMPLES and abs(z_now) < 0.5:    reason = "zscore_faded"
        if reason:
            to_close.append((ticker, reason, current, pnl_pct))

    for ticker, reason, exit_price, pnl_pct in to_close:
        pos = n["positions"].pop(ticker)
        pnl = pnl_pct * pos["cost_basis"]
        n["cash"] += pos["cost_basis"] + pnl
        n["trades"].append(new_trade(
            ticker, pos["direction"], pos["entry_price"],
            exit_price, pos["shares"], pnl, reason, "narrative"
        ))
        print(f"[Narrative] CLOSE {ticker} {reason}  pnl={pnl:+.2f}")

    # ── Update sentiment + z-scores ───────────────────────────────────────
    for ticker in _trade_universe():
        result = await loop.run_in_executor(executor, _narrative_sentiment_worker, ticker)
        if not result:
            continue
        n["sentiment"][ticker] = result.__dict__
        raw  = round(result.score, 3)
        adj  = round(raw * narrative_mcap_mult(ticker), 3)
        z, conf, ns = narrative_baseline.update(ticker, raw)

        prev    = n["scores"].get(ticker, {}).get("score", 0)
        windows = (n["scores"].get(ticker, {}).get("windows", []) + [raw])[-4:]
        neg_h   = (n["scores"].get(ticker, {}).get("neg_hours", 0) + 6) if raw < 0 else 0
        n["scores"][ticker]   = {
            "raw": raw, "score": adj, "prev_score": prev,
            "windows": windows, "neg_hours": neg_h,
        }
        n["adj_scores"][ticker] = adj
        n["zscores"][ticker]    = {"z": z, "confidence": conf, "n": ns}
        if ticker in state["watchlist"]:
            state["watchlist"][ticker]["baseline_samples"] = ns
            state["watchlist"][ticker]["last_raw"]         = raw

    # ── Find candidates ───────────────────────────────────────────────────
    candidates = []
    for ticker, score_data in n["scores"].items():
        if ticker in n["positions"]:
            continue

        raw     = score_data.get("raw", 0)
        adj     = score_data.get("score", 0)
        windows = score_data.get("windows", [])

        z_data = n["zscores"].get(ticker, {})
        z      = z_data.get("z", raw)
        conf   = z_data.get("confidence", 0.0)
        ns     = z_data.get("n", 0)

        if ns >= ZSCORE_MIN_SAMPLES:
            if abs(z) < ZSCORE_THRESHOLD:
                continue
        else:
            if abs(raw) < cfg.narrative_signal_threshold:
                continue

        if len(windows) < cfg.narrative_trend_windows:
            continue
        sign = 1 if raw > 0 else -1
        if not all(w * sign > 0 for w in windows[-cfg.narrative_trend_windows:]):
            continue

        pd = state["prices"].get(ticker)
        if not pd or pd["vol_ratio"] < cfg.narrative_vol_ratio:
            continue

        sector = SECTOR.get(ticker, "other")
        if _sector_used_pct(sector, "narrative") >= cfg.narrative_max_sector_pct:
            continue

        direction = "long" if raw > 0 else "short"
        if direction == "short" and not can_short(ticker):
            continue

        candidates.append({
            "ticker": ticker, "raw": raw, "adj": adj,
            "z": z, "conf": conf, "n": ns,
            "direction": direction, "sector": sector,
        })

    candidates.sort(key=lambda x: abs(x["z"]), reverse=True)
    slots = cfg.narrative_max_positions - len(n["positions"])

    for cand in candidates[:slots]:
        ticker    = cand["ticker"]
        raw       = cand["raw"]
        conf      = cand["conf"]
        price     = state["prices"][ticker]["price"]
        direction = cand["direction"]

        alloc_pct = _alloc_from_confidence(conf, "narrative")
        capital   = min(alloc_pct * n["cash"], cfg.narrative_max_position_pct * n["capital"])
        shares    = int(capital / price)
        if shares == 0 or capital > n["cash"]:
            continue

        direction = "long" if raw > 0 else "short"
        n["cash"] -= shares * price
        n["positions"][ticker] = new_position(
            ticker, direction, price, shares, "narrative",
            cand["adj"],
            z=cand["z"], confidence=conf, n_samples=cand["n"],
        )
        print(
            f"[Narrative] OPEN {direction} {ticker} x{shares} @ ${price:.2f} "
            f"z={cand['z']:.2f} conf={conf:.2%} raw={raw:.2f}"
        )

    _update_equity(n)
    _update_win_rate(n)
    n["last_cycle"] = datetime.utcnow().isoformat()
    _save_state()


# ── Options cycle ─────────────────────────────────────────────────────────

OPTIONS_SIGNAL_THRESHOLD   = 1.0
OPTIONS_VOL_RATIO          = 1.5
OPTIONS_STOP_LOSS          = 0.50
OPTIONS_PROFIT_TARGET      = 2.00
OPTIONS_MAX_POSITIONS      = 6
OPTIONS_MAX_POSITION_PCT   = 0.15
OPTIONS_MAX_SECTOR_PCT     = 0.25
OPTIONS_TREND_WINDOWS      = 2
OPTIONS_SENTIMENT_DEAD_HRS = 24.0
OPTIONS_MIN_IV             = 0.30
OPTIONS_MAX_IV             = 1.50
OPTIONS_TARGET_DELTA       = 0.30
OPTIONS_DTE_MIN            = 20
OPTIONS_DTE_MAX            = 45
OPTIONS_CYCLE_SECONDS      = 21600

async def options_cycle():
    now  = time.time()
    o    = state["options"]
    loop = asyncio.get_event_loop()

    if _drawdown_pct(o) > 20.0:
        print("[Options] CIRCUIT BREAKER — drawdown >20%, skipping cycle")
        return

    # ── Close open positions ──────────────────────────────────────────────
    to_close = []
    for ticker, pos in list(o["positions"].items()):
        underlying = state["prices"].get(ticker, {}).get(
            "price", pos.get("underlying_entry", pos["entry_price"])
        )

        delta           = pos.get("delta", 0.30)
        days_held       = (now - pos["opened_at"]) / 86400
        theta_decay     = min(days_held * 0.015, 0.20)
        underlying_move = (
            (underlying - pos.get("underlying_entry", pos["entry_price"]))
            / pos.get("underlying_entry", pos["entry_price"])
        )
        if pos["direction"] == "short":
            underlying_move = -underlying_move

        pnl_pct = (underlying_move * delta / 0.30 * 100) - (theta_decay * 100)
        pos["pnl_pct"]        = round(pnl_pct, 2)
        pos["unrealized_pnl"] = round(pnl_pct / 100 * pos["cost_basis"], 2)
        pos["current_price"]  = pos["entry_price"] * (1 + pnl_pct / 100)

        score_data    = o["scores"].get(ticker, {})
        raw_score     = score_data.get("raw", 0)
        adj_score     = score_data.get("score", 0)
        neg_hours     = score_data.get("neg_hours", 0)
        prev_adj      = score_data.get("prev_score", adj_score)
        dte           = pos.get("dte", 35)
        remaining_dte = dte - days_held

        if (prev_adj >= 1.5 and 0.5 <= adj_score < 1.5 and not pos.get("trimmed")):
            trim = int(pos["shares"] * 0.25)
            if trim > 0:
                pos["shares"]    -= trim
                pos["cost_basis"] = round(pos["shares"] * pos["entry_price"], 2)
                o["cash"] += trim * pos["current_price"]
                pos["trimmed"] = True
                print(f"[Options] TRIM {ticker} -25% ({prev_adj:.1f}→{adj_score:.1f})")

        z_data = o["zscores"].get(ticker, {})
        z_now  = z_data.get("z", raw_score)
        z_n    = z_data.get("n", 0)

        reason = None
        if   pnl_pct <= -OPTIONS_STOP_LOSS * 100:                    reason = "stop_loss"
        elif pnl_pct >= OPTIONS_PROFIT_TARGET * 100:                 reason = "profit_target"
        elif raw_score == 0:                                          reason = "sentiment_neutral"
        elif raw_score < 0 and neg_hours >= OPTIONS_SENTIMENT_DEAD_HRS:
            reason = "narrative_dead"
        elif remaining_dte <= 7:                                      reason = "dte_7_days"
        elif (now - pos["opened_at"]) / 86400 > 30:                  reason = "max_hold_30d"
        elif z_n >= ZSCORE_MIN_SAMPLES and abs(z_now) < 0.5:         reason = "zscore_faded"
        if reason:
            to_close.append((ticker, reason, pos["current_price"], pnl_pct / 100))

    for ticker, reason, exit_price, pnl_pct in to_close:
        pos = o["positions"].pop(ticker)
        pnl = pnl_pct * pos["cost_basis"]
        o["cash"] += pos["cost_basis"] + pnl
        o["trades"].append(new_trade(
            ticker, pos["direction"], pos["entry_price"],
            exit_price, pos["shares"], pnl, reason, "options",
            option_symbol=pos.get("option_symbol", ""),
            strike=pos.get("strike", 0),
            expiry=pos.get("expiry", ""),
            iv_entry=pos.get("iv_entry", 0),
            delta=pos.get("delta", 0),
        ))
        print(f"[Options] CLOSE {ticker} {reason}  pnl={pnl:+.2f}")

    # ── Update sentiment + z-scores ───────────────────────────────────────
    async with httpx.AsyncClient() as opt_client:
        for ticker in _trade_universe():
            if ticker in OPTIONS_SKIP:
                continue

            result = await loop.run_in_executor(executor, _narrative_sentiment_worker, ticker)
            if not result:
                continue

            o["sentiment"][ticker] = result.__dict__
            raw  = round(result.score, 3)
            adj  = round(raw * options_mcap_mult(ticker), 3)
            z, conf, ns = options_baseline.update(ticker, raw)

            prev    = o["scores"].get(ticker, {}).get("score", 0)
            windows = (o["scores"].get(ticker, {}).get("windows", []) + [raw])[-4:]
            neg_h   = (o["scores"].get(ticker, {}).get("neg_hours", 0) + 6) if raw < 0 else 0
            o["scores"][ticker]   = {
                "raw": raw, "score": adj, "prev_score": prev,
                "windows": windows, "neg_hours": neg_h,
            }
            o["adj_scores"][ticker] = adj
            o["zscores"][ticker]    = {"z": z, "confidence": conf, "n": ns}
            if ticker in state["watchlist"]:
                state["watchlist"][ticker]["baseline_samples"] = ns
                state["watchlist"][ticker]["last_raw"]         = raw

            chain = await fetch_options_chain(ticker, opt_client)
            if chain:
                o["scores"][ticker]["chain"] = chain

    # ── Find candidates ───────────────────────────────────────────────────
    candidates = []
    for ticker, score_data in o["scores"].items():
        if ticker in o["positions"] or ticker in OPTIONS_SKIP:
            continue

        raw     = score_data.get("raw", 0)
        adj     = score_data.get("score", 0)
        windows = score_data.get("windows", [])
        chain   = score_data.get("chain")

        if not chain:
            continue

        z_data = o["zscores"].get(ticker, {})
        z      = z_data.get("z", raw)
        conf   = z_data.get("confidence", 0.0)
        ns     = z_data.get("n", 0)

        if ns >= ZSCORE_MIN_SAMPLES:
            if abs(z) < ZSCORE_THRESHOLD:
                continue
        else:
            if abs(raw) < OPTIONS_SIGNAL_THRESHOLD:
                continue

        if len(windows) < OPTIONS_TREND_WINDOWS:
            continue
        sign = 1 if raw > 0 else -1
        if not all(w * sign > 0 for w in windows[-OPTIONS_TREND_WINDOWS:]):
            continue

        option = chain["call"] if raw > 0 else chain["put"]
        if not option:
            continue

        iv    = option.get("iv", 0)
        delta = abs(option.get("delta", 0))
        dte   = option.get("dte", 35)
        if iv < OPTIONS_MIN_IV or iv > OPTIONS_MAX_IV:
            continue
        if delta < 0.15 or delta > 0.45:
            continue
        if dte < OPTIONS_DTE_MIN or dte > OPTIONS_DTE_MAX:
            continue
        if option.get("volume", 0) < 10 or option.get("oi", 0) < 50:
            continue

        pd = state["prices"].get(ticker)
        if not pd or pd["vol_ratio"] < OPTIONS_VOL_RATIO:
            continue

        sector = SECTOR.get(ticker, "other")
        if _sector_used_pct(sector, "options") >= OPTIONS_MAX_SECTOR_PCT:
            continue

        option_price = (option["bid"] + option["ask"]) / 2
        if option_price <= 0.10:
            continue

        candidates.append({
            "ticker": ticker, "raw": raw, "adj": adj,
            "z": z, "conf": conf, "n": ns,
            "option": option, "option_price": option_price,
            "sector": sector, "underlying": pd["price"],
        })

    candidates.sort(key=lambda x: abs(x["z"]), reverse=True)
    slots = OPTIONS_MAX_POSITIONS - len(o["positions"])

    for cand in candidates[:slots]:
        ticker       = cand["ticker"]
        raw          = cand["raw"]
        conf         = cand["conf"]
        option       = cand["option"]
        option_price = cand["option_price"]
        underlying   = cand["underlying"]

        alloc_pct = _alloc_from_confidence(conf, "options")
        capital   = min(alloc_pct * o["cash"], OPTIONS_MAX_POSITION_PCT * o["capital"])
        contracts = int(capital / (option_price * 100))
        if contracts == 0 or capital > o["cash"]:
            continue

        direction = "long" if raw > 0 else "short"
        cost      = contracts * option_price * 100
        o["cash"] -= cost

        o["positions"][ticker] = new_position(
            ticker, direction, option_price, contracts, "options",
            cand["adj"],
            option_symbol=option["symbol"],
            strike=option["strike"],
            expiry=option["expiry"],
            dte=option["dte"],
            iv_entry=option["iv"],
            delta=option["delta"],
            gamma=option["gamma"],
            theta=option["theta"],
            vega=option["vega"],
            underlying_entry=underlying,
            option_mid=option_price,
            is_option=True,
            z=cand["z"], confidence=conf, n_samples=cand["n"],
        )
        print(
            f"[Options] OPEN {direction} {ticker} {option['symbol']} "
            f"x{contracts} @ ${option_price:.2f} "
            f"z={cand['z']:.2f} conf={conf:.2%} "
            f"iv={option['iv']:.1%} delta={option['delta']:.2f}"
        )

    _update_equity(o)
    _update_win_rate(o)
    o["last_cycle"] = datetime.utcnow().isoformat()
    _save_state()


# ── Background loops ──────────────────────────────────────────────────────

async def price_loop():
    async with httpx.AsyncClient() as client:
        while True:
            state["market_open"] = is_market_open()
            # Price all watchlist tickers (superset of trade universe)
            price_targets = list(state["watchlist"].keys()) or tickers
            for ticker in price_targets:
                data = await fetch_price(ticker, client)
                if data:
                    state["prices"][ticker] = data
                await asyncio.sleep(0.3)
            state["last_update"] = datetime.utcnow().isoformat()
            await asyncio.sleep(cfg.price_refresh_seconds)

async def pulse_scheduler():
    while True:
        try:
            await pulse_cycle()
        except Exception as e:
            print(f"[Pulse] Cycle error: {e}")
        await asyncio.sleep(cfg.pulse_cycle_seconds)

async def narrative_scheduler():
    while True:
        try:
            await narrative_cycle()
        except Exception as e:
            print(f"[Narrative] Cycle error: {e}")
        await asyncio.sleep(cfg.narrative_cycle_seconds)

async def options_scheduler():
    while True:
        try:
            await options_cycle()
        except Exception as e:
            print(f"[Options] Cycle error: {e}")
        await asyncio.sleep(OPTIONS_CYCLE_SECONDS)

async def watchlist_scheduler():
    """Warmup runs every 30 min but only executes off-hours."""
    while True:
        try:
            await watchlist_warmup_cycle()
        except Exception as e:
            print(f"[Watchlist] Scheduler error: {e}")
        await asyncio.sleep(1800)

async def discovery_scheduler():
    """
    Discovery runs freely but only promotes to watchlist — never directly
    to the trade universe. The watchlist_scheduler controls what actually trades.
    """
    await asyncio.sleep(60)
    while True:
        try:
            await discovery_engine.run_cycle()
            # Update reference data for any new graduates
            mcap_patch, sector_patch, bonus_patch = discovery_engine.get_universe_patch()
            for ticker, mcap in mcap_patch.items():
                MARKET_CAP.setdefault(ticker, mcap)
                SECTOR.setdefault(ticker, sector_patch[ticker])
            discovery_engine.update_known(set(state["watchlist"].keys()) | set(tickers))
            print(f"[Discovery] Cycle done. {len(discovery_store.graduated())} graduated total.")
        except Exception as e:
            print(f"[Discovery] Scheduler error: {e}")
        await asyncio.sleep(DISCOVERY_CYCLE_SECONDS)


# ── FastAPI app ───────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_state()
    state["market_open"] = is_market_open()
    # Seed watchlist with core tickers immediately so trade universe is never empty
    _rebuild_watchlist()
    asyncio.create_task(price_loop())
    asyncio.create_task(pulse_scheduler())
    asyncio.create_task(narrative_scheduler())
    asyncio.create_task(options_scheduler())
    asyncio.create_task(watchlist_scheduler())
    asyncio.create_task(discovery_scheduler())
    yield
    scraper.close()
    executor.shutdown(wait=False)

app = FastAPI(title="HypeTrader", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


# ── Core endpoints ────────────────────────────────────────────────────────

@app.get("/state")
async def get_state():
    return JSONResponse({**state, "tickers": tickers})

@app.get("/stream")
async def stream():
    async def gen():
        while True:
            yield f"data: {json.dumps({**state, 'tickers': tickers})}\n\n"
            await asyncio.sleep(5)
    return StreamingResponse(gen(), media_type="text/event-stream")

@app.get("/health")
async def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat()}

@app.post("/config")
async def update_config(body: Dict[str, Any]):
    if "pulse_capital"     in body: state["pulse"]["capital"]     = float(body["pulse_capital"])
    if "narrative_capital" in body: state["narrative"]["capital"] = float(body["narrative_capital"])
    if "options_capital"   in body: state["options"]["capital"]   = float(body["options_capital"])
    if "market_open"       in body: state["market_open"]          = bool(body["market_open"])
    _save_state()
    return {"ok": True}


# ── Watchlist endpoints ───────────────────────────────────────────────────

@app.get("/watchlist")
async def get_watchlist():
    """Current watchlist with baseline warmup status."""
    return JSONResponse({
        ticker: {
            **v,
            "ready_to_trade": v["baseline_samples"] >= WATCHLIST_MIN_SAMPLES,
        }
        for ticker, v in state["watchlist"].items()
    })

@app.post("/watchlist/rebuild")
async def rebuild_watchlist():
    """Force a watchlist rebuild from current graduated tickers."""
    _rebuild_watchlist()
    _save_state()
    return {"ok": True, "count": len(state["watchlist"])}

@app.post("/watchlist/warmup")
async def trigger_warmup():
    """Manually trigger off-hours warmup (ignores market_open check)."""
    loop = asyncio.get_event_loop()
    _rebuild_watchlist()
    warmed = 0
    async with httpx.AsyncClient() as client:
        for ticker in list(state["watchlist"].keys()):
            pd = await fetch_price(ticker, client)
            if pd:
                state["prices"][ticker] = pd
            try:
                result = await loop.run_in_executor(
                    executor, _pulse_sentiment_worker, ticker
                )
                if result:
                    raw = round(result.score, 3)
                    _, _, n = pulse_baseline.update(ticker, raw)
                    narrative_baseline.update(ticker, raw)
                    options_baseline.update(ticker, raw)
                    state["watchlist"][ticker]["baseline_samples"] = n
                    state["watchlist"][ticker]["last_raw"]         = raw
                    warmed += 1
            except Exception as e:
                print(f"[Warmup/manual] {ticker}: {e}")
            await asyncio.sleep(0.3)
    _save_state()
    ready = sum(1 for v in state["watchlist"].values() if v["baseline_samples"] >= WATCHLIST_MIN_SAMPLES)
    return {"ok": True, "warmed": warmed, "ready": ready}


# ── Z-score diagnostic endpoint ───────────────────────────────────────────

@app.get("/zscores")
async def get_zscores():
    return JSONResponse({
        "pulse":     state["pulse"].get("zscores", {}),
        "narrative": state["narrative"].get("zscores", {}),
        "options":   state["options"].get("zscores", {}),
    })

@app.get("/shorts")
async def get_shorts():
    return JSONResponse({
        ticker: {
            "can_short":         can_short(ticker),
            "on_whitelist":      ticker in SHORT_WHITELIST,
            "htb_blacklisted":   ticker in HTB_BLACKLIST,
            "daily_borrow_pct":  round(daily_borrow_cost_pct(ticker) * 100, 4),
            "annual_borrow_pct": round(
                BORROW_COST_APR.get(ticker, BORROW_COST_DEFAULT) * 100, 1
            ),
        }
        for ticker in list(state["watchlist"].keys()) or tickers
    })

@app.post("/admin/seed_baselines")
async def seed_baselines():
    seeded: dict = {"pulse": [], "narrative": [], "options": []}

    for ticker, raw in state["pulse"]["scores"].items():
        val = float(raw) if not isinstance(raw, dict) else float(raw.get("raw", 0))
        pulse_baseline._history.pop(ticker, None)
        for _ in range(ZSCORE_MIN_SAMPLES):
            pulse_baseline.update(ticker, val)
        seeded["pulse"].append(ticker)

    for ticker, score_data in state["narrative"]["scores"].items():
        val = float(score_data.get("raw", 0)) if isinstance(score_data, dict) else float(score_data)
        narrative_baseline._history.pop(ticker, None)
        for _ in range(ZSCORE_MIN_SAMPLES):
            narrative_baseline.update(ticker, val)
        seeded["narrative"].append(ticker)

    for ticker, score_data in state["options"]["scores"].items():
        val = float(score_data.get("raw", 0)) if isinstance(score_data, dict) else float(score_data)
        options_baseline._history.pop(ticker, None)
        for _ in range(ZSCORE_MIN_SAMPLES):
            options_baseline.update(ticker, val)
        seeded["options"].append(ticker)

    _save_state()
    return {
        "ok":    True,
        "seeded": {k: len(v) for k, v in seeded.items()},
        "note":  "Baselines bootstrapped. z-scores meaningful from next cycle.",
    }


# ── Discovery endpoints ───────────────────────────────────────────────────

@app.get("/discovery/candidates")
async def get_candidates():
    return JSONResponse({
        ticker: c.to_dict()
        for ticker, c in discovery_store.candidates().items()
    })

@app.get("/discovery/graduated")
async def get_graduated():
    return JSONResponse({
        ticker: {
            "ticker":        g.ticker,
            "sector":        g.sector,
            "market_cap":    g.market_cap,
            "sector_bonus":  g.sector_bonus,
            "discovered_at": g.discovered_at,
            "expires_at":    g.expires_at,
            "source_score":  g.source_score,
        }
        for ticker, g in discovery_store.graduated().items()
    })

@app.post("/discovery/force_graduate")
async def force_graduate(body: Dict[str, Any]):
    ticker = body.get("ticker", "").upper()
    if not ticker:
        return JSONResponse({"ok": False, "error": "ticker required"}, status_code=400)

    sector     = body.get("sector", "other")
    market_cap = float(body.get("market_cap", 1.0))
    bonus      = float(body.get("sector_bonus",
                    {"ai": 0.3, "crypto": 0.2, "quantum": 0.2, "space": 0.2}.get(sector, 0.0)))

    discovery_store.upsert_candidate(ticker, source="manual")
    discovery_store.graduate(ticker, sector, market_cap, bonus, source_score=1.0)

    MARKET_CAP[ticker] = market_cap
    SECTOR[ticker]     = sector
    SECTOR_BONUS[sector] = bonus
    if ticker not in TICKER_SUBREDDITS:
        TICKER_SUBREDDITS[ticker] = ["wallstreetbets", "stocks"]

    # Immediately add to watchlist
    _rebuild_watchlist()
    discovery_store.save()
    return {"ok": True, "ticker": ticker, "sector": sector}

@app.delete("/discovery/remove/{ticker}")
async def remove_ticker(ticker: str):
    ticker = ticker.upper()
    if ticker in state["watchlist"] and not state["watchlist"][ticker].get("is_core"):
        del state["watchlist"][ticker]
    if ticker in MARKET_CAP:
        del MARKET_CAP[ticker]
    if ticker in SECTOR:
        del SECTOR[ticker]
    discovery_store.save()
    _save_state()
    return {"ok": True, "ticker": ticker}


# ── Entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("main:app", host=cfg.host, port=cfg.port, reload=False)