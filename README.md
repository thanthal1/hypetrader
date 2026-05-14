# 
```
██╗  ██╗██╗   ██╗██████╗ ███████╗████████╗██████╗  █████╗ ██████╗ ███████╗██████╗ 
██║  ██║╚██╗ ██╔╝██╔══██╗██╔════╝╚══██╔══╝██╔══██╗██╔══██╗██╔══██╗██╔════╝██╔══██╗
███████║ ╚████╔╝ ██████╔╝█████╗     ██║   ██████╔╝███████║██║  ██║█████╗  ██████╔╝
██╔══██║  ╚██╔╝  ██╔═══╝ ██╔══╝     ██║   ██╔══██╗██╔══██║██║  ██║██╔══╝  ██╔══██╗
██║  ██║   ██║   ██║     ███████╗   ██║   ██║  ██║██║  ██║██████╔╝███████╗██║  ██║
╚═╝  ╚═╝   ╚═╝   ╚═╝     ╚══════╝   ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝ ╚══════╝╚═╝  ╚═╝
```
> *A speculative sentiment-driven paper trading system powered by FinBERT, and Mistral-7B*

---

```
┌─────────────────────────────────────────────────────────────────┐
│     PULSE      │     NARRATIVE    │     OPTIONS                  │
│  FinBERT       │  Mistral-7B      │  Mistral-7B                  │
│  Day Trading   │  Swing Trading   │  30-45 DTE ~30Δ              │
│  5-min cycles  │  6-hour cycles   │  6-hour cycles               │
└─────────────────────────────────────────────────────────────────┘
```

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![HuggingFace](https://img.shields.io/badge/🤗-Transformers-FFD21E?style=flat-square)](https://huggingface.co)
[![Status](https://img.shields.io/badge/status-paper_trading-yellow?style=flat-square)]()
[![License](https://img.shields.io/badge/license-do_not_yolo_real_money-red?style=flat-square)]()

---

##  What Is This?

HypeTrader is a **paper trading bot** that ingests sentiment signals from news and social sources, runs them through LLM inference pipelines, and executes simulated trades based on z-score deviations from each ticker's own sentiment baseline.

It does **not** use price-based technical analysis. It does **not** care about moving averages. It reads the vibes, weighs the chaos, and bets accordingly.

Three independent bots run simultaneously with different strategies, timeframes, and risk parameters. They share a sentiment data layer but make independent trading decisions.

>  **This is a paper trading research system. No real money is involved. Past paper performance means absolutely nothing. Do not use this to make financial decisions.**

---

## Architecture

```
                        ┌──────────────────────────────────┐
                        │         DATA SOURCES             │
                        │                                  │
                        │  Yahoo Finance  │  Finnhub       │
                        │  Alpha Vantage  │  Pushshift     │
                        │  Finviz         │  SEC EDGAR     │
                        └────────────────┬─────────────────┘
                                         │
                                         ▼
                        ┌──────────────────────────────────┐
                        │       HYBRID SCRAPER             │
                        │   Dedup · Cache · Rate Limit     │
                        │   Source weighting (0.5 - 1.5x)  │
                        └────────────────┬─────────────────┘
                                         │
                         ┌───────────────┴───────────────┐
                         │                               │
                         ▼                               ▼
            ┌────────────────────┐          ┌────────────────────┐
            │  PULSE SENTIMENT   │          │ NARRATIVE SENTIMENT │
            │                    │          │                     │
            │  FinBERT           │          │  Mistral-7B (4-bit) │
            │  batch_size=64     │          │  JSON structured    │
            │  128 token max     │          │  output             │
            │  2h lookback       │          │  168h lookback      │
            │  Exp decay         │          │  Step decay         │
            └────────┬───────────┘          └──────────┬──────────┘
                     │                                 │
                     └──────────────┬──────────────────┘
                                    │
                                    ▼
                     ┌──────────────────────────────┐
                     │      Z-SCORE BASELINE        │
                     │                              │
                     │  Rolling window (n=50)       │
                     │  Min samples: 10             │
                     │  Threshold: 1.5σ             │
                     │  Confidence: Φ(|z|)          │
                     └──────────────┬───────────────┘
                                    │
              ┌─────────────────────┼─────────────────────┐
              │                     │                     │
              ▼                     ▼                     ▼
   ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
   │  PULSE BOT       │  │  NARRATIVE BOT   │  │   OPTIONS BOT    │
   │                  │  │                  │  │                  │
   │  Day trading     │  │  Swing trading   │  │  Options swing   │
   │  5-min cycles    │  │  6-hour cycles   │  │  6-hour cycles   │
   │  Max 4 positions │  │  Max 6 positions │  │  Max 6 contracts │
   │  Stop: 2%        │  │  Stop: 5%        │  │  Stop: 50%       │
   │  Target: 4%      │  │  Target: 15%     │  │  Target: 200%    │
   └──────────────────┘  └──────────────────┘  └──────────────────┘
              │                     │                     │
              └─────────────────────┼─────────────────────┘
                                    │
                                    ▼
                     ┌──────────────────────────────┐
                     │      FastAPI Backend          │
                     │      SSE Stream /stream       │
                     │      State persistence        │
                     │      Atomic JSON writes       │
                     └──────────────┬───────────────┘
                                    │
                                    ▼
                     ┌──────────────────────────────┐
                     │    HTML Dashboard             │
                     │    JetBrains Mono · Syne      │
                     │    Real-time SSE updates      │
                     │    Three bot panels           │
                     │    Sentiment grid             │
                     └──────────────────────────────┘
```

---

##  Discovery Engine

HypeTrader doesn't just watch a static ticker list. It actively hunts for new hype.

```
┌─────────────────────────────────────────────────────┐
│              DISCOVERY PIPELINE                     │
│                                                     │
│  1. Yahoo Trending    → Momentum + volume proxy     │
│  2. Finviz Screener   → 4 screens: gainers,         │
│                         unusual vol, squeeze,       │
│                         52wk highs                  │
│  3. Unusual Whales    → Options flow (optional)     │
│  4. Yahoo Screeners   → Most active, day gainers,   │
│                         small cap gainers           │
│  5. SEC EDGAR         → S-1 IPOs, 8-K filings,      │
│                         SC 13G                      │
│                                                     │
│  ↓ Qualify (price, volume, mentions, days seen)     │
│  ↓ Enrich (sector, market cap via Yahoo)            │
│  ↓ Graduate → Watchlist (max 50 tickers)            │
│  ↓ Warmup baselines off-hours                       │
│  ↓ Trade at market open                             │
└─────────────────────────────────────────────────────┘
```

**Graduation requirements:**
- Price: $1.00 — $500.00
- Avg volume: > 500,000
- Market cap: < $100B
- Mentions: ≥ 8
- Days seen: ≥ 2
- Discovery score: ≥ 0.40
- All within a 168-hour window

Graduated tickers expire after 30 days unless re-discovered.

---

## 📡 Sentiment Scoring

### Source Weights

| Source | Weight | Notes |
|--------|--------|-------|
| StockTwits | 1.5x | Highest signal for retail sentiment |
| Ticker-specific subreddits | 1.5x | e.g. r/beamtherapeutics |
| WallStreetBets | 1.0x | Chaotic but relevant |
| Finnhub | 0.8x | Professional news |
| r/stocks, r/biotech | 0.8–1.2x | Community signal |
| Yahoo News | 0.7x | Broad but reliable |
| Pushshift archive | 0.6x | Delayed Reddit data |
| r/investing | 0.5x | Too calm, usually lagging |

### Score Scale

```
-2.0  ████████░░░░░░░░░░░░  Strong Sell / Maximum Fear
-1.0  ░░░░████░░░░░░░░░░░░  Sell
 0.0  ░░░░░░░░████░░░░░░░░  Neutral
+1.0  ░░░░░░░░░░░░████░░░░  Buy
+2.0  ░░░░░░░░░░░░░░░░████  Strong Buy / Maximum Greed
```

> Scores can exceed ±2.0 after market cap multipliers are applied.
> This is a feature, not a bug. Probably.

### Time Decay

**Pulse (exponential):** Recent posts weighted heavily, decays smoothly.

**Narrative (step):**
```
0-6h    ████████████████  40% weight
6-24h   ██████████████    35% weight  
24-72h  ████████          20% weight
72-168h ██                 5% weight
```

---

## The Three Bots

### Pulse — Day Trader

```
Model:     FinBERT (ProsusAI/finbert)
Cycle:     Every 5 minutes
Lookback:  2 hours of posts
Max pos:   4 simultaneous
Stop loss: 2%
Target:    4%
Max hold:  Configurable (hours)
Signal:    z-score > 1.5σ OR raw > threshold (pre-warmup)
Exit:      Stop/target/max hold/z-score fades/market close
```

Fast and reactive. Catches short-term sentiment spikes. Exits the same day. Uses volume ratio as a confirmation filter — won't enter without unusual volume.

###  Narrative — Swing Trader

```
Model:     Mistral-7B-Instruct (4-bit quantized)
Cycle:     Every 6 hours  
Lookback:  168 hours (1 week) of posts
Max pos:   6 simultaneous
Stop loss: 5%
Target:    15%
Max hold:  6 weeks
Signal:    z-score > 1.5σ + trend consistency across windows
Exit:      Stop/target/narrative dead/z-score fades
Extras:    25% position trim when score drops from >1.5 to <1.5
           Sector concentration cap
```

Looks for sustained narrative momentum, not spikes. Requires sentiment to be consistently directional across multiple time windows before entering. The LLM detects catalysts, time horizons, and sarcasm.

###  Options — Swing via Options

```
Model:     Mistral-7B-Instruct (4-bit quantized)  
Cycle:     Every 6 hours
Lookback:  168 hours
Max pos:   6 contracts
Target DTE: 30-45 days
Target Δ:  ~0.30
IV range:  30% — 150%
Stop loss: 50% of premium
Target:    200% of premium
Signal:    Same as Narrative + valid options chain required
```

Same sentiment logic as Narrative but expressed through options for asymmetric payoff. Filters aggressively on Greeks and liquidity (volume > 10, OI > 50). Skips tickers without liquid options chains.

---

##  Risk Management

```
┌─────────────────────────────────────────────────────┐
│                 SAFETY LAYERS                       │
│                                                     │
│  Circuit Breakers                                   │
│  ├── Pulse:    halt if drawdown > 10%               │
│  ├── Narrative: halt if drawdown > 15%              │
│  └── Options:  halt if drawdown > 20%               │
│                                                     │
│  Short Selling                                      │
│  ├── Whitelist only (PLTR, SMCI, HOOD, SOFI...)     │
│  ├── HTB blacklist (BEAM, ASTS, SPCE, DNA...)       │
│  └── Borrow cost deducted from P&L daily            │
│                                                     │
│  Position Sizing (Confidence-Tiered)                │
│  ├── Confidence ≥ 90% → 40-50% of available cash   │
│  ├── Confidence ≥ 75% → 30-35%                     │
│  ├── Confidence ≥ 60% → 20-25%                     │
│  └── Below 60%        → 15%                        │
│                                                     │
│  Sector Concentration                               │
│  └── Narrative/Options: max 30% per sector          │
│                                                     │
│  Cooldowns                                          │
│  └── Pulse: configurable cooldown after close       │
└─────────────────────────────────────────────────────┘
```

---

## Z-Score Baseline System

The most important part of the signal layer. Rather than reacting to absolute sentiment values, the system fires on **deviation from each ticker's own historical mean**.

```python
# A score of 2.0 on a ticker that always scores 1.8 = not interesting
# A score of 2.0 on a ticker that usually scores 0.1 = VERY interesting

z = (current_score - rolling_mean) / rolling_std
confidence = Φ(|z|)  # normal CDF → probability this deviation is real
```

- **Window:** 50 samples rolling
- **Min samples before z-score active:** 10 (uses raw score until warmed)
- **Signal threshold:** |z| > 1.5σ
- **Baselines persist** across restarts via `state.json`
- **Off-hours warmup** pre-heats baselines so system is ready at market open

---

##  Setup

### Requirements

```
Python 3.11+
CUDA-capable GPU (8GB+ VRAM recommended, 12GB+ ideal)
~10GB disk space for models
```

### Install

```bash
git clone https://github.com/you/hypetrader
cd hypetrader
pip install -r requirements.txt
```

### Config

Create `config.py` or set environment variables:

```python
# config.py
class Config:
    # Models
    pulse_model     = "ProsusAI/finbert"
    narrative_model = "mistralai/Mistral-7B-Instruct-v0.2"
    pulse_device    = "cuda:0"
    narrative_device = "cuda:0"
    
    # Capital
    pulse_capital     = 5000
    narrative_capital = 5000
    options_capital   = 5000
    
    # Pulse parameters
    pulse_signal_threshold  = 0.5
    pulse_stop_loss         = 0.02
    pulse_profit_target     = 0.04
    pulse_max_positions     = 4
    pulse_max_position_pct  = 0.35
    pulse_vol_ratio         = 1.5
    pulse_cooldown_minutes  = 30
    pulse_max_hold_hours    = 6
    pulse_half_life_minutes = 60
    pulse_cycle_seconds     = 300
    
    # Narrative parameters  
    narrative_signal_threshold  = 0.5
    narrative_stop_loss         = 0.05
    narrative_profit_target     = 0.15
    narrative_max_positions     = 6
    narrative_max_position_pct  = 0.25
    narrative_vol_ratio         = 1.2
    narrative_trend_windows     = 3
    narrative_sentiment_dead_hrs = 18
    narrative_max_sector_pct    = 0.30
    narrative_cycle_seconds     = 21600
    
    # API keys (optional but recommended)
    finnhub_api_key      = ""
    alphavantage_api_key = ""
    
    # Cache TTLs
    reddit_cache_ttl_pulse     = 60
    reddit_cache_ttl_narrative = 300
    
    # Server
    host = "0.0.0.0"
    port = 8000
    price_refresh_seconds = 30

cfg = Config()
```

### Run

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Then open `index.html` in your browser and point it at `http://localhost:8000`.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/state` | Full system state snapshot |
| `GET` | `/stream` | SSE stream (updates every 5s) |
| `GET` | `/health` | Health check |
| `GET` | `/zscores` | Z-score diagnostics for all bots |
| `GET` | `/shorts` | Short eligibility and borrow costs |
| `GET` | `/watchlist` | Current watchlist with warmup status |
| `GET` | `/discovery/candidates` | All discovery candidates |
| `GET` | `/discovery/graduated` | Graduated tickers |
| `POST` | `/config` | Update capital allocations |
| `POST` | `/watchlist/rebuild` | Force watchlist rebuild |
| `POST` | `/watchlist/warmup` | Manually trigger baseline warmup |
| `POST` | `/discovery/force_graduate` | Manually graduate a ticker |
| `POST` | `/admin/seed_baselines` | Bootstrap z-score baselines |
| `DELETE` | `/discovery/remove/{ticker}` | Remove a discovered ticker |

---

##  File Structure

```
hypetrader/
│
├── main.py          # FastAPI app, three bot cycles, state management
├── sentiment.py     # FinBERT (Pulse) + Mistral (Narrative) inference
├── reddit.py        # HybridScraper: Yahoo, Finnhub, AlphaVantage, Pushshift  
├── discovery.py     # Auto-discovery engine: 5 scanners + qualifier + enricher
├── config.py        # All configuration parameters
│
├── index.html       # Dashboard (single file, no build step)
│
├── state.json       # Persisted bot state + z-score baselines (auto-generated)
└── discovery_state.json  # Persisted discovery candidates (auto-generated)
```

---

## 💾 State Persistence

State is saved to `state.json` after every bot cycle. To prevent corruption on unexpected shutdown, writes are atomic:

```python
# Write to temp file first, then rename (atomic on same filesystem)
tmp = STATE_FILE.with_suffix('.tmp')
with open(tmp, "w") as f:
    json.dump(payload, f)
tmp.replace(STATE_FILE)  # never leaves a half-written file
```

Saved state includes:
- Cash, positions, trades, win rate for all three bots
- Z-score baseline rolling histories (50 samples per ticker)
- Watchlist with baseline warmup status
- Cooldowns

---

##  Performance Notes

**FinBERT** runs in batches of 64, so Pulse sentiment across 25+ tickers is fast.

**Mistral-7B** in 4-bit quantization uses ~4.5-5GB VRAM.

---

## 🔬 Signal Validation Status

```
┌─────────────────────────────────────────────────────┐
│            BACKTEST STATUS: IN PROGRESS             │
│                                                     │
│  Paper trading since:  [DATE STARTED]               │
│  Target duration:      12 months minimum            │
│  Signals logged:       building dataset             │
│  Backtesting:          planned                      │
│                                                     │
│  "We will know in the future."                      │
│                          — the developer, wisely    │
└─────────────────────────────────────────────────────┘
```

Historical sentiment backtesting is genuinely difficult — you can replay prices but reconstructing what Reddit was saying on a specific date 18 months ago is hard. The plan is to:

1. Log every signal with timestamp, score, and price at signal time
2. Record price 1d / 1w / 1m after each signal automatically  
3. After 6-12 months, analyze which signal components are actually predictive
4. Determine whether z-score layer adds alpha over raw sentiment alone

---

##  Current Watchlist Highlights

```
BEAM  ████████████████████  2.0  ← the reason this README exists
OSCR  ████████████████████  2.6  ← discovery engine working
VICR  ████████████████████  2.6  ← to be validated
PACS  ████████████████████  2.6  ← to be validated  
SERV  ████████████████████  1.4
ASTS  ████████████████████  1.2
HIMS  ░░░░░░░░░░░░░░░░░░░░ -2.0
OPEN  ░░░░░░░░░░░░░░░░░░░░ -2.0
DNA   ░░░░░░░░░░░░░░░░░░░░ -2.0
```

---

##  Disclaimer

```
┌─────────────────────────────────────────────────────────────────┐
│                        !! WARNING !!                            │
│                                                                 │
│  This is a PAPER TRADING RESEARCH PROJECT.                      │
│                                                                 │
│  - No real money is traded                                      │
│  - Past paper performance does not predict future returns       │
│  - Sentiment signals can and will be completely wrong           │
│  - The bot has not been backtested (yet)                        │
│  - Everything might go to zero                                  │
│                                                                 │
│  Do your own research. Consult a financial advisor.             │
│  Do not put money you cannot afford to lose into anything       │
│  a Reddit-reading robot told you to buy.                        │
│                                                                 │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Built With

- [FastAPI](https://fastapi.tiangolo.com/) — Backend API + SSE streaming
- [HuggingFace Transformers](https://huggingface.co/transformers/) — FinBERT + Mistral inference
- [BitsAndBytes](https://github.com/TimDettmers/bitsandbytes) — 4-bit quantization
- [httpx](https://www.python-httpx.org/) — Async HTTP client
- [JetBrains Mono](https://www.jetbrains.com/legalnotices/fonts/) — Because terminals are beautiful
- [Syne](https://fonts.google.com/specimen/Syne) — Display font


---
