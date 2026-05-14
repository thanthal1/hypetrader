"""
discovery.py — Speculative stock discovery for HypeTrader.

Scans public APIs to surface new hype tickers. No auth required.

Discovery pipeline:
  1. YahooTrendingScanner   — trending tickers from Yahoo Finance
  2. FinvizScanner          — momentum / unusual-volume from Finviz HTML
  3. UnusualWhalesScanner   — options flow (needs API key, optional)
  4. SECScanner             — recent S-1 IPOs + 8-K via EDGAR JSON API
  5. YahooScreener          — most-active / day-gainers / small-cap-gainers
  6. Qualifier              — gates: price, volume, market cap, mentions, days seen
  7. Enricher               — populates MARKET_CAP / SECTOR / SECTOR_BONUS
  8. DiscoveryStore         — persists candidates + graduated tickers
"""

import asyncio
import json
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import httpx

from config import cfg

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/html,application/xhtml+xml,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
}

DISCOVERY_FILE = Path("discovery_state.json")

SECTOR_KEYWORDS: Dict[str, List[str]] = {
    "ai":        ["ai", "artificial intelligence", "llm", "machine learning", "neural", "gpt", "chatbot"],
    "space":     ["space", "rocket", "satellite", "orbit", "launch", "aerospace"],
    "ev":        ["electric vehicle", "ev ", "battery", "charging", "lithium"],
    "crypto":    ["bitcoin", "crypto", "blockchain", "defi", "web3", "ethereum"],
    "biotech":   ["biotech", "pharma", "fda", "drug", "clinical", "therapeutic", "gene"],
    "fintech":   ["fintech", "payments", "lending", "neobank", "insurance tech"],
    "quantum":   ["quantum", "qubit", "computing"],
    "energy":    ["oil", "gas", "drilling", "energy", "renewable", "solar", "wind"],
    "robotics":  ["robot", "automation", "autonomous", "drone"],
    "defense":   ["defense", "military", "weapon", "drone", "surveillance"],
    "health":    ["health", "telemedicine", "digital health", "medtech"],
}

EXCLUDE_PATTERNS = re.compile(
    r'^(SPY|QQQ|IWM|DIA|VXX|UVXY|TQQQ|SQQQ|SOXL|SOXS|SPXL|SPXS|AMD|NVDA|TSLA|AAPL|MSFT|AMZN|META|GOOGL|GOOG|NFLX|JPM|BAC|WMT|KO|PEP|XOM|CVX|GLD|SLV|USO|TLT|HYG|LQD)$'
)

GRADUATE_MENTIONS_MIN    = 8
GRADUATE_VOLUME_MIN      = 500_000
GRADUATE_PRICE_MIN       = 1.00
GRADUATE_PRICE_MAX       = 500.0
GRADUATE_MARKET_CAP_MAX  = 100.0
GRADUATE_SCORE_MIN       = 0.4
GRADUATE_DAYS_WATCHED    = 2
GRADUATE_WINDOW_HOURS    = 168

GRADUATED_TTL_DAYS = 30

TICKER_RE = re.compile(r'\b([A-Z]{2,5})\b')


@dataclass
class Candidate:
    ticker: str
    first_seen: float = field(default_factory=time.time)
    last_seen: float  = field(default_factory=time.time)
    mention_count: int = 0
    days_seen: Set[str] = field(default_factory=set)
    sentiment_scores: List[float] = field(default_factory=list)
    avg_volume: float = 0.0
    price: float = 0.0
    market_cap_est: float = 0.0
    sector_guess: str = "unknown"
    sources: Set[str] = field(default_factory=set)
    graduated: bool = False
    graduated_at: Optional[float] = None
    score: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["days_seen"] = list(self.days_seen)
        d["sources"]   = list(self.sources)
        return d

    @staticmethod
    def from_dict(d: dict) -> "Candidate":
        d["days_seen"] = set(d.get("days_seen", []))
        d["sources"]   = set(d.get("sources", []))
        return Candidate(**d)


@dataclass
class DiscoveredTicker:
    ticker: str
    sector: str
    market_cap: float
    sector_bonus: float
    discovered_at: float
    expires_at: float
    source_score: float


class DiscoveryStore:
    def __init__(self, path: Path = DISCOVERY_FILE):
        self._path = path
        self._candidates: Dict[str, Candidate] = {}
        self._graduated: Dict[str, DiscoveredTicker] = {}
        self._load()

    def _load(self):
        if not self._path.exists():
            return
        try:
            with open(self._path) as f:
                raw = json.load(f)
            for ticker, d in raw.get("candidates", {}).items():
                self._candidates[ticker] = Candidate.from_dict(d)
            for ticker, d in raw.get("graduated", {}).items():
                self._graduated[ticker] = DiscoveredTicker(**d)
            print(f"[Discovery] Loaded {len(self._candidates)} candidates, "
                  f"{len(self._graduated)} graduated")
        except Exception as e:
            print(f"[Discovery] Load error: {e}")

    def save(self):
        try:
            raw = {
                "candidates": {t: c.to_dict() for t, c in self._candidates.items()},
                "graduated": {
                    t: {
                        "ticker": g.ticker, "sector": g.sector,
                        "market_cap": g.market_cap, "sector_bonus": g.sector_bonus,
                        "discovered_at": g.discovered_at, "expires_at": g.expires_at,
                        "source_score": g.source_score,
                    }
                    for t, g in self._graduated.items()
                },
            }
            with open(self._path, "w") as f:
                json.dump(raw, f, indent=2, default=str)
        except Exception as e:
            print(f"[Discovery] Save error: {e}")

    def upsert_candidate(self, ticker: str, mention: bool = True,
                         source: str = "", sentiment: float = 0.0):
        today = datetime.utcnow().strftime("%Y-%m-%d")
        if ticker not in self._candidates:
            self._candidates[ticker] = Candidate(ticker=ticker)
        c = self._candidates[ticker]
        c.last_seen = time.time()
        if mention:
            c.mention_count += 1
        c.days_seen.add(today)
        if source:
            c.sources.add(source)
        if sentiment != 0.0:
            c.sentiment_scores.append(sentiment)

    def update_price_data(self, ticker: str, price: float, avg_volume: float,
                          market_cap_est: float):
        if ticker in self._candidates:
            c = self._candidates[ticker]
            c.price          = price
            c.avg_volume     = avg_volume
            c.market_cap_est = market_cap_est

    def set_sector(self, ticker: str, sector: str):
        if ticker in self._candidates:
            self._candidates[ticker].sector_guess = sector

    def set_score(self, ticker: str, score: float):
        if ticker in self._candidates:
            self._candidates[ticker].score = score

    def graduate(self, ticker: str, sector: str, market_cap: float,
                 sector_bonus: float, source_score: float):
        c = self._candidates.get(ticker)
        if c:
            c.graduated    = True
            c.graduated_at = time.time()
        now = time.time()
        self._graduated[ticker] = DiscoveredTicker(
            ticker=ticker, sector=sector, market_cap=market_cap,
            sector_bonus=sector_bonus, discovered_at=now,
            expires_at=now + GRADUATED_TTL_DAYS * 86400,
            source_score=source_score,
        )
        print(f"[Discovery] 🎓 GRADUATED {ticker}  sector={sector}  "
              f"mcap=${market_cap:.1f}B  score={source_score:.2f}")

    def graduated(self) -> Dict[str, DiscoveredTicker]:
        now = time.time()
        expired = [t for t, g in self._graduated.items() if g.expires_at < now]
        for t in expired:
            print(f"[Discovery] Expired: {t}")
            del self._graduated[t]
        return dict(self._graduated)

    def candidates(self) -> Dict[str, Candidate]:
        return dict(self._candidates)

    def prune_stale(self, max_age_hours: float = GRADUATE_WINDOW_HOURS * 2):
        cutoff = time.time() - max_age_hours * 3600
        stale = [t for t, c in self._candidates.items()
                 if c.last_seen < cutoff and not c.graduated]
        for t in stale:
            del self._candidates[t]
        if stale:
            print(f"[Discovery] Pruned {len(stale)} stale candidates")


class YahooTrendingScanner:
    """Yahoo Finance trending tickers — no auth, reliable JSON."""

    TRENDING_URL = "https://query1.finance.yahoo.com/v1/finance/trending/US"
    CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"

    def __init__(self):
        self._cache: Optional[Tuple[float, List[dict]]] = None
        self._ttl = 900

    async def scan(self, client: httpx.AsyncClient,
                   known_tickers: Set[str]) -> Dict[str, dict]:
        results: Dict[str, dict] = {}
        symbols = await self._fetch_trending(client)

        for sym in symbols:
            ticker = sym.get("symbol", "").upper()
            if not ticker or EXCLUDE_PATTERNS.match(ticker):
                continue
            if ticker in known_tickers:
                continue
            if not TICKER_RE.fullmatch(ticker):
                continue

            # Get basic quote data for sentiment proxy
            quote = await self._fetch_quote(client, ticker)
            
            results[ticker] = {
                "mention_count": max(1, int(quote.get("volume", 0) / 1_000_000)),
                "sentiment": quote.get("sentiment", 0.0),
                "watchlist_count": 0,
                "source": "yahoo_trending",
                "price": quote.get("price", 0),
                "volume": quote.get("volume", 0),
            }

        return results

    async def _fetch_trending(self, client: httpx.AsyncClient) -> List[dict]:
        now = time.time()
        if self._cache and now - self._cache[0] < self._ttl:
            return self._cache[1]
        
        try:
            r = await client.get(
                self.TRENDING_URL,
                headers=HTTP_HEADERS,
                timeout=8.0,
                follow_redirects=True,
            )
            if r.status_code == 200:
                quotes = r.json().get("finance", {}).get("result", [{}])[0].get("quotes", [])
                symbols = [{"symbol": q.get("symbol", ""), "watchlist_count": 0} for q in quotes if q.get("symbol")]
                self._cache = (now, symbols)
                return symbols
        except Exception as e:
            print(f"[Discovery/YahooTrending] error: {e}")
        
        return self._cache[1] if self._cache else []

    async def _fetch_quote(self, client: httpx.AsyncClient, ticker: str) -> dict:
        """Use intraday momentum as sentiment proxy."""
        try:
            r = await client.get(
                self.CHART_URL.format(ticker=ticker),
                params={"range": "5d", "interval": "1d"},
                headers=HTTP_HEADERS,
                timeout=6.0,
                follow_redirects=True,
            )
            if r.status_code != 200:
                return {}
            
            rows = r.json().get("chart", {}).get("result") or []
            if not rows:
                return {}
            
            meta = rows[0].get("meta", {})
            price = float(meta.get("regularMarketPrice") or 0.0)
            prev = float(meta.get("chartPreviousClose") or meta.get("previousClose") or 0.0)
            pct = ((price - prev) / prev * 100.0) if price and prev else 0.0
            volumes = rows[0].get("indicators", {}).get("quote", [{}])[0].get("volume", [])
            volume = int(volumes[-1] or 0) if volumes else 0
            
            sentiment = max(-1.0, min(1.0, pct / 10.0))
            
            return {
                "price": price,
                "volume": volume,
                "sentiment": round(sentiment, 3),
            }
        except Exception as e:
            print(f"[Discovery/YahooQuote] {ticker} error: {e}")
            return {}


class FinvizScanner:
    """Finviz screener — HTML scrape, no auth."""

    SCREENS = {
        "top_gainers": (
            "https://finviz.com/screener.ashx"
            "?v=111&f=cap_smallover,geo_usa,sh_avgvol_o500,sh_price_o1&o=-change&r=1"
        ),
        "unusual_volume": (
            "https://finviz.com/screener.ashx"
            "?v=111&f=cap_smallover,geo_usa,sh_avgvol_o500,sh_price_o1,sh_relvol_o5&o=-volume&r=1"
        ),
        "squeeze_setup": (
            "https://finviz.com/screener.ashx"
            "?v=111&f=cap_smallover,geo_usa,sh_avgvol_o500,sh_price_o1,sh_short_o20&o=-change&r=1"
        ),
        "52wk_high_momo": (
            "https://finviz.com/screener.ashx"
            "?v=111&f=cap_smallover,geo_usa,sh_avgvol_o500,sh_price_o1,ta_highlow52w_nh&o=-volume&r=1"
        ),
    }

    def __init__(self):
        self._cache: Dict[str, Tuple[float, List[dict]]] = {}
        self._ttl = 1800

    async def scan(self, client: httpx.AsyncClient,
                   known_tickers: Set[str]) -> Dict[str, dict]:
        results: Dict[str, dict] = {}
        for screen_name, url in self.SCREENS.items():
            now = time.time()
            cached = self._cache.get(screen_name)
            if cached and now - cached[0] < self._ttl:
                rows = cached[1]
            else:
                rows = await self._fetch_screen(client, url, screen_name)
                if rows:
                    self._cache[screen_name] = (now, rows)

            for row in rows:
                ticker = row.get("ticker", "")
                if not ticker or EXCLUDE_PATTERNS.match(ticker):
                    continue
                if ticker in known_tickers:
                    continue
                
                existing = results.get(ticker, {})
                results[ticker] = {
                    "price":      row.get("price", existing.get("price", 0)),
                    "pct_change": row.get("pct_change", existing.get("pct_change", 0)),
                    "volume":     row.get("volume", existing.get("volume", 0)),
                    "screens":    existing.get("screens", []) + [screen_name],
                    "source":     "finviz",
                }

        return results

    async def _fetch_screen(self, client: httpx.AsyncClient,
                            url: str, name: str) -> List[dict]:
        try:
            r = await client.get(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                                  "Chrome/120.0.0.0 Safari/537.36",
                    "Accept": "text/html,application/xhtml+xml",
                },
                timeout=10.0,
                follow_redirects=True,
            )
            if r.status_code != 200:
                print(f"[Discovery/Finviz] {name} HTTP {r.status_code}")
                return []
            return self._parse_table(r.text)
        except Exception as e:
            print(f"[Discovery/Finviz] {name} error: {e}")
            return []

    @staticmethod
    def _parse_table(html: str) -> List[dict]:
        rows = []
        seen = set()
        for match in re.finditer(r'<tr class="styled-row.*?</tr>', html, re.DOTALL):
            row_html = match.group(0)
            ticker_match = re.search(r'data-boxover-ticker="([A-Z]{1,5})"', row_html)
            if not ticker_match:
                continue
            ticker = ticker_match.group(1)
            if ticker in seen or len(ticker) < 2:
                continue
            seen.add(ticker)

            cells = []
            for cell in re.findall(r'<td[^>]*>(.*?)</td>', row_html, re.DOTALL):
                text = re.sub(r'<[^>]+>', '', cell)
                cells.append(text.strip().replace("\xa0", " "))

            price = pct_change = volume = 0
            try:
                price = float(cells[8].replace(",", ""))
                pct_change = float(cells[9].replace("%", "").replace("+", ""))
                volume = int(cells[10].replace(",", ""))
            except (IndexError, ValueError):
                pass

            rows.append({
                "ticker": ticker,
                "price": price,
                "pct_change": pct_change,
                "volume": volume,
            })

        return rows


class UnusualWhalesScanner:
    """Optional — needs UNUSUAL_WHALES_API_KEY env var."""

    NEWS_URL = "https://api.unusualwhales.com/api/news/headlines"
    MOVERS_URL = "https://api.unusualwhales.com/api/market/movers"

    def __init__(self):
        self._cache: Dict[str, Tuple[float, List[str]]] = {}
        self._ttl = 1800
        self._api_key = os.getenv("UNUSUAL_WHALES_API_KEY", "")

    async def scan(self, client: httpx.AsyncClient,
                   known_tickers: Set[str]) -> Dict[str, dict]:
        if not self._api_key:
            return {}

        counts: Dict[str, dict] = defaultdict(
            lambda: {"count": 0, "sources": [], "has_options_flow": False}
        )

        for source, tickers_found in {
            "uw_news": await self._fetch_headlines(client),
            "uw_movers": await self._fetch_movers(client),
        }.items():
            for ticker in tickers_found:
                if ticker in known_tickers or EXCLUDE_PATTERNS.match(ticker):
                    continue
                counts[ticker]["count"] += 2 if source == "uw_movers" else 1
                if source not in counts[ticker]["sources"]:
                    counts[ticker]["sources"].append(source)

        return {k: v for k, v in counts.items() if v["count"] > 0}

    def _uw_headers(self) -> dict:
        return {**HTTP_HEADERS, "Authorization": f"Bearer {self._api_key}"}

    async def _fetch_headlines(self, client: httpx.AsyncClient) -> List[str]:
        cache_key = "headlines"
        now = time.time()
        cached = self._cache.get(cache_key)
        if cached and now - cached[0] < self._ttl:
            return cached[1]
        try:
            r = await client.get(
                self.NEWS_URL,
                params={"limit": 100},
                headers=self._uw_headers(),
                timeout=8.0,
                follow_redirects=True,
            )
            if r.status_code != 200:
                return []
            tickers: List[str] = []
            for item in r.json().get("data", []):
                related = item.get("tickers") or item.get("symbols") or []
                if isinstance(related, str):
                    related = [related]
                tickers.extend(str(t).upper() for t in related)
            tickers = [t for t in tickers if TICKER_RE.fullmatch(t)]
            self._cache[cache_key] = (now, tickers)
            return tickers
        except Exception as e:
            print(f"[Discovery/UnusualWhales] news error: {e}")
            return []

    async def _fetch_movers(self, client: httpx.AsyncClient) -> List[str]:
        cache_key = "movers"
        now = time.time()
        cached = self._cache.get(cache_key)
        if cached and now - cached[0] < self._ttl:
            return cached[1]
        try:
            r = await client.get(
                self.MOVERS_URL,
                headers=self._uw_headers(),
                timeout=8.0,
                follow_redirects=True,
            )
            if r.status_code != 200:
                return []
            tickers: List[str] = []
            payload = r.json().get("data", {})
            groups = payload.values() if isinstance(payload, dict) else payload
            for group in groups:
                if isinstance(group, list):
                    for item in group:
                        ticker = (item.get("ticker") or item.get("symbol") or "").upper()
                        if ticker:
                            tickers.append(ticker)
            tickers = [t for t in tickers if TICKER_RE.fullmatch(t)]
            self._cache[cache_key] = (now, tickers)
            return tickers
        except Exception as e:
            print(f"[Discovery/UnusualWhales] movers error: {e}")
            return []


class YahooDiscoveryScanner:
    """Yahoo Finance predefined screeners."""

    SCREENERS = {
        "most_active":  "https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?scrIds=most_actives&count=50",
        "day_gainers":  "https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?scrIds=day_gainers&count=50",
        "small_cap_gainers": "https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?scrIds=small_cap_gainers&count=50",
        "trending": "https://query1.finance.yahoo.com/v1/finance/trending/US",
    }

    def __init__(self):
        self._cache: Dict[str, Tuple[float, List[dict]]] = {}
        self._ttl = 1800

    async def scan(self, client: httpx.AsyncClient,
                   known_tickers: Set[str]) -> Dict[str, dict]:
        results: Dict[str, dict] = {}
        for name, url in self.SCREENERS.items():
            cached = self._cache.get(name)
            now = time.time()
            if cached and now - cached[0] < self._ttl:
                rows = cached[1]
            else:
                rows = await self._fetch_screener(client, url)
                if rows:
                    self._cache[name] = (now, rows)

            for row in rows:
                ticker = row.get("symbol", "")
                if not ticker or EXCLUDE_PATTERNS.match(ticker):
                    continue
                if ticker in known_tickers:
                    continue
                if not TICKER_RE.match(ticker):
                    continue
                results[ticker] = {
                    "price":       row.get("regularMarketPrice", 0),
                    "volume":      row.get("regularMarketVolume", 0),
                    "avg_volume":  row.get("averageDailyVolume3Month", 0) or 1,
                    "pct_change":  row.get("regularMarketChangePercent", 0),
                    "market_cap":  row.get("marketCap", 0) / 1e9,
                    "name":        row.get("shortName", ""),
                    "screener":    name,
                }
        return results

    async def _fetch_screener(self, client: httpx.AsyncClient, url: str) -> List[dict]:
        try:
            r = await client.get(
                url,
                headers=HTTP_HEADERS,
                timeout=8.0,
                follow_redirects=True,
            )
            if r.status_code != 200:
                print(f"[Discovery/Yahoo] screener HTTP {r.status_code}")
                return []
            data = r.json()
            result = data.get("finance", {}).get("result") or []
            if not result:
                return []
            quotes = result[0].get("quotes", [])
            return quotes
        except Exception as e:
            print(f"[Discovery/Yahoo] screener error: {e}")
            return []


class SECDiscoveryScanner:
    """EDGAR full-text search — no auth."""

    EFTS_URL = "https://efts.sec.gov/LATEST/search-index?q=%22{query}%22&dateRange=custom&startdt={start}&enddt={end}&forms={form}"
    COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

    FORM_QUERIES = {
        "S-1":   ("", "S-1"),
        "8-K":   ("material definitive", "8-K"),
        "SC 13G": ("", "SC+13G"),
    }

    def __init__(self):
        self._efts_cache: Dict[str, Tuple[float, Set[str]]] = {}
        self._cik_to_ticker: Dict[str, str] = {}
        self._ticker_map_loaded = False
        self._ttl = 7200

    async def _load_ticker_map(self, client: httpx.AsyncClient):
        if self._ticker_map_loaded:
            return
        try:
            r = await client.get(
                self.COMPANY_TICKERS_URL,
                headers={"User-Agent": "HypeTrader research@example.com"},
                timeout=15.0,
            )
            if r.status_code == 200:
                data = r.json()
                for entry in data.values():
                    cik    = str(entry.get("cik_str", "")).zfill(10)
                    ticker = entry.get("ticker", "").upper()
                    if ticker:
                        self._cik_to_ticker[cik] = ticker
                print(f"[Discovery/SEC] Loaded {len(self._cik_to_ticker)} CIK→ticker mappings")
                self._ticker_map_loaded = True
        except Exception as e:
            print(f"[Discovery/SEC] ticker map load error: {e}")

    async def scan(self, client: httpx.AsyncClient,
                   known_tickers: Set[str]) -> Set[str]:
        await self._load_ticker_map(client)
        found: Set[str] = set()
        now = time.time()
        end   = datetime.utcnow().strftime("%Y-%m-%d")
        start = (datetime.utcnow() - timedelta(days=14)).strftime("%Y-%m-%d")

        for form_label, (query, form_code) in self.FORM_QUERIES.items():
            cache_key = form_label
            cached = self._efts_cache.get(cache_key)
            if cached and now - cached[0] < self._ttl:
                found |= cached[1]
                continue

            batch: Set[str] = set()
            try:
                url = self.EFTS_URL.format(
                    query=query, start=start, end=end, form=form_code
                )
                r = await client.get(
                    url,
                    headers={"User-Agent": "HypeTrader research@example.com"},
                    timeout=12.0,
                )
                if r.status_code != 200:
                    print(f"[Discovery/SEC] {form_label} HTTP {r.status_code}")
                    continue

                data  = r.json()
                hits  = data.get("hits", {}).get("hits", [])
                for hit in hits:
                    src = hit.get("_source", {})
                    hit_id = hit.get("_id", "")
                    cik_from_id = hit_id.split("/")[0].zfill(10) if "/" in hit_id else ""
                    ticker = self._cik_to_ticker.get(cik_from_id, "")
                    
                    if not ticker:
                        entity_name = src.get("entity_name", "")
                        words = entity_name.upper().split()
                        for w in words:
                            clean = re.sub(r'[^A-Z]', '', w)
                            if 2 <= len(clean) <= 5 and clean not in {"INC", "LLC", "CORP", "LTD", "THE"}:
                                ticker = clean
                                break

                    if ticker and not EXCLUDE_PATTERNS.match(ticker):
                        batch.add(ticker)

            except Exception as e:
                print(f"[Discovery/SEC] {form_label} error: {e}")

            self._efts_cache[cache_key] = (now, batch)
            found |= batch

        novel = {t for t in found if t not in known_tickers}
        if novel:
            print(f"[Discovery/SEC] Found {len(novel)} novel tickers from filings")
        return novel


class MetadataEnricher:
    """Fetches company description from Yahoo Finance for sector classification."""

    YF_QUOTE_URL = "https://query1.finance.yahoo.com/v10/finance/quoteSummary/{ticker}?modules=assetProfile,defaultKeyStatistics,summaryDetail"

    def __init__(self):
        self._cache: Dict[str, dict] = {}

    async def enrich(self, ticker: str, client: httpx.AsyncClient) -> Optional[dict]:
        if ticker in self._cache:
            return self._cache[ticker]
        try:
            r = await client.get(
                self.YF_QUOTE_URL.format(ticker=ticker),
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=8.0,
            )
            data = r.json()
            result = data.get("quoteSummary", {}).get("result", [])
            if not result:
                return None

            profile    = result[0].get("assetProfile", {})
            key_stats  = result[0].get("defaultKeyStatistics", {})
            summary    = result[0].get("summaryDetail", {})

            description = profile.get("longBusinessSummary", "").lower()
            industry    = profile.get("industry", "").lower()
            sector_yf   = profile.get("sector", "").lower()
            market_cap  = summary.get("marketCap", {}).get("raw", 0) / 1e9
            short_float = key_stats.get("shortPercentOfFloat", {}).get("raw", 0)
            beta        = summary.get("beta", {}).get("raw", 1.0)

            combined = f"{description} {industry} {sector_yf}"
            sector = self._classify_sector(combined)
            sector_bonus = {"ai": 0.3, "crypto": 0.2, "quantum": 0.2, "space": 0.2}.get(sector, 0.0)

            result_data = {
                "sector":       sector,
                "sector_bonus": sector_bonus,
                "market_cap":   round(market_cap, 2),
                "short_float":  round(short_float, 3),
                "beta":         round(beta, 2) if beta else 1.0,
                "description":  description[:200],
            }
            self._cache[ticker] = result_data
            return result_data

        except Exception as e:
            print(f"[Discovery/Enricher] {ticker} error: {e}")
            return None

    @staticmethod
    def _classify_sector(text: str) -> str:
        for sector, keywords in SECTOR_KEYWORDS.items():
            if any(kw in text for kw in keywords):
                return sector
        return "other"


class Qualifier:
    """Multi-gate filter for graduating candidates."""

    @staticmethod
    def passes(c: Candidate) -> Tuple[bool, str]:
        if c.price < GRADUATE_PRICE_MIN:
            return False, f"price too low (${c.price:.2f})"
        if c.price > GRADUATE_PRICE_MAX:
            return False, f"price too high (${c.price:.2f})"
        if c.avg_volume < GRADUATE_VOLUME_MIN:
            return False, f"volume too low ({c.avg_volume:,.0f})"
        if c.market_cap_est > GRADUATE_MARKET_CAP_MAX:
            return False, f"market cap too high (${c.market_cap_est:.0f}B)"
        if c.mention_count < GRADUATE_MENTIONS_MIN:
            return False, f"not enough mentions ({c.mention_count})"
        if len(c.days_seen) < GRADUATE_DAYS_WATCHED:
            return False, f"only seen on {len(c.days_seen)} day(s)"
        if c.score < GRADUATE_SCORE_MIN:
            return False, f"score too low ({c.score:.2f})"
        age_hours = (time.time() - c.first_seen) / 3600
        if age_hours > GRADUATE_WINDOW_HOURS:
            return False, "outside discovery window"
        return True, "ok"

    @staticmethod
    def compute_score(c: Candidate) -> float:
        age_hours  = max((time.time() - c.first_seen) / 3600, 1)
        velocity   = c.mention_count / age_hours
        sentiment  = (
            sum(c.sentiment_scores) / len(c.sentiment_scores)
            if c.sentiment_scores else 0.0
        )
        vol_ratio  = c.avg_volume / GRADUATE_VOLUME_MIN
        source_div = min(len(c.sources) / 3, 1.0)

        score = (
            0.35 * min(velocity / 2.0, 1.0)
            + 0.30 * min(abs(sentiment), 1.0)
            + 0.20 * min(vol_ratio / 10, 1.0)
            + 0.15 * source_div
        )
        return round(score, 3)


class DiscoveryEngine:
    """Orchestrates all scanners and graduates tickers."""

    def __init__(self, store: DiscoveryStore, known_tickers: Optional[Set[str]] = None):
        self.store      = store
        self.known      = known_tickers or set()
        self._yahoo_trending = YahooTrendingScanner()
        self._finviz    = FinvizScanner()
        self._uw        = UnusualWhalesScanner()
        self._yahoo     = YahooDiscoveryScanner()
        self._sec       = SECDiscoveryScanner()
        self._enrich    = MetadataEnricher()
        self._qual      = Qualifier()
        self._last_enrich: Dict[str, float] = {}
        self._enrich_ttl = 86400

    def update_known(self, known: Set[str]):
        self.known = known

    async def run_cycle(self) -> List[str]:
        print("[Discovery] Starting cycle...")
        newly_graduated = []

        async with httpx.AsyncClient() as client:

            # 1. Yahoo Trending — replaces Stocktwits
            yh_hits = await self._yahoo_trending.scan(client, self.known)
            for ticker, data in yh_hits.items():
                self.store.upsert_candidate(
                    ticker, mention=True,
                    source="yahoo_trending",
                    sentiment=data.get("sentiment", 0.0),
                )
                c = self.store._candidates.get(ticker)
                if c:
                    c.mention_count = max(c.mention_count, data.get("mention_count", 1))
                if data.get("price", 0) > 0:
                    self.store.update_price_data(
                        ticker,
                        price=data["price"],
                        avg_volume=data.get("volume", 0),
                        market_cap_est=0,
                    )
            print(f"[Discovery] Yahoo trending: {len(yh_hits)} novel tickers")

            # 2. Finviz screener
            fv_hits = await self._finviz.scan(client, self.known)
            for ticker, data in fv_hits.items():
                screen_count = len(data.get("screens", []))
                self.store.upsert_candidate(
                    ticker, mention=True,
                    source=f"finviz({'|'.join(data.get('screens', []))})",
                )
                c = self.store._candidates.get(ticker)
                if c:
                    c.mention_count += screen_count - 1
                if data.get("price", 0) > 0:
                    self.store.update_price_data(
                        ticker,
                        price=data["price"],
                        avg_volume=data.get("volume", 0),
                        market_cap_est=0,
                    )
            print(f"[Discovery] Finviz: {len(fv_hits)} novel tickers")

            # 3. Unusual Whales (optional, needs key)
            uw_hits = await self._uw.scan(client, self.known)
            for ticker, data in uw_hits.items():
                self.store.upsert_candidate(
                    ticker, mention=True,
                    source="unusual_whales",
                )
                c = self.store._candidates.get(ticker)
                if c:
                    bonus = 3 if data.get("has_options_flow") else 1
                    c.mention_count += bonus
            print(f"[Discovery] UnusualWhales: {len(uw_hits)} novel tickers")

            # 4. Yahoo screener
            yahoo_hits = await self._yahoo.scan(client, self.known)
            for ticker, pd in yahoo_hits.items():
                self.store.upsert_candidate(ticker, mention=True,
                                            source=f"yahoo_{pd['screener']}")
                self.store.update_price_data(
                    ticker,
                    price=pd["price"],
                    avg_volume=pd["avg_volume"],
                    market_cap_est=pd["market_cap"],
                )
            print(f"[Discovery] Yahoo: {len(yahoo_hits)} novel tickers")

            # 5. SEC filings
            sec_tickers = await self._sec.scan(client, self.known)
            for ticker in sec_tickers:
                self.store.upsert_candidate(ticker, mention=True, source="sec_filing")
            print(f"[Discovery] SEC: {len(sec_tickers)} novel tickers")

            # 6. Enrich + score + qualify
            candidates = self.store.candidates()
            for ticker, c in candidates.items():
                if c.graduated:
                    continue

                last = self._last_enrich.get(ticker, 0)
                if time.time() - last > self._enrich_ttl and c.market_cap_est == 0:
                    meta = await self._enrich.enrich(ticker, client)
                    if meta:
                        self.store.update_price_data(
                            ticker,
                            price=c.price,
                            avg_volume=c.avg_volume,
                            market_cap_est=meta["market_cap"],
                        )
                        self.store._candidates[ticker].__dict__.update({
                            "market_cap_est": meta["market_cap"],
                            "sector_guess":   meta["sector"],
                        })
                    self._last_enrich[ticker] = time.time()
                    await asyncio.sleep(0.15)

                score = self._qual.compute_score(c)
                self.store.set_score(ticker, score)

                passes, reason = self._qual.passes(c)
                if passes:
                    meta = await self._enrich.enrich(ticker, client)
                    sector       = meta["sector"]       if meta else c.sector_guess
                    market_cap   = meta["market_cap"]   if meta else c.market_cap_est
                    sector_bonus = meta["sector_bonus"] if meta else 0.0

                    self.store.graduate(ticker, sector, market_cap,
                                        sector_bonus, score)
                    newly_graduated.append(ticker)

        self.store.prune_stale()
        self.store.save()

        print(f"[Discovery] Cycle complete. "
              f"{len(newly_graduated)} newly graduated: {newly_graduated}")
        return newly_graduated

    def get_universe_patch(self) -> Tuple[Dict[str, float], Dict[str, str], Dict[str, float]]:
        mcap_patch: Dict[str, float]  = {}
        sector_patch: Dict[str, str]  = {}
        bonus_patch: Dict[str, float] = {}
        for ticker, g in self.store.graduated().items():
            mcap_patch[ticker]   = g.market_cap
            sector_patch[ticker] = g.sector
            bonus_patch[ticker]  = g.sector_bonus
        return mcap_patch, sector_patch, bonus_patch