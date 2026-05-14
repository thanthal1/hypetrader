"""
reddit.py - Social/news scraper without Reddit.

Sources:
- Yahoo Finance headlines (always works, unlimited)
- Finnhub company news (free tier, no auth for basic use)
- Alpha Vantage news sentiment (free tier, pre-computed sentiment scores)
- Pushshift Reddit archive (no auth, archived data)
"""

import calendar
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import httpx

from config import cfg

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
}

YAHOO_NEWS_URL = "https://query1.finance.yahoo.com/v1/finance/search"
FINNHUB_NEWS_URL = "https://finnhub.io/api/v1/company-news"
ALPHAVANTAGE_NEWS_URL = "https://www.alphavantage.co/query"
PUSHSHIFT_URL = "https://api.pullpush.io/reddit/search/submission/"

SOURCE_WEIGHTS: Dict[str, float] = {
    "yahoo_news": 0.7,
    "finnhub": 0.8,
    "alphavantage": 0.9,
    "pushshift": 0.6,
    "stocktwits": 1.5,
    "wallstreetbets": 1.0,
    "stocks": 0.8,
    "investing": 0.5,
    "pennystocks": 0.6,
    "wsb": 1.0,
    "rocketlab": 1.5,
    "astspacemobile": 1.5,
    "microstrategy": 1.5,
    "carvana": 1.5,
    "palantir": 1.5,
    "pltr": 1.5,
    "sofi": 1.5,
    "rivian": 1.5,
    "lucidmotors": 1.5,
    "ionq": 1.5,
    "transocean": 1.5,
    "ginkgobioworks": 1.5,
    "beamtherapeutics": 1.5,
    "appharvest": 1.5,
    "quantumscape": 1.5,
    "virgingalactic": 1.5,
    "astraspace": 1.5,
    "supermicro": 1.5,
    "smci_stock": 1.5,
    "bigbearai": 1.5,
    "soundhound": 1.5,
    "servrobotics": 1.5,
    "hims": 1.5,
    "upstart": 1.5,
    "robinhood_stock": 1.5,
    "opendoor": 1.5,
    "spacestocks": 1.2,
    "spacs": 1.2,
    "evstocks": 1.2,
    "biotech": 1.2,
    "qcstocks": 1.2,
}

# Kept for backward compatibility with main.py imports
TICKER_SUBREDDITS: Dict[str, List[str]] = {
    "RKLB": ["RocketLab", "SpaceStocks", "wallstreetbets", "stocks"],
    "ASTS": ["ASTSpaceMobile", "SpaceStocks", "wallstreetbets", "stocks"],
    "MSTR": ["MicroStrategy", "wallstreetbets", "investing"],
    "CVNA": ["CarVana", "wallstreetbets", "stocks"],
    "PLTR": ["PLTR", "Palantir", "wallstreetbets", "stocks"],
    "SOFI": ["SOFI", "sofi", "wallstreetbets", "stocks"],
    "RIVN": ["Rivian", "RIVN", "EVstocks", "wallstreetbets"],
    "LCID": ["lucidmotors", "EVstocks", "wallstreetbets"],
    "IONQ": ["IonQ", "QCStocks", "wallstreetbets"],
    "RIG": ["Transocean", "wallstreetbets", "stocks"],
    "DNA": ["GinkgoBioworks", "biotech", "wallstreetbets"],
    "BEAM": ["beamtherapeutics", "biotech", "wallstreetbets"],
    "APPH": ["AppHarvest", "pennystocks", "wallstreetbets"],
    "QS": ["QuantumScape", "wallstreetbets", "stocks"],
    "SPCE": ["VirginGalactic", "SpaceStocks", "wallstreetbets"],
    "ASTR": ["AstraSpace", "SpaceStocks", "wallstreetbets"],
    "SMCI": ["SMCI_Stock", "Supermicro", "wallstreetbets", "stocks"],
    "BBAI": ["BigBearai", "wallstreetbets", "stocks"],
    "SOUN": ["SoundHound", "wallstreetbets", "stocks"],
    "SERV": ["ServRobotics", "wallstreetbets", "stocks"],
    "HIMS": ["Hims", "wallstreetbets", "stocks"],
    "UPST": ["Upstart", "wallstreetbets", "stocks"],
    "HOOD": ["Robinhood_stock", "HOOD", "wallstreetbets", "stocks"],
    "OPEN": ["OPEN", "Opendoor", "wallstreetbets", "stocks"],
    "CRKN": ["CrownElectrokinetics", "pennystocks", "wallstreetbets"],
}

GENERIC_SUBS = {"wallstreetbets", "stocks", "investing", "pennystocks", "wsb"}


@dataclass
class RedditPost:
    id: str
    text: str
    ticker: str
    subreddit: str
    source_weight: float
    created_utc: float
    score: int
    num_comments: int
    age_minutes: float


class HybridScraper:
    """News scraper using Yahoo, Finnhub, Alpha Vantage, and Pushshift. No live Reddit."""

    def __init__(self):
        self._cache: Dict[str, List[RedditPost]] = {}
        self._cache_ts: Dict[str, float] = {}
        self._client = httpx.Client(
            headers=HEADERS,
            timeout=12.0,
            follow_redirects=True,
        )
        self._last_request_time = 0.0

    def _rate_limit(self, min_delay: float = 1.0):
        """Ensure minimum delay between API calls."""
        elapsed = time.time() - self._last_request_time
        if elapsed < min_delay:
            time.sleep(min_delay - elapsed)
        self._last_request_time = time.time()

    def _fetch_yahoo_news(self, ticker: str, limit: int, max_age_hours: float) -> List[RedditPost]:
        """Yahoo Finance headlines — most reliable, never blocks."""
        try:
            self._rate_limit(0.5)
            r = self._client.get(
                YAHOO_NEWS_URL,
                params={"q": ticker, "quotesCount": 0, "newsCount": min(limit, 20)},
                timeout=8.0,
            )
            if r.status_code != 200:
                return []
            
            now = time.time()
            cutoff_utc = now - (max_age_hours * 3600)
            posts: List[RedditPost] = []
            
            for item in r.json().get("news", []):
                created = float(item.get("providerPublishTime") or 0)
                if created < cutoff_utc:
                    continue
                title = item.get("title", "") or ""
                summary = item.get("summary", "") or ""
                text = f"{title}. {summary}".strip()
                if not text:
                    continue
                posts.append(RedditPost(
                    id=item.get("uuid", item.get("link", "")),
                    text=text[:2000],
                    ticker=ticker,
                    subreddit="yahoo_news",
                    source_weight=SOURCE_WEIGHTS["yahoo_news"],
                    created_utc=created,
                    score=0,
                    num_comments=0,
                    age_minutes=(now - created) / 60.0,
                ))
            return posts
        except Exception as e:
            print(f"[Yahoo] {ticker} error: {e}")
            return []

    def _fetch_finnhub_news(self, ticker: str, limit: int, max_age_hours: float) -> List[RedditPost]:
        """Finnhub company news — free tier available."""
        try:
            now = time.time()
            cutoff_utc = now - (max_age_hours * 3600)
            
            # Calculate date range
            to_date = time.strftime("%Y-%m-%d", time.localtime(now))
            from_date = time.strftime("%Y-%m-%d", time.localtime(cutoff_utc))
            
            self._rate_limit(1.0)
            token = getattr(cfg, "finnhub_api_key", "")
            params = {
                "symbol": ticker,
                "from": from_date,
                "to": to_date,
            }
            if token:
                params["token"] = token
                
            r = self._client.get(FINNHUB_NEWS_URL, params=params, timeout=10.0)
            if r.status_code != 200:
                if r.status_code == 403:
                    print(f"[Finnhub] {ticker} 403 — may need API key")
                return []
            
            posts: List[RedditPost] = []
            for item in r.json()[:limit]:
                # Finnhub uses datetime string
                created_str = item.get("datetime", "")
                if isinstance(created_str, str):
                    try:
                        created = calendar.timegm(time.strptime(created_str, "%Y-%m-%d %H:%M:%S"))
                    except (ValueError, TypeError):
                        created = now
                else:
                    created = int(created_str) if created_str else now
                
                if created < cutoff_utc:
                    continue
                
                title = item.get("headline", "") or ""
                summary = item.get("summary", "") or ""
                text = f"{title}. {summary}".strip()
                if not text:
                    continue
                    
                posts.append(RedditPost(
                    id=str(item.get("id", "")) or f"fh_{hash(text) % 100000}",
                    text=text[:2000],
                    ticker=ticker,
                    subreddit="finnhub",
                    source_weight=SOURCE_WEIGHTS["finnhub"],
                    created_utc=created,
                    score=0,
                    num_comments=0,
                    age_minutes=(now - created) / 60.0,
                ))
            return posts
        except Exception as e:
            print(f"[Finnhub] {ticker} error: {e}")
            return []

    def _fetch_alphavantage_sentiment(self, ticker: str, limit: int, max_age_hours: float) -> List[RedditPost]:
        """Alpha Vantage news with pre-computed sentiment scores."""
        try:
            api_key = getattr(cfg, "alphavantage_api_key", "")
            if not api_key:
                return []
            
            self._rate_limit(3.0)  # Free tier is 25/day = ~1 per hour
            r = self._client.get(
                ALPHAVANTAGE_NEWS_URL,
                params={
                    "function": "NEWS_SENTIMENT",
                    "tickers": ticker,
                    "apikey": api_key,
                    "limit": min(limit, 50),
                },
                timeout=15.0,
            )
            if r.status_code != 200:
                return []
            
            data = r.json()
            now = time.time()
            cutoff_utc = now - (max_age_hours * 3600)
            posts: List[RedditPost] = []
            
            for item in data.get("feed", []):
                # Alpha Vantage uses "time_published" format: 20240101T120000
                time_str = item.get("time_published", "")
                try:
                    created = calendar.timegm(time.strptime(time_str, "%Y%m%dT%H%M%S"))
                except (ValueError, TypeError):
                    continue
                
                if created < cutoff_utc:
                    continue
                
                title = item.get("title", "") or ""
                summary = item.get("summary", "") or ""
                text = f"{title}. {summary}".strip()
                if not text:
                    continue
                
                # Use their sentiment score as weight modifier
                sentiment_score = float(item.get("overall_sentiment_score", 0))
                base_weight = SOURCE_WEIGHTS["alphavantage"]
                # Boost weight if sentiment is strongly directional
                weight = base_weight * (1.0 + abs(sentiment_score))
                
                posts.append(RedditPost(
                    id=item.get("url", "")[:50] or f"av_{hash(text) % 100000}",
                    text=text[:2000],
                    ticker=ticker,
                    subreddit="alphavantage",
                    source_weight=weight,
                    created_utc=created,
                    score=int(item.get("overall_sentiment_label", "Neutral") != "Neutral"),
                    num_comments=0,
                    age_minutes=(now - created) / 60.0,
                ))
            return posts
        except Exception as e:
            print(f"[AlphaVantage] {ticker} error: {e}")
            return []

    def _fetch_pushshift(self, ticker: str, limit: int, max_age_hours: float) -> List[RedditPost]:
        """Pushshift Reddit archive — no auth needed, archived posts only."""
        try:
            now = time.time()
            cutoff_utc = now - (max_age_hours * 3600)
            
            self._rate_limit(1.5)
            r = self._client.get(
                PUSHSHIFT_URL,
                params={
                    "q": ticker,
                    "subreddit": "wallstreetbets,stocks,investing",
                    "sort": "desc",
                    "size": min(limit, 100),
                    "after": int(cutoff_utc),
                    "sort_type": "created_utc",
                },
                timeout=12.0,
            )
            if r.status_code != 200:
                return []
            
            posts: List[RedditPost] = []
            for item in r.json().get("data", []):
                created = float(item.get("created_utc", 0))
                if created < cutoff_utc:
                    continue
                
                title = item.get("title", "") or ""
                selftext = item.get("selftext", "") or ""
                if selftext in ("[deleted]", "[removed]"):
                    selftext = ""
                text = (title + " " + selftext).strip()[:2000]
                if not text:
                    continue
                
                sub = item.get("subreddit", "unknown")
                posts.append(RedditPost(
                    id=item.get("id", ""),
                    text=text,
                    ticker=ticker,
                    subreddit=f"pushshift_{sub}",
                    source_weight=SOURCE_WEIGHTS.get(sub, 0.6),
                    created_utc=created,
                    score=int(item.get("score", 0)),
                    num_comments=int(item.get("num_comments", 0)),
                    age_minutes=(now - created) / 60.0,
                ))
            return posts
        except Exception as e:
            print(f"[Pushshift] {ticker} error: {e}")
            return []

    def fetch_posts(
        self,
        ticker: str,
        limit: int = 100,
        max_age_hours: float = 2.0,
        cache_ttl: int = 60,
    ) -> List[RedditPost]:
        """Fetch from Yahoo, Finnhub, Alpha Vantage, and Pushshift. No live Reddit API."""
        cache_key = f"{ticker}:{limit}:{max_age_hours}"
        now = time.time()

        if cache_key in self._cache:
            if now - self._cache_ts.get(cache_key, 0) < cache_ttl:
                return self._cache[cache_key]

        cutoff_utc = now - (max_age_hours * 3600)
        all_posts: List[RedditPost] = []
        seen_ids = set()

        # 1. Yahoo Finance — always works, no key needed
        yahoo_posts = self._fetch_yahoo_news(ticker, limit, max_age_hours)
        for p in yahoo_posts:
            if p.id not in seen_ids:
                seen_ids.add(p.id)
                all_posts.append(p)

        # 2. Finnhub — free tier works without key (rate limited)
        finnhub_posts = self._fetch_finnhub_news(ticker, limit, max_age_hours)
        for p in finnhub_posts:
            if p.id not in seen_ids:
                seen_ids.add(p.id)
                all_posts.append(p)

        # 3. Alpha Vantage — needs key, but gives sentiment scores
        av_posts = self._fetch_alphavantage_sentiment(ticker, limit, max_age_hours)
        for p in av_posts:
            if p.id not in seen_ids:
                seen_ids.add(p.id)
                all_posts.append(p)

        # 4. Pushshift Reddit archive — no auth, delayed data
        if len(all_posts) < limit // 2:
            pushshift_posts = self._fetch_pushshift(ticker, limit, max_age_hours)
            for p in pushshift_posts:
                if p.id not in seen_ids:
                    seen_ids.add(p.id)
                    all_posts.append(p)

        # 5. If still empty, widen time window
        if not all_posts and max_age_hours < 24.0:
            extended = 24.0
            print(f"[Scraper] {ticker}: widening to {extended}h")
            yahoo_ext = self._fetch_yahoo_news(ticker, limit, extended)
            finn_ext = self._fetch_finnhub_news(ticker, limit, extended)
            for p in yahoo_ext + finn_ext:
                if p.id not in seen_ids:
                    seen_ids.add(p.id)
                    all_posts.append(p)

        all_posts.sort(key=lambda p: p.created_utc, reverse=True)

        self._cache[cache_key] = all_posts
        self._cache_ts[cache_key] = now
        sources = sorted({p.subreddit for p in all_posts})
        print(f"[Scraper] {ticker}: {len(all_posts)} posts from {sources or ['none']}")
        return all_posts

    def close(self):
        self._client.close()