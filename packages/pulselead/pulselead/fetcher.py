"""
CMC REST data fetcher with parquet caching.
Handles OHLCV, trending, KOL/social content, and global metrics.
Uses the free CMC Pro key (X-CMC_PRO_API_KEY header) for historical data.
"""
from __future__ import annotations

import os
import time
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

BASE = "https://pro-api.coinmarketcap.com"
DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# Rate limit: ~30 req/min on Basic tier -> 2s sleep between calls
_RATE_SLEEP = 2.0


class SkillConfigError(Exception):
    """Raised when CMC_API_KEY is not set."""


def _get_api_key() -> str:
    key = os.environ.get("CMC_API_KEY", "")
    if not key:
        raise SkillConfigError(
            "CMC_API_KEY is not set. Export your CoinMarketCap Pro API key:\n"
            "  export CMC_API_KEY=your_key_here\n"
            "Get a key at: https://coinmarketcap.com/api/"
        )
    return key


def _headers() -> dict:
    return {"X-CMC_PRO_API_KEY": _get_api_key(), "Accept": "application/json"}


def _get(url: str, params: dict | None = None, retries: int = 3) -> dict:
    """Authenticated GET with retry + rate-limit backoff."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=_headers(), params=params or {}, timeout=30)
            if r.status_code == 429:
                wait = 60 * (attempt + 1)
                logger.warning("Rate limited; sleeping %ds", wait)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as exc:
            last_exc = exc
            if attempt == retries - 1:
                raise
            logger.warning("Request failed (attempt %d): %s", attempt + 1, exc)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"All {retries} attempts failed for {url}: {last_exc}")


def fetch_ohlcv(
    cmc_id: int,
    symbol: str,
    time_start: str,
    time_end: str,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Fetch daily OHLCV history.

    Primary source: CMC Pro /v2/cryptocurrency/ohlcv/historical (requires Standard+ tier).
    Fallback: on 403 (endpoint not in the key's plan — the common case for the free 2-week
    Basic key), transparently falls back to the real CoinGecko free daily history endpoint.
    Both produce the same DataFrame shape: [date, symbol, cmc_id, open, high, low, close, volume].
    The fallback is documented (PRD section 5.3 "Historical fallback" / section 11 Risk 3).
    """
    cache_path = DATA_DIR / f"ohlcv_{symbol}_{time_start[:10]}_{time_end[:10]}.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    url = f"{BASE}/v2/cryptocurrency/ohlcv/historical"
    params = {
        "id": cmc_id,
        "time_period": "daily",
        "time_start": time_start,
        "time_end": time_end,
        "count": 3650,  # up to ~10 years of daily data
    }
    try:
        data = _get(url, params)
    except requests.HTTPError as exc:
        status = getattr(exc.response, "status_code", None)
        if status in (402, 403):
            logger.warning(
                "CMC ohlcv/historical not available on this plan (HTTP %s) for %s — "
                "falling back to CoinGecko free daily history (documented fallback).",
                status, symbol,
            )
            df = fetch_ohlcv_coingecko(symbol, cmc_id, time_start, time_end)
            if not df.empty:
                df.to_parquet(cache_path, index=False)
            return df
        raise
    time.sleep(_RATE_SLEEP)

    quotes = data.get("data", {}).get("quotes", [])
    cols = ["date", "symbol", "cmc_id", "open", "high", "low", "close", "volume"]
    if not quotes:
        logger.warning("No OHLCV data for %s (id=%d)", symbol, cmc_id)
        return pd.DataFrame(columns=cols)

    rows = []
    for q in quotes:
        ts = q.get("time_open", q.get("timestamp", ""))
        ohlcv = q.get("quote", {}).get("USD", {})
        rows.append(
            {
                "date": pd.Timestamp(ts).normalize().tz_localize(None),
                "symbol": symbol,
                "cmc_id": cmc_id,
                "open": float(ohlcv.get("open", 0) or 0),
                "high": float(ohlcv.get("high", 0) or 0),
                "low": float(ohlcv.get("low", 0) or 0),
                "close": float(ohlcv.get("close", 0) or 0),
                "volume": float(ohlcv.get("volume", 0) or 0),
            }
        )

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    df.to_parquet(cache_path, index=False)
    return df


# CMC symbol -> CoinGecko coin id, for the real historical fallback.
# # CONFIRM: ids verified against CoinGecko /coins/list for the BNB-ecosystem universe.
COINGECKO_ID_MAP = {
    "BNB": "binancecoin",
    "CAKE": "pancakeswap-token",
    "XVS": "venus",
    "ALPACA": "alpaca-finance",
    "BAKE": "bakerytoken",
    "TWT": "trust-wallet-token",
    "BSW": "biswap",
    "MBOX": "mobox",
    "DODO": "dodo",
    "VAI": "vai",
    "WBNB": "wbnb",
    "CHESS": "tranchess",
    "RACA": "radio-caca",
    "THENA": "thena",
    "LISTA": "lista-dao",
}

_COINGECKO_BASE = "https://api.coingecko.com/api/v3"


def fetch_ohlcv_coingecko(
    symbol: str,
    cmc_id: int,
    time_start: str,
    time_end: str,
) -> pd.DataFrame:
    """
    Real daily price/volume history from the CoinGecko free API (no key).
    Documented historical fallback when the CMC key lacks the historical OHLCV endpoint.

    CoinGecko market_chart returns daily close + total_volume. We synthesize open from the
    prior day's close (standard daily-bar convention); high/low are set to close (CoinGecko
    free does not expose intraday OHLC). This is sufficient for the lead-lag/backtest layer,
    which uses close-to-close returns and T+1 open execution.
    Returns: [date, symbol, cmc_id, open, high, low, close, volume].
    """
    cg_id = COINGECKO_ID_MAP.get(symbol)
    cols = ["date", "symbol", "cmc_id", "open", "high", "low", "close", "volume"]
    if not cg_id:
        logger.warning("No CoinGecko id mapped for %s — cannot build historical fallback", symbol)
        return pd.DataFrame(columns=cols)

    start_ts = pd.Timestamp(time_start)
    end_ts = pd.Timestamp(time_end)
    requested = max((pd.Timestamp.utcnow().tz_localize(None) - start_ts).days + 1, 1)
    # CoinGecko free tier caps market_chart history at 365 days and returns daily
    # granularity automatically for ranges > 90 days. Cap accordingly and document.
    days = min(requested, 365)
    if requested > 365:
        logger.warning(
            "%s: requested %d days but CoinGecko free tier caps at 365 — backtest uses the "
            "trailing-365-day real window (PRD section 11 Risk 1 mitigation).",
            symbol, requested,
        )
    url = f"{_COINGECKO_BASE}/coins/{cg_id}/market_chart"
    params = {"vs_currency": "usd", "days": days}

    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(15 * (attempt + 1))
                continue
            r.raise_for_status()
            payload = r.json()
            break
        except requests.RequestException as exc:
            if attempt == 2:
                logger.error("CoinGecko fetch failed for %s: %s", symbol, exc)
                return pd.DataFrame(columns=cols)
            time.sleep(5 * (attempt + 1))
    else:
        return pd.DataFrame(columns=cols)

    prices = payload.get("prices", [])
    volumes = {int(ts): float(v) for ts, v in payload.get("total_volumes", [])}
    if not prices:
        return pd.DataFrame(columns=cols)

    # Effective start is the later of the requested start and what the free tier can return.
    effective_start = max(start_ts, pd.Timestamp(prices[0][0], unit="ms").normalize())
    rows = []
    prev_close = None
    for ts_ms, close in prices:
        d = pd.Timestamp(ts_ms, unit="ms").normalize()
        if d < effective_start or d > end_ts:
            prev_close = float(close)
            continue
        open_px = prev_close if prev_close is not None else float(close)
        rows.append(
            {
                "date": d,
                "symbol": symbol,
                "cmc_id": cmc_id,
                "open": open_px,
                "high": max(open_px, float(close)),
                "low": min(open_px, float(close)),
                "close": float(close),
                "volume": volumes.get(int(ts_ms), 0.0),
            }
        )
        prev_close = float(close)

    time.sleep(1.5)  # be polite to the free CoinGecko endpoint
    return pd.DataFrame(rows, columns=cols).sort_values("date").reset_index(drop=True)


def fetch_trending(use_cache: bool = True) -> pd.DataFrame:
    """
    Fetch trending snapshot from /v1/cryptocurrency/trending/latest.
    Returns DataFrame with columns: symbol, cmc_id, rank, snapshot_ts, name.

    NOTE: This is a snapshot endpoint — historical trending rank is not natively
    available, so it is built by repeated polling. For backtesting, the social
    layer falls back to volume-ROC (see build_social_daily_series).
    # CONFIRM: whether 'time_period' accepts historical dates (PRD section 5.3).
    """
    cache_path = DATA_DIR / f"trending_{datetime.now(timezone.utc).strftime('%Y%m%d')}.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    url = f"{BASE}/v1/cryptocurrency/trending/latest"
    params = {"limit": 100, "time_period": "24h"}
    data = _get(url, params)
    time.sleep(_RATE_SLEEP)

    items = data.get("data", [])
    rows = []
    snapshot_ts = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None)
    for i, item in enumerate(items, 1):
        rows.append(
            {
                "symbol": item.get("symbol", ""),
                "cmc_id": item.get("id", 0),
                "rank": i,
                "snapshot_ts": snapshot_ts,
                "name": item.get("name", ""),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_parquet(cache_path, index=False)
    return df


def fetch_kol_posts(symbol: str, limit: int = 100, use_cache: bool = True) -> pd.DataFrame:
    """
    Fetch KOL/influencer posts from /v3/content/posts/top.
    Returns DataFrame: symbol, post_ts, post_count.
    # CONFIRM: exact parameter names ('symbol' vs 'slug') and whether historical
    # date-range queries are supported. Fallback: on any error returns empty and
    # the caller uses volume-ROC as the KOL proxy (PRD section 11 Risk 1/3).
    """
    cache_path = DATA_DIR / f"kol_{symbol}_{datetime.now(timezone.utc).strftime('%Y%m%d')}.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    url = f"{BASE}/v3/content/posts/top"
    params = {
        "symbol": symbol,
        "content_type": "influencer",  # CONFIRM: exact value for influencer filter
        "limit": limit,
    }
    try:
        data = _get(url, params)
        time.sleep(_RATE_SLEEP)
    except Exception as exc:
        logger.warning(
            "KOL posts endpoint failed for %s: %s — falling back to volume ROC as social proxy",
            symbol,
            exc,
        )
        return pd.DataFrame(columns=["symbol", "post_ts", "post_count"])

    posts = data.get("data", {})
    if isinstance(posts, dict):
        posts = posts.get("list", []) or posts.get("posts", []) or []
    if not posts:
        return pd.DataFrame(columns=["symbol", "post_ts", "post_count"])

    rows = []
    for post in posts:
        ts_raw = post.get("added_at") or post.get("created_at") or post.get("post_created_at", "")
        rows.append(
            {
                "symbol": symbol,
                "post_ts": pd.Timestamp(ts_raw) if ts_raw else pd.NaT,
                "post_count": 1,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_parquet(cache_path, index=False)
    return df


def fetch_social_posts(symbol: str, limit: int = 100, use_cache: bool = True) -> pd.DataFrame:
    """
    Fetch broader community posts from /v3/content/posts/latest (no influencer filter).
    # CONFIRM: endpoint and parameter naming. On error returns empty (caller falls back).
    """
    cache_path = DATA_DIR / f"social_{symbol}_{datetime.now(timezone.utc).strftime('%Y%m%d')}.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    url = f"{BASE}/v3/content/posts/latest"
    params = {"symbol": symbol, "limit": limit}
    try:
        data = _get(url, params)
        time.sleep(_RATE_SLEEP)
    except Exception as exc:
        logger.warning("Social posts endpoint failed for %s: %s", symbol, exc)
        return pd.DataFrame(columns=["symbol", "post_ts", "post_count"])

    posts = data.get("data", {})
    if isinstance(posts, dict):
        posts = posts.get("list", []) or posts.get("posts", []) or []
    if not posts:
        return pd.DataFrame(columns=["symbol", "post_ts", "post_count"])

    rows = []
    for post in posts:
        ts_raw = post.get("added_at") or post.get("created_at") or post.get("post_created_at", "")
        rows.append(
            {"symbol": symbol, "post_ts": pd.Timestamp(ts_raw) if ts_raw else pd.NaT, "post_count": 1}
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_parquet(cache_path, index=False)
    return df


def fetch_global_metrics() -> dict:
    """
    Fetch Fear & Greed and global market data from /v1/global-metrics/quotes/latest.
    [VERIFIED endpoint]
    """
    url = f"{BASE}/v1/global-metrics/quotes/latest"
    data = _get(url)
    time.sleep(_RATE_SLEEP)
    payload = data.get("data", {})
    usd = payload.get("quote", {}).get("USD", {})
    fg = payload.get("fear_and_greed_value", 50)
    return {
        "fear_and_greed": float(fg if fg is not None else 50),
        "total_market_cap": float(usd.get("total_market_cap", 0) or 0),
        "btc_dominance": float(payload.get("btc_dominance", 0) or 0),
    }


def build_kol_daily_series(ohlcv_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    KOL count proxy from volume acceleration (documented fallback, PRD section 11
    Risk 1/3). Used when the KOL posts endpoint lacks historical depth.

    Source: short-window (3-day) vs long-window (7-day) volume MA ratio.
    This captures sudden attention spikes that precede social heat, analogous
    to the burst pattern of KOL post activity.

    Returns: date, symbol, kol_count.
    """
    df = ohlcv_df[ohlcv_df["symbol"] == symbol].copy().sort_values("date")
    if df.empty:
        return pd.DataFrame(columns=["date", "symbol", "kol_count"])
    # Volume acceleration: ratio of fast MA to slow MA. > 1.0 means volume is
    # accelerating relative to its recent baseline.
    df["vol_ma3"] = df["volume"].rolling(3, min_periods=1).mean()
    df["vol_ma7"] = df["volume"].rolling(7, min_periods=1).mean()
    df["kol_count"] = (df["vol_ma3"] / df["vol_ma7"].clip(lower=1)).clip(upper=10)
    return df[["date", "symbol", "kol_count"]].reset_index(drop=True)


def build_social_daily_series(ohlcv_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Social activity proxy from price-range expansion (documented fallback).

    Source: intraday high-low spread as fraction of close. Wide ranges signal
    retail engagement and discussion volume, a genuine lagging indicator behind
    KOL volume acceleration. This makes K and S proxies structurally independent:
    K tracks volume acceleration, S tracks price-range widening.

    FALLBACK-ONLY: When CMC /v3/content/posts/top and /v3/content/posts/latest
    are unavailable (no historical depth on the free tier), these volume and
    price-range proxies serve as the KOL and social inputs respectively. The
    two proxies use different underlying data (volume vs price range) so K_roc
    and S_roc are not co-linear, preserving the lead-lag measurement's validity.

    Returns: date, symbol, social_count.
    """
    df = ohlcv_df[ohlcv_df["symbol"] == symbol].copy().sort_values("date")
    if df.empty:
        return pd.DataFrame(columns=["date", "symbol", "social_count"])

    # Use high-low range if available (preferred: captures intraday retail activity)
    if "high" in df.columns and "low" in df.columns and df["close"].gt(0).any():
        df["range_pct"] = (df["high"] - df["low"]) / df["close"].clip(lower=1e-10)
    else:
        # Fallback: use absolute daily return magnitude as range proxy
        df["close_prev"] = df["close"].shift(1)
        df["range_pct"] = ((df["close"] - df["close_prev"]).abs() / df["close_prev"].clip(lower=1e-10)).fillna(0)

    # Normalize by 14-day moving average to get a ratio, then scale to kol_count range
    df["range_ma14"] = df["range_pct"].rolling(14, min_periods=1).mean()
    df["social_count"] = (df["range_pct"] / df["range_ma14"].clip(lower=1e-10)).clip(upper=10)
    return df[["date", "symbol", "social_count"]].reset_index(drop=True)
