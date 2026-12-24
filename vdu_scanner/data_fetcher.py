# data_fetcher.py
import logging
import pandas as pd
import yfinance as yf
import streamlit as st
import requests
import io
from config import NIFTY50_SYMBOLS, NIFTY100_SYMBOLS, LOOKBACK_DAYS

logger = logging.getLogger(__name__)


def _flatten_yf_dataframe(df: pd.DataFrame, symbol_ns: str = None) -> pd.DataFrame | None:
    """
    Normalizes a yfinance DataFrame to have flat column names (Open, High, Low, Close, Volume).
    Handles both single-ticker flat DataFrames and multi-ticker MultiIndex DataFrames.
    Compatible with yfinance 1.x (auto_adjust=True by default).
    """
    if df is None or df.empty:
        return None

    # Case 1: MultiIndex columns (multi-ticker download) — extract the specific ticker slice
    if isinstance(df.columns, pd.MultiIndex):
        if symbol_ns is not None:
            # Try exact match first, then case-insensitive
            all_tickers = df.columns.get_level_values(1).unique().tolist()
            matched_ticker = None
            for t in all_tickers:
                if t.upper() == symbol_ns.upper():
                    matched_ticker = t
                    break
            if matched_ticker is None:
                return None
            ticker_df = df.xs(matched_ticker, axis=1, level=1).copy()
        else:
            # Single ticker wrapped in MultiIndex — drop the ticker level
            ticker_df = df.copy()
            ticker_df.columns = ticker_df.columns.get_level_values(0)
    else:
        # Case 2: Already flat columns (single ticker download)
        ticker_df = df.copy()

    # In yfinance 1.x with auto_adjust=True, 'Adj Close' is gone; 'Close' is adjusted.
    # Rename 'Price' -> 'Close' if needed (some versions emit 'Price')
    if 'Price' in ticker_df.columns and 'Close' not in ticker_df.columns:
        ticker_df.rename(columns={'Price': 'Close'}, inplace=True)

    required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    if not all(col in ticker_df.columns for col in required_cols):
        return None

    df_clean = ticker_df[required_cols].copy()
    df_clean = df_clean.dropna(subset=['Close'])
    df_clean = df_clean[df_clean['Volume'] > 0]

    if df_clean.empty:
        return None

    # Reset index so Date becomes a column
    df_clean = df_clean.reset_index()
    df_clean.rename(columns={df_clean.columns[0]: 'Date'}, inplace=True)
    df_clean['Date'] = pd.to_datetime(df_clean['Date']).dt.tz_localize(None)

    return df_clean


import threading
import time

class ThreadSafeTTLCache:
    def __init__(self, ttl_seconds, max_size):
        self.cache = {}
        self.ttl = ttl_seconds
        self.max_size = max_size
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            if key in self.cache:
                value, timestamp = self.cache[key]
                if time.time() - timestamp < self.ttl:
                    return value
                else:
                    del self.cache[key]
            return None

    def set(self, key, value):
        with self.lock:
            if len(self.cache) >= self.max_size:
                # Remove oldest entry
                oldest_key = min(self.cache.keys(), key=lambda k: self.cache[k][1])
                del self.cache[oldest_key]
            self.cache[key] = (value, time.time())

_ohlcv_cache = ThreadSafeTTLCache(ttl_seconds=900, max_size=150)

def fetch_ohlcv(symbol: str) -> pd.DataFrame | None:
    """
    Fetches daily OHLCV data using a local SQLite database for incremental caching.
    """
    formatted_symbol = symbol.strip().upper()
    if not formatted_symbol.endswith(".NS"):
        formatted_symbol = f"{formatted_symbol}.NS"
        
    cached_df = _ohlcv_cache.get(formatted_symbol)
    if cached_df is not None:
        return cached_df.copy()

    try:
        import database
    except ImportError:
        database = None
    
    db_df = None
    latest_date_in_db = None
    need_full_fetch = True
    fetch_period = f"{LOOKBACK_DAYS}d"

    # 2. Try fetching from SQLite/Postgres DB
    if database:
        db_df = database.get_historical_data_ohlcv(formatted_symbol, limit=LOOKBACK_DAYS)
        latest_date_in_db = database.get_latest_date_ohlcv(formatted_symbol)
        
        if latest_date_in_db:
            from datetime import datetime, timedelta
            try:
                latest_date = datetime.strptime(latest_date_in_db, "%Y-%m-%d").date()
                today = datetime.now().date()
                days_diff = (today - latest_date).days
                
                # Assume weekend/holiday diff up to 3 days is normal and doesn't need fetch if it's the weekend
                if days_diff <= 0 or (days_diff <= 2 and today.weekday() >= 5):
                    if db_df is not None and len(db_df) >= 60:
                        _ohlcv_cache.set(formatted_symbol, db_df)
                        return db_df.copy()
                
                if db_df is not None and len(db_df) >= 60 and days_diff < LOOKBACK_DAYS:
                    # Incremental update: fetch missing days plus a 5 day buffer
                    fetch_period = f"{min(days_diff + 5, LOOKBACK_DAYS)}d"
                    need_full_fetch = False
                else:
                    need_full_fetch = True
                    fetch_period = f"{LOOKBACK_DAYS}d"
            except Exception as e:
                logger.debug("Date parsing error in fetch_ohlcv: %s", e)
                
    # Fallback to local_cache_manager if db fails and needs full fetch
    if need_full_fetch:
        from local_cache_manager import get_cached_ohlcv, save_to_cache
        cached_parquet_df = get_cached_ohlcv(formatted_symbol, "1d")
        if cached_parquet_df is not None and len(cached_parquet_df) >= 60:
            if database:
                database.save_data_ohlcv(formatted_symbol, cached_parquet_df)
            _ohlcv_cache.set(formatted_symbol, cached_parquet_df)
            return cached_parquet_df.copy()

    import time
    import threading
    
    # Global semaphore to rate limit individual fallback fetches across threads
    if not hasattr(fetch_ohlcv, "_yf_semaphore"):
        fetch_ohlcv._yf_semaphore = threading.Semaphore(3)

    retries = 0
    max_retries = 2
    backoff = 1.5

    while retries <= max_retries:
        try:
            with fetch_ohlcv._yf_semaphore:
                df = yf.download(
                    tickers=formatted_symbol,
                    period=fetch_period,
                    interval="1d",
                    progress=False,
                )

            result = _flatten_yf_dataframe(df)
            if result is not None:
                # Save to database
                if database:
                    database.save_data_ohlcv(formatted_symbol, result)
                    
                    # If it was an incremental fetch, combine with DB data
                    if not need_full_fetch and db_df is not None and not db_df.empty:
                        combined = pd.concat([db_df, result]).drop_duplicates(subset=['Date'], keep='last')
                        combined = combined.sort_values('Date').tail(LOOKBACK_DAYS).reset_index(drop=True)
                        result = combined
                else:
                    from local_cache_manager import save_to_cache
                    save_to_cache(formatted_symbol, result, "1d")
                    
                _ohlcv_cache.set(formatted_symbol, result)
                return result.copy()
            raise ValueError("Empty or invalid DataFrame from yfinance")

        except Exception as e:
            retries += 1
            if retries > max_retries:
                logger.error("Error fetching OHLCV for symbol %s after %d retries: %s", symbol, max_retries, e)
                # Return whatever we have in DB if fetch fails
                if db_df is not None and not db_df.empty:
                    _ohlcv_cache.set(formatted_symbol, db_df)
                    return db_df.copy()
                return None
            time.sleep(backoff)
            backoff *= 2.0

    return None


@st.cache_data(ttl=3600)
def get_index_stocks(index_name: str) -> list[str]:
    """
    Always returns the Top 1500 NSE equity symbols by liquidity/market cap.
    """
    return get_top1500_nse_symbols()


def get_top1000_nse_symbols() -> list[str]:
    """
    Returns the curated Top 1000 NSE liquid equities, combining:
    1. NIFTY 100 / NIFTY 500 constituents (RELIANCE, SBIN, TCS, PNB, etc.)
    2. The Breadth Ledger (markets.manasarora.com) 788-stock liquid momentum universe
    3. Active NSE mainboard equities across all letters A-Z.
    """
    import json
    import os
    json_path = os.path.join(os.path.dirname(__file__), 'nse_top1000_symbols.json')
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r') as f:
                syms = json.load(f)
            if syms and len(syms) >= 100:
                return syms[:1000]
        except Exception:
            pass

    # Fallback: prioritize NIFTY100 before taking remainder
    all_syms = get_all_nse_symbols()
    seen = set()
    combined = []
    for s in NIFTY100_SYMBOLS:
        if s not in seen:
            combined.append(s)
            seen.add(s)
    for s in all_syms:
        if s not in seen:
            combined.append(s)
            seen.add(s)
    return combined[:1000]


@st.cache_data(ttl=3600)
def get_top1500_nse_symbols() -> list[str]:
    """
    Returns up to 1500 active NSE symbols: starts with the curated Top 1000
    and expands using active symbols in local historical_ohlcv (or NSE mainboard list).
    """
    base = get_top1000_nse_symbols()
    seen = {s.strip().upper().replace(".NS", "") for s in base if s.strip()}
    combined = list(seen)

    try:
        import database
        conn = database.get_connection()
        if conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT symbol FROM historical_ohlcv "
                "WHERE timeframe = '1d' AND date >= '2026-11-15' "
                "GROUP BY symbol "
                "ORDER BY AVG(COALESCE(close, 0) * COALESCE(volume, 0)) DESC"
            )
            for row in cur.fetchall():
                sym = (row[0] if isinstance(row, (tuple, list)) else row["symbol"]).strip().upper().replace(".NS", "")
                if sym and sym not in seen:
                    seen.add(sym)
                    combined.append(sym)
                    if len(combined) >= 1500:
                        break
            cur.close()
            conn.close()
    except Exception:
        pass

    if len(combined) < 1500:
        try:
            for s in get_all_nse_symbols():
                sym = s.strip().upper().replace(".NS", "")
                if sym and sym not in seen:
                    seen.add(sym)
                    combined.append(sym)
                    if len(combined) >= 1500:
                        break
        except Exception:
            pass

    return combined[:1500]


MAX_NSE_SYMBOLS = 2500  # Allows full universe of active NSE stocks

def get_all_nse_symbols() -> list[str]:
    """
    Downloads the official constituent list of all listed equity shares on the
    National Stock Exchange of India (NSE) directly from the nsearchives.
    Filters to keep mainboard active equities (SERIES == 'EQ').
    Returns at most MAX_NSE_SYMBOLS (3000) stocks.
    """
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.9',
    }

    # Load from the local JSON file to completely bypass NSE blocking on Streamlit Cloud
    import json
    import os
    try:
        json_path = os.path.join(os.path.dirname(__file__), 'nse_all_symbols.json')
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                symbols = json.load(f)
            if symbols and len(symbols) > 100:
                symbols = symbols[:MAX_NSE_SYMBOLS]
                logger.info("Successfully loaded %d active NSE symbols from local JSON cache (capped at %d).", len(symbols), MAX_NSE_SYMBOLS)
                return symbols
    except Exception as e:
        logger.error("Failed to load local JSON cache: %s", e)

    # Try the newer, more stable nsearchives URL first
    urls = [
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        "https://archives.nseindia.com/content/equities/EQUITY_L_CO_ME.csv"
    ]

    for url in urls:
        try:
            logger.info("Fetching all NSE listed equities from: %s", url)
            res = requests.get(url, headers=headers, timeout=12)
            if res.status_code == 200:
                df = pd.read_csv(io.StringIO(res.text))

                # Normalize column headers by stripping whitespace and capitalizing
                df.columns = df.columns.str.strip().str.upper()

                if 'SYMBOL' in df.columns and 'SERIES' in df.columns:
                    # Filter to only keep active mainboard EQ series
                    eq_df = df[df['SERIES'].astype(str).str.strip().str.upper() == 'EQ']
                    symbols = eq_df['SYMBOL'].dropna().astype(str).tolist()
                    clean_symbols = [s.strip() for s in symbols if s.strip() and s.strip() != 'SYMBOL']
                    if len(clean_symbols) > 100:
                        clean_symbols = clean_symbols[:MAX_NSE_SYMBOLS]
                        logger.info("Successfully loaded %d active NSE symbols from %s (capped at %d).", len(clean_symbols), url, MAX_NSE_SYMBOLS)
                        return clean_symbols
        except Exception as e:
            logger.error("Failed to fetch from %s: %s", url, e)

    # Graceful fallback to NIFTY 500 constituents if all downloads fail
    logger.warning("Falling back to NIFTY 500 constituent list.")
    return fetch_nifty500_constituent_symbols()


def fetch_nifty500_constituent_symbols() -> list[str]:
    """
    Tries to retrieve the NIFTY 500 stock index list via nsepython.
    Gracefully falls back to downloading the official constituent CSV directly
    from the NSE website archives.
    """
    # Step A: Direct official NSE URL download
    try:
        url = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        res = requests.get(url, headers=headers, timeout=10)
        if res.status_code == 200:
            df = pd.read_csv(io.StringIO(res.text))
            if 'Symbol' in df.columns:
                symbols = df['Symbol'].dropna().astype(str).tolist()
                clean_symbols = [s.strip() for s in symbols if s.strip() and s.strip() != 'Symbol']
                if len(clean_symbols) > 50:
                    return clean_symbols
    except Exception as ex:
        logger.error("NSE direct constituent list download failed: %s", ex)
        
    # Step B: Fallback to niftyindices.com (more reliable alternative)
    try:
        url2 = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
        headers2 = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        res2 = requests.get(url2, headers=headers2, timeout=10)
        if res2.status_code == 200:
            df = pd.read_csv(io.StringIO(res2.text))
            if 'Symbol' in df.columns:
                symbols = df['Symbol'].dropna().astype(str).tolist()
                clean_symbols = [s.strip() for s in symbols if s.strip() and s.strip() != 'Symbol']
                if len(clean_symbols) > 50:
                    return clean_symbols
    except Exception as ex:
        logger.error("Niftyindices fallback download failed: %s", ex)

    # Step C: Fallback to static NIFTY 100 lists if everything fails
    logger.warning("Returning static NIFTY 100 constituent list as backup.")
    return NIFTY100_SYMBOLS


@st.cache_data(ttl=86400)
def fetch_nse_company_names() -> dict:
    """
    Downloads the official constituent list of listed equities on the NSE
    and builds a dictionary mapping symbols to corporate names.
    """
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.9',
    }
    urls = [
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        "https://archives.nseindia.com/content/equities/EQUITY_L_CO_ME.csv"
    ]
    name_map = {}
    for url in urls:
        try:
            logger.info("Downloading NSE company names from: %s", url)
            res = requests.get(url, headers=headers, timeout=8)
            if res.status_code == 200:
                df = pd.read_csv(io.StringIO(res.text))
                df.columns = df.columns.str.strip().str.upper()
                if 'SYMBOL' in df.columns and 'NAME OF COMPANY' in df.columns:
                    for _, row in df.iterrows():
                        sym = str(row['SYMBOL']).strip().upper()
                        name = str(row['NAME OF COMPANY']).strip()
                        if sym and name:
                            name_map[sym] = name
                    if len(name_map) > 100:
                        logger.info("Successfully mapped %d company names from %s.", len(name_map), url)
                        return name_map
        except Exception as e:
            logger.error("Failed to fetch company names from %s: %s", url, e)
    return {}

@st.cache_data(ttl=86400 * 7)
def fetch_sector_map() -> dict:
    """
    Downloads multiple Nifty lists and uses local cache to map symbols to their industry/sector.
    Returns a dictionary of {symbol: industry}.
    """
    urls = [
        "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
        "https://archives.nseindia.com/content/indices/ind_niftymidcap150list.csv",
        "https://archives.nseindia.com/content/indices/ind_niftysmallcap250list.csv",
        "https://archives.nseindia.com/content/indices/ind_niftymicrocap250_list.csv"
    ]
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    sector_map = {}
    
    # Base from local JSON if generated
    import json
    import os
    base_dir = os.path.dirname(os.path.abspath(__file__))
    map_path = os.path.join(base_dir, "sector_map.json")
    if os.path.exists(map_path):
        try:
            with open(map_path, "r") as f:
                sector_map.update(json.load(f))
        except Exception as e:
            logger.warning("Failed to load sector_map.json: %s", e)

    if len(sector_map) >= 100:
        return sector_map

    for url in urls:
        try:
            res = requests.get(url, headers=headers, timeout=10)
            if res.status_code == 200:
                df = pd.read_csv(io.StringIO(res.text))
                if 'Symbol' in df.columns and 'Industry' in df.columns:
                    for _, row in df.iterrows():
                        sym = str(row['Symbol']).strip().upper()
                        ind = str(row['Industry']).strip()
                        if sym and ind and ind.lower() != 'nan':
                            sector_map[sym] = ind
        except Exception as ex:
            logger.error("Failed to fetch sectors from %s: %s", url, ex)
            
    return sector_map

_sector_memory_cache = {}

@st.cache_data(ttl=86400 * 7)
def get_stock_sector(symbol: str, allow_network: bool = False) -> str:
    """Returns the sector for a symbol from the cached static map (fast), or optionally yfinance."""
    sym = symbol.strip().upper()
    base_sym = sym.replace('.NS', '')
    
    if base_sym in _sector_memory_cache:
        return _sector_memory_cache[base_sym]
        
    sector_map = fetch_sector_map()
    if base_sym in sector_map:
        _sector_memory_cache[base_sym] = sector_map[base_sym]
        return sector_map[base_sym]
    if sym in sector_map:
        _sector_memory_cache[base_sym] = sector_map[sym]
        return sector_map[sym]
    
    if not allow_network:
        return 'Unknown'

    # Fallback to yfinance (cached so it only runs once per symbol)
    try:
        yf_sym = f"{base_sym}.NS"
        info = yf.Ticker(yf_sym).info
        sec = info.get('sector') or info.get('industry') or 'Unknown'
        _sector_memory_cache[base_sym] = sec
        return sec
    except Exception:
        _sector_memory_cache[base_sym] = 'Unknown'
        return 'Unknown'


_ohlcv_timeframe_cache = ThreadSafeTTLCache(ttl_seconds=900, max_size=150)


def fetch_ohlcv_timeframe(symbol: str, interval: str = "1d", period: str = None) -> pd.DataFrame | None:
    """
    Fetches historical candles for a given NSE symbol, supporting customized intervals and lookback periods.
    Compatible with yfinance 1.x.
    """
    formatted_symbol = symbol.strip().upper()
    if not formatted_symbol.endswith(".NS"):
        formatted_symbol = f"{formatted_symbol}.NS"
        
    cache_key = f"{formatted_symbol}_{interval}_{period}"
    cached_df = _ohlcv_timeframe_cache.get(cache_key)
    if cached_df is not None:
        return cached_df.copy()

    if period is None:
        if interval == "15m":
            period = "60d"
        elif interval in ["60m", "1h"]:
            period = "730d"
            interval = "60m"
        elif interval == "1wk":
            period = "2y"
        elif interval == "1mo":
            period = "5y"
        else:
            period = f"{LOOKBACK_DAYS}d"
            interval = "1d"

    import time
    retries = 0
    max_retries = 2
    backoff = 1.5

    while retries <= max_retries:
        try:
            df = yf.download(
                tickers=formatted_symbol,
                period=period,
                interval=interval,
                progress=False,
            )

            result = _flatten_yf_dataframe(df)
            if result is not None:
                # For intraday intervals, keep zero-volume bars
                if interval in ["15m", "60m"]:
                    # Re-fetch without dropping zero volume rows
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                    if 'Price' in df.columns and 'Close' not in df.columns:
                        df.rename(columns={'Price': 'Close'}, inplace=True)
                    req_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
                    if all(col in df.columns for col in req_cols):
                        df_clean = df[req_cols].copy().dropna(subset=['Close'])
                        if not df_clean.empty:
                            df_clean = df_clean.reset_index()
                            df_clean.rename(columns={df_clean.columns[0]: 'Date'}, inplace=True)
                            df_clean['Date'] = pd.to_datetime(df_clean['Date']).dt.tz_localize(None)
                            _ohlcv_timeframe_cache.set(cache_key, df_clean)
                            return df_clean.copy()
                _ohlcv_timeframe_cache.set(cache_key, result)
                return result.copy()
            raise ValueError("Empty or invalid DataFrame from yfinance")

        except Exception as e:
            retries += 1
            if retries > max_retries:
                logger.error("Error fetching OHLCV for %s (%s, %s): %s", symbol, interval, period, e)
                return None
            time.sleep(backoff)
            backoff *= 2.0

    return None


# =============================================================================
# MARKET CONDITION & RELATIVE STRENGTH HELPERS
# =============================================================================

_MARKET_HEALTH_CACHE: tuple[float, dict] | None = None


def get_market_condition() -> dict:
    """
    Returns Nifty 50 market health based on price vs 50-DMA and 200-DMA.
    - 'Bullish'  : CMP > SMA50 > SMA200  (strong uptrend — best time to buy breakouts)
    - 'Caution'  : CMP > SMA200 but below SMA50  (above long-term trend but weak near-term)
    - 'Bearish'  : CMP < SMA200  (downtrend — avoid new buys, reduce exposure)

    Caches valid non-zero responses for 15 minutes; never caches transient 'Unknown' failures.
    """
    global _MARKET_HEALTH_CACHE
    import time as _time
    now = _time.time()
    if _MARKET_HEALTH_CACHE is not None and (now - _MARKET_HEALTH_CACHE[0]) < 900:
        return dict(_MARKET_HEALTH_CACHE[1])

    df = None
    try:
        df = yf.download("^NSEI", period="250d", interval="1d", progress=False, timeout=10)
    except Exception:
        df = None

    if df is None or df.empty:
        try:
            df = yf.Ticker("^NSEI").history(period="1y", interval="1d")
        except Exception:
            df = None

    try:
        if df is not None and not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if 'Price' in df.columns and 'Close' not in df.columns:
                df.rename(columns={'Price': 'Close'}, inplace=True)

            close = df['Close'].dropna()
            if len(close) >= 50:
                cmp = float(close.iloc[-1])
                sma50 = float(close.rolling(50).mean().iloc[-1])
                sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else sma50
                prev_close = float(close.iloc[-2]) if len(close) >= 2 else cmp
                change_pct = round((cmp - prev_close) / prev_close * 100, 2) if prev_close > 0 else 0.0

                if cmp > sma50 and sma50 > sma200:
                    status, emoji = 'Bullish', '🟢'
                elif cmp > sma200:
                    status, emoji = 'Caution', '🟡'
                else:
                    status, emoji = 'Bearish', '🔴'

                res = {
                    'status':     status,
                    'emoji':      emoji,
                    'cmp':        round(cmp, 2),
                    'sma50':      round(sma50, 2),
                    'sma200':     round(sma200, 2),
                    'change_pct': change_pct,
                }
                if cmp > 0:
                    _MARKET_HEALTH_CACHE = (_time.time(), dict(res))
                return res
    except Exception as e:
        logger.error("get_market_condition error: %s", e)

    # Secondary fallback via breadth_ledger's Nifty snapshot if Yahoo throttles cloud IP
    try:
        from breadth_ledger import fetch_breadth_data
        b_data = fetch_breadth_data() or {}
        n_info = b_data.get("nifty") or {}
        idx_chg = b_data.get("indexChg") or {}
        b_cmp = float(n_info.get("close") or n_info.get("cmp") or 0.0)
        b_sma50 = float(n_info.get("sma50") or n_info.get("ma50") or 0.0)
        b_sma200 = float(n_info.get("sma200") or n_info.get("ma200") or 0.0)
        b_chg = float(idx_chg.get("nifty", n_info.get("chg", 0.0)) or 0.0)
        if b_cmp > 0:
            if b_sma50 > 0 and b_sma200 > 0:
                status, emoji = ('Bullish', '🟢') if (b_cmp > b_sma50 > b_sma200) else (('Caution', '🟡') if b_cmp > b_sma200 else ('Bearish', '🔴'))
            else:
                status, emoji = 'Caution', '🟡'
            return {'status': status, 'emoji': emoji, 'cmp': round(b_cmp, 2), 'sma50': round(b_sma50, 2), 'sma200': round(b_sma200, 2), 'change_pct': round(b_chg, 2)}
    except Exception:
        pass

    return {'status': 'Unknown', 'emoji': '⚪', 'cmp': 0.0, 'sma50': 0.0, 'sma200': 0.0, 'change_pct': 0.0}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_nifty50_returns() -> dict:
    """
    Fetches Nifty 50 index trailing returns over 1M, 3M, 6M, 12M
    for use in per-stock Relative Strength (RS Rating) calculation.
    Cached for 1 hour — benchmark returns don't need sub-minute freshness.
    """
    try:
        df = yf.download("^NSEI", period="400d", interval="1d", progress=False)
        if df is None or df.empty:
            return {}

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if 'Price' in df.columns and 'Close' not in df.columns:
            df.rename(columns={'Price': 'Close'}, inplace=True)

        close = df['Close'].dropna()
        n = len(close)
        cmp = float(close.iloc[-1])

        def _ret(periods: int) -> float:
            if n >= periods + 1:
                base = float(close.iloc[-(periods + 1)])
                return (cmp - base) / base * 100.0 if base > 0 else 0.0
            return 0.0

        return {
            '1m':  round(_ret(21),  2),
            '3m':  round(_ret(63),  2),
            '6m':  round(_ret(126), 2),
            '12m': round(_ret(252), 2),
        }
    except Exception as e:
        logger.error("fetch_nifty50_returns error: %s", e)
        return {}


def calculate_rs_rating(df: pd.DataFrame, nifty_returns: dict) -> float:
    """
    Calculates Relative Strength Rating of a stock vs Nifty 50.
    Uses O'Neil-style weighted trailing returns: 1M(40%), 3M(20%), 6M(20%), 12M(20%).

    Returns a score on 1-99 scale:
      - RS Rating > 80  : Strong outperformer (top 20% vs index)
      - RS Rating 50-80 : Moderate outperformer
      - RS Rating < 50  : Underperformer (avoid buying)

    Args:
        df: Stock OHLCV DataFrame with a 'Close' column.
        nifty_returns: Dict from fetch_nifty50_returns() with keys '1m','3m','6m','12m'.
    Returns:
        RS Rating float (1-99). Returns 50.0 as neutral default if data is insufficient.
    """
    if df is None or len(df) < 21 or not nifty_returns:
        return 50.0
    try:
        close = df['Close']
        n = len(close)
        cmp = float(close.iloc[-1])

        def _ret(periods: int) -> float:
            if n >= periods + 1:
                base = float(close.iloc[-(periods + 1)])
                return (cmp - base) / base * 100.0 if base > 0 else 0.0
            return 0.0

        stock_returns = {
            '1m':  _ret(21),
            '3m':  _ret(63),
            '6m':  _ret(126),
            '12m': _ret(252),
        }
        weights = {'1m': 0.40, '3m': 0.20, '6m': 0.20, '12m': 0.20}

        # Weighted excess return vs Nifty benchmark
        rs_delta = sum(
            (stock_returns.get(k, 0.0) - nifty_returns.get(k, 0.0)) * w
            for k, w in weights.items()
        )
        # Normalize to 1-99 scale centered at 50 (neutral = same as index)
        rs_rating = max(1.0, min(99.0, 50.0 + rs_delta))
        return round(rs_rating, 1)
    except Exception as e:
        logger.error("calculate_rs_rating error: %s", e)
        return 50.0


@st.cache_data(ttl=86400, show_spinner=False)
def get_market_cap_cr(symbol: str) -> float:
    """
    Returns market capitalisation in Indian Crores (₹ Cr) for a given NSE symbol.
    Cached for 24 hours — market cap doesn't change meaningfully intraday.
    Returns 0.0 if the lookup fails (symbol delisted, API error, etc.).
    """
    try:
        sym = symbol.strip().upper()
        if not sym.endswith('.NS'):
            sym = f"{sym}.NS"
        info = yf.Ticker(sym).info
        mc = info.get('marketCap', 0) or 0
        return round(mc / 1e7, 1)  # Convert Rupees → Crores (1 Crore = 10,000,000)
    except Exception:
        return 0.0


def parse_nse_delivery_csv(csv_text: str) -> dict[str, dict]:
    """
    Parse official NSE `sec_bhavdata_full_DDMMYYYY.csv` text into a dict mapping
    EQ-series symbols to `{"deliv_pct": float, "deliv_qty": int}`.
    """
    if not csv_text or not csv_text.strip():
        return {}
    try:
        df = pd.read_csv(io.StringIO(csv_text))
        df.columns = df.columns.astype(str).str.strip().str.upper()
        if "SYMBOL" not in df.columns or "DELIV_PER" not in df.columns:
            return {}

        if "SERIES" in df.columns:
            series_clean = df["SERIES"].astype(str).str.strip().str.upper()
            df = df[series_clean == "EQ"]

        df = df.copy()
        df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip().str.upper()
        df["DELIV_PER_NUM"] = pd.to_numeric(
            df["DELIV_PER"].astype(str).str.strip(), errors="coerce"
        )
        if "DELIV_QTY" in df.columns:
            df["DELIV_QTY_NUM"] = pd.to_numeric(
                df["DELIV_QTY"].astype(str).str.strip(), errors="coerce"
            ).fillna(0)
        else:
            df["DELIV_QTY_NUM"] = 0

        out: dict[str, dict] = {}
        for _, row in df.dropna(subset=["DELIV_PER_NUM"]).iterrows():
            sym = row["SYMBOL"]
            if not sym or sym == "NAN":
                continue
            out[sym] = {
                "deliv_pct": round(float(row["DELIV_PER_NUM"]), 2),
                "deliv_qty": int(row["DELIV_QTY_NUM"]),
            }
        return out
    except Exception as exc:
        logger.warning("Failed to parse NSE delivery CSV: %s", exc)
        return {}


def _fetch_nse_bhavcopy_text(url: str, session: requests.Session | None, headers: dict) -> str:
    """Fetch NSE bhavdata CSV text via `requests`, falling back to `curl_cffi` TLS impersonation."""
    try:
        client = session or requests
        resp = client.get(url, headers=headers, timeout=4)
        if resp.status_code == 200 and "DELIV_PER" in resp.text[:400].upper():
            return resp.text
    except Exception as exc:
        logger.debug("requests delivery fetch failed for %s: %s", url, exc)
    try:
        from curl_cffi import requests as cffi_requests
        resp2 = cffi_requests.get(url, headers=headers, impersonate="chrome120", timeout=5)
        if resp2.status_code == 200 and "DELIV_PER" in resp2.text[:400].upper():
            return resp2.text
    except Exception as exc2:
        logger.debug("curl_cffi delivery fetch failed for %s: %s", url, exc2)
    return ""


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_nse_delivery_history(days: int = 3, max_lookback_days: int = 12) -> dict:
    """
    Fetch the latest `days` trading days of official NSE daily delivery % bhavcopy
    (`sec_bhavdata_full_DDMMYYYY.csv`) in parallel for fast refresh.
    """
    from concurrent.futures import ThreadPoolExecutor
    from datetime import datetime, timedelta
    import pytz

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,text/plain,*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/",
    }
    base_urls = (
        "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d}.csv",
        "https://archives.nseindia.com/products/content/sec_bhavdata_full_{d}.csv",
    )
    now_ist = datetime.now(pytz.timezone("Asia/Kolkata"))

    candidates: list[tuple[str, str]] = []
    for offset in range(max_lookback_days + 1):
        cand = now_ist - timedelta(days=offset)
        if cand.weekday() >= 5:
            continue
        candidates.append((cand.strftime("%Y-%m-%d"), cand.strftime("%d%m%Y")))

    def _fetch_one(pair: tuple[str, str]) -> tuple[str, dict[str, dict]] | None:
        date_iso, date_tag = pair
        for url_tmpl in base_urls:
            txt = _fetch_nse_bhavcopy_text(url_tmpl.format(d=date_tag), None, headers)
            if txt:
                parsed = parse_nse_delivery_csv(txt)
                if len(parsed) >= 100:
                    return (date_iso, parsed)
        return None

    collected: list[tuple[str, dict[str, dict]]] = []
    # Fetch in small parallel batches (starts with the most recent `days` weekdays)
    idx = 0
    batch_size = max(days, 3)
    with ThreadPoolExecutor(max_workers=3) as executor:
        while len(collected) < days and idx < len(candidates):
            batch = candidates[idx:idx + batch_size]
            idx += batch_size
            for res in executor.map(_fetch_one, batch):
                if res is not None:
                    collected.append(res)
                    logger.info("Loaded NSE delivery data for %s (%d symbols).", res[0], len(res[1]))
                    if len(collected) >= days:
                        break

    if not collected:
        return {"date": "", "dates": [], "data": {}, "history": {}}

    # Sort chronologically (oldest -> newest)
    collected.sort(key=lambda item: item[0])
    dates = [d for d, _ in collected]
    latest_date, latest_data = collected[-1]
    history: dict[str, list[dict]] = {}
    for d_iso, day_map in collected:
        for sym, info in day_map.items():
            history.setdefault(sym, []).append({
                "date": d_iso,
                "deliv_pct": float(info["deliv_pct"]),
                "deliv_qty": int(info.get("deliv_qty", 0)),
            })

    return {
        "date": latest_date,
        "dates": dates,
        "data": latest_data,
        "history": history,
    }


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_nse_delivery_data(max_lookback_days: int = 7) -> dict:
    """Fetch the latest single trading day of official NSE daily delivery % bhavcopy."""
    res = fetch_nse_delivery_history(days=1, max_lookback_days=max_lookback_days)
    return {"date": res.get("date", ""), "data": res.get("data", {})}

