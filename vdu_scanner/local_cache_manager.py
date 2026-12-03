import time
import threading
import pandas as pd
import database

# We no longer use local filesystem cache
# All cache is stored in the Neon PostgreSQL historical_ohlcv table

CACHE_TTL_SECONDS = 8 * 3600

# Short-lived in-memory cache so multiple tabs requesting the 1500-stock universe
# in the same page load share one Neon round-trip instead of repeating it 4x.
_BULK_MEM_LOCK = threading.Lock()
_BULK_MEM_CACHE: dict[tuple, tuple[float, dict]] = {}
_BULK_MEM_TTL = 120.0


def invalidate_bulk_mem_cache() -> None:
    """Clear the short-lived bulk OHLCV cache after writes."""
    with _BULK_MEM_LOCK:
        _BULK_MEM_CACHE.clear()

def resample_ohlcv(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Resamples a daily OHLCV DataFrame to a higher timeframe."""
    if df is None or df.empty:
        return df
    
    reset_index = False
    if 'Date' in df.columns:
        df = df.set_index('Date')
        reset_index = True
        
    agg_dict = {
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum'
    }
    agg_cols = {col: agg_dict[col] for col in df.columns if col in agg_dict}
    
    resampled = df.resample(freq).agg(agg_cols).dropna()
    
    if reset_index:
        resampled = resampled.reset_index()
    return resampled

def _normalize_tf(tf: str) -> str:
    """Normalizes any timeframe representation (e.g., 'Daily (1d)', '1d') to canonical short string."""
    if not tf:
        return "1d"
    tf_lower = str(tf).lower()
    if "week" in tf_lower or "1wk" in tf_lower:
        return "1wk"
    if "month" in tf_lower or "1mo" in tf_lower:
        return "1mo"
    return "1d"

def get_cached_ohlcv(symbol: str, timeframe: str = "1d", ignore_ttl: bool = False) -> pd.DataFrame | None:
    """Returns the cached DataFrame if it exists and is not stale (unless ignore_ttl=True)."""
    clean_sym = symbol.strip().upper().replace(".NS", "")
    timeframe = _normalize_tf(timeframe)
    conn = None
    try:
        conn = database.get_connection()
        cur = conn.cursor()
        cur.execute("SELECT date, open, high, low, close, volume FROM historical_ohlcv WHERE symbol=? AND timeframe=? ORDER BY date ASC", (clean_sym, timeframe))
        rows = cur.fetchall()
        cur.close()
        
        # Require at least 30 historical bars to avoid poisoning charts and indicators with truncated history
        if not rows or len(rows) < 30:
            return None
            
        columns = [desc[0] for desc in cur.description]
        df = pd.DataFrame(rows, columns=columns)
        df.rename(columns={"date": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}, inplace=True)
        df['Date'] = pd.to_datetime(df['Date'])
        return df
    except Exception as e:
        print(f"Error reading DB cache for {clean_sym}: {e}")
        return None
    finally:
        if conn:
            conn.close()

def bulk_get_cached_ohlcv(symbols: list, timeframe: str = "1d", min_latest_date: str = None) -> dict:
    """Returns a dictionary of DataFrames for multiple symbols in a single query."""
    if not symbols:
        return {}
        
    timeframe = _normalize_tf(timeframe)
    clean_syms = [s.strip().upper().replace(".NS", "") for s in symbols]
    cache_key = None
    if min_latest_date is None and len(clean_syms) >= 50:
        cache_key = (timeframe, tuple(clean_syms))
        now = time.time()
        with _BULK_MEM_LOCK:
            entry = _BULK_MEM_CACHE.get(cache_key)
            if entry and (now - entry[0]) < _BULK_MEM_TTL:
                return entry[1]

    result_dict = {}
    conn = None
    min_date_val = pd.to_datetime(min_latest_date).date() if min_latest_date else None
    
    try:
        conn = database.get_connection()
        cur = conn.cursor()
        
        # Process in chunks of 500
        chunk_size = 500
        for i in range(0, len(clean_syms), chunk_size):
            chunk = clean_syms[i:i+chunk_size]
            placeholders = ','.join(['?' for _ in chunk])
            query = f"SELECT symbol, date, open, high, low, close, volume FROM historical_ohlcv WHERE timeframe=? AND symbol IN ({placeholders}) ORDER BY date ASC"
            
            args = [timeframe] + chunk
            cur.execute(query, args)
            rows = cur.fetchall()
            
            if rows:
                columns = [desc[0] for desc in cur.description]
                df_all = pd.DataFrame(rows, columns=columns)
                df_all.rename(columns={"symbol": "Symbol", "date": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}, inplace=True)
                df_all['Date'] = pd.to_datetime(df_all['Date'])
                for sym, group in df_all.groupby('Symbol'):
                    df_sym = group.drop(columns=['Symbol']).reset_index(drop=True)
                    # Filter out truncated caches with fewer than 30 bars
                    if len(df_sym) >= 30:
                        if min_date_val:
                            last_d = df_sym['Date'].iloc[-1].date()
                            if last_d < min_date_val:
                                continue
                        result_dict[sym] = df_sym
                    
        cur.close()
        if cache_key is not None and result_dict:
            with _BULK_MEM_LOCK:
                if len(_BULK_MEM_CACHE) >= 4:
                    _BULK_MEM_CACHE.clear()
                _BULK_MEM_CACHE[cache_key] = (time.time(), result_dict)
        return result_dict
    except Exception as e:
        print(f"Error reading bulk DB cache: {e}")
        return result_dict
    finally:
        if conn:
            conn.close()

def save_to_cache(symbol: str, df: pd.DataFrame, timeframe: str = "1d"):
    """Saves the DataFrame to the Neon DB cache."""
    if df is None or df.empty:
        return
        
    timeframe = _normalize_tf(timeframe)
    clean_sym = symbol.strip().upper().replace(".NS", "")
    conn = None
    
    try:
        conn = database.get_connection()
        cur = conn.cursor()
        
        # Optimization: Only filter to dates >= max_date if existing table already has substantial history (>= 50 bars)
        cur.execute("SELECT MAX(date) as max_date, COUNT(*) as cnt FROM historical_ohlcv WHERE symbol=? AND timeframe=?", (clean_sym, timeframe))
        max_date_row = cur.fetchone()
        if max_date_row and max_date_row['max_date'] and (max_date_row['cnt'] or 0) >= 50:
            max_date = pd.to_datetime(max_date_row['max_date'])
            # Filter df to only keep dates >= max_date
            df = df[df['Date'] >= max_date]
            
        if df.empty:
            cur.close()
            return
            
        query = """
        INSERT INTO historical_ohlcv (symbol, timeframe, date, open, high, low, close, volume)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol, timeframe, date) DO UPDATE SET
        open=EXCLUDED.open, high=EXCLUDED.high, low=EXCLUDED.low, close=EXCLUDED.close, volume=EXCLUDED.volume
        """
        
        argslist = []
        for _, row in df.iterrows():
            date_str = str(row['Date']).split(' ')[0] if pd.notnull(row['Date']) else None
            if not date_str:
                continue
                
            args = (
                clean_sym,
                timeframe,
                date_str,
                float(row['Open']) if pd.notnull(row['Open']) else 0.0,
                float(row['High']) if pd.notnull(row['High']) else 0.0,
                float(row['Low']) if pd.notnull(row['Low']) else 0.0,
                float(row['Close']) if pd.notnull(row['Close']) else 0.0,
                int(row['Volume']) if pd.notnull(row['Volume']) else 0
            )
            argslist.append(args)
            
        database.execute_values(cur, query, argslist, page_size=200)
        conn.commit()
        cur.close()
        invalidate_bulk_mem_cache()
            
    except Exception as e:
        print(f"Error saving DB cache for {clean_sym}: {e}")
    finally:
        if conn:
            conn.close()

def save_to_cache_bulk(data_dict: dict, timeframe: str = "1d"):
    """Saves multiple symbol DataFrames in a single DB connection."""
    if not data_dict:
        return
    timeframe = _normalize_tf(timeframe)
    conn = None
    try:
        conn = database.get_connection()
        cur = conn.cursor()
        
        query = """
        INSERT INTO historical_ohlcv (symbol, timeframe, date, open, high, low, close, volume)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol, timeframe, date) DO UPDATE SET
        open=EXCLUDED.open, high=EXCLUDED.high, low=EXCLUDED.low, close=EXCLUDED.close, volume=EXCLUDED.volume
        """
        
        all_args = []
        for symbol, df in data_dict.items():
            if df is None or df.empty:
                continue
            clean_sym = symbol.strip().upper().replace(".NS", "")
            for _, row in df.iterrows():
                date_str = str(row['Date']).split(' ')[0] if pd.notnull(row['Date']) else None
                if not date_str:
                    continue
                all_args.append((
                    clean_sym,
                    timeframe,
                    date_str,
                    float(row['Open']) if pd.notnull(row['Open']) else 0.0,
                    float(row['High']) if pd.notnull(row['High']) else 0.0,
                    float(row['Low']) if pd.notnull(row['Low']) else 0.0,
                    float(row['Close']) if pd.notnull(row['Close']) else 0.0,
                    int(row['Volume']) if pd.notnull(row['Volume']) else 0
                ))
                
        if all_args:
            database.execute_values(cur, query, all_args, page_size=500)
            conn.commit()
            invalidate_bulk_mem_cache()
        cur.close()
    except Exception as e:
        print(f"Error in save_to_cache_bulk: {e}")
    finally:
        if conn:
            conn.close()

