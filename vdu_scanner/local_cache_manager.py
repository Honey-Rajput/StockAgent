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
_BULK_MEM_TTL = 600.0
_RECENT_SYNC_LOCK = threading.Lock()
_LAST_RECENT_SYNC_TS: float = 0.0
_RECENT_SYNC_TTL = 600.0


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
            if timeframe == "1d":
                try:
                    from github_cache import load_ohlcv_snapshot_from_github
                    snap = load_ohlcv_snapshot_from_github(symbols=[clean_sym])
                    if clean_sym in snap:
                        return snap[clean_sym]
                except Exception:
                    pass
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
        missing_syms = [s for s in clean_syms if s not in result_dict]
        should_hydrate_gh = (
            len(result_dict) < min(100, max(1, len(clean_syms) // 2))
            or len(missing_syms) > max(10, len(clean_syms) // 10)
        )
        if timeframe == "1d" and min_latest_date is None and should_hydrate_gh:
            try:
                from github_cache import load_ohlcv_snapshot_from_github
                gh_map = load_ohlcv_snapshot_from_github(symbols=missing_syms)
                for sym, gh_df in gh_map.items():
                    if sym not in result_dict:
                        result_dict[sym] = gh_df
            except Exception as _gh_err:
                print(f"GitHub OHLCV fallback error (non-fatal): {_gh_err}")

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
            max_date = pd.to_datetime(max_date_row['max_date']) - pd.Timedelta(days=14)
            # Keep a 14-day overlap window so skipped trading days before max_date are repaired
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


def _merge_recent_bars(old_df: pd.DataFrame | None, fresh_df: pd.DataFrame) -> pd.DataFrame:
    """Merge recent fresh OHLCV rows onto existing DataFrame, overwriting stale/intraday dates."""
    if old_df is None or old_df.empty:
        return fresh_df.sort_values("Date").reset_index(drop=True)
    left = old_df.copy()
    right = fresh_df.copy()
    left["Date"] = pd.to_datetime(left["Date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    right["Date"] = pd.to_datetime(right["Date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    merged = pd.concat([left, right], ignore_index=True)
    merged = merged.dropna(subset=["Date", "Close"]).drop_duplicates(subset=["Date"], keep="last")
    return merged.sort_values("Date").reset_index(drop=True)


def is_bulk_cache_stale(bulk_data: dict, probe_symbol: str = "RELIANCE") -> bool:
    """
    Quickly check (<0.5s) whether the DB cache is missing a recent trading day
    (e.g. yesterday skipped) or holds a stale intraday close for today.
    Returns False cleanly if Yahoo Finance is unreachable.
    """
    if not bulk_data or probe_symbol not in bulk_data:
        return True
    try:
        import yfinance as yf
        from data_fetcher import _flatten_yf_dataframe

        live_raw = yf.download(f"{probe_symbol}.NS", period="5d", interval="1d", progress=False, timeout=8)
        live_df = _flatten_yf_dataframe(live_raw)
        if live_df is None or len(live_df) < 2:
            return False

        cached_df = bulk_data[probe_symbol].copy()
        cached_df["Date"] = pd.to_datetime(cached_df["Date"], errors="coerce").dt.tz_localize(None).dt.normalize()
        cached_df = cached_df.dropna(subset=["Date", "Close"]).sort_values("Date")
        if len(cached_df) < 2:
            return True

        live_dates = live_df["Date"].dt.strftime("%Y-%m-%d").tolist()[-2:]
        cached_dates = cached_df["Date"].dt.strftime("%Y-%m-%d").tolist()[-2:]
        if cached_dates != live_dates:
            return True

        live_last_close = float(live_df["Close"].iloc[-1])
        cached_last_close = float(cached_df["Close"].iloc[-1])
        if live_last_close > 0 and abs(cached_last_close - live_last_close) / live_last_close > 0.0015:
            return True

        live_prev_close = float(live_df["Close"].iloc[-2])
        cached_prev_close = float(cached_df["Close"].iloc[-2])
        if live_prev_close > 0 and abs(cached_prev_close - live_prev_close) / live_prev_close > 0.0015:
            return True

        return False
    except Exception:
        return False


def sync_recent_ohlcv(
    symbols: list[str],
    bulk_data: dict | None = None,
    period: str = "10d",
    force: bool = False,
    persist_db: bool = True,
) -> dict:
    """
    Ensure `bulk_data` has accurate, gap-free recent daily candles (including yesterday & today).
    Checks a single probe stock first; only runs batched 10d yfinance downloads when stale or forced.
    Persists repaired bars to Neon DB in a background thread so UI stays responsive.
    """
    global _LAST_RECENT_SYNC_TS
    if bulk_data is None:
        bulk_data = {}
    if not symbols:
        return bulk_data

    now = time.time()
    if not force:
        with _RECENT_SYNC_LOCK:
            if (now - _LAST_RECENT_SYNC_TS) < _RECENT_SYNC_TTL:
                return bulk_data
        if not is_bulk_cache_stale(bulk_data):
            with _RECENT_SYNC_LOCK:
                _LAST_RECENT_SYNC_TS = time.time()
            return bulk_data

    clean_syms = [s.strip().upper().replace(".NS", "") for s in symbols if str(s).strip()]
    updated_bulk = dict(bulk_data)
    fresh_to_save: dict[str, pd.DataFrame] = {}

    try:
        import yfinance as yf
        from data_fetcher import _flatten_yf_dataframe

        chunk_size = 250
        for i in range(0, len(clean_syms), chunk_size):
            chunk = clean_syms[i:i + chunk_size]
            tickers = [f"{s}.NS" for s in chunk]
            try:
                raw = yf.download(tickers, period=period, interval="1d", progress=False, threads=True, timeout=20)
                if raw is None or raw.empty:
                    continue
                for s in chunk:
                    s_df = _flatten_yf_dataframe(raw, symbol_ns=f"{s}.NS")
                    if s_df is not None and not s_df.empty:
                        fresh_to_save[s] = s_df
                        updated_bulk[s] = _merge_recent_bars(updated_bulk.get(s), s_df)
            except Exception as chunk_err:
                print(f"sync_recent_ohlcv chunk error: {chunk_err}")
    except Exception as exc:
        print(f"sync_recent_ohlcv error: {exc}")

    if fresh_to_save:
        with _RECENT_SYNC_LOCK:
            _LAST_RECENT_SYNC_TS = time.time()
        # Refresh in-memory bulk cache entries so all tabs immediately see repaired bars
        with _BULK_MEM_LOCK:
            for k in list(_BULK_MEM_CACHE.keys()):
                _ts, cached_map = _BULK_MEM_CACHE[k]
                for s, merged_df in updated_bulk.items():
                    if s in fresh_to_save:
                        cached_map[s] = merged_df
        if persist_db:
            threading.Thread(
                target=save_to_cache_bulk,
                args=(fresh_to_save, "1d"),
                daemon=True,
                name="Sync_Recent_OHLCV_DB",
            ).start()

    return updated_bulk


