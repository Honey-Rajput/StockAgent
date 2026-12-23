# database.py
import os
import pandas as pd
import numpy as np
from dotenv import load_dotenv

# Resolve and load environment variables from current, parent, and grandparent directories
curr_dir = os.path.dirname(os.path.abspath(__file__))
for p in [curr_dir, os.path.dirname(curr_dir), os.path.dirname(os.path.dirname(curr_dir))]:
    env_candidate = os.path.join(p, ".env")
    if os.path.exists(env_candidate):
        load_dotenv(dotenv_path=env_candidate)

def get_database_url():
    url = (
        os.getenv("Database_URL")
        or os.getenv("DATABASE_URL")
        or os.getenv("DATA_URL")
        or os.getenv("Database_Url")
    )
    if not url:
        try:
            import streamlit as st
            if hasattr(st, "secrets"):
                url = (
                    st.secrets.get("Database_URL")
                    or st.secrets.get("DATABASE_URL")
                    or st.secrets.get("DATA_URL")
                    or st.secrets.get("Database_Url")
                )
        except Exception:
            pass
    return url

DATABASE_URL = get_database_url()

import sqlite3
import threading
import time
from typing import Final

def safe_date_str(val):
    if val is None:
        return None
    if pd.isna(val):
        return None
    if hasattr(val, 'strftime'):
        try:
            return val.strftime("%Y-%m-%d")
        except Exception:
            return None
    s = str(val)
    if s.lower() in ('nat', 'none', 'nan', ''):
        return None
    return s

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scanner_data.db")
_conn = None
_conn_lock = threading.Lock()

_pg_pool = None
_pg_pool_lock = threading.Lock()
_pg_cooldown_until = 0.0

class PostgresCursorWrapper:
    def __init__(self, cur):
        self._cur = cur

    def __getattr__(self, name):
        return getattr(self._cur, name)

    def execute(self, query, params=None):
        pg_query = query.replace('?', '%s')
        if params is not None:
            return self._cur.execute(pg_query, params)
        return self._cur.execute(pg_query)

    def executemany(self, query, params_list):
        pg_query = query.replace('?', '%s')
        import psycopg2.extras
        return psycopg2.extras.execute_batch(self._cur, pg_query, params_list, page_size=500)

    def executescript(self, script):
        return self._cur.execute(script)

class PostgresConnectionWrapper:
    def __init__(self, conn, pool=None):
        self._conn = conn
        self._pool = pool

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def cursor(self, *args, **kwargs):
        return PostgresCursorWrapper(self._conn.cursor(*args, **kwargs))

    def commit(self):
        try:
            self._conn.commit()
        except Exception:
            pass

    def rollback(self):
        try:
            self._conn.rollback()
        except Exception:
            pass

    def close(self):
        if self._pool and self._conn:
            try:
                self._pool.putconn(self._conn)
            except Exception:
                pass
            self._conn = None
        elif self._conn:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

def get_postgres_pool():
    global _pg_pool
    if _pg_pool is None:
        with _pg_pool_lock:
            if _pg_pool is None:
                db_url = get_database_url()
                if not db_url:
                    return None
                from psycopg2.pool import ThreadedConnectionPool
                from psycopg2.extras import DictCursor
                clean_url = db_url.replace("&channel_binding=require", "").replace("channel_binding=require&", "")
                _pg_pool = ThreadedConnectionPool(2, 30, clean_url, cursor_factory=DictCursor)
    return _pg_pool

class PooledConnection:
    def __init__(self, conn):
        self._conn = conn
        
    def __getattr__(self, name):
        return getattr(self._conn, name)

    def cursor(self, *args, **kwargs):
        return self._conn.cursor(*args, **kwargs)
        
    def commit(self):
        self._conn.commit()
        
    def rollback(self):
        self._conn.rollback()

    def close(self):
        # We use a single shared connection for SQLite in this app for simplicity
        pass
            
    def __enter__(self):
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

_active_backend = "sqlite"

def get_primary_db() -> str:
    mode = os.getenv("PRIMARY_DB")
    if not mode:
        try:
            import streamlit as st
            if hasattr(st, "secrets"):
                mode = st.secrets.get("PRIMARY_DB")
        except Exception:
            pass
    mode = str(mode or "sqlite").strip().lower()
    if mode in ("postgres", "postgresql", "pg", "neon"):
        return "postgres"
    return "sqlite"

def _get_sqlite_connection():
    global _conn
    if _conn is None:
        with _conn_lock:
            if _conn is None:
                conn = sqlite3.connect(DB_PATH, check_same_thread=False)
                conn.row_factory = sqlite3.Row
                # enable WAL mode for better concurrency
                conn.execute('pragma journal_mode=wal')
                _conn = conn
    return PooledConnection(_conn)

def _get_postgres_connection():
    global _pg_cooldown_until
    db_url = get_database_url()
    if db_url and (db_url.startswith("postgresql://") or db_url.startswith("postgres://")) and time.time() >= _pg_cooldown_until:
        try:
            pool = get_postgres_pool()
            if pool:
                conn = pool.getconn()
                conn.autocommit = True
                return PostgresConnectionWrapper(conn, pool)
        except Exception as e:
            err_msg = str(e).lower()
            if "quota" in err_msg:
                _pg_cooldown_until = time.time() + 1800.0
                print(f"PostgreSQL quota exceeded ({e}). Switching to SQLite/GitHub cache (30m cooldown).")
            else:
                print(f"PostgreSQL connection error: {e}. Retrying pool in 0.3s...")
                time.sleep(0.3)
                try:
                    pool = get_postgres_pool()
                    if pool:
                        conn = pool.getconn()
                        conn.autocommit = True
                        return PostgresConnectionWrapper(conn, pool)
                except Exception as e2:
                    _pg_cooldown_until = time.time() + 300.0
                    print(f"PostgreSQL connection error after retry: {e2}. Falling back to SQLite (5m cooldown).")
    return None

def is_postgres_active() -> bool:
    return _active_backend == "postgres"

def get_connection():
    global _active_backend
    if get_primary_db() == "postgres":
        pg_conn = _get_postgres_connection()
        if pg_conn is not None:
            _active_backend = "postgres"
            return pg_conn
        _active_backend = "sqlite"
        return _get_sqlite_connection()

    # Default: local SQLite is primary, Neon PostgreSQL is secondary fallback
    try:
        conn = _get_sqlite_connection()
        _active_backend = "sqlite"
        return conn
    except Exception as e:
        print(f"SQLite connection error: {e}. Falling back to PostgreSQL.")
        pg_conn = _get_postgres_connection()
        if pg_conn is not None:
            _active_backend = "postgres"
            return pg_conn
        raise


# --- Table-name whitelist & validation (SQL injection prevention) ---
ALLOWED_TABLES: Final[set[str]] = {
    # Core scan result tables
    "scanned_breakouts", "scanned_trend_setups", "scanned_vcs",
    "scanned_monthly_momentum", "scanned_stage2", "scanned_wt_cross",
    "scanned_vpa", "scanned_volume_profile", "scanned_support_rsi",
    "scanned_weekly_momentum", "scanned_gapups",
    # Squeeze / stage / vcp tables
    "scanned_squeezes", "scanned_vpa_squeeze",
    "scanned_vpa_squeeze_weekly", "scanned_vpa_squeeze_monthly",
    "scanned_flat_base", "scanned_stage_analysis",
    "scanned_zanger", "scanned_vcp_minervini",
    # Near-EMA / SMA tables
    "scanned_near_200ema", "scanned_near_30sma",
    "scanned_near_200ema_weekly", "scanned_near_30sma_weekly",
    "scanned_near_200ema_monthly", "scanned_near_30sma_monthly",
    "scanned_near_50ema", "scanned_near_50ema_weekly", "scanned_near_50ema_monthly",
    "scanned_near_20ema", "scanned_near_20ema_weekly", "scanned_near_20ema_monthly",
    "scanned_20ema_weekly", "scanned_20ema_monthly",
    "scanned_50ema_weekly", "scanned_50ema_monthly",
    "scanned_200ema_weekly", "scanned_200ema_monthly",
    "scanned_30sma_weekly", "scanned_30sma_monthly",
    "scanned_ema_support",
    # VPA / squeeze tables
    "vpa_trend_data", "vpa_squeeze_data",
    # HH/HL Uptrend tables
    "scanned_hh_hl", "scanned_hh_hl_weekly",
    # System and log tables
    "scan_logs", "historical_ohlcv", "ohlcv_daily", "ai_chart_patterns",
    "scanned_rsi_wt_combo",
    # Other tables
    "ohlcv_data", "stock_meta", "symbol_universe",
    "scan_history", "all_scans", "top_signals",
    "minervini_stock_data", "ema_support_data",
    "stock_company_names", "sector_map",
}


def validate_table(table: str) -> str:
    """Return the table name if it is in ALLOWED_TABLES; raise ValueError otherwise.

    Call this before interpolating any table name into an f-string SQL query
    where the name comes from a function parameter or any non-literal source.
    """
    clean = str(table).strip().lower()
    if clean in ALLOWED_TABLES:
        return clean
    raise ValueError(
        f"Table name '{table}' not in ALLOWED_TABLES — rejected to prevent SQL injection."
    )


def execute_values(cur, query, argslist, page_size=100):
    cur.executemany(query, argslist)


def get_today_quotes(symbols: list, date_str: str) -> dict:
    """
    Fetches today's OHLCV for a list of symbols from the historical_ohlcv table
    in a single batch query.  Returns:
        { "SYMBOL": {"open": x, "high": x, "low": x, "close": x, "volume": x} }
    Missing symbols are simply absent from the result dict.
    """
    if not symbols:
        return {}
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        # Use IN clause — split into chunks of 500 to avoid URI length limits
        result = {}
        chunk_size = 500
        clean_symbols = [s.strip().upper().replace(".NS", "") for s in symbols]
        for i in range(0, len(clean_symbols), chunk_size):
            chunk = clean_symbols[i:i + chunk_size]
            placeholders = ",".join(["?" for _ in chunk])
            cur.execute(
                f"SELECT symbol, open, high, low, close, volume FROM historical_ohlcv "
                f"WHERE timeframe='1d' AND date=? AND symbol IN ({placeholders})",
                [date_str] + chunk
            )
            for row in cur.fetchall():
                sym = row["symbol"]
                result[sym] = {
                    "open":   float(row["open"])   if row["open"]   is not None else 0.0,
                    "high":   float(row["high"])   if row["high"]   is not None else 0.0,
                    "low":    float(row["low"])    if row["low"]    is not None else 0.0,
                    "close":  float(row["close"])  if row["close"]  is not None else 0.0,
                    "volume": int(row["volume"])   if row["volume"] is not None else 0,
                }
        cur.close()
        return result
    except Exception as e:
        print(f"get_today_quotes error: {e}")
        return {}
    finally:
        if conn:
            conn.close()


def save_today_quotes(date_str: str, close_map: dict, open_map: dict,
                      high_map: dict, low_map: dict, volume_map: dict) -> None:
    """
    Persists today's Phase 1 live quote maps into historical_ohlcv so that
    the next scan on the same day can skip Yahoo Finance entirely.
    Uses INSERT OR REPLACE to handle re-runs gracefully.
    """
    if not close_map:
        return
    conn = None
    try:
        conn = get_connection()
        if not conn:
            return
        
        cursor = conn.cursor()
        
        upsert_query = """
            INSERT INTO historical_ohlcv (symbol, timeframe, date, open, high, low, close, volume)
            VALUES (?, '1d', ?, ?, ?, ?, ?, ?)
            ON CONFLICT (symbol, timeframe, date) 
            DO UPDATE SET 
                open = EXCLUDED.open,
                high = EXCLUDED.high,
                low = EXCLUDED.low,
                close = EXCLUDED.close,
                volume = EXCLUDED.volume
        """
        
        data_to_insert = []
        for sym, close_price in close_map.items():
            clean_sym = sym.strip().upper().replace(".NS", "")
            data_to_insert.append((
                clean_sym,
                date_str,
                open_map.get(sym, close_price),
                high_map.get(sym, close_price),
                low_map.get(sym, close_price),
                close_price,
                volume_map.get(sym, 0)
            ))
            
        cursor.executemany(upsert_query, data_to_insert)
        conn.commit() 
        cursor.close()
        print(f"save_today_quotes: saved {len(data_to_insert)} symbols for {date_str}")
    except Exception as e:
        print(f"save_today_quotes error: {e}")
    finally:
        if conn:
            conn.close()


_db_initialized = False
_init_db_lock = threading.Lock()
_scan_dates_cache_lock = threading.Lock()
_avail_dates_cache: tuple[float, list[str]] | None = None
_latest_dates_cache: tuple[float, dict[str, str]] | None = None


def invalidate_scan_date_caches() -> None:
    """Clears short-lived in-memory date caches after saving new scan data."""
    global _avail_dates_cache, _latest_dates_cache
    with _scan_dates_cache_lock:
        _avail_dates_cache = None
        _latest_dates_cache = None


def init_db(force: bool = False) -> bool:
    """
    Initializes the database schema by creating the ai_chart_patterns, 
    scanned_breakouts, scanned_squeezes, and scan_logs tables if not present.
    Runs once per process unless force=True.
    """
    global _db_initialized
    if _db_initialized and not force:
        return True
    with _init_db_lock:
        if _db_initialized and not force:
            return True
        return _run_init_db_schema()


def _run_init_db_schema() -> bool:
    global _db_initialized
    queries = [

        """
        CREATE TABLE IF NOT EXISTS scanned_near_30sma_weekly (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            day_change_pct DOUBLE PRECISION,
            volume BIGINT,
            sma30 DOUBLE PRECISION,
            dist_pct DOUBLE PRECISION,
            rsi DOUBLE PRECISION,
            cci DOUBLE PRECISION,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        
        CREATE TABLE IF NOT EXISTS scanned_near_30sma_monthly (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            day_change_pct DOUBLE PRECISION,
            volume BIGINT,
            sma30 DOUBLE PRECISION,
            dist_pct DOUBLE PRECISION,
            rsi DOUBLE PRECISION,
            cci DOUBLE PRECISION,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );

        CREATE TABLE IF NOT EXISTS scanned_near_30sma (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            day_change_pct DOUBLE PRECISION,
            volume BIGINT,
            sma30 DOUBLE PRECISION,
            dist_pct DOUBLE PRECISION,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );

        CREATE TABLE IF NOT EXISTS scanned_hh_hl (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            day_change_pct DOUBLE PRECISION,
            volume BIGINT,
            vol_ratio DOUBLE PRECISION,
            setup_tag VARCHAR(50),
            setup_desc VARCHAR(200),
            hh_count INTEGER,
            hl_count INTEGER,
            last_swing_high DOUBLE PRECISION,
            last_sh_date VARCHAR(20),
            last_sh_bars_ago INTEGER,
            last_swing_low DOUBLE PRECISION,
            last_sl_date VARCHAR(20),
            last_sl_bars_ago INTEGER,
            dist_to_sh_pct DOUBLE PRECISION,
            dist_to_sl_pct DOUBLE PRECISION,
            entry DOUBLE PRECISION,
            stop_loss DOUBLE PRECISION,
            target1 DOUBLE PRECISION,
            target2 DOUBLE PRECISION,
            risk_pct DOUBLE PRECISION,
            adx DOUBLE PRECISION,
            weekly_confirmed BOOLEAN DEFAULT FALSE,
            uptrend_days INTEGER DEFAULT 0,
            uptrend_bars INTEGER DEFAULT 0,
            uptrend_start_date VARCHAR(20),
            sma20 DOUBLE PRECISION,
            sma50 DOUBLE PRECISION,
            sma200 DOUBLE PRECISION,
            ma_alignment VARCHAR(100),
            rsi DOUBLE PRECISION,
            trend_score INTEGER,
            swing_highs_json TEXT,
            swing_lows_json TEXT,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );

        CREATE TABLE IF NOT EXISTS scanned_hh_hl_weekly (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            day_change_pct DOUBLE PRECISION,
            volume BIGINT,
            vol_ratio DOUBLE PRECISION,
            setup_tag VARCHAR(50),
            setup_desc VARCHAR(200),
            hh_count INTEGER,
            hl_count INTEGER,
            last_swing_high DOUBLE PRECISION,
            last_sh_date VARCHAR(20),
            last_sh_bars_ago INTEGER,
            last_swing_low DOUBLE PRECISION,
            last_sl_date VARCHAR(20),
            last_sl_bars_ago INTEGER,
            dist_to_sh_pct DOUBLE PRECISION,
            dist_to_sl_pct DOUBLE PRECISION,
            entry DOUBLE PRECISION,
            stop_loss DOUBLE PRECISION,
            target1 DOUBLE PRECISION,
            target2 DOUBLE PRECISION,
            risk_pct DOUBLE PRECISION,
            adx DOUBLE PRECISION,
            weekly_confirmed BOOLEAN DEFAULT FALSE,
            uptrend_days INTEGER DEFAULT 0,
            uptrend_bars INTEGER DEFAULT 0,
            uptrend_start_date VARCHAR(20),
            sma20 DOUBLE PRECISION,
            sma50 DOUBLE PRECISION,
            sma200 DOUBLE PRECISION,
            ma_alignment VARCHAR(100),
            rsi DOUBLE PRECISION,
            trend_score INTEGER,
            swing_highs_json TEXT,
            swing_lows_json TEXT,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        """,

        """
        CREATE TABLE IF NOT EXISTS historical_ohlcv (
            symbol VARCHAR(20) NOT NULL,
            timeframe VARCHAR(20) NOT NULL,
            date DATE NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume BIGINT,
            PRIMARY KEY (symbol, timeframe, date)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS ai_chart_patterns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            pattern_name VARCHAR(50) NOT NULL,
            confidence VARCHAR(20) NOT NULL,
            direction VARCHAR(20) NOT NULL,
            analysis_text TEXT NOT NULL,
            price_data_snapshot TEXT NOT NULL,
            analyzed_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, analyzed_date)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS scanned_breakouts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            day_change_pct DOUBLE PRECISION,
            today_volume BIGINT,
            dry_avg_vol DOUBLE PRECISION,
            volume_ratio DOUBLE PRECISION,
            dry_days_count INT,
            dry_spikes INT,
            market_cap_cr DOUBLE PRECISION,
            signal_strength DOUBLE PRECISION,
            above_50dma BOOLEAN,
            above_200dma BOOLEAN,
            dry_start_date DATE,
            dry_end_date DATE,
            scan_date DATE NOT NULL,
            buy_price DOUBLE PRECISION,
            exit_price DOUBLE PRECISION,
            target_price DOUBLE PRECISION,
            confidence VARCHAR(50),
            recommendation TEXT,
            setup_type VARCHAR(50),
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS scanned_squeezes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            range_5d DOUBLE PRECISION,
            range_prev DOUBLE PRECISION,
            vol_ratio DOUBLE PRECISION,
            squeeze_score DOUBLE PRECISION,
            market_cap_cr DOUBLE PRECISION,
            scan_date DATE NOT NULL,
            buy_price DOUBLE PRECISION,
            exit_price DOUBLE PRECISION,
            target_price DOUBLE PRECISION,
            confidence VARCHAR(50),
            recommendation TEXT,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS scanned_gapups (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            prev_close DOUBLE PRECISION,
            open_price DOUBLE PRECISION,
            cmp DOUBLE PRECISION,
            gap_pct DOUBLE PRECISION,
            volume BIGINT,
            day_change_pct DOUBLE PRECISION,
            scan_date DATE NOT NULL,
            buy_price DOUBLE PRECISION,
            exit_price DOUBLE PRECISION,
            target_price DOUBLE PRECISION,
            confidence VARCHAR(50),
            recommendation TEXT,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS scanned_trend_setups (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            day_change_pct DOUBLE PRECISION,
            setup_type VARCHAR(50) NOT NULL,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            run_up_200 DOUBLE PRECISION,
            run_up_52w DOUBLE PRECISION,
            is_early BOOLEAN,
            dist_20sma_pct DOUBLE PRECISION,
            dist_50sma_pct DOUBLE PRECISION,
            dist_65sma_pct DOUBLE PRECISION,
            dist_200sma_pct DOUBLE PRECISION,
            buy_price DOUBLE PRECISION,
            exit_price DOUBLE PRECISION,
            target_price DOUBLE PRECISION,
            confidence VARCHAR(50),
            recommendation TEXT,
            passes_daily BOOLEAN,
            passes_weekly BOOLEAN,
            passes_monthly BOOLEAN,
            near_breakout BOOLEAN,
            UNIQUE(symbol, setup_type, scan_date)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS scanned_breadth_clusters (
            scan_date VARCHAR(20) PRIMARY KEY,
            as_of VARCHAR(50),
            clusters_json TEXT,
            all_leaders_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS scanned_wt_cross (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            day_change_pct DOUBLE PRECISION,
            wt_value DOUBLE PRECISION,
            scan_date DATE NOT NULL,
            volume BIGINT,
            buy_price DOUBLE PRECISION,
            exit_price DOUBLE PRECISION,
            target_price DOUBLE PRECISION,
            confidence VARCHAR(50),
            recommendation TEXT,
            wt2_value DOUBLE PRECISION,
            buy_signal BOOLEAN,
            wt_diff DOUBLE PRECISION,
            above_20sma BOOLEAN,
            above_50sma BOOLEAN,
            above_200sma BOOLEAN,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS scan_logs (
            scan_date DATE PRIMARY KEY,
            total_scanned INT NOT NULL,
            breakouts_found INT NOT NULL,
            squeezes_found INT NOT NULL,
            completed_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS scanned_monthly_momentum (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            day_change_pct DOUBLE PRECISION,
            ema8 DOUBLE PRECISION,
            ema12 DOUBLE PRECISION,
            ema20 DOUBLE PRECISION,
            roc6 DOUBLE PRECISION,
            rsi_monthly DOUBLE PRECISION,
            volume BIGINT,
            vol_sma12 DOUBLE PRECISION,
            market_cap_cr DOUBLE PRECISION,
            momentum_score DOUBLE PRECISION,
            buy_price DOUBLE PRECISION,
            exit_price DOUBLE PRECISION,
            target_price DOUBLE PRECISION,
            confidence VARCHAR(50),
            recommendation TEXT,
            return_1m DOUBLE PRECISION,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS scanned_weekly_momentum (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            weekly_chg_pct DOUBLE PRECISION,
            prev_close DOUBLE PRECISION,
            curr_open DOUBLE PRECISION,
            close_sma20 DOUBLE PRECISION,
            rsi_weekly DOUBLE PRECISION,
            cci_weekly DOUBLE PRECISION,
            volume BIGINT,
            vol_sma20 DOUBLE PRECISION,
            vol_ratio DOUBLE PRECISION,
            market_cap_cr DOUBLE PRECISION,
            weekly_score DOUBLE PRECISION,
            buy_price DOUBLE PRECISION,
            exit_price DOUBLE PRECISION,
            target_price DOUBLE PRECISION,
            confidence VARCHAR(50),
            recommendation TEXT,
            return_1m DOUBLE PRECISION,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS scanned_vcs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            day_change_pct DOUBLE PRECISION,
            vcs_score DOUBLE PRECISION,
            volume BIGINT,
            buy_price DOUBLE PRECISION,
            exit_price DOUBLE PRECISION,
            target_price DOUBLE PRECISION,
            confidence VARCHAR(50),
            recommendation TEXT,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS scanned_vpa (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            day_change_pct DOUBLE PRECISION,
            volume BIGINT,
            vpa_score INT,
            daily_major INT,
            daily_mid INT,
            daily_minor INT,
            weekly_major INT,
            weekly_mid INT,
            weekly_minor INT,
            monthly_major INT,
            monthly_mid INT,
            monthly_minor INT,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS scanned_stage2 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            buy_price DOUBLE PRECISION,
            exit_price DOUBLE PRECISION,
            target_price DOUBLE PRECISION,
            confidence VARCHAR(50),
            score DOUBLE PRECISION,
            recommendation TEXT,
            historical_high DOUBLE PRECISION,
            base_bottom DOUBLE PRECISION,
            sma7 DOUBLE PRECISION,
            extension DOUBLE PRECISION,
            rsi DOUBLE PRECISION,
            cci DOUBLE PRECISION,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS scanned_volume_profile (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            market_cap_cr DOUBLE PRECISION,
            daily_zone VARCHAR(50),
            daily_pos DOUBLE PRECISION,
            weekly_zone VARCHAR(50),
            weekly_pos DOUBLE PRECISION,
            monthly_zone VARCHAR(50),
            monthly_pos DOUBLE PRECISION,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS scanned_stage_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            stage INT,
            score INT,
            template_str VARCHAR(20),
            sret DOUBLE PRECISION,
            lo52 DOUBLE PRECISION,
            hi52 DOUBLE PRECISION,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS scanned_support_rsi (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            day_change_pct DOUBLE PRECISION,
            rsi DOUBLE PRECISION,
            cci DOUBLE PRECISION,
            support_price DOUBLE PRECISION,
            support_touches INT,
            distance_to_support_pct DOUBLE PRECISION,
            above_20sma BOOLEAN DEFAULT FALSE,
            above_50sma BOOLEAN DEFAULT FALSE,
            above_200sma BOOLEAN DEFAULT FALSE,
            volume BIGINT,
            score DOUBLE PRECISION,
            buy_price DOUBLE PRECISION,
            exit_price DOUBLE PRECISION,
            target_price DOUBLE PRECISION,
            confidence VARCHAR(50),
            recommendation TEXT,
            market_cap_cr DOUBLE PRECISION,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS scanned_rsi_wt_combo (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            day_change_pct DOUBLE PRECISION,
            rsi DOUBLE PRECISION,
            wt_value DOUBLE PRECISION,
            wt2_value DOUBLE PRECISION,
            wt_diff DOUBLE PRECISION,
            buy_signal BOOLEAN DEFAULT FALSE,
            support_price DOUBLE PRECISION,
            support_touches INT,
            distance_to_support_pct DOUBLE PRECISION,
            above_20sma BOOLEAN DEFAULT FALSE,
            above_50sma BOOLEAN DEFAULT FALSE,
            above_200sma BOOLEAN DEFAULT FALSE,
            volume BIGINT,
            score DOUBLE PRECISION,
            confidence VARCHAR(50),
            buy_price DOUBLE PRECISION,
            exit_price DOUBLE PRECISION,
            target_price DOUBLE PRECISION,
            recommendation TEXT,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        """
    ]
    

    # Inject Dan Zanger Table
    queries.append(
        """
        CREATE TABLE IF NOT EXISTS scanned_zanger (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            sector VARCHAR(255),
            cmp DOUBLE PRECISION,
            setup_type VARCHAR(50),
            prior_run_pct DOUBLE PRECISION,
            base_depth_pct DOUBLE PRECISION,
            breakout_volume_ratio DOUBLE PRECISION,
            suggested_stop DOUBLE PRECISION,
            risk_pct DOUBLE PRECISION,
            scan_date DATE NOT NULL,
            target_price DOUBLE PRECISION,
            rank INT,
            score DOUBLE PRECISION,
            risk_score DOUBLE PRECISION,
            volume_score DOUBLE PRECISION,
            timeframe VARCHAR(20),
            confidence_level VARCHAR(50),
            breakout_status VARCHAR(50),
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date, timeframe)
        );
        """
    )
    
    # Inject BB Squeeze Table
    queries.append(
        """
        CREATE TABLE IF NOT EXISTS scanned_ema_support (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            day_change_pct DOUBLE PRECISION,
            setup VARCHAR(50),
            dist_9ema DOUBLE PRECISION,
            dist_21ema DOUBLE PRECISION,
            crossover BOOLEAN,
            score DOUBLE PRECISION,
            buy_price DOUBLE PRECISION,
            exit_price DOUBLE PRECISION,
            target_price DOUBLE PRECISION,
            confidence VARCHAR(50),
            recommendation TEXT,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        """
    )

    # Inject VCP+Minervini Table
    queries.append(
        """
        CREATE TABLE IF NOT EXISTS scanned_vcp_minervini (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            sector VARCHAR(200),
            close DOUBLE PRECISION,
            pressure VARCHAR(20),
            risk_50d VARCHAR(20),
            trend_tpr VARCHAR(20),
            rs_rating DOUBLE PRECISION,
            vcp_status VARCHAR(20),
            vcp_range_pct DOUBLE PRECISION,
            entry_signal VARCHAR(30),
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        """
    )

    # Inject VPA Squeeze Table
    queries.append(
        """
        CREATE TABLE IF NOT EXISTS scanned_vpa_squeeze (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(255),
            cmp DOUBLE PRECISION,
            day_change_pct DOUBLE PRECISION,
            volume BIGINT,
            sma10 DOUBLE PRECISION,
            sma21 DOUBLE PRECISION,
            sma50 DOUBLE PRECISION,
            sma200 DOUBLE PRECISION,
            ma_gap_pct DOUBLE PRECISION,
            dist_to_200_pct DOUBLE PRECISION,
            compression_score DOUBLE PRECISION,
            buy_price DOUBLE PRECISION,
            exit_price DOUBLE PRECISION,
            target_price DOUBLE PRECISION,
            scan_date DATE NOT NULL,
            rsi DOUBLE PRECISION,
            cci DOUBLE PRECISION,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );
        CREATE TABLE IF NOT EXISTS scanned_vpa_squeeze_weekly (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            cmp REAL(10, 2) NOT NULL,
            day_change_pct REAL(10, 2),
            volume BIGINT,
            ma_gap_pct REAL(10, 2),
            scan_date DATE NOT NULL,
            rsi DOUBLE PRECISION,
            cci DOUBLE PRECISION,
            UNIQUE(symbol, scan_date)
        );
        CREATE TABLE IF NOT EXISTS scanned_vpa_squeeze_monthly (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            cmp REAL(10, 2) NOT NULL,
            day_change_pct REAL(10, 2),
            volume BIGINT,
            ma_gap_pct REAL(10, 2),
            scan_date DATE NOT NULL,
            rsi DOUBLE PRECISION,
            cci DOUBLE PRECISION,
            UNIQUE(symbol, scan_date)
        );
        CREATE TABLE IF NOT EXISTS scanned_flat_base (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol VARCHAR(20) NOT NULL,
            company_name VARCHAR(200),
            cmp DOUBLE PRECISION,
            day_change_pct DOUBLE PRECISION,
            volume BIGINT,
            sma10 DOUBLE PRECISION,
            sma21 DOUBLE PRECISION,
            sma50 DOUBLE PRECISION,
            sma200 DOUBLE PRECISION,
            ma_gap_pct DOUBLE PRECISION,
            base_range_pct DOUBLE PRECISION,
            dist_to_200_pct DOUBLE PRECISION,
            rsi DOUBLE PRECISION,
            cci DOUBLE PRECISION,
            buy_price DOUBLE PRECISION,
            exit_price DOUBLE PRECISION,
            target_price DOUBLE PRECISION,
            scan_date DATE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, scan_date)
        );


        """
    )
    
    # Inject OHLCV Daily Table
    queries.append(
        """
        CREATE TABLE IF NOT EXISTS ohlcv_daily (
            symbol VARCHAR(20) NOT NULL,
            date DATE NOT NULL,
            open DOUBLE PRECISION,
            high DOUBLE PRECISION,
            low DOUBLE PRECISION,
            close DOUBLE PRECISION,
            volume BIGINT,
            PRIMARY KEY (symbol, date)
        );
        """
    )
    queries.append("CREATE INDEX IF NOT EXISTS idx_ohlcv_daily_symbol_date ON ohlcv_daily (symbol, date DESC);")
    
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        is_pg = isinstance(conn, PostgresConnectionWrapper)
        if is_pg:
            # Fast sentinel check: if the newest tables/columns already exist, skip 100+ DDL round-trips
            try:
                cur.execute("""
                    SELECT COUNT(*) FROM information_schema.columns
                    WHERE table_schema = 'public' AND (
                        (table_name = 'scanned_hh_hl' AND column_name = 'uptrend_start_date') OR
                        (table_name = 'scanned_hh_hl_weekly' AND column_name = 'uptrend_start_date') OR
                        (table_name = 'scanned_near_30sma_monthly' AND column_name = 'cci') OR
                        (table_name = 'scanned_zanger' AND column_name = 'breakout_status') OR
                        (table_name = 'scanned_vcp_minervini' AND column_name = 'symbol') OR
                        (table_name = 'scanned_flat_base' AND column_name = 'symbol') OR
                        (table_name = 'ohlcv_daily' AND column_name = 'symbol')
                    );
                """)
                row = cur.fetchone()
                cnt = int(row[0] if isinstance(row, (list, tuple)) else list(row.values())[0]) if row else 0
                if cnt >= 7:
                    cur.close()
                    _db_initialized = True
                    print("Database schema verified (fast path).")
                    return True
            except Exception:
                try:
                    conn.rollback()
                except Exception:
                    pass
                cur = conn.cursor()

            # Run all CREATE TABLE IF NOT EXISTS statements in a single batched script
            all_pg = "\n".join(
                q.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")
                 .replace("PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")
                for q in queries
            )
            try:
                cur.executescript(all_pg)
            except Exception:
                try:
                    conn.rollback()
                except Exception:
                    pass
                cur = conn.cursor()
                for q in queries:
                    pg_q = q.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY").replace("PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")
                    try:
                        cur.executescript(pg_q)
                    except Exception:
                        pass
        else:
            for q in queries:
                cur.executescript(q)
            
        conn.commit() # Save tables before attempting migrations
            
        # Column migration helper
        def add_col(table, col, col_type):
            # Sanitize column name: only alphanumeric + underscore, must start with letter
            import re
            if not re.match(r'^[a-zA-Z][a-zA-Z0-9_]*$', str(col)):
                raise ValueError(f"Invalid column name: {col!r}")
            # Validate column type against known SQLite/PostgreSQL types
            col_type_upper = str(col_type).upper().strip()
            valid_pattern = r'^(TEXT|INTEGER(\s+DEFAULT\s+\d+)?|INT(\s+DEFAULT\s+\d+)?|BIGINT|REAL|BLOB|NUMERIC|VARCHAR(\(\d+\))?|DATETIME|BOOLEAN(\s+DEFAULT\s+(FALSE|TRUE|0|1))?|FLOAT|DOUBLE(\s+PRECISION)?)$'
            if not re.match(valid_pattern, col_type_upper):
                raise ValueError(f"Invalid column type: {col_type!r}")
            try:
                if is_pg:
                    cur.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {col} {col_type_upper};")
                else:
                    existing = [r[1] for r in cur.execute(f"PRAGMA table_info({table})").fetchall()]
                    if col not in existing:
                        sqlite_type = col_type_upper.replace("DEFAULT FALSE", "DEFAULT 0").replace("DEFAULT TRUE", "DEFAULT 1")
                        cur.execute(f"ALTER TABLE {table} ADD COLUMN {col} {sqlite_type}")
            except Exception:
                pass  # column already exists or table doesn't exist yet – safe to ignore

        add_col("scanned_breakouts", "buy_price", "DOUBLE PRECISION")
        add_col("scanned_breakouts", "exit_price", "DOUBLE PRECISION")
        add_col("scanned_breakouts", "target_price", "DOUBLE PRECISION")
        add_col("scanned_breakouts", "confidence", "VARCHAR(50)")
        add_col("scanned_breakouts", "recommendation", "TEXT")
        add_col("scanned_breakouts", "setup_type", "VARCHAR(50)")
        add_col("scanned_breakouts", "above_200dma", "BOOLEAN DEFAULT FALSE")

        add_col("scanned_vpa_squeeze", "rsi", "DOUBLE PRECISION")
        add_col("scanned_vpa_squeeze", "cci", "DOUBLE PRECISION")
        add_col("scanned_vpa_squeeze_weekly", "rsi", "DOUBLE PRECISION")
        add_col("scanned_vpa_squeeze_weekly", "cci", "DOUBLE PRECISION")
        add_col("scanned_vpa_squeeze_monthly", "rsi", "DOUBLE PRECISION")
        add_col("scanned_vpa_squeeze_monthly", "cci", "DOUBLE PRECISION")

        add_col("scanned_squeezes", "buy_price", "DOUBLE PRECISION")
        add_col("scanned_squeezes", "exit_price", "DOUBLE PRECISION")
        add_col("scanned_squeezes", "target_price", "DOUBLE PRECISION")
        add_col("scanned_squeezes", "confidence", "VARCHAR(50)")
        add_col("scanned_squeezes", "recommendation", "TEXT")

        add_col("scanned_gapups", "buy_price", "DOUBLE PRECISION")
        add_col("scanned_gapups", "exit_price", "DOUBLE PRECISION")
        add_col("scanned_gapups", "target_price", "DOUBLE PRECISION")
        add_col("scanned_gapups", "confidence", "VARCHAR(50)")
        add_col("scanned_gapups", "recommendation", "TEXT")

        add_col("scanned_trend_setups", "buy_price", "DOUBLE PRECISION")
        add_col("scanned_trend_setups", "exit_price", "DOUBLE PRECISION")
        add_col("scanned_trend_setups", "target_price", "DOUBLE PRECISION")
        add_col("scanned_trend_setups", "confidence", "VARCHAR(50)")
        add_col("scanned_trend_setups", "recommendation", "TEXT")
        add_col("scanned_trend_setups", "run_up_200", "DOUBLE PRECISION")
        add_col("scanned_trend_setups", "run_up_52w", "DOUBLE PRECISION")
        add_col("scanned_trend_setups", "is_early", "BOOLEAN")
        add_col("scanned_trend_setups", "dist_20sma_pct", "DOUBLE PRECISION")
        add_col("scanned_trend_setups", "dist_50sma_pct", "DOUBLE PRECISION")
        add_col("scanned_trend_setups", "dist_65sma_pct", "DOUBLE PRECISION")
        add_col("scanned_trend_setups", "dist_200sma_pct", "DOUBLE PRECISION")
        add_col("scanned_trend_setups", "passes_daily", "BOOLEAN")
        add_col("scanned_trend_setups", "passes_weekly", "BOOLEAN")
        add_col("scanned_trend_setups", "passes_monthly", "BOOLEAN")
        add_col("scanned_trend_setups", "near_breakout", "BOOLEAN")
        add_col("scanned_trend_setups", "rsi", "DOUBLE PRECISION")
        add_col("scanned_trend_setups", "cci", "DOUBLE PRECISION")

        add_col("scanned_wt_cross", "buy_price", "DOUBLE PRECISION")
        add_col("scanned_wt_cross", "exit_price", "DOUBLE PRECISION")
        add_col("scanned_wt_cross", "target_price", "DOUBLE PRECISION")
        add_col("scanned_wt_cross", "confidence", "VARCHAR(50)")
        add_col("scanned_wt_cross", "recommendation", "TEXT")
        add_col("scanned_wt_cross", "wt2_value", "DOUBLE PRECISION")
        add_col("scanned_wt_cross", "buy_signal", "BOOLEAN DEFAULT FALSE")
        add_col("scanned_wt_cross", "wt_diff", "DOUBLE PRECISION")
        add_col("scanned_wt_cross", "above_20sma", "BOOLEAN DEFAULT FALSE")
        add_col("scanned_wt_cross", "above_50sma", "BOOLEAN DEFAULT FALSE")
        add_col("scanned_wt_cross", "above_200sma", "BOOLEAN DEFAULT FALSE")
        add_col("scanned_wt_cross", "volume", "BIGINT")
        add_col("scanned_wt_cross", "bullish_divergence", "BOOLEAN DEFAULT FALSE")

        add_col("scanned_monthly_momentum", "buy_price", "DOUBLE PRECISION")
        add_col("scanned_monthly_momentum", "exit_price", "DOUBLE PRECISION")
        add_col("scanned_monthly_momentum", "target_price", "DOUBLE PRECISION")
        add_col("scanned_monthly_momentum", "confidence", "VARCHAR(50)")
        add_col("scanned_monthly_momentum", "recommendation", "TEXT")
        add_col("scanned_monthly_momentum", "return_1m", "DOUBLE PRECISION")

        add_col("scanned_weekly_momentum", "buy_price", "DOUBLE PRECISION")
        add_col("scanned_weekly_momentum", "exit_price", "DOUBLE PRECISION")
        add_col("scanned_weekly_momentum", "target_price", "DOUBLE PRECISION")
        add_col("scanned_weekly_momentum", "confidence", "VARCHAR(50)")
        add_col("scanned_weekly_momentum", "recommendation", "TEXT")
        add_col("scanned_weekly_momentum", "return_1m", "DOUBLE PRECISION")

        add_col("scanned_vcs", "buy_price", "DOUBLE PRECISION")
        add_col("scanned_vcs", "exit_price", "DOUBLE PRECISION")
        add_col("scanned_vcs", "target_price", "DOUBLE PRECISION")
        add_col("scanned_vcs", "confidence", "VARCHAR(50)")
        add_col("scanned_vcs", "recommendation", "TEXT")

        add_col("scanned_vpa", "daily_rsi", "DOUBLE PRECISION")
        add_col("scanned_vpa", "daily_cci", "DOUBLE PRECISION")
        add_col("scanned_vpa", "weekly_rsi", "DOUBLE PRECISION")
        add_col("scanned_vpa", "weekly_cci", "DOUBLE PRECISION")
        add_col("scanned_vpa", "monthly_rsi", "DOUBLE PRECISION")
        add_col("scanned_vpa", "monthly_cci", "DOUBLE PRECISION")
        add_col("scanned_vpa", "daily_major_val", "DOUBLE PRECISION")
        add_col("scanned_vpa", "daily_mid_val", "DOUBLE PRECISION")
        add_col("scanned_vpa", "daily_minor_val", "DOUBLE PRECISION")
        add_col("scanned_vpa", "weekly_major_val", "DOUBLE PRECISION")
        add_col("scanned_vpa", "weekly_mid_val", "DOUBLE PRECISION")
        add_col("scanned_vpa", "weekly_minor_val", "DOUBLE PRECISION")
        add_col("scanned_vpa", "monthly_major_val", "DOUBLE PRECISION")
        add_col("scanned_vpa", "monthly_mid_val", "DOUBLE PRECISION")
        add_col("scanned_vpa", "monthly_minor_val", "DOUBLE PRECISION")

        add_col("scanned_volume_profile", "daily_poc", "DOUBLE PRECISION")
        add_col("scanned_volume_profile", "daily_val", "DOUBLE PRECISION")
        add_col("scanned_volume_profile", "daily_vah", "DOUBLE PRECISION")
        add_col("scanned_volume_profile", "weekly_poc", "DOUBLE PRECISION")
        add_col("scanned_volume_profile", "weekly_val", "DOUBLE PRECISION")
        add_col("scanned_volume_profile", "weekly_vah", "DOUBLE PRECISION")
        add_col("scanned_volume_profile", "monthly_poc", "DOUBLE PRECISION")
        add_col("scanned_volume_profile", "monthly_val", "DOUBLE PRECISION")
        add_col("scanned_volume_profile", "monthly_vah", "DOUBLE PRECISION")

        add_col("scanned_ema_support", "squeeze_score", "INTEGER")
        add_col("scanned_ema_support", "confidence", "VARCHAR(50)")
        add_col("scanned_ema_support", "score_breakdown", "TEXT")
        add_col("scanned_ema_support", "setup", "VARCHAR(100)")
        add_col("scanned_ema_support", "dist_9ema", "DOUBLE PRECISION")
        add_col("scanned_ema_support", "rsi", "DOUBLE PRECISION")
        add_col("scanned_ema_support", "cci", "DOUBLE PRECISION")
        add_col("scanned_near_30sma", "rsi", "DOUBLE PRECISION")
        add_col("scanned_near_30sma", "cci", "DOUBLE PRECISION")
        add_col("scanned_near_30sma_weekly", "rsi", "DOUBLE PRECISION")
        add_col("scanned_near_30sma_weekly", "cci", "DOUBLE PRECISION")
        add_col("scanned_near_30sma_monthly", "rsi", "DOUBLE PRECISION")
        add_col("scanned_near_30sma_monthly", "cci", "DOUBLE PRECISION")
        add_col("scanned_ema_support", "dist_21ema", "DOUBLE PRECISION")
        add_col("scanned_ema_support", "crossover", "BOOLEAN")
        add_col("scanned_ema_support", "score", "DOUBLE PRECISION")
        add_col("scanned_ema_support", "buy_price", "DOUBLE PRECISION")
        add_col("scanned_ema_support", "exit_price", "DOUBLE PRECISION")
        add_col("scanned_ema_support", "target_price", "DOUBLE PRECISION")
        add_col("scanned_ema_support", "recommendation", "TEXT")
        add_col("scanned_zanger", "rank", "INT")
        add_col("scanned_zanger", "score", "DOUBLE PRECISION")
        add_col("scanned_zanger", "risk_score", "DOUBLE PRECISION")
        add_col("scanned_zanger", "volume_score", "DOUBLE PRECISION")
        add_col("scanned_zanger", "timeframe", "VARCHAR(20)")
        add_col("scanned_zanger", "confidence_level", "VARCHAR(50)")
        add_col("scanned_zanger", "breakout_status", "VARCHAR(50)")

        for hh_tbl in ["scanned_hh_hl", "scanned_hh_hl_weekly"]:
            add_col(hh_tbl, "entry", "DOUBLE PRECISION")
            add_col(hh_tbl, "stop_loss", "DOUBLE PRECISION")
            add_col(hh_tbl, "target1", "DOUBLE PRECISION")
            add_col(hh_tbl, "target2", "DOUBLE PRECISION")
            add_col(hh_tbl, "risk_pct", "DOUBLE PRECISION")
            add_col(hh_tbl, "adx", "DOUBLE PRECISION")
            add_col(hh_tbl, "weekly_confirmed", "BOOLEAN DEFAULT FALSE")
            add_col(hh_tbl, "uptrend_days", "INTEGER DEFAULT 0")
            add_col(hh_tbl, "uptrend_bars", "INTEGER DEFAULT 0")
            add_col(hh_tbl, "uptrend_start_date", "VARCHAR(20)")

        conn.commit()
        cur.close()
        _db_initialized = True
        print("Database initialized and migrated successfully.")
        return True


    except Exception as e:
        print(f"Error initializing SQLite database: {e}")
        return False
    finally:
        if conn:
            conn.close()

def get_pattern_by_date(symbol: str, date_str: str) -> dict | None:
    """
    Tries to retrieve a cached technical pattern analysis for a stock on a specific date.
    Helps prevent repeated external API requests within the same day.
    """
    query = """
    SELECT symbol, pattern_name, confidence, direction, analysis_text, price_data_snapshot, analyzed_date
    FROM ai_chart_patterns
    WHERE UPPER(symbol) = ? AND analyzed_date = ?;
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(query, (symbol.strip().upper(), date_str))
        row = cur.fetchone()
        cur.close()
        if row:
            row_dict = dict(row)
            # Standardize date output as string
            row_dict['analyzed_date'] = row_dict['analyzed_date'].strftime('%Y-%m-%d') if hasattr(row_dict['analyzed_date'], 'strftime') else str(row_dict['analyzed_date'])
            return row_dict
        return None
    except Exception as e:
        print(f"Error loading cached pattern from database: {e}")
        return None
    finally:
        if conn:
            conn.close()

def get_all_patterns_by_date(date_str: str) -> dict:
    """
    Retrieves all cached technical pattern analyses for a specific date in one query.
    Returns a dictionary mapping symbol to pattern dict to prevent N+1 queries.
    """
    query = """
    SELECT symbol, pattern_name, confidence, direction, analysis_text, price_data_snapshot, analyzed_date
    FROM ai_chart_patterns
    WHERE analyzed_date = ?;
    """
    conn = None
    results = {}
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(query, (date_str,))
        rows = cur.fetchall()
        cur.close()
        for row in rows:
            row_dict = dict(row)
            # Standardize date output as string
            row_dict['analyzed_date'] = row_dict['analyzed_date'].strftime('%Y-%m-%d') if hasattr(row_dict['analyzed_date'], 'strftime') else str(row_dict['analyzed_date'])
            results[row_dict['symbol']] = row_dict
    except Exception as e:
        print(f"Error loading cached patterns from database: {e}")
    finally:
        if conn:
            conn.close()
    return results

def save_pattern(
    symbol: str, 
    pattern_name: str, 
    confidence: str, 
    direction: str, 
    analysis_text: str, 
    price_data_snapshot: str, 
    date_str: str
) -> bool:
    """
    Saves a newly generated technical chart pattern analysis into the database.
    Uses ON CONFLICT to perform an UPSERT in case a write collision occurs.
    """
    insert_query = """
    INSERT INTO ai_chart_patterns (symbol, pattern_name, confidence, direction, analysis_text, price_data_snapshot, analyzed_date)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT (symbol, analyzed_date) 
    DO UPDATE SET 
        pattern_name = EXCLUDED.pattern_name,
        confidence = EXCLUDED.confidence,
        direction = EXCLUDED.direction,
        analysis_text = EXCLUDED.analysis_text,
        price_data_snapshot = EXCLUDED.price_data_snapshot,
        created_at = CURRENT_TIMESTAMP;
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(insert_query, (
            symbol.strip().upper(),
            pattern_name.strip(),
            confidence.strip(),
            direction.strip(),
            analysis_text.strip(),
            price_data_snapshot.strip(),
            date_str
        ))
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        print(f"Error saving pattern analysis to database: {e}")
        return False
    finally:
        if conn:
            conn.close()

def get_recent_patterns(limit: int = 10) -> list[dict]:
    """
    Fetches recently scanned chart pattern entries from the database.
    Allows user to quickly review previous stock findings.
    """
    query = """
    SELECT symbol, pattern_name, confidence, direction, analysis_text, analyzed_date, created_at
    FROM ai_chart_patterns
    ORDER BY created_at DESC
    LIMIT ?;
    """
    conn = None
    results = []
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(query, (limit,))
        rows = cur.fetchall()
        cur.close()
        for r in rows:
            r_dict = dict(r)
            r_dict['analyzed_date'] = r_dict['analyzed_date'].strftime('%Y-%m-%d') if hasattr(r_dict['analyzed_date'], 'strftime') else str(r_dict['analyzed_date'])
            r_dict['created_at'] = r_dict['created_at'].strftime('%Y-%m-%d %I:%M %p') if hasattr(r_dict['created_at'], 'strftime') else str(r_dict['created_at'])
            results.append(r_dict)
    except Exception as e:
        print(f"Error loading recent patterns from database: {e}")
    finally:
        if conn:
            conn.close()
    return results

def has_scanned_today(date_str: str) -> dict | None:
    """
    Checks if a full market scan was logged on a specific day.
    """
    query = "SELECT scan_date, total_scanned, breakouts_found, squeezes_found FROM scan_logs WHERE scan_date = ? AND total_scanned > 0;"
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(query, (date_str,))
        row = cur.fetchone()
        cur.close()
        return dict(row) if row else None
    except Exception as e:
        print(f"Error checking daily scan log in database: {e}")
        return None
    finally:
        if conn:
            conn.close()

def get_best_scan_date() -> str:
    """
    Returns the scan_date of the run with the highest total_scanned.
    Prioritizes dates with actual breakouts found, then falls back to any run.
    """
    query_with_breakouts = """
    SELECT scan_date FROM scan_logs
    WHERE total_scanned > 0 AND breakouts_found > 0
    ORDER BY scan_date DESC, total_scanned DESC
    LIMIT 1;
    """
    query_fallback = """
    SELECT scan_date FROM scan_logs
    WHERE total_scanned > 0
    ORDER BY scan_date DESC, total_scanned DESC
    LIMIT 1;
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(query_with_breakouts)
        row = cur.fetchone()
        if not (row and row[0]):
            cur.execute(query_fallback)
            row = cur.fetchone()
        if row and row[0]:
            return row[0].strftime("%Y-%m-%d") if hasattr(row[0], 'strftime') else str(row[0])
    except Exception:
        pass
    finally:
        if conn:
            conn.close()
    return None

def get_available_scan_dates() -> list[str]:
    """
    Retrieves all dates that have completed daily scan logs, sorted descending.
    Queries each table individually and unions the results in Python — this makes
    the function resilient to missing tables (e.g. on a fresh Neon DB deployment).
    """
    global _avail_dates_cache
    now = time.time()
    with _scan_dates_cache_lock:
        if _avail_dates_cache and (now - _avail_dates_cache[0]) < 10.0:
            return list(_avail_dates_cache[1])

    # List of all tables that store scan_date
    scan_tables = [
        "scan_logs",
        "scanned_vpa",
        "scanned_vcs",
        "scanned_trend_setups",
        "scanned_zanger",
        "scanned_volume_profile",
        "scanned_breakouts",
        "scanned_squeezes",
        "scanned_gapups",
        "scanned_wt_cross",
        "scanned_ema_support",
        "scanned_stage2",
        "scanned_stage_analysis",
        "scanned_near_30sma",
        "scanned_near_30sma_weekly",
        "scanned_near_30sma_monthly",
        "scanned_vpa_squeeze",
        "scanned_vcp_minervini",
        "scanned_monthly_momentum",
        "scanned_weekly_momentum",
        "scanned_flat_base",
    ]
    all_dates = set()
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        
        # Fast path: Unified single UNION query across all major scan tables
        try:
            cur.execute("""
                SELECT DISTINCT scan_date FROM (
                    SELECT scan_date FROM scan_logs WHERE total_scanned > 0
                    UNION ALL SELECT scan_date FROM scanned_breakouts
                    UNION ALL SELECT scan_date FROM scanned_trend_setups
                    UNION ALL SELECT scan_date FROM scanned_vpa
                    UNION ALL SELECT scan_date FROM scanned_vcp_minervini
                    UNION ALL SELECT scan_date FROM scanned_zanger
                    UNION ALL SELECT scan_date FROM scanned_volume_profile
                    UNION ALL SELECT scan_date FROM scanned_ema_support
                    UNION ALL SELECT scan_date FROM scanned_near_30sma
                    UNION ALL SELECT scan_date FROM scanned_wt_cross
                    UNION ALL SELECT scan_date FROM scanned_stage_analysis
                ) combined_dates ORDER BY scan_date DESC;
            """)
            rows = cur.fetchall()
            quick_dates = []
            for r in rows:
                val = r[0] if isinstance(r, (list, tuple)) else r['scan_date']
                if val:
                    s = val.strftime("%Y-%m-%d") if hasattr(val, 'strftime') else str(val)
                    if s not in ('None', 'nan', ''):
                        quick_dates.append(s)
            if quick_dates:
                cur.close()
                with _scan_dates_cache_lock:
                    _avail_dates_cache = (time.time(), list(quick_dates))
                return quick_dates
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            cur = conn.cursor()

        # All scan tables are from a hardcoded list; validate each before use
        for table in scan_tables:
            validate_table(table)
            try:
                if table == "scan_logs":
                    cur.execute(f"SELECT DISTINCT scan_date FROM {table} WHERE total_scanned > 0")
                else:
                    cur.execute(f"SELECT DISTINCT scan_date FROM {table}")
                rows = cur.fetchall()
                for r in rows:
                    try:
                        # DictRow supports both r['scan_date'] and r[0]
                        try:
                            val = r['scan_date']
                        except (KeyError, TypeError):
                            val = r[0]
                        if val is not None:
                            if hasattr(val, 'strftime'):
                                all_dates.add(val.strftime("%Y-%m-%d"))
                            else:
                                s = str(val)
                                if s not in ('None', 'nan', ''):
                                    all_dates.add(s)
                    except Exception:
                        pass
            except Exception as table_err:
                # Table may not exist yet — rollback aborted transaction and skip gracefully
                try:
                    conn.rollback()
                except Exception:
                    pass
                print(f"[get_available_scan_dates] Skipping table {table}: {table_err}")
        cur.close()
    except Exception as e:
        print(f"Error loading scan dates from database: {e}")
    finally:
        if conn:
            conn.close()
    # Sort descending
    sorted_dates = sorted(all_dates, reverse=True)
    if sorted_dates:
        with _scan_dates_cache_lock:
            _avail_dates_cache = (time.time(), list(sorted_dates))
    return sorted_dates


def cleanup_old_data(days: int = 30):
    """
    Deletes scan records older than `days` to prevent the database from growing too large.
    Commits deletions to the database.
    """
    tables = [
        "scanned_breakouts",
        "scanned_squeezes",
        "scanned_gapups",
        "scanned_trend_setups",
        "scanned_wt_cross",
        "scanned_vcs",
        "scanned_vpa",
        "scanned_vpa_squeeze",
        "scanned_vpa_squeeze_weekly",
        "scanned_vpa_squeeze_monthly",
        "scanned_stage2",
        "scanned_volume_profile",
        "scanned_monthly_momentum",
        "scanned_weekly_momentum",
        "scanned_support_rsi",
        "scanned_ema_support",
        "scanned_stage_analysis",
        "scanned_zanger",
        "scanned_vcp_minervini",
        "scanned_near_30sma",
        "scanned_near_30sma_weekly",
        "scanned_near_30sma_monthly",
        "scanned_flat_base",
        "scan_logs"
    ]
    
    conn = None
    try:
        from datetime import datetime, timedelta
        cutoff_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        conn = get_connection()
        cur = conn.cursor()
        
        # Validate all tables before deletion; always preserve at least each table's latest scan_date
        for table in tables:
            validate_table(table)
            try:
                cur.execute(f"SELECT MAX(scan_date) FROM {table}")
                max_row = cur.fetchone()
                latest_dt = max_row[0] if max_row and max_row[0] else None
                if latest_dt:
                    cur.execute(f"DELETE FROM {table} WHERE scan_date < ? AND scan_date != ?", (cutoff_date, latest_dt))
                else:
                    cur.execute(f"DELETE FROM {table} WHERE scan_date < ?", (cutoff_date,))
            except Exception as e:
                print(f"Failed to cleanup table {table}: {e}")
                
        conn.commit()
        cur.close()
    except Exception as e:
        print(f"Database cleanup error: {e}")
    finally:
        if conn:
            conn.close()

def get_zanger_scan_dates() -> list[str]:
    """
    Retrieves all dates that have completed Dan Zanger scans, sorted descending.
    """
    query = "SELECT DISTINCT scan_date FROM scanned_zanger ORDER BY scan_date DESC;"
    conn = None
    dates = []
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(query)
        rows = cur.fetchall()
        cur.close()
        dates = [r[0].strftime("%Y-%m-%d") if hasattr(r[0], 'strftime') else str(r[0]) for r in rows]
    except Exception as e:
        print(f"Error loading Zanger scan dates from database: {e}")
    finally:
        if conn:
            conn.close()
    return dates


def get_all_latest_scan_dates() -> dict[str, str]:
    """
    Returns a dictionary mapping each scan table to its most recent scan_date.
    Uses a single UNION ALL query (1 round-trip) with a per-table fallback and a 10s cache.
    """
    global _latest_dates_cache
    now = time.time()
    with _scan_dates_cache_lock:
        if _latest_dates_cache and (now - _latest_dates_cache[0]) < 10.0:
            return dict(_latest_dates_cache[1])

    tables = [
        "scanned_breakouts", "scanned_gapups",
        "scanned_wt_cross", "scanned_vcs", "scanned_vpa", "scanned_volume_profile",
        "scanned_ema_support", "scanned_vpa_squeeze",
        "scanned_vpa_squeeze_weekly",
        "scanned_vpa_squeeze_monthly", "scanned_stage2",
        "scanned_support_rsi", "scanned_monthly_momentum", "scanned_weekly_momentum",
        "scanned_stage_analysis", "scanned_trend_setups", "scanned_zanger", "scanned_vcp_minervini",
        "scanned_near_30sma", "scanned_near_30sma_weekly", "scanned_near_30sma_monthly",
        "scanned_flat_base", "scanned_hh_hl", "scanned_hh_hl_weekly"
    ]
    latest_dates = {}
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        # Fast path: single round-trip across all 24 tables
        try:
            parts = []
            for t in tables:
                validate_table(t)
                parts.append(f"SELECT '{t}' AS tbl, MAX(scan_date) AS max_dt FROM {t}")
            cur.execute(" UNION ALL ".join(parts) + ";")
            for row in cur.fetchall():
                tbl_name = row[0] if isinstance(row, (list, tuple)) else row["tbl"]
                dt_val = row[1] if isinstance(row, (list, tuple)) else row["max_dt"]
                if dt_val:
                    latest_dates[tbl_name] = dt_val.strftime("%Y-%m-%d") if hasattr(dt_val, 'strftime') else str(dt_val)
            cur.close()
            with _scan_dates_cache_lock:
                _latest_dates_cache = (time.time(), dict(latest_dates))
            return latest_dates
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            cur = conn.cursor()

        # Fallback: query per table if any table doesn't exist yet
        for table in tables:
            validate_table(table)
            try:
                cur.execute(f"SELECT MAX(scan_date) FROM {table};")
                row = cur.fetchone()
                if row and row[0]:
                    latest_dates[table] = row[0].strftime("%Y-%m-%d") if hasattr(row[0], 'strftime') else str(row[0])
            except Exception:
                conn.rollback() # Handle missing tables gracefully
                continue
        cur.close()
    except Exception as e:
        print(f"Error getting latest dates for all tables: {e}")
    finally:
        if conn:
            conn.close()
    if latest_dates:
        with _scan_dates_cache_lock:
            _latest_dates_cache = (time.time(), dict(latest_dates))
    return latest_dates



def _get_cached_scan(table_name: str, date_str: str, extra_conditions: dict = None, date_cols: list = None) -> list[dict]:
    """
    Generalized helper to fetch cached scan results.
    """
    validate_table(table_name)
    conditions = ["scan_date = ?"]
    params = [date_str]
    if extra_conditions:
        for k, v in extra_conditions.items():
            conditions.append(f"{k} = ?")
            params.append(v)
            
    query = f"SELECT * FROM {table_name} WHERE {' AND '.join(conditions)};"
    conn = None
    results = []
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(query, params)
        rows = cur.fetchall()
        cur.close()
        for r in rows:
            r_dict = dict(r)
            if 'scan_date' in r_dict:
                r_dict['scan_date'] = r_dict['scan_date'].strftime('%Y-%m-%d') if hasattr(r_dict['scan_date'], 'strftime') else str(r_dict['scan_date'])
            if date_cols:
                import pandas as pd
                for dc in date_cols:
                    if dc in r_dict and r_dict[dc]:
                        r_dict[dc] = pd.to_datetime(r_dict[dc])
            results.append(r_dict)
    except Exception as e:
        print(f"Error loading cached {table_name} from database: {e}")
    finally:
        if conn:
            conn.close()
    return results

def get_cached_breakouts(date_str: str) -> list[dict]:
    return _get_cached_scan('scanned_breakouts', date_str, date_cols=['dry_start_date', 'dry_end_date'])

def get_cached_squeezes(date_str: str) -> list[dict]:
    return _get_cached_scan('scanned_squeezes', date_str)

def get_cached_gapups(date_str: str) -> list[dict]:
    return _get_cached_scan('scanned_gapups', date_str)

def get_cached_trend_setups(date_str: str, setup_type: str) -> list[dict]:
    return _get_cached_scan('scanned_trend_setups', date_str, extra_conditions={'setup_type': setup_type})

def get_cached_wt_cross(date_str: str) -> list[dict]:
    """
    Retrieves the cached WT Cross setups scanned on a specific date.
    """
    query = """
    SELECT symbol, company_name, cmp, day_change_pct, wt_value, scan_date,
           buy_price, exit_price, target_price, confidence, recommendation,
           wt2_value, buy_signal, wt_diff, above_20sma, above_50sma, above_200sma, volume
    FROM scanned_wt_cross
    WHERE scan_date = ?;
    """
    conn = None
    results = []
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(query, (date_str,))
        rows = cur.fetchall()
        cur.close()
        for r in rows:
            r_dict = dict(r)
            r_dict['scan_date'] = r_dict['scan_date'].strftime('%Y-%m-%d') if hasattr(r_dict['scan_date'], 'strftime') else str(r_dict['scan_date'])
            # Ensure buy_signal is always a bool (may be None from old rows)
            r_dict['buy_signal'] = bool(r_dict.get('buy_signal', False))
            r_dict['wt2_value'] = float(r_dict.get('wt2_value') or 0.0)
            r_dict['wt_diff'] = float(r_dict.get('wt_diff') or 0.0)
            r_dict['above_20sma'] = bool(r_dict.get('above_20sma', False))
            r_dict['above_50sma'] = bool(r_dict.get('above_50sma', False))
            r_dict['above_200sma'] = bool(r_dict.get('above_200sma', False))
            r_dict['volume'] = int(r_dict.get('volume') or 0)
            results.append(r_dict)
    except Exception as e:
        print(f"Error loading cached WT Cross from database: {e}")
    finally:
        if conn:
            conn.close()
    return results

def get_cached_vcs(date_str: str) -> list[dict]:
    return _get_cached_scan('scanned_vcs', date_str)

_vpa_memory_cache = {}

def get_cached_vpa(date_str: str) -> list[dict]:
    if date_str in _vpa_memory_cache:
        return _vpa_memory_cache[date_str]

    results = _get_cached_scan('scanned_vpa', date_str)
    if not results:
        return []

    # Batch query 20-day average volume for symbols to compute real volume ratios
    symbols = list(set([r['symbol'] for r in results if r.get('symbol')]))
    avg_vols = {}
    if symbols:
        conn = None
        try:
            conn = get_connection()
            cur = conn.cursor()
            placeholders = ','.join(['?' for _ in symbols])
            cur.execute(f"""
                SELECT symbol, AVG(volume) as avg_vol_20 
                FROM (
                    SELECT symbol, volume, ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY date DESC) as rn
                    FROM historical_ohlcv
                    WHERE symbol IN ({placeholders})
                ) t
                WHERE rn <= 20
                GROUP BY symbol
            """, symbols)
            for row in cur.fetchall():
                try:
                    s = row['symbol'] if hasattr(row, 'keys') and 'symbol' in row.keys() else row[0]
                    v = row['avg_vol_20'] if hasattr(row, 'keys') and 'avg_vol_20' in row.keys() else row[1]
                    avg_vols[str(s).upper()] = float(v or 0.0)
                except Exception:
                    pass
            cur.close()
        except Exception as e:
            print(f"[get_cached_vpa] Could not query avg volume: {e}")
        finally:
            if conn:
                conn.close()

    unflattened_results = []
    for r in results:
        r_copy = dict(r)
        
        score = r.get('vpa_score', 0)
        r_copy['score'] = score
        if score >= 80:
            r_copy['confidence'] = "High"
        elif score >= 50:
            r_copy['confidence'] = "Medium"
        else:
            r_copy['confidence'] = "Low"

        # Dynamically compute accurate volume ratio instead of defaulting to 1.0x
        sym_clean = str(r.get('symbol', '')).upper().replace('.NS', '')
        avg_v = avg_vols.get(sym_clean) or avg_vols.get(f"{sym_clean}.NS")
        vol_today = float(r.get('volume') or 0.0)
        if avg_v and avg_v > 0 and vol_today > 0:
            v_ratio = round(vol_today / avg_v, 2)
        else:
            v_ratio = round(float(r.get('vol_ratio') or r.get('vol_ratio_5d') or 1.0), 2)
        r_copy['vol_ratio_5d'] = v_ratio
        r_copy['vol_ratio'] = v_ratio
            
        # Reconstruct nested dictionaries expected by the UI
        r_copy['daily'] = {
            'major': r.get('daily_major', 0),
            'mid': r.get('daily_mid', 0),
            'minor': r.get('daily_minor', 0),
            'rsi': r.get('daily_rsi', 0.0),
            'cci': r.get('daily_cci', 0.0),
            'major_val': r.get('daily_major_val', 0.0),
            'mid_val': r.get('daily_mid_val', 0.0),
            'minor_val': r.get('daily_minor_val', 0.0),
        }
        r_copy['weekly'] = {
            'major': r.get('weekly_major', 0),
            'mid': r.get('weekly_mid', 0),
            'minor': r.get('weekly_minor', 0),
            'rsi': r.get('weekly_rsi', 0.0),
            'cci': r.get('weekly_cci', 0.0),
            'major_val': r.get('weekly_major_val', 0.0),
            'mid_val': r.get('weekly_mid_val', 0.0),
            'minor_val': r.get('weekly_minor_val', 0.0),
        }
        r_copy['monthly'] = {
            'major': r.get('monthly_major', 0),
            'mid': r.get('monthly_mid', 0),
            'minor': r.get('monthly_minor', 0),
            'rsi': r.get('monthly_rsi', 0.0),
            'cci': r.get('monthly_cci', 0.0),
            'major_val': r.get('monthly_major_val', 0.0),
            'mid_val': r.get('monthly_mid_val', 0.0),
            'minor_val': r.get('monthly_minor_val', 0.0),
        }
        unflattened_results.append(r_copy)
    if unflattened_results:
        _vpa_memory_cache[date_str] = unflattened_results
    return unflattened_results

def save_vcs_only(date_str: str, vcs_results: list[dict]) -> bool:
    """
    UPSERTs only the VCS results for the given date.
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("DELETE FROM scanned_vcs WHERE scan_date = ?;", (date_str,))
        
        insert_vcs_query = """
        INSERT INTO scanned_vcs (symbol, company_name, cmp, day_change_pct, vcs_score, volume, scan_date,
                                 buy_price, exit_price, target_price, confidence, recommendation)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (symbol, scan_date) DO UPDATE SET
            cmp=EXCLUDED.cmp, day_change_pct=EXCLUDED.day_change_pct, vcs_score=EXCLUDED.vcs_score,
            volume=EXCLUDED.volume, buy_price=EXCLUDED.buy_price, exit_price=EXCLUDED.exit_price,
            target_price=EXCLUDED.target_price, confidence=EXCLUDED.confidence, recommendation=EXCLUDED.recommendation;
        """
        for r in vcs_results:
            cur.execute(insert_vcs_query, (
                str(r['symbol']),
                str(r.get('company_name', "")),
                float(r['cmp']),
                float(r['day_change_pct']),
                float(r['vcs_score']),
                int(r.get('volume', 0)),
                date_str,
                float(r['buy_price']) if r.get('buy_price') is not None else None,
                float(r['exit_price']) if r.get('exit_price') is not None else None,
                float(r['target_price']) if r.get('target_price') is not None else None,
                str(r['confidence']) if r.get('confidence') is not None else None,
                str(r['recommendation']) if r.get('recommendation') is not None else None
            ))
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        print(f"Error saving VCS only: {e}")
        return False
    finally:
        if conn:
            conn.close()

def save_vpa_only(date_str: str, vpa_results: list[dict]) -> bool:
    """
    UPSERTs only the VPA results for the given date.
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("DELETE FROM scanned_vpa WHERE scan_date = ?;", (date_str,))
        
        insert_vpa_query = """
        INSERT INTO scanned_vpa (symbol, company_name, cmp, day_change_pct, volume, vpa_score, 
                                 daily_major, daily_mid, daily_minor, daily_rsi, daily_cci,
                                 daily_major_val, daily_mid_val, daily_minor_val,
                                 weekly_major, weekly_mid, weekly_minor, weekly_rsi, weekly_cci,
                                 weekly_major_val, weekly_mid_val, weekly_minor_val,
                                 monthly_major, monthly_mid, monthly_minor, monthly_rsi, monthly_cci,
                                 monthly_major_val, monthly_mid_val, monthly_minor_val,
                                 scan_date)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        for r in vpa_results:
            cur.execute(insert_vpa_query, (
                str(r['symbol']),
                str(r.get('company_name', "")),
                float(r['cmp']),
                float(r['day_change_pct']),
                int(r.get('volume', 0)),
                int(r.get('score', 0)),
                int(r.get('daily', {}).get('major', 0)),
                int(r.get('daily', {}).get('mid', 0)),
                int(r.get('daily', {}).get('minor', 0)),
                float(r.get('daily', {}).get('rsi', 0.0)),
                float(r.get('daily', {}).get('cci', 0.0)),
                float(r.get('daily', {}).get('major_val', 0.0)),
                float(r.get('daily', {}).get('mid_val', 0.0)),
                float(r.get('daily', {}).get('minor_val', 0.0)),
                int(r.get('weekly', {}).get('major', 0)),
                int(r.get('weekly', {}).get('mid', 0)),
                int(r.get('weekly', {}).get('minor', 0)),
                float(r.get('weekly', {}).get('rsi', 0.0)),
                float(r.get('weekly', {}).get('cci', 0.0)),
                float(r.get('weekly', {}).get('major_val', 0.0)),
                float(r.get('weekly', {}).get('mid_val', 0.0)),
                float(r.get('weekly', {}).get('minor_val', 0.0)),
                int(r.get('monthly', {}).get('major', 0)),
                int(r.get('monthly', {}).get('mid', 0)),
                int(r.get('monthly', {}).get('minor', 0)),
                float(r.get('monthly', {}).get('rsi', 0.0)),
                float(r.get('monthly', {}).get('cci', 0.0)),
                float(r.get('monthly', {}).get('major_val', 0.0)),
                float(r.get('monthly', {}).get('mid_val', 0.0)),
                float(r.get('monthly', {}).get('minor_val', 0.0)),
                date_str
            ))
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        print(f"Error saving VPA only: {e}")
        return False
    finally:
        if conn:
            conn.close()

def save_vpa_squeeze_only(date_str: str, results: list[dict]) -> bool:
    """
    UPSERTs the VPA Squeeze results for the given date.
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("DELETE FROM scanned_vpa_squeeze WHERE scan_date = ?;", (date_str,))
        
        insert_query = """
        INSERT INTO scanned_vpa_squeeze (
            symbol, company_name, cmp, day_change_pct, volume, sma10, sma21, sma50, sma200, 
            ma_gap_pct, dist_to_200_pct, compression_score, buy_price, exit_price, target_price, scan_date, rsi, cci
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        for r in results:
            cur.execute(insert_query, (
                str(r['symbol']),
                str(r.get('company_name', "")),
                float(r['cmp']),
                float(r['day_change_pct']),
                int(r.get('volume', 0)),
                float(r['sma10']),
                float(r['sma21']),
                float(r['sma50']),
                float(r['sma200']),
                float(r['ma_gap_pct']),
                float(r['dist_to_200_pct']),
                float(r.get('compression_score', 0.0)),
                float(r['buy_price']) if r.get('buy_price') is not None else None,
                float(r['exit_price']) if r.get('exit_price') is not None else None,
                float(r['target_price']) if r.get('target_price') is not None else None,
                date_str,
                float(r.get('rsi', 0.0)) if r.get('rsi') is not None else 0.0,
                float(r.get('cci', 0.0)) if r.get('cci') is not None else 0.0
            ))
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        print(f"Error saving VPA Squeeze results: {e}")
        return False
    finally:
        if conn:
            conn.close()

def get_cached_vpa_squeeze(date_str: str) -> list[dict]:
    return _get_cached_scan('scanned_vpa_squeeze', date_str)

def save_flat_base_only(date_str: str, results: list[dict]) -> bool:
    """
    UPSERTs the Flat Base Squeeze results for the given date.
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("DELETE FROM scanned_flat_base WHERE scan_date = ?;", (date_str,))
        
        insert_query = """
        INSERT INTO scanned_flat_base (
            symbol, company_name, cmp, day_change_pct, volume, sma10, sma21, sma50, sma200, 
            ma_gap_pct, base_range_pct, dist_to_200_pct, buy_price, exit_price, target_price, scan_date, rsi, cci
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        for r in results:
            cur.execute(insert_query, (
                str(r['symbol']),
                str(r.get('company_name', "")),
                float(r['cmp']),
                float(r['day_change_pct']),
                int(r.get('volume', 0)),
                float(r['sma10']),
                float(r['sma21']),
                float(r['sma50']),
                float(r['sma200']) if r.get('sma200') is not None else None,
                float(r['ma_gap_pct']),
                float(r.get('base_range_pct', 0.0)),
                float(r.get('dist_to_200_pct', 0.0)),
                float(r['buy_price']) if r.get('buy_price') is not None else None,
                float(r['exit_price']) if r.get('exit_price') is not None else None,
                float(r['target_price']) if r.get('target_price') is not None else None,
                date_str,
                float(r.get('rsi', 0.0)) if r.get('rsi') is not None else 0.0,
                float(r.get('cci', 0.0)) if r.get('cci') is not None else 0.0
            ))
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        print(f"Error saving Flat Base results: {e}")
        return False
    finally:
        if conn:
            conn.close()

def get_cached_flat_base(date_str: str) -> list[dict]:
    return _get_cached_scan('scanned_flat_base', date_str)


def get_cached_vpa_squeeze_weekly(date_str: str) -> list[dict]:
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT symbol, cmp, day_change_pct, volume, ma_gap_pct
            FROM scanned_vpa_squeeze_weekly
            WHERE scan_date = ?
        """, (date_str,))
        rows = cur.fetchall()
        cur.close()
        return [dict(r) for r in rows]
    except Exception as e:
        print(f"Error getting cached VPA squeeze weekly: {e}")
        return []
    finally:
        if conn:
            conn.close()

def get_cached_vpa_squeeze_monthly(date_str: str) -> list[dict]:
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT symbol, cmp, day_change_pct, volume, ma_gap_pct
            FROM scanned_vpa_squeeze_monthly
            WHERE scan_date = ?
        """, (date_str,))
        rows = cur.fetchall()
        cur.close()
        return [dict(r) for r in rows]
    except Exception as e:
        print(f"Error getting cached VPA squeeze monthly: {e}")
        return []
    finally:
        if conn:
            conn.close()

def get_cached_stage2(date_str: str) -> list[dict]:
    return _get_cached_scan('scanned_stage2', date_str)

def save_volume_profile_only(date_str: str, vp_results: list[dict]) -> bool:
    """Saves Volume Profile results including POC/VAL/VAH levels."""
    if not vp_results:
        return True
        
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        
        insert_vp_query = """
        INSERT INTO scanned_volume_profile 
        (symbol, company_name, cmp, market_cap_cr, 
         daily_zone, daily_pos, daily_poc, daily_val, daily_vah,
         weekly_zone, weekly_pos, weekly_poc, weekly_val, weekly_vah,
         monthly_zone, monthly_pos, monthly_poc, monthly_val, monthly_vah,
         trend, above_50dma, above_200dma,
         scan_date)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (symbol, scan_date) DO UPDATE SET
            cmp = EXCLUDED.cmp,
            market_cap_cr = EXCLUDED.market_cap_cr,
            daily_zone = EXCLUDED.daily_zone, daily_pos = EXCLUDED.daily_pos,
            daily_poc = EXCLUDED.daily_poc, daily_val = EXCLUDED.daily_val, daily_vah = EXCLUDED.daily_vah,
            weekly_zone = EXCLUDED.weekly_zone, weekly_pos = EXCLUDED.weekly_pos,
            weekly_poc = EXCLUDED.weekly_poc, weekly_val = EXCLUDED.weekly_val, weekly_vah = EXCLUDED.weekly_vah,
            monthly_zone = EXCLUDED.monthly_zone, monthly_pos = EXCLUDED.monthly_pos,
            monthly_poc = EXCLUDED.monthly_poc, monthly_val = EXCLUDED.monthly_val, monthly_vah = EXCLUDED.monthly_vah,
            trend = EXCLUDED.trend, above_50dma = EXCLUDED.above_50dma, above_200dma = EXCLUDED.above_200dma;
        """
        
        def _extract_tf(v, tf_key):
            """Extract zone, pos, poc, val, vah from a timeframe dict."""
            tf = v.get(tf_key)
            if isinstance(tf, dict) and tf:
                return (
                    tf.get('zone', ''),
                    tf.get('position_pct', None),
                    tf.get('poc', None),
                    tf.get('val', None),
                    tf.get('vah', None)
                )
            return ('', None, None, None, None)
        
        vp_data = []
        for v in vp_results:
            sym = v.get('symbol', v.get('Symbol', ''))
            cmp = v.get('cmp', v.get('CMP', 0))
            mcap = v.get('market_cap_cr', v.get('Market Cap (Cr)', 0))
            clean_sym = str(sym).replace('.NS', '').strip().upper()
            
            d_zone, d_pos, d_poc, d_val, d_vah = _extract_tf(v, 'daily')
            w_zone, w_pos, w_poc, w_val, w_vah = _extract_tf(v, 'weekly')
            m_zone, m_pos, m_poc, m_val, m_vah = _extract_tf(v, 'monthly')
            trend = v.get('trend', '🟢 Uptrend')
            above_50dma = v.get('above_50dma', True)
            above_200dma = v.get('above_200dma', True)
            
            vp_data.append((
                clean_sym, '',
                float(cmp) if cmp else 0,
                float(mcap) if mcap else 0,
                d_zone, float(d_pos) if d_pos is not None else None,
                float(d_poc) if d_poc is not None else None,
                float(d_val) if d_val is not None else None,
                float(d_vah) if d_vah is not None else None,
                w_zone, float(w_pos) if w_pos is not None else None,
                float(w_poc) if w_poc is not None else None,
                float(w_val) if w_val is not None else None,
                float(w_vah) if w_vah is not None else None,
                m_zone, float(m_pos) if m_pos is not None else None,
                float(m_poc) if m_poc is not None else None,
                float(m_val) if m_val is not None else None,
                float(m_vah) if m_vah is not None else None,
                trend, above_50dma, above_200dma,
                date_str
            ))
            
        for d in vp_data: cur.execute(insert_vp_query, d)
        conn.commit()
        return True
    except Exception as e:
        print(f"Database error in save_volume_profile_only: {e}")
        if conn:
            conn.rollback()
        return False
    finally:
        if conn:
            cur.close()
            conn.close()

def get_cached_volume_profile(date_str: str) -> list[dict]:
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        
        cur.execute("""
            SELECT * FROM scanned_volume_profile 
            WHERE scan_date = ?
            ORDER BY market_cap_cr DESC
        """, (date_str,))
        
        rows = cur.fetchall()
        results = []
        for row in rows:
            def _safe_float(val):
                return float(val) if val is not None else None
            
            results.append({
                'symbol': row['symbol'],
                'company_name': row['company_name'],
                'cmp': row['cmp'],
                'market_cap_cr': row['market_cap_cr'],
                'trend': row.get('trend') if 'trend' in row.keys() and row.get('trend') else '🟢 Uptrend',
                'above_50dma': row.get('above_50dma') if 'above_50dma' in row.keys() else True,
                'above_200dma': row.get('above_200dma') if 'above_200dma' in row.keys() else True,
                'daily': {
                    'zone': row['daily_zone'] or '',
                    'position_pct': row['daily_pos'] if row['daily_pos'] is not None else "",
                    'poc': _safe_float(row.get('daily_poc')),
                    'val': _safe_float(row.get('daily_val')),
                    'vah': _safe_float(row.get('daily_vah'))
                },
                'weekly': {
                    'zone': row['weekly_zone'] or '',
                    'position_pct': row['weekly_pos'] if row['weekly_pos'] is not None else "",
                    'poc': _safe_float(row.get('weekly_poc')),
                    'val': _safe_float(row.get('weekly_val')),
                    'vah': _safe_float(row.get('weekly_vah'))
                },
                'monthly': {
                    'zone': row['monthly_zone'] or '',
                    'position_pct': row['monthly_pos'] if row['monthly_pos'] is not None else "",
                    'poc': _safe_float(row.get('monthly_poc')),
                    'val': _safe_float(row.get('monthly_val')),
                    'vah': _safe_float(row.get('monthly_vah'))
                }
            })
        return results
    except Exception as e:
        print(f"Database error reading cached Volume Profile: {e}")
        return []
    finally:
        if conn:
            cur.close()
            conn.close()


def save_vpa_squeeze_weekly_only(date_str: str, results: list[dict]) -> bool:
    return _save_vpa_squeeze_to_table("scanned_vpa_squeeze_weekly", date_str, results)

def save_vpa_squeeze_monthly_only(date_str: str, results: list[dict]) -> bool:
    return _save_vpa_squeeze_to_table("scanned_vpa_squeeze_monthly", date_str, results)

def _save_vpa_squeeze_to_table(table_name: str, date_str: str, results: list[dict]) -> bool:
    validate_table(table_name)
    if not results:
        return True
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(f"DELETE FROM {table_name} WHERE scan_date = ?;", (date_str,))
        for r in results:
            cur.execute(f"""
                INSERT INTO {table_name} (
                    symbol, cmp, day_change_pct, volume, ma_gap_pct, scan_date, rsi, cci
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (symbol, scan_date) DO UPDATE SET
                    cmp = EXCLUDED.cmp,
                    day_change_pct = EXCLUDED.day_change_pct,
                    volume = EXCLUDED.volume,
                    ma_gap_pct = EXCLUDED.ma_gap_pct,
                    rsi = EXCLUDED.rsi,
                    cci = EXCLUDED.cci
            """, (
                r['symbol'],
                float(r['cmp']),
                float(r.get('day_change_pct', 0)),
                int(r.get('volume', 0)),
                float(r.get('ma_gap_pct', 0)),
                date_str,
                float(r.get('rsi', 0.0)) if r.get('rsi') is not None else 0.0,
                float(r.get('cci', 0.0)) if r.get('cci') is not None else 0.0
            ))
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        print(f"Error saving to {table_name}: {e}")
        return False
    finally:
        if conn:
            conn.close()
def save_wt_cross_only(date_str: str, wt_results: list[dict]) -> bool:
    """
    UPSERTs only the WaveTrend results for the given date.
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("DELETE FROM scanned_wt_cross WHERE scan_date = ?;", (date_str,))
        insert_query = """
        INSERT INTO scanned_wt_cross (symbol, company_name, cmp, day_change_pct, wt_value, scan_date,
                                     buy_price, exit_price, target_price, confidence, recommendation,
                                     wt2_value, buy_signal, wt_diff, above_20sma, above_50sma, above_200sma, volume,
                                     bullish_divergence)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (symbol, scan_date) DO UPDATE SET
            cmp=EXCLUDED.cmp, day_change_pct=EXCLUDED.day_change_pct, wt_value=EXCLUDED.wt_value,
            buy_price=EXCLUDED.buy_price, exit_price=EXCLUDED.exit_price, target_price=EXCLUDED.target_price,
            confidence=EXCLUDED.confidence, recommendation=EXCLUDED.recommendation,
            wt2_value=EXCLUDED.wt2_value, buy_signal=EXCLUDED.buy_signal, wt_diff=EXCLUDED.wt_diff,
            above_20sma=EXCLUDED.above_20sma, above_50sma=EXCLUDED.above_50sma, above_200sma=EXCLUDED.above_200sma,
            volume=EXCLUDED.volume, bullish_divergence=EXCLUDED.bullish_divergence;
        """
        for r in wt_results:
            cur.execute(insert_query, (
                str(r['symbol']),
                str(r.get('company_name', '')),
                float(r['cmp']),
                float(r.get('day_change_pct', 0.0)),
                float(r.get('wt_value', 0.0)),
                date_str,
                float(r['buy_price']) if r.get('buy_price') is not None else None,
                float(r['exit_price']) if r.get('exit_price') is not None else None,
                float(r['target_price']) if r.get('target_price') is not None else None,
                str(r['confidence']) if r.get('confidence') is not None else None,
                str(r['recommendation']) if r.get('recommendation') is not None else None,
                float(r['wt2_value']) if r.get('wt2_value') is not None else None,
                bool(r.get('buy_signal', False)),
                float(r['wt_diff']) if r.get('wt_diff') is not None else None,
                bool(r.get('above_20sma', False)),
                bool(r.get('above_50sma', False)),
                bool(r.get('above_200sma', False)),
                int(r.get('volume', 0)),
                bool(r.get('bullish_divergence', False)),
            ))
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        print(f"Error saving to scanned_wt_cross: {e}")
        return False
    finally:
        if conn:
            conn.close()

def save_stage2_only(date_str: str, stage2_results: list[dict]) -> bool:
    """
    UPSERTs only the Stage 2 results for the given date.
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("DELETE FROM scanned_stage2 WHERE scan_date = ?;", (date_str,))
        
        insert_query = """
        INSERT INTO scanned_stage2 (symbol, company_name, cmp, buy_price, exit_price, target_price, confidence, 
                                    score, recommendation, historical_high, base_bottom, sma7, extension, rsi, cci, scan_date)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (symbol, scan_date) DO UPDATE SET
            cmp=EXCLUDED.cmp, day_change_pct=EXCLUDED.day_change_pct, wt_value=EXCLUDED.wt_value,
            wt2_value=EXCLUDED.wt2_value, wt_diff=EXCLUDED.wt_diff, buy_signal=EXCLUDED.buy_signal,
            above_20sma=EXCLUDED.above_20sma, above_50sma=EXCLUDED.above_50sma, above_200sma=EXCLUDED.above_200sma;
        """
        for r in stage2_results:
            cur.execute(insert_query, (
                str(r['symbol']),
                str(r.get('company_name', "")),
                float(r['cmp']),
                float(r['buy_price']),
                float(r['exit_price']),
                float(r['target_price']),
                str(r['confidence']),
                float(r['score']),
                str(r['recommendation']),
                float(r['historical_high']),
                float(r['base_bottom']),
                float(r['sma7']),
                float(r['extension']),
                float(r.get('rsi', 0.0)),
                float(r.get('cci', 0.0)),
                date_str
            ))
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        print(f"Error saving stage2 only: {e}")
        return False
    finally:
        if conn:
            conn.close()

def save_scan_results(date_str: str, breakouts: list[dict], squeezes: list[dict], gapups: list[dict], trend_setups: list[dict], wt_cross: list[dict], total_scanned: int, vcs_results: list[dict] = None, vpa_results: list[dict] = None, near_30sma_list: list[dict] = None) -> bool:
    """
    Saves the full market scan results and logs the completion.
    Resilient: each table is committed independently so a bad record in one
    table does not block the scan_logs entry from being written.
    """
    if vcs_results is None:
        vcs_results = []
    if vpa_results is None:
        vpa_results = []
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        
        # Check if existing scan is more complete
        cur.execute("SELECT total_scanned, breakouts_found FROM scan_logs WHERE scan_date = ?;", (date_str,))
        existing_log = cur.fetchone()
        if existing_log and existing_log['total_scanned'] is not None:
            if existing_log['total_scanned'] > total_scanned and (existing_log['breakouts_found'] or 0) > 0 and len(breakouts) == 0:
                print(f"Skipping save: existing scan for {date_str} has {existing_log['total_scanned']} stocks and existing breakouts.")
                return False
        
        # 1. Clean existing records for this date (validate all tables first)
        for tbl in ['scanned_breakouts', 'scanned_squeezes', 'scanned_gapups',
                    'scanned_trend_setups', 'scanned_wt_cross', 'scanned_vcs',
                    'scanned_vpa', 'scanned_near_30sma', 'scan_logs']:
            validate_table(tbl)
            try:
                cur.execute(f"DELETE FROM {tbl} WHERE scan_date = ?;", (date_str,))
            except Exception as _de:
                print(f"Warning: could not delete from {tbl}: {_de}")
        conn.commit()
        
        # 2. Insert new breakouts
        insert_breakout_query = """
        INSERT INTO scanned_breakouts (symbol, company_name, cmp, day_change_pct, today_volume, 
                                      dry_avg_vol, volume_ratio, dry_days_count, dry_spikes, 
                                      market_cap_cr, signal_strength, above_50dma, above_200dma, dry_start_date, 
                                      dry_end_date, scan_date, buy_price, exit_price, target_price, 
                                      confidence, recommendation, setup_type)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (symbol, scan_date) DO UPDATE SET
            cmp=EXCLUDED.cmp, day_change_pct=EXCLUDED.day_change_pct, today_volume=EXCLUDED.today_volume,
            signal_strength=EXCLUDED.signal_strength, buy_price=EXCLUDED.buy_price, exit_price=EXCLUDED.exit_price,
            target_price=EXCLUDED.target_price, confidence=EXCLUDED.confidence, recommendation=EXCLUDED.recommendation,
            setup_type=EXCLUDED.setup_type;
        """
        breakouts_saved = 0
        for r in breakouts:
            try:
                cur.execute(insert_breakout_query, (
                    str(r['symbol']), 
                    str(r.get('company_name', '')), 
                    float(r['cmp']), 
                    float(r['day_change_pct']), 
                    int(r['today_volume']),
                    float(r['dry_avg_vol']), 
                    float(r['volume_ratio']), 
                    int(r['dry_days_count']), 
                    int(r['dry_spikes']),
                    float(r.get('market_cap_cr', 0.0)), 
                    float(r['signal_strength']), 
                    bool(r.get('above_50dma', False)),
                    bool(r.get('above_200dma', False)),
                    safe_date_str(r.get('dry_start_date')), 
                    safe_date_str(r.get('dry_end_date')),
                    date_str,
                    float(r.get('buy_price', 0.0)),
                    float(r.get('exit_price', 0.0)),
                    float(r.get('target_price', 0.0)),
                    str(r.get('confidence', '')),
                    str(r.get('recommendation', '')),
                    str(r.get('setup_type', 'VDU Breakout'))
                ))
                breakouts_saved += 1
            except Exception as _be:
                print(f"Warning: failed to insert breakout {r.get('symbol','?')}: {_be}")
        conn.commit()
            
        # 3. Insert new squeezes (EMA Support)
        insert_squeeze_query = """
        INSERT INTO scanned_ema_support (symbol, company_name, cmp, day_change_pct, setup, 
                                     dist_9ema, dist_21ema, crossover, score,
                                     buy_price, exit_price, target_price, confidence, recommendation, rsi, cci, scan_date)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (symbol, scan_date) DO UPDATE SET
            cmp=EXCLUDED.cmp, day_change_pct=EXCLUDED.day_change_pct, setup=EXCLUDED.setup,
            dist_9ema=EXCLUDED.dist_9ema, dist_21ema=EXCLUDED.dist_21ema, crossover=EXCLUDED.crossover, score=EXCLUDED.score,
            buy_price=EXCLUDED.buy_price, exit_price=EXCLUDED.exit_price, target_price=EXCLUDED.target_price,
            confidence=EXCLUDED.confidence, recommendation=EXCLUDED.recommendation, rsi=EXCLUDED.rsi, cci=EXCLUDED.cci;
        """
        for r in squeezes:
            try:
                cur.execute(insert_squeeze_query, (
                    str(r['symbol']), 
                    str(r.get('company_name', '')), 
                    float(r['cmp']), 
                    float(r.get('day_change_pct', 0.0)),
                    str(r.get('setup', '')),
                    float(r.get('dist_9ema', 0.0)), 
                    float(r.get('dist_21ema', 0.0)), 
                    bool(r.get('crossover', False)), 
                    float(r.get('score', 0.0)), 
                    float(r['buy_price']) if r.get('buy_price') is not None else None,
                    float(r['exit_price']) if r.get('exit_price') is not None else None,
                    float(r['target_price']) if r.get('target_price') is not None else None,
                    str(r['confidence']) if r.get('confidence') is not None else None,
                    str(r['recommendation']) if r.get('recommendation') is not None else None,
                    float(r.get('rsi', 0.0)),
                    float(r.get('cci', 0.0)),
                    date_str
                ))
            except Exception as _se:
                print(f"Warning: failed to insert squeeze {r.get('symbol','?')}: {_se}")
        conn.commit()
            
        # 3.5. Insert new gapups
        insert_gapup_query = """
        INSERT INTO scanned_gapups (symbol, company_name, prev_close, open_price, cmp, gap_pct, volume, 
                                   day_change_pct, scan_date, buy_price, exit_price, target_price, 
                                   confidence, recommendation)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (symbol, scan_date) DO UPDATE SET
            prev_close=EXCLUDED.prev_close, open_price=EXCLUDED.open_price, cmp=EXCLUDED.cmp,
            gap_pct=EXCLUDED.gap_pct, volume=EXCLUDED.volume, day_change_pct=EXCLUDED.day_change_pct,
            buy_price=EXCLUDED.buy_price, exit_price=EXCLUDED.exit_price, target_price=EXCLUDED.target_price,
            confidence=EXCLUDED.confidence, recommendation=EXCLUDED.recommendation;
        """
        for r in gapups:
            try:
                cur.execute(insert_gapup_query, (
                    str(r['symbol']), 
                    str(r.get('company_name', '')), 
                    float(r['prev_close']),
                    float(r['open_price']),
                    float(r['cmp']), 
                    float(r['gap_pct']),
                    int(r['volume']), 
                    float(r['day_change_pct']), 
                    date_str,
                    float(r['buy_price']) if r.get('buy_price') is not None else None,
                    float(r['exit_price']) if r.get('exit_price') is not None else None,
                    float(r['target_price']) if r.get('target_price') is not None else None,
                    str(r['confidence']) if r.get('confidence') is not None else None,
                    str(r['recommendation']) if r.get('recommendation') is not None else None
                ))
            except Exception as _ge:
                print(f"Warning: failed to insert gapup {r.get('symbol','?')}: {_ge}")
        conn.commit()
            
        # 3.8. Insert new trend setups (above_ma, support_ma, crossover_ma)
        insert_trend_query = """
        INSERT INTO scanned_trend_setups (symbol, company_name, cmp, day_change_pct, setup_type, scan_date,
                                         buy_price, exit_price, target_price, confidence, recommendation,
                                         run_up_200, run_up_52w, is_early,
                                         dist_20sma_pct, dist_50sma_pct, dist_65sma_pct, dist_200sma_pct,
                                         passes_daily, passes_weekly, passes_monthly, near_breakout, rsi, cci)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (symbol, setup_type, scan_date) DO UPDATE SET
            passes_daily = excluded.passes_daily,
            passes_weekly = excluded.passes_weekly,
            passes_monthly = excluded.passes_monthly,
            near_breakout = excluded.near_breakout,
            rsi = excluded.rsi,
            cci = excluded.cci;
        """
        trend_saved = 0
        for r in trend_setups:
            try:
                cur.execute(insert_trend_query, (
                    str(r['symbol']),
                    str(r.get('company_name', '')),
                    float(r['cmp']),
                    float(r['day_change_pct']),
                    str(r['setup_type']),
                    date_str,
                    float(r['buy_price']) if r.get('buy_price') is not None else None,
                    float(r['exit_price']) if r.get('exit_price') is not None else None,
                    float(r['target_price']) if r.get('target_price') is not None else None,
                    str(r['confidence']) if r.get('confidence') else None,
                    str(r['recommendation']) if r.get('recommendation') is not None else None,
                    float(r['run_up_200']) if r.get('run_up_200') is not None else None,
                    float(r['run_up_52w']) if r.get('run_up_52w') is not None else None,
                    bool(r['is_early']) if r.get('is_early') is not None else None,
                    float(r['dist_20sma_pct']) if r.get('dist_20sma_pct') is not None else None,
                    float(r['dist_50sma_pct']) if r.get('dist_50sma_pct') is not None else None,
                    float(r['dist_65sma_pct']) if r.get('dist_65sma_pct') is not None else None,
                    float(r['dist_200sma_pct']) if r.get('dist_200sma_pct') is not None else None,
                    bool(r['passes_daily']) if r.get('passes_daily') is not None else None,
                    bool(r['passes_weekly']) if r.get('passes_weekly') is not None else None,
                    bool(r['passes_monthly']) if r.get('passes_monthly') is not None else None,
                    bool(r['near_breakout']) if r.get('near_breakout') is not None else None,
                    float(r.get('rsi', 0.0)),
                    float(r.get('cci', 0.0))
                ))
                trend_saved += 1
            except Exception as _te:
                print(f"Warning: failed to insert trend_setup {r.get('symbol','?')} {r.get('setup_type','?')}: {_te}")
        conn.commit()
 
        # 3.9. Insert new WT Cross setups
        insert_wt_query = """
        INSERT INTO scanned_wt_cross (symbol, company_name, cmp, day_change_pct, wt_value, scan_date,
                                     buy_price, exit_price, target_price, confidence, recommendation,
                                     wt2_value, buy_signal, wt_diff, above_20sma, above_50sma, above_200sma, volume,
                                     bullish_divergence)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (symbol, scan_date) DO UPDATE SET
            above_20sma = excluded.above_20sma,
            above_50sma = excluded.above_50sma,
            bullish_divergence = excluded.bullish_divergence;
        """
        for r in wt_cross:
            try:
                cur.execute(insert_wt_query, (
                    str(r['symbol']),
                    str(r.get('company_name', '')),
                    float(r['cmp']),
                    float(r['day_change_pct']),
                    float(r['wt_value']),
                    date_str,
                    float(r['buy_price']) if r.get('buy_price') is not None else None,
                    float(r['exit_price']) if r.get('exit_price') is not None else None,
                    float(r['target_price']) if r.get('target_price') is not None else None,
                    str(r['confidence']) if r.get('confidence') is not None else None,
                    str(r['recommendation']) if r.get('recommendation') is not None else None,
                    float(r['wt2_value']) if r.get('wt2_value') is not None else None,
                    bool(r.get('buy_signal', False)),
                    float(r['wt_diff']) if r.get('wt_diff') is not None else None,
                    bool(r.get('above_20sma', False)),
                    bool(r.get('above_50sma', False)),
                    bool(r.get('above_200sma', False)),
                    int(r.get('volume', 0)),
                    bool(r.get('bullish_divergence', False)),
                ))
            except Exception as _wte:
                print(f"Warning: failed to insert wt_cross {r.get('symbol','?')}: {_wte}")
        conn.commit()
            
        # 3.10. Insert new VCS setups
        insert_vcs_query = """
        INSERT INTO scanned_vcs (symbol, company_name, cmp, day_change_pct, vcs_score, volume, scan_date,
                                 buy_price, exit_price, target_price, confidence, recommendation)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (symbol, scan_date) DO UPDATE SET
            cmp=EXCLUDED.cmp, day_change_pct=EXCLUDED.day_change_pct, vcs_score=EXCLUDED.vcs_score,
            volume=EXCLUDED.volume, buy_price=EXCLUDED.buy_price, exit_price=EXCLUDED.exit_price,
            target_price=EXCLUDED.target_price, confidence=EXCLUDED.confidence, recommendation=EXCLUDED.recommendation;
        """
        for r in vcs_results:
            try:
                cur.execute(insert_vcs_query, (
                    str(r['symbol']),
                    str(r.get('company_name', '')),
                    float(r['cmp']),
                    float(r['day_change_pct']),
                    float(r['vcs_score']),
                    int(r.get('volume', 0)),
                    date_str,
                    float(r['buy_price']) if r.get('buy_price') is not None else None,
                    float(r['exit_price']) if r.get('exit_price') is not None else None,
                    float(r['target_price']) if r.get('target_price') is not None else None,
                    str(r['confidence']) if r.get('confidence') is not None else None,
                    str(r['recommendation']) if r.get('recommendation') is not None else None
                ))
            except Exception as _vcse:
                print(f"Warning: failed to insert vcs {r.get('symbol','?')}: {_vcse}")
        conn.commit()
            
        # 3.11. Insert new VPA setups
        insert_vpa_query = """
        INSERT INTO scanned_vpa (symbol, company_name, cmp, day_change_pct, volume, vpa_score, 
                                 daily_major, daily_mid, daily_minor, daily_rsi, daily_cci,
                                 daily_major_val, daily_mid_val, daily_minor_val,
                                 weekly_major, weekly_mid, weekly_minor, weekly_rsi, weekly_cci,
                                 weekly_major_val, weekly_mid_val, weekly_minor_val,
                                 monthly_major, monthly_mid, monthly_minor, monthly_rsi, monthly_cci,
                                 monthly_major_val, monthly_mid_val, monthly_minor_val,
                                 scan_date)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (symbol, scan_date) DO UPDATE SET
            cmp=EXCLUDED.cmp, day_change_pct=EXCLUDED.day_change_pct, volume=EXCLUDED.volume,
            vpa_score=EXCLUDED.vpa_score, 
            daily_major=EXCLUDED.daily_major, daily_mid=EXCLUDED.daily_mid, daily_minor=EXCLUDED.daily_minor,
            daily_rsi=EXCLUDED.daily_rsi, daily_cci=EXCLUDED.daily_cci,
            daily_major_val=EXCLUDED.daily_major_val, daily_mid_val=EXCLUDED.daily_mid_val, daily_minor_val=EXCLUDED.daily_minor_val,
            weekly_major=EXCLUDED.weekly_major, weekly_mid=EXCLUDED.weekly_mid, weekly_minor=EXCLUDED.weekly_minor,
            weekly_rsi=EXCLUDED.weekly_rsi, weekly_cci=EXCLUDED.weekly_cci,
            weekly_major_val=EXCLUDED.weekly_major_val, weekly_mid_val=EXCLUDED.weekly_mid_val, weekly_minor_val=EXCLUDED.weekly_minor_val,
            monthly_major=EXCLUDED.monthly_major, monthly_mid=EXCLUDED.monthly_mid, monthly_minor=EXCLUDED.monthly_minor,
            monthly_rsi=EXCLUDED.monthly_rsi, monthly_cci=EXCLUDED.monthly_cci,
            monthly_major_val=EXCLUDED.monthly_major_val, monthly_mid_val=EXCLUDED.monthly_mid_val, monthly_minor_val=EXCLUDED.monthly_minor_val;
        """
        for r in vpa_results:
            try:
                cur.execute(insert_vpa_query, (
                    str(r['symbol']),
                    str(r.get('company_name', '')),
                    float(r['cmp']),
                    float(r['day_change_pct']),
                    int(r.get('volume', 0)),
                    int(r.get('score', 0)),
                    int(r.get('daily', {}).get('major', 0)),
                    int(r.get('daily', {}).get('mid', 0)),
                    int(r.get('daily', {}).get('minor', 0)),
                    float(r.get('daily', {}).get('rsi', 0.0)),
                    float(r.get('daily', {}).get('cci', 0.0)),
                    float(r.get('daily', {}).get('major_val', 0.0)),
                    float(r.get('daily', {}).get('mid_val', 0.0)),
                    float(r.get('daily', {}).get('minor_val', 0.0)),
                    int(r.get('weekly', {}).get('major', 0)),
                    int(r.get('weekly', {}).get('mid', 0)),
                    int(r.get('weekly', {}).get('minor', 0)),
                    float(r.get('weekly', {}).get('rsi', 0.0)),
                    float(r.get('weekly', {}).get('cci', 0.0)),
                    float(r.get('weekly', {}).get('major_val', 0.0)),
                    float(r.get('weekly', {}).get('mid_val', 0.0)),
                    float(r.get('weekly', {}).get('minor_val', 0.0)),
                    int(r.get('monthly', {}).get('major', 0)),
                    int(r.get('monthly', {}).get('mid', 0)),
                    int(r.get('monthly', {}).get('minor', 0)),
                    float(r.get('monthly', {}).get('rsi', 0.0)),
                    float(r.get('monthly', {}).get('cci', 0.0)),
                    float(r.get('monthly', {}).get('major_val', 0.0)),
                    float(r.get('monthly', {}).get('mid_val', 0.0)),
                    float(r.get('monthly', {}).get('minor_val', 0.0)),
                    date_str
                ))
            except Exception as _vpae:
                print(f"Warning: failed to insert vpa {r.get('symbol','?')}: {_vpae}")
        conn.commit()
            
        
        # Insert Near 30 SMA
        if near_30sma_list:
            near_30sma_query = """
            INSERT INTO scanned_near_30sma (symbol, company_name, cmp, day_change_pct, volume, sma30, dist_pct, rsi, cci, scan_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (symbol, scan_date) DO UPDATE SET
                cmp=EXCLUDED.cmp, day_change_pct=EXCLUDED.day_change_pct, volume=EXCLUDED.volume,
                sma30=EXCLUDED.sma30, dist_pct=EXCLUDED.dist_pct, rsi=EXCLUDED.rsi, cci=EXCLUDED.cci
            """
            for r in near_30sma_list:
                try:
                    cur.execute(near_30sma_query, (
                        str(r['symbol']),
                        str(r.get('company_name', '')),
                        float(r['cmp']),
                        float(r['day_change_pct']),
                        int(r.get('volume', 0)),
                        float(r['sma30']),
                        float(r['dist_pct']),
                        float(r.get('rsi', 0.0)),
                        float(r.get('cci', 0.0)),
                        date_str
                    ))
                except Exception as _n30e:
                    print(f"Warning: failed to insert near_30sma {r.get('symbol','?')}: {_n30e}")
            conn.commit()

        # 4. ALWAYS insert execution log — this MUST succeed even if data inserts above had errors
        try:
            cur.execute("""
            INSERT INTO scan_logs (scan_date, total_scanned, breakouts_found, squeezes_found, completed_at)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT (scan_date) DO UPDATE SET
                total_scanned = excluded.total_scanned,
                breakouts_found = excluded.breakouts_found,
                squeezes_found = excluded.squeezes_found,
                completed_at = CURRENT_TIMESTAMP;
            """, (date_str, total_scanned, len(breakouts), len(squeezes)))
            conn.commit()
        except Exception as _loge:
            print(f"CRITICAL: Could not write scan_logs for {date_str}: {_loge}")
        
        cur.close()
        print(f"Cached {len(breakouts)} breakouts, {len(squeezes)} squeezes, {len(gapups)} gapups, {len(trend_setups)} trend setups, {len(wt_cross)} WT Cross setups, {len(vcs_results)} VCS setups, and {len(vpa_results)} VPA setups in DB for {date_str}.")
        return True
    except Exception as e:
        print(f"Error saving daily scan results to database: {e}")
        # Even on total failure, try to write the scan_log so we don't lose the scan record
        try:
            if conn:
                conn.execute("""
                    INSERT INTO scan_logs (scan_date, total_scanned, breakouts_found, squeezes_found)
                    VALUES (?, ?, 0, 0)
                    ON CONFLICT (scan_date) DO UPDATE SET total_scanned = excluded.total_scanned;
                """, (date_str, total_scanned))
                conn.commit()
        except Exception:
            pass
        return False
    finally:
        if conn:
            try:
                conn.autocommit = True
            except Exception:
                pass
            conn.close()


def save_monthly_momentum_results(date_str: str, results: list[dict]) -> bool:
    """
    Saves the Monthly Momentum scan results to PostgreSQL, supporting daily overwrites.
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        
        # 1. Clean existing records for this date
        cur.execute("DELETE FROM scanned_monthly_momentum WHERE scan_date = ?;", (date_str,))
        
        # 2. Insert new results
        insert_query = """
        INSERT INTO scanned_monthly_momentum (
            symbol, company_name, cmp, day_change_pct, ema8, ema12, ema20, roc6, rsi_monthly, 
            volume, vol_sma12, market_cap_cr, momentum_score, buy_price, exit_price, target_price, 
            confidence, recommendation, return_1m, scan_date
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (symbol, scan_date) DO UPDATE SET
            cmp=excluded.cmp, day_change_pct=excluded.day_change_pct, ema8=excluded.ema8,
            ema12=excluded.ema12, ema20=excluded.ema20, roc6=excluded.roc6,
            rsi_monthly=excluded.rsi_monthly, volume=excluded.volume, vol_sma12=excluded.vol_sma12,
            market_cap_cr=excluded.market_cap_cr, momentum_score=excluded.momentum_score,
            buy_price=excluded.buy_price, exit_price=excluded.exit_price, target_price=excluded.target_price,
            confidence=excluded.confidence, recommendation=excluded.recommendation, return_1m=excluded.return_1m;
        """
        for r in results:
            cur.execute(insert_query, (
                str(r['symbol']),
                str(r.get('company_name', '')),
                float(r['cmp']),
                float(r['day_change_pct']),
                float(r['ema8']),
                float(r['ema12']),
                float(r['ema20']),
                float(r['roc6']),
                float(r['rsi_monthly']),
                int(r['volume']),
                float(r['vol_sma12']),
                float(r['market_cap_cr']),
                float(r['momentum_score']),
                float(r['buy_price']) if r.get('buy_price') is not None else None,
                float(r['exit_price']) if r.get('exit_price') is not None else None,
                float(r['target_price']) if r.get('target_price') is not None else None,
                str(r['confidence']) if r.get('confidence') is not None else None,
                str(r['recommendation']) if r.get('recommendation') is not None else None,
                float(r['return_1m']) if r.get('return_1m') is not None else None,
                date_str
            ))
            
        conn.commit()
        cur.close()
        print(f"Cached {len(results)} Monthly Momentum scan results in PostgreSQL for {date_str}.")
        return True
    except Exception as e:
        if conn:
            conn.rollback()
        print(f"Error saving Monthly Momentum results to PostgreSQL: {e}")
        return False
    finally:
        if conn:
            conn.close()

def save_weekly_momentum_results(date_str: str, results: list[dict]) -> bool:
    """
    Saves the Weekly Momentum scan results to PostgreSQL, supporting daily overwrites.
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        
        # 1. Clean existing records for this date
        cur.execute("DELETE FROM scanned_weekly_momentum WHERE scan_date = ?;", (date_str,))
        
        # 2. Insert new results
        insert_query = """
        INSERT INTO scanned_weekly_momentum (
            symbol, company_name, cmp, weekly_chg_pct, prev_close, curr_open, close_sma20, 
            rsi_weekly, cci_weekly, volume, vol_sma20, vol_ratio, market_cap_cr, weekly_score, 
            buy_price, exit_price, target_price, confidence, recommendation, return_1m, scan_date
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (symbol, scan_date) DO UPDATE SET
            cmp=excluded.cmp, weekly_chg_pct=excluded.weekly_chg_pct, prev_close=excluded.prev_close,
            curr_open=excluded.curr_open, close_sma20=excluded.close_sma20,
            rsi_weekly=excluded.rsi_weekly, cci_weekly=excluded.cci_weekly, volume=excluded.volume,
            vol_sma20=excluded.vol_sma20, vol_ratio=excluded.vol_ratio, market_cap_cr=excluded.market_cap_cr,
            weekly_score=excluded.weekly_score, buy_price=excluded.buy_price, exit_price=excluded.exit_price,
            target_price=excluded.target_price, confidence=excluded.confidence, recommendation=excluded.recommendation,
            return_1m=excluded.return_1m;
        """
        for r in results:
            cur.execute(insert_query, (
                str(r['symbol']),
                str(r.get('company_name', '')),
                float(r['cmp']),
                float(r['weekly_chg_pct']),
                float(r['prev_close']),
                float(r['curr_open']),
                float(r['close_sma20']),
                float(r['rsi_weekly']),
                float(r['cci_weekly']),
                int(r['volume']),
                float(r['vol_sma20']),
                float(r['vol_ratio']),
                float(r['market_cap_cr']),
                float(r['weekly_score']),
                float(r['buy_price']) if r.get('buy_price') is not None else None,
                float(r['exit_price']) if r.get('exit_price') is not None else None,
                float(r['target_price']) if r.get('target_price') is not None else None,
                str(r['confidence']) if r.get('confidence') is not None else None,
                str(r['recommendation']) if r.get('recommendation') is not None else None,
                float(r['return_1m']) if r.get('return_1m') is not None else None,
                date_str
            ))
            
        conn.commit()
        cur.close()
        print(f"Cached {len(results)} Weekly Momentum scan results in PostgreSQL for {date_str}.")
        return True
    except Exception as e:
        if conn:
            conn.rollback()
        print(f"Error saving Weekly Momentum results to PostgreSQL: {e}")
        return False
    finally:
        if conn:
            conn.close()

def get_cached_monthly_momentum(date_str: str) -> list[dict]:
    return _get_cached_scan('scanned_monthly_momentum', date_str)

def get_cached_weekly_momentum(date_str: str) -> list[dict]:
    return _get_cached_scan('scanned_weekly_momentum', date_str)

def get_monthly_base_date(year: int, month: int) -> str | None:
    """
    Returns the earliest scan_date in the specified month and year that has cached monthly momentum results.
    """
    import calendar
    start_date = f"{year}-{month:02d}-01"
    _, last_day = calendar.monthrange(year, month)
    end_date = f"{year}-{month:02d}-{last_day:02d}"
    query = """
    SELECT MIN(scan_date) 
    FROM scanned_monthly_momentum 
    WHERE scan_date >= ? AND scan_date <= ?;
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(query, (start_date, end_date))
        row = cur.fetchone()
        cur.close()
        if row and row[0]:
            return row[0].strftime("%Y-%m-%d") if hasattr(row[0], 'strftime') else str(row[0])
        return None
    except Exception as e:
        print(f"Error getting monthly base date from database: {e}")
        return None
    finally:
        if conn:
            conn.close()

def get_weekly_base_date(start_date_str: str, end_date_str: str) -> str | None:
    """
    Returns the earliest scan_date in the specified date range that has cached weekly momentum results.
    """
    query = """
    SELECT MIN(scan_date) 
    FROM scanned_weekly_momentum 
    WHERE scan_date >= ? AND scan_date <= ?;
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(query, (start_date_str, end_date_str))
        row = cur.fetchone()
        cur.close()
        if row and row[0]:
            return row[0].strftime("%Y-%m-%d") if hasattr(row[0], 'strftime') else str(row[0])
        return None
    except Exception as e:
        print(f"Error getting weekly base date from database: {e}")
        return None
    finally:
        if conn:
            conn.close()


def get_frequent_stocks(days_lookback: int = 15) -> list[dict]:
    """
    Retrieves stocks that have been frequently flagged across any scanner
    over the last N distinct scan dates. Compatible with both PostgreSQL and SQLite.
    Uses STRING_AGG for PostgreSQL and GROUP_CONCAT for SQLite.
    Missing tables are handled gracefully by per-table try/except.
    """
    # Step 1: Get recent distinct scan dates (using our resilient helper)
    all_dates = get_available_scan_dates()
    recent_dates = all_dates[:days_lookback]
    if not recent_dates:
        return []

    latest_date = recent_dates[0]  # Most recent date

    # Step 3: Build the per-table scan union — only include tables that exist
    # We build a combined scan list in Python from each table individually
    conn = None
    results = []
    try:
        conn = get_connection()
        cur = conn.cursor()

        # We need a list of placeholders for the IN clause
        if not recent_dates:
            return []
        placeholders = ",".join(["?" for _ in recent_dates])

        # Collect rows from each scanner table individually (resilient to missing tables)
        scan_rows = []  # list of (symbol, scan_date, source, score)

        source_queries = [
            ("scanned_breakouts",       "symbol", "scan_date", "'VDU Breakout'",      "signal_strength"),
            ("scanned_trend_setups",    "symbol", "scan_date", "'Minervini Stage-2'", "0",              "setup_type = 'minervini'"),
            ("scanned_trend_setups",    "symbol", "scan_date", "'20&50 SMA'",         "0",              "setup_type = 'above_ma'"),
            ("scanned_trend_setups",    "symbol", "scan_date", "'65 SMA Support'",    "0",              "setup_type = 'support_ma'"),
            ("scanned_trend_setups",    "symbol", "scan_date", "'50/200 MA Cross'",   "0",              "setup_type = 'crossover_ma'"),
            ("scanned_vcs",             "symbol", "scan_date", "'Dan Zanger VCS'",    "vcs_score"),
            ("scanned_monthly_momentum","symbol", "scan_date", "'Monthly Momentum'",  "momentum_score"),
            ("scanned_stage2",          "symbol", "scan_date", "'Stage-2 Breakout'",  "score"),
            ("scanned_wt_cross",        "symbol", "scan_date", "'WaveTrend Cross'",   "0"),
            ("scanned_vpa",             "symbol", "scan_date", "'VPA Trend'",         "vpa_score"),
            ("scanned_volume_profile",  "symbol", "scan_date", "'Volume Profile'",    "0"),
            ("scanned_support_rsi",     "symbol", "scan_date", "'Support RSI'",       "rsi"),
            ("scanned_weekly_momentum", "symbol", "scan_date", "'Weekly Momentum'",   "weekly_score"),
            ("scanned_gapups",          "symbol", "scan_date", "'Gap-Up'",            "0"),
            ("scanned_ema_support",     "symbol", "scan_date", "'9/21 EMA Support'",  "score"),
            ("scanned_vcp_minervini",   "symbol", "scan_date", "'VCP Minervini'",     "score"),
            ("scanned_hh_hl",           "symbol", "scan_date", "'HH/HL Uptrend'",     "trend_score"),
            ("scanned_near_30sma",      "symbol", "scan_date", "'Near 30 SMA'",        "0"),
            ("scanned_flat_base",       "symbol", "scan_date", "'Flat Base'",          "0"),
            ("scanned_vpa_squeeze",     "symbol", "scan_date", "'VPA Squeeze'",        "0"),
            ("scanned_stage_analysis",  "symbol", "scan_date", "'Stage Analysis'",     "0"),
        ]

        for entry in source_queries:
            table = entry[0]
            sym_col = entry[1]
            date_col = entry[2]
            source_label = entry[3]
            score_col = entry[4]
            extra_where = entry[5] if len(entry) > 5 else None

            where_clause = f"{date_col} IN ({placeholders})"
            if extra_where:
                where_clause += f" AND {extra_where}"

            try:
                # Use explicit aliases so we can do dict-style access on both
                # psycopg2 DictRow (cloud/Neon) AND sqlite3.Row (local fallback).
                # Positional indexing (row[0]) does NOT work on psycopg2 DictRow.
                cur.execute(
                    f"SELECT {sym_col} AS _sym, {date_col} AS _dt, "
                    f"{source_label} AS _src, "
                    f"COALESCE(CAST({score_col} AS FLOAT), 0) AS _sc "
                    f"FROM {table} WHERE {where_clause}",
                    recent_dates
                )
                for row in cur.fetchall():
                    try:
                        row_d = dict(row)
                        sym = row_d.get('_sym') or row_d.get(sym_col, '')
                        dt  = row_d.get('_dt')  or row_d.get(date_col)
                        src = row_d.get('_src') or ''
                        sc  = row_d.get('_sc')
                        sc  = float(sc) if sc is not None else 0.0
                        dt_str = dt.strftime('%Y-%m-%d') if hasattr(dt, 'strftime') else str(dt)
                        scan_rows.append((str(sym), dt_str, str(src), sc))
                    except Exception:
                        pass
            except Exception as tbl_err:
                try:
                    conn.rollback()
                except Exception:
                    pass
                print(f"[get_frequent_stocks] Skipping table {table}: {tbl_err}")

        cur.close()
        conn.close()
        conn = None

        if not scan_rows:
            return []

        # Step 4: Aggregate in Python
        from collections import defaultdict
        sym_data = defaultdict(lambda: {
            'total_appearances': 0,
            'scan_dates': set(),
            'sources': set(),
            'max_score': 0.0,
            'first_seen_date': None,
            'last_seen_date': None,
        })

        for sym, dt_str, src, sc in scan_rows:
            d = sym_data[sym]
            d['total_appearances'] += 1
            d['scan_dates'].add(dt_str)
            d['sources'].add(src)
            d['max_score'] = max(d['max_score'], sc)
            if d['first_seen_date'] is None or dt_str < d['first_seen_date']:
                d['first_seen_date'] = dt_str
            if d['last_seen_date'] is None or dt_str > d['last_seen_date']:
                d['last_seen_date'] = dt_str

        # Filter: prefer >= 2 distinct sources; fall back to >= 1 if nothing qualifies
        filtered = {
            sym: d for sym, d in sym_data.items()
            if len(d['sources']) >= 2
        }
        if not filtered:
            # Relax threshold to 1 source (useful when DB has very few scan dates)
            filtered = dict(sym_data)

        # Sort: new_today first, then by days_appeared desc, total_appearances desc
        def sort_key(item):
            sym, d = item
            is_new = 1 if d['first_seen_date'] == latest_date else 0
            return (-is_new, -len(d['scan_dates']), -d['total_appearances'])

        sorted_items = sorted(filtered.items(), key=sort_key)[:300]

        for sym, d in sorted_items:
            results.append({
                'symbol': sym,
                'total_appearances': d['total_appearances'],
                'days_appeared': len(d['scan_dates']),
                'first_seen_date': d['first_seen_date'] or '',
                'last_seen_date': d['last_seen_date'] or '',
                'strategies': ', '.join(sorted(d['sources'])),
                'max_score': round(d['max_score'], 2),
                'rsi': 0.0,
                'cci': 0.0,
                'is_new_today': d['first_seen_date'] == latest_date,
            })

    except Exception as e:
        print(f"Error loading frequent stocks from database: {e}")
    finally:
        if conn:
            conn.close()
    return results

def get_wt_vp_confluence(date_str: str) -> list[dict]:
    """
    Returns stocks that have BOTH:
      1. A WaveTrend buy signal (buy_signal = TRUE) on the given date
      2. A Volume Profile daily zone of 'Can Buy (Near Support)' on the same date
    Fetches from database by JOINing scanned_wt_cross and scanned_volume_profile.
    """
    query = """
    SELECT
        wt.symbol,
        wt.company_name,
        wt.cmp,
        wt.day_change_pct,
        wt.wt_value,
        wt.wt2_value,
        wt.wt_diff,
        wt.above_20sma,
        wt.above_50sma,
        wt.above_200sma,
        wt.volume,
        wt.buy_price,
        wt.exit_price,
        wt.target_price,
        wt.confidence,
        wt.recommendation,
        vp.daily_zone,
        vp.daily_pos,
        vp.daily_poc,
        vp.daily_val,
        vp.daily_vah
    FROM scanned_wt_cross wt
    INNER JOIN scanned_volume_profile vp
        ON wt.symbol = vp.symbol AND wt.scan_date = vp.scan_date
    WHERE wt.scan_date = ?
      AND wt.buy_signal = TRUE
      AND vp.daily_zone LIKE ?
    ORDER BY wt.wt_value ASC;
    """
    conn = None
    results = []
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(query, (date_str, '%Can Buy%'))
        rows = cur.fetchall()
        cur.close()
        for r in rows:
            r_dict = dict(r)
            r_dict['wt_value'] = float(r_dict.get('wt_value') or 0.0)
            r_dict['wt2_value'] = float(r_dict.get('wt2_value') or 0.0)
            r_dict['wt_diff'] = float(r_dict.get('wt_diff') or 0.0)
            r_dict['above_20sma'] = bool(r_dict.get('above_20sma', False))
            r_dict['above_50sma'] = bool(r_dict.get('above_50sma', False))
            r_dict['above_200sma'] = bool(r_dict.get('above_200sma', False))
            r_dict['volume'] = int(r_dict.get('volume') or 0)
            r_dict['daily_pos'] = float(r_dict.get('daily_pos') or 0.0)
            r_dict['daily_poc'] = float(r_dict.get('daily_poc') or 0.0)
            r_dict['daily_val'] = float(r_dict.get('daily_val') or 0.0)
            r_dict['daily_vah'] = float(r_dict.get('daily_vah') or 0.0)
            results.append(r_dict)
    except Exception as e:
        print(f"Error loading WT+VP confluence from database: {e}")
    finally:
        if conn:
            conn.close()
    return results

def save_support_rsi_only(date_str: str, results: list[dict]) -> bool:
    """
    Saves the Support + RSI Oversold scan results for the given date.
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("DELETE FROM scanned_support_rsi WHERE scan_date = ?;", (date_str,))
        
        insert_query = """
        INSERT INTO scanned_support_rsi (symbol, company_name, cmp, day_change_pct, rsi, cci,
                                         support_price, support_touches, distance_to_support_pct,
                                         above_20sma, above_50sma, above_200sma, volume, score,
                                         buy_price, exit_price, target_price, confidence, recommendation,
                                         market_cap_cr, scan_date)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        for r in results:
            cur.execute(insert_query, (
                str(r['symbol']),
                str(r.get('company_name', '')),
                float(r['cmp']),
                float(r['day_change_pct']),
                float(r['rsi']),
                float(r.get('cci', 0.0)),
                float(r['support_price']),
                int(r['support_touches']),
                float(r['distance_to_support_pct']),
                bool(r.get('above_20sma', False)),
                bool(r.get('above_50sma', False)),
                bool(r.get('above_200sma', False)),
                int(r.get('volume', 0)),
                float(r.get('score', 0.0)),
                float(r['buy_price']) if r.get('buy_price') is not None else None,
                float(r['exit_price']) if r.get('exit_price') is not None else None,
                float(r['target_price']) if r.get('target_price') is not None else None,
                str(r['confidence']) if r.get('confidence') else None,
                str(r['recommendation']) if r.get('recommendation') else None,
                float(r.get('market_cap_cr', 0.0)),
                date_str
            ))
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        print(f"Error saving support RSI results: {e}")
        return False
    finally:
        if conn:
            conn.close()

def get_cached_support_rsi(date_str: str) -> list[dict]:
    return _get_cached_scan('scanned_support_rsi', date_str)


def get_latest_support_rsi() -> tuple[list[dict], str | None]:
    """
    Retrieves the most recent Support + RSI Oversold scan results,
    regardless of date. Returns (results_list, scan_date_str) or ([], None).
    """
    query = """
    SELECT symbol, company_name, cmp, day_change_pct, rsi, cci,
           support_price, support_touches, distance_to_support_pct,
           above_20sma, above_50sma, above_200sma, volume, score,
           buy_price, exit_price, target_price, confidence, recommendation,
           market_cap_cr, scan_date
    FROM scanned_support_rsi
    WHERE scan_date = (SELECT MAX(scan_date) FROM scanned_support_rsi)
    ORDER BY score DESC;
    """
    conn = None
    results = []
    scan_date = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(query)
        rows = cur.fetchall()
        cur.close()
        for r in rows:
            r_dict = dict(r)
            scan_date = r_dict['scan_date'].strftime("%Y-%m-%d") if scan_date is None else scan_date
            r_dict['scan_date'] = r_dict['scan_date'].strftime('%Y-%m-%d') if hasattr(r_dict['scan_date'], 'strftime') else str(r_dict['scan_date'])
            r_dict['rsi'] = float(r_dict.get('rsi') or 0.0)
            r_dict['cci'] = float(r_dict.get('cci') or 0.0)
            r_dict['support_price'] = float(r_dict.get('support_price') or 0.0)
            r_dict['support_touches'] = int(r_dict.get('support_touches') or 0)
            r_dict['distance_to_support_pct'] = float(r_dict.get('distance_to_support_pct') or 0.0)
            r_dict['above_20sma'] = bool(r_dict.get('above_20sma', False))
            r_dict['above_50sma'] = bool(r_dict.get('above_50sma', False))
            r_dict['above_200sma'] = bool(r_dict.get('above_200sma', False))
            r_dict['volume'] = int(r_dict.get('volume') or 0)
            r_dict['score'] = float(r_dict.get('score') or 0.0)
            results.append(r_dict)
    except Exception as e:
        print(f"Error loading latest support RSI from database: {e}")
    finally:
        if conn:
            conn.close()
    return results, scan_date


def get_rsi_oversold(date_str: str, rsi_threshold: float = 35.0) -> list[dict]:
    """
    Finds stocks from scanned_support_rsi (RSI oversold) on the given scan date.
    Computes a score and confidence level based on RSI depth and support touches.
    """
    query = """
    SELECT
        sr.symbol,
        sr.company_name,
        sr.cmp,
        sr.day_change_pct,
        sr.rsi,
        sr.cci,
        sr.support_price,
        sr.support_touches,
        sr.distance_to_support_pct,
        sr.above_200sma,
        sr.volume,
        sr.scan_date
    FROM scanned_support_rsi sr
    WHERE sr.scan_date = ?
      AND sr.rsi <= ?
    ORDER BY sr.rsi ASC;
    """
    conn = None
    results = []
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(query, (date_str, rsi_threshold))
        rows = cur.fetchall()
        cur.close()
        for r in rows:
            r_dict = dict(r)
            r_dict['scan_date'] = r_dict['scan_date'].strftime('%Y-%m-%d') if hasattr(r_dict['scan_date'], 'strftime') else str(r_dict['scan_date'])
            rsi_val = float(r_dict.get('rsi') or 0.0)
            r_dict['rsi'] = rsi_val
            r_dict['cci'] = float(r_dict.get('cci') or 0.0)
            r_dict['support_price'] = float(r_dict.get('support_price') or 0.0)
            r_dict['support_touches'] = int(r_dict.get('support_touches') or 0)
            r_dict['distance_to_support_pct'] = float(r_dict.get('distance_to_support_pct') or 0.0)
            r_dict['above_200sma'] = bool(r_dict.get('above_200sma', False))
            r_dict['volume'] = int(r_dict.get('volume') or 0)

            # Compute score (purely RSI + support touches)
            rsi_bonus = max(0, (rsi_threshold - rsi_val)) * 2.0
            touch_bonus = r_dict['support_touches'] * 10.0
            score = round(rsi_bonus + touch_bonus, 1)
            r_dict['score'] = score

            # Compute confidence
            if rsi_val <= 30 and r_dict['support_touches'] >= 3:
                r_dict['confidence'] = 'High'
            elif rsi_val <= rsi_threshold:
                r_dict['confidence'] = 'Medium'
            else:
                r_dict['confidence'] = 'Low'

            results.append(r_dict)

        # Sort by score descending
        results.sort(key=lambda x: x.get('score', 0), reverse=True)
    except Exception as e:
        print(f"Error loading RSI oversold from database: {e}")
    finally:
        if conn:
            conn.close()
    return results



def save_rsi_wt_combo(date_str: str, results: list[dict]) -> bool:
    """
    Saves the RSI + WaveTrend combo scan results for the given date.
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("DELETE FROM scanned_rsi_wt_combo WHERE scan_date = ?;", (date_str,))

        insert_query = """
        INSERT INTO scanned_rsi_wt_combo (symbol, company_name, cmp, day_change_pct, rsi,
                                          wt_value, wt2_value, wt_diff, buy_signal,
                                          support_price, support_touches, distance_to_support_pct,
                                          above_20sma, above_50sma, above_200sma, volume, score,
                                          confidence, buy_price, exit_price, target_price,
                                          recommendation, scan_date)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        for r in results:
            cur.execute(insert_query, (
                str(r['symbol']),
                str(r.get('company_name', '')),
                float(r.get('cmp', 0)),
                float(r.get('day_change_pct', 0)),
                float(r.get('rsi', 0)),
                float(r.get('wt_value', 0)),
                float(r.get('wt2_value', 0)),
                float(r.get('wt_diff', 0)),
                bool(r.get('buy_signal', False)),
                float(r.get('support_price', 0)) if r.get('support_price') is not None else None,
                int(r.get('support_touches', 0)),
                float(r.get('distance_to_support_pct', 0)),
                bool(r.get('above_20sma', False)),
                bool(r.get('above_50sma', False)),
                bool(r.get('above_200sma', False)),
                int(r.get('volume', 0)),
                float(r.get('score', 0)),
                str(r.get('confidence', 'Low')),
                float(r['buy_price']) if r.get('buy_price') is not None else None,
                float(r['exit_price']) if r.get('exit_price') is not None else None,
                float(r['target_price']) if r.get('target_price') is not None else None,
                str(r.get('recommendation', '')),
                date_str
            ))
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        print(f"Error saving RSI+WT combo results: {e}")
        return False
    finally:
        if conn:
            conn.close()


def get_latest_rsi_wt_combo() -> tuple[list[dict], str | None]:
    """
    Retrieves the most recent RSI + WaveTrend combo results,
    regardless of date. Returns (results_list, scan_date_str) or ([], None).
    """
    query = """
    SELECT symbol, company_name, cmp, day_change_pct, rsi,
           wt_value, wt2_value, wt_diff, buy_signal,
           support_price, support_touches, distance_to_support_pct,
           above_20sma, above_50sma, above_200sma, volume, score,
           confidence, buy_price, exit_price, target_price,
           recommendation, scan_date
    FROM scanned_rsi_wt_combo
    WHERE scan_date = (SELECT MAX(scan_date) FROM scanned_rsi_wt_combo)
    ORDER BY score DESC;
    """
    conn = None
    results = []
    scan_date = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(query)
        rows = cur.fetchall()
        cur.close()
        for r in rows:
            r_dict = dict(r)
            scan_date = r_dict['scan_date'].strftime("%Y-%m-%d") if scan_date is None else scan_date
            r_dict['scan_date'] = r_dict['scan_date'].strftime('%Y-%m-%d') if hasattr(r_dict['scan_date'], 'strftime') else str(r_dict['scan_date'])
            r_dict['rsi'] = float(r_dict.get('rsi') or 0.0)
            r_dict['wt_value'] = float(r_dict.get('wt_value') or 0.0)
            r_dict['wt2_value'] = float(r_dict.get('wt2_value') or 0.0)
            r_dict['wt_diff'] = float(r_dict.get('wt_diff') or 0.0)
            r_dict['buy_signal'] = bool(r_dict.get('buy_signal', False))
            r_dict['support_price'] = float(r_dict.get('support_price') or 0.0)
            r_dict['support_touches'] = int(r_dict.get('support_touches') or 0)
            r_dict['distance_to_support_pct'] = float(r_dict.get('distance_to_support_pct') or 0.0)
            r_dict['above_20sma'] = bool(r_dict.get('above_20sma', False))
            r_dict['above_50sma'] = bool(r_dict.get('above_50sma', False))
            r_dict['above_200sma'] = bool(r_dict.get('above_200sma', False))
            r_dict['volume'] = int(r_dict.get('volume') or 0)
            r_dict['score'] = float(r_dict.get('score') or 0.0)
            results.append(r_dict)
    except Exception as e:
        print(f"Error loading latest RSI+WT combo from database: {e}")
    finally:
        if conn:
            conn.close()
    return results, scan_date

def save_ema_support_only(date_str: str, bb_results: list) -> bool:
    if not bb_results:
        return True
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        for r in bb_results:
            cur.execute("""
                INSERT INTO scanned_ema_support
                (symbol, company_name, cmp, day_change_pct,
                 setup, dist_9ema, dist_21ema, crossover, score,
                 buy_price, exit_price, target_price, confidence, recommendation, rsi, cci, scan_date)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (symbol, scan_date) DO UPDATE SET
                    cmp = EXCLUDED.cmp,
                    day_change_pct = EXCLUDED.day_change_pct,
                    setup = EXCLUDED.setup,
                    dist_9ema = EXCLUDED.dist_9ema,
                    dist_21ema = EXCLUDED.dist_21ema,
                    crossover = EXCLUDED.crossover,
                    score = EXCLUDED.score,
                    buy_price = EXCLUDED.buy_price,
                    exit_price = EXCLUDED.exit_price,
                    target_price = EXCLUDED.target_price,
                    confidence = EXCLUDED.confidence,
                    recommendation = EXCLUDED.recommendation,
                    rsi = EXCLUDED.rsi,
                    cci = EXCLUDED.cci;
            """, (
                str(r['symbol']),
                str(r.get('company_name', '')),
                float(r['cmp']),
                float(r.get('day_change_pct', 0.0)),
                str(r.get('setup', '')),
                float(r.get('dist_9ema', 0.0)),
                float(r.get('dist_21ema', 0.0)),
                bool(r.get('crossover', False)),
                float(r.get('score', 0.0)),
                float(r['buy_price']) if r.get('buy_price') is not None else None,
                float(r['exit_price']) if r.get('exit_price') is not None else None,
                float(r['target_price']) if r.get('target_price') is not None else None,
                str(r.get('confidence', '')),
                str(r.get('recommendation', '')),
                float(r.get('rsi', 0.0)),
                float(r.get('cci', 0.0)),
                date_str
            ))


        conn.commit()
        cur.close()
        return True
    except Exception as e:
        print(f"Error saving BB Squeeze to DB: {e}")
        if conn:
            conn.rollback()
        return False
    finally:
        if conn:
            conn.close()

def get_cached_ema_support(date_str: str) -> list:
    return _get_cached_scan('scanned_ema_support', date_str)


def save_sma_scan_results(date_str: str, trend_setups: list[dict], total_scanned: int) -> bool:
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        
        # 1. Clean existing SMA records for this date only for matching setup types
        setup_types_to_replace = list({str(r['setup_type']) for r in trend_setups if r.get('setup_type')})
        if setup_types_to_replace:
            placeholders = ','.join(['?' for _ in setup_types_to_replace])
            cur.execute(f"DELETE FROM scanned_trend_setups WHERE scan_date = ? AND setup_type IN ({placeholders});", [date_str] + setup_types_to_replace)
        elif not trend_setups:
            cur.execute("DELETE FROM scanned_trend_setups WHERE scan_date = ?;", (date_str,))
        
        # 2. Insert new trend setups
        insert_trend_query = """
        INSERT INTO scanned_trend_setups (symbol, company_name, cmp, day_change_pct, setup_type, scan_date,
                                         buy_price, exit_price, target_price, confidence, recommendation,
                                         run_up_200, run_up_52w, is_early,
                                         dist_20sma_pct, dist_50sma_pct, dist_65sma_pct, dist_200sma_pct,
                                         passes_daily, passes_weekly, passes_monthly, near_breakout, rsi, cci)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (symbol, setup_type, scan_date) DO UPDATE SET
            passes_daily = EXCLUDED.passes_daily,
            passes_weekly = EXCLUDED.passes_weekly,
            passes_monthly = EXCLUDED.passes_monthly,
            near_breakout = EXCLUDED.near_breakout,
            rsi = EXCLUDED.rsi,
            cci = EXCLUDED.cci;
        """
        for r in trend_setups:
            cur.execute(insert_trend_query, (
                str(r['symbol']),
                str(r.get('company_name', '')),
                float(r['cmp']),
                float(r['day_change_pct']),
                str(r['setup_type']),
                date_str,
                float(r['buy_price']) if r.get('buy_price') is not None else None,
                float(r['exit_price']) if r.get('exit_price') is not None else None,
                float(r['target_price']) if r.get('target_price') is not None else None,
                str(r['confidence']) if r.get('confidence') else None,
                str(r['recommendation']) if r.get('recommendation') is not None else None,
                float(r['run_up_200']) if r.get('run_up_200') is not None else None,
                float(r['run_up_52w']) if r.get('run_up_52w') is not None else None,
                bool(r['is_early']) if r.get('is_early') is not None else None,
                float(r['dist_20sma_pct']) if r.get('dist_20sma_pct') is not None else None,
                float(r['dist_50sma_pct']) if r.get('dist_50sma_pct') is not None else None,
                float(r['dist_65sma_pct']) if r.get('dist_65sma_pct') is not None else None,
                float(r['dist_200sma_pct']) if r.get('dist_200sma_pct') is not None else None,
                bool(r['passes_daily']) if r.get('passes_daily') is not None else None,
                bool(r['passes_weekly']) if r.get('passes_weekly') is not None else None,
                bool(r['passes_monthly']) if r.get('passes_monthly') is not None else None,
                bool(r['near_breakout']) if r.get('near_breakout') is not None else None,
                float(r.get('rsi', 0.0)),
                float(r.get('cci', 0.0))
            ))
        
        # 3. Update scan log
        cur.execute("""
            INSERT INTO scan_logs (scan_date, total_scanned, breakouts_found, squeezes_found) 
            VALUES (?, ?, 0, 0)
            ON CONFLICT (scan_date) DO UPDATE SET
                total_scanned = MAX(scan_logs.total_scanned, EXCLUDED.total_scanned),
                completed_at = CURRENT_TIMESTAMP;
        """, (date_str, int(total_scanned)))
        
        conn.commit()
        return True
    except Exception as e:
        print(f"Error saving SMA scan results: {e}")
        if conn:
            conn.rollback()
        return False
    finally:
        if conn:
            conn.close()

def save_stage_analysis_only(date_str: str, results: list[dict]) -> bool:
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        
        cur.execute("DELETE FROM scanned_stage_analysis WHERE scan_date = ?;", (date_str,))
        
        insert_query = """
        INSERT INTO scanned_stage_analysis (symbol, company_name, cmp, stage, score, template_str, sret, lo52, hi52, scan_date)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (symbol, scan_date) DO NOTHING;
        """
        for r in results:
            cur.execute(insert_query, (
                str(r['symbol']),
                str(r.get('company_name', '')),
                float(r['cmp']),
                int(r['stage']),
                int(r['score']),
                str(r['template_str']),
                float(r.get('sret', r.get('sRet', 0.0))),
                float(r['lo52']),
                float(r['hi52']),
                date_str
            ))
            
        conn.commit()
        return True
    except Exception as e:
        print(f"Error saving stage analysis results: {e}")
        if conn:
            conn.rollback()
        return False
    finally:
        if conn:
            conn.close()

def get_cached_stage_analysis(date_str: str) -> list[dict]:
    return _get_cached_scan('scanned_stage_analysis', date_str)



def save_zanger_scan(scan_date: str, timeframe: str, results: list):
    if not results:
        return
        
    # If the results haven't been ranked yet (e.g. missing 'rank' or 'score'), run the ranking logic
    if isinstance(results, list) and len(results) > 0 and 'score' not in results[0]:
        try:
            import pandas as pd
            from zanger_scanner import rank_signals, ZangerConfig
            df = pd.DataFrame(results)
            ranked_df = rank_signals(df, ZangerConfig())
            results = ranked_df.to_dict('records')
        except Exception as e:
            print(f"Error ranking Zanger signals before saving: {e}")

    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        
        insert_query = """
        INSERT INTO scanned_zanger (
            symbol, sector, cmp, setup_type, 
            prior_run_pct, base_depth_pct, breakout_volume_ratio, 
            suggested_stop, risk_pct, scan_date,
            target_price, rank, score, risk_score, volume_score, timeframe,
            confidence_level, breakout_status
        ) VALUES (
            ?, ?, ?, ?, 
            ?, ?, ?, 
            ?, ?, ?,
            ?, ?, ?, ?, ?, ?,
            ?, ?
        ) ON CONFLICT (symbol, scan_date, timeframe) DO UPDATE SET
            cmp = EXCLUDED.cmp,
            setup_type = EXCLUDED.setup_type,
            prior_run_pct = EXCLUDED.prior_run_pct,
            base_depth_pct = EXCLUDED.base_depth_pct,
            breakout_volume_ratio = EXCLUDED.breakout_volume_ratio,
            suggested_stop = EXCLUDED.suggested_stop,
            risk_pct = EXCLUDED.risk_pct,
            target_price = EXCLUDED.target_price,
            rank = EXCLUDED.rank,
            score = EXCLUDED.score,
            risk_score = EXCLUDED.risk_score,
            volume_score = EXCLUDED.volume_score,
            confidence_level = EXCLUDED.confidence_level,
            breakout_status = EXCLUDED.breakout_status
        """
        
        data = []
        for r in results:
            data.append((
                r.get('symbol', ''),
                r.get('sector', ''),
                round(float(r.get('close', 0) or 0), 2),
                r.get('setup_type', ''),
                round(float(r.get('prior_run_pct', 0) or 0), 2) if pd.notna(r.get('prior_run_pct')) else 0,
                round(float(r.get('base_depth_pct', 0) or 0), 2) if pd.notna(r.get('base_depth_pct')) else 0,
                round(float(r.get('breakout_volume_ratio', 0) or 0), 2) if pd.notna(r.get('breakout_volume_ratio')) else 0,
                round(float(r.get('suggested_stop', 0) or 0), 2) if pd.notna(r.get('suggested_stop')) else 0,
                round(float(r.get('risk_pct', 0) or 0), 2) if pd.notna(r.get('risk_pct')) else 0,
                scan_date,
                round(float(r.get('target_price', 0) or 0), 2) if pd.notna(r.get('target_price')) else 0,
                r.get('rank', 0),
                round(float(r.get('score', 0) or 0), 2) if pd.notna(r.get('score')) else 0,
                round(float(r.get('risk_score', 0) or 0), 2) if pd.notna(r.get('risk_score')) else 0,
                round(float(r.get('volume_score', 0) or 0), 2) if pd.notna(r.get('volume_score')) else 0,
                timeframe,
                r.get('confidence_level', ''),
                r.get('breakout_status', '')
            ))
            
        for d in data: cur.execute(insert_query, d)
        conn.commit()
        try:
            print(f" Saved {len(data)} Dan Zanger records to DB for {scan_date} ({timeframe})")
        except UnicodeEncodeError:
            print(f" Saved {len(data)} Dan Zanger records to DB for {scan_date} ({timeframe})")
    except Exception as e:
        print(f"Database error saving Dan Zanger scan: {e}")
    finally:
        if conn:
            conn.close()


def get_cached_zanger(scan_date: str, timeframe: str = 'Daily') -> list:
    return _get_cached_scan('scanned_zanger', scan_date, extra_conditions={'timeframe': timeframe})


# ==============================================================================
# VCP+MINERVINI PERSISTENCE
# ==============================================================================

def save_vcp_minervini_scan(scan_date: str, results: list) -> bool:
    """Save VCP+Minervini scan results to the database."""
    if not results:
        return False
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()

        insert_query = """
        INSERT INTO scanned_vcp_minervini (
            symbol, sector, close, pressure, risk_50d,
            trend_tpr, rs_rating, vcp_status, vcp_range_pct,
            vcp10_status, vcp10_range_pct, vcp15_status, vcp15_range_pct,
            entry_signal, scan_date
        ) VALUES (
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?
        ) ON CONFLICT (symbol, scan_date) DO UPDATE SET
            sector = EXCLUDED.sector,
            close = EXCLUDED.close,
            pressure = EXCLUDED.pressure,
            risk_50d = EXCLUDED.risk_50d,
            trend_tpr = EXCLUDED.trend_tpr,
            rs_rating = EXCLUDED.rs_rating,
            vcp_status = EXCLUDED.vcp_status,
            vcp_range_pct = EXCLUDED.vcp_range_pct,
            vcp10_status = EXCLUDED.vcp10_status,
            vcp10_range_pct = EXCLUDED.vcp10_range_pct,
            vcp15_status = EXCLUDED.vcp15_status,
            vcp15_range_pct = EXCLUDED.vcp15_range_pct,
            entry_signal = EXCLUDED.entry_signal
        """

        data = []
        for r in results:
            data.append((
                r.get('symbol', ''),
                r.get('Sector', r.get('sector', '')),
                r.get('close', 0),
                r.get('Pressure', r.get('pressure', '')),
                r.get('Risk (50d)', r.get('risk_50d', '')),
                r.get('Trend (TPR)', r.get('trend_tpr', '')),
                r.get('RS Rating', r.get('rs_rating', 0)),
                r.get('VCP (5d)', r.get('vcp_status', '')),
                r.get('VCP range %', r.get('vcp_range_pct', 0)),
                r.get('VCP (10d)', ''),
                r.get('VCP 10d range %', 0),
                r.get('VCP (15d)', ''),
                r.get('VCP 15d range %', 0),
                r.get('Entry Signal', r.get('entry_signal', '')),
                scan_date
            ))

        for d in data: cur.execute(insert_query, d)
        conn.commit()
        print(f"Saved {len(data)} VCP+Minervini records to DB for {scan_date}")
        return True
    except Exception as e:
        print(f"Database error saving VCP+Minervini scan: {e}")
        return False
    finally:
        if conn:
            conn.close()


def get_cached_vcp_minervini(scan_date: str) -> list:
    return _get_cached_scan('scanned_vcp_minervini', scan_date)


def get_vcp_minervini_scan_dates() -> list[str]:
    """Get list of available VCP+Minervini scan dates, most recent first."""
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT DISTINCT scan_date FROM scanned_vcp_minervini
            ORDER BY scan_date DESC LIMIT 30
        """)
        rows = cur.fetchall()
        return [str(r[0]) for r in rows]
    except Exception as e:
        print(f"Error fetching VCP+Minervini scan dates: {e}")
        return []
    finally:
        if conn:
            conn.close()



def get_latest_date_ohlcv(symbol: str) -> str | None:
    conn = get_connection()
    try:
        cur = conn.cursor()
        sym_clean = symbol.strip().upper()
        sym_ns = sym_clean if sym_clean.endswith(".NS") else f"{sym_clean}.NS"
        cur.execute("SELECT MAX(date) FROM ohlcv_daily WHERE symbol IN (?, ?);", (sym_clean, sym_ns))
        row = cur.fetchone()
        if row and row[0]:
            val = row[0]
            # SQLite stores dates as TEXT strings — return directly
            # If somehow it comes back as a datetime object, format it
            if isinstance(val, str):
                return val[:10]  # Trim to YYYY-MM-DD if any time portion present
            return val.strftime('%Y-%m-%d')
        return None
    except Exception as e:
        print(f"Error getting latest date for {symbol}: {e}")
        return None
    finally:
        if conn:
            conn.close()

def get_historical_data_ohlcv(symbol: str, limit: int = 1100) -> pd.DataFrame | None:
    conn = get_connection()
    try:
        sym_clean = symbol.strip().upper()
        sym_ns = sym_clean if sym_clean.endswith(".NS") else f"{sym_clean}.NS"
        query = """
            SELECT date, open, high, low, close, volume 
            FROM ohlcv_daily 
            WHERE symbol IN (?, ?) 
            ORDER BY date DESC
            LIMIT ?
        """
        df = pd.read_sql_query(query, conn, params=(sym_clean, sym_ns, limit))
        if df.empty:
            return None
        
        # Standardize column names to TitleCase regardless of DB engine
        df.rename(columns={
            'date': 'Date', 'open': 'Open', 'high': 'High',
            'low': 'Low', 'close': 'Close', 'volume': 'Volume'
        }, inplace=True)
        col_map = {c: c.capitalize() for c in df.columns}
        df.rename(columns=col_map, inplace=True)
        
        # Reverse to get chronological order (oldest to newest)
        df = df.iloc[::-1].reset_index(drop=True)
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
        return df
    except Exception as e:
        print(f"Error reading from ohlcv_daily for {symbol}: {e}")
        return None
    finally:
        if conn:
            conn.close()

def save_data_ohlcv(symbol: str, df: pd.DataFrame):
    if df is None or df.empty:
        return
        
    conn = get_connection()
    try:
        df_to_save = df.copy()
        col_map = {c: c.lower() for c in df_to_save.columns}
        df_to_save.rename(columns=col_map, inplace=True)
        
        if 'date' not in df_to_save.columns:
            if df_to_save.index.name == 'Date' or df_to_save.index.name == 'date':
                df_to_save = df_to_save.reset_index()
                df_to_save.rename(columns={'index': 'date', 'Date': 'date'}, inplace=True)
            else:
                return
                
        df_to_save['date'] = pd.to_datetime(df_to_save['date']).dt.strftime('%Y-%m-%d')
        df_to_save['symbol'] = symbol.strip().upper()
        
        req_cols = ['symbol', 'date', 'open', 'high', 'low', 'close', 'volume']
        for col in req_cols:
            if col not in df_to_save.columns:
                df_to_save[col] = None
                
        # Drop duplicates and replace NaN with None for psycopg2
        df_to_save = df_to_save.drop_duplicates(subset=['symbol', 'date'], keep='last')
        df_to_save = df_to_save[req_cols]
        df_to_save = df_to_save.replace({np.nan: None})
        
        # IMPORTANT: Cast to Python native types to prevent numpy int64/float64 from being
        # stored as blobs in SQLite when using executemany with numpy recarray.
        # to_records() returns numpy types which sqlite3 treats as blobs unless explicitly cast.
        numeric_cols = ['open', 'high', 'low', 'close', 'volume']
        for nc in numeric_cols:
            if nc in df_to_save.columns:
                df_to_save[nc] = pd.to_numeric(df_to_save[nc], errors='coerce')
        
        # Use itertuples for safe Python-native type conversion
        data_tuples = [
            (
                str(row.symbol),
                str(row.date),
                float(row.open) if row.open is not None and str(row.open) != 'nan' else None,
                float(row.high) if row.high is not None and str(row.high) != 'nan' else None,
                float(row.low) if row.low is not None and str(row.low) != 'nan' else None,
                float(row.close) if row.close is not None and str(row.close) != 'nan' else None,
                int(row.volume) if row.volume is not None and str(row.volume) != 'nan' else None,
            )
            for row in df_to_save.itertuples(index=False)
        ]
        
        query = """
            INSERT INTO ohlcv_daily (symbol, date, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (symbol, date) DO UPDATE SET
                open = EXCLUDED.open,
                high = EXCLUDED.high,
                low = EXCLUDED.low,
                close = EXCLUDED.close,
                volume = EXCLUDED.volume;
        """
        cur = conn.cursor()
        execute_values(cur, query, data_tuples, page_size=5000)
        conn.commit()
        cur.close()
    except Exception as e:
        print(f"Error saving data to ohlcv_daily for {symbol}: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            conn.close()

def prune_old_data_ohlcv(days: int = 5):
    conn = get_connection()
    try:
        cur = conn.cursor()
        
        # Prune main historical data table which takes the most space
        cur.execute(f"DELETE FROM historical_ohlcv WHERE date < CURRENT_DATE - INTERVAL '{days} days';")
        
        # Prune daily OHLCV just in case
        cur.execute(f"DELETE FROM ohlcv_daily WHERE date < CURRENT_DATE - INTERVAL '{days} days';")
        
        # Prune all scan tables
        scan_tables = [
            "scanned_breakouts", "scanned_squeezes", "scanned_gapups", "scanned_trend_setups",
            "scanned_wt_cross", "scanned_monthly_momentum", "scanned_weekly_momentum",
            "scanned_vcs", "scanned_vpa", "scanned_stage2", "scanned_volume_profile",
            "scanned_stage_analysis", "scanned_support_rsi", "scanned_rsi_wt_combo",
            "scanned_zanger", "scanned_ema_support", "scanned_vcp_minervini",
            "scan_logs"
        ]

        for table in scan_tables:
            validate_table(table)
            try:
                cur.execute(f"DELETE FROM {table} WHERE scan_date < CURRENT_DATE - INTERVAL '{days} days';")
            except Exception as e:
                print(f"Error pruning {table}: {e}")
                conn.rollback() # Rollback if table doesn't have scan_date or doesn't exist
                continue

        # Prune AI chart patterns
        try:
            cur.execute(f"DELETE FROM ai_chart_patterns WHERE analyzed_date < CURRENT_DATE - INTERVAL '{days} days';")
        except Exception:
            conn.rollback()
            pass
            
        conn.commit()
        print(f"Pruned historical_ohlcv and scan tables older than {days} days.")
    except Exception as e:
        print(f"Error pruning OHLCV data: {e}")
    finally:
        if conn:
            conn.close()


def get_cached_near_30sma(date_str: str) -> list[dict]:
    return _get_cached_scan('scanned_near_30sma', date_str)

def get_cached_near_30sma_weekly(date_str: str) -> list[dict]:
    return _get_cached_scan('scanned_near_30sma_weekly', date_str)

def get_cached_near_30sma_monthly(date_str: str) -> list[dict]:
    return _get_cached_scan('scanned_near_30sma_monthly', date_str)



def save_near_30sma_only(date_str: str, near_30sma_results: list[dict]) -> bool:
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("DELETE FROM scanned_near_30sma WHERE scan_date = ?;", (date_str,))
        
        insert_query = """
        INSERT INTO scanned_near_30sma (symbol, company_name, cmp, day_change_pct, volume, sma30, dist_pct, rsi, cci, scan_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (symbol, scan_date) DO UPDATE SET
                cmp=EXCLUDED.cmp, day_change_pct=EXCLUDED.day_change_pct, volume=EXCLUDED.volume,
                sma30=EXCLUDED.sma30, dist_pct=EXCLUDED.dist_pct, rsi=EXCLUDED.rsi, cci=EXCLUDED.cci;
        """
        
        for r in near_30sma_results:
            cur.execute(insert_query, (
                r.get('symbol', ''),
                r.get('company_name', ''),
                float(r.get('cmp', 0.0)),
                float(r.get('day_change_pct', 0.0)),
                int(r.get('volume', 0)),
                float(r.get('sma30', 0.0)),
                float(r.get('dist_pct', 0.0)),
                float(r.get('rsi', 0.0)),
                float(r.get('cci', 0.0)),
                date_str
            ))
            
        conn.commit()
        return True
    except Exception as e:
        print(f"Error saving near 30 SMA only: {e}")
        if conn: conn.rollback()
        return False
    finally:
        if conn: conn.close()


def save_near_30sma_weekly_only(date_str, near_30sma_list):
    conn = get_connection()
    if not conn:
        return False
    try:
        cur = conn.cursor()
        query = """
            INSERT INTO scanned_near_30sma_weekly (symbol, company_name, cmp, day_change_pct, volume, sma30, dist_pct, rsi, cci, scan_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (symbol, scan_date) DO UPDATE SET
                cmp = EXCLUDED.cmp,
                day_change_pct = EXCLUDED.day_change_pct,
                volume = EXCLUDED.volume,
                sma30 = EXCLUDED.sma30,
                dist_pct = EXCLUDED.dist_pct,
                rsi = EXCLUDED.rsi,
                cci = EXCLUDED.cci;
        """
        for r in near_30sma_list:
            cur.execute(query, (
                str(r['symbol']),
                str(r.get('company_name', '')),
                float(r['cmp']),
                float(r['day_change_pct']),
                int(r.get('volume', 0)),
                float(r['sma30']),
                float(r['dist_pct']),
                float(r.get('rsi', 0.0)),
                float(r.get('cci', 0.0)),
                date_str
            ))
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        print(f"Error saving Weekly Near 30SMA: {e}")
        return False
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# HIGHER HIGH & HIGHER LOW (HH/HL) UPTREND SCANNER
# ─────────────────────────────────────────────────────────────────────────────

def get_cached_hh_hl(date_str: str) -> list[dict]:
    return _get_cached_scan('scanned_hh_hl', date_str)


def get_cached_hh_hl_weekly(date_str: str) -> list[dict]:
    return _get_cached_scan('scanned_hh_hl_weekly', date_str)


def save_hh_hl_only(date_str: str, hh_hl_results: list[dict]) -> bool:
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("DELETE FROM scanned_hh_hl WHERE scan_date = ?;", (date_str,))

        insert_query = """
        INSERT INTO scanned_hh_hl (
            symbol, company_name, cmp, day_change_pct, volume, vol_ratio,
            setup_tag, setup_desc, hh_count, hl_count,
            last_swing_high, last_sh_date, last_sh_bars_ago,
            last_swing_low, last_sl_date, last_sl_bars_ago,
            dist_to_sh_pct, dist_to_sl_pct,
            entry, stop_loss, target1, target2, risk_pct, adx, weekly_confirmed,
            uptrend_days, uptrend_bars, uptrend_start_date,
            sma20, sma50, sma200, ma_alignment, rsi, trend_score,
            swing_highs_json, swing_lows_json, scan_date
        ) VALUES (
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?,
            ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?
        )
        ON CONFLICT (symbol, scan_date) DO UPDATE SET
            cmp=EXCLUDED.cmp, day_change_pct=EXCLUDED.day_change_pct,
            volume=EXCLUDED.volume, vol_ratio=EXCLUDED.vol_ratio,
            setup_tag=EXCLUDED.setup_tag, setup_desc=EXCLUDED.setup_desc,
            hh_count=EXCLUDED.hh_count, hl_count=EXCLUDED.hl_count,
            last_swing_high=EXCLUDED.last_swing_high, last_sh_date=EXCLUDED.last_sh_date,
            last_sh_bars_ago=EXCLUDED.last_sh_bars_ago,
            last_swing_low=EXCLUDED.last_swing_low, last_sl_date=EXCLUDED.last_sl_date,
            last_sl_bars_ago=EXCLUDED.last_sl_bars_ago,
            dist_to_sh_pct=EXCLUDED.dist_to_sh_pct, dist_to_sl_pct=EXCLUDED.dist_to_sl_pct,
            entry=EXCLUDED.entry, stop_loss=EXCLUDED.stop_loss,
            target1=EXCLUDED.target1, target2=EXCLUDED.target2,
            risk_pct=EXCLUDED.risk_pct, adx=EXCLUDED.adx, weekly_confirmed=EXCLUDED.weekly_confirmed,
            uptrend_days=EXCLUDED.uptrend_days, uptrend_bars=EXCLUDED.uptrend_bars,
            uptrend_start_date=EXCLUDED.uptrend_start_date,
            sma20=EXCLUDED.sma20, sma50=EXCLUDED.sma50, sma200=EXCLUDED.sma200,
            ma_alignment=EXCLUDED.ma_alignment, rsi=EXCLUDED.rsi, trend_score=EXCLUDED.trend_score,
            swing_highs_json=EXCLUDED.swing_highs_json, swing_lows_json=EXCLUDED.swing_lows_json;
        """

        for r in hh_hl_results:
            cur.execute(insert_query, (
                str(r.get('symbol', '')),
                str(r.get('company_name', '')),
                float(r.get('cmp', 0.0)),
                float(r.get('day_change_pct', 0.0)),
                int(r.get('volume', 0)),
                float(r.get('vol_ratio', 1.0)),
                str(r.get('setup_tag', '')),
                str(r.get('setup_desc', '')),
                int(r.get('hh_count', 0)),
                int(r.get('hl_count', 0)),
                float(r.get('last_swing_high', 0.0)),
                str(r.get('last_sh_date', '')),
                int(r.get('last_sh_bars_ago', 0)),
                float(r.get('last_swing_low', 0.0)),
                str(r.get('last_sl_date', '')),
                int(r.get('last_sl_bars_ago', 0)),
                float(r.get('dist_to_sh_pct', 0.0)),
                float(r.get('dist_to_sl_pct', 0.0)),
                float(r.get('entry', r.get('cmp', 0.0))),
                float(r.get('stop_loss', 0.0)),
                float(r.get('target1', 0.0)),
                float(r.get('target2', 0.0)),
                float(r.get('risk_pct', 0.0)),
                float(r.get('adx', 20.0)),
                bool(r.get('weekly_confirmed', False)),
                int(r.get('uptrend_days', 0)),
                int(r.get('uptrend_bars', 0)),
                str(r.get('uptrend_start_date', '')),
                float(r.get('sma20', 0.0)),
                float(r.get('sma50', 0.0)),
                float(r.get('sma200', 0.0)),
                str(r.get('ma_alignment', '')),
                float(r.get('rsi', 0.0)),
                int(r.get('trend_score', 0)),
                str(r.get('swing_highs_json', '[]')),
                str(r.get('swing_lows_json', '[]')),
                date_str
            ))

        conn.commit()
        return True
    except Exception as e:
        print(f"Error saving HH/HL Uptrend scan results: {e}")
        if conn:
            conn.rollback()
        return False
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def save_hh_hl_weekly_only(date_str: str, hh_hl_weekly_results: list[dict]) -> bool:
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("DELETE FROM scanned_hh_hl_weekly WHERE scan_date = ?;", (date_str,))

        insert_query = """
        INSERT INTO scanned_hh_hl_weekly (
            symbol, company_name, cmp, day_change_pct, volume, vol_ratio,
            setup_tag, setup_desc, hh_count, hl_count,
            last_swing_high, last_sh_date, last_sh_bars_ago,
            last_swing_low, last_sl_date, last_sl_bars_ago,
            dist_to_sh_pct, dist_to_sl_pct,
            entry, stop_loss, target1, target2, risk_pct, adx, weekly_confirmed,
            uptrend_days, uptrend_bars, uptrend_start_date,
            sma20, sma50, sma200, ma_alignment, rsi, trend_score,
            swing_highs_json, swing_lows_json, scan_date
        ) VALUES (
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?,
            ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?
        )
        ON CONFLICT (symbol, scan_date) DO UPDATE SET
            cmp=EXCLUDED.cmp, day_change_pct=EXCLUDED.day_change_pct,
            volume=EXCLUDED.volume, vol_ratio=EXCLUDED.vol_ratio,
            setup_tag=EXCLUDED.setup_tag, setup_desc=EXCLUDED.setup_desc,
            hh_count=EXCLUDED.hh_count, hl_count=EXCLUDED.hl_count,
            last_swing_high=EXCLUDED.last_swing_high, last_sh_date=EXCLUDED.last_sh_date,
            last_sh_bars_ago=EXCLUDED.last_sh_bars_ago,
            last_swing_low=EXCLUDED.last_swing_low, last_sl_date=EXCLUDED.last_sl_date,
            last_sl_bars_ago=EXCLUDED.last_sl_bars_ago,
            dist_to_sh_pct=EXCLUDED.dist_to_sh_pct, dist_to_sl_pct=EXCLUDED.dist_to_sl_pct,
            entry=EXCLUDED.entry, stop_loss=EXCLUDED.stop_loss,
            target1=EXCLUDED.target1, target2=EXCLUDED.target2,
            risk_pct=EXCLUDED.risk_pct, adx=EXCLUDED.adx, weekly_confirmed=EXCLUDED.weekly_confirmed,
            uptrend_days=EXCLUDED.uptrend_days, uptrend_bars=EXCLUDED.uptrend_bars,
            uptrend_start_date=EXCLUDED.uptrend_start_date,
            sma20=EXCLUDED.sma20, sma50=EXCLUDED.sma50, sma200=EXCLUDED.sma200,
            ma_alignment=EXCLUDED.ma_alignment, rsi=EXCLUDED.rsi, trend_score=EXCLUDED.trend_score,
            swing_highs_json=EXCLUDED.swing_highs_json, swing_lows_json=EXCLUDED.swing_lows_json;
        """

        for r in hh_hl_weekly_results:
            cur.execute(insert_query, (
                str(r.get('symbol', '')),
                str(r.get('company_name', '')),
                float(r.get('cmp', 0.0)),
                float(r.get('day_change_pct', 0.0)),
                int(r.get('volume', 0)),
                float(r.get('vol_ratio', 1.0)),
                str(r.get('setup_tag', '')),
                str(r.get('setup_desc', '')),
                int(r.get('hh_count', 0)),
                int(r.get('hl_count', 0)),
                float(r.get('last_swing_high', 0.0)),
                str(r.get('last_sh_date', '')),
                int(r.get('last_sh_bars_ago', 0)),
                float(r.get('last_swing_low', 0.0)),
                str(r.get('last_sl_date', '')),
                int(r.get('last_sl_bars_ago', 0)),
                float(r.get('dist_to_sh_pct', 0.0)),
                float(r.get('dist_to_sl_pct', 0.0)),
                float(r.get('entry', r.get('cmp', 0.0))),
                float(r.get('stop_loss', 0.0)),
                float(r.get('target1', 0.0)),
                float(r.get('target2', 0.0)),
                float(r.get('risk_pct', 0.0)),
                float(r.get('adx', 20.0)),
                bool(r.get('weekly_confirmed', False)),
                int(r.get('uptrend_days', 0)),
                int(r.get('uptrend_bars', 0)),
                str(r.get('uptrend_start_date', '')),
                float(r.get('sma20', 0.0)),
                float(r.get('sma50', 0.0)),
                float(r.get('sma200', 0.0)),
                str(r.get('ma_alignment', '')),
                float(r.get('rsi', 0.0)),
                int(r.get('trend_score', 0)),
                str(r.get('swing_highs_json', '[]')),
                str(r.get('swing_lows_json', '[]')),
                date_str
            ))

        conn.commit()
        return True
    except Exception as e:
        print(f"Error saving Weekly HH/HL Uptrend scan results: {e}")
        if conn:
            conn.rollback()
        return False
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def get_hh_hl_scan_streaks() -> dict[str, int]:
    """
    Returns a dict mapping symbol -> count of distinct scan dates in scanned_hh_hl.
    Indicates how many daily scan sessions this stock has consistently qualified in pure uptrend.
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("SELECT symbol, COUNT(DISTINCT scan_date) FROM scanned_hh_hl GROUP BY symbol;")
        rows = cur.fetchall()
        return {r[0]: int(r[1]) for r in rows}
    except Exception as e:
        print(f"Error fetching HH/HL scan streaks: {e}")
        return {}
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# PVA MATRIX — Persistent All-Up Leaders & Dip Candidates
# ─────────────────────────────────────────────────────────────────────────────

def get_pva_persistent_leaders(min_days: int = 2, limit: int = 40) -> list[dict]:
    """
    Return stocks that have appeared with daily_minor=1 AND daily_mid=1 AND
    daily_major=1 (all three timeframes Up) across multiple distinct scan dates.

    Returns a list of dicts with keys:
        symbol, company_name, days_all_up, latest_cmp, last_seen,
        avg_score, latest_chg
    Ordered by days_all_up DESC, avg_score DESC.
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        # PostgreSQL path
        if isinstance(conn, PostgresConnectionWrapper):
            cur.execute(
                """
                SELECT
                    symbol,
                    company_name,
                    COUNT(DISTINCT scan_date)                AS days_all_up,
                    MAX(cmp)                                 AS latest_cmp,
                    MAX(scan_date)                           AS last_seen,
                    ROUND(AVG(vpa_score)::numeric, 1)        AS avg_score,
                    MAX(day_change_pct)                      AS latest_chg
                FROM scanned_vpa
                WHERE daily_minor = 1
                  AND daily_mid   = 1
                  AND daily_major = 1
                GROUP BY symbol, company_name
                HAVING COUNT(DISTINCT scan_date) >= %s
                ORDER BY days_all_up DESC, avg_score DESC
                LIMIT %s
                """,
                (min_days, limit),
            )
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, row)) for row in cur.fetchall()]
        else:
            # SQLite fallback
            cur.execute(
                """
                SELECT
                    symbol,
                    company_name,
                    COUNT(DISTINCT scan_date) AS days_all_up,
                    MAX(cmp)                  AS latest_cmp,
                    MAX(scan_date)            AS last_seen,
                    ROUND(AVG(vpa_score), 1)  AS avg_score,
                    MAX(day_change_pct)       AS latest_chg
                FROM scanned_vpa
                WHERE daily_minor = 1
                  AND daily_mid   = 1
                  AND daily_major = 1
                GROUP BY symbol, company_name
                HAVING COUNT(DISTINCT scan_date) >= ?
                ORDER BY days_all_up DESC, avg_score DESC
                LIMIT ?
                """,
                (min_days, limit),
            )
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, row)) for row in cur.fetchall()]
        cur.close()
        # Normalise numeric fields
        for r in rows:
            r['days_all_up']  = int(r.get('days_all_up') or 0)
            r['latest_cmp']   = float(r.get('latest_cmp') or 0)
            r['avg_score']    = float(r.get('avg_score') or 0)
            r['latest_chg']   = float(r.get('latest_chg') or 0)
            r['last_seen']    = str(r.get('last_seen') or '')
        return rows
    except Exception as e:
        print(f"Error in get_pva_persistent_leaders: {e}")
        return []
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def get_pva_dip_candidates(min_streak_days: int = 3) -> list[dict]:
    """
    Stocks that have been persistently All-Up for >= min_streak_days sessions
    but whose LATEST scan shows day_change_pct < -1.5 — potential buy-the-dip
    setups where institutional trend is intact but short-term price pulled back.

    Returns list of dicts: symbol, company_name, cmp, day_change_pct,
                           vpa_score, scan_date, streak_days
    Ordered by day_change_pct ASC (biggest dip first).
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        if isinstance(conn, PostgresConnectionWrapper):
            cur.execute(
                """
                WITH streakers AS (
                    SELECT symbol, COUNT(DISTINCT scan_date) AS streak_days
                    FROM scanned_vpa
                    WHERE daily_minor = 1 AND daily_mid = 1 AND daily_major = 1
                    GROUP BY symbol
                    HAVING COUNT(DISTINCT scan_date) >= %s
                ),
                latest AS (
                    SELECT symbol, company_name, cmp, day_change_pct, vpa_score, scan_date
                    FROM scanned_vpa
                    WHERE scan_date = (SELECT MAX(scan_date) FROM scanned_vpa)
                )
                SELECT l.symbol, l.company_name, l.cmp, l.day_change_pct,
                       l.vpa_score, l.scan_date, s.streak_days
                FROM latest l
                JOIN streakers s ON s.symbol = l.symbol
                WHERE l.day_change_pct < -1.5
                ORDER BY l.day_change_pct ASC
                """,
                (min_streak_days,),
            )
        else:
            cur.execute(
                """
                WITH streakers AS (
                    SELECT symbol, COUNT(DISTINCT scan_date) AS streak_days
                    FROM scanned_vpa
                    WHERE daily_minor = 1 AND daily_mid = 1 AND daily_major = 1
                    GROUP BY symbol
                    HAVING COUNT(DISTINCT scan_date) >= ?
                ),
                latest AS (
                    SELECT symbol, company_name, cmp, day_change_pct, vpa_score, scan_date
                    FROM scanned_vpa
                    WHERE scan_date = (SELECT MAX(scan_date) FROM scanned_vpa)
                )
                SELECT l.symbol, l.company_name, l.cmp, l.day_change_pct,
                       l.vpa_score, l.scan_date, s.streak_days
                FROM latest l
                JOIN streakers s ON s.symbol = l.symbol
                WHERE l.day_change_pct < -1.5
                ORDER BY l.day_change_pct ASC
                """,
                (min_streak_days,),
            )
        cols = [d[0] for d in cur.description]
        rows = [dict(zip(cols, row)) for row in cur.fetchall()]
        cur.close()
        for r in rows:
            r['cmp']           = float(r.get('cmp') or 0)
            r['day_change_pct'] = float(r.get('day_change_pct') or 0)
            r['vpa_score']     = float(r.get('vpa_score') or 0)
            r['streak_days']   = int(r.get('streak_days') or 0)
        return rows
    except Exception as e:
        print(f"Error in get_pva_dip_candidates: {e}")
        return []
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def save_breadth_clusters(scan_date: str, as_of: str, clusters: list[dict], all_leaders: dict) -> bool:
    """Saves a daily breadth cluster snapshot (clusters and active leading stocks)."""
    conn = None
    try:
        import json
        conn = get_connection()
        cur = conn.cursor()
        clusters_json = json.dumps(clusters)
        leaders_json = json.dumps(all_leaders)
        upsert_query = """
        INSERT INTO scanned_breadth_clusters (scan_date, as_of, clusters_json, all_leaders_json)
        VALUES (?, ?, ?, ?)
        ON CONFLICT (scan_date) DO UPDATE SET
            as_of = EXCLUDED.as_of,
            clusters_json = EXCLUDED.clusters_json,
            all_leaders_json = EXCLUDED.all_leaders_json,
            created_at = CURRENT_TIMESTAMP;
        """
        cur.execute(upsert_query, (scan_date, as_of, clusters_json, leaders_json))
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        print(f"Error saving breadth clusters: {e}")
        return False
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def get_latest_breadth_clusters(limit: int = 2) -> list[dict]:
    """Retrieves the most recent breadth cluster snapshots ordered by scan_date desc."""
    conn = None
    try:
        import json
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(
            "SELECT scan_date, as_of, clusters_json, all_leaders_json, created_at "
            "FROM scanned_breadth_clusters ORDER BY scan_date DESC LIMIT ?;",
            (limit,)
        )
        rows = cur.fetchall()
        cur.close()
        results = []
        for r in rows:
            results.append({
                "scan_date": str(r[0]),
                "as_of": str(r[1]),
                "clusters": json.loads(r[2]) if r[2] else [],
                "all_leaders": json.loads(r[3]) if r[3] else {},
                "created_at": str(r[4]) if r[4] else "",
            })
        return results
    except Exception as e:
        print(f"Error reading breadth clusters: {e}")
        return []
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


# --- Cross-user / cross-system shared full-scanner snapshot (1-row table) ---

def _ensure_shared_snapshot_table(cur) -> None:
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS shared_scan_snapshot (
            id INT PRIMARY KEY,
            scan_date TEXT,
            total_scanned INT,
            updated_at DOUBLE PRECISION,
            payload TEXT
        );
        """
    )


def _get_shared_snapshot_conn():
    """Always prefer Neon PostgreSQL when configured so all machines share one latest snapshot."""
    pg_conn = _get_postgres_connection()
    if pg_conn is not None:
        return pg_conn
    return None


def save_shared_scan_snapshot(scan_date: str, total_scanned: int, updated_at: float, payload_json: str) -> bool:
    """Publish the latest full-scanner JSON snapshot to the shared cloud DB (1-row UPSERT)."""
    conn = None
    try:
        conn = _get_shared_snapshot_conn()
        if conn is None:
            return False
        cur = conn.cursor()
        _ensure_shared_snapshot_table(cur)
        cur.execute(
            """
            INSERT INTO shared_scan_snapshot (id, scan_date, total_scanned, updated_at, payload)
            VALUES (1, ?, ?, ?, ?)
            ON CONFLICT (id) DO UPDATE SET
                scan_date = EXCLUDED.scan_date,
                total_scanned = EXCLUDED.total_scanned,
                updated_at = EXCLUDED.updated_at,
                payload = EXCLUDED.payload;
            """,
            (str(scan_date or ""), int(total_scanned or 0), float(updated_at), payload_json),
        )
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        print(f"Shared snapshot publish skipped: {e}")
        return False
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def get_shared_scan_snapshot_meta() -> dict | None:
    """Lightweight metadata check (`scan_date`, `total_scanned`, `updated_at`) without downloading payload."""
    conn = None
    try:
        conn = _get_shared_snapshot_conn()
        if conn is None:
            return None
        cur = conn.cursor()
        cur.execute("SELECT scan_date, total_scanned, updated_at FROM shared_scan_snapshot WHERE id = 1;")
        row = cur.fetchone()
        cur.close()
        if not row:
            return None
        return {
            "scan_date": str((row[0] if isinstance(row, (list, tuple)) else row["scan_date"]) or ""),
            "total_scanned": int((row[1] if isinstance(row, (list, tuple)) else row["total_scanned"]) or 0),
            "updated_at": float((row[2] if isinstance(row, (list, tuple)) else row["updated_at"]) or 0.0),
        }
    except Exception:
        return None
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def get_shared_scan_snapshot() -> dict | None:
    """Download the full shared snapshot row from Neon PostgreSQL if available."""
    conn = None
    try:
        conn = _get_shared_snapshot_conn()
        if conn is None:
            return None
        cur = conn.cursor()
        cur.execute("SELECT scan_date, total_scanned, updated_at, payload FROM shared_scan_snapshot WHERE id = 1;")
        row = cur.fetchone()
        cur.close()
        if not row:
            return None
        return {
            "scan_date": str((row[0] if isinstance(row, (list, tuple)) else row["scan_date"]) or ""),
            "total_scanned": int((row[1] if isinstance(row, (list, tuple)) else row["total_scanned"]) or 0),
            "updated_at": float((row[2] if isinstance(row, (list, tuple)) else row["updated_at"]) or 0.0),
            "payload": str((row[3] if isinstance(row, (list, tuple)) else row["payload"]) or ""),
        }
    except Exception as e:
        print(f"Shared snapshot fetch skipped: {e}")
        return None
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


