"""Unit tests for tab rendering performance guards and CSS/DB safeguards (no network)."""

from unittest.mock import patch, MagicMock
import pandas as pd


def test_get_stock_sector_allow_network_false_skips_yfinance():
    """Batch scanners must be able to resolve sectors without hitting yf.Ticker().info."""
    import data_fetcher

    data_fetcher.get_stock_sector.clear()
    data_fetcher._sector_memory_cache.pop("UNMAPPED_XYZ_999", None)

    with patch("data_fetcher.fetch_sector_map", return_value={"RELIANCE": "Energy"}), \
         patch("data_fetcher.yf.Ticker") as mock_ticker:
        assert data_fetcher.get_stock_sector("RELIANCE", allow_network=False) == "Energy"
        assert data_fetcher.get_stock_sector("UNMAPPED_XYZ_999", allow_network=False) == "Unknown"
        mock_ticker.assert_not_called()


def test_init_db_runs_schema_once_per_process():
    """Repeated database.init_db() calls in Streamlit reruns must not re-run DDL."""
    import database

    orig_flag = database._db_initialized
    try:
        database._db_initialized = False
        with patch("database._run_init_db_schema", side_effect=lambda: (setattr(database, "_db_initialized", True) or True)) as mock_run:
            assert database.init_db() is True
            assert database.init_db() is True
            assert database.init_db() is True
            assert mock_run.call_count == 1
            assert database.init_db(force=True) is True
            assert mock_run.call_count == 2
    finally:
        database._db_initialized = orig_flag


def test_bulk_ohlcv_memory_cache_deduplicates_and_invalidates():
    """Large-universe bulk_get_cached_ohlcv calls reuse the in-memory cache across tabs."""
    import local_cache_manager as lcm

    lcm.invalidate_bulk_mem_cache()
    syms = [f"SYM{i}" for i in range(60)]
    sample_df = pd.DataFrame({
        "symbol": ["SYM0"] * 35,
        "date": pd.date_range("2025-01-01", periods=35).strftime("%Y-%m-%d"),
        "open": [100.0] * 35,
        "high": [101.0] * 35,
        "low": [99.0] * 35,
        "close": [100.5] * 35,
        "volume": [10000] * 35,
    })

    mock_cur = MagicMock()
    mock_cur.description = [(c,) for c in sample_df.columns]
    mock_cur.fetchall.return_value = [tuple(r) for r in sample_df.to_numpy()]
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    with patch("local_cache_manager.database.get_connection", return_value=mock_conn) as mock_get_conn:
        res1 = lcm.bulk_get_cached_ohlcv(syms, "1d")
        res2 = lcm.bulk_get_cached_ohlcv(syms, "1d")
        assert "SYM0" in res1 and "SYM0" in res2
        assert mock_get_conn.call_count == 1

        lcm.invalidate_bulk_mem_cache()
        res3 = lcm.bulk_get_cached_ohlcv(syms, "1d")
        assert "SYM0" in res3
        assert mock_get_conn.call_count == 2
