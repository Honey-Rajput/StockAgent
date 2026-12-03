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


def test_merge_recent_bars_repairs_missing_day_and_overwrites_intraday_close():
    """Missing trading days (e.g. Dec 2) and stale intraday closes must be fixed cleanly."""
    import local_cache_manager as lcm

    stale_cached = pd.DataFrame({
        "Date": pd.to_datetime(["2026-12-01", "2026-12-03"]),
        "Open": [336.7, 411.0],
        "High": [344.8, 419.0],
        "Low": [333.0, 397.0],
        "Close": [335.5, 398.2],
        "Volume": [31691, 236861],
    })
    fresh_yf = pd.DataFrame({
        "Date": pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"]),
        "Open": [336.7, 342.0, 411.0],
        "High": [347.45, 410.6, 419.0],
        "Low": [333.0, 340.0, 376.15],
        "Close": [342.2, 403.35, 382.25],
        "Volume": [78341, 1278492, 406746],
    })
    merged = lcm._merge_recent_bars(stale_cached, fresh_yf)
    assert len(merged) == 3
    assert merged["Date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-12-01", "2026-12-02", "2026-12-03"]
    prev_c, last_c = float(merged["Close"].iloc[-2]), float(merged["Close"].iloc[-1])
    assert round((last_c - prev_c) / prev_c * 100.0, 2) == -5.23


def test_filter_atlas_rows_excludes_deep_1m_drawdowns():
    """Stocks 20%-30% off 1M high must be excluded when max_off_1m_high=15%."""
    from tabs.tab_atlas_momentum import filter_atlas_rows

    rows = [
        {"symbol": "RAYMOND", "sector": "Textiles", "cmp": 1300.0, "ret_1m": 18.0, "ret_3m": 111.8, "off_1m_high": -2.86, "closes_below_50ma": 0},
        {"symbol": "ONELIFECAP", "sector": "Fin", "cmp": 61.5, "ret_1m": 15.9, "ret_3m": 95.5, "off_1m_high": -13.30, "closes_below_50ma": 1},
        {"symbol": "SHUKRAPHAR", "sector": "Pharma", "cmp": 84.0, "ret_1m": 12.2, "ret_3m": 89.7, "off_1m_high": -21.76, "closes_below_50ma": 2},
        {"symbol": "CRASHED", "sector": "Auto", "cmp": 100.0, "ret_1m": 10.0, "ret_3m": 50.0, "off_1m_high": -28.50, "closes_below_50ma": 5},
    ]
    out = filter_atlas_rows(rows, min_1m=5.0, min_3m=15.0, max_off_1m_high=15.0)
    assert [r["symbol"] for r in out] == ["RAYMOND", "ONELIFECAP"]


