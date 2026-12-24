"""Unit tests for compressed GitHub OHLCV cache and Neon quota fast-fail (no network)."""

from unittest.mock import MagicMock, patch
import pandas as pd

import database
import github_cache
import local_cache_manager as lcm


def _sample_df(n_days: int = 600, base: float = 100.0) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    closes = [base + i * 0.25 for i in range(n_days)]
    return pd.DataFrame({
        "Date": dates,
        "Open": closes,
        "High": [c + 1.5 for c in closes],
        "Low": [c - 1.5 for c in closes],
        "Close": closes,
        "Volume": [150_000] * n_days,
    })


def test_export_and_parse_ohlcv_snapshot_trims_to_max_bars(tmp_path):
    snap_gz = tmp_path / "ohlcv.csv.gz"
    bulk = {
        "RELIANCE": _sample_df(600, 2400.0),
        "BEL": _sample_df(120, 300.0),
        "SHORT_BAD": _sample_df(10, 50.0),  # <30 bars should be skipped
    }

    written = github_cache.export_ohlcv_snapshot_gz(bulk, output_path=str(snap_gz), max_bars_per_symbol=520)
    assert written == str(snap_gz)
    raw = snap_gz.read_bytes()

    parsed = github_cache.parse_ohlcv_snapshot_bytes(raw)
    assert set(parsed.keys()) == {"RELIANCE", "BEL"}
    assert len(parsed["RELIANCE"]) == 520
    assert len(parsed["BEL"]) == 120
    assert list(parsed["RELIANCE"].columns) == ["Date", "Open", "High", "Low", "Close", "Volume"]

    filtered = github_cache.parse_ohlcv_snapshot_bytes(raw, symbols_filter=["BEL"])
    assert list(filtered.keys()) == ["BEL"]


def test_load_ohlcv_snapshot_from_github_fetches_once_and_caches(tmp_path):
    src_gz = tmp_path / "src.csv.gz"
    local_disk = tmp_path / "local.csv.gz"
    github_cache.export_ohlcv_snapshot_gz({"TCS": _sample_df(80, 3800.0)}, output_path=str(src_gz))
    payload = src_gz.read_bytes()

    mock_resp = MagicMock(status_code=200, content=payload)
    orig_fail_ts = github_cache._LAST_GH_FETCH_FAIL_TS
    try:
        github_cache._LAST_GH_FETCH_FAIL_TS = 0.0
        with patch("github_cache.requests.get", return_value=mock_resp) as mock_get:
            res1 = github_cache.load_ohlcv_snapshot_from_github(url="https://example.com/test.csv.gz", local_path=str(local_disk))
            assert "TCS" in res1 and len(res1["TCS"]) == 80
            assert local_disk.exists()
            assert mock_get.call_count == 1

            # Second read comes straight from disk without HTTP
            res2 = github_cache.load_ohlcv_snapshot_from_github(url="https://example.com/test.csv.gz", local_path=str(local_disk))
            assert "TCS" in res2
            assert mock_get.call_count == 1
    finally:
        github_cache._LAST_GH_FETCH_FAIL_TS = orig_fail_ts


def test_bulk_get_cached_ohlcv_cold_hydrates_from_github():
    lcm.invalidate_bulk_mem_cache()
    gh_df = _sample_df(80, 500.0)
    mock_cur = MagicMock()
    mock_cur.fetchall.return_value = []
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cur

    with patch("local_cache_manager.database.get_connection", return_value=mock_conn), \
         patch("github_cache.load_ohlcv_snapshot_from_github", return_value={"INFY": gh_df}) as mock_gh:
        res = lcm.bulk_get_cached_ohlcv(["INFY", "TCS"], "1d")
        assert "INFY" in res and len(res["INFY"]) == 80
        mock_gh.assert_called_once()


def test_database_quota_exceeded_trips_long_cooldown_without_sleep():
    orig_cd = database._pg_cooldown_until
    try:
        database._pg_cooldown_until = 0.0
        with patch("database.get_primary_db", return_value="postgres"), \
             patch("database.get_database_url", return_value="postgresql://user:pass@host/db"), \
             patch("database.get_postgres_pool", side_effect=Exception("ERROR: Your account or project has exceeded the quota")), \
             patch("database.time.sleep") as mock_sleep, \
             patch("database.sqlite3.connect", return_value=MagicMock()):
            database._conn = None
            conn = database.get_connection()
            assert conn is not None
            mock_sleep.assert_not_called()
            assert database._pg_cooldown_until > 0.0
    finally:
        database._pg_cooldown_until = orig_cd
        database._conn = None
