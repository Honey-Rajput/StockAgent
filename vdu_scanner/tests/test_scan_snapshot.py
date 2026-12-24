"""Unit tests for JSON snapshot fallback, DB cleanup/cursor guards, and Market Health (no network)."""

import sqlite3
from unittest.mock import patch
import pandas as pd

import database
import data_fetcher
from scan_snapshot import (
    hydrate_session_from_snapshot,
    load_scan_snapshot,
    save_scan_snapshot,
    sync_session_with_latest_scan,
)


def test_save_and_hydrate_scan_snapshot(tmp_path):
    snap_file = tmp_path / "snap.json"
    live_state = {
        "scan_results_date": "2026-12-11",
        "total_scanned": 1400,
        "scan_results": [
            {
                "symbol": "BEL",
                "cmp": 310.5,
                "signal_strength": 75.0,
                "volume_ratio": 3.4,
                "dry_start_date": pd.Timestamp("2026-10-20"),
                "df": pd.DataFrame({"Close": [300.0, 310.5]}),
            }
        ],
        "vpa_results": [{"symbol": "HAL", "cmp": 4500.0}],
    }

    assert save_scan_snapshot(live_state, path=str(snap_file)) is True
    loaded = load_scan_snapshot(path=str(snap_file))
    assert loaded["scan_results_date"] == "2026-12-11"
    assert "df" not in loaded["scan_results"][0]
    assert loaded["scan_results"][0]["dry_start_date"] == "2026-10-20"

    cold_state = {"scan_results": [], "vpa_results": [{"symbol": "EXISTING"}], "last_scanned": "Never"}
    assert hydrate_session_from_snapshot(cold_state, path=str(snap_file)) is True
    assert len(cold_state["scan_results"]) == 1
    assert cold_state["scan_results"][0]["symbol"] == "BEL"
    # Non-empty DB keys must not be overwritten
    assert cold_state["vpa_results"] == [{"symbol": "EXISTING"}]
    assert cold_state["scan_results_date"] == "2026-12-11"
    assert cold_state["total_scanned"] == 1400
    assert cold_state["loaded_from_snapshot"] is True

    # Intentional 0-breakout DB run (scan_results_date set) must NOT be overwritten by old snapshot breakouts
    zero_db_state = {"scan_results": [], "scan_results_date": "2026-12-13", "total_scanned": 950}
    hydrate_session_from_snapshot(zero_db_state, path=str(snap_file))
    assert zero_db_state["scan_results"] == []


def test_cleanup_old_data_preserves_latest_scan_date(tmp_path):
    db_file = tmp_path / "test_cleanup.db"
    conn = sqlite3.connect(str(db_file), check_same_thread=False)
    conn.execute("CREATE TABLE scanned_breakouts (scan_date TEXT, symbol TEXT)")
    conn.execute("CREATE TABLE scan_logs (scan_date TEXT, total_scanned INT)")
    conn.execute("INSERT INTO scanned_breakouts VALUES ('2025-01-01', 'OLD_KEEP_LATEST')")
    conn.execute("INSERT INTO scan_logs VALUES ('2025-01-01', 1000)")
    conn.commit()

    wrapped = database.PooledConnection(conn)
    with patch("database.get_connection", return_value=wrapped), \
         patch("database.validate_table", return_value=True):
        # Even though '2025-01-01' is >30 days old, latest row must survive cleanup
        database.cleanup_old_data(days=30)
        rem_b = conn.execute("SELECT symbol FROM scanned_breakouts").fetchall()
        rem_l = conn.execute("SELECT total_scanned FROM scan_logs").fetchall()
        assert len(rem_b) == 1 and rem_b[0][0] == "OLD_KEEP_LATEST"
        assert len(rem_l) == 1 and rem_l[0][0] == 1000
    conn.close()


def test_get_market_condition_does_not_cache_unknown_failure():
    data_fetcher._MARKET_HEALTH_CACHE = None
    with patch("data_fetcher.yf.download", side_effect=RuntimeError("network down")), \
         patch("data_fetcher.yf.Ticker", side_effect=RuntimeError("network down")), \
         patch("breadth_ledger.fetch_breadth_data", return_value={}):
        res1 = data_fetcher.get_market_condition()
        assert res1["status"] == "Unknown"
        assert data_fetcher._MARKET_HEALTH_CACHE is None

    dates = pd.bdate_range("2026-01-01", periods=210)
    closes = [22000.0 + i * 15.0 for i in range(210)]
    mock_df = pd.DataFrame({"Close": closes}, index=dates)
    with patch("data_fetcher.yf.download", return_value=mock_df):
        res2 = data_fetcher.get_market_condition()
        assert res2["status"] == "Bullish"
        assert res2["cmp"] > 24000.0
        assert data_fetcher._MARKET_HEALTH_CACHE is not None


def test_sync_session_with_latest_scan_local_and_cloud(tmp_path):
    import json

    snap_file = tmp_path / "shared_snap.json"
    user_a = {
        "scan_results_date": "2026-12-23",
        "total_scanned": 1450,
        "scan_results": [{"symbol": "HAL", "cmp": 4200.0}],
    }
    assert save_scan_snapshot(user_a, path=str(snap_file), scan_source="Full Scanner") is True

    # User B on the same machine/server picks up User A's scan immediately
    user_b = {"scan_results": [{"symbol": "OLD"}], "_synced_scan_ts": 0.0}
    info_local = sync_session_with_latest_scan(user_b, path=str(snap_file), check_remote=False)
    assert info_local is not None
    assert user_b["scan_results"] == [{"symbol": "HAL", "cmp": 4200.0}]
    assert user_b["total_scanned"] == 1450
    assert user_b["scan_results_date"] == "2026-12-23"

    # Calling again with no newer snapshot does nothing
    assert sync_session_with_latest_scan(user_b, path=str(snap_file), check_remote=False) is None

    # User C on a different machine picks up a newer cloud snapshot via Neon 1-row table
    future_ts = user_b["_synced_scan_ts"] + 60.0
    remote_payload = {
        "scan_results_date": "2026-12-24",
        "total_scanned": 1490,
        "saved_at_ts": future_ts,
        "saved_at": "2026-12-24 03:45:00 PM",
        "scan_source": "Full Scanner",
        "scan_results": [{"symbol": "BEL", "cmp": 330.0}],
    }
    with patch("database.get_shared_scan_snapshot_meta", return_value={"scan_date": "2026-12-24", "total_scanned": 1490, "updated_at": future_ts}), \
         patch("database.get_shared_scan_snapshot", return_value={"payload": json.dumps(remote_payload), "updated_at": future_ts}):
        info_cloud = sync_session_with_latest_scan(user_b, path=str(snap_file), check_remote=True, remote_check_interval_sec=0.0)
        assert info_cloud is not None
        assert info_cloud["origin"] == "Cloud Sync"
        assert user_b["scan_results"] == [{"symbol": "BEL", "cmp": 330.0}]
        assert user_b["total_scanned"] == 1490
        assert user_b["_synced_scan_ts"] == future_ts

    # Fallback: GitHub raw snapshot sync when Neon returns None (e.g. quota exceeded)
    gh_ts = future_ts + 60.0
    gh_payload = {
        "scan_results_date": "2026-12-25",
        "total_scanned": 1495,
        "saved_at_ts": gh_ts,
        "saved_at": "2026-12-25 04:00:00 PM",
        "scan_source": "Full Scanner",
        "scan_results": [{"symbol": "TCS", "cmp": 4100.0}],
    }
    with patch("database.get_shared_scan_snapshot_meta", return_value=None), \
         patch("scan_snapshot._fetch_snapshot_from_github", return_value=(gh_payload, json.dumps(gh_payload))):
        info_gh = sync_session_with_latest_scan(user_b, path=str(snap_file), check_remote=True, remote_check_interval_sec=0.0)
        assert info_gh is not None
        assert info_gh["origin"] == "GitHub Sync"
        assert user_b["scan_results"] == [{"symbol": "TCS", "cmp": 4100.0}]
        assert user_b["total_scanned"] == 1495
        assert user_b["_synced_scan_ts"] == gh_ts
