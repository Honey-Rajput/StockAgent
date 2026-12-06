"""Unit tests for Stage Analysis enrichment and interactive filtering (no network)."""

from unittest.mock import patch
import pandas as pd

from scanner import scan_stage_analysis
from tabs.tab_stage_analysis import (
    _stage_transition_label,
    filter_and_rank_stage_rows,
    run_live_stage_analysis,
)


def _make_trend_df(start_p: float, end_p: float, days: int = 270) -> pd.DataFrame:
    dates = pd.bdate_range("2025-09-01", periods=days)
    closes = [start_p + (end_p - start_p) * (i / max(1, days - 1)) for i in range(days)]
    highs = [c * 1.01 for c in closes]
    lows = [c * 0.99 for c in closes]
    return pd.DataFrame({
        "Date": dates,
        "Open": closes,
        "High": highs,
        "Low": lows,
        "Close": closes,
        "Volume": [300_000] * days,
    })


def test_scan_stage_analysis_detects_stage2_and_stage4_with_criteria():
    up_df = _make_trend_df(100.0, 220.0)
    up_res = scan_stage_analysis("UPSTOCK", up_df, bench_ret=0.05)
    assert up_res is not None
    assert up_res["stage"] == 2
    assert up_res["score"] == 8
    assert up_res["template_str"] == "8/8"
    assert all(up_res["criteria"].values())
    assert up_res["ma200_rising"] is True

    down_df = _make_trend_df(250.0, 120.0)
    down_res = scan_stage_analysis("DOWNSTOCK", down_df, bench_ret=0.05)
    assert down_res is not None
    assert down_res["stage"] == 4
    assert down_res["ma200_rising"] is False


def test_stage_transition_labels_and_filters():
    rows = [
        {"symbol": "NEW_S2", "sector": "IT", "cmp": 500.0, "stage": 2, "prev_stage": 1, "score": 7, "sret": 0.25, "hi52": 520.0, "lo52": 300.0, "avg_tv_cr": 12.0, "burst_power": 8},
        {"symbol": "ELITE_S2", "sector": "Capital Goods", "cmp": 800.0, "stage": 2, "prev_stage": 2, "score": 8, "sret": 0.45, "hi52": 810.0, "lo52": 400.0, "avg_tv_cr": 25.0, "burst_power": 15},
        {"symbol": "BASE_S1", "sector": "IT", "cmp": 300.0, "stage": 1, "prev_stage": 1, "score": 5, "sret": 0.10, "hi52": 350.0, "lo52": 220.0, "avg_tv_cr": 5.0, "burst_power": 3},
        {"symbol": "LOW_TV", "sector": "IT", "cmp": 200.0, "stage": 2, "prev_stage": 2, "score": 8, "sret": 0.50, "hi52": 205.0, "lo52": 100.0, "avg_tv_cr": 0.4, "burst_power": 2},
    ]

    assert _stage_transition_label(rows[0]) == "🚀 S1→S2"
    assert _stage_transition_label({"stage": 3, "prev_stage": 2}) == "⚠️ S2→S3"

    fresh = filter_and_rank_stage_rows(rows, stage_filter="🚀 Fresh Stage 2 Breakouts (Transitioned ↑)", min_avg_tv_cr=1.0)
    assert [r["symbol"] for r in fresh] == ["NEW_S2"]

    elite = filter_and_rank_stage_rows(rows, stage_filter="Stage 2 Elite (8/8 Only)", min_avg_tv_cr=1.0)
    assert [r["symbol"] for r in elite] == ["ELITE_S2"]

    basing = filter_and_rank_stage_rows(rows, stage_filter="👀 Stage 1 Basing Watchlist (Score 5–6/8)", min_avg_tv_cr=1.0)
    assert [r["symbol"] for r in basing] == ["BASE_S1"]


def test_run_live_stage_analysis_uses_cache_without_2y_download():
    up_df = _make_trend_df(100.0, 220.0)
    with patch("tabs.tab_stage_analysis.bulk_get_cached_ohlcv", return_value={"BEL": up_df}), \
         patch("tabs.tab_stage_analysis.sync_recent_ohlcv", side_effect=lambda s, b, **kw: b), \
         patch("tabs.tab_stage_analysis._fetch_nifty_6m_return", return_value=0.08), \
         patch("tabs.tab_stage_analysis.fetch_sector_map", return_value={"BEL": "Capital Goods"}):
        rows, bulk, bench = run_live_stage_analysis(symbols=["BEL"], force_sync=False)
        assert bench == 0.08
        assert "BEL" in bulk
        assert len(rows) == 1
        assert rows[0]["symbol"] == "BEL"
        assert rows[0]["sector"] == "Capital Goods"
        assert rows[0]["avg_tv_cr"] > 0
        assert rows[0]["stage"] == 2
