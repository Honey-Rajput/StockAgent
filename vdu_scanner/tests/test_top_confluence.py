"""Unit tests for Top 10 Multi-Tab Confluence tab (no network)."""

from unittest.mock import patch
import pandas as pd

from tabs.tab_top_confluence import (
    _collect_db_strategy_hits,
    audit_symbol_screener,
    build_confluence_export_df,
    build_confluence_reasoning,
    compute_confluence_candidates,
    compute_position_plan,
    evaluate_conviction_verdict,
)


def _make_ohlcv(cmp_val: float = 500.0, low_val: float = 475.0, days: int = 55, start_ratio: float = 0.92) -> pd.DataFrame:
    dates = pd.bdate_range("2026-01-01", periods=days)
    start_val = cmp_val * start_ratio
    closes = [start_val + (cmp_val - start_val) * (i / max(1, days - 1)) for i in range(days)]
    closes[-1] = cmp_val
    lows = [low_val] * days
    return pd.DataFrame({
        "Date": dates,
        "Open": closes,
        "High": [c + 3.0 for c in closes],
        "Low": lows,
        "Close": closes,
        "Volume": [500_000] * days,
    })


def test_compute_confluence_filters_drawdown_risk_and_liquidity():
    vol_sqz = {
        "TIGHTPICK": {
            "symbol": "TIGHTPICK", "sector": "Industrials", "cmp": 500.0, "day_change_pct": 2.4,
            "avg_vol_20": 200_000, "vol_vs_20": 1.6, "consec_vol_days": 3,
            "is_pocket_pivot": True, "pp_vol_ratio": 2.1, "pp_count_20d": 3,
            "burst_power": 10, "sqz_state": "🟢 Fired", "is_nr7": True,
            "dot_count": 2, "up_dot_count": 2, "down_dot_count": 0,
        },
        "DEEPDD": {
            "symbol": "DEEPDD", "sector": "Auto", "cmp": 500.0, "day_change_pct": 1.0,
            "avg_vol_20": 200_000, "vol_vs_20": 1.5, "consec_vol_days": 2,
            "is_pocket_pivot": False, "pp_vol_ratio": 0.0, "pp_count_20d": 1,
            "burst_power": 5, "sqz_state": "🟡 Low Sqz", "is_nr7": False,
            "dot_count": 0, "up_dot_count": 0, "down_dot_count": 0,
        },
        "WIDESL": {
            "symbol": "WIDESL", "sector": "Tech", "cmp": 500.0, "day_change_pct": 3.0,
            "avg_vol_20": 200_000, "vol_vs_20": 1.5, "consec_vol_days": 2,
            "is_pocket_pivot": False, "pp_vol_ratio": 0.0, "pp_count_20d": 0,
            "burst_power": 8, "sqz_state": "🟢 Fired", "is_nr7": False,
            "dot_count": 0, "up_dot_count": 0, "down_dot_count": 0,
        },
        "ILLIQUID": {
            "symbol": "ILLIQUID", "sector": "Unknown", "cmp": 100.0, "day_change_pct": 5.0,
            "avg_vol_20": 50_000, "vol_vs_20": 2.0, "consec_vol_days": 3,
            "is_pocket_pivot": True, "pp_vol_ratio": 2.5, "pp_count_20d": 2,
            "burst_power": 12, "sqz_state": "🟢 Fired", "is_nr7": True,
            "dot_count": 1, "up_dot_count": 1, "down_dot_count": 0,
        },
    }
    atlas = {
        "TIGHTPICK": {"symbol": "TIGHTPICK", "ret_1m": 12.0, "ret_3m": 32.0, "off_1m_high": -2.0, "rs_vs_nifty": 25.0, "days_above_50ma": 48},
        "DEEPDD": {"symbol": "DEEPDD", "ret_1m": 8.0, "ret_3m": 20.0, "off_1m_high": -26.0, "rs_vs_nifty": 15.0, "days_above_50ma": 40},
        "WIDESL": {"symbol": "WIDESL", "ret_1m": 45.0, "ret_3m": 70.0, "off_1m_high": -1.0, "rs_vs_nifty": 40.0, "days_above_50ma": 50},
        "ILLIQUID": {"symbol": "ILLIQUID", "ret_1m": 15.0, "ret_3m": 40.0, "off_1m_high": -1.0, "rs_vs_nifty": 30.0, "days_above_50ma": 45},
    }
    swing = {"TIGHTPICK": {"symbol": "TIGHTPICK", "verdict": "🎯 VCP Coil Ready"}}
    mb = {"TIGHTPICK": {"symbol": "TIGHTPICK", "setup_style": "🚩 High-Tight Flag (2nd Leg)"}}
    db_hits = {"TIGHTPICK": ["VDU Breakout", "VPA"], "DEEPDD": ["VPA"], "WIDESL": ["VPA", "Near 30 SMA"]}
    bulk = {
        "TIGHTPICK": _make_ohlcv(500.0, 470.0),
        "DEEPDD": _make_ohlcv(500.0, 470.0),
        "WIDESL": _make_ohlcv(500.0, 260.0, start_ratio=0.45),  # +120% surge -> >30% SL risk
        "ILLIQUID": _make_ohlcv(100.0, 95.0),
    }

    res = compute_confluence_candidates(
        vol_sqz, atlas, swing, mb, db_hits, bulk,
        min_avg_tv_cr=3.0, max_off_1m_high=15.0, max_risk_pct=22.0,
    )
    assert [r["symbol"] for r in res] == ["TIGHTPICK"]
    row = res[0]
    assert row["rank"] == 1
    assert row["target_20"] == 600.0
    assert row["target_30"] == 650.0
    assert row["tab_count"] >= 6
    assert "High-Tight Flag (2nd Leg)" in row["reason"]
    assert "PP 2.1x" in row["reason"]


def test_confluence_sorting_by_tightest_stop_loss():
    vol_sqz = {
        "A_TIGHT": {
            "symbol": "A_TIGHT", "sector": "IT", "cmp": 200.0, "day_change_pct": 1.2,
            "avg_vol_20": 300_000, "vol_vs_20": 1.5, "consec_vol_days": 2,
            "is_pocket_pivot": False, "pp_vol_ratio": 0.0, "pp_count_20d": 1,
            "burst_power": 4, "sqz_state": "🟡 Low Sqz", "is_nr7": False,
        },
        "B_LOOSE": {
            "symbol": "B_LOOSE", "sector": "IT", "cmp": 200.0, "day_change_pct": 2.5,
            "avg_vol_20": 300_000, "vol_vs_20": 1.8, "consec_vol_days": 3,
            "is_pocket_pivot": True, "pp_vol_ratio": 2.0, "pp_count_20d": 3,
            "burst_power": 14, "sqz_state": "🟢 Fired", "is_nr7": True,
        },
    }
    atlas = {
        "A_TIGHT": {"symbol": "A_TIGHT", "ret_1m": 6.0, "ret_3m": 18.0, "off_1m_high": -1.0, "rs_vs_nifty": 10.0, "days_above_50ma": 45},
        "B_LOOSE": {"symbol": "B_LOOSE", "ret_1m": 16.0, "ret_3m": 45.0, "off_1m_high": -3.0, "rs_vs_nifty": 35.0, "days_above_50ma": 48},
    }
    bulk = {
        "A_TIGHT": _make_ohlcv(200.0, 190.0, start_ratio=0.94),
        "B_LOOSE": _make_ohlcv(200.0, 165.0, start_ratio=0.72),
    }
    out = compute_confluence_candidates(
        vol_sqz, atlas, {}, {}, {}, bulk,
        max_risk_pct=25.0,
        sort_by="🛡️ Tightest Stop-Loss (Risk % ↑)",
    )
    assert [r["symbol"] for r in out] == ["A_TIGHT", "B_LOOSE"]
    assert out[0]["risk_pct"] < out[1]["risk_pct"]


def test_conviction_verdict_and_position_plan():
    good_row = {
        "days_above_50ma": 45, "rs_nifty": 22.0, "family_count": 3, "tab_count": 6,
        "risk_pct": 8.0, "day_change_pct": 2.1, "off_1m_high": -3.0, "avg_tv_cr": 12.0,
        "delivery_pct": 58.0,
    }
    v_good = evaluate_conviction_verdict(good_row, audit={"ok": True, "score": 76})
    assert v_good["verdict"] == "🟢 A+ BUY"
    assert v_good["checks_passed"] == 7
    assert v_good["checks_total"] == 7
    assert v_good["red_flags"] == []

    churn_row = {**good_row, "delivery_pct": 9.2, "day_change_pct": 14.5}
    v_bad = evaluate_conviction_verdict(churn_row, audit={"ok": True, "score": 72})
    assert v_bad["verdict"] == "🔴 AVOID"
    assert any("intraday churn" in f for f in v_bad["red_flags"])
    assert any("Extended" in f for f in v_bad["red_flags"])

    plan = compute_position_plan(cmp_val=500.0, sl_val=460.0, capital=100_000.0, risk_pct_budget=1.0)
    assert plan["qty"] == 25  # 1000 / 40
    assert plan["position_val"] == 12_500.0
    assert plan["max_loss"] == 1_000.0


def test_collect_db_strategy_hits_stage2_only_and_snapshot_fallback():
    fake_snap = {
        "scan_results_date": "2026-12-24",
        "scan_results": [{"symbol": "TORNTPHARM"}],
        "stage_analysis_results": [
            {"symbol": "TORNTPHARM", "stage": 2},
            {"symbol": "DOWNTREND_CO", "stage": 4},
            {"symbol": "BASING_CO", "stage": 1},
        ],
    }
    with patch("tabs.tab_top_confluence.database.get_all_latest_scan_dates", return_value={}), \
         patch("tabs.tab_top_confluence.database.get_best_scan_date", return_value=""), \
         patch("tabs.tab_top_confluence.load_scan_snapshot", return_value=fake_snap):
        hits, dt = _collect_db_strategy_hits()
    assert dt == "2026-12-24"
    assert "VDU Breakout" in hits["TORNTPHARM"]
    assert "Stage Analysis" in hits["TORNTPHARM"]
    assert "DOWNTREND_CO" not in hits
    assert "BASING_CO" not in hits


def test_audit_symbol_screener_handles_ok_and_error():
    sample_data = {"ok": True, "pe": 28.9, "debt_to_equity": 0.07, "roce": 15.8, "sales_growth_3y": 17.0, "profit_growth_3y": 31.0}
    sample_eval = {"score": 80, "verdict": "🟢 Fundamentally Strong & Reasonably Priced"}
    with patch("tabs.tab_top_confluence.fetch_screener_data", return_value=sample_data), \
         patch("tabs.tab_top_confluence.evaluate_fundamental_verdict", return_value=sample_eval):
        ok_res = audit_symbol_screener("DIFFNKG")
        assert ok_res["ok"] is True
        assert ok_res["score"] == 80
        assert ok_res["pe"] == 28.9

    with patch("tabs.tab_top_confluence.fetch_screener_data", return_value={"ok": False, "error": "Not found"}):
        err_res = audit_symbol_screener("INVALID")
        assert err_res["ok"] is False
        assert "Not found" in err_res["error"]


def test_build_confluence_reasoning_mentions_wide_sl():
    txt = build_confluence_reasoning({"tab_count": 6, "risk_pct": 27.5, "sqz_display": "🟢 Fired"})
    assert "Strong 6-tab breadth" in txt
    assert "Wide -27.5% SL" in txt


def test_build_confluence_export_df_includes_all_rows_and_screener_metrics():
    rows = [
        {"rank": 1, "conf_score": 82.4, "symbol": "AEGISVOPAK", "sector": "Energy", "cmp": 312.2, "day_change_pct": -0.45, "sl": 258.46, "risk_pct": 17.2, "target_20": 374.64, "target_30": 405.86, "ret_1m": 11.2, "ret_3m": 58.4, "off_1m_high": -2.0, "rs_nifty": 48.8, "sqz_display": "🟢 Fired", "burst_power": 4, "tab_count": 5, "tabs_str": "Atlas, VCP", "reason": "5-tab"},
        {"rank": 2, "conf_score": 60.0, "symbol": "UNAUDITED", "sector": "IT", "cmp": 100.0, "day_change_pct": 1.0, "sl": 92.0, "risk_pct": 8.0, "target_20": 120.0, "target_30": 130.0, "ret_1m": 6.0, "ret_3m": 20.0, "off_1m_high": -1.0, "rs_nifty": 10.0, "sqz_display": "🔵 None", "burst_power": 1, "tab_count": 2, "tabs_str": "Atlas", "reason": "2-tab"},
    ]
    df = build_confluence_export_df(rows, {"AEGISVOPAK": {"ok": True, "score": 67, "verdict": "🟡 Good", "pe": 114.0, "roce": 7.6, "de": 0.93}})
    assert len(df) == 2
    assert df.loc[0, "Screener Score"] == 67
    assert pd.isna(df.loc[1, "Screener Score"])
