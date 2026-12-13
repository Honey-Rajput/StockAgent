"""Unit tests for Screener Quality + Technical Confluence tab & persistent cache (no network)."""

from unittest.mock import patch

from tabs.tab_quality_confluence import rank_quality_confluence_candidates
from tabs.tab_top_confluence import load_screener_audit_cache, save_screener_audit_cache


def test_rank_quality_confluence_filters_weak_audits_and_ranks_blended():
    tech_rows = [
        {
            "symbol": "THELEELA", "sector": "Hotels", "cmp": 750.25, "day_change_pct": 2.89,
            "ret_1m": 14.7, "ret_3m": 38.3, "off_1m_high": -0.4, "rs_nifty": 28.6,
            "avg_tv_cr": 37.0, "sl": 650.54, "risk_pct": 13.3, "target_20": 900.3,
            "target_30": 975.33, "tab_count": 5, "tabs": ["Atlas", "VCP"], "tabs_str": "Atlas, VCP",
            "conf_score": 80.0, "sqz_display": "🟡 Low Sqz", "is_pocket_pivot": False,
            "pp_vol_ratio": 0.0, "pp_count_20d": 5, "burst_power": 2, "reason": "5-tab breadth",
        },
        {
            "symbol": "DIFFNKG", "sector": "Industrials", "cmp": 447.75, "day_change_pct": 1.13,
            "ret_1m": 12.7, "ret_3m": 45.3, "off_1m_high": -1.9, "rs_nifty": 38.5,
            "avg_tv_cr": 3.3, "sl": 374.23, "risk_pct": 16.4, "target_20": 537.3,
            "target_30": 582.08, "tab_count": 4, "tabs": ["Atlas", "Sqz Fired"], "tabs_str": "Atlas, Sqz Fired",
            "conf_score": 60.4, "sqz_display": "NR7+🟢 Fired", "is_pocket_pivot": False,
            "pp_vol_ratio": 0.0, "pp_count_20d": 1, "burst_power": 8, "reason": "4-tab alignment",
        },
        {
            "symbol": "COFORGE", "sector": "IT", "cmp": 2122.0, "day_change_pct": 2.76,
            "ret_1m": 39.9, "ret_3m": 65.7, "off_1m_high": -2.9, "rs_nifty": 58.9,
            "avg_tv_cr": 1065.1, "sl": 1850.0, "risk_pct": 12.8, "target_20": 2546.4,
            "target_30": 2758.6, "tab_count": 6, "tabs": ["Atlas", "VCP", "Sqz Fired"], "tabs_str": "Atlas, VCP, Sqz Fired",
            "conf_score": 76.0, "sqz_display": "🟢 Fired", "is_pocket_pivot": False,
            "pp_vol_ratio": 0.0, "pp_count_20d": 3, "burst_power": 6, "reason": "6-tab alignment",
        },
        {
            "symbol": "UNAUDITED", "sector": "Unknown", "cmp": 100.0, "day_change_pct": 1.0,
            "ret_1m": 10.0, "ret_3m": 20.0, "off_1m_high": -1.0, "rs_nifty": 15.0,
            "avg_tv_cr": 5.0, "sl": 92.0, "risk_pct": 8.0, "target_20": 120.0,
            "target_30": 130.0, "tab_count": 3, "tabs": ["Atlas"], "tabs_str": "Atlas",
            "conf_score": 70.0, "sqz_display": "🔵 None", "is_pocket_pivot": False,
            "pp_vol_ratio": 0.0, "pp_count_20d": 0, "burst_power": 1, "reason": "3-tab",
        },
    ]
    screener_cache = {
        "THELEELA": {"ok": True, "score": 48, "pe": 53.5, "roce": 8.7, "de": None},
        "DIFFNKG": {"ok": True, "score": 80, "pe": 28.9, "roce": 15.8, "de": 0.07},
        "COFORGE": {"ok": True, "score": 83, "pe": 43.3, "roce": 23.5, "de": 0.27},
    }

    res = rank_quality_confluence_candidates(
        tech_rows, screener_cache, min_fund_score=65, min_roce=12.0,
    )
    assert [r["symbol"] for r in res] == ["COFORGE", "DIFFNKG"]
    assert res[0]["rank"] == 1
    assert res[0]["blended_score"] == round(0.55 * 83 + 0.45 * 76.0, 1)
    assert "Audit 83/100" in res[0]["reason"]

    low_pe = rank_quality_confluence_candidates(
        tech_rows, screener_cache, min_fund_score=65, min_roce=10.0, max_pe=35.0,
    )
    assert [r["symbol"] for r in low_pe] == ["DIFFNKG"]


def test_screener_audit_snapshot_roundtrip(tmp_path):
    snap = tmp_path / "screener_snap.json"
    sample = {
        "ADANIPORTS": {"ok": True, "score": 80, "verdict": "🟢 Strong", "pe": 32.0, "roce": 14.1, "de": 0.65},
        "BADSYM": {"ok": False, "error": "Not found"},
    }
    assert save_screener_audit_cache(sample, path=str(snap)) is True
    loaded = load_screener_audit_cache(path=str(snap))
    assert "ADANIPORTS" in loaded and loaded["ADANIPORTS"]["score"] == 80
    assert "BADSYM" not in loaded
