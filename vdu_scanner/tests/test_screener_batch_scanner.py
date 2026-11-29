"""
test_screener_batch_scanner.py
Unit tests for the batch scanner module (no network calls – uses mocks).
"""

from unittest.mock import patch
from screener_batch_scanner import run_batch_scan, CURATED_NSE_STOCKS


_GOOD_DATA = {
    "ok": True,
    "pe": 18.0,
    "peer_median_pe": 22.0,
    "pb": 2.5,
    "peg": 0.8,
    "roce": 24.0,
    "roe": 20.0,
    "debt_to_equity": 0.1,
    "latest_debt_cr": 100.0,
    "prev_debt_cr": 120.0,
    "debt_trend": "Decreasing",
    "latest_cfo_cr": 500.0,
    "latest_profit_cr": 450.0,
    "cfo_series": [300.0, 400.0, 500.0],
    "sales_cagr_3y": 18.0,
    "profit_cagr_3y": 22.0,
    "promoter_pct": 55.0,
    "promoter_prev_pct": 55.0,
    "mcap_cr": 25000.0,
    "cmp": 1200.0,
    "latest_opm_pct": 20.0,
    "latest_sales_cr": 3000.0,
    "company_name": "Demo Corp",
    "symbol": "DEMOCORP",
    "url": "https://www.screener.in/company/DEMOCORP/",
    "mode": "Consolidated",
    "about": "A demo company.",
    "high_52w": 1400.0,
    "low_52w": 900.0,
    "net_worth_cr": 1000.0,
    "book_val": 400.0,
    "div_yield": 1.2,
    "interest_coverage": 15.0,
    "fii_pct": 10.0,
    "dii_pct": 8.0,
}

_WEAK_DATA = {
    "ok": True,
    "pe": 70.0,
    "peer_median_pe": 30.0,
    "pb": 15.0,
    "peg": 4.0,
    "roce": 8.0,
    "roe": 5.0,
    "debt_to_equity": 2.0,
    "latest_debt_cr": 8000.0,
    "prev_debt_cr": 6000.0,
    "debt_trend": "Increasing",
    "latest_cfo_cr": -300.0,
    "latest_profit_cr": 200.0,
    "cfo_series": [-100.0, -200.0, -300.0],
    "sales_cagr_3y": 3.0,
    "profit_cagr_3y": 2.0,
    "promoter_pct": 20.0,
    "promoter_prev_pct": 26.0,
    "mcap_cr": 3000.0,
    "cmp": 200.0,
    "latest_opm_pct": 5.0,
    "latest_sales_cr": 500.0,
    "company_name": "Weak Corp",
    "symbol": "WEAKCORP",
    "url": "https://www.screener.in/company/WEAKCORP/",
    "mode": "Standalone",
    "about": "",
    "high_52w": 300.0,
    "low_52w": 150.0,
    "net_worth_cr": 400.0,
    "book_val": 100.0,
    "div_yield": 0.0,
    "interest_coverage": 1.2,
    "fii_pct": 2.0,
    "dii_pct": 1.0,
}


def test_batch_scan_filters_weak_stock():
    """Good stock should pass min_score=65; weak should be filtered out."""
    syms = ["GOOD", "WEAK"]
    data_map = {"GOOD": _GOOD_DATA, "WEAK": _WEAK_DATA}

    with patch("screener_batch_scanner.fetch_screener_data", side_effect=lambda s: data_map.get(s, {"ok": False})):
        results = run_batch_scan(
            symbols=syms,
            min_score=65,
            sleep_between=0,
            max_workers=1,
        )

    assert len(results) == 1
    assert results[0]["Symbol"] == "GOOD"
    assert results[0]["Score"] >= 65


def test_batch_scan_sorted_by_score_desc():
    """Results must be sorted highest score first."""
    syms = ["WEAK", "GOOD", "GOOD2"]
    data_map = {"GOOD": _GOOD_DATA, "WEAK": _WEAK_DATA, "GOOD2": _GOOD_DATA}

    with patch("screener_batch_scanner.fetch_screener_data", side_effect=lambda s: data_map.get(s, {"ok": False})):
        results = run_batch_scan(
            symbols=syms,
            min_score=0,
            sleep_between=0,
            max_workers=1,
        )

    scores = [r["Score"] for r in results]
    assert scores == sorted(scores, reverse=True), "Results not sorted by score descending"


def test_batch_scan_debt_free_filter():
    """debt_free_only=True must exclude stocks with D/E > 0.5."""
    syms = ["GOOD", "WEAK"]
    data_map = {"GOOD": _GOOD_DATA, "WEAK": _WEAK_DATA}

    with patch("screener_batch_scanner.fetch_screener_data", side_effect=lambda s: data_map.get(s, {"ok": False})):
        results = run_batch_scan(
            symbols=syms,
            min_score=0,
            debt_free_only=True,
            sleep_between=0,
            max_workers=1,
        )

    for r in results:
        de = r.get("D/E")
        assert de is None or de <= 0.5, f"{r['Symbol']} has D/E={de} but debt_free_only=True"


def test_batch_scan_roce_filter():
    """min_roce=15 must exclude stocks with ROCE < 15."""
    syms = ["GOOD", "WEAK"]
    data_map = {"GOOD": _GOOD_DATA, "WEAK": _WEAK_DATA}

    with patch("screener_batch_scanner.fetch_screener_data", side_effect=lambda s: data_map.get(s, {"ok": False})):
        results = run_batch_scan(
            symbols=syms,
            min_score=0,
            min_roce=15.0,
            sleep_between=0,
            max_workers=1,
        )

    for r in results:
        roce = r.get("ROCE %")
        assert roce is None or roce >= 15.0, f"{r['Symbol']} ROCE={roce} failed min_roce=15 filter"


def test_curated_stock_list_no_duplicates():
    """Curated stock list must have no duplicates."""
    assert len(CURATED_NSE_STOCKS) == len(set(CURATED_NSE_STOCKS)), "Duplicate symbols in CURATED_NSE_STOCKS"


def test_batch_scan_handles_network_error_gracefully():
    """A failing fetch should not crash the batch scan."""
    def _always_fail(sym):
        raise ConnectionError("Network error")

    with patch("screener_batch_scanner.fetch_screener_data", side_effect=_always_fail):
        results = run_batch_scan(
            symbols=["TCS", "RELIANCE"],
            min_score=0,
            sleep_between=0,
            max_workers=1,
        )

    assert results == [], "Expected empty list when all fetches fail"
