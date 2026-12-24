"""Unit tests for Increasing Volume & Full-Universe Squeeze/NR7 tabs (no network)."""

from unittest.mock import patch
import pandas as pd

from tabs.tab_volume_squeeze import (
    attach_delivery_metrics,
    compute_volume_ramp_metrics,
    filter_increasing_volume_by_trend,
    format_delivery_trail,
    scan_all_stocks_volume_and_squeeze,
    compute_tab_rank_score,
    rank_and_sort_rows,
)
from data_fetcher import parse_nse_delivery_csv


def _make_df(closes: list[float], vols: list[float], ranges: list[float] | None = None) -> pd.DataFrame:
    n = len(closes)
    dates = pd.bdate_range("2025-01-01", periods=n)
    rng = ranges if ranges is not None else [2.0] * n
    highs = [c + r / 2.0 for c, r in zip(closes, rng)]
    lows = [c - r / 2.0 for c, r in zip(closes, rng)]
    return pd.DataFrame({
        "Date": dates,
        "Open": closes,
        "High": highs,
        "Low": lows,
        "Close": closes,
        "Volume": vols,
    })


def test_volume_ramp_consecutive_streak_and_avg_ratio():
    # 20 baseline days at 100,000 followed by 4 strictly increasing days: 120k, 160k, 210k, 300k
    closes = [200.0 + i * 0.5 for i in range(25)]
    vols = [100_000] * 21 + [120_000, 160_000, 210_000, 300_000]
    df = _make_df(closes, vols)

    m = compute_volume_ramp_metrics(df)
    assert m is not None
    assert m["consec_vol_days"] == 4
    # Prior 20d average excludes today (300k): (17*100k + 120k + 160k + 210k) / 20 = 109,500 -> ~2.74x
    assert m["vol_vs_20"] > 2.5
    assert m["curr_vol"] == 300_000


def test_volume_ramp_streak_zero_when_volume_drops():
    closes = [200.0] * 25
    vols = [100_000] * 23 + [250_000, 150_000]
    df = _make_df(closes, vols)

    m = compute_volume_ramp_metrics(df)
    assert m is not None
    assert m["consec_vol_days"] == 0


def test_scan_all_stocks_captures_high_squeeze_and_fired():
    # High squeeze: wide ranges early then tight flat closes & tiny ranges on last 20 bars
    high_sqz_closes = [100.0 + (i % 4) * 5.0 for i in range(15)] + [105.0] * 20
    high_sqz_ranges = [8.0] * 15 + [0.4] * 20
    high_sqz_df = _make_df(high_sqz_closes, [150_000] * 35, ranges=high_sqz_ranges)

    # Fired squeeze: flat tight bars followed by huge breakout bar
    fired_closes = [100.0] * 34 + [118.0]
    fired_ranges = [0.5] * 34 + [10.0]
    fired_df = _make_df(fired_closes, [150_000] * 34 + [600_000], ranges=fired_ranges)

    fake_bulk = {"HIGHCOIL": high_sqz_df, "FIREDUP": fired_df}
    with patch("tabs.tab_volume_squeeze.bulk_get_cached_ohlcv", return_value=fake_bulk), \
         patch("tabs.tab_volume_squeeze.fetch_sector_map", return_value={"HIGHCOIL": "IT", "FIREDUP": "IT"}):
        rows = scan_all_stocks_volume_and_squeeze(symbols=["HIGHCOIL", "FIREDUP"])

    by_sym = {r["symbol"]: r for r in rows}
    assert set(by_sym.keys()) == {"HIGHCOIL", "FIREDUP"}
    assert by_sym["HIGHCOIL"]["sqz_state"] in ("🔴 High Sqz", "🟠 Mid Sqz")
    assert by_sym["FIREDUP"]["sqz_state"] == "🟢 Fired"
    assert by_sym["FIREDUP"]["vol_vs_20"] >= 3.5


def test_rank_and_sort_rows_assigns_1_based_ranks_and_orders_correctly():
    strong_vol = {
        "symbol": "STRONG", "consec_vol_days": 5, "vol_vs_20": 3.5, "day_change_pct": 4.2,
        "is_pocket_pivot": True, "pp_count_20d": 3, "burst_power": 20,
        "up_dot_count": 2, "down_dot_count": 0, "adr_pct": 2.5,
        "is_nr7": True, "sqz_state": "🔴 High Sqz",
    }
    weak_vol = {
        "symbol": "WEAK", "consec_vol_days": 2, "vol_vs_20": 1.1, "day_change_pct": 0.2,
        "is_pocket_pivot": False, "pp_count_20d": 0, "burst_power": 2,
        "up_dot_count": 0, "down_dot_count": 1, "adr_pct": 7.5,
        "is_nr7": False, "sqz_state": "🟠 Mid Sqz",
    }
    for kind in ("volume", "nr_low", "high_mid", "fired"):
        assert compute_tab_rank_score(strong_vol, kind) > compute_tab_rank_score(weak_vol, kind)
        ranked = rank_and_sort_rows([weak_vol, strong_vol], tab_kind=kind, sort_by="🏆 Rank Score ↓")
        assert [r["symbol"] for r in ranked] == ["STRONG", "WEAK"]
        assert [r["rank"] for r in ranked] == [1, 2]
        assert ranked[0]["rank_score"] > ranked[1]["rank_score"]


def test_parse_nse_delivery_csv_and_attach_sort():
    sample_csv = (
        "SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n"
        "RELIANCE, EQ, 22-Dec-2026, 2500, 2510, 2530, 2495, 2520, 2520, 2515, 1000000, 25000, 50000, 625000, 62.50\n"
        "INFY, EQ, 22-Dec-2026, 1800, 1805, 1820, 1795, 1810, 1810, 1808, 500000, 9000, 30000, 220000, 44.00\n"
        "RELIANCE, BE, 22-Dec-2026, 2500, 2500, 2500, 2500, 2500, 2500, 2500, 100, 2.5, 5, 100, 100.00\n"
        "BROKEN, EQ, 22-Dec-2026, 100, 100, 100, 100, 100, 100, 100, 500, 0.5, 5, -, -\n"
    )
    parsed = parse_nse_delivery_csv(sample_csv)
    assert set(parsed.keys()) == {"RELIANCE", "INFY"}
    assert parsed["RELIANCE"] == {"deliv_pct": 62.5, "deliv_qty": 625000}
    assert parsed["INFY"] == {"deliv_pct": 44.0, "deliv_qty": 220000}

    base_rows = [
        {"symbol": "INFY", "consec_vol_days": 3, "vol_vs_20": 1.8, "day_change_pct": 1.2},
        {"symbol": "MISSING", "consec_vol_days": 4, "vol_vs_20": 2.5, "day_change_pct": 2.0},
        {"symbol": "RELIANCE", "consec_vol_days": 3, "vol_vs_20": 1.5, "day_change_pct": 0.9},
    ]
    enriched = attach_delivery_metrics(base_rows, {"date": "2026-12-22", "data": parsed})
    ranked = rank_and_sort_rows(enriched, tab_kind="volume", sort_by="Delivery % ↓")
    assert [r["symbol"] for r in ranked] == ["RELIANCE", "INFY", "MISSING"]
    assert ranked[0]["delivery_pct"] == 62.5
    assert ranked[2]["delivery_pct"] is None
    assert ranked[0]["delivery_date"] == "2026-12-22"

    trail_up, rising_up = format_delivery_trail([
        {"date": "2026-12-20", "deliv_pct": 41.2},
        {"date": "2026-12-21", "deliv_pct": 48.5},
        {"date": "2026-12-22", "deliv_pct": 62.5},
    ])
    assert trail_up == "41.2% → 48.5% → 62.5%"
    assert rising_up is True

    trail_mix, rising_mix = format_delivery_trail([
        {"date": "2026-12-20", "deliv_pct": 55.0},
        {"date": "2026-12-21", "deliv_pct": 40.0},
        {"date": "2026-12-22", "deliv_pct": 44.0},
    ])
    assert trail_mix == "55.0% → 40.0% → 44.0%"
    assert rising_mix is False

    bundle_3d = {
        "date": "2026-12-22",
        "dates": ["2026-12-20", "2026-12-21", "2026-12-22"],
        "data": parsed,
        "history": {
            "RELIANCE": [
                {"date": "2026-12-20", "deliv_pct": 41.2, "deliv_qty": 100},
                {"date": "2026-12-21", "deliv_pct": 48.5, "deliv_qty": 200},
                {"date": "2026-12-22", "deliv_pct": 62.5, "deliv_qty": 625000},
            ]
        },
    }
    enriched_3d = attach_delivery_metrics(base_rows, bundle_3d)
    rel = next(r for r in enriched_3d if r["symbol"] == "RELIANCE")
    assert rel["delivery_trail"] == "41.2% → 48.5% → 62.5%"
    assert rel["delivery_rising_3d"] is True


def test_trend_30sma_detection_and_top10_downtrend_filter():
    # Uptrend stock: 60 bars rising steadily
    up_closes = [100.0 + i * 1.5 for i in range(60)]
    up_df = _make_df(up_closes, [100_000] * 57 + [130_000, 170_000, 220_000])
    up_m = compute_volume_ramp_metrics(up_df)
    assert up_m is not None
    assert up_m["above_30sma"] is True
    assert up_m["trend_label"] == "🟢 Uptrend"
    assert up_m["pct_vs_30sma"] > 0

    # Downtrend stock: 60 bars falling steadily
    dn_closes = [200.0 - i * 1.5 for i in range(60)]
    dn_df = _make_df(dn_closes, [100_000] * 57 + [130_000, 170_000, 220_000])
    dn_m = compute_volume_ramp_metrics(dn_df)
    assert dn_m is not None
    assert dn_m["above_30sma"] is False
    assert dn_m["trend_label"] == "🔴 Downtrend"
    assert dn_m["pct_vs_30sma"] < 0

    # Default filter keeps ALL above-30SMA rows + up to 10 downtrend rows
    rows = [
        {"symbol": f"UP{i}", "trend_label": "🟢 Uptrend", "above_30sma": True, "rank_score": 80 - i}
        for i in range(3)
    ] + [
        {"symbol": f"AB{i}", "trend_label": "🟡 Above 30 SMA", "above_30sma": True, "rank_score": 70 - i}
        for i in range(2)
    ] + [
        {"symbol": f"DN{i}", "trend_label": "🔴 Downtrend", "above_30sma": False, "rank_score": 60 - i}
        for i in range(15)
    ]
    mixed = filter_increasing_volume_by_trend(rows, "Above 30 SMA (+ Top 10 Downtrend)", max_downtrend=10)
    assert len(mixed) == 15  # 3 uptrend + 2 above 30 SMA + 10 downtrend
    assert sum(1 for r in mixed if "Downtrend" in r["trend_label"]) == 10
    assert [r["rank"] for r in mixed] == list(range(1, 16))

    only_above = filter_increasing_volume_by_trend(rows, "Uptrend / Above 30 SMA Only")
    assert len(only_above) == 5
    assert all("Downtrend" not in r["trend_label"] for r in only_above)

