"""Unit tests for Increasing Volume & Full-Universe Squeeze/NR7 tabs (no network)."""

from unittest.mock import patch
import pandas as pd

from tabs.tab_volume_squeeze import (
    compute_volume_ramp_metrics,
    scan_all_stocks_volume_and_squeeze,
)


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
