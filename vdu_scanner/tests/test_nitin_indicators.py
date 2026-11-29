import numpy as np
import pandas as pd

from nitin_indicators import (
    compute_pocket_pivot,
    compute_burst_power,
    compute_simple_range_squeeze,
    compute_date_ray,
    compute_all_nitin_metrics,
)


def _sample_ohlcv(n=60):
    dates = pd.date_range(end="2026-11-27", periods=n, freq="B")
    rng = np.random.default_rng(42)
    closes = 100.0 + np.cumsum(rng.normal(0.3, 1.2, size=n))
    closes = np.maximum(closes, 20.0)
    highs = closes * 1.015
    lows = closes * 0.985
    opens = closes * 0.998
    vols = rng.integers(100_000, 300_000, size=n)
    return pd.DataFrame({
        "Date": dates,
        "Open": opens,
        "High": highs,
        "Low": lows,
        "Close": closes,
        "Volume": vols,
    })


def test_pocket_pivot_triggers_on_up_day_beating_down_vols():
    df = _sample_ohlcv(30)
    # Make last day an up day with huge volume
    df.loc[df.index[-1], "Close"] = df["Close"].iloc[-2] * 1.03
    df.loc[df.index[-1], "Volume"] = 1_500_000
    res = compute_pocket_pivot(df)
    assert res["is_pocket_pivot"] is True
    assert res["pp_vol_ratio"] > 1.0
    assert res["pp_count_20d"] >= 1


def test_burst_power_counts_moves():
    df = _sample_ohlcv(40)
    # Inject one +6% move, one +12% move, one +20% move
    df.loc[df.index[10], "Close"] = df["Close"].iloc[9] * 1.06
    df.loc[df.index[20], "Close"] = df["Close"].iloc[19] * 1.12
    df.loc[df.index[30], "Close"] = df["Close"].iloc[29] * 1.20
    res = compute_burst_power(df)
    assert res["count_5"] >= 1
    assert res["count_10"] >= 1
    assert res["count_19"] >= 1
    assert res["burst_power"] >= 2
    assert res["max_move_pct"] >= 19.0


def test_simple_range_squeeze_and_adr():
    df = _sample_ohlcv(40)
    # Make last bar very narrow (NR7)
    c = df["Close"].iloc[-1]
    df.loc[df.index[-1], "High"] = c * 1.001
    df.loc[df.index[-1], "Low"] = c * 0.999
    res = compute_simple_range_squeeze(df)
    assert res["is_nr7"] is True
    assert res["adr_pct"] > 0.0
    assert isinstance(res["sqz_state"], str)


def test_date_ray_and_combined_metrics():
    df = _sample_ohlcv(40)
    anchor = df["Date"].iloc[10].strftime("%Y-%m-%d")
    ray = compute_date_ray(df, anchor, price_source="High")
    assert ray["ray_level"] == round(float(df["High"].iloc[10]), 2)
    assert ray["anchor_found"] == anchor
    combined = compute_all_nitin_metrics(df)
    assert "is_pocket_pivot" in combined
    assert "burst_power" in combined
    assert "adr_pct" in combined
