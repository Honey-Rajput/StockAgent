"""
nitin_indicators.py
Python implementations of @finallynitin TradingView indicators:
  1. Simple Volume with Pocket Pivots (up-day vol > max down-day vol of past 10 sessions)
  2. Burst Power (5%/10%/19% explosive move DNA score)
  3. Simple Range (NR7, BB-vs-KC Squeeze compression, ADR%)
  4. Horizontal Ray from Specified Date (anchor High/Low/Close + distance %)
"""

import numpy as np
import pandas as pd


def compute_pocket_pivot(df: pd.DataFrame, lookback: int = 10, recent_window: int = 20) -> dict:
    """
    Pocket Pivot (Gil Morales / Chris Kacher):
      Today's Close > Yesterday's Close AND Today's Volume > max(Volume on down days in prior `lookback` bars).
    Also counts how many Pocket Pivots occurred in the last `recent_window` sessions.
    """
    if df is None or len(df) < lookback + 2:
        return {"is_pocket_pivot": False, "pp_vol_ratio": 0.0, "pp_count_20d": 0}

    close = df["Close"].astype(float).values
    vol = df["Volume"].astype(float).values
    n = len(close)

    def _is_pp_at(idx: int) -> tuple[bool, float]:
        if idx < lookback or close[idx] <= close[idx - 1]:
            return False, 0.0
        down_vols = [
            vol[j]
            for j in range(idx - lookback, idx)
            if j >= 1 and close[j] < close[j - 1]
        ]
        max_down_vol = max(down_vols) if down_vols else 0.0
        if max_down_vol <= 0:
            # No down days in lookback: compare against lookback avg vol
            avg_v = float(np.mean(vol[idx - lookback:idx]))
            ratio = float(vol[idx] / avg_v) if avg_v > 0 else 0.0
            return ratio >= 1.2, round(ratio, 2)
        ratio = float(vol[idx] / max_down_vol)
        return vol[idx] > max_down_vol, round(ratio, 2)

    is_pp, pp_ratio = _is_pp_at(n - 1)
    start_w = max(lookback, n - recent_window)
    pp_count = sum(1 for i in range(start_w, n) if _is_pp_at(i)[0])

    return {
        "is_pocket_pivot": bool(is_pp),
        "pp_vol_ratio": pp_ratio,
        "pp_count_20d": int(pp_count),
    }


def compute_burst_power(df: pd.DataFrame, lookback_bars: int = 756) -> dict:
    """
    Burst Power (@finallynitin):
      Counts 5%+, 10%+, and 19%+ daily gains over lookback_bars (default ~3 years = 756 trading days).
      power_value = round((count_5 / 5.0) + (count_10 / 2.0) + (count_19 / 0.5))
      Green >= 15, Orange 10-14, Red < 10.
    """
    if df is None or len(df) < 10:
        return {"burst_power": 0, "count_5": 0, "count_10": 0, "count_19": 0, "max_move_pct": 0.0, "burst_tier": "🔴 Low"}

    sub = df.tail(lookback_bars)
    close = sub["Close"].astype(float).values
    prev_close = np.roll(close, 1)
    prev_close[0] = np.nan

    with np.errstate(divide="ignore", invalid="ignore"):
        moves = np.where(prev_close > 0, (close - prev_close) / prev_close * 100.0, np.nan)

    valid = moves[np.isfinite(moves)]
    if len(valid) == 0:
        return {"burst_power": 0, "count_5": 0, "count_10": 0, "count_19": 0, "max_move_pct": 0.0, "burst_tier": "🔴 Low"}

    c5 = int(np.sum((valid >= 5.0) & (valid < 10.0)))
    c10 = int(np.sum((valid >= 10.0) & (valid < 19.0)))
    c19 = int(np.sum(valid >= 19.0))
    max_move = round(float(np.max(valid)), 2)

    power = int(round((c5 / 5.0) + (c10 / 2.0) + (c19 / 0.5)))
    if power >= 15:
        tier = "🟢 High"
    elif power >= 10:
        tier = "🟠 Med"
    else:
        tier = "🔴 Low"

    return {
        "burst_power": power,
        "count_5": c5,
        "count_10": c10,
        "count_19": c19,
        "max_move_pct": max_move,
        "burst_tier": tier,
    }


def compute_simple_range_squeeze(df: pd.DataFrame, nr_len: int = 7, adr_len: int = 20) -> dict:
    """
    Simple Range (@finallynitin):
      - NR7: Today's (High - Low) < min(High - Low over prior nr_len-1 bars)
      - BB vs KC Squeeze: High (KC 1.0x), Mid (KC 1.5x), Low (KC 2.0x), Fired, None
      - ADR%: 100 * (SMA(High / Low, adr_len) - 1)
    """
    if df is None or len(df) < 22:
        return {"adr_pct": 0.0, "is_nr7": False, "sqz_state": "🔵 None", "range_pct": 0.0}

    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)

    hl_diff = high - low
    curr_diff = float(hl_diff.iloc[-1])
    prev_min_diff = float(hl_diff.iloc[-nr_len:-1].min()) if len(hl_diff) >= nr_len else curr_diff
    is_nr7 = bool(curr_diff < prev_min_diff)

    curr_high = float(high.iloc[-1])
    range_pct = round(((curr_high - float(low.iloc[-1])) * 100.0 / curr_high), 2) if curr_high > 0 else 0.0

    # ADR% = 100 * (SMA(high/low, 20) - 1)
    hl_ratio = high / low.replace(0, np.nan)
    adr_val = float(hl_ratio.rolling(adr_len).mean().iloc[-1])
    adr_pct = round(100.0 * (adr_val - 1.0), 2) if pd.notna(adr_val) else 0.0

    # BB (20, 2.0) vs Keltner (20, 1.0 / 1.5 / 2.0)
    ma = close.rolling(20).mean().iloc[-1]
    dev_bb = close.rolling(20).std(ddof=0).iloc[-1]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    dev_kc = tr.rolling(20).mean().iloc[-1]

    sqz_state = "🔵 None"
    if pd.notna(ma) and pd.notna(dev_bb) and pd.notna(dev_kc):
        up_bb = ma + dev_bb * 2.0
        lo_bb = ma - dev_bb * 2.0
        if lo_bb >= (ma - dev_kc) and up_bb <= (ma + dev_kc):
            sqz_state = "🔴 High Sqz"
        elif lo_bb >= (ma - dev_kc * 1.5) and up_bb <= (ma + dev_kc * 1.5):
            sqz_state = "🟠 Mid Sqz"
        elif lo_bb >= (ma - dev_kc * 2.0) and up_bb <= (ma + dev_kc * 2.0):
            sqz_state = "🟡 Low Sqz"
        elif lo_bb < (ma - dev_kc * 2.0) and up_bb > (ma + dev_kc * 2.0):
            sqz_state = "🟢 Fired"

    return {
        "adr_pct": adr_pct,
        "is_nr7": is_nr7,
        "sqz_state": sqz_state,
        "range_pct": range_pct,
    }


def compute_date_ray(df: pd.DataFrame, anchor_date: str, price_source: str = "High") -> dict:
    """
    Horizontal Ray from Specified Date (@finallynitin):
      Finds the first bar on or after `anchor_date` (YYYY-MM-DD), locks `price_source`
      ('High', 'Low', 'Close', 'Open'), and returns ray_level, is_above, dist_pct.
    """
    if df is None or df.empty or not anchor_date:
        return {"ray_level": None, "is_above": False, "dist_pct": 0.0, "anchor_found": None}

    work = df.copy()
    if "Date" in work.columns:
        work["_dt"] = pd.to_datetime(work["Date"]).dt.tz_localize(None)
    else:
        work["_dt"] = pd.to_datetime(work.index).tz_localize(None)

    target_dt = pd.to_datetime(anchor_date).tz_localize(None)
    matched = work[work["_dt"] >= target_dt]
    if matched.empty:
        return {"ray_level": None, "is_above": False, "dist_pct": 0.0, "anchor_found": None}

    row = matched.iloc[0]
    col = price_source if price_source in row else "High"
    lvl = float(row[col])
    curr_close = float(work["Close"].iloc[-1])
    is_above = bool(curr_close > lvl) if lvl > 0 else False
    dist_pct = round(((curr_close - lvl) / lvl) * 100.0, 2) if lvl > 0 else 0.0
    anchor_str = row["_dt"].strftime("%Y-%m-%d")

    return {
        "ray_level": round(lvl, 2),
        "is_above": is_above,
        "dist_pct": dist_pct,
        "anchor_found": anchor_str,
    }


def compute_combined_up_down_dots(
    df: pd.DataFrame,
    lookback_days: int = 15,
    min_pct: float = 5.0,
    min_volume: int = 500_000,
) -> dict:
    """
    Combined Up/Down with Volume (@imanasarora — TradingView 66J0xpC1):
      Plots a purple dot when |% change| >= min_pct (default 5%) AND Volume >= min_volume (default 500,000).
      Counts total dots, up dots, down dots, and latest dot over the recent `lookback_days` sessions.
    """
    empty = {
        "dot_count": 0,
        "up_dot_count": 0,
        "down_dot_count": 0,
        "has_recent_dot": False,
        "last_dot_date": None,
        "last_dot_pct": 0.0,
    }
    if df is None or len(df) < 2:
        return empty

    work = df.tail(lookback_days + 1).copy()
    close = work["Close"].astype(float)
    vol = work["Volume"].astype(float)
    pct_chg = close.pct_change() * 100.0

    # Evaluate only the last `lookback_days` bars
    pct_eval = pct_chg.iloc[1:]
    vol_eval = vol.iloc[1:]
    is_dot = (pct_eval.abs() >= min_pct) & (vol_eval >= min_volume)

    if not bool(is_dot.any()):
        return empty

    dot_pcts = pct_eval[is_dot]
    up_cnt = int((dot_pcts > 0).sum())
    dn_cnt = int((dot_pcts < 0).sum())
    last_idx = dot_pcts.index[-1]
    if "Date" in work.columns:
        last_dt = str(work.loc[last_idx, "Date"])[:10]
    else:
        last_dt = str(last_idx)[:10]

    return {
        "dot_count": up_cnt + dn_cnt,
        "up_dot_count": up_cnt,
        "down_dot_count": dn_cnt,
        "has_recent_dot": True,
        "last_dot_date": last_dt,
        "last_dot_pct": round(float(dot_pcts.iloc[-1]), 2),
    }


def compute_all_nitin_metrics(df: pd.DataFrame) -> dict:
    """Compute Pocket Pivot, Burst Power, Simple Range / Squeeze, and 15d Up/Down Dots in one call."""
    res = {}
    res.update(compute_pocket_pivot(df))
    res.update(compute_burst_power(df))
    res.update(compute_simple_range_squeeze(df))
    res.update(compute_combined_up_down_dots(df, lookback_days=15))
    return res
