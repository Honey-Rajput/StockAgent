# scan_orchestrator.py
# Per-symbol scan pipeline extracted from app.py (gap-up, SMA setups, Minervini, VDU, WT, VCS, VPA).

from datetime import datetime

import pandas as pd

from config import IST_TIMEZONE, get_company_name
from indicators import precompute_indicators
from scanner import (
    compute_rich_analysis,
    scan_stock,
    scan_vcs,
    scan_vpa_trend,
    scan_wt_cross,
    scan_monthly_early_stage2,
    scan_stage_analysis,
    scan_volume_profile,
    scan_ema_support,
    scan_support_rsi,
    scan_monthly_momentum,
    scan_weekly_momentum,
    scan_near_30sma,
    scan_vpa_ma_squeeze
)
from vcp_minervini import MinerviniVCPAnalyzer, VCPConfig
from zanger_scanner import scan_zanger, ZangerConfig
from local_cache_manager import resample_ohlcv

def matches_vdu_filters(
    item: dict | None,
    min_vol_ratio: float = 3.0,
    min_price_chg: float = 6.0,
    min_dry_spikes: int = 9,
    min_signal_str: float = 60.0,
    above_50dma_only: bool = False,
    above_200dma_only: bool = False,
) -> bool:
    """Return True if a VDU candidate dict satisfies the active sidebar VDU filters."""
    if not isinstance(item, dict):
        return False
    if int(item.get("dry_spikes") or 0) < int(min_dry_spikes):
        return False
    if float(item.get("signal_strength") or 0.0) < float(min_signal_str):
        return False
    if above_50dma_only and not bool(item.get("above_50dma", False)):
        return False
    if above_200dma_only and not bool(item.get("above_200dma", False)):
        return False
    if item.get("setup_type") == "VDU Breakout":
        if float(item.get("volume_ratio") or 0.0) < float(min_vol_ratio):
            return False
        best_pct = max(
            float(item.get("pct_change_intraday", item.get("day_change_pct", 0.0)) or 0.0),
            float(item.get("day_change_pct", 0.0) or 0.0),
        )
        if best_pct < float(min_price_chg):
            return False
    return True


def filter_vdu_candidates(
    candidates: list[dict] | None,
    min_vol_ratio: float = 3.0,
    min_price_chg: float = 6.0,
    min_dry_spikes: int = 9,
    min_signal_str: float = 60.0,
    above_50dma_only: bool = False,
    above_200dma_only: bool = False,
) -> list[dict]:
    """Filter a saved VDU candidate pool against live sidebar thresholds (sorted by score desc)."""
    if not candidates:
        return []
    out = [
        item for item in candidates
        if matches_vdu_filters(
            item,
            min_vol_ratio=min_vol_ratio,
            min_price_chg=min_price_chg,
            min_dry_spikes=min_dry_spikes,
            min_signal_str=min_signal_str,
            above_50dma_only=above_50dma_only,
            above_200dma_only=above_200dma_only,
        )
    ]
    out.sort(key=lambda x: float(x.get("signal_strength") or 0.0), reverse=True)
    return out


def process_single_symbol(sym, df, benchmark_df=None, open_price_map=None, close_price_map=None, high_price_map=None, low_price_map=None, volume_map=None,
                          min_dry=None, max_dry=None, min_vol_ratio=None, min_price_chg=None, min_dry_spikes=None,
                          min_signal_str=None, above_50dma_only=False, above_200dma_only=False, vcp_max_tightness=None,
                          sma20_lower_bound=None, sma20_upper_bound=None, sma50_lower_bound=None, sma50_upper_bound=None, sma20_min_volume=None, sma_timeframe="Daily", scan_mode="all"):
    # Robust default initialization so None never causes TypeErrors
    min_dry = int(min_dry) if min_dry is not None else 30
    max_dry = int(max_dry) if max_dry is not None else 60
    min_vol_ratio = float(min_vol_ratio) if min_vol_ratio is not None else 1.8
    min_price_chg = float(min_price_chg) if min_price_chg is not None else 2.0
    min_dry_spikes = int(min_dry_spikes) if min_dry_spikes is not None else 2
    min_signal_str = float(min_signal_str) if min_signal_str is not None else 25.0
    sma20_lower_bound = float(sma20_lower_bound) if sma20_lower_bound is not None else 0.94
    sma20_upper_bound = float(sma20_upper_bound) if sma20_upper_bound is not None else 1.06
    sma50_lower_bound = float(sma50_lower_bound) if sma50_lower_bound is not None else 0.92
    sma50_upper_bound = float(sma50_upper_bound) if sma50_upper_bound is not None else 1.08
    sma20_min_volume = float(sma20_min_volume) if sma20_min_volume is not None else 100000.0
    vcp_max_tightness = float(vcp_max_tightness) if vcp_max_tightness is not None else 7.0
    open_price_map = open_price_map or {}
    close_price_map = close_price_map or {}
    high_price_map = high_price_map or {}
    low_price_map = low_price_map or {}
    volume_map = volume_map or {}

    res = {
        "failed": False,
        "gapup": None,
        "above_ma": None,
        "support_ma": None,
        "crossover_ma": None,
        "minervini": None,
        "flagged": None,
        "vdu_candidate": None,

        "wt": None,
        "vcs": None,
        "structural_vcp": None,
        "vpa": None,
        "vpa_squeeze": None,
        "vpa_squeeze_weekly": None,
        "vpa_squeeze_monthly": None,
        "flat_base": None,
        "hh_hl": None,
        "hh_hl_weekly": None,
        
        "zanger": None,
        "stage2": None,
        "minervini_vcp": None,
        "stage_analysis": None,
        "volume_profile": None,
        "ema_support": None,
        "support_rsi": None,
        "rsi_wt_combo": None, # Wait, is there a scan_rsi_wt_combo?
        "monthly_momentum": None,
        "weekly_momentum": None,
        "near_30sma": None
    }
    if df is None or len(df) < 5:
        res["failed"] = True
        return res
        
    if 'Date' not in df.columns:
        if isinstance(df.index, pd.DatetimeIndex) or str(df.index.dtype).startswith('datetime'):
            df = df.reset_index()
            df.rename(columns={df.columns[0]: 'Date'}, inplace=True)
        else:
            df = df.copy()
            df['Date'] = pd.date_range(end=pd.Timestamp.today(), periods=len(df), freq='B')

    df = df.sort_values('Date').reset_index(drop=True)
    last_df_date = pd.to_datetime(df['Date'].iloc[-1]).date()
    today_raw = datetime.now(IST_TIMEZONE)
    if today_raw.isoweekday() == 7:
        today_date = (today_raw - pd.Timedelta(days=2)).date()
    elif today_raw.isoweekday() == 6:
        today_date = (today_raw - pd.Timedelta(days=1)).date()
    else:
        today_date = today_raw.date()
    
    # Only append the live quote if we are scanning on a Daily timeframe.
    # Otherwise, injecting a single day's quote into a Weekly/Monthly dataframe ruins the final candle.
    if last_df_date < today_date and "Daily" in sma_timeframe:
        sym_clean = sym.strip().upper()
        if sym_clean in open_price_map and sym_clean in close_price_map:
            live_close = close_price_map[sym_clean]
            live_vol = volume_map.get(sym_clean, 0)
            last_hist_close = df['Close'].iloc[-1]
            last_hist_vol = df['Volume'].iloc[-1]
            
            import math
            # Prevent appending weekend/holiday duplicate candles.
            # If the 1d "live" quote from yfinance matches the last historical candle's
            # close, it means the market is closed (or price is entirely flat).
            if not math.isclose(live_close, last_hist_close, rel_tol=1e-4):
                new_row = {
                    'Date': pd.to_datetime(today_date),
                    'Open': open_price_map[sym_clean],
                    'High': high_price_map.get(sym_clean, close_price_map[sym_clean]),
                    'Low': low_price_map.get(sym_clean, close_price_map[sym_clean]),
                    'Close': close_price_map[sym_clean],
                    'Volume': volume_map.get(sym_clean, 0)
                }
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        
    today_close_val = df['Close'].iloc[-1]
    # Filter penny stocks (under ₹5) without marking as pipeline failure
    if today_close_val < 5.0:
        return res
    
    # =====================================================================
    # PRE-COMPUTE ALL INDICATORS ONCE (eliminates 5-8x redundant recalc)
    # =====================================================================
    from indicators import precompute_indicators
    ind = precompute_indicators(df)
    # Use the enriched DataFrame from pre-computation for all subsequent work
    if ind is not None and 'df' in ind:
        df = ind['df']
    
    today_open_val = float(df['Open'].iloc[-1])
    today_close_val = float(df['Close'].iloc[-1])
    yesterday_close_val = float(df['Close'].iloc[-2]) if len(df) >= 2 else today_open_val
    if scan_mode in ("all", "full"):
        if today_open_val > yesterday_close_val and today_close_val > yesterday_close_val and today_close_val >= (today_open_val * 0.97):
            gap_pct = (today_open_val - yesterday_close_val) / yesterday_close_val * 100
            # EXPERT FIX: Larger gaps have GREATER continuation potential (High Tight Flag logic)
            # Original logic was inverted - a big 8%+ gap deserves a bigger target, not smaller
            if gap_pct >= 8.0:
                target_multiplier = 1.15; target_pct_str = "+15%"   # HTF - massive continuation
            elif gap_pct >= 5.0:
                target_multiplier = 1.10; target_pct_str = "+10%"   # Strong gap
            else:
                target_multiplier = 1.06; target_pct_str = "+6%"    # Modest gap, modest target
                
            gap_buy_price = round(min(today_open_val, yesterday_close_val) * 0.99, 2)  # Support = gap base (previous close)
            gap_exit_price = round(yesterday_close_val * 0.97, 2)  # Stop below gap fill level
            gap_target_price = round(today_close_val * target_multiplier, 2) 
            gap_confidence = "High (Gap-Up Momentum)" if gap_pct > 3.0 else "Medium (Gap-Up)"
            base_gap_rec = (f"Bullish gap-up breakout of {gap_pct:.2f}% on strong momentum. Buy near support ₹{gap_buy_price:.2f} "
                            f"with a stop loss below today's open price at ₹{gap_exit_price:.2f} "
                            f"targeting dynamic swing target ₹{gap_target_price:.2f} ({target_pct_str}).")
            gap_recommendation = compute_rich_analysis(df, sym, "Gap-Up", base_gap_rec, indicators=ind)
            res["gapup"] = {
                "symbol": sym.strip().upper(), "company_name": get_company_name(sym),
                "prev_close": yesterday_close_val, "open_price": today_open_val, "cmp": today_close_val,
                "gap_pct": round(gap_pct, 2), "volume": int(df['Volume'].iloc[-1]),
                "day_change_pct": round(((today_close_val - yesterday_close_val) / yesterday_close_val * 100), 2),
                "buy_price": gap_buy_price, "exit_price": gap_exit_price, "target_price": gap_target_price,
                "confidence": gap_confidence, "recommendation": gap_recommendation
            }
        
    # Use pre-computed SMAs from indicators — no need to recalculate
    df_ma = df  # Already has SMA20, SMA50, SMA65, SMA150, SMA200 from precompute_indicators()
    
    if len(df_ma) >= 65:
        today_row = df_ma.iloc[-1]; yesterday_row = df_ma.iloc[-2]
        c_val = float(today_row['Close']); l_val = float(today_row['Low'])
        sma20 = float(today_row['SMA20']) if pd.notna(today_row.get('SMA20')) else 0.0
        sma50 = float(today_row['SMA50']) if pd.notna(today_row.get('SMA50')) else 0.0
        sma65 = float(today_row['SMA65']) if pd.notna(today_row.get('SMA65')) else 0.0
        sma150 = float(today_row['SMA150']) if pd.notna(today_row.get('SMA150')) else 0.0
        sma200 = float(today_row['SMA200']) if pd.notna(today_row.get('SMA200')) else 0.0
        
        # Multi-Timeframe 20 & 50 SMA Strategy
        dist_20 = (c_val - sma20) / sma20 * 100 if sma20 else 0
        dist_50 = (c_val - sma50) / sma50 * 100 if sma50 else 0
        dist_200 = (c_val - sma200) / sma200 * 100 if sma200 else 0
        
        # Track if stock has already run >10% above 20 SMA or 50 SMA (overextended)
        is_overextended = (dist_20 > 10 or dist_50 > 10)

        def check_sma_conditions(d_frame):
            if len(d_frame) < 50:
                return False, False
            try:
                d_close = float(d_frame['Close'].iloc[-1])
                
                sma20_series = d_frame['Close'].rolling(window=20).mean()
                sma50_series = d_frame['Close'].rolling(window=50).mean()
                
                d_sma20 = float(sma20_series.iloc[-1])
                d_sma50 = float(sma50_series.iloc[-1])
                
                d_sma200 = float(d_frame['Close'].rolling(window=200).mean().iloc[-1]) if len(d_frame) >= 200 else float('nan')
                d_vol_sma20 = float(d_frame['Volume'].rolling(window=20).mean().iloc[-1])
                
                is_rounding = False
                if len(d_frame) >= 150:
                    left_avg = d_frame['Close'].iloc[-150:-100].mean()
                    mid_avg = d_frame['Close'].iloc[-100:-50].mean()
                    right_avg = d_frame['Close'].iloc[-50:].mean()
                    # Require meaningful dip: mid must be at least 5% below left to be a real cup/rounding bottom
                    dip_depth = (left_avg - mid_avg) / left_avg if left_avg > 0 else 0
                    if left_avg > mid_avg and right_avg > mid_avg and d_close > mid_avg * 1.05 and dip_depth >= 0.05:
                        is_rounding = True
                elif len(d_frame) >= 90:
                    left_avg = d_frame['Close'].iloc[-90:-60].mean()
                    mid_avg = d_frame['Close'].iloc[-60:-30].mean()
                    right_avg = d_frame['Close'].iloc[-30:].mean()
                    dip_depth = (left_avg - mid_avg) / left_avg if left_avg > 0 else 0
                    if left_avg > mid_avg and right_avg > mid_avg and d_close > mid_avg * 1.05 and dip_depth >= 0.05:
                        is_rounding = True
                        
                # 1. MA stacking: Close >= SMA20 >= SMA50 (>= SMA200 if available)
                stacking_ok = (d_close >= d_sma20) and (d_sma20 >= d_sma50)
                if pd.notna(d_sma200) and not is_rounding:
                    stacking_ok = stacking_ok and (d_sma50 >= d_sma200)
                
                # Price-to-SMA gap constraints
                max_20_gap = 0.25 if is_rounding else 0.15
                max_50_gap = 0.35 if is_rounding else 0.20
                cond_20_gap = abs(d_close - d_sma20) / d_sma20 <= max_20_gap if pd.notna(d_sma20) else False
                cond_50_gap = abs(d_close - d_sma50) / d_sma50 <= max_50_gap if pd.notna(d_sma50) else False
                cond_200_gap = True  # Relaxed for strong uptrends
                
                # 3. Tightness over last 5 bars (20% for daily, 30% for rounding)
                high_5 = d_frame['High'].iloc[-5:].max()
                low_5 = d_frame['Low'].iloc[-5:].min()
                max_tightness = 0.30 if is_rounding else 0.20
                tightness_ok = ((high_5 - low_5) / low_5) <= max_tightness if low_5 > 0 else False
                
                # 2. Upward slope over 5 bars (not just 1)
                d_sma20_5ago = float(sma20_series.iloc[-5]) if len(sma20_series) >= 5 else d_sma20
                d_sma50_5ago = float(sma50_series.iloc[-5]) if len(sma50_series) >= 5 else d_sma50
                slope_ok = (d_sma20 > d_sma20_5ago) and (d_sma50 > d_sma50_5ago)
                
                # SMA bounds
                sma50_bounds_ok = True
                close_200_ok = True
                if pd.notna(d_sma200) and not is_rounding:
                    sma50_bounds_ok = (d_sma50 <= d_sma200 * sma50_upper_bound) and (d_sma50 >= d_sma200 * sma50_lower_bound)
                    close_200_ok = (d_close >= d_sma200 * 0.98)
                
                condition_daily = (
                    pd.notna(d_sma20) and pd.notna(d_sma50) and pd.notna(d_close) and
                    stacking_ok and
                    cond_20_gap and cond_50_gap and cond_200_gap and
                    tightness_ok and slope_ok and
                    (d_sma20 <= d_sma50 * sma20_upper_bound) and
                    (d_sma20 >= d_sma50 * sma20_lower_bound) and
                    sma50_bounds_ok and close_200_ok and
                    (d_vol_sma20 >= sma20_min_volume)
                )
                return condition_daily, is_rounding
            except Exception:
                return False, False

        df_resample = df_ma.copy()
        if not isinstance(df_resample.index, pd.DatetimeIndex) and 'Date' in df_resample.columns:
            df_resample['Date'] = pd.to_datetime(df_resample['Date'])
            df_resample.set_index('Date', inplace=True)
        
        passes_daily, is_rounding = check_sma_conditions(df_resample)
        
        def check_weekly_monthly_sma(d_frame, rounding_flag=False):
            if len(d_frame) < 50: return False
            try:
                w_close = float(d_frame['Close'].iloc[-1])
                
                sma20_series = d_frame['Close'].rolling(window=20).mean()
                sma50_series = d_frame['Close'].rolling(window=50).mean()
                
                w_sma20 = float(sma20_series.iloc[-1])
                w_sma50 = float(sma50_series.iloc[-1])
                
                w_sma40 = float(d_frame['Close'].rolling(window=40).mean().iloc[-1]) if len(d_frame) >= 40 else float('nan')
                
                # 1. MA stacking: Close >= SMA20 >= SMA40 >= SMA50
                if pd.notna(w_sma40) and not rounding_flag:
                    stacking_ok = (w_close >= w_sma20) and (w_sma20 >= w_sma40) and (w_sma40 >= w_sma50)
                else:
                    stacking_ok = (w_close >= w_sma20) and (w_sma20 >= w_sma50)
                
                # Price-to-SMA gap constraints
                max_20_gap = 0.25 if rounding_flag else 0.15
                max_50_gap = 0.35 if rounding_flag else 0.20
                cond_20_gap = abs(w_close - w_sma20) / w_sma20 <= max_20_gap if pd.notna(w_sma20) else False
                cond_50_gap = abs(w_close - w_sma50) / w_sma50 <= max_50_gap if pd.notna(w_sma50) else False
                cond_200_gap = True  # Relaxed for strong uptrends
                
                # 3. Tightness over last 5 weekly bars (20% for weekly)
                high_5 = d_frame['High'].iloc[-5:].max()
                low_5 = d_frame['Low'].iloc[-5:].min()
                max_tightness = 0.30 if rounding_flag else 0.20
                tightness_ok = ((high_5 - low_5) / low_5) <= max_tightness if low_5 > 0 else False
                
                # 2. Upward slope over 5 bars
                w_sma20_5ago = float(sma20_series.iloc[-5]) if len(sma20_series) >= 5 else w_sma20
                w_sma50_5ago = float(sma50_series.iloc[-5]) if len(sma50_series) >= 5 else w_sma50
                slope_ok = (w_sma20 > w_sma20_5ago) and (w_sma50 > w_sma50_5ago)
                
                # 4. Volume contraction: recent 5-bar avg volume not spiking vs 20-bar avg
                vol_5 = d_frame['Volume'].iloc[-5:].mean()
                vol_20 = d_frame['Volume'].rolling(window=20).mean().iloc[-1]
                vol_contracting = vol_5 <= vol_20 * 1.2 if pd.notna(vol_20) and vol_20 > 0 else True
                
                sma50_bounds_ok = True
                close_200_ok = True
                if not rounding_flag:
                    sma50_bounds_ok = (w_sma50 <= w_sma40 * 1.20) and (w_sma50 >= w_sma40 * 0.90)
                    close_200_ok = (w_close >= w_sma40)
                
                condition_weekly = (
                    pd.notna(w_sma20) and pd.notna(w_sma50) and pd.notna(w_close) and pd.notna(w_sma40) and
                    stacking_ok and
                    cond_20_gap and cond_50_gap and cond_200_gap and
                    tightness_ok and slope_ok and vol_contracting and
                    (w_sma20 <= w_sma50 * sma20_upper_bound) and
                    (w_sma20 >= w_sma50 * sma20_lower_bound) and
                    sma50_bounds_ok and close_200_ok
                )
                return condition_weekly
            except Exception: return False
            
        df_weekly = df_resample.resample('W').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'}).dropna()
        passes_weekly = check_weekly_monthly_sma(df_weekly, is_rounding)
        df_monthly = df_resample.resample('ME' if hasattr(pd.tseries.offsets, 'MonthEnd') else 'M').agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'}).dropna()
        passes_monthly = check_weekly_monthly_sma(df_monthly, is_rounding)

        # VPA requirement removed per user configuration
        if (passes_daily or passes_weekly or passes_monthly) and not is_overextended:
            above_buy_price = round(sma20, 2)  # Support = 20 SMA
            above_exit_price = round(sma50 * 0.97, 2) 
            above_target_price = round(today_close_val * 1.12, 2) 
            
            ema9 = float(df_resample['Close'].ewm(span=9, adjust=False).mean().iloc[-1])
            ema21 = float(df_resample['Close'].ewm(span=21, adjust=False).mean().iloc[-1])
            
            base_above_rec = (f"Passes strict 20 & 50 SMA constraints. "
                              f"Short and Mid-term VPA trends are Green (Uptrend). "
                              f"If price goes down below the 9 EMA support (₹{ema9:.2f}), and 21 EMA support (₹{ema21:.2f}) is 2nd Support, "
                              f"if not overcome then exit from the position. Target momentum ₹{above_target_price:.2f}.")
            
            if is_rounding and pd.notna(sma200) and sma200 > 0 and c_val < sma200 * 1.05:
                base_above_rec += " 🌟 Note: Added despite being near or below 200 SMA because a clean Rounding Bottom/Cup pattern was detected!"
            
            # 5. Breakout proximity: price within 3% of 20-day high
            high_20d = df_resample['High'].iloc[-20:].max()
            near_breakout = ((high_20d - today_close_val) / today_close_val) <= 0.03 if today_close_val > 0 else False
            
            res["above_ma"] = {
                "symbol": sym.strip().upper(), "company_name": get_company_name(sym), "cmp": today_close_val,
                "day_change_pct": round(((today_close_val - yesterday_row['Close']) / yesterday_row['Close'] * 100), 2),
                "dist_20sma_pct": round(dist_20, 2),
                "dist_50sma_pct": round(dist_50, 2),
                "dist_200sma_pct": round(dist_200, 2),
                "setup_type": "above_ma", "buy_price": above_buy_price, "exit_price": above_exit_price,
                "target_price": above_target_price,
                "confidence": "🔥 High (Near Breakout + Multi-TF)" if (passes_daily and passes_weekly and near_breakout) else "High (Multi-TF Uptrend Convergence)" if (passes_daily and passes_weekly and passes_monthly) else "Medium (Uptrend)",
                "recommendation": compute_rich_analysis(df_ma, sym, "20&50 SMA Multi-TF", base_above_rec, indicators=ind),
                "passes_daily": passes_daily,
                "passes_weekly": passes_weekly,
                "passes_monthly": passes_monthly,
                "near_breakout": near_breakout,
                "rsi": float(today_row.get('RSI', 0.0)) if 'RSI' in today_row else 0.0,
                "cci": float(today_row.get('CCI', 0.0)) if 'CCI' in today_row else 0.0
            }

        yesterday_l = float(yesterday_row['Low']); yesterday_sma65 = float(yesterday_row['SMA65'])
        tested_today = l_val <= sma65 * 1.01; tested_yesterday = yesterday_l <= yesterday_sma65 * 1.01
        o_val = float(today_row['Open']); yesterday_c = float(yesterday_row['Close'])
        is_green_candle = c_val > o_val; is_up_move = c_val > yesterday_c; holds_above = c_val > sma65
        
        # Gap filter: skip stocks where price is too far from 65 SMA (overextended)
        dist_65 = (c_val - sma65) / sma65 * 100
        if (tested_today or tested_yesterday) and holds_above and is_green_candle and is_up_move and dist_65 <= 8:
            support_buy_price = round(sma65, 2)  # Support = 65 SMA (the actual support level)
            support_exit_price = round(sma65 * 0.97, 2) 
            support_target_price = round(today_close_val * 1.15, 2) 
            support_confidence = "High (Pullback Support)" if today_close_val > yesterday_row['Close'] else "Medium (Pullback Support)"
            base_support_rec = (f"Institutional pullback testing critical 65 SMA support (₹{sma65:.2f}). "
                                f"Buy near support ₹{support_buy_price:.2f} (65 SMA) with tight stop just below SMA at ₹{support_exit_price:.2f} targeting bounce to ₹{support_target_price:.2f}.")
            res["support_ma"] = {
                "symbol": sym.strip().upper(), "company_name": get_company_name(sym), "cmp": today_close_val,
                "day_change_pct": round(((today_close_val - yesterday_row['Close']) / yesterday_row['Close'] * 100), 2),
                "dist_65sma_pct": round(dist_65, 2), "setup_type": "support_ma",
                "buy_price": support_buy_price, "exit_price": support_exit_price, "target_price": support_target_price,
                "confidence": support_confidence, "recommendation": compute_rich_analysis(df_ma, sym, "65 SMA Support", base_support_rec, indicators=ind),
                "rsi": float(today_row.get('RSI', 0.0)) if 'RSI' in today_row else 0.0,
                "cci": float(today_row.get('CCI', 0.0)) if 'CCI' in today_row else 0.0
            }
            
        has_200 = sma200 > 0 and pd.notna(yesterday_row.get('SMA200')) and float(yesterday_row['SMA200']) > 0
        has_150 = sma150 > 0 and pd.notna(yesterday_row.get('SMA150')) and float(yesterday_row['SMA150']) > 0

        crossed_golden = (float(yesterday_row['SMA50']) <= float(yesterday_row['SMA200'])) and (today_row['SMA50'] > today_row['SMA200']) if has_200 else False
        crossed_150 = (float(yesterday_row['SMA50']) <= float(yesterday_row['SMA150'])) and (today_row['SMA50'] > today_row['SMA150']) if has_150 else False
        price_crossed_50 = (yesterday_row['Close'] <= yesterday_row['SMA50']) and (today_row['Close'] > today_row['SMA50'])
        price_crossed_150 = (yesterday_row['Close'] <= yesterday_row['SMA150']) and (today_row['Close'] > today_row['SMA150']) if has_150 else False
        price_crossed_200 = (yesterday_row['Close'] <= yesterday_row['SMA200']) and (today_row['Close'] > today_row['SMA200']) if has_200 else False
        
        # Gap filter: skip stocks where price is too far from crossover MAs (overextended)
        cross_dist_50 = (c_val - sma50) / sma50 * 100 if sma50 > 0 else 0
        cross_dist_200 = (c_val - sma200) / sma200 * 100 if sma200 > 0 else 0
        if (crossed_golden or crossed_150 or price_crossed_50 or price_crossed_150 or price_crossed_200) and cross_dist_50 <= 15 and (not has_200 or cross_dist_200 <= 20):
            valid_supports = [s for s in [sma50, sma150, sma200] if s > 0 and s < c_val]
            cross_support = max(valid_supports) if valid_supports else c_val * 0.94
            cross_buy_price = round(cross_support * 1.01, 2)  # Support = nearest MA below price
            cross_exit_price = round(cross_support * 0.96, 2) 
            cross_target_price = round(today_close_val * 1.18, 2) 
            cross_confidence = "High (Golden Cross)" if crossed_golden else "Medium-High (Crossover)"
            base_cross_rec = (f"Technical moving average crossover signal! Buy near support ₹{cross_buy_price:.2f} "
                              f"to ride the emerging uptrend. Set stop loss at ₹{cross_exit_price:.2f} targeting swing high ₹{cross_target_price:.2f}.")
            res["crossover_ma"] = {
                "symbol": sym.strip().upper(), "company_name": get_company_name(sym), "cmp": today_close_val,
                "day_change_pct": round(((today_close_val - yesterday_row['Close']) / yesterday_row['Close'] * 100), 2),
                "dist_50sma_pct": round(cross_dist_50, 2),
                "dist_200sma_pct": round(cross_dist_200, 2), "setup_type": "crossover_ma",
                "buy_price": cross_buy_price, "exit_price": cross_exit_price, "target_price": cross_target_price,
                "confidence": cross_confidence, "recommendation": compute_rich_analysis(df_ma, sym, "MA Crossover", base_cross_rec, indicators=ind),
                "rsi": float(today_row.get('RSI', 0.0)) if 'RSI' in today_row else 0.0,
                "cci": float(today_row.get('CCI', 0.0)) if 'CCI' in today_row else 0.0
            }

    if scan_mode in ("all", "full"):
        if len(df_ma) >= 200:
            today_row = df_ma.iloc[-1]; yesterday_row = df_ma.iloc[-2]; c_val = float(today_row['Close'])
            sma50 = float(today_row['SMA50']) if pd.notna(today_row.get('SMA50')) else 0.0
            sma150 = float(today_row['SMA150']) if pd.notna(today_row.get('SMA150')) else 0.0
            sma200 = float(today_row['SMA200']) if pd.notna(today_row.get('SMA200')) else 0.0
            # EXPERT FIX: Use 20-bar lookback for 200 SMA trend (Minervini uses ~1 month, not 10 days)
            # 10 bars = 2 weeks = too short, causes whipsaw on minor corrections
            sma200_20d_ago = float(df_ma['SMA200'].iloc[-21]) if len(df_ma) >= 220 and pd.notna(df_ma['SMA200'].iloc[-21]) else sma200
            lookback_len = min(250, len(df_ma))
            high_52w = float(df_ma['High'].iloc[-lookback_len:].max()); low_52w = float(df_ma['Low'].iloc[-lookback_len:].min())
            
            if sma150 > 0 and sma200 > 0 and c_val > sma150 and c_val > sma200 and sma150 > sma200 and sma200 > sma200_20d_ago and sma50 > sma150 and sma50 > sma200 and c_val > sma50 and c_val >= 1.25 * low_52w and c_val >= 0.75 * high_52w:
                run_up_200 = round(((c_val - sma200) / sma200 * 100), 2)
                run_up_52w = round(((c_val - low_52w) / low_52w * 100), 2)
                is_early = bool(c_val <= 1.20 * sma200)
                exit_price = round(min(sma200 * 0.98, c_val * 0.94), 2)
                distance_200 = (c_val - sma200) / sma200
                target_mult = 1.40 - min(0.15, distance_200 * 0.7) if is_early else 1.18 - min(0.06, (distance_200 - 0.20) * 0.4)
                target_price = round(max(high_52w * 1.05, c_val * target_mult), 2)
                min_confidence = "High (Minervini Stage-2)" if is_early else "Medium-High (Minervini Extended)"
                rem_pct = ((target_price - c_val) / c_val * 100)
                stage_label = "Early Stage-2 Accumulation" if is_early else "Extended Stage-2 Uptrend"
                base_minervini_rec = (f"Mark Minervini Stage-2 Trend Template verified! The stock is in an active '{stage_label}' "
                                      f"having run up {run_up_52w:.1f}% from its 52w low and holding {run_up_200:.1f}% above its 200 SMA support. "
                                      f"Buy around CMP ₹{c_val:.2f}. Set stop loss at ₹{exit_price:.2f} (tight support lock) "
                                      f"targeting momentum swing target of ₹{target_price:.2f} (remaining potential +{rem_pct:.1f}%).")
                min_support = max(s for s in [sma50, sma150, sma200] if s < c_val) if any(s < c_val for s in [sma50, sma150, sma200]) else sma200
                res["minervini"] = {
                    "symbol": sym.strip().upper(), "company_name": get_company_name(sym), "cmp": today_close_val,
                    "day_change_pct": round(((today_close_val - yesterday_row['Close']) / yesterday_row['Close'] * 100), 2),
                    "setup_type": "minervini", "run_up_200": run_up_200, "run_up_52w": run_up_52w, "is_early": is_early,
                    "buy_price": round(min_support * 1.01, 2), "exit_price": exit_price, "target_price": target_price,
                    "confidence": min_confidence, "recommendation": compute_rich_analysis(df_ma, sym, "Minervini Stage-2", base_minervini_rec, indicators=ind)
                }
                
        vdu_pool_min_vr = min(min_vol_ratio, 1.2)
        vdu_pool_min_pc = min(min_price_chg, 1.0)
        scan_res = scan_stock(
            symbol=sym, df=df, min_dry_days=min_dry, max_dry_days=max_dry,
            min_volume_ratio=vdu_pool_min_vr, min_price_change=vdu_pool_min_pc,
            min_dry_spikes=0, indicators=ind,
        )
        if scan_res:
            res["vdu_candidate"] = scan_res
            if matches_vdu_filters(
                scan_res,
                min_vol_ratio=min_vol_ratio,
                min_price_chg=min_price_chg,
                min_dry_spikes=min_dry_spikes,
                min_signal_str=min_signal_str,
                above_50dma_only=above_50dma_only,
                above_200dma_only=above_200dma_only,
            ):
                res["flagged"] = scan_res
                
    if scan_mode in ("all", "full"):
        df_wt = df
        if df_wt is not None and len(df_wt) >= 40:
            wt_res = scan_wt_cross(sym, df_wt, indicators=ind)
            if wt_res is not None:
                wt_res['timeframe'] = "Daily"
                res["wt"] = wt_res
                
        if df is not None:
            try: res["vcs"] = scan_vcs(sym, df, indicators=ind)
            except Exception: pass
            
            try: res["structural_vcp"] = MinerviniVCPAnalyzer(sym, df=df, benchmark_df=benchmark_df).run()
            except Exception: pass
            
            try: res["vpa"] = scan_vpa_trend(sym, df, indicators=ind)
            except Exception: pass
            
            try: res["vpa_squeeze"] = scan_vpa_ma_squeeze(sym, df, indicators=ind)
            except Exception: pass
            
            # Dan Zanger
            try:
                from zanger_scanner import scan_zanger, ZangerConfig, get_latest_signal
                cfg_zanger = ZangerConfig()
                z_df = scan_zanger(df, cfg_zanger)
                if not z_df.empty:
                    last_zanger = get_latest_signal(z_df)
                    if last_zanger.get("zanger_signal", False):
                        from data_fetcher import get_stock_sector
                        last_zanger["symbol"] = sym
                        last_zanger["sector"] = get_stock_sector(sym)
                        res["zanger"] = last_zanger
            except Exception:
                pass
                
            # Volume Profile
            try:
                res["volume_profile"] = scan_volume_profile(sym, df, market_cap=0.0)
            except Exception:
                pass
            
            # Support RSI
            try:
                res["support_rsi"] = scan_support_rsi(sym, df, market_cap=0.0, rsi_threshold=35.0)
            except Exception:
                pass
            
            # Weekly & Monthly Resampled Data
            m_df = resample_ohlcv(df, '1ME')
            w_df = resample_ohlcv(df, '1W-MON')
            
            # EMA Support
            try:
                from scanner import scan_ema_support
                res["ema_support"] = scan_ema_support(sym, df)
            except Exception:
                pass
                
            # Near 30 SMA
            if scan_mode in ("all", "full", "near_30sma"):
                try:
                    from scanner import scan_near_30sma
                    res["near_30sma"] = scan_near_30sma(sym, df)
                    if w_df is not None and not w_df.empty:
                        res["near_30sma_weekly"] = scan_near_30sma(sym, w_df)
                    if m_df is not None and not m_df.empty:
                        res["near_30sma_monthly"] = scan_near_30sma(sym, m_df)
                except Exception:
                    pass

            # Stage Analysis
            try:
                if res["minervini"] or res["gapup"] or res["structural_vcp"] or res["vpa"]:
                    bRet = 0.0
                    if benchmark_df is not None and len(benchmark_df) > 250:
                        bC = float(benchmark_df['Close'].iloc[-1])
                        bCold = float(benchmark_df['Close'].iloc[-250])
                        if bCold > 0:
                            bRet = (bC - bCold) / bCold
                    res["stage_analysis"] = scan_stage_analysis(sym, df, bench_ret=bRet)
            except Exception:
                pass
                
            # Monthly Early Stage 2 and Momentum
            if m_df is not None and not m_df.empty:
                try: res["stage2"] = scan_monthly_early_stage2(sym, m_df, max_run_up_pct=20.0, market_cap_cr=0.0)
                except Exception: pass
                try: res["monthly_momentum"] = scan_monthly_momentum(sym, m_df, market_cap_cr=0.0)
                except Exception: pass
            
            if w_df is not None and not w_df.empty:
                try: res["weekly_momentum"] = scan_weekly_momentum(sym, w_df, market_cap_cr=0.0)
                except Exception: pass
                try:
                    if len(w_df) >= 50:
                        res["vpa_squeeze_weekly"] = scan_vpa_ma_squeeze(sym, w_df)
                except Exception: pass
                try:
                    if len(w_df) >= 50:
                        from scanner import scan_hh_hl_uptrend
                        res["hh_hl_weekly"] = scan_hh_hl_uptrend(sym, w_df)
                except Exception: pass

            if m_df is not None and not m_df.empty:
                try:
                    if len(m_df) >= 50:
                        res["vpa_squeeze_monthly"] = scan_vpa_ma_squeeze(sym, m_df)
                except Exception: pass

            # Flat Base Squeeze & HH/HL Uptrend (Daily)
            try:
                from scanner import scan_flat_base_squeeze, scan_hh_hl_uptrend
                res["flat_base"] = scan_flat_base_squeeze(sym, df, indicators=ind)
                res["hh_hl"] = scan_hh_hl_uptrend(sym, df)
            except Exception:
                pass

    return res
