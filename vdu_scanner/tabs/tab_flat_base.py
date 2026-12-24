import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
import database
from config import IST_TIMEZONE
import importlib

import inspect

# Robust resolution of scan_flat_base_squeeze with hot-reload and inline fallback
scan_flat_base_squeeze = None
try:
    import scanner
    fn = getattr(scanner, 'scan_flat_base_squeeze', None)
    if fn is None or 'base_days' not in inspect.signature(fn).parameters:
        importlib.reload(scanner)
        fn = getattr(scanner, 'scan_flat_base_squeeze', None)
    scan_flat_base_squeeze = fn
except Exception:
    scan_flat_base_squeeze = None

if scan_flat_base_squeeze is None:
    def scan_flat_base_squeeze(symbol: str, df: pd.DataFrame, indicators: dict | None = None,
                               max_gap_pct: float = 3.5, max_base_range_pct: float = 16.0,
                               strict_bullish_alignment: bool = True,
                               base_days: int = 30):
        lookback_days = max(10, min(60, int(base_days or 30)))
        if df is None or len(df) < max(50, lookback_days):
            return None
        try:
            from scanner import calc_vpa_trends, calculate_trade_levels
            daily_trends = calc_vpa_trends(df)
            if daily_trends['major'] != 1 or daily_trends['mid'] != 1 or daily_trends['minor'] != 1:
                return None
                
            close_series = df['Close'].dropna()
            if len(close_series) < max(50, lookback_days):
                return None
                
            sma10 = float(close_series.rolling(window=10).mean().iloc[-1])
            sma21 = float(close_series.rolling(window=21).mean().iloc[-1])
            sma50 = float(close_series.rolling(window=50).mean().iloc[-1])
            sma200 = float(close_series.rolling(window=200).mean().iloc[-1]) if len(close_series) >= 200 else None
            cmp = float(close_series.iloc[-1])
            
            if pd.isna(sma10) or pd.isna(sma21) or pd.isna(sma50):
                return None
                
            if strict_bullish_alignment:
                if not (sma10 >= sma21 and sma21 >= sma50):
                    return None
                    
            ma_list = [sma10, sma21, sma50]
            max_ma = max(ma_list)
            min_ma = min(ma_list)
            ma_gap_pct = ((max_ma - min_ma) / min_ma) * 100
            if ma_gap_pct > max_gap_pct:
                return None
                
            c_base = close_series.iloc[-lookback_days:]
            base_range_pct = ((c_base.max() - c_base.min()) / c_base.min()) * 100
            if base_range_pct > max_base_range_pct:
                return None
                
            if cmp < (sma10 * 0.99) or cmp > (max_ma * 1.05):
                return None
                
            prev_close = float(close_series.iloc[-2]) if len(close_series) >= 2 else cmp
            day_change_pct = ((cmp - prev_close) / prev_close) * 100
            if day_change_pct < -1.0:
                return None
                
            buy_price, exit_price, target_price, support, resistance = calculate_trade_levels(df, cmp, indicators)
            
            rsi = indicators.get("rsi") if indicators else None
            cci = indicators.get("cci") if indicators else None
            
            from config import get_company_name
            company_name = get_company_name(symbol)
            dist_to_200 = round(((cmp - sma200) / sma200) * 100, 2) if sma200 else 0.0
            
            return {
                "symbol": symbol.strip().upper(),
                "company_name": company_name,
                "cmp": round(cmp, 2),
                "day_change_pct": round(day_change_pct, 2),
                "volume": int(df['Volume'].iloc[-1]) if 'Volume' in df.columns else 0,
                "sma10": round(sma10, 2),
                "sma21": round(sma21, 2),
                "sma50": round(sma50, 2),
                "sma200": round(sma200, 2) if sma200 else None,
                "ma_gap_pct": round(ma_gap_pct, 2),
                "base_range_pct": round(base_range_pct, 2),
                "dist_to_200_pct": dist_to_200,
                "rsi": round(rsi, 2) if rsi is not None else 0.0,
                "cci": round(cci, 2) if cci is not None else 0.0,
                "buy_price": buy_price,
                "exit_price": exit_price,
                "target_price": target_price
            }
        except Exception as e:
            return None

def get_market_date(for_display=False):
    today = datetime.now(IST_TIMEZONE)
    if today.isoweekday() == 7:
        target_date = (today - timedelta(days=2)).strftime('%Y-%m-%d')
    elif today.isoweekday() == 6:
        target_date = (today - timedelta(days=1)).strftime('%Y-%m-%d')
    else:
        target_date = today.strftime('%Y-%m-%d')
        
    if for_display:
        if not database.has_scanned_today(target_date):
            avail = database.get_available_scan_dates()
            if avail:
                return avail[0]
                
    return target_date


def render():
    is_admin = st.session_state.get('is_admin', False)
    st.markdown("### 📦 Flat Base Squeeze")
    st.markdown(
        "<p style='color:#94a3b8; font-size:0.95rem; margin-top:-8px;'>"
        "Identifies stocks coiled in an <b>ultra-tight horizontal consolidation channel</b> with "
        "<b>Green VPA</b>, <b>strictly stacked moving averages (10 ≥ 21 ≥ 50 SMA)</b>, and compressed volatility "
        "<i>(Modeled after textbook base-breakout structures like Cohance Lifesciences)</i>."
        "</p>",
        unsafe_allow_html=True
    )
    st.markdown("---")
    
    # Initialize session state for flat base
    if "flat_base_results" not in st.session_state:
        st.session_state.flat_base_results = []
        
    # Auto-load cached results once per session
    if not st.session_state.get('flat_base_results') and not st.session_state.get('_flat_base_db_checked'):
        st.session_state['_flat_base_db_checked'] = True
        try:
            fb_date = database.get_all_latest_scan_dates().get("scanned_flat_base") or database.get_best_scan_date()
            if fb_date:
                cached = database.get_cached_flat_base(fb_date)
                if cached:
                    st.session_state.flat_base_results = cached
            if not st.session_state.get('flat_base_results'):
                today_str = get_market_date()
                cached = database.get_cached_flat_base(today_str)
                if cached:
                    st.session_state.flat_base_results = cached
        except Exception as e:
            print(f"Error loading cached flat base: {e}")
            
    # Parameter Controls in an Expander
    with st.expander("⚙️ Scanner Filter Parameters", expanded=True):
        p_col1, p_col2, p_col3, p_col4 = st.columns(4)
        with p_col1:
            max_gap = st.slider(
                "Max Compression Gap (%)",
                min_value=1.5, max_value=15.0, value=12.0, step=0.5,
                help="Maximum spread percentage between 10, 21, and 50 SMAs (adjustable up to 15%).",
                key="fb_max_gap_slider",
            )
        with p_col2:
            base_days = st.slider(
                "Base Lookback Days",
                min_value=15, max_value=60, value=30, step=5,
                help="Number of trading days to measure the flat base channel (up to 60 days).",
                key="fb_base_days_slider",
            )
        with p_col3:
            max_base = st.slider(
                f"Max {base_days}-Day Channel Range (%)",
                min_value=8.0, max_value=25.0, value=16.0, step=1.0,
                help=f"Max (High - Low) / Low percentage over last {base_days} trading days. Ensures a flat horizontal base.",
                key="fb_max_base_slider",
            )
        with p_col4:
            strict_stack = st.checkbox(
                "Strict Bullish Stack (10 ≥ 21 ≥ 50)",
                value=True,
                help="Ensures moving averages are stacked in proper ascending bullish order.",
                key="fb_strict_stack_chk",
            )
    
    col_btn, col_info = st.columns([3, 7])
    with col_btn:
        run_scan_btn = st.button("🚀 Run Flat Base Squeeze Scan", width="stretch", key="run_flat_base_scan_btn")
        
    if run_scan_btn:
        st.session_state.flat_base_results = []
        with st.spinner("Scanning for Flat Base Squeeze setups across all NSE equities..."):
            try:
                from data_fetcher import get_all_nse_symbols
                from local_cache_manager import bulk_get_cached_ohlcv, sync_recent_ohlcv
                
                raw_symbols = get_all_nse_symbols()
                symbols_to_scan = [s.strip().upper().replace('.NS', '') for s in raw_symbols if str(s).strip()]
                
                prog = st.progress(0)
                status = st.empty()
                status.text("Fetching & syncing latest market data...")
                
                bulk_cached = bulk_get_cached_ohlcv(symbols_to_scan, "1d")
                if len(bulk_cached) >= 50:
                    bulk_cached = sync_recent_ohlcv(symbols_to_scan, bulk_cached, period="10d")
                status.text("Evaluating flat base channel and VPA compression...")
                prog.progress(0.7)
                
                results = []
                for sym, df in bulk_cached.items():
                    res = scan_flat_base_squeeze(
                        sym, df,
                        max_gap_pct=max_gap,
                        max_base_range_pct=max_base,
                        strict_bullish_alignment=strict_stack,
                        base_days=base_days,
                    )
                    if res is not None:
                        results.append(res)
                        
                prog.progress(1.0)
                prog.empty()
                status.empty()
                
                st.session_state.flat_base_results = results
                
                # Save to database
                today_str = get_market_date()
                database.save_flat_base_only(today_str, results)
                st.success(f"Scan complete! Found {len(results)} high-conviction flat base setups.")
                
            except Exception as e:
                st.error(f"Error executing scan: {e}")

    results = st.session_state.get('flat_base_results', [])
    _max_cmp_fb = float(st.session_state.get("global_max_cmp", 0))
    if results and _max_cmp_fb > 0:
        results = [r for r in results if float(r.get('cmp') or 0.0) <= _max_cmp_fb]
    if results:
        df_res = pd.DataFrame(results)
        
        # Add TradingView URL formatting
        df_res['tv_link'] = df_res['symbol'].apply(
            lambda x: f"https://in.tradingview.com/chart/?symbol=NSE:{str(x).replace('.NS', '')}"
        )
        
        # Sort by Compression Gap ascending
        if 'ma_gap_pct' in df_res.columns:
            df_res = df_res.sort_values('ma_gap_pct', ascending=True)
            
        st.markdown(f"#### 🎯 Matching Setups ({len(results)} stocks)")
        
        from nitin_indicators import append_nitin_df_columns
        df_res = append_nitin_df_columns(df_res, symbol_col="symbol")
        display_cols = [
            'tv_link', 'company_name', 'cmp', 'day_change_pct',
            'ma_gap_pct', 'base_range_pct', 'sma10', 'sma21', 'sma50',
            'dist_to_200_pct', 'rsi', 'cci', 'Pocket Pivot', 'Burst', 'Dots 15d', 'ADR%', 'Squeeze',
            'buy_price', 'target_price', 'exit_price'
        ]
        display_cols = [c for c in display_cols if c in df_res.columns]
        
        st.dataframe(
            df_res[display_cols],
            use_container_width=True,
            column_config={
                "tv_link": st.column_config.LinkColumn("Symbol", display_text=r"https://in\.tradingview\.com/chart/\?symbol=NSE:(.*)", width="small"),
                "company_name": st.column_config.TextColumn("Company", width="medium"),
                "cmp": st.column_config.NumberColumn("CMP (₹)", format="%.2f", width="small"),
                "day_change_pct": st.column_config.NumberColumn("Chg %", format="%.2f", width="small"),
                "ma_gap_pct": st.column_config.NumberColumn("MA Gap %", format="%.2f%%", width="small", help="Max distance % between 10, 21, and 50 SMAs."),
                "base_range_pct": st.column_config.NumberColumn(f"{base_days}d Base %", format="%.2f%%", width="small", help=f"Price swing range over the last {base_days} trading days (narrower = tighter base)."),
                "sma10": st.column_config.NumberColumn("10 SMA", format="%.2f", width="small"),
                "sma21": st.column_config.NumberColumn("21 SMA", format="%.2f", width="small"),
                "sma50": st.column_config.NumberColumn("50 SMA", format="%.2f", width="small"),
                "dist_to_200_pct": st.column_config.NumberColumn("Dist to 200 SMA", format="%.2f%%", width="small"),
                "rsi": st.column_config.NumberColumn("RSI", format="%.1f", width="small"),
                "cci": st.column_config.NumberColumn("CCI", format="%.1f", width="small"),
                "buy_price": st.column_config.NumberColumn("Buy Point", format="%.2f", width="small"),
                "target_price": st.column_config.NumberColumn("Target", format="%.2f", width="small"),
                "exit_price": st.column_config.NumberColumn("Stop Loss", format="%.2f", width="small"),
            },
            hide_index=True
        )
    else:
        st.info("ℹ️ No stocks currently matching the Flat Base Squeeze criteria. Click **Run Flat Base Squeeze Scan** to evaluate active NSE equities.")
