import threading
import concurrent.futures
import re
import json
import time

import streamlit as st
import pandas as pd

from datetime import datetime, timedelta
import os
import yfinance as yf
import requests as _requests_session_lib
_YF_SESSION = _requests_session_lib.Session()
_YF_SESSION.headers['User-Agent'] = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36'
from plotly.subplots import make_subplots
import plotly.graph_objects as go

from config import IST_TIMEZONE, get_company_name, DRY_ZONE_MIN_DAYS, DRY_ZONE_MAX_DAYS, MIN_VOLUME_RATIO, MIN_PRICE_CHANGE
from data_fetcher import fetch_ohlcv, get_index_stocks, fetch_ohlcv_timeframe, get_stock_sector, get_market_condition, fetch_nifty50_returns, calculate_rs_rating
from scanner import scan_stock, scan_wt_cross, compute_rich_analysis, scan_monthly_momentum, scan_weekly_momentum, scan_vcs, scan_monthly_early_stage2, scan_vpa_trend, scan_structural_vcp
from indicators import precompute_indicators

def get_market_date(for_display=False):
    today = datetime.now(IST_TIMEZONE)
    if today.isoweekday() == 7:
        target_date = (today - timedelta(days=2)).strftime('%Y-%m-%d')
    elif today.isoweekday() == 6:
        target_date = (today - timedelta(days=1)).strftime('%Y-%m-%d')
    else:
        target_date = today.strftime('%Y-%m-%d')
        
    if for_display:
        import database
        if not database.has_scanned_today(target_date):
            avail = database.get_available_scan_dates()
            if avail:
                return avail[0]
                
    return target_date


import watchlist
import tabs.tab_watchlist
from utils import inject_premium_css, get_signal_badge_html, get_day_change_badge_html

from ui_components import (
    extract_clean_recommendation,
    matches_sma_timeframe_filter,
    render_quick_trade_board,
    render_trading_setup_card,
    render_unified_strategy_table,
)
import database
import ai_detector


def render():
    scan_data = st.session_state.get('scan_results', [])
    is_admin = st.session_state.get('is_admin', False)
    st.markdown("### 📉 Near 30 SMA")
    st.info("Finds stocks where the price is within +/- 3% of the 30-day SMA (can be slightly above or below it).")
    
    if not st.session_state.get('near_30sma_results') and st.session_state.ALL_TAB_SCAN_STATUS.get("near_30sma_results") is not None:
        st.session_state.near_30sma_results = st.session_state.ALL_TAB_SCAN_STATUS["near_30sma_results"]
        
    if "near_30sma_weekly_results" not in st.session_state:
        st.session_state.near_30sma_weekly_results = []
    if "near_30sma_monthly_results" not in st.session_state:
        st.session_state.near_30sma_monthly_results = []

    # Auto load from DB once per session if missing in session
    if not st.session_state.get('near_30sma_results') and not st.session_state.get('_near_30sma_db_checked'):
        st.session_state['_near_30sma_db_checked'] = True
        try:
            import database
            all_latest = database.get_all_latest_scan_dates()
            near_date = all_latest.get('scanned_near_30sma')
            if near_date:
                st.session_state.near_30sma_results = database.get_cached_near_30sma(near_date) or []
                st.session_state.near_30sma_weekly_results = database.get_cached_near_30sma_weekly(near_date) or []
                st.session_state.near_30sma_monthly_results = database.get_cached_near_30sma_monthly(near_date) or []
            else:
                today_str = get_market_date()
                st.session_state.near_30sma_results = database.get_cached_near_30sma(today_str) or []
                st.session_state.near_30sma_weekly_results = database.get_cached_near_30sma_weekly(today_str) or []
                st.session_state.near_30sma_monthly_results = database.get_cached_near_30sma_monthly(today_str) or []
        except Exception as e:
            pass
            
    n_col1, n_col2 = st.columns([2, 3])
    with n_col1:
        tf_near30 = st.selectbox("Select Timeframe", ["Daily", "Weekly", "Monthly"], key="tf_near30")
    with n_col2:
        st.write("")
        near30_quality = st.checkbox("⭐ Quality Filter (0–2% above 30 SMA, RSI ≥ 45)", value=True, key="near30_quality_chk")
    if tf_near30 == "Daily":
        results = st.session_state.get('near_30sma_results', [])
    elif tf_near30 == "Weekly":
        results = st.session_state.get('near_30sma_weekly_results', [])
    else:
        results = st.session_state.get('near_30sma_monthly_results', [])

    if results and near30_quality:
        results = [
            r for r in results
            if 0.0 <= float(r.get('dist_pct') or 99.0) <= 2.0
            and (float(r.get('rsi') or 0.0) == 0.0 or float(r.get('rsi') or 0.0) >= 45.0)
        ]
    _max_cmp_n30 = float(st.session_state.get("global_max_cmp", 0))
    if results and _max_cmp_n30 > 0:
        results = [r for r in results if float(r.get('cmp') or 0.0) <= _max_cmp_n30]

    if results:
        from nitin_indicators import append_nitin_df_columns
        df_res = append_nitin_df_columns(pd.DataFrame(results), symbol_col="symbol")
        df_res['symbol'] = df_res['symbol'].apply(lambda x: f"https://in.tradingview.com/chart/?symbol=NSE:{str(x).replace('.NS', '')}")
        st.write(f"### Found {len(results)} stocks")
        st.dataframe(
            df_res,
            use_container_width=True,
            column_config={
                "symbol": st.column_config.LinkColumn("Symbol", display_text=r"https://in\.tradingview\.com/chart/\?symbol=NSE:(.*)", width="small"),
                "company_name": "Company",
                "cmp": st.column_config.NumberColumn("CMP (₹)", width="small"),
                "day_change_pct": st.column_config.NumberColumn("Chg %", width="small"),
                "sma30": st.column_config.NumberColumn("30 SMA (₹)", width="small"),
                "dist_pct": st.column_config.NumberColumn("Dist to SMA %", format="%.2f %%", width="small"),
                "volume": st.column_config.NumberColumn("Volume", width="small"),
                "rsi": st.column_config.NumberColumn("RSI", width="small"),
                "cci": st.column_config.NumberColumn("CCI", width="small")
            },
            hide_index=True
        )
    else:
        st.info("No stocks found matching the Near 30 SMA criteria. Run the scanner.")
