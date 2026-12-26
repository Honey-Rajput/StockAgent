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


def _run_quick_live_vdu_scan() -> list[dict]:
    """Run a fast live VDU Breakout scan over cached/10d-synced NSE Top-1500 OHLCV."""
    from data_fetcher import get_top1500_nse_symbols
    from local_cache_manager import bulk_get_cached_ohlcv, sync_recent_ohlcv
    from scan_snapshot import save_scan_snapshot

    syms = [s.strip().upper().replace(".NS", "") for s in get_top1500_nse_symbols() if s.strip()]
    bulk = bulk_get_cached_ohlcv(syms, "1d")
    if len(bulk) < 50:
        import yfinance as yf
        from data_fetcher import _flatten_yf_dataframe
        # Cold-container cloud fallback: download 6m bars in 150-ticker batches so scan_stock has >= 90 bars
        for i in range(0, len(syms), 150):
            chunk = syms[i:i + 150]
            try:
                raw = yf.download([f"{s}.NS" for s in chunk], period="9mo", interval="1d", progress=False, threads=True, timeout=20)
                if raw is None or raw.empty:
                    continue
                for s in chunk:
                    s_df = _flatten_yf_dataframe(raw, symbol_ns=f"{s}.NS")
                    if s_df is not None and len(s_df) >= 50:
                        bulk[s] = s_df
            except Exception:
                continue
    else:
        bulk = sync_recent_ohlcv(syms, bulk, period="10d", force=True, persist_db=False)

    min_vr = float(st.session_state.get("vdu_min_vol_ratio_v10", MIN_VOLUME_RATIO))
    min_pc = float(st.session_state.get("vdu_min_price_chg_v10", MIN_PRICE_CHANGE))
    dry_rng = st.session_state.get("vdu_dry_zone_range_v6", (DRY_ZONE_MIN_DAYS, DRY_ZONE_MAX_DAYS))
    min_dry, max_dry = int(dry_rng[0]), int(dry_rng[1])
    min_spikes = int(st.session_state.get("vdu_min_dry_spikes_v10", 9))
    min_score = float(st.session_state.get("vdu_min_signal_str_v10", 60))
    above_50_only = bool(st.session_state.get("vdu_above_50dma_only", False))
    above_200_only = bool(st.session_state.get("vdu_above_200dma_only", False))

    hits = []
    pool = []
    for sym in syms:
        df = bulk.get(sym)
        if df is None or len(df) < 50:
            continue
        res = scan_stock(
            sym, df,
            min_dry_days=min_dry,
            max_dry_days=max_dry,
            min_volume_ratio=min(min_vr, 1.2),
            min_price_change=min(min_pc, 1.0),
            min_dry_spikes=0,
        )
        if res:
            res.pop("df", None)
            pool.append(res)

    from scan_orchestrator import filter_vdu_candidates
    hits = filter_vdu_candidates(
        pool,
        min_vol_ratio=min_vr,
        min_price_chg=min_pc,
        min_dry_spikes=min_spikes,
        min_signal_str=min_score,
        above_50dma_only=above_50_only,
        above_200dma_only=above_200_only,
    )
    today_str = get_market_date(for_display=False)
    st.session_state.vdu_raw_candidates = pool
    st.session_state.vdu_scan_dry_range = (min_dry, max_dry)
    st.session_state.scan_results = hits
    st.session_state.total_scanned = len(bulk)
    st.session_state["scan_results_date"] = today_str
    st.session_state["fresh_scan_executed"] = True
    st.session_state.last_scanned = f"{today_str} (Quick Live VDU)"
    save_scan_snapshot(st.session_state, publish_remote=True, scan_source="Quick Live VDU")
    return hits


def render():
    from scan_orchestrator import filter_vdu_candidates
    raw_pool = st.session_state.get('vdu_raw_candidates') or []
    cur_vr = float(st.session_state.get("vdu_min_vol_ratio_v10", MIN_VOLUME_RATIO))
    cur_pc = float(st.session_state.get("vdu_min_price_chg_v10", MIN_PRICE_CHANGE))
    cur_spikes = int(st.session_state.get("vdu_min_dry_spikes_v10", 9))
    cur_score = float(st.session_state.get("vdu_min_signal_str_v10", 60))
    cur_50 = bool(st.session_state.get("vdu_above_50dma_only", False))
    cur_200 = bool(st.session_state.get("vdu_above_200dma_only", False))
    using_live_pool = len(raw_pool) > 0
    if using_live_pool:
        scan_data = filter_vdu_candidates(
            raw_pool,
            min_vol_ratio=cur_vr,
            min_price_chg=cur_pc,
            min_dry_spikes=cur_spikes,
            min_signal_str=cur_score,
            above_50dma_only=cur_50,
            above_200dma_only=cur_200,
        )
    else:
        scan_data = st.session_state.get('scan_results', [])
    is_admin = st.session_state.get('is_admin', False)
    try:
        # 1. Premium Metrics Row
        m1, m2, m3, m4 = st.columns(4)
        
        if scan_data:
            total_scanned = st.session_state.total_scanned
            # If total_scanned is 0 or less than actual breakout count, use breakout count as floor
            # (scan_logs may not have the entry for this date)
            if total_scanned < len(scan_data):
                total_scanned = len(scan_data)
            flagged_count = len(scan_data)
            top_score = max(r['signal_strength'] for r in scan_data)
            avg_vol_ratio = sum(r['volume_ratio'] for r in scan_data) / flagged_count
        else:
            total_scanned = st.session_state.total_scanned or 0
            flagged_count = 0
            top_score = 0.0
            avg_vol_ratio = 0.0
            
        m1.markdown(f'<div class="glass-card metric-glow-blue"><p style="font-size:0.85rem; color:#94a3b8; margin:0;">Total Stocks Scanned</p><h3 style="font-size:1.8rem; margin:5px 0 0 0; color:#29b6f6;">{total_scanned}</h3></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="glass-card metric-glow-green"><p style="font-size:0.85rem; color:#94a3b8; margin:0;">Breakouts Identified</p><h3 style="font-size:1.8rem; margin:5px 0 0 0; color:#00e676;">{flagged_count}</h3></div>', unsafe_allow_html=True)
        m3.markdown(f'<div class="glass-card metric-glow-amber"><p style="font-size:0.85rem; color:#94a3b8; margin:0;">Highest Signal Score</p><h3 style="font-size:1.8rem; margin:5px 0 0 0; color:#ffa000;">{top_score:.1f} <span style="font-size: 1.1rem; color: #94a3b8;">pts</span></h3></div>', unsafe_allow_html=True)
        m4.markdown(f'<div class="glass-card metric-glow-blue"><p style="font-size:0.85rem; color:#94a3b8; margin:0;">Avg Volume Ratio</p><h3 style="font-size:1.8rem; margin:5px 0 0 0; color:#29b6f6;">{avg_vol_ratio:.2f}x</h3></div>', unsafe_allow_html=True)
        # Show which date the data is from (critical transparency for cached results)
        _scan_date_display = st.session_state.get('scan_results_date') or st.session_state.get('last_scanned', '')
        if _scan_date_display and scan_data:
            if st.session_state.get('fresh_scan_executed', False):
                st.success(f"🟢 **Showing fresh live scan results ({_scan_date_display})** — {flagged_count} VDU Breakout(s) identified across {total_scanned} stocks.")
            elif st.session_state.get('loaded_from_snapshot', False):
                st.info(f"📅 **Showing last saved snapshot ({_scan_date_display})** — DB cache was empty/over-quota. Click **'Run Full Scanner'** in the sidebar or **'⚡ Quick Live VDU Scan'** for today's live scan.")
            else:
                st.info(f"📅 **Showing scan results from: {_scan_date_display}** — Auto-loaded from the database. Click **'Run Full Scanner'** in the sidebar to get today's fresh results.")

        # 2. Main Scan Table
        if scan_data is None or len(scan_data) == 0:
            c_msg, c_qbtn = st.columns([3.2, 1.4])
            with c_msg:
                if scan_data is None:
                    st.info("💡 Get started by clicking '**Run Full Scanner**' in the sidebar or '**⚡ Quick Live VDU Scan**' on the right.")
                elif using_live_pool:
                    st.info(
                        f"🎯 **0 of {len(raw_pool)}** VDU candidates from your last scan matched the active sidebar filters "
                        f"(Vol ≥ `{cur_vr:.1f}x`, Price ≥ `+{cur_pc:.1f}%`, Spikes ≥ `{cur_spikes}`, Score ≥ `{cur_score:.0f}`). "
                        f"Lower any slider on the left to see matches **instantly** — no rescan needed."
                    )
                else:
                    st.info("ℹ️ No saved VDU breakouts loaded (Neon DB quota exceeded / no breakouts matched current filters). Run a quick live VDU scan or loosen sidebar thresholds.")
            with c_qbtn:
                if st.button("⚡ Quick Live VDU Scan", key="res_quick_live_vdu_btn", type="primary", use_container_width=True):
                    with st.spinner("Running quick live VDU scan across NSE Top-1500..."):
                        _run_quick_live_vdu_scan()
                    st.rerun()
        else:
            # Sort results descending by score
            sorted_scan = sorted(scan_data, key=lambda x: x['signal_strength'], reverse=True)
            if using_live_pool:
                st.caption(
                    f"⚡ Live-filtered **{len(sorted_scan)} / {len(raw_pool)}** VDU candidates saved by your last scan — "
                    f"moving sidebar sliders updates this table **instantly** without re-running the scanner."
                )
            clean_cnt = sum(1 for r in sorted_scan if r.get('above_50dma') and r.get('above_200dma'))
            above50_cnt = sum(1 for r in sorted_scan if r.get('above_50dma'))
            q_col1, q_col2 = st.columns([2.4, 3.6])
            with q_col1:
                vdu_quality_mode = st.selectbox(
                    "🎯 Quality Filter:",
                    [
                        "All Loaded",
                        f"Clean Only — Above 50 & 200 DMA ({clean_cnt})",
                        f"Above 50 DMA Only ({above50_cnt})",
                        "High Score (≥ 55)",
                    ],
                    index=0,
                    key="vdu_results_quality_filter",
                )
            with q_col2:
                st.caption(
                    f"✨ **{clean_cnt} / {len(sorted_scan)}** breakouts are above both **50 & 200 DMA** "
                    f"(use the Quality Filter to hide weaker below-MA setups without losing any raw scan results)."
                )
            if vdu_quality_mode.startswith("Clean Only"):
                sorted_scan = [r for r in sorted_scan if r.get('above_50dma') and r.get('above_200dma')]
            elif vdu_quality_mode.startswith("Above 50 DMA"):
                sorted_scan = [r for r in sorted_scan if r.get('above_50dma')]
            elif vdu_quality_mode.startswith("High Score"):
                sorted_scan = [r for r in sorted_scan if float(r.get('signal_strength') or 0) >= 55.0]
            
            # Download Results Option - safely convert date fields
            def _safe_date(v):
                if v is None:
                    return ""
                try:
                    if pd.isnull(v):
                        return ""
                except (TypeError, ValueError):
                    pass
                if hasattr(v, 'strftime'):
                    return v.strftime("%Y-%m-%d")
                return str(v)

            export_rows = []
            for r in sorted_scan:
                export_rows.append({
                    "Symbol": r['symbol'],
                    "Sector": get_stock_sector(r['symbol']),
                    "CMP (₹)": r['cmp'],
                    "Setup": r.get('setup_type', 'VDU Breakout'),
                    "Day Change %": r.get('day_change_pct', 0.0),
                    "Today Volume": r.get('today_volume', 0),
                    "Dry Avg Volume": r.get('dry_avg_vol', 0),
                    "Volume Ratio": r.get('volume_ratio', 0.0),
                    "Dry Days": r.get('dry_days_count', 0),
                    "Dry Spikes": r.get('dry_spikes', 0),
                    "Market Cap (Cr)": round(r.get('market_cap_cr', 3000.0), 1),
                    "Signal Strength": r.get('signal_strength', 0.0),
                    "Above 50 DMA": r.get('above_50dma', False),
                    "Above 200 DMA": r.get('above_200dma', False),
                    "Dry Start Date": _safe_date(r.get('dry_start_date')),
                    "Dry End Date": _safe_date(r.get('dry_end_date')),
                    "Recommendation": extract_clean_recommendation(r.get('recommendation', ''))
                })
            export_df = pd.DataFrame(export_rows)
            csv_data = export_df.to_csv(index=False).encode('utf-8-sig')
            
            st.download_button(
                label="📥 Download Scan Results (CSV)",
                data=csv_data,
                file_name=f"vdu_scan_results_{datetime.now(IST_TIMEZONE).strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                key="dl_scan_top_btn"
            )
            
            st.markdown("---")
            # Render the unified Trade Execution Matrix
            st.markdown("### 📊 Active VDU Breakout Trade Execution Sheet")
            render_unified_strategy_table(sorted_scan, "vdu_breakout", "vdu_tab")
    except Exception as _tab1_err:
        st.error(f"❌ Error rendering scan results: {_tab1_err}")
        st.exception(_tab1_err)
