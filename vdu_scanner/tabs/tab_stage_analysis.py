"""
tab_stage_analysis.py
Interactive Minervini Trend Template & Weinstein Stage Analyzer (Stage 1-4).
Runs across cached + 10-day live-synced NSE Top-1000/1500 OHLCV in a few seconds,
eliminating slow 2-year chunk re-downloads while providing 8-criteria checklists,
fresh stage transition filters, and an interactive Plotly Candlestick + MA chart.
"""

from __future__ import annotations

import io
import threading
from datetime import datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import database
from config import IST_TIMEZONE
from data_fetcher import fetch_sector_map, get_index_stocks, get_top1500_nse_symbols
from local_cache_manager import bulk_get_cached_ohlcv, sync_recent_ohlcv
from nitin_indicators import compute_all_nitin_metrics, format_nitin_cells_html
from scanner import scan_stage_analysis
from utils import get_day_change_badge_html


_SA_CACHE_KEY = "stage_analysis_live_results"
_SA_BULK_KEY = "stage_analysis_bulk_ohlcv"
_SA_META_KEY = "stage_analysis_meta"


def get_market_date(for_display: bool = False) -> str:
    today = datetime.now(IST_TIMEZONE)
    if today.isoweekday() == 7:
        target_date = (today - timedelta(days=2)).strftime("%Y-%m-%d")
    elif today.isoweekday() == 6:
        target_date = (today - timedelta(days=1)).strftime("%Y-%m-%d")
    else:
        target_date = today.strftime("%Y-%m-%d")

    if for_display:
        if not database.has_scanned_today(target_date):
            avail = database.get_available_scan_dates()
            if avail:
                return avail[0]
    return target_date


def _fetch_nifty_6m_return() -> float:
    """Fetch NIFTY 50 6-month (127-bar) return for Trend Template criterion C8."""
    try:
        import yfinance as yf

        nifty_df = yf.download("^NSEI", period="1y", interval="1d", progress=False, timeout=10)
        if nifty_df is not None and len(nifty_df) >= 127:
            close_s = nifty_df["Close"].squeeze().dropna().astype(float)
            if len(close_s) >= 127:
                c_now = float(close_s.iloc[-1])
                c_old = float(close_s.iloc[-127])
                if c_old > 0:
                    return (c_now - c_old) / c_old
    except Exception:
        pass
    return 0.0


def _resolve_universe_symbols(universe_label: str) -> list[str]:
    u = str(universe_label or "").upper()
    if "NIFTY 500" in u:
        raw = get_index_stocks("NIFTY 500")
    elif "NIFTY 100" in u:
        raw = get_index_stocks("NIFTY 100")
    elif "NIFTY 50" in u:
        raw = get_index_stocks("NIFTY 50")
    elif "WATCHLIST" in u:
        raw = get_index_stocks("WATCHLIST")
    else:
        raw = get_top1500_nse_symbols()
    return [str(s).strip().upper().replace(".NS", "") for s in (raw or []) if str(s).strip()]


def run_live_stage_analysis(
    symbols: list[str] | None = None,
    force_sync: bool = False,
) -> tuple[list[dict], dict[str, pd.DataFrame], float]:
    """
    Evaluate Weinstein Stages (1-4) & Minervini's 8 criteria live across cached + 10d synced OHLCV.
    Returns (rows, bulk_ohlcv, benchmark_6m_ret).
    """
    syms = symbols or get_top1500_nse_symbols()
    clean_syms = [str(s).strip().upper().replace(".NS", "") for s in syms if str(s).strip()]

    bulk = bulk_get_cached_ohlcv(clean_syms, "1d")
    bulk = sync_recent_ohlcv(clean_syms, bulk, period="10d", force=force_sync, persist_db=force_sync)

    bench_ret = _fetch_nifty_6m_return()
    try:
        sector_map = fetch_sector_map() or {}
    except Exception:
        sector_map = {}

    results: list[dict] = []
    for sym in clean_syms:
        df = bulk.get(sym)
        if df is None or len(df) < 252:
            continue
        work = df.sort_values("Date").reset_index(drop=True) if "Date" in df.columns else df
        res = scan_stage_analysis(sym, work, bench_ret)
        if not res:
            continue

        avg_vol_20 = float(work["Volume"].astype(float).iloc[-20:].mean())
        cmp_v = float(res["cmp"])
        res["avg_tv_cr"] = round((cmp_v * avg_vol_20) / 1e7, 2)
        res["sector"] = sector_map.get(sym, "Unknown")

        nitin = compute_all_nitin_metrics(work) or {}
        res.update(nitin)
        results.append(res)

    return results, bulk, bench_ret


def _safe_sret(row: dict) -> float:
    return float(row.get("sret") if row.get("sret") is not None else (row.get("sRet") or 0.0))


def _safe_from_52h(row: dict) -> float:
    if row.get("from_52h_pct") is not None:
        return float(row["from_52h_pct"])
    hi = float(row.get("hi52") or 0.0)
    c = float(row.get("cmp") or 0.0)
    return ((c - hi) / hi * 100.0) if hi > 0 else -100.0


def _stage_transition_label(row: dict) -> str:
    stg = int(row.get("stage") or 1)
    prev_stg = row.get("prev_stage")
    if prev_stg is None:
        return ""
    prev_stg = int(prev_stg)
    if stg == 2 and prev_stg != 2:
        return f"🚀 S{prev_stg}→S2"
    if stg in (3, 4) and prev_stg == 2:
        return f"⚠️ S2→S{stg}"
    if stg == 1 and prev_stg == 4:
        return "🌱 S4→S1"
    return ""


def filter_and_rank_stage_rows(
    rows: list[dict],
    *,
    stage_filter: str = "Stage 2 Only (Score ≥ 7/8)",
    search_q: str = "",
    sector_filter: str = "All Sectors",
    min_avg_tv_cr: float = 0.0,
    max_off_52h_pct: float = 100.0,
    max_cmp: float = 0.0,
    sort_by: str = "Template Score + 6M Return ↓",
) -> list[dict]:
    """Filter and rank Stage Analysis rows cleanly (pure helper for UI & tests)."""
    filtered: list[dict] = []
    q = search_q.strip().upper()

    for r in rows or []:
        sym = str(r.get("symbol", "")).replace(".NS", "").upper()
        stg = int(r.get("stage") or 1)
        prev_stg = r.get("prev_stage")
        score = int(r.get("score") or 0)
        cmp_v = float(r.get("cmp") or 0.0)
        sector = str(r.get("sector") or "Unknown")
        tv_cr = float(r.get("avg_tv_cr") or 0.0)
        dist_52h = _safe_from_52h(r)

        if max_cmp > 0 and cmp_v > max_cmp:
            continue
        if min_avg_tv_cr > 0 and tv_cr > 0 and tv_cr < min_avg_tv_cr:
            continue
        elif min_avg_tv_cr > 0 and "avg_tv_cr" in r and tv_cr < min_avg_tv_cr:
            continue
        if max_off_52h_pct < 100.0 and dist_52h < -abs(float(max_off_52h_pct)):
            continue
        if sector_filter != "All Sectors" and sector != sector_filter:
            continue
        if q and q not in sym and q not in sector.upper():
            continue

        if "8/8" in stage_filter:
            if not (stg == 2 and score >= 8):
                continue
        elif "Stage 2 Only" in stage_filter:
            if not (stg == 2 and score >= 7):
                continue
        elif "Fresh Stage 2" in stage_filter:
            if not (stg == 2 and prev_stg is not None and int(prev_stg) != 2):
                continue
        elif "Stage 1 Basing" in stage_filter:
            if not (stg == 1 and score >= 5):
                continue
        elif "Stage 3" in stage_filter:
            if stg != 3:
                continue
        elif "Stage 4" in stage_filter:
            if stg != 4:
                continue

        filtered.append(r)

    if sort_by == "Template Score + 6M Return ↓":
        filtered.sort(key=lambda r: (int(r.get("score") or 0), _safe_sret(r), _safe_from_52h(r)), reverse=True)
    elif sort_by == "6M Return ↓":
        filtered.sort(key=_safe_sret, reverse=True)
    elif sort_by == "Nearest 52W High ↓":
        filtered.sort(key=_safe_from_52h, reverse=True)
    elif sort_by == "Day Chg % ↓":
        filtered.sort(key=lambda r: float(r.get("day_change_pct") or 0.0), reverse=True)
    elif sort_by == "Tightest Above 50 SMA ↑":
        filtered.sort(key=lambda r: abs(float(r.get("pct_above_50ma") or 999.0)))
    elif sort_by == "Burst Power ↓":
        filtered.sort(key=lambda r: (int(r.get("burst_power") or 0), _safe_sret(r)), reverse=True)
    elif sort_by == "CMP ↑":
        filtered.sort(key=lambda r: float(r.get("cmp") or 0.0))

    return filtered


def _render_stage_inspector(selected_row: dict, bulk_ohlcv: dict[str, pd.DataFrame]) -> None:
    """Interactive 8-criteria Minervini scorecard + 1-Year Plotly chart with 50/150/200 SMAs."""
    sym = str(selected_row.get("symbol", "")).replace(".NS", "").upper()
    stg = int(selected_row.get("stage") or 1)
    score = int(selected_row.get("score") or 0)
    trans = _stage_transition_label(selected_row)
    cmp_v = float(selected_row.get("cmp") or 0.0)
    ma50 = float(selected_row.get("ma50") or 0.0)
    ma150 = float(selected_row.get("ma150") or 0.0)
    ma200 = float(selected_row.get("ma200") or 0.0)
    hi52 = float(selected_row.get("hi52") or 0.0)
    lo52 = float(selected_row.get("lo52") or 0.0)
    sret_pct = _safe_sret(selected_row) * 100.0
    bret_pct = float(selected_row.get("bench_ret") or 0.0) * 100.0

    stg_title = {
        2: "🟢 STAGE 2 (Advancing Uptrend)",
        1: "⚪ STAGE 1 (Basing / Consolidation)",
        3: "🟠 STAGE 3 (Topping / Distribution)",
        4: "🔴 STAGE 4 (Declining Downtrend)",
    }.get(stg, f"Stage {stg}")

    c_left, c_right = st.columns([1.35, 2.25])
    with c_left:
        st.markdown(
            f'<div style="background:#0f172a;border:1px solid rgba(56,189,248,0.28);border-radius:10px;padding:14px;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="font-size:1.15rem;font-weight:800;color:#38bdf8;">{sym}</span>'
            f'<span style="font-size:0.85rem;font-weight:700;color:#fbbf24;">{score}/8 {trans}</span></div>'
            f'<div style="font-size:0.82rem;color:#94a3b8;margin:4px 0 10px 0;">'
            f'{selected_row.get("company_name", sym)} · {selected_row.get("sector", "Unknown")}</div>'
            f'<div style="font-size:0.88rem;font-weight:700;color:#f8fafc;margin-bottom:8px;">{stg_title}</div>'
            f'<div style="font-size:0.8rem;color:#cbd5e1;">'
            f'CMP: <b>₹{cmp_v:,.2f}</b> · 50 SMA: <b>₹{ma50:,.2f}</b> · 200 SMA: <b>₹{ma200:,.2f}</b><br>'
            f'52W Range: ₹{lo52:,.2f} – ₹{hi52:,.2f} · 6M Ret: <b>{sret_pct:+.1f}%</b> (Nifty {bret_pct:+.1f}%)'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        crit = selected_row.get("criteria") or {}
        if crit:
            items = [
                ("C1", "Price > 150 & 200 SMA", crit.get("c1", False)),
                ("C2", "150 SMA > 200 SMA", crit.get("c2", False)),
                ("C3", "200 SMA Rising (≥ 1M)", crit.get("c3", False)),
                ("C4", "50 SMA > 150 & 200 SMA", crit.get("c4", False)),
                ("C5", "Price > 50 SMA", crit.get("c5", False)),
                ("C6", "≥ +30% Above 52W Low", crit.get("c6", False)),
                ("C7", "Within 25% of 52W High", crit.get("c7", False)),
                ("C8", "6M Return > Nifty 50", crit.get("c8", False)),
            ]
            rows_chk = "".join(
                f'<div style="display:flex;justify-content:space-between;padding:4px 8px;'
                f'border-bottom:1px solid rgba(255,255,255,0.05);font-size:0.78rem;">'
                f'<span style="color:#cbd5e1;"><b>{code}</b> {desc}</span>'
                f'<span style="font-weight:800;color:{"#00e676" if ok else "#f87171"};">{"✅ PASS" if ok else "❌ FAIL"}</span>'
                f'</div>'
                for code, desc, ok in items
            )
            st.markdown(
                f'<div style="margin-top:8px;background:#0b1220;border:1px solid rgba(255,255,255,0.08);border-radius:8px;padding:6px 4px;">'
                f'{rows_chk}</div>',
                unsafe_allow_html=True,
            )

    with c_right:
        df = (bulk_ohlcv or {}).get(sym)
        if df is None or len(df) < 50:
            st.info(f"Live chart bars not loaded in memory for {sym}. Click **🔄 Live Sync & Rescan** to load full bars.")
            return

        work = df.sort_values("Date").copy() if "Date" in df.columns else df.copy()
        work["SMA50"] = work["Close"].astype(float).rolling(50).mean()
        work["SMA150"] = work["Close"].astype(float).rolling(150).mean()
        work["SMA200"] = work["Close"].astype(float).rolling(200).mean()
        view = work.tail(252)

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.74, 0.26],
        )
        fig.add_trace(
            go.Candlestick(
                x=view["Date"],
                open=view["Open"],
                high=view["High"],
                low=view["Low"],
                close=view["Close"],
                name=sym,
                increasing_line_color="#00e676",
                decreasing_line_color="#ef4444",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(go.Scatter(x=view["Date"], y=view["SMA50"], name="50 SMA", line=dict(color="#38bdf8", width=1.8)), row=1, col=1)
        fig.add_trace(go.Scatter(x=view["Date"], y=view["SMA150"], name="150 SMA", line=dict(color="#fbbf24", width=1.6, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=view["Date"], y=view["SMA200"], name="200 SMA", line=dict(color="#c084fc", width=2.0)), row=1, col=1)
        if hi52 > 0:
            fig.add_hline(y=hi52, line_dash="dash", line_color="rgba(0,230,118,0.45)", annotation_text="52W High", row=1, col=1)

        vol_colors = ["#00e676" if float(c) >= float(o) else "#ef4444" for o, c in zip(view["Open"], view["Close"])]
        fig.add_trace(go.Bar(x=view["Date"], y=view["Volume"], name="Volume", marker_color=vol_colors, showlegend=False), row=2, col=1)

        fig.update_layout(
            template="plotly_dark",
            plot_bgcolor="#090d16",
            paper_bgcolor="#090d16",
            height=420,
            margin=dict(l=20, r=20, t=28, b=20),
            xaxis_rangeslider_visible=False,
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)


def render() -> None:
    st.markdown("### 🏆 Minervini Trend Template — Interactive Stage Analyzer")
    st.markdown(
        "<p style='font-size:0.9rem;color:#94a3b8;margin-top:-6px;'>"
        "Evaluates Minervini's 8 Trend Template rules & Weinstein Stages (1–4) directly on cached + 10-day synced OHLCV—no slow 2-year re-downloads needed."
        "</p>",
        unsafe_allow_html=True,
    )

    if _SA_CACHE_KEY not in st.session_state:
        # Auto-compute fast from local bulk cache on first open (no slow network stall)
        with st.spinner("Computing Stage 1–4 classifications from OHLCV cache..."):
            rows_init, bulk_init, bench_init = run_live_stage_analysis(force_sync=False)
            if rows_init:
                st.session_state[_SA_CACHE_KEY] = rows_init
                st.session_state[_SA_BULK_KEY] = bulk_init
                st.session_state[_SA_META_KEY] = {
                    "bench_ret": bench_init,
                    "source": "Live Cache + 10d Sync",
                    "date": get_market_date(for_display=False),
                }
            else:
                sa_d = database.get_all_latest_scan_dates().get("scanned_stage_analysis") or database.get_best_scan_date()
                cached_sa = database.get_cached_stage_analysis(sa_d) if sa_d else []
                st.session_state[_SA_CACHE_KEY] = cached_sa or []
                st.session_state[_SA_BULK_KEY] = bulk_init
                st.session_state[_SA_META_KEY] = {"bench_ret": 0.0, "source": f"DB Fallback ({sa_d or 'N/A'})", "date": sa_d or ""}

    c_btn1, c_btn2, c_info = st.columns([1.4, 1.4, 3.2])
    with c_btn1:
        sync_btn = st.button("🔄 Live Sync & Rescan (10d)", type="primary", use_container_width=True, key="sa_live_sync_btn")
    with c_btn2:
        load_db_btn = st.button("📥 Load Full-Scan DB Snapshot", use_container_width=True, key="sa_load_db_btn")

    if sync_btn:
        with st.spinner("Syncing last 10 trading days & re-evaluating all NSE stages..."):
            rows_live, bulk_live, bench_live = run_live_stage_analysis(force_sync=True)
            st.session_state[_SA_CACHE_KEY] = rows_live
            st.session_state[_SA_BULK_KEY] = bulk_live
            st.session_state["stage_analysis_results"] = rows_live
            today_str = get_market_date(for_display=False)
            st.session_state[_SA_META_KEY] = {
                "bench_ret": bench_live,
                "source": "Live Synced Now",
                "date": today_str,
            }
            threading.Thread(
                target=database.save_stage_analysis_only,
                args=(today_str, rows_live),
                daemon=True,
                name="Save_Stage_Analysis_DB",
            ).start()
            st.rerun()

    if load_db_btn:
        sa_d = database.get_all_latest_scan_dates().get("scanned_stage_analysis") or database.get_best_scan_date()
        cached_sa = database.get_cached_stage_analysis(sa_d) if sa_d else []
        st.session_state[_SA_CACHE_KEY] = cached_sa or []
        st.session_state[_SA_META_KEY] = {"bench_ret": 0.0, "source": f"DB Snapshot ({sa_d or 'N/A'})", "date": sa_d or ""}
        st.rerun()

    raw_rows: list[dict] = st.session_state.get(_SA_CACHE_KEY, []) or []
    bulk_ohlcv: dict[str, pd.DataFrame] = st.session_state.get(_SA_BULK_KEY, {}) or {}
    meta = st.session_state.get(_SA_META_KEY, {})

    with c_info:
        b_pct = float(meta.get("bench_ret") or 0.0) * 100.0
        st.caption(
            f"Source: **{meta.get('source', 'Cache')}** · Stocks Evaluated: **{len(raw_rows)}** · "
            f"Nifty 6M Benchmark: **{b_pct:+.1f}%**"
        )

    if not raw_rows:
        st.warning("⚠️ No Stage Analysis data available. Click **🔄 Live Sync & Rescan (10d)** above to scan now.")
        return

    # Apply sidebar universe selection cleanly
    univ_sel = st.session_state.get("universe_selection", "Top 1000 NSE Stocks (By Market Cap)")
    univ_rows = raw_rows
    if "ALL NSE" not in str(univ_sel).upper() and any(k in str(univ_sel).upper() for k in ("NIFTY 500", "NIFTY 100", "NIFTY 50", "WATCHLIST")):
        valid_set = set(_resolve_universe_symbols(univ_sel))
        if valid_set:
            univ_rows = [r for r in raw_rows if str(r.get("symbol", "")).replace(".NS", "").upper() in valid_set]

    # Stage Distribution KPI Bar
    total_u = max(1, len(univ_rows))
    cnt_s2 = sum(1 for r in univ_rows if int(r.get("stage") or 1) == 2 and int(r.get("score") or 0) >= 7)
    cnt_s2_8 = sum(1 for r in univ_rows if int(r.get("stage") or 1) == 2 and int(r.get("score") or 0) >= 8)
    cnt_fresh_s2 = sum(1 for r in univ_rows if int(r.get("stage") or 1) == 2 and r.get("prev_stage") is not None and int(r["prev_stage"]) != 2)
    cnt_s1 = sum(1 for r in univ_rows if int(r.get("stage") or 1) == 1)
    cnt_s3 = sum(1 for r in univ_rows if int(r.get("stage") or 1) == 3)
    cnt_s4 = sum(1 for r in univ_rows if int(r.get("stage") or 1) == 4)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("🟢 Stage 2 (≥7/8)", cnt_s2, f"{cnt_s2 / total_u * 100:.1f}% · {cnt_s2_8} Elite 8/8")
    k2.metric("🚀 Fresh → Stage 2", cnt_fresh_s2, "Moved into S2 in last 5d")
    k3.metric("⚪ Stage 1 (Basing)", cnt_s1, f"{cnt_s1 / total_u * 100:.1f}% of universe")
    k4.metric("🟠 Stage 3 (Topping)", cnt_s3, f"{cnt_s3 / total_u * 100:.1f}% of universe")
    k5.metric("🔴 Stage 4 (Decline)", cnt_s4, f"{cnt_s4 / total_u * 100:.1f}% of universe")

    # Interactive filter row
    f1, f2, f3, f4 = st.columns([2.2, 1.5, 1.5, 1.2])
    with f1:
        sa_stage_filter = st.selectbox(
            "🎯 Stage / Transition View:",
            [
                "Stage 2 Only (Score ≥ 7/8)",
                "Stage 2 Elite (8/8 Only)",
                "🚀 Fresh Stage 2 Breakouts (Transitioned ↑)",
                "👀 Stage 1 Basing Watchlist (Score 5–6/8)",
                "⚠️ Stage 3 Topping (Caution)",
                "🔴 Stage 4 Declining",
                "All Stages (1-4)",
            ],
            index=0,
            key="sa_stage_filter_sel",
        )
    with f2:
        sectors = sorted({str(r.get("sector") or "Unknown") for r in univ_rows})
        sa_sector = st.selectbox("🏢 Sector:", ["All Sectors"] + sectors, key="sa_sector_sel")
    with f3:
        sa_sort_by = st.selectbox(
            "📊 Rank By:",
            [
                "Template Score + 6M Return ↓",
                "6M Return ↓",
                "Nearest 52W High ↓",
                "Day Chg % ↓",
                "Tightest Above 50 SMA ↑",
                "Burst Power ↓",
                "CMP ↑",
            ],
            key="sa_sort_by_sel",
        )
    with f4:
        sa_top_n = st.selectbox("Show Rows:", [25, 50, 100, 250, "All"], index=1, key="sa_top_n_sel")

    g1, g2, g3 = st.columns([2.0, 1.4, 1.6])
    with g1:
        sa_search = st.text_input("🔍 Search Symbol / Sector:", "", placeholder="e.g. BEL, HAL, Capital Goods...", key="sa_search_inp")
    with g2:
        sa_min_tv = st.selectbox("💰 Min Turnover (₹ Cr/d):", [0.0, 1.0, 3.0, 5.0, 10.0, 25.0], index=1, key="sa_min_tv_sel")
    with g3:
        sa_max_off52 = st.slider("📏 Max % Off 52W High:", min_value=5, max_value=100, value=30, step=5, key="sa_off52_slider")

    sa_list = filter_and_rank_stage_rows(
        univ_rows,
        stage_filter=sa_stage_filter,
        search_q=sa_search,
        sector_filter=sa_sector,
        min_avg_tv_cr=float(sa_min_tv),
        max_off_52h_pct=float(sa_max_off52),
        max_cmp=float(st.session_state.get("global_max_cmp", 0) or 0.0),
        sort_by=sa_sort_by,
    )

    if not sa_list:
        st.info("No stocks matched the current Stage Analysis filters. Try loosening Max % Off 52W High or Min Turnover.")
        return

    display_sa = sa_list[: int(sa_top_n)] if sa_top_n != "All" else sa_list

    # Interactive Stock Inspector + Plotly Chart
    with st.expander("🔎 Interactive Stock Inspector & 8-Criteria Chart", expanded=True):
        sym_choices = [
            f"{str(r['symbol']).replace('.NS', '')} — {r.get('template_str', '')} ({_safe_sret(r) * 100:+.1f}% 6M)"
            for r in display_sa
        ]
        sel_idx = st.selectbox(
            "Select Stock to Inspect 8 Minervini Rules & 50/150/200 SMA Chart:",
            range(len(display_sa)),
            format_func=lambda idx: sym_choices[idx],
            key="sa_inspect_stock_idx",
        )
        _render_stage_inspector(display_sa[sel_idx], bulk_ohlcv)

    st.markdown(f"#### 📊 Ranked Stage Setups (Showing **{len(display_sa)}** of **{len(sa_list)}** matched)")

    # Exports
    e1, e2, _ = st.columns([1.6, 2.0, 5.0])
    with e1:
        df_export = pd.DataFrame(display_sa).copy()
        if "sRet" in df_export.columns and "sret" not in df_export.columns:
            df_export["sret"] = df_export["sRet"]
        df_export["symbol"] = df_export["symbol"].astype(str).str.replace(".NS", "", regex=False)
        df_export.insert(0, "Rank", range(1, len(df_export) + 1))
        keep_cols = [c for c in ("Rank", "symbol", "company_name", "sector", "cmp", "day_change_pct", "stage", "template_str", "score", "sret", "lo52", "hi52", "avg_tv_cr") if c in df_export.columns]
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
            df_export[keep_cols].to_excel(writer, index=False, sheet_name="Stage Analysis")
        st.download_button(
            label="📥 Download Excel",
            data=buffer.getvalue(),
            file_name=f"Stage_Analysis_{meta.get('date') or 'live'}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="download_sa_excel",
        )
    with e2:
        tv_txt = ",".join(f"NSE:{str(r['symbol']).replace('.NS', '')}" for r in display_sa[:250])
        st.download_button(
            label="📋 TradingView List (.txt)",
            data=tv_txt.encode("utf-8"),
            file_name="stage_analysis_tv.txt",
            mime="text/plain",
            key="download_sa_tv",
        )

    # Render upgraded table
    missing_nitin = [str(r.get("symbol", "")) for r in display_sa if "burst_power" not in r]
    nitin_fallback_map = database_nitin_lookup(missing_nitin) if missing_nitin else {}

    html_parts = [
        '<div style="overflow-x:auto;border:1px solid #1e293b;border-radius:8px;background:#0D1B2A;">'
        '<table class="styled-table" style="width:100%;border-collapse:collapse;color:white;">'
        '<thead><tr style="background:#1e293b;color:#C9A84C;font-size:12px;text-align:left;">'
        '<th style="padding:10px 8px;text-align:center;">RANK</th>'
        '<th style="padding:10px 8px;">STOCK</th>'
        '<th style="padding:10px 8px;text-align:right;">CMP / DAY</th>'
        '<th style="padding:10px 8px;">STAGE</th>'
        '<th style="padding:10px 8px;">TEMPLATE</th>'
        '<th style="padding:10px 8px;text-align:right;">6M RET</th>'
        '<th style="padding:10px 8px;text-align:right;">52W HI / LO</th>'
        '<th style="padding:10px 8px;text-align:center;color:#00e676;">POCKET PIVOT</th>'
        '<th style="padding:10px 8px;text-align:center;color:#fbbf24;">BURST</th>'
        '<th style="padding:10px 8px;text-align:center;color:#c084fc;">DOTS 15D</th>'
        '<th style="padding:10px 8px;text-align:center;">ADR% / SQZ</th>'
        '</tr></thead><tbody>'
    ]

    for rank_idx, r in enumerate(display_sa, 1):
        sym_display = str(r["symbol"]).replace(".NS", "")
        stg = int(r.get("stage") or 1)
        sc = int(r.get("score") or 0)
        tmpl = str(r.get("template_str") or f"{sc}/8")
        cmp_v = float(r.get("cmp") or 0.0)
        day_chg = float(r.get("day_change_pct") or 0.0)
        sret_pct = _safe_sret(r) * 100.0
        from_52h = _safe_from_52h(r)
        lo52_v = float(r.get("lo52") or 0.0)
        from_52l = float(r.get("from_52l_pct") if r.get("from_52l_pct") is not None else (((cmp_v - lo52_v) / lo52_v * 100.0) if lo52_v > 0 else 0.0))

        stg_lbl, stg_col = {
            2: ("STAGE 2 ▲", "#00FF00"),
            4: ("STAGE 4 ▼", "#FF4444"),
            3: ("STAGE 3 ◆", "#FFA500"),
        }.get(stg, ("STAGE 1 ▬", "#C0C0C0"))
        trans_txt = _stage_transition_label(r)
        trans_html = f'<div style="font-size:10px;color:#38bdf8;font-weight:700;">{trans_txt}</div>' if trans_txt else ""

        tmpl_col = "#00FF00" if sc >= 7 else ("#FFFF00" if sc >= 5 else "#808080")
        ret_col = "#00e676" if sret_pct >= 0 else "#ef4444"
        tv_txt = f" · ₹{r['avg_tv_cr']:.1f}Cr" if r.get("avg_tv_cr") else ""
        nitin_row = r if "burst_power" in r else nitin_fallback_map.get(sym_display.upper(), {})

        html_parts.append(
            f'<tr style="border-bottom:1px solid #1e293b;">'
            f'<td style="padding:8px;text-align:center;color:#fbbf24;font-weight:bold;">#{rank_idx}</td>'
            f'<td style="padding:8px;"><a href="https://in.tradingview.com/chart/?symbol=NSE:{sym_display}" target="_blank" style="color:#38bdf8;font-weight:bold;text-decoration:none;">{sym_display} ↗</a>'
            f'<div style="font-size:11px;color:#64748b;">{r.get("sector", "Unknown")}{tv_txt}</div></td>'
            f'<td style="padding:8px;text-align:right;white-space:nowrap;"><div style="color:#e2e8f0;font-weight:700;">₹{cmp_v:,.2f}</div>'
            f'<div>{get_day_change_badge_html(day_chg)}</div></td>'
            f'<td style="padding:8px;color:{stg_col};font-weight:bold;font-size:12px;">{stg_lbl}{trans_html}</td>'
            f'<td style="padding:8px;color:{tmpl_col};font-weight:bold;font-size:13px;">{tmpl}</td>'
            f'<td style="padding:8px;text-align:right;color:{ret_col};font-weight:bold;">{sret_pct:+.1f}%</td>'
            f'<td style="padding:8px;text-align:right;white-space:nowrap;"><div style="color:#cbd5e1;">{from_52h:+.1f}% Hi</div>'
            f'<div style="font-size:11px;color:#00e676;">+{from_52l:.1f}% Lo</div></td>'
            f'{format_nitin_cells_html(nitin_row)}'
            f'</tr>'
        )

    html_parts.append("</tbody></table></div>")
    st.markdown("".join(html_parts), unsafe_allow_html=True)


def database_nitin_lookup(symbols: list[str]) -> dict[str, dict]:
    from nitin_indicators import get_nitin_metrics_map

    return get_nitin_metrics_map(symbols) if symbols else {}
