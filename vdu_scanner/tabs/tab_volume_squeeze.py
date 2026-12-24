"""
tab_volume_squeeze.py
Full-universe (NSE Top 1000/1500) scanners for:
  1. 📈 Increasing Volume (consecutive day-by-day rising volume + volume > average volume)
  2. 🟡 NR & Low Sqz      (NR7 narrow range & Low Squeeze across all stocks)
  3. 🔥 High & Mid Sqz    (🔴 High Sqz & 🟠 Mid Sqz across all stocks)
  4. 🟢 Sqz Fired         (🟢 Fired squeeze breakouts across all stocks)
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pandas as pd
import streamlit as st

from data_fetcher import get_top1500_nse_symbols, fetch_sector_map, fetch_nse_delivery_history
from local_cache_manager import bulk_get_cached_ohlcv, sync_recent_ohlcv
from nitin_indicators import compute_all_nitin_metrics, format_nitin_cells_html
from utils import get_day_change_badge_html


# ---------------------------------------------------------------------------
# Pure calculation helpers (tested independently of Streamlit)
# ---------------------------------------------------------------------------

def _fmt_vol(v: float) -> str:
    """Format share volume concisely (Cr / L / K)."""
    if v >= 1e7:
        return f"{v / 1e7:.2f}Cr"
    if v >= 1e5:
        return f"{v / 1e5:.1f}L"
    if v >= 1e3:
        return f"{v / 1e3:.0f}K"
    return f"{int(v)}"


def compute_volume_ramp_metrics(df: pd.DataFrame) -> dict | None:
    """
    Evaluate day-by-day consecutive volume increase and volume vs 20d/50d average.
    Returns None if insufficient bars (< 22) or invalid price/volume.
    """
    if df is None or len(df) < 22:
        return None

    work = df.sort_values("Date").reset_index(drop=True) if "Date" in df.columns else df
    close = work["Close"].astype(float).values
    vol = work["Volume"].astype(float).values

    cmp_val = float(close[-1])
    prev_close = float(close[-2])
    if cmp_val < 10.0 or prev_close <= 0:
        return None

    curr_vol = float(vol[-1])
    # Baseline averages exclude today so a volume spike does not inflate its own benchmark
    hist_20 = vol[-21:-1] if len(vol) >= 21 else vol[:-1]
    hist_50 = vol[-51:-1] if len(vol) >= 51 else hist_20
    avg_vol_20 = float(np.mean(hist_20)) if len(hist_20) > 0 else 0.0
    avg_vol_50 = float(np.mean(hist_50)) if len(hist_50) > 0 else avg_vol_20
    if avg_vol_20 < 20_000 or curr_vol <= 0:
        return None

    # Count consecutive day-by-day rising volume transitions backwards from today
    consec_days = 0
    for idx in range(len(vol) - 1, 0, -1):
        if vol[idx] > vol[idx - 1] and vol[idx - 1] > 0:
            consec_days += 1
        else:
            break

    day_chg_pct = round(((cmp_val - prev_close) / prev_close) * 100.0, 2)
    vol_vs_20 = round(curr_vol / avg_vol_20, 2)
    vol_vs_50 = round(curr_vol / avg_vol_50, 2) if avg_vol_50 > 0 else vol_vs_20
    vol_step_pct = round(((curr_vol - float(vol[-2])) / float(vol[-2])) * 100.0, 1) if vol[-2] > 0 else 0.0

    # Last up to 4 bars progression string: e.g. "1.2L -> 1.9L -> 2.8L -> 4.3L"
    tail_vols = vol[-min(4, len(vol)):]
    vol_trail = " → ".join(_fmt_vol(float(v)) for v in tail_vols)

    # Trend / 30 SMA & 50 SMA classification
    sma_30 = float(np.mean(close[-30:])) if len(close) >= 30 else None
    sma_50 = float(np.mean(close[-50:])) if len(close) >= 50 else None
    sma_30_prev5 = float(np.mean(close[-35:-5])) if len(close) >= 35 else None
    sma_30_rising = bool(sma_30 is not None and sma_30_prev5 is not None and sma_30 > sma_30_prev5)
    above_30sma = bool(sma_30 is not None and cmp_val >= sma_30)
    above_50sma = bool(sma_50 is not None and cmp_val >= sma_50)
    pct_vs_30sma = round(((cmp_val - sma_30) / sma_30) * 100.0, 2) if (sma_30 and sma_30 > 0) else None
    if sma_30 is None:
        trend_label = "—"
    elif above_30sma and (sma_30_rising or above_50sma):
        trend_label = "🟢 Uptrend"
    elif above_30sma:
        trend_label = "🟡 Above 30 SMA"
    else:
        trend_label = "🔴 Downtrend"

    return {
        "cmp": round(cmp_val, 2),
        "day_change_pct": day_chg_pct,
        "curr_vol": int(curr_vol),
        "avg_vol_20": int(avg_vol_20),
        "vol_vs_20": vol_vs_20,
        "vol_vs_50": vol_vs_50,
        "consec_vol_days": int(consec_days),
        "vol_step_pct": vol_step_pct,
        "vol_trail": vol_trail,
        "sma_30": round(sma_30, 2) if sma_30 is not None else None,
        "sma_50": round(sma_50, 2) if sma_50 is not None else None,
        "pct_vs_30sma": pct_vs_30sma,
        "above_30sma": above_30sma,
        "above_50sma": above_50sma,
        "sma_30_rising": sma_30_rising,
        "trend_label": trend_label,
    }


def scan_all_stocks_volume_and_squeeze(
    symbols: list[str] | None = None,
    sync_live: bool = True,
    force_sync: bool = False,
) -> list[dict]:
    """
    Scan the full NSE Top-1000/1500 universe once and compute both Volume Ramp
    and Nitin Squeeze/NR7/Burst/Pocket-Pivot metrics for every eligible stock.
    """
    is_full_universe = symbols is None
    target_syms = symbols or [
        s.strip().upper().replace(".NS", "")
        for s in get_top1500_nse_symbols()
        if str(s).strip()
    ]
    bulk_data = bulk_get_cached_ohlcv(target_syms, "1d")
    if is_full_universe and sync_live:
        bulk_data = sync_recent_ohlcv(target_syms, bulk_data, period="10d", force=force_sync)
    try:
        sector_map = fetch_sector_map()
    except Exception:
        sector_map = {}

    nitin_cache = None
    try:
        if "_nitin_metrics_cache" not in st.session_state:
            st.session_state["_nitin_metrics_cache"] = {}
        nitin_cache = st.session_state["_nitin_metrics_cache"]
    except Exception:
        nitin_cache = None

    rows: list[dict] = []
    for sym in target_syms:
        df = bulk_data.get(sym)
        if df is None or len(df) < 22:
            continue
        v_metrics = compute_volume_ramp_metrics(df)
        if not v_metrics:
            continue

        n_metrics = compute_all_nitin_metrics(df)
        if nitin_cache is not None:
            nitin_cache[sym] = n_metrics

        rows.append({
            "symbol": sym,
            "sector": sector_map.get(sym, "Unknown"),
            **v_metrics,
            **n_metrics,
        })

    return rows


# ---------------------------------------------------------------------------
# Ranking & Scoring Helpers (0-100 composite score tailored to each tab)
# ---------------------------------------------------------------------------

def compute_tab_rank_score(row: dict, tab_kind: str) -> float:
    """
    Compute a 0-100 ranking score tailored to each scanner tab:
      - 'volume':   consecutive vol days, vol vs 20d avg, price up, pocket pivot, burst/dots
      - 'nr_low':   NR7+Low Sqz combo, tight ADR%, burst DNA, pocket pivot/vol, up-dots bias
      - 'high_mid': High vs Mid squeeze tightness, NR7 bonus, burst DNA, PP/vol streak, low ADR%
      - 'fired':    volume thrust vs 20d avg, bullish price change / NR7 continuation, PP, burst
    """
    consec = int(row.get("consec_vol_days", 0) or 0)
    vr20 = float(row.get("vol_vs_20", 0.0) or 0.0)
    chg = float(row.get("day_change_pct", 0.0) or 0.0)
    is_pp = bool(row.get("is_pocket_pivot", False))
    pp_cnt = int(row.get("pp_count_20d", 0) or 0)
    burst = float(row.get("burst_power", 0) or 0)
    up_dots = int(row.get("up_dot_count", 0) or 0)
    dn_dots = int(row.get("down_dot_count", 0) or 0)
    adr = float(row.get("adr_pct", 0.0) or 0.0)
    is_nr7 = bool(row.get("is_nr7", False))
    sqz = str(row.get("sqz_state", ""))

    if tab_kind == "volume":
        s_streak = min(28.0, consec * 5.5)
        s_vol = min(22.0, max(0.0, (vr20 - 1.0) * 9.0))
        s_price = 12.0 if chg >= 3.0 else (8.0 if chg >= 1.0 else (4.0 if chg > 0.0 else 0.0))
        s_pp = 13.0 if is_pp else min(9.0, pp_cnt * 1.8)
        s_dna = min(10.0, burst * 0.5) + min(5.0, up_dots * 2.5)
        t_lbl = str(row.get("trend_label", ""))
        s_trend = 10.0 if "Uptrend" in t_lbl else (6.0 if row.get("above_30sma") else 0.0)
        total = s_streak + s_vol + s_price + s_pp + s_dna + s_trend
    elif tab_kind == "nr_low":
        if is_nr7 and sqz == "🟡 Low Sqz":
            s_sqz = 35.0
        elif is_nr7:
            s_sqz = 22.0
        else:
            s_sqz = 20.0
        s_tight = max(0.0, min(20.0, 22.0 - adr * 2.5)) if adr > 0 else 10.0
        s_burst = min(20.0, burst * 0.8)
        s_pp = (10.0 if is_pp else min(6.0, pp_cnt * 1.5)) + min(5.0, vr20 * 2.5)
        s_dots = min(10.0, max(0, up_dots - dn_dots) * 4.0)
        total = s_sqz + s_tight + s_burst + s_pp + s_dots
    elif tab_kind == "high_mid":
        s_sqz = 35.0 if sqz == "🔴 High Sqz" else 22.0
        s_nr7 = 15.0 if is_nr7 else 0.0
        s_burst = min(25.0, burst)
        s_pp = (10.0 if is_pp else min(6.0, pp_cnt * 1.5)) + min(5.0, consec * 1.5)
        s_tight = max(0.0, min(10.0, 12.0 - adr * 1.5)) if adr > 0 else 5.0
        total = s_sqz + s_nr7 + s_burst + s_pp + s_tight
    else:  # 'fired'
        s_vol = min(30.0, max(0.0, (vr20 - 0.8) * 12.0))
        s_mom = min(25.0, max(0.0, chg * 4.0))
        if is_nr7 and chg >= 0.0:
            s_mom = max(s_mom, 14.0)
        s_pp = 15.0 if is_pp else min(9.0, pp_cnt * 2.0)
        s_burst = min(20.0, burst * 0.8)
        s_streak = min(10.0, consec * 2.5)
        total = s_vol + s_mom + s_pp + s_burst + s_streak

    return round(max(0.0, min(100.0, total)), 1)


def rank_and_sort_rows(rows: list[dict], tab_kind: str, sort_by: str) -> list[dict]:
    """Attach `rank_score`, sort by selected criterion, and assign 1-based `rank`."""
    scored = [{**r, "rank_score": compute_tab_rank_score(r, tab_kind)} for r in rows]

    if sort_by == "Vol / 20d Avg ↓":
        scored.sort(key=lambda x: (x["vol_vs_20"], x["rank_score"]), reverse=True)
    elif sort_by == "Delivery % ↓":
        scored.sort(
            key=lambda x: (
                float(x["delivery_pct"]) if x.get("delivery_pct") is not None else -1.0,
                x["vol_vs_20"],
                x["rank_score"],
            ),
            reverse=True,
        )
    elif sort_by == "Consec Days ↓":
        scored.sort(key=lambda x: (x["consec_vol_days"], x["vol_vs_20"], x["rank_score"]), reverse=True)
    elif sort_by == "Consec Vol Days ↓":
        scored.sort(key=lambda x: (x["consec_vol_days"], x["vol_vs_20"], x["rank_score"]), reverse=True)
    elif sort_by == "Day Chg % ↓":
        scored.sort(key=lambda x: (x["day_change_pct"], x["vol_vs_20"]), reverse=True)
    elif sort_by == "Burst ↓":
        scored.sort(key=lambda x: (x.get("burst_power", 0), x["rank_score"]), reverse=True)
    elif sort_by == "ADR% ↑ (Tightest)":
        scored.sort(key=lambda x: (x.get("adr_pct", 999.0), -x["rank_score"]))
    elif sort_by == "NR7 + Low Sqz First":
        scored.sort(
            key=lambda x: (
                int(bool(x.get("is_nr7"))) + int(x.get("sqz_state") == "🟡 Low Sqz"),
                x["rank_score"],
            ),
            reverse=True,
        )
    elif sort_by == "High Sqz First":
        scored.sort(
            key=lambda x: (
                2 if x.get("sqz_state") == "🔴 High Sqz" else 1,
                int(bool(x.get("is_nr7"))),
                x["rank_score"],
            ),
            reverse=True,
        )
    else:  # "🏆 Rank Score ↓" (default)
        scored.sort(key=lambda x: (x["rank_score"], x["vol_vs_20"], x["day_change_pct"]), reverse=True)

    for rank_num, r in enumerate(scored, 1):
        r["rank"] = rank_num
    return scored


# ---------------------------------------------------------------------------
# Shared UI / Table Helpers
# ---------------------------------------------------------------------------

def filter_increasing_volume_by_trend(
    rows: list[dict],
    trend_mode: str,
    max_downtrend: int = 10,
) -> list[dict]:
    """
    Filter ranked Increasing Volume rows by trend / 30 SMA status.
    Default mode `"Above 30 SMA (+ Top 10 Downtrend)"` keeps ALL matching
    Uptrend / Above 30 SMA stocks plus up to `max_downtrend` top downtrend rows.
    """
    def _is_above(r: dict) -> bool:
        lbl = str(r.get("trend_label", ""))
        return bool(r.get("above_30sma")) or ("Uptrend" in lbl) or ("Above 30 SMA" in lbl)

    def _is_uptrend(r: dict) -> bool:
        return "Uptrend" in str(r.get("trend_label", ""))

    def _is_downtrend(r: dict) -> bool:
        return "Downtrend" in str(r.get("trend_label", ""))

    if trend_mode == "Uptrend Only":
        out = [r for r in rows if _is_uptrend(r)]
    elif trend_mode == "Uptrend / Above 30 SMA Only":
        out = [r for r in rows if _is_above(r)]
    elif trend_mode == "Downtrend Only":
        out = [r for r in rows if _is_downtrend(r)]
    elif trend_mode == "Above 30 SMA (+ Top 10 Downtrend)":
        up_rows = [r for r in rows if not _is_downtrend(r)]
        down_rows = [r for r in rows if _is_downtrend(r)][:max(0, int(max_downtrend))]
        out = up_rows + down_rows
    else:  # "All Trends"
        out = list(rows)

    for rank_num, r in enumerate(out, 1):
        r["rank"] = rank_num
    return out


_SHARED_CACHE_KEY = "_all_universe_vol_sqz_rows"
_SHARED_DELIV_DATE_KEY = "_all_universe_deliv_date"
_SHARED_DELIV_DATES_KEY = "_all_universe_deliv_dates"
_GLOBAL_UNIVERSE_LOCK = threading.Lock()
_GLOBAL_UNIVERSE_CACHE: dict = {"rows": None, "ts": 0.0, "deliv_date": "", "deliv_dates": [], "scan_sec": 0.0}
_GLOBAL_UNIVERSE_TTL = 900.0  # 15 minutes shared across ALL users on the server
_DELIV_ENRICH_RETRY_TTL = 600.0  # Don't hammer NSE on every filter click if unavailable


def format_delivery_trail(entries: list[dict] | None) -> tuple[str, bool]:
    """
    Format chronological delivery history entries into an arrow trail string
    (e.g. `42.1% → 48.5% → 57.2%`) and return `(trail, is_rising_3d)`.
    """
    if not entries:
        return ("", False)
    vals = [float(e["deliv_pct"]) for e in entries if e.get("deliv_pct") is not None]
    if not vals:
        return ("", False)
    tail = vals[-3:]
    trail = " → ".join(f"{v:.1f}%" for v in tail)
    is_rising_3d = len(tail) >= 3 and tail[0] < tail[1] < tail[2]
    return (trail, is_rising_3d)


def attach_delivery_metrics(rows: list[dict], delivery_bundle: dict | None) -> list[dict]:
    """Attach official NSE latest + 3-day `delivery_trail` to each row dict (non-destructive)."""
    bundle = delivery_bundle or {}
    dmap = bundle.get("data") or {}
    hmap = bundle.get("history") or {}
    ddate = str(bundle.get("date") or "")
    ddates = list(bundle.get("dates") or ([ddate] if ddate else []))
    out: list[dict] = []
    for r in rows:
        sym = str(r.get("symbol", "")).strip().upper()
        info = dmap.get(sym)
        hist = hmap.get(sym) or []
        if not hist and info:
            hist = [{"date": ddate, "deliv_pct": float(info["deliv_pct"]), "deliv_qty": int(info.get("deliv_qty", 0))}]
        trail, rising_3d = format_delivery_trail(hist)
        if info:
            out.append({
                **r,
                "delivery_pct": float(info["deliv_pct"]),
                "delivery_qty": int(info.get("deliv_qty", 0)),
                "delivery_date": ddate,
                "delivery_trail": trail,
                "delivery_rising_3d": rising_3d,
            })
        else:
            out.append({
                **r,
                "delivery_pct": r.get("delivery_pct"),
                "delivery_qty": r.get("delivery_qty"),
                "delivery_date": ddate or r.get("delivery_date", ""),
                "delivery_trail": trail or r.get("delivery_trail", ""),
                "delivery_rising_3d": rising_3d if hist else bool(r.get("delivery_rising_3d", False)),
            })
    return out


def _get_universe_rows(refresh_clicked: bool = False) -> list[dict]:
    """
    Return cached full-universe scan rows shared across all sessions on the server.
    - First load / new user session: instant (<0.1s) when global cache is warm.
    - Clicking Refresh: forces fresh OHLCV + parallel 3-day NSE delivery fetch.
    """
    now = time.time()
    if refresh_clicked:
        try:
            fetch_nse_delivery_history.clear()
        except Exception:
            pass
    else:
        # Serve from fast process-wide cache if fresh (avoids rescanning per user/reload)
        with _GLOBAL_UNIVERSE_LOCK:
            g_rows = _GLOBAL_UNIVERSE_CACHE.get("rows")
            g_ts = float(_GLOBAL_UNIVERSE_CACHE.get("ts") or 0.0)
            if g_rows and (now - g_ts) < _GLOBAL_UNIVERSE_TTL:
                st.session_state[_SHARED_CACHE_KEY] = g_rows
                st.session_state[_SHARED_DELIV_DATE_KEY] = _GLOBAL_UNIVERSE_CACHE.get("deliv_date", "")
                st.session_state[_SHARED_DELIV_DATES_KEY] = list(_GLOBAL_UNIVERSE_CACHE.get("deliv_dates") or [])
                return g_rows

    if refresh_clicked or _SHARED_CACHE_KEY not in st.session_state:
        t0 = time.time()
        with st.spinner("Syncing latest prices & 3-day NSE delivery % for Top-1000/1500 stocks..."):
            base_rows = scan_all_stocks_volume_and_squeeze(force_sync=refresh_clicked)
            try:
                deliv_bundle = fetch_nse_delivery_history(days=3)
            except Exception:
                deliv_bundle = {"date": "", "dates": [], "data": {}, "history": {}}
            enriched = attach_delivery_metrics(base_rows, deliv_bundle)
            d_date = str(deliv_bundle.get("date") or "")
            d_dates = list(deliv_bundle.get("dates") or [])
            elapsed = round(time.time() - t0, 1)

            st.session_state[_SHARED_CACHE_KEY] = enriched
            st.session_state[_SHARED_DELIV_DATE_KEY] = d_date
            st.session_state[_SHARED_DELIV_DATES_KEY] = d_dates
            st.session_state["_vr_last_deliv_try_ts"] = time.time()
            st.session_state["_vr_last_scan_sec"] = elapsed

            with _GLOBAL_UNIVERSE_LOCK:
                _GLOBAL_UNIVERSE_CACHE.update({
                    "rows": enriched,
                    "ts": time.time(),
                    "deliv_date": d_date,
                    "deliv_dates": d_dates,
                    "scan_sec": elapsed,
                })
    else:
        # Auto-enrich cached rows at most once per 10 min (never slow down filter clicks)
        cached = st.session_state.get(_SHARED_CACHE_KEY, [])
        last_try = float(st.session_state.get("_vr_last_deliv_try_ts") or 0.0)
        needs_trend = bool(cached and "trend_label" not in cached[0])
        needs_deliv = bool(cached and not any("→" in str(r.get("delivery_trail") or "") for r in cached[:20]))
        if needs_trend:
            return _get_universe_rows(refresh_clicked=True)
        if needs_deliv and (now - last_try) >= _DELIV_ENRICH_RETRY_TTL:
            st.session_state["_vr_last_deliv_try_ts"] = now
            try:
                deliv_bundle = fetch_nse_delivery_history(days=3)
                if deliv_bundle.get("data"):
                    enriched = attach_delivery_metrics(cached, deliv_bundle)
                    d_date = str(deliv_bundle.get("date") or "")
                    d_dates = list(deliv_bundle.get("dates") or [])
                    st.session_state[_SHARED_CACHE_KEY] = enriched
                    st.session_state[_SHARED_DELIV_DATE_KEY] = d_date
                    st.session_state[_SHARED_DELIV_DATES_KEY] = d_dates
                    with _GLOBAL_UNIVERSE_LOCK:
                        _GLOBAL_UNIVERSE_CACHE.update({
                            "rows": enriched,
                            "deliv_date": d_date,
                            "deliv_dates": d_dates,
                        })
            except Exception:
                pass
    return st.session_state.get(_SHARED_CACHE_KEY, [])


def _render_export_bar(rows: list[dict], file_prefix: str, key_prefix: str) -> None:
    if not rows:
        return
    c1, c2, _ = st.columns([1.6, 2.0, 5.0])
    with c1:
        export_df = pd.DataFrame(rows)
        front_cols = [c for c in ("rank", "symbol", "rank_score", "sector", "cmp", "day_change_pct") if c in export_df.columns]
        other_cols = [c for c in export_df.columns if c not in front_cols]
        export_df = export_df[front_cols + other_cols].rename(columns={"rank": "Rank", "rank_score": "Rank Score"})
        st.download_button(
            "📥 Export CSV",
            export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{file_prefix}.csv",
            mime="text/csv",
            key=f"{key_prefix}_csv",
        )
    with c2:
        tv_txt = ",".join(f"NSE:{r['symbol']}" for r in rows[:200])
        st.download_button(
            "📋 TradingView List (.txt)",
            tv_txt.encode("utf-8"),
            file_name=f"{file_prefix}_tv.txt",
            mime="text/plain",
            key=f"{key_prefix}_tv",
        )


def _render_universe_table(rows: list[dict], mode: str) -> None:
    """
    Unified HTML table renderer for Increasing Volume & Squeeze tabs.
    mode: 'volume' | 'squeeze'
    """
    rows_html: list[str] = []
    for idx, r in enumerate(rows, 1):
        rank_num = int(r.get("rank", idx))
        rank_badge = (
            "🥇 #1" if rank_num == 1 else ("🥈 #2" if rank_num == 2 else ("🥉 #3" if rank_num == 3 else f"#{rank_num}"))
        )
        rank_col = "#fbbf24" if rank_num <= 3 else "#94a3b8"
        r_score = float(r.get("rank_score", 0.0))
        sc_col = "#00e676" if r_score >= 70 else ("#38bdf8" if r_score >= 50 else "#fbbf24")
        sc_bg = "rgba(0,230,118,0.14)" if r_score >= 70 else ("rgba(56,189,248,0.14)" if r_score >= 50 else "rgba(251,191,36,0.12)")

        sym = r["symbol"]
        tv_link = f"https://in.tradingview.com/chart/?symbol=NSE:{sym}"
        consec = r["consec_vol_days"]
        consec_col = "#00e676" if consec >= 4 else ("#38bdf8" if consec >= 3 else "#fbbf24")
        vr20 = r["vol_vs_20"]
        vr_col = "#00e676" if vr20 >= 2.0 else ("#38bdf8" if vr20 >= 1.3 else "#cbd5e1")

        if mode == "volume":
            t_lbl = str(r.get("trend_label") or "—")
            pct30 = r.get("pct_vs_30sma")
            if "Uptrend" in t_lbl:
                t_col = "#00e676"
            elif "Above 30 SMA" in t_lbl:
                t_col = "#fbbf24"
            elif "Downtrend" in t_lbl:
                t_col = "#f87171"
            else:
                t_col = "#64748b"
            pct30_txt = f'<div style="font-size:0.69rem;color:#94a3b8;">{pct30:+.1f}% vs 30SMA</div>' if pct30 is not None else ""
            trend_cell = f'<td style="padding:8px;text-align:center;font-weight:700;color:{t_col};white-space:nowrap;">{t_lbl}{pct30_txt}</td>'

            deliv_val = r.get("delivery_pct")
            if deliv_val is not None:
                d_f = float(deliv_val)
                d_col = "#00e676" if d_f >= 60.0 else ("#38bdf8" if d_f >= 40.0 else "#94a3b8")
                deliv_cell = f'<td style="padding:8px;text-align:center;font-weight:800;color:{d_col};">{d_f:.1f}%</td>'
            else:
                deliv_cell = '<td style="padding:8px;text-align:center;color:#64748b;">—</td>'

            deliv_trail = str(r.get("delivery_trail") or "").strip()
            deliv_rising = bool(r.get("delivery_rising_3d", False))
            if deliv_trail:
                dt_col = "#00e676" if deliv_rising else ("#38bdf8" if (deliv_val is not None and float(deliv_val) >= 50.0) else "#cbd5e1")
                dt_wt = "700" if deliv_rising else "500"
                dt_suffix = " ↑" if deliv_rising else ""
                deliv_trail_cell = f'<td style="padding:8px;font-size:0.74rem;color:{dt_col};font-weight:{dt_wt};white-space:nowrap;">{deliv_trail}{dt_suffix}</td>'
            else:
                deliv_trail_cell = '<td style="padding:8px;text-align:center;color:#64748b;">—</td>'

            mid_cells = (
                f'{trend_cell}'
                f'<td style="padding:8px;text-align:center;font-weight:800;color:{consec_col};">{consec}d ↑</td>'
                f'<td style="padding:8px;text-align:right;color:#e2e8f0;font-weight:600;">{_fmt_vol(r["curr_vol"])}</td>'
                f'<td style="padding:8px;text-align:right;color:#94a3b8;">{_fmt_vol(r["avg_vol_20"])}</td>'
                f'<td style="padding:8px;text-align:center;font-weight:800;color:{vr_col};">{vr20:.2f}x</td>'
                f'<td style="padding:8px;text-align:center;color:#94a3b8;">{r["vol_vs_50"]:.2f}x</td>'
                f'{deliv_cell}'
                f'<td style="padding:8px;font-size:0.74rem;color:#cbd5e1;white-space:nowrap;">{r["vol_trail"]}</td>'
                f'{deliv_trail_cell}'
            )
        else:
            nr7_badge = (
                '<span style="background:rgba(245,158,11,0.22);color:#fbbf24;'
                'padding:1px 5px;border-radius:3px;font-size:0.7rem;font-weight:700;">NR7</span> '
                if r.get("is_nr7") else ""
            )
            sqz_txt = r.get("sqz_state", "🔵 None")
            mid_cells = (
                f'<td style="padding:8px;text-align:center;font-weight:700;">{nr7_badge}{sqz_txt}</td>'
                f'<td style="padding:8px;text-align:center;color:#cbd5e1;">{r.get("range_pct", 0.0):.2f}%</td>'
                f'<td style="padding:8px;text-align:center;font-weight:700;color:{vr_col};">{vr20:.2f}x</td>'
                f'<td style="padding:8px;text-align:center;font-weight:700;color:{consec_col};">{consec}d ↑</td>'
            )

        rows_html.append(
            f'<tr style="border-bottom:1px solid rgba(255,255,255,0.05);">'
            f'<td style="padding:8px;text-align:center;color:{rank_col};font-weight:800;white-space:nowrap;">{rank_badge}</td>'
            f'<td style="padding:8px;text-align:center;">'
            f'<span style="background:{sc_bg};color:{sc_col};border:1px solid {sc_col};'
            f'padding:2px 7px;border-radius:4px;font-weight:800;font-size:0.78rem;">{r_score:.1f}</span></td>'
            f'<td style="padding:8px;"><a href="{tv_link}" target="_blank" '
            f'style="color:#38bdf8;font-weight:800;text-decoration:none;">{sym} ↗</a>'
            f'<div style="font-size:0.7rem;color:#64748b;">{r.get("sector", "Unknown")}</div></td>'
            f'<td style="padding:8px;text-align:right;font-weight:700;color:#f8fafc;">₹{r["cmp"]:,.2f}</td>'
            f'<td style="padding:8px;text-align:center;">{get_day_change_badge_html(r["day_change_pct"])}</td>'
            f'{mid_cells}'
            f'{format_nitin_cells_html(r)}'
            f'</tr>'
        )

    if mode == "volume":
        mid_headers = (
            '<th style="padding:10px 8px;text-align:center;color:#00e676;">Trend / 30 SMA</th>'
            '<th style="padding:10px 8px;text-align:center;color:#00e676;">Consec Days ↑</th>'
            '<th style="padding:10px 8px;text-align:right;">Today Vol</th>'
            '<th style="padding:10px 8px;text-align:right;">20d Avg Vol</th>'
            '<th style="padding:10px 8px;text-align:center;color:#38bdf8;">Vol / 20d Avg</th>'
            '<th style="padding:10px 8px;text-align:center;">Vol / 50d Avg</th>'
            '<th style="padding:10px 8px;text-align:center;color:#fbbf24;">Delivery %</th>'
            '<th style="padding:10px 8px;text-align:left;">Day-by-Day Vol Progression</th>'
            '<th style="padding:10px 8px;text-align:left;color:#fbbf24;">Delivery % (3D)</th>'
        )
    else:
        mid_headers = (
            '<th style="padding:10px 8px;text-align:center;color:#fbbf24;">NR7 / Squeeze</th>'
            '<th style="padding:10px 8px;text-align:center;">Day Range %</th>'
            '<th style="padding:10px 8px;text-align:center;color:#38bdf8;">Vol / 20d Avg</th>'
            '<th style="padding:10px 8px;text-align:center;">Vol Streak</th>'
        )

    st.markdown(
        '<div style="overflow-x:auto;border:1px solid rgba(255,255,255,0.1);border-radius:10px;background:rgba(9,13,22,0.92);">'
        '<table style="width:100%;border-collapse:collapse;font-size:0.83rem;">'
        '<thead><tr style="background:rgba(255,255,255,0.04);border-bottom:1px solid rgba(255,255,255,0.12);'
        'color:#94a3b8;text-transform:uppercase;font-size:0.72rem;">'
        '<th style="padding:10px 8px;text-align:center;color:#fbbf24;">Rank</th>'
        '<th style="padding:10px 8px;text-align:center;color:#00e676;">Score</th>'
        '<th style="padding:10px 8px;text-align:left;">Stock</th>'
        '<th style="padding:10px 8px;text-align:right;">CMP</th>'
        '<th style="padding:10px 8px;text-align:center;">Day Chg %</th>'
        f'{mid_headers}'
        '<th style="padding:10px 8px;text-align:center;color:#00e676;">Pocket Pivot</th>'
        '<th style="padding:10px 8px;text-align:center;color:#fbbf24;">Burst</th>'
        '<th style="padding:10px 8px;text-align:center;color:#c084fc;">Dots 15d</th>'
        '<th style="padding:10px 8px;text-align:center;">ADR% / Sqz</th>'
        '</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        '</table></div>',
        unsafe_allow_html=True,
    )


def _apply_common_filters(
    rows: list[dict],
    search_q: str,
    max_price: float,
    min_burst: int = 0,
    min_vol_ratio: float = 0.0,
) -> list[dict]:
    g_max = float(st.session_state.get("global_max_cmp", 0) or 0)
    eff_max = min(max_price, g_max) if (max_price > 0 and g_max > 0) else (max_price or g_max)
    out = []
    for r in rows:
        if eff_max > 0 and r["cmp"] > eff_max:
            continue
        if min_burst > 0 and int(r.get("burst_power", 0)) < min_burst:
            continue
        if min_vol_ratio > 0 and r["vol_vs_20"] < min_vol_ratio:
            continue
        if search_q and search_q not in r["symbol"] and search_q not in r.get("sector", "").upper():
            continue
        out.append(r)
    return out


# ---------------------------------------------------------------------------
# Tab 1: 📈 Increasing Volume (Consistent Day-by-Day Volume Ramp > Avg Vol)
# ---------------------------------------------------------------------------

def render_increasing_volume() -> None:
    st.markdown("### 📈 Increasing Volume Ramp Scanner (All Stocks)")
    st.markdown(
        "<p style='font-size:0.9rem;color:#94a3b8;margin-top:-6px;'>"
        "Scans all NSE Top-1000/1500 stocks where <b>volume is increasing consistently day-by-day</b> "
        "(<code>Vol[t] &gt; Vol[t-1] &gt; ...</code>) and <b>today's volume beats the 20-day average</b>."
        "</p>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5, c6 = st.columns([1.4, 1.4, 1.8, 1.3, 1.5, 1.2])
    with c1:
        min_consec = st.selectbox("Min Consec Days ↑:", [2, 3, 4, 5], index=1, key="vr_min_consec")
    with c2:
        min_ratio = st.number_input("Min Vol / 20d Avg:", min_value=0.5, max_value=10.0, value=1.2, step=0.2, key="vr_min_ratio")
    with c3:
        price_mode = st.selectbox("Price Filter:", ["All Moves", "Price Up Only (>0%)", "Strong Up (≥ +2%)"], index=1, key="vr_price_mode")
    with c4:
        max_price = st.number_input("Max Price (₹, 0=All):", min_value=0, value=0, step=100, key="vr_max_price")
    with c5:
        sort_by = st.selectbox("Rank / Sort By:", ["🏆 Rank Score ↓", "Delivery % ↓", "Consec Days ↓", "Vol / 20d Avg ↓", "Day Chg % ↓", "Burst ↓"], key="vr_sort")
    with c6:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        refresh = st.button("🔄 Refresh", key="vr_refresh_btn", use_container_width=True)

    f_col1, f_col2, f_col3, f_col4 = st.columns([1.8, 2.0, 1.1, 1.0])
    with f_col1:
        search_q = st.text_input("🔍 Search Symbol / Sector:", "", placeholder="e.g. BEL, PHARMA...", key="vr_search").strip().upper()
    with f_col2:
        trend_mode = st.selectbox(
            "Trend / 30 SMA Filter:",
            [
                "Above 30 SMA (+ Top 10 Downtrend)",
                "Uptrend / Above 30 SMA Only",
                "Uptrend Only",
                "All Trends",
                "Downtrend Only",
            ],
            index=0,
            key="vr_trend_mode",
        )
    with f_col3:
        min_deliv = st.number_input("Min Delivery % (0=All):", min_value=0.0, max_value=100.0, value=0.0, step=5.0, key="vr_min_deliv")
    with f_col4:
        top_n = st.selectbox("Show Rows:", [50, 100, 250, 500], index=1, key="vr_topn")

    all_rows = _get_universe_rows(refresh)
    matched = [
        r for r in _apply_common_filters(all_rows, search_q, float(max_price), min_vol_ratio=float(min_ratio))
        if r["consec_vol_days"] >= int(min_consec)
    ]
    if price_mode == "Price Up Only (>0%)":
        matched = [r for r in matched if r["day_change_pct"] > 0]
    elif price_mode == "Strong Up (≥ +2%)":
        matched = [r for r in matched if r["day_change_pct"] >= 2.0]
    if min_deliv > 0:
        matched = [r for r in matched if r.get("delivery_pct") is not None and float(r["delivery_pct"]) >= float(min_deliv)]

    matched = rank_and_sort_rows(matched, tab_kind="volume", sort_by=sort_by)
    matched = filter_increasing_volume_by_trend(matched, trend_mode=trend_mode, max_downtrend=10)

    deliv_date = str(st.session_state.get(_SHARED_DELIV_DATE_KEY) or "")
    deliv_dates = list(st.session_state.get(_SHARED_DELIV_DATES_KEY) or [])
    has_deliv = sum(1 for r in matched if r.get("delivery_pct") is not None)
    high_deliv = sum(1 for r in matched if r.get("delivery_pct") is not None and float(r["delivery_pct"]) >= 50.0)
    above_30_cnt = sum(1 for r in matched if r.get("above_30sma") or "Uptrend" in str(r.get("trend_label", "")))
    down_cnt = sum(1 for r in matched if "Downtrend" in str(r.get("trend_label", "")))

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Stocks Found", len(matched), f"of {len(all_rows)} scanned")
    k2.metric("Above 30 SMA", above_30_cnt, f"{down_cnt} downtrend")
    k3.metric("Vol ≥ 2x Avg", sum(1 for r in matched if r["vol_vs_20"] >= 2.0))
    k4.metric("Delivery ≥ 50%", high_deliv if has_deliv else "—")
    k5.metric("Pocket Pivots Today", sum(1 for r in matched if r.get("is_pocket_pivot")))

    disp = matched[:top_n]
    if deliv_dates:
        deliv_note = f" | NSE Delivery % (3d): **{' → '.join(deliv_dates)}**"
    elif deliv_date:
        deliv_note = f" | NSE Delivery % date: **{deliv_date}**"
    else:
        deliv_note = " | NSE Delivery % unavailable (network/NSE block)"
    scan_sec = st.session_state.get("_vr_last_scan_sec") or _GLOBAL_UNIVERSE_CACHE.get("scan_sec") or 0
    speed_note = f" | Cache scan: {scan_sec:.1f}s" if scan_sec else ""
    st.caption(
        f"Showing **{len(disp)}** of **{len(matched)}** stocks ({trend_mode}) with ≥ {min_consec} consecutive rising volume days "
        f"and Vol ≥ {min_ratio:.1f}x 20d avg{deliv_note}{speed_note}."
    )
    if not disp:
        st.info("No stocks matched. Try lowering Min Consec Days to 2 or Min Vol / 20d Avg to 1.0.")
        return

    _render_export_bar(disp, "increasing_volume_stocks", "vr")
    _render_universe_table(disp, mode="volume")


# ---------------------------------------------------------------------------
# Tab 2: 🟡 NR7 & Low Squeeze (All Stocks)
# ---------------------------------------------------------------------------

def render_nr_low_sqz() -> None:
    st.markdown("### 🟡 NR7 & Low Squeeze Scanner (All Stocks)")
    st.markdown(
        "<p style='font-size:0.9rem;color:#94a3b8;margin-top:-6px;'>"
        "Every stock across the full NSE Top-1000/1500 universe currently showing an <b>NR7</b> narrow-range candle "
        "and/or <b>🟡 Low Sqz</b> (early Bollinger Band inside Keltner 2.0x compression)."
        "</p>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5, c6 = st.columns([2.0, 1.3, 1.3, 1.5, 1.8, 1.2])
    with c1:
        mode_sel = st.selectbox(
            "Filter Type:",
            ["All (NR7 or Low Sqz)", "NR7 Only", "🟡 Low Sqz Only", "Both (NR7 + Low Sqz)"],
            key="nrl_mode",
        )
    with c2:
        min_ratio = st.number_input("Min Vol / 20d Avg:", min_value=0.0, max_value=10.0, value=0.0, step=0.2, key="nrl_vol")
    with c3:
        max_price = st.number_input("Max Price (₹, 0=All):", min_value=0, value=0, step=100, key="nrl_price")
    with c4:
        top_n = st.selectbox("Show Rows:", [100, 250, 500, 1000], index=1, key="nrl_topn")
    with c5:
        sort_by = st.selectbox("Rank / Sort By:", ["🏆 Rank Score ↓", "NR7 + Low Sqz First", "ADR% ↑ (Tightest)", "Burst ↓", "Vol / 20d Avg ↓", "Day Chg % ↓"], key="nrl_sort")
    with c6:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        refresh = st.button("🔄 Refresh", key="nrl_refresh_btn", use_container_width=True)

    search_q = st.text_input("🔍 Search Symbol / Sector:", "", placeholder="e.g. TRENT, IT...", key="nrl_search").strip().upper()

    all_rows = _get_universe_rows(refresh)
    base = _apply_common_filters(all_rows, search_q, float(max_price), min_vol_ratio=float(min_ratio))

    if mode_sel == "NR7 Only":
        matched = [r for r in base if r.get("is_nr7")]
    elif mode_sel == "🟡 Low Sqz Only":
        matched = [r for r in base if r.get("sqz_state") == "🟡 Low Sqz"]
    elif mode_sel == "Both (NR7 + Low Sqz)":
        matched = [r for r in base if r.get("is_nr7") and r.get("sqz_state") == "🟡 Low Sqz"]
    else:
        matched = [r for r in base if r.get("is_nr7") or r.get("sqz_state") == "🟡 Low Sqz"]

    matched = rank_and_sort_rows(matched, tab_kind="nr_low", sort_by=sort_by)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Matched", len(matched), f"of {len(all_rows)} scanned")
    k2.metric("NR7 Candles", sum(1 for r in matched if r.get("is_nr7")))
    k3.metric("🟡 Low Sqz", sum(1 for r in matched if r.get("sqz_state") == "🟡 Low Sqz"))
    k4.metric("Both NR7 + Low Sqz", sum(1 for r in matched if r.get("is_nr7") and r.get("sqz_state") == "🟡 Low Sqz"))

    disp = matched[:top_n]
    st.caption(f"Showing **{len(disp)}** of **{len(matched)}** stocks.")
    if not disp:
        st.info("No stocks matched current filters.")
        return

    _render_export_bar(disp, "nr7_low_squeeze_all", "nrl")
    _render_universe_table(disp, mode="squeeze")


# ---------------------------------------------------------------------------
# Tab 3: 🔥 High & Mid Squeeze (All Stocks)
# ---------------------------------------------------------------------------

def render_high_mid_sqz() -> None:
    st.markdown("### 🔥 High & Mid Squeeze Scanner (All Stocks)")
    st.markdown(
        "<p style='font-size:0.9rem;color:#94a3b8;margin-top:-6px;'>"
        "Every stock across the full NSE Top-1000/1500 universe currently in tight volatility compression: "
        "<b>🔴 High Sqz</b> (BB inside 1.0x KC) or <b>🟠 Mid Sqz</b> (BB inside 1.5x KC)."
        "</p>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5, c6 = st.columns([2.0, 1.3, 1.3, 1.5, 1.8, 1.2])
    with c1:
        tier_sel = st.selectbox(
            "Squeeze Tier:",
            ["All (High + Mid Sqz)", "🔴 High Sqz Only", "🟠 Mid Sqz Only", "NR7 + High/Mid Sqz"],
            key="hms_tier",
        )
    with c2:
        min_burst = st.number_input("Min Burst Power:", min_value=0, max_value=100, value=0, step=5, key="hms_burst")
    with c3:
        max_price = st.number_input("Max Price (₹, 0=All):", min_value=0, value=0, step=100, key="hms_price")
    with c4:
        top_n = st.selectbox("Show Rows:", [100, 250, 500, 1000], index=1, key="hms_topn")
    with c5:
        sort_by = st.selectbox("Rank / Sort By:", ["🏆 Rank Score ↓", "High Sqz First", "Burst ↓", "ADR% ↑ (Tightest)", "Vol / 20d Avg ↓", "Day Chg % ↓"], key="hms_sort")
    with c6:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        refresh = st.button("🔄 Refresh", key="hms_refresh_btn", use_container_width=True)

    search_q = st.text_input("🔍 Search Symbol / Sector:", "", placeholder="e.g. HAL, CAPITAL GOODS...", key="hms_search").strip().upper()

    all_rows = _get_universe_rows(refresh)
    base = _apply_common_filters(all_rows, search_q, float(max_price), min_burst=int(min_burst))

    if tier_sel == "🔴 High Sqz Only":
        matched = [r for r in base if r.get("sqz_state") == "🔴 High Sqz"]
    elif tier_sel == "🟠 Mid Sqz Only":
        matched = [r for r in base if r.get("sqz_state") == "🟠 Mid Sqz"]
    elif tier_sel == "NR7 + High/Mid Sqz":
        matched = [r for r in base if r.get("is_nr7") and r.get("sqz_state") in ("🔴 High Sqz", "🟠 Mid Sqz")]
    else:
        matched = [r for r in base if r.get("sqz_state") in ("🔴 High Sqz", "🟠 Mid Sqz")]

    matched = rank_and_sort_rows(matched, tab_kind="high_mid", sort_by=sort_by)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total High/Mid Sqz", len(matched), f"of {len(all_rows)} scanned")
    k2.metric("🔴 High Sqz", sum(1 for r in matched if r.get("sqz_state") == "🔴 High Sqz"))
    k3.metric("🟠 Mid Sqz", sum(1 for r in matched if r.get("sqz_state") == "🟠 Mid Sqz"))
    k4.metric("With NR7 + Coil", sum(1 for r in matched if r.get("is_nr7")))

    disp = matched[:top_n]
    st.caption(f"Showing **{len(disp)}** of **{len(matched)}** stocks.")
    if not disp:
        st.info("No stocks matched current filters.")
        return

    _render_export_bar(disp, "high_mid_squeeze_all", "hms")
    _render_universe_table(disp, mode="squeeze")


# ---------------------------------------------------------------------------
# Tab 4: 🟢 Squeeze Fired (All Stocks)
# ---------------------------------------------------------------------------

def render_fired_sqz() -> None:
    st.markdown("### 🟢 Squeeze Fired Scanner (All Stocks)")
    st.markdown(
        "<p style='font-size:0.9rem;color:#94a3b8;margin-top:-6px;'>"
        "Every stock across the full NSE Top-1000/1500 universe where the squeeze has <b>🟢 Fired</b> "
        "(Bollinger Bands expanding outside Keltner Channel 2.0x)."
        "</p>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5, c6 = st.columns([2.2, 1.2, 1.3, 1.4, 1.7, 1.2])
    with c1:
        dir_sel = st.selectbox(
            "Fired Filter:",
            ["All Fired", "Bullish Fired (Day Chg > 0%)", "Bullish + Vol ≥ 1.5x Avg", "NR7 + Fired"],
            index=1,
            key="fsq_dir",
        )
    with c2:
        min_burst = st.number_input("Min Burst:", min_value=0, max_value=100, value=0, step=5, key="fsq_burst")
    with c3:
        max_price = st.number_input("Max Price (₹, 0=All):", min_value=0, value=0, step=100, key="fsq_price")
    with c4:
        top_n = st.selectbox("Show Rows:", [100, 250, 500, 1000], index=1, key="fsq_topn")
    with c5:
        sort_by = st.selectbox("Rank / Sort By:", ["🏆 Rank Score ↓", "Vol / 20d Avg ↓", "Day Chg % ↓", "Burst ↓", "Consec Vol Days ↓"], key="fsq_sort")
    with c6:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        refresh = st.button("🔄 Refresh", key="fsq_refresh_btn", use_container_width=True)

    search_q = st.text_input("🔍 Search Symbol / Sector:", "", placeholder="e.g. RELIANCE, AUTO...", key="fsq_search").strip().upper()

    all_rows = _get_universe_rows(refresh)
    base = _apply_common_filters(all_rows, search_q, float(max_price), min_burst=int(min_burst))
    matched = [r for r in base if r.get("sqz_state") == "🟢 Fired"]

    if dir_sel == "Bullish Fired (Day Chg > 0%)":
        matched = [r for r in matched if r["day_change_pct"] > 0]
    elif dir_sel == "Bullish + Vol ≥ 1.5x Avg":
        matched = [r for r in matched if r["day_change_pct"] > 0 and r["vol_vs_20"] >= 1.5]
    elif dir_sel == "NR7 + Fired":
        matched = [r for r in matched if r.get("is_nr7")]

    matched = rank_and_sort_rows(matched, tab_kind="fired", sort_by=sort_by)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🟢 Fired Stocks", len(matched), f"of {len(all_rows)} scanned")
    k2.metric("Bullish Fired (>0%)", sum(1 for r in matched if r["day_change_pct"] > 0))
    k3.metric("Pocket Pivots", sum(1 for r in matched if r.get("is_pocket_pivot")))
    k4.metric("Vol ≥ 1.5x Avg", sum(1 for r in matched if r["vol_vs_20"] >= 1.5))

    disp = matched[:top_n]
    st.caption(f"Showing **{len(disp)}** of **{len(matched)}** stocks.")
    if not disp:
        st.info("No stocks matched current filters.")
        return

    _render_export_bar(disp, "squeeze_fired_all", "fsq")
    _render_universe_table(disp, mode="squeeze")
