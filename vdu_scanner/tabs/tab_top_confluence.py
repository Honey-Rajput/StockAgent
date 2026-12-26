"""
tab_top_confluence.py
Live 1-2 Month Swing & Positional Confluence Scanner (Top 10 Picks by default).
Aggregates multi-tab technical signals (Atlas Momentum, Manas Arora VCP, 2x Multibagger Base,
Increasing Volume, Squeeze/NR7, plus cached DB MA/VPA/Breakout strategies), calculates
20d-low/50-SMA Stop-Loss risk and +20%/+30% targets, and supports live Screener.in audits.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import streamlit as st

import database
from data_fetcher import fetch_nse_delivery_history, get_top1500_nse_symbols
from local_cache_manager import bulk_get_cached_ohlcv, sync_recent_ohlcv
from scan_snapshot import load_scan_snapshot
from screener_analyzer import evaluate_fundamental_verdict, fetch_screener_data
from tabs.tab_atlas_momentum import compute_atlas_momentum_rows
from tabs.tab_multibagger_base import scan_multibagger_bases
from tabs.tab_swing_finalists import find_top10_swing_finalists
from tabs.tab_volume_squeeze import attach_delivery_metrics, scan_all_stocks_volume_and_squeeze
from utils import get_day_change_badge_html


_CACHE_DATA_KEY = "top_confluence_raw_cache"
_SCREENER_CACHE_KEY = "top_confluence_screener_cache"
_SCREENER_SNAPSHOT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "screener_audit_snapshot.json",
)

# Uniform descriptor table for DB strategy hits: (table_key, getter_name, tab_label, optional_arg)
_DB_TAB_SOURCES: tuple[tuple[str, str, str, str | None], ...] = (
    ("scanned_breakouts", "get_cached_breakouts", "VDU Breakout", None),
    ("scanned_trend_setups", "get_cached_trend_setups", "Minervini", "minervini"),
    ("scanned_trend_setups", "get_cached_trend_setups", "20&50 SMA", "above_ma"),
    ("scanned_trend_setups", "get_cached_trend_setups", "65 SMA", "support_ma"),
    ("scanned_trend_setups", "get_cached_trend_setups", "MA Cross", "crossover_ma"),
    ("scanned_monthly_momentum", "get_cached_monthly_momentum", "Monthly", None),
    ("scanned_weekly_momentum", "get_cached_weekly_momentum", "Weekly", None),
    ("scanned_vcs", "get_cached_vcs", "Dan Zanger", "Daily"),
    ("scanned_zanger", "get_cached_zanger", "Dan Zanger", "Daily"),
    ("scanned_vcp_minervini", "get_cached_vcp_minervini", "VCP+Minervini", None),
    ("scanned_vpa", "get_cached_vpa", "VPA", None),
    ("scanned_vpa_squeeze", "get_cached_vpa_squeeze", "VPA Squeeze", None),
    ("scanned_flat_base", "get_cached_flat_base", "Flat Base Squeeze", None),
    ("scanned_near_30sma", "get_cached_near_30sma", "Near 30 SMA", None),
    ("scanned_ema_support", "get_cached_ema_support", "9/21 EMA Support", None),
    ("scanned_stage_analysis", "get_cached_stage_analysis", "Stage Analysis", None),
    ("scanned_hh_hl", "get_cached_hh_hl", "HH/HL Uptrend", None),
)


# Map each tab label to an independent strategy family to avoid double-counting correlated tabs
_TAB_TO_FAMILY: dict[str, str] = {
    "Minervini": "Trend",
    "20&50 SMA": "Trend",
    "65 SMA": "Trend",
    "MA Cross": "Trend",
    "VPA": "Trend",
    "9/21 EMA Support": "Trend",
    "Near 30 SMA": "Trend",
    "HH/HL Uptrend": "Trend",
    "Stage Analysis": "Trend",
    "1M&3M Atlas": "Trend",
    "Weekly": "Trend",
    "Monthly": "Trend",
    "Manas Arora VCP": "Base",
    "2x Multibagger Base": "Base",
    "VCP+Minervini": "Base",
    "VPA Squeeze": "Base",
    "Flat Base Squeeze": "Base",
    "NR & Low Sqz": "Base",
    "High & Mid Sqz": "Base",
    "VDU Breakout": "Volume",
    "Increasing Volume": "Volume",
    "Sqz Fired": "Volume",
    "Dan Zanger": "Volume",
    "Vol Profile": "Zone",
}

# Mapping from DB table key + optional arg -> snapshot/session_state key for fallback when DB is empty
_SNAPSHOT_FALLBACK_KEYS: dict[tuple[str, str | None], str] = {
    ("scanned_breakouts", None): "scan_results",
    ("scanned_trend_setups", "minervini"): "minervini_results",
    ("scanned_trend_setups", "above_ma"): "above_ma_results",
    ("scanned_trend_setups", "support_ma"): "support_ma_results",
    ("scanned_trend_setups", "crossover_ma"): "crossover_ma_results",
    ("scanned_monthly_momentum", None): "monthly_momentum_results",
    ("scanned_weekly_momentum", None): "weekly_momentum_results",
    ("scanned_vcs", "Daily"): "vcs_results",
    ("scanned_zanger", "Daily"): "zanger_results",
    ("scanned_vcp_minervini", None): "vcp_minervini_results",
    ("scanned_vpa", None): "vpa_results",
    ("scanned_vpa_squeeze", None): "vpa_squeeze_results",
    ("scanned_flat_base", None): "flat_base_results",
    ("scanned_near_30sma", None): "near_30sma_results",
    ("scanned_ema_support", None): "ema_support_results",
    ("scanned_stage_analysis", None): "stage_analysis_results",
    ("scanned_hh_hl", None): "hh_hl_results",
}


def compute_position_plan(
    cmp_val: float,
    sl_val: float,
    capital: float = 100_000.0,
    risk_pct_budget: float = 1.0,
) -> dict:
    """Compute risk-managed share quantity, capital deployed, and max loss at SL."""
    risk_per_share = max(0.0, float(cmp_val) - float(sl_val))
    max_loss_budget = max(0.0, float(capital) * (float(risk_pct_budget) / 100.0))
    if risk_per_share <= 0 or cmp_val <= 0 or capital <= 0:
        return {"qty": 0, "position_val": 0.0, "max_loss": 0.0}
    qty = int(max_loss_budget // risk_per_share)
    # Cap position size to available capital (no implicit leverage)
    max_affordable = int(float(capital) // float(cmp_val))
    qty = max(0, min(qty, max_affordable))
    return {
        "qty": qty,
        "position_val": round(qty * float(cmp_val), 0),
        "max_loss": round(qty * risk_per_share, 0),
    }


def evaluate_conviction_verdict(row: dict, audit: dict | None = None) -> dict:
    """
    Produce a plain-English 6-point traffic-light verdict for a setup:
      🟢 A+ BUY  |  🟡 WATCH  |  🔴 AVOID
    """
    flags: list[str] = []
    passed = 0
    total = 5  # 6th check activates when Screener audit or Delivery % is available

    days_50 = int(row.get("days_above_50ma", 0) or 0)
    rs_nifty = float(row.get("rs_nifty", 0.0) or 0.0)
    if days_50 >= 25 and rs_nifty > 0:
        passed += 1
    else:
        flags.append("Weak trend/RS")

    fam_cnt = int(row.get("family_count", 0) or 0)
    tab_cnt = int(row.get("tab_count", 0) or 0)
    if fam_cnt >= 3 or tab_cnt >= 5:
        passed += 1
    elif tab_cnt < 3:
        flags.append("Low tab agreement")

    risk_pct = float(row.get("risk_pct", 0.0) or 0.0)
    if risk_pct <= 12.0:
        passed += 1
    elif risk_pct > 18.0:
        flags.append(f"Wide SL -{risk_pct:.1f}%")

    day_chg = float(row.get("day_change_pct", 0.0) or 0.0)
    off_1m = float(row.get("off_1m_high", 0.0) or 0.0)
    if day_chg <= 8.0 and off_1m >= -12.0:
        passed += 1
    elif day_chg > 8.0:
        flags.append(f"Extended +{day_chg:.1f}% today")
    else:
        flags.append(f"{off_1m:.1f}% off 1M high")

    avg_tv_cr = float(row.get("avg_tv_cr", 0.0) or 0.0)
    if avg_tv_cr >= 3.0:
        passed += 1
    else:
        flags.append(f"Low liq ₹{avg_tv_cr:.1f}Cr/d")

    deliv_val = row.get("delivery_pct")
    if deliv_val is not None:
        total += 1
        d_f = float(deliv_val)
        if d_f >= 40.0:
            passed += 1
        elif d_f < 20.0:
            flags.append(f"Low deliv {d_f:.1f}% (intraday churn)")

    if isinstance(audit, dict) and audit.get("ok"):
        total += 1
        sc = int(audit.get("score") or 0)
        if sc >= 65:
            passed += 1
        elif sc < 50:
            flags.append(f"Weak audit {sc}/100")

    ratio = passed / total if total else 0.0
    severe_flag = any(
        ("intraday churn" in f) or ("Weak audit" in f) or ("Wide SL" in f and risk_pct > 22.0)
        for f in flags
    )
    if ratio >= 0.78 and not severe_flag:
        label = "🟢 A+ BUY"
    elif severe_flag or ratio < 0.45:
        label = "🔴 AVOID"
    else:
        label = "🟡 WATCH"

    return {
        "verdict": label,
        "checks_passed": passed,
        "checks_total": total,
        "red_flags": flags,
    }


def _collect_db_strategy_hits() -> tuple[dict[str, list[str]], str]:
    """Load latest strategy appearances from DB tables, falling back to session/JSON snapshot."""
    hits: dict[str, list[str]] = defaultdict(list)
    freshest_date = ""
    try:
        all_latest = database.get_all_latest_scan_dates() or {}
        best_d = database.get_best_scan_date() or ""
    except Exception:
        all_latest, best_d = {}, ""

    try:
        snap = load_scan_snapshot() or {}
    except Exception:
        snap = {}
    snap_date = str(snap.get("scan_results_date") or "")

    def _record(rows: list[dict] | None, label: str, stage2_only: bool = False) -> None:
        for r in rows or []:
            if not isinstance(r, dict):
                continue
            # Never credit Stage 1/3/4 (especially Stage 4 downtrend!) as a bullish Stage Analysis hit
            if stage2_only and int(r.get("stage") or 0) != 2:
                continue
            sym = str(r.get("symbol", "")).strip().upper().replace(".NS", "")
            if sym and label not in hits[sym]:
                hits[sym].append(label)

    for tbl_key, getter_name, label, arg in _DB_TAB_SOURCES:
        rows = None
        is_stage_tbl = tbl_key == "scanned_stage_analysis"
        scan_date = all_latest.get(tbl_key) or best_d
        if scan_date:
            getter = getattr(database, getter_name, None)
            if getter is not None:
                try:
                    rows = getter(scan_date, arg) if (arg is not None and getter_name != "get_cached_vcs") else getter(scan_date)
                    if rows and scan_date > freshest_date:
                        freshest_date = scan_date
                except Exception:
                    rows = None

        # Fallback to st.session_state / last_scan_snapshot.json when DB is empty (e.g., Streamlit Cloud)
        if not rows:
            s_key = _SNAPSHOT_FALLBACK_KEYS.get((tbl_key, arg))
            if s_key:
                try:
                    sess_rows = st.session_state.get(s_key)
                except Exception:
                    sess_rows = None
                rows = sess_rows if (isinstance(sess_rows, list) and len(sess_rows) > 0) else snap.get(s_key)
                if rows and snap_date > freshest_date:
                    freshest_date = snap_date

        if rows:
            _record(rows, label, stage2_only=is_stage_tbl)

    # Volume Profile ("Can Buy" zone only)
    vp_rows = None
    vp_date = all_latest.get("scanned_volume_profile") or best_d
    if vp_date:
        try:
            vp_rows = database.get_cached_volume_profile(vp_date) or None
        except Exception:
            vp_rows = None
    if not vp_rows:
        try:
            sess_vp = st.session_state.get("vp_results")
        except Exception:
            sess_vp = None
        vp_rows = sess_vp if (isinstance(sess_vp, list) and len(sess_vp) > 0) else snap.get("vp_results")
    if vp_rows:
        vp_buy = [
            r for r in vp_rows
            if isinstance(r, dict)
            and (
                "Can Buy" in str(r.get("zone", ""))
                or (isinstance(r.get("daily"), dict) and "Can Buy" in str(r["daily"].get("zone", "")))
            )
        ]
        _record(vp_buy, "Vol Profile")

    return dict(hits), freshest_date


def build_confluence_reasoning(row: dict) -> str:
    """Build a concise explanation of why the stock qualified across tabs."""
    parts: list[str] = []
    tab_n = int(row.get("tab_count", 0))
    if tab_n >= 5:
        parts.append(f"Strong {tab_n}-tab breadth")
    else:
        parts.append(f"{tab_n}-tab alignment")

    if row.get("mb_style"):
        parts.append(str(row["mb_style"]))
    elif row.get("sw_verdict"):
        parts.append(str(row["sw_verdict"]))

    sqz_label = row.get("sqz_display", "")
    if sqz_label and sqz_label != "🔵 None":
        parts.append(sqz_label)

    if row.get("is_pocket_pivot"):
        parts.append(f"PP {float(row.get('pp_vol_ratio', 0.0)):.1f}x")
    elif int(row.get("pp_count_20d", 0)) >= 2:
        parts.append(f"{int(row['pp_count_20d'])} PP in 20d")

    if int(row.get("consec_vol_days", 0)) >= 2 and float(row.get("vol_vs_20", 0.0)) >= 1.2:
        parts.append(f"{int(row['consec_vol_days'])}d rising vol ({float(row['vol_vs_20']):.1f}x)")

    risk_pct = float(row.get("risk_pct", 0.0))
    if risk_pct <= 10.0:
        parts.append(f"Tight -{risk_pct:.1f}% SL")
    elif risk_pct > 20.0:
        parts.append(f"Wide -{risk_pct:.1f}% SL (wait pullback)")

    return " · ".join(parts)


def compute_confluence_candidates(
    vol_sqz_rows: dict[str, dict],
    atlas_rows: dict[str, dict],
    swing_rows: dict[str, dict],
    mb_rows: dict[str, dict],
    db_hits: dict[str, list[str]],
    bulk_ohlcv: dict[str, pd.DataFrame],
    *,
    min_price: float = 50.0,
    min_avg_tv_cr: float = 3.0,
    max_off_1m_high: float = 15.0,
    max_risk_pct: float = 30.0,
    min_days_50: int = 25,
    require_positive_rs: bool = True,
    sort_by: str = "🏆 Confluence Score ↓",
) -> list[dict]:
    """
    Score and filter NSE stocks across all technical tabs for 1-2 month swing setups.
    Pure function for unit testing and UI reuse.
    """
    out: list[dict] = []
    max_off_1m_neg = -abs(float(max_off_1m_high))

    for sym, vs in (vol_sqz_rows or {}).items():
        cmp_val = float(vs.get("cmp", 0.0))
        avg_vol_20 = float(vs.get("avg_vol_20", 0.0))
        avg_tv_cr = (cmp_val * avg_vol_20) / 1e7
        if cmp_val < min_price or avg_tv_cr < min_avg_tv_cr:
            continue

        at = (atlas_rows or {}).get(sym, {})
        if not at:
            continue
        off_1m = float(at.get("off_1m_high", -99.0))
        days_50 = int(at.get("days_above_50ma", 0))
        rs_nifty = float(at.get("rs_vs_nifty", 0.0))
        ret_1m = float(at.get("ret_1m", 0.0))
        ret_3m = float(at.get("ret_3m", 0.0))

        if off_1m < max_off_1m_neg or days_50 < min_days_50:
            continue
        if require_positive_rs and rs_nifty <= 0:
            continue

        sw = (swing_rows or {}).get(sym)
        mb = (mb_rows or {}).get(sym)
        tabs = list(dict.fromkeys((db_hits or {}).get(sym, [])))

        if ret_1m >= 5.0 and ret_3m >= 15.0:
            tabs.append("1M&3M Atlas")
        if sw:
            tabs.append("Manas Arora VCP")
        if mb:
            tabs.append("2x Multibagger Base")
        if int(vs.get("consec_vol_days", 0)) >= 2 and float(vs.get("vol_vs_20", 0.0)) >= 1.2:
            tabs.append("Increasing Volume")

        sqz_state = str(vs.get("sqz_state", "🔵 None"))
        is_nr7 = bool(vs.get("is_nr7", False))
        day_chg = float(vs.get("day_change_pct", 0.0))
        if sqz_state in ("🔴 High Sqz", "🟠 Mid Sqz"):
            tabs.append("High & Mid Sqz")
        elif sqz_state == "🟢 Fired" and day_chg > 0:
            tabs.append("Sqz Fired")
        if is_nr7 or sqz_state == "🟡 Low Sqz":
            tabs.append("NR & Low Sqz")

        tabs = list(dict.fromkeys(tabs))
        if len(tabs) < 2:
            continue

        df = (bulk_ohlcv or {}).get(sym)
        if df is not None and len(df) >= 50:
            work = df.sort_values("Date") if "Date" in df.columns else df
            sma50 = float(work["Close"].astype(float).rolling(50).mean().iloc[-1])
            low20 = float(work["Low"].astype(float).iloc[-20:].min())
            sl = round(max(low20 * 0.985, sma50 * 0.97), 2)
        elif df is not None and len(df) >= 20:
            work = df.sort_values("Date") if "Date" in df.columns else df
            low20 = float(work["Low"].astype(float).iloc[-20:].min())
            sl = round(low20 * 0.985, 2)
        else:
            sl = round(cmp_val * 0.92, 2)

        if sl >= cmp_val * 0.97:
            sl = round(cmp_val * 0.92, 2)
        risk_pct = round(((cmp_val - sl) / cmp_val) * 100.0, 1)
        if risk_pct > max_risk_pct:
            continue

        burst_power = int(vs.get("burst_power", 0))
        pp_count = int(vs.get("pp_count_20d", 0))
        is_pp = bool(vs.get("is_pocket_pivot", False))
        families = sorted({_TAB_TO_FAMILY[t] for t in tabs if t in _TAB_TO_FAMILY})
        family_count = len(families)
        deliv_pct = vs.get("delivery_pct")
        deliv_trail = str(vs.get("delivery_trail") or "")
        deliv_rising = bool(vs.get("delivery_rising_3d", False))

        score = 0.0
        # Reward independent strategy families + raw tab breadth
        score += min(28.0, len(tabs) * 4.5)
        score += min(16.0, family_count * 4.0)
        score += 10.0 if sw else 0.0
        score += 10.0 if mb else 0.0
        score += 8.0 if is_pp else min(4.0, pp_count * 1.5)
        score += min(9.0, burst_power * 0.35)
        score += min(8.0, max(0.0, rs_nifty * 0.2))
        score += 6.0 if (days_50 >= 42 and -8.0 <= off_1m <= 0.0) else (3.0 if days_50 >= 30 else 0.0)
        if risk_pct <= 9.0:
            score += 5.0
        elif risk_pct <= 14.0:
            score += 2.5
        # Delivery % adjustment: reward accumulation, penalize heavy intraday churn
        if deliv_pct is not None:
            d_f = float(deliv_pct)
            if d_f >= 50.0:
                score += 6.0
            elif d_f >= 40.0:
                score += 3.0
            elif d_f < 20.0:
                score -= 8.0
        if deliv_rising:
            score += 3.0
        score = max(0.0, min(100.0, score))

        sqz_display = ("NR7+" if is_nr7 else "") + sqz_state
        row = {
            "symbol": sym,
            "sector": vs.get("sector", at.get("sector", "Unknown")),
            "cmp": round(cmp_val, 2),
            "day_change_pct": round(day_chg, 2),
            "ret_1m": round(ret_1m, 2),
            "ret_3m": round(ret_3m, 2),
            "off_1m_high": round(off_1m, 2),
            "rs_nifty": round(rs_nifty, 1),
            "days_above_50ma": days_50,
            "avg_tv_cr": round(avg_tv_cr, 1),
            "vol_vs_20": round(float(vs.get("vol_vs_20", 0.0)), 2),
            "consec_vol_days": int(vs.get("consec_vol_days", 0)),
            "delivery_pct": float(deliv_pct) if deliv_pct is not None else None,
            "delivery_trail": deliv_trail,
            "delivery_rising_3d": deliv_rising,
            "is_pocket_pivot": is_pp,
            "pp_vol_ratio": round(float(vs.get("pp_vol_ratio", 0.0)), 2),
            "pp_count_20d": pp_count,
            "burst_power": burst_power,
            "sqz_state": sqz_state,
            "is_nr7": is_nr7,
            "sqz_display": sqz_display,
            "dot_count": int(vs.get("dot_count", 0)),
            "up_dot_count": int(vs.get("up_dot_count", 0)),
            "down_dot_count": int(vs.get("down_dot_count", 0)),
            "sl": sl,
            "risk_pct": risk_pct,
            "target_20": round(cmp_val * 1.20, 2),
            "target_30": round(cmp_val * 1.30, 2),
            "tab_count": len(tabs),
            "family_count": family_count,
            "families": families,
            "tabs": tabs,
            "tabs_str": ", ".join(tabs),
            "conf_score": round(score, 1),
            "mb_style": mb.get("setup_style", "") if isinstance(mb, dict) else "",
            "sw_verdict": sw.get("verdict", "") if isinstance(sw, dict) else "",
        }
        verdict_info = evaluate_conviction_verdict(row)
        row.update(verdict_info)
        row["reason"] = build_confluence_reasoning(row)
        out.append(row)

    key_map = {
        "🛡️ Tightest Stop-Loss (Risk % ↑)": lambda x: (x["risk_pct"], -x["conf_score"]),
        "📊 Most Tabs Matched ↓": lambda x: (-x["tab_count"], -x["conf_score"], x["risk_pct"]),
        "🔥 Burst Power + RS ↓": lambda x: (-(x["burst_power"] * 2 + x["rs_nifty"]), -x["conf_score"]),
    }
    if sort_by in key_map:
        out.sort(key=key_map[sort_by])
    else:
        out.sort(key=lambda x: (x["conf_score"], x["tab_count"], x["burst_power"]), reverse=True)

    for idx, r in enumerate(out, 1):
        r["rank"] = idx
    return out


def _run_universe_confluence_collection(force_refresh: bool = False) -> dict:
    """Gather all live scanner layers + DB strategy hits and compute raw universe confluence pool."""
    syms = [s.strip().upper().replace(".NS", "") for s in get_top1500_nse_symbols() if s.strip()]
    bulk = bulk_get_cached_ohlcv(syms, "1d")
    bulk = sync_recent_ohlcv(syms, bulk, period="10d", force=force_refresh, persist_db=False)

    atlas_list = compute_atlas_momentum_rows(min_1m=-999.0, min_3m=-999.0)
    atlas_rows = {r["symbol"]: r for r in atlas_list if isinstance(r, dict) and "symbol" in r}

    swing_list = find_top10_swing_finalists(
        min_run_pct=30.0,
        max_dd_1m_pct=18.0,
        require_gap_up=False,
        max_price=0.0,
        max_results=80,
    )
    swing_rows = {r["symbol"]: r for r in swing_list if isinstance(r, dict) and "symbol" in r}

    mb_list = scan_multibagger_bases(
        max_box_range_pct=22.0,
        min_box_days=15,
        max_price=0.0,
        max_results=80,
    )
    mb_rows = {r["symbol"]: r for r in mb_list if isinstance(r, dict) and "symbol" in r}

    vol_sqz_list = scan_all_stocks_volume_and_squeeze(symbols=syms, sync_live=False)
    try:
        deliv_bundle = fetch_nse_delivery_history(days=3)
    except Exception:
        deliv_bundle = {"date": "", "dates": [], "data": {}, "history": {}}
    vol_sqz_list = attach_delivery_metrics(vol_sqz_list, deliv_bundle)
    vol_sqz_rows = {r["symbol"]: r for r in vol_sqz_list if isinstance(r, dict) and "symbol" in r}

    db_hits, db_date = _collect_db_strategy_hits()

    return {
        "vol_sqz_rows": vol_sqz_rows,
        "atlas_rows": atlas_rows,
        "swing_rows": swing_rows,
        "mb_rows": mb_rows,
        "db_hits": db_hits,
        "db_date": db_date,
        "deliv_date": str(deliv_bundle.get("date") or ""),
        "bulk_ohlcv": bulk,
        "universe_count": len(vol_sqz_rows),
    }


def audit_symbol_screener(symbol: str) -> dict:
    """Fetch Screener.in fundamentals and summarize key ratios for one symbol."""
    data = fetch_screener_data(symbol)
    if not data.get("ok"):
        return {"ok": False, "error": data.get("error", "Screener fetch failed")}
    ev = evaluate_fundamental_verdict(data)
    return {
        "ok": True,
        "score": ev.get("score"),
        "verdict": ev.get("verdict"),
        "pe": data.get("pe"),
        "de": data.get("debt_to_equity"),
        "roce": data.get("roce"),
        "sales_3y": data.get("sales_growth_3y"),
        "pat_3y": data.get("profit_growth_3y"),
    }


def load_screener_audit_cache(path: str | None = None) -> dict[str, dict]:
    """Load persisted Screener.in audit dictionary if present."""
    target = path or _SCREENER_SNAPSHOT_PATH
    if not os.path.exists(target):
        return {}
    try:
        with open(target, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_screener_audit_cache(cache: dict[str, dict], path: str | None = None) -> bool:
    """Persist valid Screener.in audit entries so cold boots immediately show audit scores."""
    target = path or _SCREENER_SNAPSHOT_PATH
    clean = {k: v for k, v in (cache or {}).items() if isinstance(v, dict) and v.get("ok")}
    if not clean:
        return False
    try:
        with open(target, "w", encoding="utf-8") as fh:
            json.dump(clean, fh, ensure_ascii=False)
        return True
    except Exception:
        return False


def get_shared_screener_cache() -> dict[str, dict]:
    """Return session Screener cache pre-hydrated with saved snapshot entries."""
    if _SCREENER_CACHE_KEY not in st.session_state:
        st.session_state[_SCREENER_CACHE_KEY] = load_screener_audit_cache()
    elif not st.session_state[_SCREENER_CACHE_KEY]:
        st.session_state[_SCREENER_CACHE_KEY].update(load_screener_audit_cache())
    return st.session_state[_SCREENER_CACHE_KEY]


def _audit_symbols_batch(
    symbols: list[str],
    cache: dict[str, dict],
    *,
    force_refresh: bool = False,
    persist: bool = True,
) -> dict[str, dict]:
    pending = symbols if force_refresh else [s for s in symbols if s not in cache or not cache[s].get("ok")]
    if not pending:
        return cache
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = {pool.submit(audit_symbol_screener, sym): sym for sym in pending}
        for fut in as_completed(futs):
            sym = futs[fut]
            try:
                cache[sym] = fut.result()
            except Exception as exc:
                cache[sym] = {"ok": False, "error": str(exc)}
    if persist:
        save_screener_audit_cache(cache)
    return cache


def _format_screener_cell(audit: dict | None) -> str:
    if not audit:
        return '<span style="color:#64748b;font-size:0.74rem;">Click Audit ↑</span>'
    if not audit.get("ok"):
        return '<span style="color:#f87171;font-size:0.74rem;">N/A</span>'
    sc = int(audit.get("score") or 0)
    col = "#00e676" if sc >= 72 else ("#fbbf24" if sc >= 58 else "#f87171")
    verdict = str(audit.get("verdict", ""))
    pe = f"P/E {audit['pe']:.1f}" if audit.get("pe") is not None else "P/E -"
    roce = f"ROCE {audit['roce']:.1f}%" if audit.get("roce") is not None else "ROCE -"
    de = f"D/E {audit['de']:.2f}" if audit.get("de") is not None else "D/E -"
    return (
        f'<div style="font-weight:800;color:{col};font-size:0.8rem;">{sc}/100</div>'
        f'<div style="font-size:0.68rem;color:#cbd5e1;">{verdict}</div>'
        f'<div style="font-size:0.68rem;color:#94a3b8;">{pe} · {roce} · {de}</div>'
    )


def _render_confluence_table(
    rows: list[dict],
    screener_cache: dict[str, dict],
    *,
    score_key: str = "conf_score",
    score_label: str = "Score",
    capital: float = 100_000.0,
    risk_pct_budget: float = 1.0,
) -> None:
    rows_html: list[str] = []
    for r in rows:
        sym = r["symbol"]
        audit = screener_cache.get(sym)
        v_info = evaluate_conviction_verdict(r, audit=audit)
        v_lbl = v_info["verdict"]
        v_col = "#00e676" if "A+" in v_lbl else ("#fbbf24" if "WATCH" in v_lbl else "#f87171")
        v_bg = "rgba(0,230,118,0.14)" if "A+" in v_lbl else ("rgba(251,191,36,0.14)" if "WATCH" in v_lbl else "rgba(248,113,113,0.14)")
        flags_html = (
            f'<div style="font-size:0.65rem;color:#fca5a5;margin-top:2px;">⚠ {" · ".join(v_info["red_flags"])}</div>'
            if v_info["red_flags"] else ""
        )
        plan = compute_position_plan(r["cmp"], r["sl"], capital=capital, risk_pct_budget=risk_pct_budget)
        plan_html = (
            f'<div style="color:#e2e8f0;font-weight:700;">{plan["qty"]} qty</div>'
            f'<div style="font-size:0.66rem;color:#94a3b8;">₹{plan["position_val"]:,.0f} · max -₹{plan["max_loss"]:,.0f}</div>'
            if plan["qty"] > 0 else '<span style="color:#64748b;font-size:0.7rem;">—</span>'
        )
        d_pct = r.get("delivery_pct")
        d_trail = str(r.get("delivery_trail") or "")
        if d_pct is not None:
            d_col = "#00e676" if float(d_pct) >= 50 else ("#38bdf8" if float(d_pct) >= 40 else ("#f87171" if float(d_pct) < 20 else "#cbd5e1"))
            deliv_html = (
                f'<div style="font-weight:800;color:{d_col};">{float(d_pct):.1f}%</div>'
                + (f'<div style="font-size:0.64rem;color:#94a3b8;white-space:nowrap;">{d_trail}</div>' if d_trail else "")
            )
        else:
            deliv_html = '<span style="color:#64748b;">—</span>'

        rank_num = int(r["rank"])
        rank_badge = "🥇 #1" if rank_num == 1 else ("🥈 #2" if rank_num == 2 else ("🥉 #3" if rank_num == 3 else f"#{rank_num}"))
        rank_col = "#fbbf24" if rank_num <= 3 else "#94a3b8"

        sc = float(r.get(score_key, r["conf_score"]))
        sc_col = "#00e676" if sc >= 70 else ("#38bdf8" if sc >= 55 else "#fbbf24")
        sc_bg = "rgba(0,230,118,0.14)" if sc >= 70 else ("rgba(56,189,248,0.14)" if sc >= 55 else "rgba(251,191,36,0.12)")

        risk_pct = float(r["risk_pct"])
        sl_col = "#00e676" if risk_pct <= 12.0 else ("#fbbf24" if risk_pct <= 20.0 else "#f87171")
        rs_col = "#00e676" if r["rs_nifty"] >= 20.0 else ("#38bdf8" if r["rs_nifty"] > 0 else "#94a3b8")

        pp_txt = (
            f'<span style="color:#00e676;font-weight:700;">PP {r["pp_vol_ratio"]:.1f}x</span>'
            if r["is_pocket_pivot"]
            else f'<span style="color:#94a3b8;">{r["pp_count_20d"]} PP/20d</span>'
        )
        tab_badges = " ".join(
            f'<span style="display:inline-block;background:rgba(56,189,248,0.12);border:1px solid rgba(56,189,248,0.28);'
            f'color:#bae6fd;padding:1px 5px;border-radius:3px;font-size:0.66rem;margin:1px;">{t}</span>'
            for t in r["tabs"]
        )
        fam_cnt = int(r.get("family_count", 0))
        tv_link = f"https://in.tradingview.com/chart/?symbol=NSE:{sym}"

        rows_html.append(
            f'<tr style="border-bottom:1px solid rgba(255,255,255,0.06);vertical-align:top;">'
            f'<td style="padding:8px 6px;text-align:center;color:{rank_col};font-weight:800;white-space:nowrap;">{rank_badge}</td>'
            f'<td style="padding:8px 6px;text-align:center;white-space:nowrap;">'
            f'<span style="background:{v_bg};color:{v_col};border:1px solid {v_col};padding:2px 6px;border-radius:4px;font-weight:800;font-size:0.72rem;">{v_lbl}</span>'
            f'<div style="font-size:0.66rem;color:#94a3b8;margin-top:3px;">{v_info["checks_passed"]}/{v_info["checks_total"]} checks</div></td>'
            f'<td style="padding:8px 6px;text-align:center;">'
            f'<span style="background:{sc_bg};color:{sc_col};border:1px solid {sc_col};padding:2px 7px;border-radius:4px;font-weight:800;">{sc:.1f}</span>'
            f'<div style="font-size:0.66rem;color:#94a3b8;margin-top:3px;">{r["tab_count"]} tabs · {fam_cnt}/4 fam</div></td>'
            f'<td style="padding:8px 6px;min-width:115px;">'
            f'<a href="{tv_link}" target="_blank" style="color:#38bdf8;font-weight:800;text-decoration:none;">{sym} ↗</a>'
            f'<div style="font-size:0.69rem;color:#64748b;">{r["sector"]} · ₹{r["avg_tv_cr"]:.1f}Cr/d</div></td>'
            f'<td style="padding:8px 6px;text-align:right;white-space:nowrap;">'
            f'<div style="font-weight:700;color:#f8fafc;">₹{r["cmp"]:,.2f}</div>'
            f'<div style="margin-top:2px;">{get_day_change_badge_html(r["day_change_pct"])}</div></td>'
            f'<td style="padding:8px 6px;text-align:right;white-space:nowrap;">'
            f'<div style="color:#e2e8f0;font-weight:600;">₹{r["sl"]:,.2f}</div>'
            f'<div style="color:{sl_col};font-weight:800;font-size:0.76rem;">-{risk_pct:.1f}% risk</div></td>'
            f'<td style="padding:8px 6px;text-align:center;white-space:nowrap;">{plan_html}</td>'
            f'<td style="padding:8px 6px;text-align:right;white-space:nowrap;font-size:0.78rem;">'
            f'<div style="color:#38bdf8;font-weight:700;">+20%: ₹{r["target_20"]:,.2f}</div>'
            f'<div style="color:#00e676;font-weight:700;">+30%: ₹{r["target_30"]:,.2f}</div></td>'
            f'<td style="padding:8px 6px;text-align:center;white-space:nowrap;font-size:0.74rem;">{deliv_html}</td>'
            f'<td style="padding:8px 6px;text-align:center;white-space:nowrap;font-size:0.75rem;">'
            f'<div style="color:#e2e8f0;">1M {r["ret_1m"]:+.1f}% · 3M {r["ret_3m"]:+.1f}%</div>'
            f'<div style="color:{rs_col};font-weight:700;">RS {r["rs_nifty"]:+.1f}% · Off1M {r["off_1m_high"]:+.1f}%</div></td>'
            f'<td style="padding:8px 6px;text-align:center;white-space:nowrap;font-size:0.74rem;">'
            f'<div style="font-weight:700;color:#f8fafc;">{r["sqz_display"]}</div>'
            f'<div>{pp_txt} · <span style="color:#fbbf24;">Burst {r["burst_power"]}</span></div></td>'
            f'<td style="padding:8px 6px;min-width:170px;max-width:230px;">{tab_badges}</td>'
            f'<td style="padding:8px 6px;min-width:140px;">{_format_screener_cell(audit)}</td>'
            f'<td style="padding:8px 6px;min-width:190px;max-width:260px;font-size:0.72rem;color:#cbd5e1;line-height:1.35;">{r["reason"]}{flags_html}</td>'
            f'</tr>'
        )

    st.markdown(
        '<div style="overflow-x:auto;border:1px solid rgba(255,255,255,0.08);border-radius:8px;background:#0e131b;">'
        '<table style="width:100%;border-collapse:collapse;font-size:0.82rem;">'
        '<thead><tr style="background:rgba(255,255,255,0.04);border-bottom:1px solid rgba(255,255,255,0.12);color:#94a3b8;font-size:0.74rem;text-transform:uppercase;">'
        '<th style="padding:10px 6px;">Rank</th>'
        '<th style="padding:10px 6px;">Verdict</th>'
        f'<th style="padding:10px 6px;">{score_label}</th>'
        '<th style="padding:10px 6px;text-align:left;">Stock</th>'
        '<th style="padding:10px 6px;text-align:right;">CMP / Day</th>'
        '<th style="padding:10px 6px;text-align:right;">SL / Risk</th>'
        '<th style="padding:10px 6px;">Size Plan</th>'
        '<th style="padding:10px 6px;text-align:right;">+20% / +30%</th>'
        '<th style="padding:10px 6px;">Deliv % (3D)</th>'
        '<th style="padding:10px 6px;">1M / 3M / RS</th>'
        '<th style="padding:10px 6px;">Sqz / PP / Burst</th>'
        '<th style="padding:10px 6px;text-align:left;">Tabs Matched</th>'
        '<th style="padding:10px 6px;text-align:left;">Screener Audit</th>'
        '<th style="padding:10px 6px;text-align:left;">Why Selected / Flags</th>'
        '</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></div>',
        unsafe_allow_html=True,
    )


def build_confluence_export_df(rows: list[dict], screener_cache: dict[str, dict]) -> pd.DataFrame:
    """Build export DataFrame with technical, SL/target, and audited Screener columns."""
    export_rows = []
    for r in rows or []:
        au = (screener_cache or {}).get(r["symbol"], {})
        au_ok = bool(au.get("ok"))
        export_rows.append({
            "Rank": r.get("rank"),
            "Verdict": r.get("verdict"),
            "Checks": f"{r.get('checks_passed', 0)}/{r.get('checks_total', 5)}",
            "Blended Score": r.get("blended_score"),
            "Tech Score": r.get("conf_score"),
            "Symbol": r.get("symbol"),
            "Sector": r.get("sector"),
            "CMP": r.get("cmp"),
            "Day Chg %": r.get("day_change_pct"),
            "Stop Loss": r.get("sl"),
            "Risk %": r.get("risk_pct"),
            "Target +20%": r.get("target_20"),
            "Target +30%": r.get("target_30"),
            "Delivery %": r.get("delivery_pct"),
            "Delivery (3D)": r.get("delivery_trail"),
            "1M %": r.get("ret_1m"),
            "3M %": r.get("ret_3m"),
            "Off 1M High %": r.get("off_1m_high"),
            "RS vs Nifty %": r.get("rs_nifty"),
            "Squeeze": r.get("sqz_display"),
            "Burst Power": r.get("burst_power"),
            "Families": f"{r.get('family_count', 0)}/4",
            "Tabs Count": r.get("tab_count"),
            "Tabs Matched": r.get("tabs_str"),
            "Screener Score": au.get("score") if au_ok else r.get("fund_score"),
            "Screener Verdict": au.get("verdict") if au_ok else None,
            "P/E": au.get("pe") if au_ok else r.get("pe"),
            "ROCE %": au.get("roce") if au_ok else r.get("roce"),
            "D/E": au.get("de") if au_ok else r.get("de"),
            "Why Selected": r.get("reason"),
            "Red Flags": " | ".join(r.get("red_flags") or []),
        })
    df_out = pd.DataFrame(export_rows)
    if "Blended Score" in df_out.columns and df_out["Blended Score"].isna().all():
        df_out = df_out.drop(columns=["Blended Score"])
    return df_out


def _render_confluence_export_bar(
    all_rows: list[dict],
    disp_rows: list[dict],
    screener_cache: dict[str, dict],
    file_prefix: str,
    key_prefix: str,
) -> None:
    """Render export controls for both the full Qualified Pool and visible Top N picks."""
    e1, e2, e3, _ = st.columns([2.2, 1.8, 2.2, 2.4])
    with e1:
        st.download_button(
            f"📥 Export All Qualified CSV ({len(all_rows)})",
            build_confluence_export_df(all_rows, screener_cache).to_csv(index=False).encode("utf-8"),
            file_name=f"{file_prefix}_all_{len(all_rows)}.csv",
            mime="text/csv",
            key=f"{key_prefix}_csv_all",
        )
    with e2:
        st.download_button(
            f"📥 Export Top {len(disp_rows)} CSV",
            build_confluence_export_df(disp_rows, screener_cache).to_csv(index=False).encode("utf-8"),
            file_name=f"{file_prefix}_top_{len(disp_rows)}.csv",
            mime="text/csv",
            key=f"{key_prefix}_csv",
        )
    with e3:
        st.download_button(
            f"📋 TradingView List ({len(all_rows)} .txt)",
            ",".join(f"NSE:{r['symbol']}" for r in all_rows).encode("utf-8"),
            file_name=f"{file_prefix}_all_tv.txt",
            mime="text/plain",
            key=f"{key_prefix}_tv_export",
        )


def render() -> None:
    st.markdown("### 🎯 Top 10 Multi-Tab Confluence Picks (1–2 Month Swing)")
    st.markdown(
        "<p style='font-size:0.9rem;color:#94a3b8;margin-top:-6px;'>"
        "Combines <b>Trend Leadership</b> (1M&3M Atlas, VPA, SMA/EMA support), <b>Tight Base Coils</b> "
        "(Manas VCP, 2x Multibagger Base, NR7/Squeeze), and <b>Volume Ignition</b> (Increasing Volume, Sqz Fired, Pocket Pivots) "
        "with Stop-Loss geometry and optional live <b>Screener.in</b> audits. <i>Not financial advice; +20%/+30% levels are upside targets, not guarantees.</i>"
        "</p>",
        unsafe_allow_html=True,
    )

    with st.expander("ℹ️ Why These Tabs Are Combined (4-Pillar Confluence Logic)", expanded=False):
        st.markdown(
            """
            1. **Sustained Uptrend (`1M&3M Atlas`, `VPA`, `20&50 SMA`, `65 SMA`, `9/21 EMA Support`, `Near 30 SMA`):** Filters for stocks outperforming Nifty (`RS > 0`), trading above the 50 DMA (`≥ 25/50d`), and still within `Max Off 1M High %` of recent highs.
            2. **Volatility Contraction (`Manas Arora VCP`, `2x Multibagger Base`, `NR & Low Sqz`, `High & Mid Sqz`):** Finds tight High-Tight Flags, Launchpad bases, and NR7/Keltner squeezes that keep stop-losses compact.
            3. **Volume & Squeeze Ignition (`Sqz Fired`, `Increasing Volume`, `VDU Breakout`, Pocket Pivots, Burst Power):** Confirms active buying pressure releasing the base.
            4. **Fundamental Audit (`Screener.in`):** Audits `Fund Score`, `P/E`, `ROCE`, and `D/E` on demand so high-risk/weak-fundamental outliers are easy to spot.
            """
        )

    c1, c2, c3, c4, c5, c6 = st.columns([1.1, 1.3, 1.3, 1.3, 1.9, 1.3])
    with c1:
        top_n = st.selectbox("Top N:", [10, 15, 20, 30, 50], index=0, key="tc_topn")
    with c2:
        max_off_1m = st.slider("Max Off 1M High %:", min_value=2, max_value=35, value=15, step=1, key="tc_off1m")
    with c3:
        max_risk_pct = st.slider("Max SL Risk %:", min_value=5, max_value=40, value=22, step=1, key="tc_risk")
    with c4:
        min_tv_cr = st.selectbox("Min Turnover (Cr/d):", [1.0, 3.0, 5.0, 10.0, 25.0], index=1, key="tc_min_tv")
    with c5:
        sort_by = st.selectbox(
            "Sort / Rank By:",
            [
                "🏆 Confluence Score ↓",
                "🛡️ Tightest Stop-Loss (Risk % ↑)",
                "📊 Most Tabs Matched ↓",
                "🔥 Burst Power + RS ↓",
                "🟢 Screener Fund Score ↓",
            ],
            key="tc_sort",
        )
    with c6:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        refresh = st.button("🔄 Refresh Prices", key="tc_refresh", use_container_width=True)

    f1, f2, f3, f4 = st.columns([2.0, 1.4, 1.4, 1.8])
    with f1:
        search_q = st.text_input("🔍 Filter Symbol / Sector / Tab:", "", placeholder="e.g. ADANI, VCP, Sqz Fired...", key="tc_search").strip().upper()
    with f2:
        verdict_filter = st.selectbox(
            "Verdict Filter:",
            ["All Ranked", "🟢 A+ BUY Only", "🟢 A+ & 🟡 WATCH"],
            index=0,
            key="tc_verdict_filter",
        )
    with f3:
        sqz_only = st.checkbox("Only Coiled / Fired (NR7/Sqz)", value=False, key="tc_sqz_only")
    with f4:
        st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
        run_audit = st.button("🔍 Audit Displayed Picks on Screener.in", key="tc_audit_btn", use_container_width=True)

    p1, p2, _ = st.columns([1.4, 1.4, 3.8])
    with p1:
        capital_val = float(st.number_input("💼 Capital (₹):", min_value=10000, value=100000, step=10000, key="tc_capital"))
    with p2:
        risk_budget_val = float(st.number_input("🎯 Risk / Trade (%):", min_value=0.25, max_value=5.0, value=1.0, step=0.25, key="tc_risk_budget"))

    if refresh or _CACHE_DATA_KEY not in st.session_state:
        with st.spinner("Syncing latest prices & aggregating all tabs..."):
            st.session_state[_CACHE_DATA_KEY] = _run_universe_confluence_collection(force_refresh=refresh)

    bundle = st.session_state.get(_CACHE_DATA_KEY, {})
    if not bundle:
        st.warning("No OHLCV universe data available yet.")
        return

    ranked = compute_confluence_candidates(
        vol_sqz_rows=bundle.get("vol_sqz_rows", {}),
        atlas_rows=bundle.get("atlas_rows", {}),
        swing_rows=bundle.get("swing_rows", {}),
        mb_rows=bundle.get("mb_rows", {}),
        db_hits=bundle.get("db_hits", {}),
        bulk_ohlcv=bundle.get("bulk_ohlcv", {}),
        min_price=50.0,
        min_avg_tv_cr=float(min_tv_cr),
        max_off_1m_high=float(max_off_1m),
        max_risk_pct=float(max_risk_pct),
        sort_by=sort_by,
    )

    if sqz_only:
        ranked = [r for r in ranked if r.get("is_nr7") or r.get("sqz_state") != "🔵 None"]

    if search_q:
        ranked = [
            r for r in ranked
            if search_q in r["symbol"]
            or search_q in str(r.get("sector", "")).upper()
            or search_q in str(r.get("tabs_str", "")).upper()
        ]

    screener_cache: dict[str, dict] = get_shared_screener_cache()
    for r in ranked:
        r.update(evaluate_conviction_verdict(r, audit=screener_cache.get(r["symbol"])))

    if verdict_filter == "🟢 A+ BUY Only":
        ranked = [r for r in ranked if "A+" in str(r.get("verdict", ""))]
    elif verdict_filter == "🟢 A+ & 🟡 WATCH":
        ranked = [r for r in ranked if "AVOID" not in str(r.get("verdict", ""))]

    if sort_by == "🟢 Screener Fund Score ↓":
        ranked.sort(
            key=lambda r: (
                int((screener_cache.get(r["symbol"]) or {}).get("score") or -1),
                r["conf_score"],
            ),
            reverse=True,
        )

    for idx, r in enumerate(ranked, 1):
        r["rank"] = idx

    disp = ranked[: int(top_n)]

    if run_audit and disp:
        with st.spinner(f"Auditing top {len(disp)} picks live on Screener.in..."):
            _audit_symbols_batch([r["symbol"] for r in disp], screener_cache)

    med_risk = round(float(pd.Series([r["risk_pct"] for r in disp]).median()), 1) if disp else 0.0
    audited_cnt = sum(1 for r in disp if (screener_cache.get(r["symbol"]) or {}).get("ok"))
    a_plus_cnt = sum(1 for r in ranked if "A+" in str(r.get("verdict", "")))

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Qualified Pool", len(ranked), f"of {bundle.get('universe_count', 0)} scanned")
    k2.metric("🟢 A+ BUY Setups", a_plus_cnt, "ready to inspect")
    k3.metric("Showing Picks", len(disp), f"Top {top_n}")
    k4.metric("Median SL Risk", f"-{med_risk:.1f}%", f"Cap ≤ -{max_risk_pct}%")
    k5.metric("Screener Audited", f"{audited_cnt}/{len(disp)}", f"Cache: {bundle.get('db_date') or 'N/A'}")

    if not disp:
        st.info("No stocks matched current filters. Try switching Verdict Filter to 'All Ranked' or raising Max SL Risk %.")
        return

    # Export bar
    _render_confluence_export_bar(ranked, disp, screener_cache, "top_confluence", "tc")

    _render_confluence_table(disp, screener_cache, capital=capital_val, risk_pct_budget=risk_budget_val)
