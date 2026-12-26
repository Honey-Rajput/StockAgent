"""
update_github_cache.py
Automated EOD updater for GitHub-backed scanner storage (zero Neon dependency):
  1. Loads existing rolling 2Y OHLCV snapshot (or local DB) and fetches ONLY 10d delta via yfinance
     (downloading 2y only for newly added / uncached symbols).
  2. Trims history to a rolling 520-bar (~2-year) window and writes `ohlcv_1d_snapshot.csv.gz`.
  3. Runs multi-process strategy scanning (`loky`) and updates `last_scan_snapshot.json`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import joblib
import pandas as pd
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_fetcher import _flatten_yf_dataframe, get_top1500_nse_symbols
from github_cache import (
    LOCAL_OHLCV_SNAPSHOT_PATH,
    export_ohlcv_snapshot_gz,
    load_ohlcv_snapshot_from_github,
)
from local_cache_manager import _merge_recent_bars, bulk_get_cached_ohlcv, sync_recent_ohlcv
from scan_orchestrator import process_single_symbol
from scan_snapshot import save_scan_snapshot


def _bootstrap_missing_history(missing_syms: list[str], bulk: dict[str, pd.DataFrame]) -> None:
    """Download 2-year history in 120-ticker chunks only for symbols missing >=50 cached bars."""
    if not missing_syms:
        return
    for i in range(0, len(missing_syms), 120):
        chunk = missing_syms[i:i + 120]
        tickers = [f"{s}.NS" for s in chunk]
        try:
            raw = yf.download(tickers, period="2y", interval="1d", progress=False, threads=True, timeout=25)
            if raw is None or raw.empty:
                continue
            for sym in chunk:
                df_sym = _flatten_yf_dataframe(raw, symbol_ns=f"{sym}.NS")
                if df_sym is not None and len(df_sym) >= 30:
                    bulk[sym] = df_sym
        except Exception as exc:
            print(f"Bootstrap chunk {i // 120 + 1} error: {exc}")


def run_update(
    ohlcv_out: str = LOCAL_OHLCV_SNAPSHOT_PATH,
    max_bars: int = 520,
    skip_sync: bool = False,
    ohlcv_only: bool = False,
) -> dict:
    t0 = time.time()
    syms = [s.strip().upper().replace(".NS", "") for s in get_top1500_nse_symbols() if s.strip()]
    blacklisted = {"GANGAFO-RE", "AMIRCHAND", "TATAMOTORS", "ZOMATO", "GMRINFRA", "ASHIKA", "DRAGARWQ", "ELCIDIN"}
    syms = [s for s in syms if s not in blacklisted]

    # 1. Hydrate base OHLCV from GitHub snapshot first, then local DB if available
    bulk = load_ohlcv_snapshot_from_github(symbols=syms, local_path=ohlcv_out)
    if len(bulk) < 100:
        db_bulk = bulk_get_cached_ohlcv(syms, "1d")
        for k, v in db_bulk.items():
            bulk[k] = _merge_recent_bars(bulk.get(k), v) if k in bulk else v

    print(f"[{time.time() - t0:.1f}s] Loaded base OHLCV for {len(bulk)} symbols", flush=True)

    # 2. Fetch 2y only for uncached symbols, and 10d delta for everyone else
    if not skip_sync:
        missing_full = [s for s in syms if s not in bulk or len(bulk[s]) < 50]
        if missing_full:
            print(f"[{time.time() - t0:.1f}s] Bootstrapping 2y history for {len(missing_full)} missing symbols...", flush=True)
            _bootstrap_missing_history(missing_full, bulk)

        bulk = sync_recent_ohlcv(syms, bulk, period="10d", force=True, persist_db=False)
        print(f"[{time.time() - t0:.1f}s] Synced 10d bars -> {len(bulk)} symbols", flush=True)

    # 3. Export trimmed rolling 520-bar (~2y) compressed OHLCV snapshot
    written = export_ohlcv_snapshot_gz(bulk, output_path=ohlcv_out, max_bars_per_symbol=max_bars)
    size_mb = round(os.path.getsize(written) / (1024 * 1024), 2) if written and os.path.exists(written) else 0.0
    print(f"[{time.time() - t0:.1f}s] Wrote {written} ({size_mb} MB)", flush=True)

    if ohlcv_only:
        return {"ohlcv_path": written, "ohlcv_mb": size_mb, "symbols": len(bulk)}

    # 4. Run full technical strategy scan across trimmed bars and write last_scan_snapshot.json
    nifty_df = yf.download("^NSEI", period="2y", interval="1d", progress=False, timeout=15)
    if isinstance(nifty_df.columns, pd.MultiIndex):
        nifty_df.columns = nifty_df.columns.get_level_values(0)

    sample_dates = [str(bulk[s]["Date"].iloc[-1])[:10] for s in ("RELIANCE", "TCS", "INFY") if s in bulk and len(bulk[s]) > 0]
    last_date = max(sample_dates) if sample_dates else (
        str(nifty_df.index[-1])[:10] if nifty_df is not None and not nifty_df.empty else ""
    )

    valid_syms = [s for s in syms if s in bulk and bulk[s] is not None and len(bulk[s]) >= 50]
    trimmed = {s: bulk[s].sort_values("Date").tail(max_bars).reset_index(drop=True) for s in valid_syms}

    n_jobs = min(8, os.cpu_count() or 4)
    results = joblib.Parallel(n_jobs=n_jobs, backend="loky", batch_size=25)(
        joblib.delayed(process_single_symbol)(
            s, trimmed[s], nifty_df, None, None, None, None, None,
            30, 60, 2.0, 3.0, 2, 45.0, False, False, 7.0, 0.94, 1.06, 0.92, 1.08, 100000.0, "Daily", "full"
        )
        for s in valid_syms
    )

    state = {
        "scan_results": [], "vdu_raw_candidates": [], "gapup_results": [], "above_ma_results": [], "support_ma_results": [],
        "crossover_ma_results": [], "minervini_results": [], "stage_analysis_results": [],
        "wt_results": [], "vcs_results": [], "vpa_results": [], "vp_results": [],
        "ema_support_results": [], "vpa_squeeze_results": [], "vpa_squeeze_weekly_results": [],
        "vpa_squeeze_monthly_results": [], "near_30sma_results": [], "near_30sma_weekly_results": [],
        "near_30sma_monthly_results": [], "stage2_results": [], "support_rsi_results": [],
        "monthly_momentum_results": [], "weekly_momentum_results": [], "zanger_results": [],
        "hh_hl_results": [], "hh_hl_weekly_results": [], "flat_base_results": [],
        "vcp_minervini_results": [],
        "scan_results_date": last_date, "total_scanned": len(valid_syms),
    }

    key_map = {
        "flagged": "scan_results", "vdu_candidate": "vdu_raw_candidates", "gapup": "gapup_results", "above_ma": "above_ma_results",
        "support_ma": "support_ma_results", "crossover_ma": "crossover_ma_results", "minervini": "minervini_results",
        "stage_analysis": "stage_analysis_results", "wt": "wt_results", "vcs": "vcs_results",
        "vpa": "vpa_results", "volume_profile": "vp_results", "ema_support": "ema_support_results",
        "vpa_squeeze": "vpa_squeeze_results", "vpa_squeeze_weekly": "vpa_squeeze_weekly_results",
        "vpa_squeeze_monthly": "vpa_squeeze_monthly_results", "near_30sma": "near_30sma_results",
        "near_30sma_weekly": "near_30sma_weekly_results", "near_30sma_monthly": "near_30sma_monthly_results",
        "stage2": "stage2_results", "support_rsi": "support_rsi_results",
        "monthly_momentum": "monthly_momentum_results", "weekly_momentum": "weekly_momentum_results",
        "zanger": "zanger_results", "hh_hl": "hh_hl_results", "hh_hl_weekly": "hh_hl_weekly_results",
        "flat_base": "flat_base_results",
    }

    structural_vcp_list = []
    for r in results:
        if r and not r.get("failed"):
            for src_k, dst_k in key_map.items():
                if r.get(src_k):
                    state[dst_k].append(r[src_k])
            if r.get("structural_vcp"):
                structural_vcp_list.append(r["structural_vcp"])

    if structural_vcp_list:
        vcp_df = pd.DataFrame(structural_vcp_list)
        if "Trend (TPR)" in vcp_df.columns:
            tpr_ok = vcp_df["Trend (TPR)"].astype(str).str.contains("PASSED", case=False, na=False)
            sig_ok = pd.Series(False, index=vcp_df.index)
            if "Entry Signal" in vcp_df.columns:
                sig_ok = sig_ok | vcp_df["Entry Signal"].isin(["BREAKOUT", "EARLY ENTRY"])
            for v_col in ("VCP (5d)", "VCP (10d)", "VCP (15d)"):
                if v_col in vcp_df.columns:
                    sig_ok = sig_ok | (vcp_df[v_col] == "SQUEEZE")
            vcp_df = vcp_df[tpr_ok & sig_ok].copy()
        if not vcp_df.empty and "Entry Signal" in vcp_df.columns:
            rs_proxy = pd.to_numeric(vcp_df.get("RS Proxy", 50), errors="coerce").fillna(50)
            vcp_range = pd.to_numeric(vcp_df.get("VCP range %", 100), errors="coerce").fillna(100)
            vcp_df["Score"] = rs_proxy - (vcp_range * 5)
            vcp_df = vcp_df.sort_values(by="Score", ascending=False)
            vcp_df.insert(0, "Rank", range(1, len(vcp_df) + 1))
        state["vcp_minervini_results"] = vcp_df.to_dict("records") if not vcp_df.empty else []

    snap_ok = save_scan_snapshot(state)
    print(f"[{time.time() - t0:.1f}s] Saved last_scan_snapshot.json={snap_ok} ({last_date}), VDU={len(state['scan_results'])}", flush=True)
    return {"ohlcv_path": written, "ohlcv_mb": size_mb, "snapshot_ok": snap_ok, "date": last_date}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Update GitHub-backed OHLCV & scan snapshots.")
    parser.add_argument("--ohlcv-out", default=LOCAL_OHLCV_SNAPSHOT_PATH)
    parser.add_argument("--max-bars", type=int, default=520)
    parser.add_argument("--skip-sync", action="store_true")
    parser.add_argument("--ohlcv-only", action="store_true")
    args = parser.parse_args()
    run_update(
        ohlcv_out=args.ohlcv_out,
        max_bars=args.max_bars,
        skip_sync=args.skip_sync,
        ohlcv_only=args.ohlcv_only,
    )
