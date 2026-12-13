"""
scan_snapshot.py
Persistent JSON snapshot fallback for scanner results so the app never boots blank
when Neon PostgreSQL exceeds its quota or ephemeral cloud SQLite starts empty.
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd


SNAPSHOT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "last_scan_snapshot.json")

_SNAPSHOT_LIST_KEYS: tuple[str, ...] = (
    "scan_results",
    "gapup_results",
    "above_ma_results",
    "support_ma_results",
    "crossover_ma_results",
    "minervini_results",
    "stage_analysis_results",
    "wt_results",
    "vcs_results",
    "vpa_results",
    "vp_results",
    "ema_support_results",
    "vpa_squeeze_results",
    "near_30sma_results",
    "stage2_results",
    "monthly_momentum_results",
    "weekly_momentum_results",
    "zanger_results",
    "vcp_minervini_results",
    "hh_hl_results",
    "flat_base_results",
)


def _json_sanitize(obj: Any) -> Any:
    """Convert numpy/pandas objects to JSON-safe primitives while stripping heavy DataFrames."""
    if isinstance(obj, pd.DataFrame):
        return None
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items() if k != "df"}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


def save_scan_snapshot(session_state: Any, path: str | None = None) -> bool:
    """Persist current scanner session state results into a lightweight JSON snapshot."""
    target = path or SNAPSHOT_PATH
    payload: dict[str, Any] = {
        "scan_results_date": session_state.get("scan_results_date") or "",
        "total_scanned": int(session_state.get("total_scanned") or 0),
    }
    has_any = payload["total_scanned"] > 0
    for key in _SNAPSHOT_LIST_KEYS:
        val = session_state.get(key)
        if isinstance(val, list):
            if len(val) > 0 or key == "scan_results":
                payload[key] = _json_sanitize(val)
                if len(val) > 0:
                    has_any = True
    if not has_any:
        return False

    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        return True
    except Exception as exc:
        print(f"save_scan_snapshot error: {exc}")
        return False


def load_scan_snapshot(path: str | None = None) -> dict[str, Any]:
    """Load the saved JSON scan snapshot if present; returns {} on missing/corrupt files."""
    target = path or SNAPSHOT_PATH
    if not os.path.exists(target):
        return {}
    try:
        with open(target, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        print(f"load_scan_snapshot error: {exc}")
        return {}


def hydrate_session_from_snapshot(session_state: Any, path: str | None = None) -> bool:
    """
    Fill any empty scanner keys in `session_state` from the JSON snapshot.
    Returns True if any non-empty key was hydrated.
    """
    snap = load_scan_snapshot(path)
    if not snap:
        return False

    hydrated = False
    has_db_scan = bool(session_state.get("scan_results_date"))
    had_primary = bool(session_state.get("scan_results"))
    for key in _SNAPSHOT_LIST_KEYS:
        # Preserve an intentional 0-breakout scan already recorded in DB for scan_results_date
        if key == "scan_results" and has_db_scan:
            continue
        if not session_state.get(key):
            rows = snap.get(key)
            if isinstance(rows, list) and len(rows) > 0:
                session_state[key] = rows
                hydrated = True

    if session_state.get("wt_results") and not session_state.get("wt_results_by_tf"):
        wt = session_state["wt_results"]
        session_state["wt_results_by_tf"] = {"Daily_-40.0": wt, "Daily": wt}

    snap_date = str(snap.get("scan_results_date") or "").strip()
    if snap_date and not session_state.get("scan_results_date"):
        session_state["scan_results_date"] = snap_date

    snap_total = int(snap.get("total_scanned") or 0)
    if snap_total > 0 and not int(session_state.get("total_scanned") or 0):
        session_state["total_scanned"] = snap_total

    if hydrated and not had_primary and session_state.get("scan_results"):
        if snap_date and session_state.get("last_scanned") in (None, "", "Never"):
            session_state["last_scanned"] = f"{snap_date} (Loaded from Snapshot)"
        session_state["loaded_from_snapshot"] = True

    return hydrated
