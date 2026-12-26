"""
scan_snapshot.py
Persistent JSON snapshot fallback for scanner results so the app never boots blank
when Neon PostgreSQL exceeds its quota or ephemeral cloud SQLite starts empty.
"""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
import pytz
import requests


SNAPSHOT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "last_scan_snapshot.json")
_DEFAULT_GH_REPO = "Honey-Rajput/StockAgent"
_DEFAULT_GH_BRANCH = "main"
_GH_SNAPSHOT_REPO_PATH = "vdu_scanner/last_scan_snapshot.json"
_SHARED_MEM_LOCK = threading.Lock()
_SHARED_MEM_SNAPSHOT: dict[str, Any] | None = None
_SHARED_MEM_TS: float = 0.0
_LAST_PUBLISH_RESULT: dict[str, Any] = {"neon": False, "github": False, "has_token": False, "ts": 0.0}


def _get_secret_or_env(key: str, default: str = "") -> str:
    val = os.getenv(key)
    if not val:
        try:
            import streamlit as st
            if hasattr(st, "secrets"):
                val = st.secrets.get(key)
        except Exception:
            pass
    return str(val or default).strip()


def _get_github_config() -> tuple[str, str, str]:
    token = _get_secret_or_env("GITHUB_TOKEN") or _get_secret_or_env("GH_TOKEN")
    repo = _get_secret_or_env("GITHUB_REPO", _DEFAULT_GH_REPO)
    branch = _get_secret_or_env("GITHUB_BRANCH", _DEFAULT_GH_BRANCH)
    return token, repo, branch


def get_last_publish_status() -> dict[str, Any]:
    return dict(_LAST_PUBLISH_RESULT)


def _publish_snapshot_to_github(serialized: str, scan_date: str) -> bool:
    token, repo, branch = _get_github_config()
    if not token or not repo:
        return False
    api_url = f"https://api.github.com/repos/{repo}/contents/{_GH_SNAPSHOT_REPO_PATH}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    try:
        sha = None
        get_resp = requests.get(api_url, headers=headers, params={"ref": branch}, timeout=8)
        if get_resp.status_code == 200:
            sha = get_resp.json().get("sha")
        body: dict[str, Any] = {
            "message": f"chore(scan): shared full scan snapshot {scan_date or ''} [skip ci]".strip(),
            "content": base64.b64encode(serialized.encode("utf-8")).decode("ascii"),
            "branch": branch,
        }
        if sha:
            body["sha"] = sha
        put_resp = requests.put(api_url, headers=headers, json=body, timeout=15)
        if put_resp.status_code in (200, 201):
            return True
        print(f"GitHub snapshot publish returned HTTP {put_resp.status_code}: {put_resp.text[:200]}")
        return False
    except Exception as exc:
        print(f"GitHub snapshot publish failed: {exc}")
        return False


def _fetch_snapshot_from_github() -> tuple[dict[str, Any] | None, str]:
    """Fetch latest public `last_scan_snapshot.json` from GitHub raw URL (no token required)."""
    _, repo, branch = _get_github_config()
    if not repo:
        return None, ""
    raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/{_GH_SNAPSHOT_REPO_PATH}"
    try:
        resp = requests.get(raw_url, params={"t": int(time.time() // 30)}, timeout=6)
        if resp.status_code == 200 and resp.text:
            data = json.loads(resp.text)
            if isinstance(data, dict) and data:
                return data, resp.text
    except Exception as exc:
        print(f"GitHub snapshot fetch skipped: {exc}")
    return None, ""

_SNAPSHOT_LIST_KEYS: tuple[str, ...] = (
    "scan_results",
    "vdu_raw_candidates",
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
    "vpa_squeeze_weekly_results",
    "vpa_squeeze_monthly_results",
    "near_30sma_results",
    "near_30sma_weekly_results",
    "near_30sma_monthly_results",
    "stage2_results",
    "support_rsi_results",
    "monthly_momentum_results",
    "weekly_momentum_results",
    "zanger_results",
    "vcp_minervini_results",
    "hh_hl_results",
    "hh_hl_weekly_results",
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


def save_scan_snapshot(
    session_state: Any,
    path: str | None = None,
    publish_remote: bool = False,
    scan_source: str = "",
) -> bool:
    """Persist current scanner session state results into a JSON snapshot (and optionally share globally)."""
    global _SHARED_MEM_SNAPSHOT, _SHARED_MEM_TS
    target = path or SNAPSHOT_PATH
    now_ts = time.time()
    now_ist = datetime.now(pytz.timezone("Asia/Kolkata")).strftime("%Y-%m-%d %I:%M:%S %p")
    payload: dict[str, Any] = {
        "scan_results_date": session_state.get("scan_results_date") or "",
        "total_scanned": int(session_state.get("total_scanned") or 0),
        "saved_at_ts": now_ts,
        "saved_at": now_ist,
        "scan_source": scan_source or "Full Scanner",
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
        serialized = json.dumps(payload, ensure_ascii=False)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        tmp_target = f"{target}.tmp"
        with open(tmp_target, "w", encoding="utf-8") as fh:
            fh.write(serialized)
        os.replace(tmp_target, target)

        if target == SNAPSHOT_PATH:
            with _SHARED_MEM_LOCK:
                _SHARED_MEM_SNAPSHOT = payload
                _SHARED_MEM_TS = now_ts
        try:
            session_state["_synced_scan_ts"] = now_ts
        except Exception:
            pass

        if publish_remote:
            token, _, _ = _get_github_config()

            def _push_remote():
                neon_ok = False
                gh_ok = False
                try:
                    import database
                    neon_ok = bool(database.save_shared_scan_snapshot(
                        scan_date=str(payload["scan_results_date"]),
                        total_scanned=int(payload["total_scanned"]),
                        updated_at=now_ts,
                        payload_json=serialized,
                    ))
                except Exception as exc:
                    print(f"Remote Neon snapshot publish error (non-fatal): {exc}")
                if token:
                    gh_ok = _publish_snapshot_to_github(serialized, str(payload["scan_results_date"]))
                _LAST_PUBLISH_RESULT.update({
                    "neon": neon_ok,
                    "github": gh_ok,
                    "has_token": bool(token),
                    "ts": now_ts,
                })

            threading.Thread(target=_push_remote, daemon=True).start()
        return True
    except Exception as exc:
        print(f"save_scan_snapshot error: {exc}")
        return False


def _apply_snapshot_to_session(session_state: Any, snap: dict[str, Any], ts: float, label_suffix: str = "") -> bool:
    """Replace scanner keys in `session_state` with a genuinely newer snapshot."""
    if not isinstance(snap, dict):
        return False
    for key in _SNAPSHOT_LIST_KEYS:
        if key in snap and isinstance(snap[key], list):
            session_state[key] = snap[key]
    if session_state.get("wt_results"):
        wt = session_state["wt_results"]
        session_state["wt_results_by_tf"] = {"Daily_-40.0": wt, "Daily": wt}
    snap_date = str(snap.get("scan_results_date") or "").strip()
    if snap_date:
        session_state["scan_results_date"] = snap_date
    snap_total = int(snap.get("total_scanned") or 0)
    if snap_total > 0:
        session_state["total_scanned"] = snap_total
    saved_at = str(snap.get("saved_at") or snap_date).strip()
    src = str(snap.get("scan_source") or "Shared Scan").strip()
    if saved_at:
        suffix = f" ({label_suffix})" if label_suffix else f" ({src})"
        session_state["last_scanned"] = f"{saved_at}{suffix}"
    session_state["loaded_from_snapshot"] = False
    session_state["_synced_scan_ts"] = float(ts)
    return True


def sync_session_with_latest_scan(
    session_state: Any,
    path: str | None = None,
    check_remote: bool = True,
    remote_check_interval_sec: float = 30.0,
) -> dict[str, Any] | None:
    """
    Keep every open user session & system automatically in sync with the latest
    Full Scanner run:
      1. Fast in-process / local snapshot file check (zero network cost).
      2. Rate-limited 1-row Neon PostgreSQL metadata check (default every 30s)
         so users on other machines/deployments also see the latest scan.
    Returns `{"scan_date": ..., "total_scanned": ..., "saved_at": ..., "origin": ...}`
    when the session was updated with newer results, else None.
    """
    global _SHARED_MEM_SNAPSHOT, _SHARED_MEM_TS
    target = path or SNAPSHOT_PATH
    cur_ts = float(session_state.get("_synced_scan_ts") or 0.0)

    # 1. Check in-process shared cache & local file mtime
    best_snap = None
    best_ts = cur_ts
    best_origin = ""

    if target == SNAPSHOT_PATH:
        with _SHARED_MEM_LOCK:
            if _SHARED_MEM_SNAPSHOT is not None and _SHARED_MEM_TS > best_ts:
                best_snap = _SHARED_MEM_SNAPSHOT
                best_ts = _SHARED_MEM_TS
                best_origin = "Shared Server"

    if os.path.exists(target):
        try:
            file_mtime = float(os.path.getmtime(target))
            if file_mtime > best_ts:
                file_snap = load_scan_snapshot(target)
                snap_ts = float(file_snap.get("saved_at_ts") or file_mtime)
                if file_snap and snap_ts > best_ts:
                    best_snap = file_snap
                    best_ts = snap_ts
                    best_origin = "Shared Local"
        except Exception:
            pass

    if best_snap is not None and best_ts > cur_ts:
        _apply_snapshot_to_session(session_state, best_snap, best_ts, label_suffix=best_origin)
        return {
            "scan_date": str(best_snap.get("scan_results_date") or ""),
            "total_scanned": int(best_snap.get("total_scanned") or 0),
            "saved_at": str(best_snap.get("saved_at") or ""),
            "origin": best_origin,
        }

    # 2. Rate-limited cross-system sync (Neon PostgreSQL first, then GitHub raw snapshot fallback)
    if check_remote:
        now = time.time()
        last_check = float(session_state.get("_last_remote_sync_check") or 0.0)
        if now - last_check >= remote_check_interval_sec:
            session_state["_last_remote_sync_check"] = now
            remote_snap: dict[str, Any] | None = None
            raw_payload = ""
            remote_ts = 0.0
            origin_label = "Cloud Sync"
            try:
                import database
                meta = database.get_shared_scan_snapshot_meta()
                meta_ts = float(meta["updated_at"]) if meta else 0.0
                if meta_ts > cur_ts:
                    remote_row = database.get_shared_scan_snapshot()
                    raw_payload = (remote_row or {}).get("payload") or ""
                    parsed = json.loads(raw_payload) if raw_payload else {}
                    if isinstance(parsed, dict) and parsed:
                        remote_snap = parsed
                        remote_ts = meta_ts
            except Exception as exc:
                print(f"Remote Neon scan sync check skipped: {exc}")

            # Fallback: public raw GitHub snapshot (works even when Neon is over quota)
            if remote_snap is None:
                gh_snap, gh_raw = _fetch_snapshot_from_github()
                if gh_snap:
                    gh_ts = float(gh_snap.get("saved_at_ts") or 0.0)
                    gh_date = str(gh_snap.get("scan_results_date") or "").strip()
                    cur_date = str(session_state.get("scan_results_date") or "").strip()
                    is_newer = (gh_ts > cur_ts) if gh_ts > 0 else (bool(gh_date) and gh_date > cur_date)
                    if is_newer:
                        remote_snap = gh_snap
                        raw_payload = gh_raw
                        remote_ts = gh_ts if gh_ts > cur_ts else time.time()
                        origin_label = "GitHub Sync"

            if remote_snap is not None and raw_payload:
                # Also persist locally so other sessions on this machine load instantly
                if target == SNAPSHOT_PATH:
                    try:
                        tmp_target = f"{target}.tmp"
                        with open(tmp_target, "w", encoding="utf-8") as fh:
                            fh.write(raw_payload)
                        os.replace(tmp_target, target)
                        with _SHARED_MEM_LOCK:
                            _SHARED_MEM_SNAPSHOT = remote_snap
                            _SHARED_MEM_TS = remote_ts
                    except Exception:
                        pass
                _apply_snapshot_to_session(session_state, remote_snap, remote_ts, label_suffix=origin_label)
                return {
                    "scan_date": str(remote_snap.get("scan_results_date") or ""),
                    "total_scanned": int(remote_snap.get("total_scanned") or 0),
                    "saved_at": str(remote_snap.get("saved_at") or ""),
                    "origin": origin_label,
                }

    return None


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
