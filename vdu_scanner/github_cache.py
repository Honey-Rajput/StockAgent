"""
github_cache.py
Fast, dependency-free GitHub-backed rolling 2-year OHLCV archive (`ohlcv_1d_snapshot.csv.gz`).
Hosted on an orphan `ohlcv-cache` branch so `main` stays tiny while Streamlit Cloud cold starts
load ~520 trading days across ~1,500 NSE equities in ~2 seconds with zero Neon dependency.
"""

from __future__ import annotations

import gzip
import io
import os
import threading
import time
from typing import Iterable

import pandas as pd
import requests


DEFAULT_OHLCV_CACHE_URL = (
    "https://raw.githubusercontent.com/"
    "Honey-Rajput/StockAgent/ohlcv-cache/ohlcv_1d_snapshot.csv.gz"
)
LOCAL_OHLCV_SNAPSHOT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "ohlcv_1d_snapshot.csv.gz",
)

_GH_FETCH_LOCK = threading.Lock()
_LAST_GH_FETCH_FAIL_TS: float = 0.0
_GH_FAIL_COOLDOWN_SEC: float = 300.0


def get_ohlcv_snapshot_url() -> str:
    return os.getenv("OHLCV_SNAPSHOT_URL", DEFAULT_OHLCV_CACHE_URL).strip() or DEFAULT_OHLCV_CACHE_URL


def export_ohlcv_snapshot_gz(
    bulk_data: dict[str, pd.DataFrame],
    output_path: str | None = None,
    max_bars_per_symbol: int = 520,
) -> str | None:
    """
    Serialize `{symbol: DataFrame}` to a compact gzip-compressed CSV holding at most
    `max_bars_per_symbol` trailing daily bars per stock (~2 years).
    """
    target = output_path or LOCAL_OHLCV_SNAPSHOT_PATH
    frames: list[pd.DataFrame] = []

    for sym, df in (bulk_data or {}).items():
        if df is None or df.empty:
            continue
        clean_sym = str(sym).strip().upper().replace(".NS", "")
        if not clean_sym:
            continue
        work = df.sort_values("Date").tail(max_bars_per_symbol).copy() if "Date" in df.columns else df.tail(max_bars_per_symbol).copy()
        req = ["Date", "Open", "High", "Low", "Close", "Volume"]
        if not all(c in work.columns for c in req):
            continue
        sub = pd.DataFrame({
            "Symbol": clean_sym,
            "Date": pd.to_datetime(work["Date"], errors="coerce").dt.strftime("%Y-%m-%d"),
            "Open": pd.to_numeric(work["Open"], errors="coerce").round(2),
            "High": pd.to_numeric(work["High"], errors="coerce").round(2),
            "Low": pd.to_numeric(work["Low"], errors="coerce").round(2),
            "Close": pd.to_numeric(work["Close"], errors="coerce").round(2),
            "Volume": pd.to_numeric(work["Volume"], errors="coerce").fillna(0).astype("int64"),
        }).dropna(subset=["Date", "Close"])
        if len(sub) >= 30:
            frames.append(sub)

    if not frames:
        return None

    combined = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    with gzip.open(target, "wt", encoding="utf-8", compresslevel=6, newline="") as gz:
        combined.to_csv(gz, index=False)
    return target


def parse_ohlcv_snapshot_bytes(raw_bytes: bytes, symbols_filter: Iterable[str] | None = None) -> dict[str, pd.DataFrame]:
    """Parse gzip-compressed OHLCV CSV bytes into `{symbol: DataFrame}` matching local_cache_manager schema."""
    if not raw_bytes:
        return {}
    allowed = {str(s).strip().upper().replace(".NS", "") for s in symbols_filter} if symbols_filter else None

    with gzip.GzipFile(fileobj=io.BytesIO(raw_bytes), mode="rb") as gz:
        df_all = pd.read_csv(
            gz,
            dtype={
                "Symbol": str,
                "Date": str,
                "Open": "float64",
                "High": "float64",
                "Low": "float64",
                "Close": "float64",
                "Volume": "int64",
            },
        )

    if df_all is None or df_all.empty:
        return {}

    df_all["Symbol"] = df_all["Symbol"].astype(str).str.strip().str.upper()
    if allowed is not None:
        df_all = df_all[df_all["Symbol"].isin(allowed)]
        if df_all.empty:
            return {}

    df_all["Date"] = pd.to_datetime(df_all["Date"], errors="coerce")
    df_all = df_all.dropna(subset=["Date", "Close"])

    out: dict[str, pd.DataFrame] = {}
    for sym, grp in df_all.groupby("Symbol", sort=False):
        sym_df = grp.drop(columns=["Symbol"]).sort_values("Date").reset_index(drop=True)
        if len(sym_df) >= 30:
            out[str(sym)] = sym_df
    return out


def load_ohlcv_snapshot_from_github(
    symbols: Iterable[str] | None = None,
    url: str | None = None,
    local_path: str | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Load the rolling 2Y OHLCV archive from local disk if present, otherwise fetch once from
    GitHub's `ohlcv-cache` orphan branch (with cooldown on network failure).
    """
    global _LAST_GH_FETCH_FAIL_TS

    disk_path = local_path or LOCAL_OHLCV_SNAPSHOT_PATH
    if os.path.exists(disk_path):
        try:
            with open(disk_path, "rb") as fh:
                parsed = parse_ohlcv_snapshot_bytes(fh.read(), symbols_filter=symbols)
            if parsed:
                return parsed
        except Exception as exc:
            print(f"Local OHLCV snapshot read error: {exc}")

    now = time.time()
    with _GH_FETCH_LOCK:
        if (now - _LAST_GH_FETCH_FAIL_TS) < _GH_FAIL_COOLDOWN_SEC:
            return {}

        target_url = url or get_ohlcv_snapshot_url()
        try:
            resp = requests.get(target_url, timeout=20)
            if resp.status_code == 200 and resp.content:
                parsed = parse_ohlcv_snapshot_bytes(resp.content, symbols_filter=symbols)
                if parsed:
                    # Cache locally on ephemeral container disk so restarts/reruns read at SSD speed
                    try:
                        with open(disk_path, "wb") as out_fh:
                            out_fh.write(resp.content)
                    except Exception:
                        pass
                    return parsed
            _LAST_GH_FETCH_FAIL_TS = time.time()
        except Exception as exc:
            _LAST_GH_FETCH_FAIL_TS = time.time()
            print(f"GitHub OHLCV snapshot fetch failed: {exc}")
    return {}
