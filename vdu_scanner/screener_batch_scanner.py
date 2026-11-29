"""
screener_batch_scanner.py
Batch-scans a curated list of NSE stocks against the 8-parameter fundamental
framework using Screener.in and surfaces fundamentally good stocks.

Rate-limited to ~1 request / 1.5 s (max_workers=2) to avoid Screener.in blocks.
"""

from __future__ import annotations

import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

from screener_analyzer import fetch_screener_data, evaluate_fundamental_verdict

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Curated NSE stock universe  (Nifty 50 + Nifty Next 50 + quality mid-caps)
# ---------------------------------------------------------------------------
CURATED_NSE_STOCKS: list[str] = [
    # Nifty 50
    "RELIANCE", "TCS", "HDFCBANK", "BHARTIARTL", "ICICIBANK",
    "INFOSYS", "SBIN", "HINDUNILVR", "ITC", "KOTAKBANK",
    "LT", "AXISBANK", "MARUTI", "SUNPHARMA", "TITAN",
    "BAJFINANCE", "NESTLEIND", "WIPRO", "ADANIENT", "ULTRACEMCO",
    "POWERGRID", "NTPC", "TECHM", "HCLTECH", "INDUSINDBK",
    "ASIANPAINT", "BAJAJFINSV", "ONGC", "COALINDIA", "TATAMOTORS",
    "TATASTEEL", "JSWSTEEL", "HINDALCO", "CIPLA", "APOLLOHOSP",
    "DRREDDY", "DIVISLAB", "EICHERMOT", "HEROMOTOCO", "M&M",
    "BPCL", "TRENT", "GRASIM", "BRITANNIA", "ADANIPORTS",
    "BEL", "SHRIRAMFIN", "TATACONSUM", "VEDL", "HAL",
    # Nifty Next 50
    "SIEMENS", "ABB", "PIDILITIND", "BOSCHLTD", "GODREJCP",
    "HAVELLS", "MARICO", "DABUR", "COLPAL", "BERGEPAINT",
    "MUTHOOTFIN", "LTIM", "COFORGE", "PERSISTENT", "MPHASIS",
    "OFSS", "VOLTAS", "BLUEDART", "CONCOR", "IRCTC",
    "CHOLAFIN", "BAJAJ-AUTO", "TVSMOTORS", "MOTHERSON", "CUMMINSIND",
    "THERMAX", "BHEL", "SAIL", "GAIL", "IOC",
    "RECLTD", "PFC", "IRFC", "HUDCO", "NHPC",
    "LODHA", "DLF", "PRESTIGE", "PHOENIXLTD", "SOBHA",
    # Quality Mid-caps
    "TATAELXSI", "LTTS", "KPITTECH", "ROUTE", "HAPPSTMNDS",
    "WHIRLPOOL", "VGUARD", "RATNAMANI", "CERA", "KAMARAJAR",
    "GRINDWELL", "TIMKEN", "SCHAEFFLER", "SKFINDIA", "ELGIEQUIP",
    "ASTRAL", "PRINCEPIPE", "SUPREMEIND", "RELAXO", "VIPIND",
    "IDFCFIRSTB", "FEDERALBNK", "BANDHANBNK", "KARURVYSYA", "DCBBANK",
    "LAURUSLABS", "ALKEM", "IPCA", "NATCOPHARM", "AJANTPHARM",
    "WELSPUNLIV", "TRIDENT", "RUPA", "PAGEIND", "RAYMOND",
    "ZOMATO", "NYKAA", "POLICYBZR", "DELHIVERY", "CAMPUS",
    "MCX", "BSE", "CAMS", "CDSL", "ICICIGI",
    "LICI", "SBILIFE", "HDFCLIFE", "MAXHEALTH", "FORTIS",
    "TATAPOWER", "CESC", "TORNTPOWER", "ADANIGREEN", "SJVN",
    "ASTERDM", "METROPOLIS", "VIJAYADIAG", "KRSNAA", "MEDANTA",
    "ZYDUSLIFE", "GLENMARK", "TORNTPHARM", "AUROPHARMA", "CADILAHC",
    "CRAFTSMAN", "KAYNES", "SYRMA", "AVALON", "VEVEK",
]

# De-duplicate while preserving order
_seen: set[str] = set()
CURATED_NSE_STOCKS = [
    s for s in CURATED_NSE_STOCKS if not (s in _seen or _seen.add(s))  # type: ignore[func-returns-value]
]


# ---------------------------------------------------------------------------
# Core batch scan logic
# ---------------------------------------------------------------------------

def _fetch_and_score(symbol: str) -> dict | None:
    """Fetch Screener.in data for one symbol and return a scored summary row."""
    try:
        data = fetch_screener_data(symbol)
        if not data or not data.get("ok"):
            return None
        audit = evaluate_fundamental_verdict(data)
        score = audit.get("score", 0)
        verdict = audit.get("verdict", "")
        return {
            "Symbol":        symbol,
            "Company":       data.get("company_name", symbol),
            "Score":         score,
            "Verdict":       verdict,
            "P/E":           data.get("pe"),
            "P/B":           data.get("pb"),
            "D/E":           data.get("debt_to_equity"),
            "ROCE %":        data.get("roce"),
            "ROE %":         data.get("roe"),
            "OPM %":         data.get("latest_opm_pct"),
            "Sales CAGR 3Y": data.get("sales_cagr_3y"),
            "PAT CAGR 3Y":   data.get("profit_cagr_3y"),
            "Promoter %":    data.get("promoter_pct"),
            "MCap Cr":       data.get("mcap_cr"),
            "CMP":           data.get("cmp"),
            "URL":           data.get("url", ""),
        }
    except Exception as exc:
        logger.warning("batch_scan error for %s: %s", symbol, exc)
        return None


def run_batch_scan(
    symbols: list[str] | None = None,
    min_score: int = 65,
    min_roce: float = 0.0,
    debt_free_only: bool = False,
    max_pe: float = 0.0,
    max_workers: int = 2,
    sleep_between: float = 1.5,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> list[dict]:
    """
    Batch-scan stocks through Screener.in and return fundamentally good rows
    sorted by score descending.

    Args:
        symbols:          List of NSE symbols to scan (defaults to CURATED_NSE_STOCKS).
        min_score:        Minimum fundamental score (0-100) to include.
        min_roce:         Minimum ROCE % (0 = no filter).
        debt_free_only:   If True, include only D/E ≤ 0.5.
        max_pe:           Maximum P/E (0 = no filter).
        max_workers:      Concurrent fetch threads (keep ≤ 2 to be polite).
        sleep_between:    Seconds to sleep between requests.
        progress_callback: Optional fn(done, total, current_symbol) for UI updates.

    Returns:
        List of result dicts sorted by Score descending.
    """
    target = symbols or CURATED_NSE_STOCKS
    total = len(target)
    results: list[dict] = []
    done = 0

    # Sequential + threaded hybrid: submit in small batches so sleep works
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {}
        for sym in target:
            fut = ex.submit(_fetch_and_score, sym)
            futures[fut] = sym
            # Throttle submission to ~1.5 s per request slot
            time.sleep(sleep_between / max_workers)

        for fut in as_completed(futures):
            sym = futures[fut]
            done += 1
            row = None
            try:
                row = fut.result()
            except Exception as exc:
                logger.warning("future error for %s: %s", sym, exc)

            if progress_callback:
                try:
                    progress_callback(done, total, sym)
                except Exception:
                    pass

            if row is None:
                continue

            # Apply filters
            score = row.get("Score", 0)
            if score < min_score:
                continue
            roce = row.get("ROCE %")
            if min_roce > 0 and (roce is None or roce < min_roce):
                continue
            de = row.get("D/E")
            if debt_free_only and (de is None or de > 0.5):
                continue
            pe = row.get("P/E")
            if max_pe > 0 and pe is not None and pe > max_pe:
                continue

            results.append(row)

    results.sort(key=lambda r: r.get("Score", 0), reverse=True)
    return results


# ---------------------------------------------------------------------------
# Quick CLI smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sample = ["TCS", "RELIANCE", "PAGEIND"]
    rows = run_batch_scan(symbols=sample, min_score=0, sleep_between=1.5)
    for r in rows:
        print(f"{r['Symbol']:15s}  Score={r['Score']:3d}  ROCE={r['ROCE %']}  D/E={r['D/E']}  Verdict={r['Verdict'][:40]}")
