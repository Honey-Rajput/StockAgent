"""
screener_analyzer.py
Fetches live fundamental data from Screener.in (consolidated -> standalone fallback)
and produces an honest valuation, debt, profitability, cash-flow, and shareholding audit.
"""

import io
import re
import numpy as np
import pandas as pd
import requests


_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


def _to_float(val) -> float | None:
    if val is None:
        return None
    s = str(val).replace(",", "").replace("₹", "").replace("%", "").replace("Cr.", "").strip()
    if not s or s in ("-", "—", "NA", "N/A", "nan", "None"):
        return None
    try:
        return float(s)
    except ValueError:
        m = re.search(r"-?\d+(?:\.\d+)?", s)
        return float(m.group(0)) if m else None


def _extract_row_series(df: pd.DataFrame, row_prefix: str) -> list[float]:
    if df is None or df.empty:
        return []
    first_col = df.iloc[:, 0].astype(str).str.replace("\xa0", " ", regex=False).str.strip()
    mask = first_col.str.lower().str.startswith(row_prefix.lower())
    if not mask.any():
        return []
    row = df[mask].iloc[0]
    vals = []
    for v in row.iloc[1:]:
        fv = _to_float(v)
        if fv is not None:
            vals.append(fv)
    return vals


def fetch_screener_data(symbol: str) -> dict:
    """
    Fetch and parse Screener.in fundamental data for an NSE stock symbol.
    Tries /consolidated/ first, then standalone /company/{SYM}/.
    """
    sym = str(symbol).strip().upper().replace(".NS", "").replace(".BO", "")
    if not sym:
        return {"ok": False, "error": "Please enter a valid stock symbol."}

    html = ""
    used_url = ""
    mode = "Consolidated"
    for suffix, m_label in [("/consolidated/", "Consolidated"), ("/", "Standalone")]:
        url = f"https://www.screener.in/company/{sym}{suffix}"
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=15)
            if resp.status_code == 200 and 'id="top-ratios"' in resp.text:
                html = resp.text
                used_url = url
                mode = m_label
                # If consolidated has almost all blank ratios, fall back to standalone
                nums = re.findall(r'<span class="number">([\d,.\-]+)</span>', html[:30000])
                if suffix == "/consolidated/" and len(nums) < 3:
                    continue
                break
        except Exception as exc:
            if suffix == "/":
                return {"ok": False, "error": f"Network error reaching Screener.in: {exc}"}

    if not html:
        return {"ok": False, "error": f"Could not find '{sym}' on Screener.in. Check the NSE symbol spelling."}

    # Company name
    title_m = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S)
    company_name = re.sub(r"<[^>]+>", "", title_m.group(1)).strip() if title_m else sym

    # Top ratios
    ratio_pairs = re.findall(
        r'<li class="flex flex-space-between"[^>]*>.*?<span class="name">\s*(.*?)\s*</span>.*?<span class="[^"]*value[^"]*">(.*?)</span>',
        html,
        re.S,
    )
    ratios = {}
    high_52w, low_52w = None, None
    for k_raw, v_raw in ratio_pairs:
        k = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", k_raw)).strip()
        v_clean = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", v_raw)).strip()
        if "High / Low" in k:
            parts = re.findall(r"[\d,]+(?:\.\d+)?", v_clean)
            if len(parts) >= 2:
                high_52w = _to_float(parts[0])
                low_52w = _to_float(parts[1])
        else:
            ratios[k] = _to_float(v_clean)

    cmp_val = ratios.get("Current Price")
    mcap_cr = ratios.get("Market Cap")
    pe = ratios.get("Stock P/E")
    book_val = ratios.get("Book Value")
    div_yield = ratios.get("Dividend Yield")
    roce = ratios.get("ROCE")
    roe = ratios.get("ROE")
    pb = round(cmp_val / book_val, 2) if (cmp_val and book_val and book_val > 0) else None

    # Parse HTML tables
    try:
        tables = pd.read_html(io.StringIO(html))
    except Exception:
        tables = []

    peer_median_pe = None
    sales_series, profit_series, opm_series = [], [], []
    borrowings_series, equity_series, reserves_series = [], [], []
    cfo_series = []
    promoters, fiis, diis, public = [], [], [], []
    sales_cagr_3y, profit_cagr_3y = None, None

    for tbl in tables:
        cols_str = " ".join(str(c) for c in tbl.columns).lower()
        first_col_vals = " ".join(tbl.iloc[:, 0].astype(str).tolist()).lower() if not tbl.empty else ""

        # Peer table
        if "p/e" in cols_str and "mar cap" in cols_str and ("s.no" in cols_str or "name" in cols_str):
            pe_col = [c for c in tbl.columns if "p/e" in str(c).lower()]
            if pe_col:
                pe_vals = pd.to_numeric(tbl[pe_col[0]], errors="coerce").dropna()
                pe_vals = pe_vals[(pe_vals > 0) & (pe_vals < 200)]
                if not pe_vals.empty:
                    peer_median_pe = round(float(pe_vals.median()), 2)

        # P&L table (annual has Taxes / Dividend Payout or many years)
        if "sales" in first_col_vals and "operating profit" in first_col_vals and not sales_series:
            # Prefer annual P&L if available (will overwrite quarterly if annual comes after)
            pass
        if "sales" in first_col_vals and "net profit" in first_col_vals:
            s_vals = _extract_row_series(tbl, "Sales")
            p_vals = _extract_row_series(tbl, "Net Profit")
            o_vals = _extract_row_series(tbl, "OPM %")
            if len(s_vals) >= len(sales_series):
                sales_series = s_vals
                profit_series = p_vals
                opm_series = o_vals

        # Balance Sheet
        if "borrowings" in first_col_vals and "reserves" in first_col_vals:
            borrowings_series = _extract_row_series(tbl, "Borrowings")
            equity_series = _extract_row_series(tbl, "Equity Capital")
            reserves_series = _extract_row_series(tbl, "Reserves")

        # Cash Flow
        if "cash from operating activity" in first_col_vals:
            cfo_series = _extract_row_series(tbl, "Cash from Operating Activity")

        # Shareholding
        if "promoters" in first_col_vals and "public" in first_col_vals:
            promoters = _extract_row_series(tbl, "Promoters")
            fiis = _extract_row_series(tbl, "FIIs")
            diis = _extract_row_series(tbl, "DIIs")
            public = _extract_row_series(tbl, "Public")

        # Growth tables
        if "compounded sales growth" in cols_str:
            for _, row in tbl.iterrows():
                lbl = str(row.iloc[0]).lower()
                if "3 years" in lbl:
                    sales_cagr_3y = _to_float(row.iloc[1])
        if "compounded profit growth" in cols_str:
            for _, row in tbl.iterrows():
                lbl = str(row.iloc[0]).lower()
                if "3 years" in lbl:
                    profit_cagr_3y = _to_float(row.iloc[1])

    latest_debt = borrowings_series[-1] if borrowings_series else None
    prev_debt = borrowings_series[-2] if len(borrowings_series) >= 2 else None
    net_worth = None
    if equity_series and reserves_series:
        net_worth = equity_series[-1] + reserves_series[-1]
    debt_to_equity = round(latest_debt / net_worth, 2) if (latest_debt is not None and net_worth and net_worth > 0) else None
    debt_trend = None
    if latest_debt is not None and prev_debt is not None:
        if latest_debt > prev_debt * 1.10:
            debt_trend = "Increasing"
        elif latest_debt < prev_debt * 0.90:
            debt_trend = "Decreasing"
        else:
            debt_trend = "Stable"

    latest_sales = sales_series[-1] if sales_series else None
    latest_profit = profit_series[-1] if profit_series else None
    latest_opm = opm_series[-1] if opm_series else None
    latest_cfo = cfo_series[-1] if cfo_series else None

    promo_now = promoters[-1] if promoters else None
    promo_prev = promoters[-2] if len(promoters) >= 2 else None
    fii_now = fiis[-1] if fiis else None
    dii_now = diis[-1] if diis else None

    peg = round(pe / profit_cagr_3y, 2) if (pe and profit_cagr_3y and profit_cagr_3y > 0) else None

    return {
        "ok": True,
        "symbol": sym,
        "company_name": company_name,
        "url": used_url,
        "mode": mode,
        "cmp": cmp_val,
        "mcap_cr": mcap_cr,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "pe": pe,
        "peer_median_pe": peer_median_pe,
        "pb": pb,
        "book_val": book_val,
        "peg": peg,
        "div_yield": div_yield,
        "roce": roce,
        "roe": roe,
        "latest_debt_cr": latest_debt,
        "prev_debt_cr": prev_debt,
        "net_worth_cr": round(net_worth, 2) if net_worth is not None else None,
        "debt_to_equity": debt_to_equity,
        "debt_trend": debt_trend,
        "latest_sales_cr": latest_sales,
        "latest_profit_cr": latest_profit,
        "latest_opm_pct": latest_opm,
        "latest_cfo_cr": latest_cfo,
        "sales_cagr_3y": sales_cagr_3y,
        "profit_cagr_3y": profit_cagr_3y,
        "promoter_pct": promo_now,
        "promoter_prev_pct": promo_prev,
        "fii_pct": fii_now,
        "dii_pct": dii_now,
    }


def evaluate_fundamental_verdict(d: dict) -> dict:
    """
    Generate an honest fundamental verdict:
    Overvalued vs Fairly Valued vs Undervalued, Debt Risk, Quality Score, Positives, Red Flags.
    """
    if not d or not d.get("ok"):
        return {"verdict": "Unavailable", "valuation_label": "Unknown", "debt_label": "Unknown", "score": 0, "pros": [], "cons": []}

    pros = []
    cons = []
    score = 50

    pe = d.get("pe")
    peer_pe = d.get("peer_median_pe")
    pb = d.get("pb")
    peg = d.get("peg")
    roce = d.get("roce")
    roe = d.get("roe")
    de = d.get("debt_to_equity")
    debt_trend = d.get("debt_trend")
    cfo = d.get("latest_cfo_cr")
    profit = d.get("latest_profit_cr")
    sales_g = d.get("sales_cagr_3y")
    profit_g = d.get("profit_cagr_3y")
    promo = d.get("promoter_pct")
    promo_prev = d.get("promoter_prev_pct")

    # 1. Valuation
    if profit is not None and profit <= 0:
        valuation_label = "🔴 Loss-Making"
        score -= 20
        cons.append(f"Latest Net Profit is negative (₹{profit:,.0f} Cr) — speculative / turnaround risk.")
    elif pe is None:
        valuation_label = "⚪ P/E N/A"
    else:
        vs_peer = f" vs Peer Median {peer_pe:.1f}" if peer_pe else ""
        if peer_pe and pe > peer_pe * 1.45 and pe > 35:
            valuation_label = "🔴 Overvalued vs Peers"
            score -= 15
            cons.append(f"Expensive P/E of {pe:.1f}{vs_peer} — priced for perfection.")
        elif pe > 55:
            valuation_label = "🔴 Very Expensive (P/E > 55)"
            score -= 15
            cons.append(f"High P/E of {pe:.1f}{vs_peer} — any earnings miss can trigger a sharp de-rating.")
        elif pe > 35 and (not profit_g or profit_g < 20):
            valuation_label = "🟠 Richly Valued"
            score -= 8
            cons.append(f"P/E of {pe:.1f}{vs_peer} is elevated relative to 3Y profit growth ({profit_g or 0:.1f}%).")
        elif (peer_pe and pe <= peer_pe * 0.85) or pe <= 18:
            valuation_label = "🟢 Attractively Valued"
            score += 12
            pros.append(f"Reasonable P/E of {pe:.1f}{vs_peer}.")
        else:
            valuation_label = "🟡 Fairly Valued"
            score += 5
            pros.append(f"Balanced P/E of {pe:.1f}{vs_peer}.")

    if peg is not None:
        if peg <= 1.2:
            pros.append(f"Favorable PEG ratio ({peg:.2f}) — growth justifies valuation.")
        elif peg > 2.5:
            cons.append(f"High PEG ratio ({peg:.2f}) — paying a steep multiple for growth.")

    if pb is not None and pb > 10.0:
        cons.append(f"High Price-to-Book ({pb:.1f}x).")

    # 2. Debt
    if de is None:
        debt_label = "⚪ N/A"
    elif de <= 0.15:
        debt_label = "🟢 Virtually Debt-Free"
        score += 15
        pros.append(f"Clean balance sheet with Debt/Equity of {de:.2f}.")
    elif de <= 0.60:
        debt_label = "🟢 Comfortable Debt"
        score += 8
        pros.append(f"Manageable Debt/Equity of {de:.2f}.")
    elif de <= 1.20:
        debt_label = "🟠 Moderate Leverage"
        score -= 5
        cons.append(f"Moderate Debt/Equity of {de:.2f} (Borrowings ₹{d.get('latest_debt_cr', 0):,.0f} Cr).")
    else:
        debt_label = "🔴 High Debt Risk"
        score -= 18
        cons.append(f"Heavy Debt/Equity of {de:.2f} (Borrowings ₹{d.get('latest_debt_cr', 0):,.0f} Cr).")

    if debt_trend == "Increasing" and de is not None and de > 0.5:
        cons.append("Borrowings increased >10% YoY — watch interest burden.")
    elif debt_trend == "Decreasing" and d.get("prev_debt_cr"):
        pros.append("Debt is actively being pared down YoY.")

    # 3. Capital Efficiency (ROCE / ROE)
    if roce is not None:
        if roce >= 20:
            score += 12
            pros.append(f"Strong capital efficiency: ROCE {roce:.1f}% (ROE {roe or 0:.1f}%).")
        elif roce >= 12:
            score += 5
        else:
            score -= 8
            cons.append(f"Sub-par ROCE of {roce:.1f}% (< 12% cost of capital).")

    # 4. Growth & Cash Flow Quality
    if profit_g is not None:
        if profit_g >= 20:
            score += 10
            pros.append(f"Strong 3Y Profit CAGR of {profit_g:.1f}% (Sales CAGR {sales_g or 0:.1f}%).")
        elif profit_g < 5:
            score -= 8
            cons.append(f"Sluggish 3Y Profit CAGR of {profit_g:.1f}%.")

    if cfo is not None and profit is not None and profit > 0:
        if cfo <= 0:
            score -= 12
            cons.append(f"Negative Operating Cash Flow (₹{cfo:,.0f} Cr) despite ₹{profit:,.0f} Cr Net Profit.")
        elif cfo >= profit * 0.8:
            score += 6
            pros.append(f"Healthy cash conversion (CFO ₹{cfo:,.0f} Cr vs Profit ₹{profit:,.0f} Cr).")

    # 5. Promoter Holding
    if promo is not None:
        if promo >= 50:
            pros.append(f"Strong promoter skin-in-the-game ({promo:.1f}%).")
        elif promo < 25:
            cons.append(f"Low promoter holding ({promo:.1f}%).")
        if promo_prev is not None and promo < promo_prev - 1.5:
            cons.append(f"Promoter stake trimmed recently ({promo_prev:.1f}% → {promo:.1f}%).")

    score = max(0, min(100, int(round(score))))
    if score >= 72 and "Overvalued" not in valuation_label and "Very Expensive" not in valuation_label:
        verdict = "🟢 Fundamentally Strong & Reasonably Priced"
    elif score >= 60 and ("Overvalued" in valuation_label or "Very Expensive" in valuation_label or "Richly" in valuation_label):
        verdict = "🟡 Good Business, But Expensive / Overvalued"
    elif score >= 50:
        verdict = "🟠 Mixed Fundamentals — Be Selective"
    else:
        verdict = "🔴 Weak Fundamentals / High Risk"

    return {
        "verdict": verdict,
        "valuation_label": valuation_label,
        "debt_label": debt_label,
        "score": score,
        "pros": pros,
        "cons": cons,
    }
