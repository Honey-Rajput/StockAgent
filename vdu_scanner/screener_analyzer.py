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

    # Company name & About summary
    title_m = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S)
    company_name = re.sub(r"<[^>]+>", "", title_m.group(1)).strip() if title_m else sym
    about_m = re.search(r'<div class="sub show-more-box[^"]*"[^>]*>(.*?)</div>', html, re.S)
    about_text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", about_m.group(1))).strip() if about_m else ""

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
    sales_series, profit_series, opm_series, op_profit_series, interest_series = [], [], [], [], []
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
            op_vals = _extract_row_series(tbl, "Operating Profit")
            int_vals = _extract_row_series(tbl, "Interest")
            if len(s_vals) >= len(sales_series):
                sales_series = s_vals
                profit_series = p_vals
                opm_series = o_vals
                op_profit_series = op_vals
                interest_series = int_vals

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
    latest_op_profit = op_profit_series[-1] if op_profit_series else None
    latest_interest = interest_series[-1] if interest_series else None
    interest_coverage = (
        round(latest_op_profit / latest_interest, 2)
        if (latest_op_profit is not None and latest_interest and latest_interest > 0)
        else None
    )

    promo_now = promoters[-1] if promoters else None
    promo_prev = promoters[-2] if len(promoters) >= 2 else None
    fii_now = fiis[-1] if fiis else None
    dii_now = diis[-1] if diis else None

    peg = round(pe / profit_cagr_3y, 2) if (pe and profit_cagr_3y and profit_cagr_3y > 0) else None

    return {
        "ok": True,
        "symbol": sym,
        "company_name": company_name,
        "about": about_text,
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
        "cfo_series": cfo_series[-3:] if cfo_series else [],
        "interest_coverage": interest_coverage,
        "sales_cagr_3y": sales_cagr_3y,
        "profit_cagr_3y": profit_cagr_3y,
        "promoter_pct": promo_now,
        "promoter_prev_pct": promo_prev,
        "fii_pct": fii_now,
        "dii_pct": dii_now,
    }


def evaluate_fundamental_verdict(d: dict) -> dict:
    """
    8-Parameter Weighted Fundamental Analysis Framework (100% total):
      01 Business quality       (15%)
      02 Sales & revenue growth (10%)
      03 Profitability          (15%)
      04 Financial health       (15%)
      05 Cash flow              (15%)
      06 Management quality     (10%)
      07 Valuation              (15%)
      08 Future growth & risks  ( 5%)
    """
    if not d or not d.get("ok"):
        return {
            "verdict": "Unavailable", "valuation_label": "Unknown",
            "debt_label": "Unknown", "score": 0, "pros": [], "cons": [], "pillars": []
        }

    pros, cons = [], []
    pe = d.get("pe")
    peer_pe = d.get("peer_median_pe")
    pb = d.get("pb")
    peg = d.get("peg")
    roce = d.get("roce")
    roe = d.get("roe")
    opm = d.get("latest_opm_pct")
    de = d.get("debt_to_equity")
    debt_trend = d.get("debt_trend")
    int_cov = d.get("interest_coverage")
    cfo = d.get("latest_cfo_cr")
    cfo_series = d.get("cfo_series") or []
    profit = d.get("latest_profit_cr")
    sales_g = d.get("sales_cagr_3y")
    profit_g = d.get("profit_cagr_3y")
    promo = d.get("promoter_pct")
    promo_prev = d.get("promoter_prev_pct")
    mcap = d.get("mcap_cr")

    # 01 Business Quality (15%)
    p1 = 7.5
    if mcap and mcap >= 20000:
        p1 += 4.0
    elif mcap and mcap >= 5000:
        p1 += 2.5
    if opm is not None and opm >= 18:
        p1 += 3.5
    elif opm is not None and opm >= 10:
        p1 += 2.0
    p1 = round(min(15.0, p1), 1)
    p1_detail = f"MCap ₹{mcap:,.0f} Cr" if mcap else "MCap N/A"
    if opm is not None:
        p1_detail += f" · OPM {opm:.1f}%"

    # 02 Sales & Revenue Growth (10%)
    if sales_g is None:
        p2, p2_detail = 5.0, "3Y Sales CAGR N/A"
    elif sales_g >= 20:
        p2, p2_detail = 10.0, f"Strong 3Y Sales CAGR {sales_g:.1f}%"
        pros.append(p2_detail)
    elif sales_g >= 12:
        p2, p2_detail = 7.5, f"Steady 3Y Sales CAGR {sales_g:.1f}%"
    elif sales_g >= 5:
        p2, p2_detail = 4.5, f"Modest 3Y Sales CAGR {sales_g:.1f}%"
    else:
        p2, p2_detail = 2.0, f"Weak 3Y Sales CAGR {sales_g:.1f}%"
        cons.append(p2_detail)

    # 03 Profitability (15% - OPM, Net Profit, ROE/ROCE)
    p3 = 0.0
    if profit is not None and profit <= 0:
        p3 = 1.0
        p3_detail = f"Loss-making (PAT ₹{profit:,.0f} Cr)"
        cons.append(p3_detail)
    else:
        if roce is not None:
            p3 += 9.0 if roce >= 20 else (6.5 if roce >= 14 else (4.0 if roce >= 10 else 2.0))
        else:
            p3 += 4.5
        if roe is not None:
            p3 += 4.0 if roe >= 18 else (2.5 if roe >= 12 else 1.0)
        else:
            p3 += 2.0
        if opm is not None and opm >= 15:
            p3 += 2.0
        p3 = round(min(15.0, p3), 1)
        p3_detail = f"ROCE {roce or 0:.1f}% · ROE {roe or 0:.1f}% · OPM {opm or 0:.1f}%"
        if roce is not None and roce >= 20:
            pros.append(f"Strong capital efficiency: {p3_detail}")
        elif roce is not None and roce < 12:
            cons.append(f"Sub-par ROCE of {roce:.1f}% (< 12%).")

    # 04 Financial Health (15% - Debt/Equity, Debt Trend, Interest Coverage)
    if de is None:
        debt_label, p4 = "⚪ N/A", 7.5
    elif de <= 0.15:
        debt_label, p4 = "🟢 Virtually Debt-Free", 14.0
        pros.append(f"Clean balance sheet (Debt/Equity {de:.2f}).")
    elif de <= 0.60:
        debt_label, p4 = "🟢 Comfortable Debt", 11.0
        pros.append(f"Manageable Debt/Equity of {de:.2f}.")
    elif de <= 1.20:
        debt_label, p4 = "🟠 Moderate Leverage", 6.5
        cons.append(f"Moderate Debt/Equity of {de:.2f} (Borrowings ₹{d.get('latest_debt_cr', 0):,.0f} Cr).")
    else:
        debt_label, p4 = "🔴 High Debt Risk", 2.0
        cons.append(f"Heavy Debt/Equity of {de:.2f} (Borrowings ₹{d.get('latest_debt_cr', 0):,.0f} Cr).")

    if debt_trend == "Decreasing" and d.get("prev_debt_cr"):
        p4 = min(15.0, p4 + 1.0)
        pros.append("Debt is actively decreasing YoY.")
    elif debt_trend == "Increasing" and de is not None and de > 0.5:
        p4 = max(0.0, p4 - 1.5)
        cons.append("Borrowings increased >10% YoY.")
    if int_cov is not None and int_cov < 2.0:
        p4 = max(0.0, p4 - 2.0)
        cons.append(f"Low Interest Coverage ({int_cov:.1f}x).")
    p4 = round(p4, 1)
    p4_detail = f"D/E {de:.2f}" if de is not None else "D/E N/A"
    if int_cov is not None:
        p4_detail += f" · Int Cov {int_cov:.1f}x"
    if debt_trend:
        p4_detail += f" · {debt_trend}"

    # 05 Cash Flow (15% - CFO vs Net Profit)
    if cfo is None or profit is None:
        p5, p5_detail = 7.5, "CFO data N/A"
    elif profit > 0 and cfo <= 0:
        p5, p5_detail = 1.5, f"Negative CFO (₹{cfo:,.0f} Cr) vs PAT ₹{profit:,.0f} Cr"
        cons.append(p5_detail)
    elif profit > 0 and cfo >= profit * 0.9:
        p5, p5_detail = 14.5, f"Strong cash conversion (CFO ₹{cfo:,.0f} vs PAT ₹{profit:,.0f} Cr)"
        pros.append(p5_detail)
    elif profit > 0 and cfo >= profit * 0.6:
        p5, p5_detail = 10.5, f"Decent CFO ₹{cfo:,.0f} Cr vs PAT ₹{profit:,.0f} Cr"
    else:
        p5, p5_detail = 6.0, f"Weak cash conversion (CFO ₹{cfo:,.0f} vs PAT ₹{profit:,.0f} Cr)"
    if cfo_series and all(x > 0 for x in cfo_series) and len(cfo_series) >= 3:
        p5 = min(15.0, round(p5 + 0.5, 1))

    # 06 Management Quality (10% - Promoter holding, stake trend, ROCE allocation)
    p6 = 5.0
    if promo is not None:
        if promo >= 50:
            p6 += 3.0
            pros.append(f"Strong promoter holding ({promo:.1f}%).")
        elif promo >= 35:
            p6 += 2.0
        elif promo < 25:
            p6 -= 1.5
            cons.append(f"Low promoter holding ({promo:.1f}%).")
        if promo_prev is not None and promo < promo_prev - 1.5:
            p6 -= 2.0
            cons.append(f"Promoter stake trimmed ({promo_prev:.1f}% → {promo:.1f}%).")
    if roce is not None and roce >= 18:
        p6 += 2.0
    p6 = round(max(0.0, min(10.0, p6)), 1)
    p6_detail = f"Promoter {promo:.1f}%" if promo is not None else "Promoter N/A"

    # 07 Valuation (15% - P/E vs Peer Median, PEG, P/B)
    if profit is not None and profit <= 0:
        valuation_label, p7 = "🔴 Loss-Making", 2.0
    elif pe is None:
        valuation_label, p7 = "⚪ P/E N/A", 7.5
    else:
        vs_peer = f" vs Peer {peer_pe:.1f}" if peer_pe else ""
        if peer_pe and pe > peer_pe * 1.45 and pe > 35:
            valuation_label, p7 = "🔴 Overvalued vs Peers", 3.5
            cons.append(f"Expensive P/E {pe:.1f}{vs_peer} — priced for perfection.")
        elif pe > 55:
            valuation_label, p7 = "🔴 Very Expensive (P/E > 55)", 3.0
            cons.append(f"High P/E {pe:.1f}{vs_peer} — de-rating risk.")
        elif pe > 35 and (not profit_g or profit_g < 20):
            valuation_label, p7 = "🟠 Richly Valued", 6.5
            cons.append(f"Elevated P/E {pe:.1f}{vs_peer} vs growth.")
        elif (peer_pe and pe <= peer_pe * 0.85) or pe <= 18:
            valuation_label, p7 = "🟢 Attractively Valued", 14.0
            pros.append(f"Attractive P/E {pe:.1f}{vs_peer}.")
        else:
            valuation_label, p7 = "🟡 Fairly Valued", 10.5
            pros.append(f"Reasonable P/E {pe:.1f}{vs_peer}.")
        if peg is not None and peg <= 1.2:
            p7 = min(15.0, p7 + 1.0)
            pros.append(f"Favorable PEG ({peg:.2f}).")
        elif peg is not None and peg > 2.5:
            p7 = max(0.0, p7 - 1.5)
            cons.append(f"High PEG ({peg:.2f}).")
    if pb is not None and pb > 10.0:
        cons.append(f"High Price-to-Book ({pb:.1f}x).")
    p7 = round(p7, 1)
    p7_detail = f"P/E {pe:.1f}" if pe else "P/E N/A"
    if peer_pe:
        p7_detail += f" (Peer {peer_pe:.1f})"
    if pb:
        p7_detail += f" · P/B {pb:.1f}x"

    # 08 Future Growth & Risks (5% - 3Y Profit CAGR)
    if profit_g is None:
        p8, p8_detail = 2.5, "3Y Profit CAGR N/A"
    elif profit_g >= 20:
        p8, p8_detail = 5.0, f"Strong 3Y Profit CAGR {profit_g:.1f}%"
        pros.append(p8_detail)
    elif profit_g >= 10:
        p8, p8_detail = 3.5, f"Healthy 3Y Profit CAGR {profit_g:.1f}%"
    else:
        p8, p8_detail = 1.5, f"Slow 3Y Profit CAGR {profit_g:.1f}%"
        cons.append(p8_detail)

    pillars = [
        {"num": "01", "name": "Business quality", "desc": "What the company does, scale & margin moat", "weight": 15, "score": p1, "detail": p1_detail},
        {"num": "02", "name": "Sales & revenue growth", "desc": "Consistent top-line expansion (3Y CAGR)", "weight": 10, "score": p2, "detail": p2_detail},
        {"num": "03", "name": "Profitability", "desc": "Operating margins, net profit & ROE/ROCE", "weight": 15, "score": p3, "detail": p3_detail},
        {"num": "04", "name": "Financial health", "desc": "Debt, interest coverage & balance sheet strength", "weight": 15, "score": p4, "detail": p4_detail},
        {"num": "05", "name": "Cash flow", "desc": "Reported profits converting into real cash", "weight": 15, "score": p5, "detail": p5_detail},
        {"num": "06", "name": "Management quality", "desc": "Promoter holding, governance & capital allocation", "weight": 10, "score": p6, "detail": p6_detail},
        {"num": "07", "name": "Valuation", "desc": "P/E vs peers, P/B & PEG reasonableness", "weight": 15, "score": p7, "detail": p7_detail},
        {"num": "08", "name": "Future growth & risks", "desc": "Profit compounding trajectory & key threats", "weight": 5, "score": p8, "detail": p8_detail},
    ]

    score = int(round(sum(p["score"] for p in pillars)))
    score = max(0, min(100, score))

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
        "pillars": pillars,
    }
