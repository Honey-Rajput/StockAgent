"""
tab_screener_check.py
Two-section Screener.in tab:
  1. Single-stock fundamental & valuation check (manual entry).
  2. 🏆 Fundamentally Good Stocks — auto batch-scanner across curated NSE universe.
"""

import io
import datetime
import streamlit as st
import pandas as pd

from screener_analyzer import fetch_screener_data, evaluate_fundamental_verdict
from screener_batch_scanner import (
    run_batch_scan,
    CURATED_NSE_STOCKS,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _score_color(score: int) -> str:
    if score >= 80:
        return "#00e676"
    if score >= 65:
        return "#fbbf24"
    return "#ef4444"


def _verdict_color(verdict: str) -> str:
    if verdict.startswith("🟢"):
        return "#00e676"
    if verdict.startswith("🟡"):
        return "#fbbf24"
    if verdict.startswith("🟠"):
        return "#f97316"
    return "#ef4444"


def _fmt(val, fmt=".1f", fallback="—") -> str:
    if val is None:
        return fallback
    try:
        return format(val, fmt)
    except (TypeError, ValueError):
        return fallback


# ---------------------------------------------------------------------------
# Section 1 — Single-stock check
# ---------------------------------------------------------------------------

def _render_single_stock_check() -> None:
    st.markdown("### 🔍 Screener.in Fundamental & Valuation Check")
    st.markdown(
        "<p style='font-size:0.9rem;color:#94a3b8;margin-top:-6px;'>"
        "Enter any NSE stock symbol to fetch live numbers from <b>Screener.in</b> and get an honest check on "
        "<b>Valuation (Overvalued vs Fair)</b>, <b>Debt</b>, <b>ROCE/ROE</b>, <b>Cash Flow</b>, and <b>Promoter Holding</b>."
        "</p>",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([3, 1.2])
    with c1:
        sym_input = st.text_input(
            "Enter NSE Stock Symbol:",
            value=st.session_state.get("sc_last_sym", "RELIANCE"),
            placeholder="e.g. RELIANCE, TCS, WELSPUNLIV, TRENT, BEL...",
            key="sc_symbol_input",
        ).strip().upper()
    with c2:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        run_btn = st.button("🔍 Check on Screener.in", type="primary", use_container_width=True, key="sc_run_btn")

    cache_key = f"sc_data_{sym_input}"
    if run_btn or (sym_input and cache_key not in st.session_state and sym_input == "RELIANCE"):
        st.session_state["sc_last_sym"] = sym_input
        with st.spinner(f"Fetching {sym_input} fundamentals from Screener.in..."):
            st.session_state[cache_key] = fetch_screener_data(sym_input)

    data = st.session_state.get(cache_key)
    if not data:
        st.info("Enter a stock symbol above and click **Check on Screener.in**.")
        return

    if not data.get("ok"):
        st.error(data.get("error", "Failed to fetch Screener.in data."))
        return

    audit = evaluate_fundamental_verdict(data)

    # Verdict Banner
    v_text = audit["verdict"]
    v_col = _verdict_color(v_text)
    st.markdown(
        f'<div style="background:rgba(15,23,42,0.9);border:1px solid {v_col};border-radius:10px;padding:14px 18px;margin:10px 0;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">'
        f'<div><span style="font-size:0.75rem;color:#94a3b8;text-transform:uppercase;">{data["company_name"]} ({data["symbol"]} · {data["mode"]})</span>'
        f'<h3 style="margin:2px 0 0 0;color:{v_col};">{v_text}</h3></div>'
        f'<div style="text-align:right;">'
        f'<span style="font-size:0.75rem;color:#94a3b8;">Fundamental Score</span>'
        f'<h3 style="margin:0;color:{v_col};">{audit["score"]} / 100</h3>'
        f'<a href="{data["url"]}" target="_blank" style="font-size:0.78rem;color:#38bdf8;">Open on Screener.in ↗</a>'
        f'</div></div></div>',
        unsafe_allow_html=True,
    )

    # Key Metric Cards
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("CMP / MCap", f"₹{data['cmp']:,.1f}" if data["cmp"] else "—", f"₹{data['mcap_cr']:,.0f} Cr" if data["mcap_cr"] else None)
    m2.metric("Stock P/E", f"{data['pe']:.1f}" if data["pe"] else "—", f"Peer Med: {data['peer_median_pe']:.1f}" if data["peer_median_pe"] else audit["valuation_label"])
    m3.metric("Debt / Equity", f"{data['debt_to_equity']:.2f}" if data["debt_to_equity"] is not None else "—", audit["debt_label"])
    m4.metric("ROCE / ROE", f"{data['roce']:.1f}%" if data["roce"] is not None else "—", f"ROE: {data['roe']:.1f}%" if data["roe"] is not None else None)
    m5.metric("P/B & PEG", f"{data['pb']:.1f}x" if data["pb"] else "—", f"PEG: {data['peg']:.2f}" if data["peg"] else None)

    # 8-Parameter Pillars
    if data.get("about"):
        st.caption(f"🏢 **Business:** {data['about'][:320]}{'...' if len(data['about']) > 320 else ''}")

    pillars = audit.get("pillars", [])
    if pillars:
        st.markdown("#### 📐 Fundamental Analysis Framework (8 Weighted Parameters)")
        p_rows = []
        for p in pillars:
            pct = int(round((p["score"] / p["weight"]) * 100)) if p["weight"] > 0 else 0
            bar_col = "#00e676" if pct >= 70 else ("#fbbf24" if pct >= 45 else "#ef4444")
            p_rows.append(
                f'<div style="margin-bottom:10px;">'
                f'<div style="display:flex;justify-content:space-between;align-items:baseline;">'
                f'<div><span style="color:#64748b;font-weight:700;margin-right:8px;">{p["num"]}</span>'
                f'<b style="color:#f8fafc;">{p["name"]}</b>'
                f'<span style="color:#94a3b8;font-size:0.78rem;margin-left:8px;">— {p["detail"]}</span></div>'
                f'<div style="font-size:0.82rem;font-weight:700;color:{bar_col};">{p["score"]} / {p["weight"]}%</div>'
                f'</div>'
                f'<div style="font-size:0.74rem;color:#64748b;margin:1px 0 4px 26px;">{p["desc"]}</div>'
                f'<div style="background:#1e293b;border-radius:4px;height:6px;margin-left:26px;overflow:hidden;">'
                f'<div style="background:{bar_col};width:{pct}%;height:6px;border-radius:4px;"></div>'
                f'</div></div>'
            )
        st.markdown(
            f'<div style="background:rgba(15,23,42,0.85);border:1px solid rgba(255,255,255,0.08);border-radius:10px;padding:14px 18px;margin-bottom:14px;">'
            f'{"".join(p_rows)}</div>',
            unsafe_allow_html=True,
        )

    # Pros / Cons
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("#### ✅ Positives / Strengths")
        if audit["pros"]:
            for p in audit["pros"]:
                st.markdown(f"- {p}")
        else:
            st.caption("No standout fundamental strengths flagged.")

    with col_r:
        st.markdown("#### ⚠️ Red Flags / Honest Risks")
        if audit["cons"]:
            for c in audit["cons"]:
                st.markdown(f"- {c}")
        else:
            st.caption("No major fundamental red flags detected.")

    st.markdown("---")
    st.markdown("#### 📊 Financial Snapshot (Screener.in)")
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Borrowings (Debt)", f"₹{data['latest_debt_cr']:,.0f} Cr" if data["latest_debt_cr"] is not None else "—", data["debt_trend"])
    f2.metric("Latest Sales / Profit", f"₹{data['latest_sales_cr']:,.0f} Cr" if data["latest_sales_cr"] is not None else "—", f"PAT: ₹{data['latest_profit_cr']:,.0f} Cr" if data["latest_profit_cr"] is not None else None)
    f3.metric("Operating Cash Flow", f"₹{data['latest_cfo_cr']:,.0f} Cr" if data["latest_cfo_cr"] is not None else "—", f"OPM: {data['latest_opm_pct']:.1f}%" if data["latest_opm_pct"] is not None else None)
    f4.metric("Promoter / FII / DII", f"{data['promoter_pct']:.1f}%" if data["promoter_pct"] is not None else "—", f"FII {data['fii_pct'] or 0:.1f}% · DII {data['dii_pct'] or 0:.1f}%")


# ---------------------------------------------------------------------------
# Section 2 — Batch Fundamental Scanner
# ---------------------------------------------------------------------------

def _build_html_table(rows: list[dict]) -> str:
    """Build a styled HTML table for the results with score colour-coding."""
    th_style = (
        "padding:7px 10px;text-align:left;font-size:0.76rem;"
        "color:#94a3b8;font-weight:600;white-space:nowrap;"
        "border-bottom:1px solid #334155;"
    )
    td_base = "padding:6px 10px;font-size:0.78rem;white-space:nowrap;border-bottom:1px solid #1e293b;"

    headers = [
        "Rank", "Symbol", "Company", "Score", "Verdict",
        "P/E", "P/B", "D/E", "ROCE %", "ROE %",
        "OPM %", "Sales CAGR 3Y", "PAT CAGR 3Y", "Promoter %",
        "MCap Cr", "CMP", "Chart",
    ]
    head_html = "".join(f"<th style='{th_style}'>{h}</th>" for h in headers)

    body_rows = []
    for rank, r in enumerate(rows, start=1):
        sc = r.get("Score", 0)
        sc_col = _score_color(sc)
        v_col = _verdict_color(r.get("Verdict", ""))
        sym = r.get("Symbol", "")
        url = r.get("URL", f"https://www.screener.in/company/{sym}/")
        tv_url = f"https://www.tradingview.com/chart/?symbol=NSE%3A{sym}"

        def td(val, fmt=".1f", extra_style="") -> str:
            display = _fmt(val, fmt)
            return f"<td style='{td_base}{extra_style}'>{display}</td>"

        cells = (
            f"<td style='{td_base}font-weight:700;color:#94a3b8;'>{rank}</td>"
            f"<td style='{td_base}font-weight:700;'>"
            f"  <a href='{url}' target='_blank' style='color:#38bdf8;text-decoration:none;'>{sym}</a>"
            f"</td>"
            f"<td style='{td_base}color:#e2e8f0;max-width:160px;overflow:hidden;text-overflow:ellipsis;'>{r.get('Company', '')[:28]}</td>"
            f"<td style='{td_base}font-weight:700;color:{sc_col};font-size:0.9rem;'>{sc}</td>"
            f"<td style='{td_base}color:{v_col};font-size:0.73rem;max-width:200px;overflow:hidden;text-overflow:ellipsis;'>{r.get('Verdict','')}</td>"
            + td(r.get("P/E"), ".1f")
            + td(r.get("P/B"), ".1f")
            + td(r.get("D/E"), ".2f")
            + td(r.get("ROCE %"), ".1f")
            + td(r.get("ROE %"), ".1f")
            + td(r.get("OPM %"), ".1f")
            + td(r.get("Sales CAGR 3Y"), ".1f")
            + td(r.get("PAT CAGR 3Y"), ".1f")
            + td(r.get("Promoter %"), ".1f")
            + td(r.get("MCap Cr"), ",.0f")
            + td(r.get("CMP"), ",.2f")
            + f"<td style='{td_base}'>"
              f"<a href='{tv_url}' target='_blank' style='color:#a78bfa;font-size:0.74rem;'>📈 Chart</a>"
              f"</td>"
        )
        body_rows.append(f"<tr>{cells}</tr>")

    return (
        "<div style='overflow-x:auto;border-radius:8px;border:1px solid #1e293b;'>"
        "<table style='border-collapse:collapse;width:100%;background:#0f172a;'>"
        f"<thead><tr>{head_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def _render_batch_scanner() -> None:
    st.markdown("---")
    st.markdown("### 🏆 Fundamentally Good Stocks — Auto Scanner")
    st.markdown(
        "<p style='font-size:0.9rem;color:#94a3b8;margin-top:-6px;'>"
        f"Batch-scans <b>{len(CURATED_NSE_STOCKS)} curated NSE stocks</b> (Nifty 50 + Next 50 + quality mid-caps) "
        "against the 8-parameter fundamental framework. "
        "Rate-limited at ~1 request / 1.5 s — a full scan takes <b>~3–4 minutes</b>. "
        "Results are cached for the trading day."
        "</p>",
        unsafe_allow_html=True,
    )

    # --- Filters ---
    fc1, fc2, fc3, fc4 = st.columns([1.5, 1.5, 1.5, 1.2])
    with fc1:
        min_score = st.slider("Min Fundamental Score", 0, 100, 65, 5, key="bs_min_score")
    with fc2:
        min_roce = st.number_input("Min ROCE %  (0 = any)", min_value=0.0, max_value=50.0, value=12.0, step=1.0, key="bs_min_roce")
    with fc3:
        max_pe = st.number_input("Max P/E  (0 = any)", min_value=0.0, max_value=200.0, value=0.0, step=5.0, key="bs_max_pe")
    with fc4:
        debt_free = st.checkbox("Debt-Free / Low Debt Only  (D/E ≤ 0.5)", value=False, key="bs_debt_free")

    # Cache key: date + filter combo so it auto-expires each day
    today = datetime.date.today().isoformat()
    cache_key = f"batch_scan_{today}_{min_score}_{min_roce}_{max_pe}_{debt_free}"

    run_col, clear_col = st.columns([2, 1])
    with run_col:
        run_scan_btn = st.button(
            f"🚀 Run Full Fundamental Scan  ({len(CURATED_NSE_STOCKS)} stocks)",
            type="primary",
            use_container_width=True,
            key="bs_run_btn",
        )
    with clear_col:
        clear_btn = st.button("🗑️ Clear Cache", use_container_width=True, key="bs_clear_btn")

    if clear_btn:
        for k in list(st.session_state.keys()):
            if k.startswith("batch_scan_"):
                del st.session_state[k]
        st.success("Scan cache cleared.")
        st.rerun()

    if run_scan_btn:
        # Progress tracking via session_state
        progress_placeholder = st.empty()
        bar = st.progress(0, text="Starting scan…")

        results_accumulator: list[dict] = []

        def _progress(done: int, total: int, sym: str) -> None:
            pct = done / total
            bar.progress(pct, text=f"Scanning {sym}… ({done}/{total})")
            progress_placeholder.caption(f"⏳ {done}/{total} done — {sym}")

        with st.spinner("Scanning Screener.in… this takes ~3-4 minutes. Please wait."):
            results_accumulator = run_batch_scan(
                symbols=CURATED_NSE_STOCKS,
                min_score=min_score,
                min_roce=min_roce,
                debt_free_only=debt_free,
                max_pe=max_pe,
                sleep_between=1.5,
                max_workers=2,
                progress_callback=_progress,
            )

        bar.empty()
        progress_placeholder.empty()
        st.session_state[cache_key] = results_accumulator
        st.session_state["bs_last_cache_key"] = cache_key
        st.rerun()

    # Show cached results
    display_key = st.session_state.get("bs_last_cache_key", cache_key)
    results: list[dict] | None = st.session_state.get(display_key)

    if results is None:
        st.info(
            "👆 Click **Run Full Fundamental Scan** to screen all stocks. "
            "Results are cached for the day — subsequent filter changes will re-run only the filter step."
        )
        return

    if not results:
        st.warning(
            f"No stocks passed all filters (Score ≥ {min_score}, ROCE ≥ {min_roce}%, "
            f"{'D/E ≤ 0.5, ' if debt_free else ''}"
            f"{'P/E ≤ ' + str(max_pe) + ', ' if max_pe > 0 else ''}). "
            "Try relaxing the filters."
        )
        return

    # Score-band summary
    green = sum(1 for r in results if r["Score"] >= 80)
    amber = sum(1 for r in results if 65 <= r["Score"] < 80)
    red   = sum(1 for r in results if r["Score"] < 65)

    sb1, sb2, sb3, sb4 = st.columns(4)
    sb1.metric("✅ Total Passed", len(results))
    sb2.metric("🟢 Strong (≥ 80)", green)
    sb3.metric("🟡 Good (65–79)", amber)
    sb4.metric("🔴 Weak (< 65)", red)

    st.markdown(
        f"<p style='color:#64748b;font-size:0.82rem;'>"
        f"Showing <b>{len(results)}</b> fundamentally good stocks out of "
        f"<b>{len(CURATED_NSE_STOCKS)}</b> scanned — sorted by Score ↓"
        f"</p>",
        unsafe_allow_html=True,
    )

    # Colour-coded HTML table
    st.markdown(_build_html_table(results), unsafe_allow_html=True)

    # Download CSV
    df_export = pd.DataFrame(results).drop(columns=["URL"], errors="ignore")
    csv_buf = io.StringIO()
    df_export.to_csv(csv_buf, index=False)
    st.download_button(
        "⬇️ Download Results as CSV",
        data=csv_buf.getvalue(),
        file_name=f"fundamental_scan_{today}.csv",
        mime="text/csv",
        key="bs_download_csv",
    )

    # Disclaimer
    st.caption(
        "⚠️ Data sourced live from Screener.in. "
        "Scores are algorithmic — do your own due diligence before investing. "
        "Past fundamentals do not guarantee future performance."
    )


# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------

def render() -> None:
    _render_single_stock_check()
    _render_batch_scanner()
