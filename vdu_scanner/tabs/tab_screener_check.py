"""
tab_screener_check.py
Interactive Screener.in Fundamental & Valuation Check tab.
User enters any NSE stock symbol and gets an honest audit of Valuation (Overvalued vs Fair),
Debt / Balance Sheet, ROCE/ROE, Cash Flow quality, Growth, and Shareholding.
"""

import streamlit as st
from screener_analyzer import fetch_screener_data, evaluate_fundamental_verdict


def render():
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

    # Header + Verdict Banner
    v_text = audit["verdict"]
    v_col = "#00e676" if v_text.startswith("🟢") else ("#fbbf24" if v_text.startswith("🟡") else ("#f97316" if v_text.startswith("🟠") else "#ef4444"))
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

    # 8-Parameter Weighted Fundamental Analysis Framework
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

    # Detailed Breakdown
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
