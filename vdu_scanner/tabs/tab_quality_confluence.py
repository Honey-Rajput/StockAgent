"""
tab_quality_confluence.py
Top Screener Audit Score + Multi-Tab Technical Confluence tab.
Unlike Top 10 Confluence (which ranks purely by technical signals first), this tab
combines Screener.in Fundamental Audit Scores (ROCE, P/E, D/E, 8-Pillar Score) with
multi-tab technical confluence to surface fundamentally strong swing leaders.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from tabs.tab_top_confluence import (
    _CACHE_DATA_KEY,
    _audit_symbols_batch,
    _render_confluence_table,
    _run_universe_confluence_collection,
    compute_confluence_candidates,
    get_shared_screener_cache,
)


def rank_quality_confluence_candidates(
    tech_rows: list[dict],
    screener_cache: dict[str, dict],
    *,
    min_fund_score: int = 65,
    min_roce: float = 10.0,
    max_pe: float = 0.0,
    debt_free_only: bool = False,
    sort_by: str = "🏆 Combined Quality + Tech Score ↓",
) -> list[dict]:
    """
    Filter multi-tab technical candidates by audited Screener.in quality metrics and rank
    by Fundamental + Technical Confluence (pure function for UI & unit tests).
    """
    qualified: list[dict] = []

    for r in tech_rows or []:
        sym = r["symbol"]
        audit = (screener_cache or {}).get(sym)
        if not audit or not audit.get("ok"):
            continue

        fund_score = int(audit.get("score") or 0)
        roce = audit.get("roce")
        pe = audit.get("pe")
        de = audit.get("de")

        if fund_score < min_fund_score:
            continue
        if min_roce > 0 and (roce is None or float(roce) < min_roce):
            continue
        if max_pe > 0 and (pe is None or float(pe) <= 0 or float(pe) > max_pe):
            continue
        if debt_free_only and de is not None and float(de) > 0.5:
            continue

        tech_sc = float(r.get("conf_score") or 0.0)
        blended = round(0.55 * fund_score + 0.45 * tech_sc, 1)

        roce_txt = f"ROCE {float(roce):.1f}%" if roce is not None else "ROCE -"
        pe_txt = f"P/E {float(pe):.1f}" if pe is not None else "P/E -"
        de_txt = f"D/E {float(de):.2f}" if de is not None else "D/E -"

        row = dict(r)
        row["fund_score"] = fund_score
        row["roce"] = float(roce) if roce is not None else None
        row["pe"] = float(pe) if pe is not None else None
        row["de"] = float(de) if de is not None else None
        row["blended_score"] = blended
        row["reason"] = f"Audit {fund_score}/100 ({roce_txt}, {pe_txt}, {de_txt}) · {r.get('reason', '')}"
        qualified.append(row)

    if sort_by == "🟢 Highest Screener Audit Score ↓":
        qualified.sort(key=lambda x: (x["fund_score"], x["conf_score"]), reverse=True)
    elif sort_by == "💎 Highest ROCE % ↓":
        qualified.sort(key=lambda x: (x["roce"] if x["roce"] is not None else -999.0, x["fund_score"]), reverse=True)
    elif sort_by == "⚖️ Lowest P/E ↑":
        qualified.sort(key=lambda x: (x["pe"] if (x["pe"] is not None and x["pe"] > 0) else 9999.0, -x["fund_score"]))
    elif sort_by == "🛡️ Tightest Stop-Loss (Risk % ↑)":
        qualified.sort(key=lambda x: (x["risk_pct"], -x["blended_score"]))
    else:
        qualified.sort(key=lambda x: (x["blended_score"], x["fund_score"], x["conf_score"]), reverse=True)

    for idx, row in enumerate(qualified, 1):
        row["rank"] = idx
    return qualified


def render() -> None:
    st.markdown("### 💎 Top Screener Audit + Multi-Tab Confluence Picks")
    st.markdown(
        "<p style='font-size:0.9rem;color:#94a3b8;margin-top:-6px;'>"
        "Filters out low-audit-score setups and ranks only <b>high Screener.in Audit Score</b> stocks "
        "(<code>Fund ≥ 65/100</code>, healthy ROCE &amp; manageable debt) that simultaneously carry "
        "<b>multi-tab technical confluence</b>."
        "</p>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5, c6 = st.columns([1.0, 1.3, 1.2, 1.2, 1.9, 1.3])
    with c1:
        top_n = st.selectbox("Top N:", [10, 15, 20, 30, 50], index=1, key="qc_topn")
    with c2:
        min_fund = st.slider("Min Screener Score:", min_value=40, max_value=90, value=65, step=5, key="qc_min_fund")
    with c3:
        min_roce = st.selectbox("Min ROCE %:", [0.0, 10.0, 12.0, 15.0, 20.0, 25.0], index=1, key="qc_roce")
    with c4:
        max_pe = st.selectbox("Max P/E (0=All):", [0.0, 25.0, 35.0, 50.0, 75.0, 100.0], index=0, key="qc_pe")
    with c5:
        sort_by = st.selectbox(
            "Rank By:",
            [
                "🏆 Combined Quality + Tech Score ↓",
                "🟢 Highest Screener Audit Score ↓",
                "💎 Highest ROCE % ↓",
                "⚖️ Lowest P/E ↑",
                "🛡️ Tightest Stop-Loss (Risk % ↑)",
            ],
            key="qc_sort",
        )
    with c6:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        refresh_px = st.button("🔄 Refresh Prices", key="qc_refresh_px", use_container_width=True)

    r2_1, r2_2, r2_3, r2_4, r2_5 = st.columns([1.3, 1.3, 1.8, 1.4, 2.0])
    with r2_1:
        max_off_1m = st.slider("Max Off 1M High %:", min_value=2, max_value=35, value=15, step=1, key="qc_off1m")
    with r2_2:
        max_risk_pct = st.slider("Max SL Risk %:", min_value=5, max_value=40, value=22, step=1, key="qc_risk")
    with r2_3:
        search_q = st.text_input("🔍 Filter Symbol / Sector / Tab:", "", placeholder="e.g. BEL, EICHER, Sqz Fired...", key="qc_search").strip().upper()
    with r2_4:
        debt_free_only = st.checkbox("Low Debt Only (D/E ≤ 0.5)", value=False, key="qc_debt_free")
        audit_pool_n = st.selectbox("Audit Pool:", [25, 40, 60], index=1, key="qc_pool_n")
    with r2_5:
        st.markdown("<div style='height:20px;'></div>", unsafe_allow_html=True)
        run_pool_audit = st.button(f"🔍 Audit Top {audit_pool_n} Tech Pool on Screener.in", type="primary", key="qc_audit_pool_btn", use_container_width=True)

    if refresh_px or _CACHE_DATA_KEY not in st.session_state:
        with st.spinner("Syncing latest prices & aggregating multi-tab technical candidates..."):
            st.session_state[_CACHE_DATA_KEY] = _run_universe_confluence_collection(force_refresh=refresh_px)

    bundle = st.session_state.get(_CACHE_DATA_KEY, {})
    if not bundle:
        st.warning("No OHLCV universe data available yet.")
        return

    tech_pool = compute_confluence_candidates(
        vol_sqz_rows=bundle.get("vol_sqz_rows", {}),
        atlas_rows=bundle.get("atlas_rows", {}),
        swing_rows=bundle.get("swing_rows", {}),
        mb_rows=bundle.get("mb_rows", {}),
        db_hits=bundle.get("db_hits", {}),
        bulk_ohlcv=bundle.get("bulk_ohlcv", {}),
        min_price=50.0,
        min_avg_tv_cr=3.0,
        max_off_1m_high=float(max_off_1m),
        max_risk_pct=float(max_risk_pct),
    )

    screener_cache = get_shared_screener_cache()

    # Reuse any results already scanned via the Screener Check batch scanner in this session
    for sk, sval in list(st.session_state.items()):
        if sk.startswith("batch_scan_") and isinstance(sval, list):
            for item in sval:
                if isinstance(item, dict) and item.get("Symbol"):
                    sym_k = str(item["Symbol"]).strip().upper()
                    if sym_k not in screener_cache or not screener_cache[sym_k].get("ok"):
                        screener_cache[sym_k] = {
                            "ok": True,
                            "score": item.get("Score"),
                            "verdict": item.get("Verdict"),
                            "pe": item.get("P/E"),
                            "de": item.get("D/E"),
                            "roce": item.get("ROCE %"),
                            "sales_3y": item.get("Sales CAGR 3Y"),
                            "pat_3y": item.get("PAT CAGR 3Y"),
                        }

    if run_pool_audit and tech_pool:
        target_syms = [r["symbol"] for r in tech_pool[: int(audit_pool_n)]]
        with st.spinner(f"Auditing top {len(target_syms)} multi-tab setups live on Screener.in..."):
            _audit_symbols_batch(target_syms, screener_cache, force_refresh=True, persist=True)

    quality_rows = rank_quality_confluence_candidates(
        tech_pool,
        screener_cache,
        min_fund_score=int(min_fund),
        min_roce=float(min_roce),
        max_pe=float(max_pe),
        debt_free_only=bool(debt_free_only),
        sort_by=sort_by,
    )

    if search_q:
        quality_rows = [
            r for r in quality_rows
            if search_q in r["symbol"]
            or search_q in str(r.get("sector", "")).upper()
            or search_q in str(r.get("tabs_str", "")).upper()
        ]
        for idx, r in enumerate(quality_rows, 1):
            r["rank"] = idx

    disp = quality_rows[: int(top_n)]

    audited_in_pool = sum(1 for r in tech_pool if (screener_cache.get(r["symbol"]) or {}).get("ok"))
    avg_fund = round(float(pd.Series([r["fund_score"] for r in disp]).mean()), 1) if disp else 0.0
    med_risk = round(float(pd.Series([r["risk_pct"] for r in disp]).median()), 1) if disp else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Quality + Tech Passed", len(quality_rows), f"of {audited_in_pool} audited in {len(tech_pool)} tech pool")
    k2.metric("Showing Picks", len(disp), f"Min Audit ≥ {min_fund}/100")
    k3.metric("Avg Screener Score", f"{avg_fund:.1f}/100" if disp else "—", f"ROCE ≥ {min_roce:.0f}%")
    k4.metric("Median SL Risk", f"-{med_risk:.1f}%" if disp else "—", f"Cap ≤ -{max_risk_pct}%")

    if not disp:
        st.info(
            f"No audited stocks currently meet Score ≥ {min_fund}, ROCE ≥ {min_roce}%, Off 1M High ≤ {max_off_1m}%. "
            "Click **🔍 Audit Top Tech Pool on Screener.in** above or relax Min Screener Score / ROCE."
        )
        return

    e1, e2, _ = st.columns([1.6, 2.0, 5.0])
    with e1:
        export_rows = [
            {
                "Rank": r["rank"],
                "Blended Score": r["blended_score"],
                "Screener Score": r["fund_score"],
                "Tech Score": r["conf_score"],
                "Symbol": r["symbol"],
                "Sector": r["sector"],
                "CMP": r["cmp"],
                "Stop Loss": r["sl"],
                "Risk %": r["risk_pct"],
                "Target +20%": r["target_20"],
                "Target +30%": r["target_30"],
                "P/E": r.get("pe"),
                "ROCE %": r.get("roce"),
                "D/E": r.get("de"),
                "1M %": r["ret_1m"],
                "3M %": r["ret_3m"],
                "RS vs Nifty %": r["rs_nifty"],
                "Squeeze": r["sqz_display"],
                "Tabs Matched": r["tabs_str"],
                "Why Selected": r["reason"],
            }
            for r in disp
        ]
        st.download_button(
            "📥 Export CSV",
            pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8"),
            file_name="quality_confluence_picks.csv",
            mime="text/csv",
            key="qc_csv",
        )
    with e2:
        st.download_button(
            "📋 TradingView List (.txt)",
            ",".join(f"NSE:{r['symbol']}" for r in disp).encode("utf-8"),
            file_name="quality_confluence_picks_tv.txt",
            mime="text/plain",
            key="qc_tv_export",
        )

    _render_confluence_table(disp, screener_cache, score_key="blended_score", score_label="Quality+Tech")
