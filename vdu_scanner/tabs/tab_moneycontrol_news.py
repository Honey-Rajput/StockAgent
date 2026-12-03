"""
tab_moneycontrol_news.py
Live Moneycontrol daily market & corporate events news section.
Scrapes Moneycontrol's live category pages (Markets, Stocks, Earnings, Economy, Companies, IPO)
with a Google News RSS fallback (`site:moneycontrol.com`) if direct HTML fetch is unavailable.
"""

from __future__ import annotations

import html as _html
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import requests
import streamlit as st

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}

MONEYCONTROL_FEEDS: dict[str, str] = {
    "📈 Markets": "https://www.moneycontrol.com/news/business/markets/",
    "📊 Stocks": "https://www.moneycontrol.com/news/business/stocks/",
    "💰 Earnings & Results": "https://www.moneycontrol.com/news/business/earnings/",
    "🏛️ Economy & Policy": "https://www.moneycontrol.com/news/business/economy/",
    "🏢 Companies": "https://www.moneycontrol.com/news/business/companies/",
    "🚀 IPO": "https://www.moneycontrol.com/news/business/ipo/",
}

_CARD_RE = re.compile(r'<li class="clearfix" id="newslist-\d+">(.*?)</li>', re.S)
_LINK_TITLE_RE = re.compile(r'<a[^>]+href="([^"]+)"[^>]*?(?:title="([^"]*)")?[^>]*>(.*?)</a>', re.S)
_H2_RE = re.compile(r"<h2[^>]*>(.*?)</h2>", re.S)
_P_RE = re.compile(r"<p>(.*?)</p>", re.S)
_IMG_RE = re.compile(r'(?:data-src|src)="(https://images\.moneycontrol\.com[^"]+)"', re.S)


def _clean_text(raw: str) -> str:
    if not raw:
        return ""
    no_tags = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", _html.unescape(no_tags)).strip()


def _detect_event_tag(title: str, summary: str) -> tuple[str, str]:
    """Classify headline into a concise event badge + border color."""
    txt = f"{title} {summary}".lower()
    if any(k in txt for k in ("rbi", "fed", "gdp", "inflation", "policy", "sebi", "budget", "tariff", "rate")):
        return "🏛️ Policy / Macro", "#38bdf8"
    if any(k in txt for k in ("q1", "q2", "q3", "q4", "profit", "revenue", "ebitda", "results", "earnings", "dividend")):
        return "💰 Earnings / Corp", "#00e676"
    if any(k in txt for k in ("ipo", "anchor", "listing", "allotment", "gmp")):
        return "🚀 IPO", "#c084fc"
    if any(k in txt for k in ("order", "deal", "acquir", "merger", "buyback", "contract", "stake", "capex")):
        return "📦 Deal / Order", "#fbbf24"
    if any(k in txt for k in ("fall", "plunge", "crash", "risk", "loss", "downgrade", "penalty", "probe")):
        return "⚠️ Risk / Move", "#ef4444"
    return "📰 Daily Market", "#94a3b8"


def parse_moneycontrol_html(html_text: str, category: str) -> list[dict]:
    """Parse Moneycontrol newslist-N cards from category HTML into normalized article dicts."""
    items: list[dict] = []
    seen_urls: set[str] = set()
    for block in _CARD_RE.findall(html_text or ""):
        link_m = _LINK_TITLE_RE.search(block)
        if not link_m:
            continue
        url = link_m.group(1).strip()
        if not url or url in seen_urls:
            continue

        h2_m = _H2_RE.search(block)
        title = _clean_text(h2_m.group(1)) if h2_m else _clean_text(link_m.group(2) or "")
        if not title:
            continue

        p_matches = [_clean_text(p) for p in _P_RE.findall(block)]
        summary = next((p for p in p_matches if p), "")
        img_m = _IMG_RE.search(block)
        image_url = img_m.group(1) if img_m else ""
        tag, tag_col = _detect_event_tag(title, summary)

        seen_urls.add(url)
        items.append({
            "title": title,
            "url": url,
            "summary": summary,
            "category": category,
            "event_tag": tag,
            "tag_color": tag_col,
            "published": "",
            "image_url": image_url,
        })
    return items


def _fetch_google_news_mc_fallback(limit: int = 25) -> list[dict]:
    """Fallback to Google News RSS filtered to site:moneycontrol.com if direct HTML fails."""
    url = "https://news.google.com/rss/search?q=site:moneycontrol.com+when:2d&hl=en-IN&gl=IN&ceid=IN:en"
    items: list[dict] = []
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=10)
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.text)
        for node in root.findall(".//item")[:limit]:
            title = _clean_text(node.findtext("title", ""))
            link = (node.findtext("link", "") or "").strip()
            pub = _clean_text(node.findtext("pubDate", ""))
            if not title or not link:
                continue
            tag, tag_col = _detect_event_tag(title, "")
            items.append({
                "title": title,
                "url": link,
                "summary": "",
                "category": "📰 Moneycontrol",
                "event_tag": tag,
                "tag_color": tag_col,
                "published": pub,
                "image_url": "",
            })
    except Exception:
        return []
    return items


@st.cache_data(ttl=600, show_spinner=False)
def fetch_moneycontrol_news(category: str = "🌐 All Daily Events (Combined)") -> list[dict]:
    """Fetch live Moneycontrol articles for one category or top 4 combined categories."""
    if category == "🌐 All Daily Events (Combined)":
        targets = [
            ("📈 Markets", MONEYCONTROL_FEEDS["📈 Markets"]),
            ("📊 Stocks", MONEYCONTROL_FEEDS["📊 Stocks"]),
            ("💰 Earnings & Results", MONEYCONTROL_FEEDS["💰 Earnings & Results"]),
            ("🏛️ Economy & Policy", MONEYCONTROL_FEEDS["🏛️ Economy & Policy"]),
        ]
    else:
        url = MONEYCONTROL_FEEDS.get(category, MONEYCONTROL_FEEDS["📈 Markets"])
        targets = [(category, url)]

    def _one(pair: tuple[str, str]) -> list[dict]:
        cat_label, cat_url = pair
        try:
            resp = requests.get(cat_url, headers=_HEADERS, timeout=10)
            if resp.status_code == 200:
                return parse_moneycontrol_html(resp.text, cat_label)
        except Exception:
            pass
        return []

    combined: list[dict] = []
    seen_urls: set[str] = set()
    with ThreadPoolExecutor(max_workers=min(4, len(targets))) as ex:
        for batch in ex.map(_one, targets):
            for art in batch:
                if art["url"] not in seen_urls:
                    seen_urls.add(art["url"])
                    combined.append(art)

    if not combined:
        combined = _fetch_google_news_mc_fallback()

    return combined


def render() -> None:
    st.markdown("### 📰 Moneycontrol Daily Market & Corporate News")
    st.markdown(
        "<p style='font-size:0.9rem;color:#94a3b8;margin-top:-6px;'>"
        "Live headlines and daily event updates directly from <b>Moneycontrol</b> "
        "(Markets, Stocks, Earnings, RBI/Economy, Companies &amp; IPOs)."
        "</p>",
        unsafe_allow_html=True,
    )

    cat_options = ["🌐 All Daily Events (Combined)"] + list(MONEYCONTROL_FEEDS.keys())
    c1, c2, c3, c4 = st.columns([2.2, 2.2, 1.5, 1.1])
    with c1:
        selected_cat = st.selectbox("📂 Section:", cat_options, index=0, key="mc_news_cat")
    with c2:
        search_kw = st.text_input(
            "🔍 Filter by Stock / Keyword:",
            "",
            placeholder="e.g. Nifty, RBI, HDFC, IPO, order...",
            key="mc_news_search",
        ).strip().lower()
    with c3:
        event_filter = st.selectbox(
            "🏷️ Event Type:",
            ["All Events", "🏛️ Policy / Macro", "💰 Earnings / Corp", "📦 Deal / Order", "🚀 IPO", "⚠️ Risk / Move"],
            key="mc_news_event",
        )
    with c4:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Refresh", key="mc_news_refresh", use_container_width=True):
            fetch_moneycontrol_news.clear()
            st.rerun()

    # Optional quick watchlist filter toggle
    only_wl = False
    wl_syms: set[str] = set()
    try:
        import watchlist
        w_df = watchlist.load_watchlist()
        if w_df is not None and not w_df.empty and "symbol" in w_df.columns:
            wl_syms = {str(s).strip().upper().replace(".NS", "") for s in w_df["symbol"].dropna()}
        if wl_syms:
            only_wl = st.checkbox(
                f"⭐ Match My Watchlist Stocks Only ({len(wl_syms)} symbols)",
                value=False,
                key="mc_news_wl_only",
            )
    except Exception:
        pass

    with st.spinner("Fetching latest Moneycontrol news..."):
        articles = fetch_moneycontrol_news(selected_cat)

    if not articles:
        st.warning("Could not load Moneycontrol news right now. Click 🔄 Refresh to try again.")
        return

    filtered = []
    for a in articles:
        hay = f"{a['title']} {a['summary']}".lower()
        if search_kw and search_kw not in hay:
            continue
        if event_filter != "All Events" and a["event_tag"] != event_filter:
            continue
        if only_wl and wl_syms:
            upper_hay = hay.upper()
            if not any(re.search(rf"\b{re.escape(sym)}\b", upper_hay) for sym in wl_syms):
                continue
        filtered.append(a)

    st.caption(f"Showing **{len(filtered)}** of **{len(articles)}** live Moneycontrol stories.")
    if not filtered:
        st.info("No articles matched the active filter. Try clearing the search box or switching Event Type to All Events.")
        return

    cards_html: list[str] = []
    for a in filtered[:60]:
        title_esc = _html.escape(a["title"])
        sum_esc = _html.escape(a["summary"]) if a["summary"] else ""
        cat_esc = _html.escape(a["category"])
        tag_esc = _html.escape(a["event_tag"])
        pub_esc = f" · {_html.escape(a['published'])}" if a["published"] else ""
        col = a["tag_color"]

        sum_html = (
            f"<p style='margin:5px 0 0 0;font-size:0.82rem;color:#94a3b8;line-height:1.4;'>{sum_esc}</p>"
            if sum_esc else ""
        )
        cards_html.append(
            f'<div style="background:rgba(15,23,42,0.88);border:1px solid rgba(255,255,255,0.08);'
            f'border-left:4px solid {col};border-radius:10px;padding:12px 16px;margin-bottom:10px;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:4px;">'
            f'<span style="font-size:0.72rem;font-weight:700;color:{col};">{tag_esc}</span>'
            f'<span style="font-size:0.72rem;color:#64748b;">{cat_esc}{pub_esc}</span>'
            f'</div>'
            f'<a href="{a["url"]}" target="_blank" rel="noopener noreferrer" '
            f'style="color:#f8fafc;font-size:0.96rem;font-weight:700;text-decoration:none;line-height:1.35;">'
            f'{title_esc} <span style="color:#38bdf8;font-size:0.82rem;">↗</span></a>'
            f'{sum_html}'
            f'</div>'
        )

    st.markdown("".join(cards_html), unsafe_allow_html=True)
