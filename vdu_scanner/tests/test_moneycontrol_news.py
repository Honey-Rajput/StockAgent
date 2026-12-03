"""Unit tests for Moneycontrol daily news parser and fallback (no network)."""

from unittest.mock import patch, MagicMock
from tabs.tab_moneycontrol_news import parse_moneycontrol_html, fetch_moneycontrol_news


_SAMPLE_MC_HTML = """
<ul>
  <li class="clearfix" id="newslist-0">
    <a href="https://www.moneycontrol.com/news/business/markets/rbi-holds-rate-steady-123.html"
       title="RBI holds repo rate steady; Nifty rebounds">
       <h2>RBI holds repo rate steady &amp; Nifty rebounds</h2>
    </a>
    <p>Markets rallied after RBI maintained stance.</p>
  </li>
  <li class="clearfix" id="newslist-1">
    <a href="https://www.moneycontrol.com/news/business/earnings/tcs-q3-profit-456.html"
       title="TCS Q3 net profit rises 12%">
       <h2>TCS Q3 net profit rises 12%</h2>
    </a>
    <p>IT major beats estimates on strong deal wins.</p>
  </li>
</ul>
"""


def test_parse_moneycontrol_html_extracts_articles_and_tags():
    items = parse_moneycontrol_html(_SAMPLE_MC_HTML, "📈 Markets")
    assert len(items) == 2
    assert items[0]["title"] == "RBI holds repo rate steady & Nifty rebounds"
    assert items[0]["summary"] == "Markets rallied after RBI maintained stance."
    assert "Policy" in items[0]["event_tag"]
    assert items[1]["title"] == "TCS Q3 net profit rises 12%"
    assert "Earnings" in items[1]["event_tag"]


def test_fetch_moneycontrol_news_falls_back_to_google_news_when_html_empty():
    fetch_moneycontrol_news.clear()
    fake_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Reliance Industries announces capex plan - Moneycontrol</title>
        <link>https://www.moneycontrol.com/news/business/ril-capex.html</link>
        <pubDate>Thu, 03 Dec 2026 10:00:00 GMT</pubDate>
      </item>
    </channel></rss>"""

    def _fake_get(url, headers=None, timeout=10):
        m = MagicMock()
        if "news.google.com" in url:
            m.status_code = 200
            m.text = fake_rss
        else:
            m.status_code = 503
            m.text = ""
        return m

    with patch("tabs.tab_moneycontrol_news.requests.get", side_effect=_fake_get):
        arts = fetch_moneycontrol_news("📈 Markets")

    assert len(arts) == 1
    assert "Reliance" in arts[0]["title"]
    assert arts[0]["published"] == "Thu, 03 Dec 2026 10:00:00 GMT"
