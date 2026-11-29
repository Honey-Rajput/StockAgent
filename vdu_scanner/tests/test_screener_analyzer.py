from screener_analyzer import evaluate_fundamental_verdict


def test_evaluate_fundamental_verdict_overvalued_high_debt():
    sample = {
        "ok": True,
        "pe": 65.0,
        "peer_median_pe": 30.0,
        "pb": 12.0,
        "peg": 3.5,
        "roce": 10.0,
        "roe": 8.0,
        "debt_to_equity": 1.6,
        "latest_debt_cr": 5000.0,
        "prev_debt_cr": 4000.0,
        "debt_trend": "Increasing",
        "latest_cfo_cr": -200.0,
        "latest_profit_cr": 300.0,
        "sales_cagr_3y": 6.0,
        "profit_cagr_3y": 4.0,
        "promoter_pct": 22.0,
        "promoter_prev_pct": 28.0,
    }
    res = evaluate_fundamental_verdict(sample)
    assert res["score"] < 45
    assert "Overvalued" in res["valuation_label"]
    assert "High Debt" in res["debt_label"]
    assert len(res["cons"]) >= 4
    assert len(res["pillars"]) == 8
    assert sum(p["weight"] for p in res["pillars"]) == 100


def test_evaluate_fundamental_verdict_strong_debt_free():
    sample = {
        "ok": True,
        "pe": 20.0,
        "peer_median_pe": 26.0,
        "pb": 3.5,
        "peg": 0.9,
        "roce": 26.0,
        "roe": 22.0,
        "debt_to_equity": 0.05,
        "latest_debt_cr": 50.0,
        "prev_debt_cr": 80.0,
        "debt_trend": "Decreasing",
        "latest_cfo_cr": 900.0,
        "latest_profit_cr": 800.0,
        "sales_cagr_3y": 22.0,
        "profit_cagr_3y": 24.0,
        "promoter_pct": 62.0,
        "promoter_prev_pct": 62.0,
    }
    res = evaluate_fundamental_verdict(sample)
    assert res["score"] >= 75
    assert "Debt-Free" in res["debt_label"]
    assert res["verdict"].startswith("🟢")
