"""Tests for process_single_symbol orchestration."""

from scan_orchestrator import filter_vdu_candidates, process_single_symbol
from tests.conftest import make_ohlcv_df


def _run(sym, df, defaults):
    return process_single_symbol(sym, df, **defaults)


def test_process_single_symbol_rejects_short_history(process_symbol_defaults):
    res = _run("TEST", make_ohlcv_df(n=3), process_symbol_defaults)
    assert res["failed"] is True


def test_process_single_symbol_rejects_low_price(process_symbol_defaults):
    df_penny = make_ohlcv_df(n=60, base_close=2.0)
    df_penny["Close"] = 3.0
    res = _run("TEST", df_penny, process_symbol_defaults)
    assert res["failed"] is False
    assert res["flagged"] is None


def test_process_single_symbol_returns_expected_shape(process_symbol_defaults, ohlcv_260):
    res = _run("TEST", ohlcv_260, process_symbol_defaults)
    assert res["failed"] is False
    for key in (
        "gapup", "above_ma", "support_ma", "crossover_ma",
        "minervini", "flagged", "wt", "vcs", "structural_vcp", "vpa",
    ):
        assert key in res


def test_process_single_symbol_handles_none_df(process_symbol_defaults):
    res = _run("TEST", None, process_symbol_defaults)
    assert res["failed"] is True


def test_process_single_symbol_exposes_vdu_candidate_key(process_symbol_defaults, ohlcv_260):
    res = _run("TEST", ohlcv_260, process_symbol_defaults)
    assert "vdu_candidate" in res


def test_filter_vdu_candidates_respects_live_sliders():
    pool = [
        {
            "symbol": "BO_STRONG",
            "setup_type": "VDU Breakout",
            "volume_ratio": 4.2,
            "day_change_pct": 6.5,
            "pct_change_intraday": 6.5,
            "dry_spikes": 11,
            "signal_strength": 56.7,
            "above_50dma": False,
            "above_200dma": False,
        },
        {
            "symbol": "BO_WEAK_VOL",
            "setup_type": "VDU Breakout",
            "volume_ratio": 2.1,
            "day_change_pct": 7.0,
            "pct_change_intraday": 7.0,
            "dry_spikes": 12,
            "signal_strength": 58.0,
            "above_50dma": True,
            "above_200dma": True,
        },
        {
            "symbol": "PRE_HIGH",
            "setup_type": "VDU Pre-Breakout",
            "volume_ratio": 0.35,
            "day_change_pct": 0.5,
            "pct_change_intraday": 0.5,
            "dry_spikes": 10,
            "signal_strength": 61.0,
            "above_50dma": True,
            "above_200dma": True,
        },
    ]

    strict = filter_vdu_candidates(pool, min_vol_ratio=3.0, min_price_chg=6.0, min_dry_spikes=9, min_signal_str=60.0)
    assert [r["symbol"] for r in strict] == ["PRE_HIGH"]

    lowered = filter_vdu_candidates(pool, min_vol_ratio=3.0, min_price_chg=6.0, min_dry_spikes=9, min_signal_str=45.0)
    assert [r["symbol"] for r in lowered] == ["PRE_HIGH", "BO_STRONG"]

    above_both = filter_vdu_candidates(
        pool, min_vol_ratio=3.0, min_price_chg=6.0, min_dry_spikes=9, min_signal_str=45.0,
        above_50dma_only=True, above_200dma_only=True,
    )
    assert [r["symbol"] for r in above_both] == ["PRE_HIGH"]
