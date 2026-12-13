import json

import pandas as pd
import pytest

from indexbuilder import Index, compare


def test_exclude_theme_removes_ai(idx):
    out = idx.exclude(theme="AI")
    assert "NVDA" not in set(out.members()["ticker"])
    assert "MSFT" not in set(out.members()["ticker"])
    assert len(out) == 6


def test_only_theme_level(idx):
    core = idx.only("AI", min_level="core")
    assert set(core.members()["ticker"]) == {"NVDA"}


def test_immutability(idx):
    _ = idx.exclude("XOM")
    assert len(idx) == 8


def test_where_numeric_and_missing_data(idx):
    out = idx.where(dividend_yield__gt=0.01)
    t = set(out.members()["ticker"])
    assert t == {"XOM", "PG", "KO", "JPM", "MO"}          # AAPL missing -> removed
    step = out.explain().iloc[-1]
    assert step["removed_missing_data"] == 1               # AAPL counted separately
    kept = idx.where(dividend_yield__gt=0.01, keep_missing=True)
    assert "AAPL" in set(kept.members()["ticker"])


def test_where_in_and_sector(idx):
    out = idx.where(sector__in=["Staples", "Energy"])
    assert set(out.members()["ticker"]) == {"XOM", "PG", "KO", "MO"}


def test_top_by_market_cap(idx):
    out = idx.top(3)
    assert set(out.members()["ticker"]) == {"AAPL", "MSFT", "NVDA"}


def test_weights_equal_and_market_cap_sum_to_one(idx):
    assert idx.weights().sum() == pytest.approx(1)
    assert idx.weights().nunique() == 1
    mc = idx.weight("market_cap").weights()
    assert mc.sum() == pytest.approx(1)
    assert mc["AAPL"] > mc["MO"]


def test_max_weight_cap(idx):
    w = idx.weight("market_cap", max_weight=0.2).weights()
    assert w.max() <= 0.2 + 1e-9
    assert w.sum() == pytest.approx(1)
    with pytest.raises(ValueError):
        idx.weight("equal", max_weight=0.05).weights()     # impossible with 8 stocks


def test_custom_weights(idx):
    w = idx.include("PG", "KO").weight("custom", weights={"PG": 3, "KO": 1}).weights()
    assert w["PG"] == pytest.approx(0.75)


def test_lazy_fundamentals_only_for_remaining(idx, provider):
    idx.exclude(theme="AI").where(dividend_yield__gt=0).members()
    assert len(provider.fund_calls) == 1
    assert len(provider.fund_calls[0]) == 6                # NVDA/MSFT never downloaded


def test_unknown_field_gives_clear_error(idx):
    with pytest.raises(KeyError):
        idx.where(banana__gt=1).members()


def test_save_load_roundtrip(idx, provider, tmp_path):
    original = idx.exclude(theme="AI").where(dividend_yield__gt=0.02).weight("market_cap")
    p = tmp_path / "idx.json"
    original.save(str(p))
    json.loads(p.read_text())
    loaded = Index.load(str(p), provider)
    assert list(loaded.members()["ticker"]) == list(original.members()["ticker"])


def test_backtest_runs_and_starts_at_100(idx):
    res = idx.exclude(theme="AI").backtest(rebalance="M")
    assert res.value.iloc[0] == pytest.approx(100, rel=0.05)
    assert {"cagr", "volatility", "max_drawdown", "sharpe"} <= set(res.stats)
    assert res.stats["max_drawdown"] <= 0
    assert any("survivorship" in w for w in res.warnings)


def test_single_stock_matches_buy_and_hold(idx, provider):
    res = idx.include("PG").backtest(rebalance=None)
    px = provider.prices(["PG"])["PG"]
    assert res.value.iloc[-1] / res.value.iloc[0] == pytest.approx(px.iloc[-1] / px.iloc[0])


def test_monthly_rebalance_is_continuous(idx):
    v = idx.backtest(rebalance="M").value
    assert v.pct_change().abs().max() < 0.2                # no jumps at rebalance dates


def test_compare(idx):
    c = compare({"all": idx, "no_ai": idx.exclude(theme="AI")})
    assert list(c.values.columns) == ["all", "no_ai"]
    assert c.values.iloc[0].tolist() == [100, 100]
    assert len(c.stats) == 2


def test_empty_index_message(idx):
    empty = idx.where(sector="Nope")
    assert len(empty) == 0
    with pytest.raises(ValueError):
        empty.backtest()
