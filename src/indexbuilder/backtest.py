"""Simple backtest: fixed target weights, periodic rebalancing, no costs."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class BacktestResult:
    value: pd.Series                      # index level, starts at 100
    stats: dict
    weights: pd.Series                    # target weights used
    dropped: list = field(default_factory=list)  # tickers with no price data
    warnings: list = field(default_factory=list)

    def summary(self) -> pd.Series:
        return pd.Series(self.stats)


def _period_keys(idx: pd.DatetimeIndex, rebalance):
    if rebalance is None:
        return pd.Series(0, index=idx)
    if rebalance not in ("M", "Q", "Y"):
        raise ValueError("rebalance must be 'M', 'Q', 'Y' or None")
    if rebalance == "M":
        return pd.Series(idx.year * 100 + idx.month, index=idx)
    if rebalance == "Q":
        return pd.Series(idx.year * 10 + (idx.month - 1) // 3, index=idx)
    return pd.Series(idx.year, index=idx)


def run(prices: pd.DataFrame, weights: pd.Series, rebalance="M") -> BacktestResult:
    warnings, dropped = [], []
    prices = prices.sort_index().ffill()
    have = [t for t in weights.index if t in prices.columns and prices[t].notna().any()]
    dropped = [t for t in weights.index if t not in have]
    if dropped:
        warnings.append(f"No price data for {len(dropped)} tickers: {dropped[:10]}")
    if not have:
        raise ValueError("No price data available for any member of the index")

    prices = prices[have]
    w_target = weights[have] / weights[have].sum()
    keys = _period_keys(prices.index, rebalance)

    level, pieces = 100.0, []
    late = set()
    for _, grp in prices.groupby(keys.values, sort=True):
        start_prices = grp.iloc[0]
        avail = start_prices.notna()
        if not avail.any():
            continue
        late |= set(avail[~avail].index)
        w = w_target[avail] / w_target[avail].sum()
        growth = grp.loc[:, avail] / start_prices[avail]       # 1.0 at period start
        port = (growth * w).sum(axis=1)
        # chain: carry the previous period's last level into this period
        seg = port * level
        pieces.append(seg)
        level = float(seg.iloc[-1])
    value = pd.concat(pieces)
    value = value[~value.index.duplicated(keep="last")]
    if late:
        warnings.append(
            f"{len(late)} stocks had no data at some rebalance dates "
            "(weights were re-spread over the others).")
    return BacktestResult(value, compute_stats(value), w_target, dropped, warnings)


def compute_stats(value: pd.Series) -> dict:
    value = value.dropna()
    if len(value) < 2:
        return {}
    rets = value.pct_change().dropna()
    years = (value.index[-1] - value.index[0]).days / 365.25
    total = value.iloc[-1] / value.iloc[0] - 1
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 else np.nan
    vol = rets.std() * np.sqrt(TRADING_DAYS)
    dd = value / value.cummax() - 1
    return {
        "total_return": float(total),
        "cagr": float(cagr),
        "volatility": float(vol),
        "sharpe": float(cagr / vol) if vol and not np.isnan(cagr) else np.nan,  # rf = 0
        "max_drawdown": float(dd.min()),
        "start": value.index[0].date().isoformat(),
        "end": value.index[-1].date().isoformat(),
    }
