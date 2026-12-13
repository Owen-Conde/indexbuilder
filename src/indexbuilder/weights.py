"""Weighting schemes. Each returns a Series of weights that sums to 1."""
from __future__ import annotations

from typing import Optional

import pandas as pd


def equal(table: pd.DataFrame) -> pd.Series:
    n = len(table)
    return pd.Series(1.0 / n, index=table["ticker"]) if n else pd.Series(dtype=float)


def by_column(table: pd.DataFrame, column: str) -> pd.Series:
    """Weight proportional to a column (e.g. market_cap). Missing/<=0 get zero."""
    if column not in table.columns:
        raise KeyError(f"Column '{column}' not available for weighting")
    s = pd.to_numeric(table.set_index("ticker")[column], errors="coerce").fillna(0)
    s = s.clip(lower=0)
    total = s.sum()
    if total == 0:
        raise ValueError(f"All values of '{column}' are missing or zero")
    return s / total


def custom(table: pd.DataFrame, weights: dict) -> pd.Series:
    s = pd.Series(weights, dtype=float)
    unknown = set(s.index) - set(table["ticker"])
    if unknown:
        raise ValueError(f"Custom weights for tickers not in the index: {sorted(unknown)}")
    s = s.reindex(table["ticker"]).fillna(0.0)
    if (s < 0).any():
        raise ValueError("Custom weights must be non-negative")
    if s.sum() == 0:
        raise ValueError("Custom weights sum to zero")
    return s / s.sum()


def cap(weights: pd.Series, max_weight: float, max_iter: int = 100) -> pd.Series:
    """Cap each weight at `max_weight`, redistributing the excess proportionally."""
    if max_weight * len(weights) < 1 - 1e-9:
        raise ValueError(
            f"max_weight={max_weight} is impossible with {len(weights)} stocks "
            f"(need at least {1 / max_weight:.1f} stocks)")
    w = weights.copy()
    for _ in range(max_iter):
        over = w > max_weight + 1e-12
        if not over.any():
            break
        excess = (w[over] - max_weight).sum()
        w[over] = max_weight
        free = ~over & (w < max_weight - 1e-12)
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    return w / w.sum()


def build(table: pd.DataFrame, spec: dict) -> pd.Series:
    kind = spec.get("kind", "equal")
    if kind == "equal":
        w = equal(table)
    elif kind == "column":
        w = by_column(table, spec["column"])
    elif kind == "custom":
        w = custom(table, spec["weights"])
    else:
        raise ValueError(f"Unknown weighting: {kind}")
    if spec.get("max_weight") is not None and len(w):
        w = cap(w, spec["max_weight"])
    return w
