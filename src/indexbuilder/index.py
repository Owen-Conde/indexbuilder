"""The Index class: the main public API."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, Optional

import pandas as pd

from . import backtest as _bt
from . import universe as _uni
from . import weights as _w
from .rules import apply_rule, describe_rule, parse_condition
from .themes import load_themes

_UNIVERSE_COLS = {"ticker", "name", "sector", "industry"}


class Index:
    """A rule-based stock index. Every method returns a NEW Index (chainable).

        idx = (Index.sp500(provider)
                    .exclude(theme="AI")
                    .where(dividend_yield__gt=0)
                    .weight("equal"))
        idx.members()
        idx.backtest(start="2020-01-01")
    """

    def __init__(self, universe: pd.DataFrame, provider=None, themes: Optional[pd.DataFrame] = None,
                 rules=(), weighting: Optional[dict] = None, name: str = "My index",
                 _universe_spec: Optional[dict] = None, _cache: Optional[dict] = None):
        missing = {"ticker"} - set(universe.columns)
        if missing:
            raise ValueError("universe needs at least a 'ticker' column")
        self.universe = universe.reset_index(drop=True)
        self.provider = provider
        self.themes = themes if themes is not None else load_themes()
        self.rules = tuple(rules)
        self.weighting = weighting or {"kind": "equal"}
        self.name = name
        self._universe_spec = _universe_spec or {
            "kind": "tickers", "tickers": list(self.universe["ticker"])}
        self._cache = _cache if _cache is not None else {}   # shared fundamentals cache
        self._resolved = None

    # ---- constructors -------------------------------------------------
    @classmethod
    def sp500(cls, provider=None, **kw) -> "Index":
        return cls(_uni.sp500(), provider, _universe_spec={"kind": "sp500"}, **kw)

    @classmethod
    def from_tickers(cls, tickers, provider=None, **kw) -> "Index":
        df = _uni.from_tickers(tickers)
        return cls(df, provider, _universe_spec={"kind": "tickers", "tickers": list(df["ticker"])}, **kw)

    def _with(self, **changes) -> "Index":
        args = dict(universe=self.universe, provider=self.provider, themes=self.themes,
                    rules=self.rules, weighting=self.weighting, name=self.name,
                    _universe_spec=self._universe_spec, _cache=self._cache)
        args.update(changes)
        return Index(**args)

    def _add(self, rule: dict) -> "Index":
        return self._with(rules=self.rules + (rule,))

    # ---- filters ------------------------------------------------------
    def include(self, *tickers) -> "Index":
        """Keep ONLY these tickers."""
        return self._add({"type": "include", "tickers": _norm(tickers)})

    def exclude(self, *tickers, theme=None, min_level: str = "minor") -> "Index":
        """Remove tickers and/or every company tagged with a theme (or list of themes)."""
        out = self
        if tickers:
            out = out._add({"type": "exclude", "tickers": _norm(tickers)})
        if theme is not None:
            out = out._add({"type": "exclude_theme", "themes": _as_list(theme),
                            "min_level": min_level})
        if not tickers and theme is None:
            raise ValueError("exclude() needs tickers and/or theme=")
        return out

    def only(self, theme, min_level: str = "minor") -> "Index":
        """Keep ONLY companies tagged with the theme(s)."""
        return self._add({"type": "only_theme", "themes": _as_list(theme),
                          "min_level": min_level})

    def where(self, keep_missing: bool = False, **conditions) -> "Index":
        """Filter on a column, e.g. where(sector="Technology", dividend_yield__gt=0.01).

        Operators: __gt __gte __lt __lte __ne __in __not_in (no suffix = equals).
        Companies with missing data are removed unless keep_missing=True.
        """
        if not conditions:
            raise ValueError("where() needs at least one condition")
        out = self
        for key, value in conditions.items():
            field, op = parse_condition(key)
            if op in ("in", "not_in"):
                value = list(value)
            out = out._add({"type": "where", "field": field, "op": op, "value": value,
                            "keep_missing": keep_missing})
        return out

    def top(self, n: int, by: str = "market_cap", ascending: bool = False) -> "Index":
        """Keep the top n companies by a column (e.g. the 50 largest)."""
        return self._add({"type": "top", "field": by, "n": int(n), "ascending": ascending})

    # ---- weighting ----------------------------------------------------
    def weight(self, scheme: str = "equal", weights: Optional[dict] = None,
               max_weight: Optional[float] = None) -> "Index":
        """'equal', a column name like 'market_cap', or 'custom' with weights={...}."""
        if scheme == "equal":
            spec = {"kind": "equal"}
        elif scheme == "custom":
            if not weights:
                raise ValueError("weight('custom') needs weights={ticker: value}")
            spec = {"kind": "custom", "weights": dict(weights)}
        else:
            spec = {"kind": "column", "column": scheme}
        spec["max_weight"] = max_weight
        return self._with(weighting=spec)

    def named(self, name: str) -> "Index":
        return self._with(name=name)

    # ---- resolving ----------------------------------------------------
    def _need_fundamentals(self, table: pd.DataFrame, fields) -> pd.DataFrame:
        fields = [f for f in fields if f not in table.columns]
        if not fields:
            return table
        if self.provider is None:
            raise ValueError(
                f"Field(s) {fields} need a data provider. "
                "Pass one, e.g. Index.sp500(provider=YahooProvider()).")
        todo = [t for t in table["ticker"] if t not in self._cache]
        if todo:
            fund = self.provider.fundamentals(todo)
            for t in todo:
                self._cache[t] = fund.loc[t].to_dict() if t in fund.index else {}
        extra = pd.DataFrame.from_dict(
            {t: self._cache.get(t, {}) for t in table["ticker"]}, orient="index")
        extra = extra.reindex(columns=[c for c in extra.columns if c not in table.columns])
        extra.index.name = "ticker"
        merged = table.merge(extra.reset_index(), on="ticker", how="left")
        unknown = [f for f in fields if f not in merged.columns]
        if unknown:
            raise KeyError(f"Unknown field(s) {unknown}. Available: {sorted(merged.columns)}")
        return merged

    def _resolve(self):
        if self._resolved is not None:
            return self._resolved
        table = self.universe.copy()
        steps = [{"step": f"start: {len(table)} companies in the universe",
                  "removed": 0, "removed_missing_data": 0, "remaining": len(table)}]
        for rule in self.rules:
            if rule["type"] in ("where", "top"):
                table = self._need_fundamentals(table, [rule["field"]])
            table, removed, missing = apply_rule(table, rule, self.themes)
            steps.append({"step": describe_rule(rule), "removed": removed,
                          "removed_missing_data": missing, "remaining": len(table)})
        if len(table) == 0:
            self._resolved = (table, pd.Series(dtype=float), pd.DataFrame(steps))
            return self._resolved
        if self.weighting["kind"] == "column":
            table = self._need_fundamentals(table, [self.weighting["column"]])
        weights = _w.build(table, self.weighting)
        self._resolved = (table, weights, pd.DataFrame(steps))
        return self._resolved

    # ---- results ------------------------------------------------------
    def members(self) -> pd.DataFrame:
        """Companies in the index with their weights (largest first)."""
        table, weights, _ = self._resolve()
        out = table.copy()
        out["weight"] = out["ticker"].map(weights)
        return out.sort_values("weight", ascending=False).reset_index(drop=True)

    def weights(self) -> pd.Series:
        return self._resolve()[1]

    def explain(self) -> pd.DataFrame:
        """Step-by-step: how many companies each rule removed (and how many only
        because their data was missing)."""
        return self._resolve()[2]

    def __len__(self) -> int:
        return len(self._resolve()[0])

    def __repr__(self) -> str:
        return f"Index(name={self.name!r}, rules={len(self.rules)}, weighting={self.weighting['kind']})"

    # ---- backtest -----------------------------------------------------
    def backtest(self, start: Optional[str] = None, end: Optional[str] = None,
                 rebalance: Optional[str] = "M") -> _bt.BacktestResult:
        """Backtest the CURRENT members with fixed target weights.

        Caveat: membership is decided with today's data, so results look better
        than a real investor could have achieved (look-ahead / survivorship bias).
        """
        weights = self.weights()
        if weights.empty:
            raise ValueError("The index has no members; loosen your filters")
        prices = self._prices(list(weights.index), start, end)
        res = _bt.run(prices, weights, rebalance)
        res.warnings.append(
            "Members are chosen with today's data and today's S&P 500 list: "
            "past results are optimistic (look-ahead and survivorship bias).")
        return res

    def _prices(self, tickers, start, end) -> pd.DataFrame:
        if self.provider is None:
            raise ValueError("backtest needs a data provider (e.g. YahooProvider())")
        return self.provider.prices(tickers, start, end)

    # ---- save / load --------------------------------------------------
    def to_dict(self) -> dict:
        return {"version": 1, "name": self.name, "universe": self._universe_spec,
                "rules": list(self.rules), "weighting": self.weighting}

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d: dict, provider=None, themes=None) -> "Index":
        spec = d["universe"]
        if spec["kind"] == "sp500":
            base = cls.sp500(provider, themes=themes)
        else:
            base = cls.from_tickers(spec["tickers"], provider, themes=themes)
        return base._with(rules=tuple(d["rules"]), weighting=d["weighting"],
                          name=d.get("name", "My index"))

    @classmethod
    def load(cls, path: str, provider=None, themes=None) -> "Index":
        with open(path) as f:
            return cls.from_dict(json.load(f), provider, themes)


@dataclass
class Comparison:
    values: pd.DataFrame      # each index rebased to 100
    stats: pd.DataFrame       # one row per index
    warnings: list


def compare(indices: Dict[str, Index], start: Optional[str] = None, end: Optional[str] = None,
            rebalance: Optional[str] = "M") -> Comparison:
    """Backtest several indices on the same dates, downloading prices once."""
    if not indices:
        raise ValueError("Give at least one index")
    provider = next(iter(indices.values())).provider
    all_weights = {n: ix.weights() for n, ix in indices.items()}
    tickers = sorted(set().union(*[set(w.index) for w in all_weights.values()]))
    prices = provider.prices(tickers, start, end)
    results = {n: _bt.run(prices, w, rebalance) for n, w in all_weights.items()}
    values = pd.DataFrame({n: r.value for n, r in results.items()}).dropna()
    values = values / values.iloc[0] * 100
    stats = pd.DataFrame({n: _bt.compute_stats(values[n]) for n in values}).T
    warnings = sorted({w for r in results.values() for w in r.warnings})
    return Comparison(values, stats, warnings)


def _norm(tickers):
    flat = []
    for t in tickers:
        flat.extend(t if isinstance(t, (list, tuple, set)) else [t])
    return [str(t).upper().replace(".", "-") for t in flat]


def _as_list(x):
    return [x] if isinstance(x, str) else list(x)
