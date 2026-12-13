"""Filter rules. Each rule is a plain dict so an index can be saved as JSON."""
from __future__ import annotations

import pandas as pd

from .themes import tickers_with_theme

_OPS = {
    "eq": lambda s, v: s == v,
    "ne": lambda s, v: s != v,
    "gt": lambda s, v: s > v,
    "gte": lambda s, v: s >= v,
    "lt": lambda s, v: s < v,
    "lte": lambda s, v: s <= v,
    "in": lambda s, v: s.isin(v),
    "not_in": lambda s, v: ~s.isin(v),
}


def parse_condition(key: str):
    """'dividend_yield__gt' -> ('dividend_yield', 'gt'); 'sector' -> ('sector', 'eq')."""
    if "__" in key:
        field, op = key.rsplit("__", 1)
        if op in _OPS:
            return field, op
    return key, "eq"


def apply_rule(table: pd.DataFrame, rule: dict, themes: pd.DataFrame):
    """Return (filtered_table, number_removed, number_removed_for_missing_data)."""
    kind = rule["type"]
    before = len(table)
    missing_removed = 0

    if kind == "include":
        keep = table["ticker"].isin(rule["tickers"])
    elif kind == "exclude":
        keep = ~table["ticker"].isin(rule["tickers"])
    elif kind == "only_theme":
        keep = table["ticker"].isin(
            tickers_with_theme(themes, rule["themes"], rule.get("min_level", "minor")))
    elif kind == "exclude_theme":
        keep = ~table["ticker"].isin(
            tickers_with_theme(themes, rule["themes"], rule.get("min_level", "minor")))
    elif kind == "where":
        field, op, value = rule["field"], rule["op"], rule["value"]
        if field not in table.columns:
            raise KeyError(f"Unknown field '{field}'. Available: {sorted(table.columns)}")
        col = table[field]
        missing = col.isna()
        keep = _OPS[op](col, value) & ~missing
        if rule.get("keep_missing"):
            keep = keep | missing
        else:
            missing_removed = int((missing & ~keep).sum())
    elif kind == "top":
        field, n = rule["field"], rule["n"]
        if field not in table.columns:
            raise KeyError(f"Unknown field '{field}'. Available: {sorted(table.columns)}")
        ranked = table.sort_values(field, ascending=rule.get("ascending", False),
                                   na_position="last")
        keep = table["ticker"].isin(ranked.head(n)["ticker"])
        missing_removed = int(table[field].isna().sum()) if len(table) > n else 0
    else:
        raise ValueError(f"Unknown rule type: {kind}")

    out = table[keep].reset_index(drop=True)
    return out, before - len(out), missing_removed


def describe_rule(rule: dict) -> str:
    k = rule["type"]
    if k in ("include", "exclude"):
        t = rule["tickers"]
        return f"{k} tickers {t[:5]}{'...' if len(t) > 5 else ''}"
    if k in ("only_theme", "exclude_theme"):
        lvl = rule.get("min_level", "minor")
        return f"{k.replace('_', ' ')} {rule['themes']} (level >= {lvl})"
    if k == "where":
        return f"where {rule['field']} {rule['op']} {rule['value']}"
    if k == "top":
        return f"top {rule['n']} by {rule['field']}"
    return k
