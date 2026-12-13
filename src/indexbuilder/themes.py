"""Theme tags (AI, defense, tobacco...) kept in plain CSV files.

Format: ticker,theme,level   with level in {core, major, minor}.
The bundled file is a small, opinionated STARTER list. Edit it, or pass your own.
"""
from __future__ import annotations

from importlib import resources
from typing import Optional

import pandas as pd

LEVELS = {"minor": 1, "major": 2, "core": 3}


def load_themes(path: Optional[str] = None) -> pd.DataFrame:
    """Load theme tags. Without `path`, uses the bundled starter file."""
    if path is None:
        with resources.files("indexbuilder.data").joinpath("themes.csv").open("r") as f:
            df = pd.read_csv(f)
    else:
        df = pd.read_csv(path)
    df["ticker"] = df["ticker"].str.upper().str.replace(".", "-", regex=False)
    df["theme"] = df["theme"].str.strip()
    df["level"] = df["level"].str.strip().str.lower()
    bad = set(df["level"]) - set(LEVELS)
    if bad:
        raise ValueError(f"Unknown theme levels: {bad}. Use {list(LEVELS)}")
    return df


def tickers_with_theme(themes: pd.DataFrame, names, min_level: str = "minor") -> set:
    names = [names] if isinstance(names, str) else list(names)
    floor = LEVELS[min_level]
    sel = themes[themes["theme"].isin(names) & (themes["level"].map(LEVELS) >= floor)]
    return set(sel["ticker"])
