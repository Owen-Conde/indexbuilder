"""Starting universes (the list of companies you filter down from)."""
from __future__ import annotations

from typing import Iterable

import pandas as pd

_WIKI_SP500 = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def sp500() -> pd.DataFrame:
    """Current S&P 500 members from Wikipedia (text is CC BY-SA).

    Needs internet and `lxml` (pip install 'indexbuilder[universe]').
    Returns columns: ticker, name, sector, industry.
    """
    tables = pd.read_html(_WIKI_SP500, storage_options={"User-Agent": "indexbuilder"})
    df = tables[0]
    out = pd.DataFrame({
        "ticker": df["Symbol"].str.replace(".", "-", regex=False),  # BRK.B -> BRK-B
        "name": df["Security"],
        "sector": df["GICS Sector"],
        "industry": df["GICS Sub-Industry"],
    })
    return out.reset_index(drop=True)


def from_tickers(tickers: Iterable[str]) -> pd.DataFrame:
    """Build a universe from your own ticker list."""
    t = [str(x).upper().replace(".", "-") for x in tickers]
    return pd.DataFrame({"ticker": t, "name": t, "sector": None, "industry": None})
