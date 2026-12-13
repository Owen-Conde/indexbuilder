"""Data providers.

A provider is any object with two methods:

    prices(tickers, start, end) -> DataFrame   # dates x tickers, adjusted close
    fundamentals(tickers)       -> DataFrame   # one row per ticker (index = ticker)

Swapping data source (Yahoo, Tiingo, ...) means writing one small class.
"""
from __future__ import annotations

from typing import Optional, Protocol, Sequence

import pandas as pd

# Columns every provider should try to supply in `fundamentals`.
FUNDAMENTAL_COLUMNS = [
    "market_cap", "dividend_yield", "pe", "price_to_book",
    "profit_margin", "return_on_equity", "debt_to_equity",
    "revenue_growth", "beta", "country", "sector", "industry",
]


class DataProvider(Protocol):
    def prices(self, tickers: Sequence[str], start: Optional[str] = None,
               end: Optional[str] = None) -> pd.DataFrame: ...

    def fundamentals(self, tickers: Sequence[str]) -> pd.DataFrame: ...


class YahooProvider:
    """Free data through the unofficial `yfinance` library.

    Intended for personal / educational use. Yahoo can rate limit or change
    things without notice, and its terms apply to how you use the data.
    """

    _INFO_MAP = {
        "market_cap": "marketCap",
        "dividend_yield": "dividendYield",
        "pe": "trailingPE",
        "price_to_book": "priceToBook",
        "profit_margin": "profitMargins",
        "return_on_equity": "returnOnEquity",
        "debt_to_equity": "debtToEquity",
        "revenue_growth": "revenueGrowth",
        "beta": "beta",
        "country": "country",
        "sector": "sector",
        "industry": "industry",
    }

    def __init__(self, cache_dir: Optional[str] = None):
        try:
            import yfinance  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "YahooProvider needs yfinance: pip install 'indexbuilder[yahoo]'"
            ) from exc
        self.cache_dir = cache_dir

    def prices(self, tickers, start=None, end=None) -> pd.DataFrame:
        import yfinance as yf

        tickers = [_to_yahoo(t) for t in tickers]
        data = yf.download(tickers, start=start, end=end, auto_adjust=True,
                           progress=False, threads=True)
        close = data["Close"] if "Close" in data else data
        if isinstance(close, pd.Series):
            close = close.to_frame(tickers[0])
        close.columns = [_from_yahoo(c) for c in close.columns]
        return close.sort_index().dropna(how="all")

    def fundamentals(self, tickers) -> pd.DataFrame:
        import yfinance as yf

        rows = {}
        for t in tickers:
            try:
                info = yf.Ticker(_to_yahoo(t)).info or {}
            except Exception:  # network error, rate limit, unknown ticker
                info = {}
            rows[t] = {col: info.get(key) for col, key in self._INFO_MAP.items()}
        return pd.DataFrame.from_dict(rows, orient="index")


def _to_yahoo(ticker: str) -> str:
    return ticker.replace(".", "-")


def _from_yahoo(ticker: str) -> str:
    return ticker  # we keep Yahoo-style tickers (BRK-B) throughout
