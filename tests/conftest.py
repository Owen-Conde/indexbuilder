import numpy as np
import pandas as pd
import pytest

from indexbuilder import Index

TICKERS = ["NVDA", "MSFT", "XOM", "PG", "KO", "JPM", "MO", "AAPL"]


class FakeProvider:
    """Offline provider with deterministic random data, for tests."""
    def __init__(self):
        self.fund_calls = []

    def fundamentals(self, tickers):
        self.fund_calls.append(list(tickers))
        data = {
            "NVDA": (3000e9, 0.0003, "US"), "MSFT": (3100e9, 0.007, "US"),
            "XOM": (450e9, 0.035, "US"), "PG": (380e9, 0.024, "US"),
            "KO": (270e9, 0.03, "US"), "JPM": (600e9, 0.02, "US"),
            "MO": (90e9, 0.08, "US"), "AAPL": (3200e9, None, "US"),
        }
        rows = {t: {"market_cap": data[t][0], "dividend_yield": data[t][1],
                    "country": data[t][2]} for t in tickers if t in data}
        return pd.DataFrame.from_dict(rows, orient="index")

    def prices(self, tickers, start=None, end=None):
        rng = np.random.default_rng(0)
        dates = pd.bdate_range("2021-01-01", "2023-12-29")
        rets = rng.normal(0.0004, 0.012, (len(dates), len(tickers)))
        return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=dates, columns=list(tickers))


@pytest.fixture
def provider():
    return FakeProvider()


@pytest.fixture
def universe():
    sectors = ["Tech", "Tech", "Energy", "Staples", "Staples", "Financials", "Staples", "Tech"]
    return pd.DataFrame({"ticker": TICKERS, "name": TICKERS, "sector": sectors,
                         "industry": None})


@pytest.fixture
def idx(universe, provider):
    return Index(universe, provider)
