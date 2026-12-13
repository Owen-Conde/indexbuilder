"""indexbuilder: build your own stock index.

    from indexbuilder import Index, YahooProvider
    idx = Index.sp500(YahooProvider()).exclude(theme="AI").weight("equal")
"""
from .backtest import BacktestResult
from .index import Comparison, Index, compare
from .providers import DataProvider, YahooProvider
from .themes import load_themes
from . import universe

__version__ = "0.1.0"
__all__ = ["Index", "compare", "Comparison", "BacktestResult", "YahooProvider",
           "DataProvider", "load_themes", "universe"]
