# indexbuilder

Build your own stock index: start from the S&P 500 (or your own list), filter it,
choose weights, and backtest it against the original.

> **Educational use only. Not financial advice.**

```python
from indexbuilder import Index, YahooProvider, compare

yahoo = YahooProvider()
sp500 = Index.sp500(yahoo).named("S&P 500 (equal weight)")

mine = (sp500
        .exclude(theme="AI")                    # no AI companies
        .exclude(theme=["tobacco", "gambling"]) # ...and no sin stocks
        .where(dividend_yield__gt=0.01)         # pays a dividend
        .top(50, by="market_cap")               # 50 largest of what's left
        .weight("market_cap", max_weight=0.05)  # cap any company at 5%
        .named("My index"))

mine.members()      # companies + weights
mine.explain()      # how many companies each rule removed
mine.save("my_index.json")

result = compare({"S&P 500": sp500, "Mine": mine}, start="2019-01-01")
result.stats        # return, volatility, drawdown...
result.values       # both indices rebased to 100
```

## Filters

| Method | Meaning |
|---|---|
| `.include("AAPL", "MSFT")` | keep only these |
| `.exclude("TSLA")` | remove these |
| `.exclude(theme="AI")` / `.only("AI")` | remove / keep only tagged companies |
| `.where(sector="Energy", pe__lt=15)` | column conditions: `__gt __gte __lt __lte __ne __in __not_in` |
| `.top(n, by="market_cap")` | n largest (or smallest with `ascending=True`) |

Companies with missing data are removed by default (`keep_missing=True` to keep them),
and `.explain()` shows how many were removed for that reason.

## Weights

`.weight("equal")`, `.weight("market_cap")` (or any column), `.weight("custom", weights={...})`,
each with an optional `max_weight=`.

## Themes

Themes (AI, defense, tobacco...) live in a plain CSV (`ticker,theme,level`, level = core/major/minor).
The bundled `themes.csv` is a small **starter list**, not a definitive classification.
Use your own: `Index.sp500(yahoo, themes=load_themes("my_themes.csv"))`. Contributions welcome.

## Data providers

A provider is any object with `prices(tickers, start, end)` and `fundamentals(tickers)`.
`YahooProvider` uses the unofficial `yfinance` library (free, may break or be rate limited,
personal use only: check Yahoo's terms). Write a small class to plug in Tiingo, etc.
`fundamentals()` makes one request per company, so cache results and filter by theme or
sector first (the library only downloads data for companies still in the index).

## Caveats

- **Look-ahead and survivorship bias:** members are chosen with today's data and today's
  S&P 500 list, so backtests are optimistic.
- Backtests ignore costs, taxes and dividends beyond what adjusted prices include.
- The S&P 500 list comes from Wikipedia (CC BY-SA). This library does not redistribute market data.

## Install (development)

```
pip install -e ".[yahoo,universe,dev]"
pytest
```

License: MIT
