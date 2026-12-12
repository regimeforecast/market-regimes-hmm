# Market regimes with a hidden Markov model, without using the future

Label each trading day Calm, Normal, Choppy or Crisis from free price data, and check honestly whether the label is worth having.

Most regime examples call `model.predict()` on the whole series. That labels each day using the days after it, so any backtest on
those labels looks into the future. This repository refits on past years only and labels each day with the data up to that day.

- [`market-regimes-notebook.ipynb`](market-regimes-notebook.ipynb): the whole walk-through, with charts and output
- [`market_regimes.py`](market_regimes.py): the same steps as a small module
- [`tests/`](tests): including one that checks a label does not change when later days are added

## Use it

```bash
pip install -r requirements.txt
```

```python
import yfinance as yf
from market_regimes import make_inputs, walk_forward

prices = yf.download(["SPY", "^VIX"], start="2005-01-01", auto_adjust=True)["Close"].dropna()
probabilities = walk_forward(make_inputs(prices["SPY"], prices["^VIX"]))
regime = probabilities.idxmax(axis=1)
```

## What it finds

S&P 500 (SPY), January 2016 to December 11, 2026, 2,752 sessions. The last two columns measure what came *after* each label.

| Regime | Share of days | Volatility, next 21 sessions | Next day moved over 2% |
|---|---|---|---|
| Calm | 33% | 10.9% | 0.8% |
| Normal | 31% | 12.4% | 2.4% |
| Choppy | 29% | 19.2% | 10.1% |
| Crisis | 6% | 29.2% | 31.5% |

## Where it loses

The share of the next month's volatility each one explains:

| | |
|---|---|
| The VIX | 36% |
| This model's regime | 25% |
| Last month's volatility | 24% |
| RegimeForecast's published regime | 16% |

A four-way label cannot hold as much as a number, and the VIX is a hard benchmark. Regimes also sort the size of moves far better than
their direction. Run the same test on any regime indicator before relying on it.

## Free data

The published S&P 500 regimes since 2016, for comparison, with no account or key:

```python
from market_regimes import published
calls = published()      # regime, probability, and whether the call was live or replayed
```

Calls have been published live since December 2, 2026; earlier ones are a replay in which the model saw only the data of its day.
More files and their terms: [regimeforecast.com/data](https://regimeforecast.com/data).

## Limits

- A walk-forward test still flatters a model whose inputs and number of states were chosen by someone who has seen the data.
- Yahoo's prices are revised now and then, so your figures may differ slightly.
- This is a teaching model, not the one behind [RegimeForecast](https://regimeforecast.com), which maintains this repository.
- Nothing here is investment advice.

The longer explanation: [Hidden Markov Models for market regimes, a practical guide with Python](https://regimeforecast.com/blog/hidden-markov-models-market-regimes-python).

MIT licence. Questions and corrections: open an issue.
