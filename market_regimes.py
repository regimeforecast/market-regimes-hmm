"""Find volatility regimes with a hidden Markov model, without using the future.

    import yfinance as yf
    from market_regimes import make_inputs, walk_forward

    prices = yf.download(["SPY", "^VIX"], start="2005-01-01", auto_adjust=True)["Close"].dropna()
    probabilities = walk_forward(make_inputs(prices["SPY"], prices["^VIX"]))
    regime = probabilities.idxmax(axis=1)

A teaching model. It is not the model behind RegimeForecast, and nothing here is investment advice.
"""
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

STATES = ["Calm", "Normal", "Choppy", "Crisis"]
PUBLISHED = "https://regimeforecast.com/data/sp500-regimes.csv"


def realised_volatility(prices, window=21, periods=252):
    """The yearly rate of the last `window` daily moves."""
    return prices.pct_change().rolling(window).std() * np.sqrt(periods)


def make_inputs(prices, vix):
    """Three inputs known at each close: last month's volatility, the VIX, and the distance below the three-month high."""
    return pd.DataFrame({
        "log volatility": np.log(realised_volatility(prices)),
        "log VIX": np.log(vix),
        "below 3-month high": prices / prices.rolling(63).max() - 1,
    }).dropna()


def forward_probabilities(model, X):
    """The chance of each state on each day given the data up to that day and nothing later.

    hmmlearn's predict() and predict_proba() use the whole series, including the days after the one
    they label, so a backtest on them uses the future.
    """
    density = model._compute_log_likelihood(X)
    out = np.empty_like(density)
    belief = model.startprob_
    for t, row in enumerate(density):
        if t:
            belief = belief @ model.transmat_
        belief = belief * np.exp(row - row.max())
        belief = belief / belief.sum()
        out[t] = belief
    return out


def walk_forward(inputs, first_year=2016, seeds=5, states=STATES):
    """Refit every January on past years only, then label that year day by day. The first column must be the
    one that orders the states, lowest first."""
    called = []
    for year in range(first_year, inputs.index[-1].year + 1):
        past = inputs[inputs.index.year < year]
        mean, spread = past.mean(), past.std()
        X = ((past - mean) / spread).values
        fits = [GaussianHMM(len(states), covariance_type="full", n_iter=200, random_state=s, min_covar=1e-2).fit(X) for s in range(seeds)]
        model = max(fits, key=lambda m: m.score(X))
        order = np.argsort(model.means_[:, 0])
        known = inputs[inputs.index.year <= year]
        p = forward_probabilities(model, ((known - mean) / spread).values)[:, order]
        p = pd.DataFrame(p, index=known.index, columns=states)
        called.append(p[p.index.year == year])
    return pd.concat(called)


def explained(y, *xs):
    """The share of the variation in `y` that a straight-line fit on `xs` explains. Use it to compare a regime
    with something simpler, such as last month's volatility or the VIX."""
    d = pd.concat([y, *xs], axis=1).dropna()
    X = np.column_stack([np.ones(len(d)), d.iloc[:, 1:].astype(float).values])
    target = d.iloc[:, 0].values
    fit = X @ np.linalg.lstsq(X, target, rcond=None)[0]
    return float(1 - ((target - fit) ** 2).sum() / ((target - target.mean()) ** 2).sum())


def published(url=PUBLISHED):
    """RegimeForecast's S&P 500 calls since 2016: regime, probability, and whether the call was live or replayed."""
    return pd.read_csv(url, parse_dates=["date"], index_col="date")
