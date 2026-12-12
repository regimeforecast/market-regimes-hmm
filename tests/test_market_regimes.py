import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import market_regimes as mr  # noqa: E402


def two_moods(n=1500, seed=1):
    """Prices that alternate between quiet and turbulent stretches of 150 days, and a matching 'VIX'."""
    rng = np.random.default_rng(seed)
    rough = (np.arange(n) // 150) % 2 == 1
    index = pd.bdate_range("2012-01-02", periods=n)
    prices = pd.Series(100 * np.cumprod(1 + rng.normal(0.0003, np.where(rough, 0.025, 0.006))), index=index)
    vix = pd.Series(np.where(rough, 35, 12) * np.exp(rng.normal(0, 0.05, n)), index=index)
    return prices, vix, pd.Series(rough, index=index)


class MarketRegimes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices, cls.vix, cls.rough = two_moods()
        cls.inputs = mr.make_inputs(cls.prices, cls.vix)
        cls.called = mr.walk_forward(cls.inputs, first_year=2016, seeds=2, states=["quiet", "rough"])

    def test_probabilities_add_up(self):
        np.testing.assert_allclose(self.called.sum(axis=1), 1)

    def test_it_finds_the_turbulent_stretches(self):
        found = self.called.idxmax(axis=1) == "rough"
        self.assertGreater((found == self.rough.reindex(found.index)).mean(), 0.85)

    def test_a_label_never_depends_on_later_days(self):
        cut = self.called.index[200]
        earlier = mr.walk_forward(self.inputs.loc[:cut], first_year=2016, seeds=2, states=["quiet", "rough"])
        pd.testing.assert_frame_equal(earlier, self.called.loc[:cut])

    def test_explained(self):
        x = pd.Series(np.arange(50.0))
        self.assertAlmostEqual(mr.explained(2 * x + 1, x), 1)


if __name__ == "__main__":
    unittest.main()
