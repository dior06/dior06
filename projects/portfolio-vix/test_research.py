import csv
from pathlib import Path

import numpy as np

from research import ASSETS, backtest, load_market, max_sharpe, min_variance


def test_data_audit_and_weights():
    market = load_market()
    assert market.dates[0] == "2015-01-02"
    assert market.dates[-1] == "2025-12-31"
    assert market.missing_irx_dates == ("2016-11-11",)
    assert len(market.returns) == 2766
    result = backtest(market)
    assert len(result.dates) == 2011
    for name in ("EqualWeight", "MinVariance", "MaxSharpe", "Shrinkage", "StabilityBlend"):
        w = result.weights[name]
        assert np.allclose(w.sum(axis=1), 1, atol=1e-8)
        assert (w >= -1e-8).all()
        # The 60% cap applies to chosen weights at a rebalance; holdings drift on other days.
        traded = result.turnover[name] > 0
        assert (w[traded] <= .6 + 1e-8).all()


def test_future_price_cannot_change_first_decision():
    market = load_market()
    altered_prices = market.prices.copy()
    first = int(np.searchsorted(market.dates, "2018-01-01"))
    altered_returns = market.returns.copy()
    altered_returns[first] = [.5, -.2, .4, -.1]
    changed = type(market)(market.dates, altered_prices, altered_returns, market.rf,
                           market.vix, market.source_sha256, market.missing_irx_dates)
    base = backtest(market, window=755)
    perturbed = backtest(changed, window=755)
    for name in base.weights:
        assert np.allclose(base.weights[name][0], perturbed.weights[name][0])
    assert base.stability[0] == perturbed.stability[0]


def test_commission_is_charged_on_actual_turnover():
    market = load_market()
    gross = backtest(market, fee=0)
    net = backtest(market, fee=.001)
    for name in gross.returns:
        expected = (1 - .001 * gross.turnover[name]) * (1 + gross.returns[name]) - 1
        assert np.allclose(net.returns[name], expected)
    assert gross.turnover["EqualWeight"][0] == 1


def test_optimizer_beats_coarse_feasible_grid():
    market = load_market()
    hist = market.returns[:755]
    mean, cov = hist.mean(axis=0), np.cov(hist, rowvar=False)
    rf = float(market.rf[:755].mean())
    rows = []
    for a in range(13):
        for b in range(13):
            for c in range(13):
                d = 20-a-b-c
                if 0 <= d <= 12:
                    rows.append((a,b,c,d))
    grid = np.array(rows) / 20
    mv = min_variance(cov)
    ms = max_sharpe(mean,cov,rf)
    var = np.einsum('ij,jk,ik->i',grid,cov,grid)
    assert mv @ cov @ mv <= var.min() + 1e-9
    score = (grid @ (mean-rf)) / np.sqrt(var)
    own = (ms @ (mean-rf)) / np.sqrt(ms @ cov @ ms)
    assert own >= score.max() - 1e-6
