"""Fixed-parameter backtests and portfolio solvers for four ETFs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASSETS = ("SPY", "EFA", "IEF", "GLD")
STRATEGIES = ("EqualWeight", "MinVariance", "MaxSharpe", "Shrinkage", "StabilityBlend", "SPY")
CAP = 0.60
TRADING_DAYS = 252
TEST_START = "2018-01-01"
DATA_PATH = Path(__file__).parent / "data/daily_adjusted.csv"


@dataclass(frozen=True)
class MarketData:
    dates: np.ndarray
    prices: np.ndarray
    returns: np.ndarray
    rf: np.ndarray
    vix: np.ndarray
    source_sha256: str
    missing_irx_dates: tuple[str, ...]


@dataclass
class Backtest:
    dates: np.ndarray
    returns: dict[str, np.ndarray]
    weights: dict[str, np.ndarray]
    turnover: dict[str, np.ndarray]
    stability: np.ndarray
    blend: np.ndarray
    rf: np.ndarray
    vix_lagged: np.ndarray
    settings: dict


def load_market(path: Path = DATA_PATH) -> MarketData:
    raw = path.read_bytes()
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    dates = np.array([row["Date"] for row in rows])
    if len(dates) != len(set(dates)) or not np.all(dates[1:] > dates[:-1]):
        raise ValueError("Dates are not unique and ordered")
    if dates[0] != "2014-12-31" or dates[-1] != "2025-12-31":
        raise ValueError("Unexpected time coverage")
    prices = np.array([[float(row[a]) for a in ASSETS] for row in rows])
    vix = np.array([float(row["^VIX"]) for row in rows])
    irx = np.array([float(row["^IRX"]) if row["^IRX"] else np.nan for row in rows])
    missing = tuple(dates[np.isnan(irx)].tolist())
    if missing != ("2016-11-11",):
        raise ValueError(f"Unexpected missing IRX observations: {missing}")
    for i in np.flatnonzero(np.isnan(irx)):
        irx[i] = irx[i - 1]  # previous known rate; no future information
    if not np.isfinite(prices).all() or not np.isfinite(vix).all() or (prices <= 0).any():
        raise ValueError("Invalid market observations")
    if not np.isclose(vix[np.where(dates == "2020-03-16")[0][0]], 82.69, atol=.005):
        raise ValueError("Source integrity check failed: VIX on 2020-03-16")
    returns = prices[1:] / prices[:-1] - 1
    # ^IRX is a 13-week bill discount yield, percent per annum; approximation.
    rf = irx[1:] / 100 / TRADING_DAYS
    return MarketData(dates[1:], prices[1:], returns, rf, vix[1:],
                      hashlib.sha256(raw).hexdigest(), missing)


def _grid() -> np.ndarray:
    """Coarse global search, subsequently refined on the continuous simplex."""
    rows = []
    for a in range(13):
        for b in range(13):
            for c in range(13):
                d = 20 - a - b - c
                if 0 <= d <= 12:
                    rows.append((a, b, c, d))
    return np.array(rows, dtype=float) / 20


GRID = _grid()


def _refine(start: np.ndarray, objective, sweeps: int = 5) -> np.ndarray:
    """Continuous pairwise coordinate optimization; each step preserves constraints."""
    w = start.copy()
    for _ in range(sweeps):
        before = objective(w)
        for i in range(4):
            for j in range(i + 1, 4):
                low = max(-w[i], w[j] - CAP)
                high = min(CAP - w[i], w[j])
                if high - low < 1e-10:
                    continue

                def at(delta):
                    trial = w.copy()
                    trial[i] += delta
                    trial[j] -= delta
                    return objective(trial)

                left, right = low, high
                for _ in range(24):
                    c = right - (right - left) * .61803398875
                    d = left + (right - left) * .61803398875
                    if at(c) < at(d):
                        right = d
                    else:
                        left = c
                choices = [low, high, 0.0, (left + right) / 2]
                best_delta = min(choices, key=at)
                w[i] += best_delta
                w[j] -= best_delta
        if before - objective(w) < 1e-10:
            break
    return w


def min_variance(covariance: np.ndarray) -> np.ndarray:
    score = np.einsum("ij,jk,ik->i", GRID, covariance, GRID)
    start = GRID[int(np.argmin(score))]
    return _refine(start, lambda w: float(w @ covariance @ w))


def max_sharpe(mean: np.ndarray, covariance: np.ndarray, rf_daily: float) -> np.ndarray:
    excess = mean - rf_daily
    sigma = covariance + np.eye(4) * 1e-12

    def objective(w):
        risk = np.sqrt(max(float(w @ sigma @ w), 1e-12))
        return -float(excess @ w) / risk

    variance = np.einsum("ij,jk,ik->i", GRID, sigma, GRID)
    scores = -(GRID @ excess) / np.sqrt(np.maximum(variance, 1e-12))
    # Refine the three best distinct starts, protecting against local optima.
    refined = [_refine(GRID[i], objective) for i in np.argsort(scores)[:3]]
    return min(refined, key=objective)


def fit_weights(history: np.ndarray, rf_history: np.ndarray) -> tuple[dict, float, float]:
    mean = history.mean(axis=0)
    covariance = np.cov(history, rowvar=False)
    riskfree = float(rf_history.mean())
    equal = np.full(4, .25)
    mv = min_variance(covariance)
    ms = max_sharpe(mean, covariance, riskfree)
    # Fixed 50% shrinkage: common mean and diagonal covariance as simple targets.
    shrunk_mean = .5 * mean + .5 * np.full(4, mean.mean())
    shrunk_cov = .5 * covariance + .5 * np.diag(np.diag(covariance))
    shrink = max_sharpe(shrunk_mean, shrunk_cov, riskfree)
    mid = len(history) // 2
    old = max_sharpe(history[:mid].mean(axis=0), np.cov(history[:mid], rowvar=False),
                     float(rf_history[:mid].mean()))
    new = max_sharpe(history[mid:].mean(axis=0), np.cov(history[mid:], rowvar=False),
                     float(rf_history[mid:].mean()))
    distance = float(np.abs(old - new).sum() / 2)
    # Predetermined continuous trust function. At D >= 0.5, use equal weights.
    confidence = max(0.0, 1 - distance / .5)
    blend = confidence * ms + (1 - confidence) * equal
    targets = {"EqualWeight": equal, "MinVariance": mv, "MaxSharpe": ms,
               "Shrinkage": shrink, "StabilityBlend": blend, "SPY": np.array([1., 0, 0, 0])}
    return targets, distance, confidence


def _rebalance_dates(dates: np.ndarray, frequency: str) -> set[int]:
    keys = [d[:7] if frequency == "monthly" else f"{d[:4]}Q{(int(d[5:7])-1)//3+1}" for d in dates]
    # The first trading day after a calendar boundary uses the previous close.
    return {i for i in range(1, len(dates)) if keys[i] != keys[i - 1]}


def backtest(market: MarketData, window: int = 755, fee: float = .001,
             frequency: str = "monthly", no_trade: float = .05) -> Backtest:
    if window < 252 or fee < 0 or no_trade < 0 or frequency not in ("monthly", "quarterly"):
        raise ValueError("Invalid settings")
    first = int(np.searchsorted(market.dates, TEST_START))
    if first < window:
        raise ValueError("Insufficient training history")
    rebalances = _rebalance_dates(market.dates, frequency)
    names = STRATEGIES
    realized = {name: [] for name in names}
    target_history = {name: [] for name in names}
    traded_history = {name: [] for name in names}
    holdings = {name: np.zeros(4) for name in names}
    targets = {name: np.zeros(4) for name in names}
    distances, confidences = [], []
    distance = confidence = float("nan")
    for t in range(first, len(market.dates)):
        rebalance = t == first or t in rebalances
        if rebalance:
            # At the previous close, only returns ending at t-1 are known.
            targets, distance, confidence = fit_weights(
                market.returns[t-window:t], market.rf[t-window:t])
        distances.append(distance)
        confidences.append(confidence)
        for name in names:
            prior = holdings[name]
            desired = targets[name] if rebalance else prior
            delta = float(np.abs(desired - prior).sum()) if rebalance else 0.0
            if (name == "StabilityBlend" and t != first and delta < no_trade
                    and np.max(prior) <= CAP):
                desired, delta = prior, 0.0
            cost = fee * delta
            gross = 1 + float(desired @ market.returns[t])
            realized[name].append((1 - cost) * gross - 1)
            target_history[name].append(desired.copy())
            traded_history[name].append(delta)
            holdings[name] = desired * (1 + market.returns[t]) / gross
    settings = {"window_trading_days": window, "fee_per_dollar_traded": fee,
                "rebalance": frequency, "no_trade_L1_threshold": no_trade,
                "test_start": market.dates[first], "test_end": market.dates[-1]}
    return Backtest(market.dates[first:],
                    {n: np.array(realized[n]) for n in names},
                    {n: np.array(target_history[n]) for n in names},
                    {n: np.array(traded_history[n]) for n in names},
                    np.array(distances), np.array(confidences),
                    market.rf[first:], market.vix[first-1:-1], settings)


def metrics(r: np.ndarray, rf: np.ndarray, turnover: np.ndarray) -> dict:
    wealth = np.cumprod(1 + r)
    peaks = np.maximum.accumulate(np.r_[1., wealth])[1:]
    dd = wealth / peaks - 1
    excess = r - rf
    downside = np.sqrt(np.mean(np.minimum(excess, 0) ** 2))
    return {
        "CAGR": float(wealth[-1] ** (TRADING_DAYS / len(r)) - 1),
        "Volatility": float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS)),
        "Sharpe": float(np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(TRADING_DAYS)),
        "Sortino": float(np.mean(excess) / downside * np.sqrt(TRADING_DAYS)) if downside else None,
        "MaxDrawdown": float(dd.min()),
        "FinalWealth": float(wealth[-1]),
        "TotalTurnover": float(turnover.sum()),
        "AnnualTurnover": float(turnover.sum() * TRADING_DAYS / len(r)),
        "RebalanceTrades": int(np.count_nonzero(turnover)),
    }


def block_bootstrap_difference(a: np.ndarray, b: np.ndarray, seed: int = 2026,
                               block: int = 21, reps: int = 3000) -> dict:
    """Paired circular block bootstrap of annualized arithmetic mean return difference."""
    d = a - b
    n = len(d)
    rng = np.random.default_rng(seed)
    estimates = np.empty(reps)
    for i in range(reps):
        starts = rng.integers(0, n, size=(n + block - 1) // block)
        indices = (starts[:, None] + np.arange(block)[None, :]) % n
        estimates[i] = d[indices.ravel()[:n]].mean() * TRADING_DAYS
    return {"estimate": float(d.mean() * TRADING_DAYS),
            "lower95": float(np.quantile(estimates, .025)),
            "upper95": float(np.quantile(estimates, .975)),
            "block_trading_days": block, "bootstrap_repetitions": reps}


def write_outputs(result: Backtest, market: MarketData, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    summary = {n: metrics(result.returns[n], result.rf, result.turnover[n]) for n in STRATEGIES}
    comparisons = {
        "Blend_minus_Equal": block_bootstrap_difference(result.returns["StabilityBlend"], result.returns["EqualWeight"]),
        "Blend_minus_MaxSharpe": block_bootstrap_difference(result.returns["StabilityBlend"], result.returns["MaxSharpe"]),
        "MaxSharpe_minus_Equal": block_bootstrap_difference(result.returns["MaxSharpe"], result.returns["EqualWeight"]),
        "Shrinkage_minus_Equal": block_bootstrap_difference(result.returns["Shrinkage"], result.returns["EqualWeight"]),
        "Shrinkage_minus_MaxSharpe": block_bootstrap_difference(result.returns["Shrinkage"], result.returns["MaxSharpe"]),
    }
    extra = {"source_sha256": market.source_sha256,
             "missing_irx_dates_forward_filled": market.missing_irx_dates,
             "n_test_days": len(result.dates),
             "mean_stability_distance": float(result.stability.mean()),
             "mean_confidence": float(result.blend.mean()),
             "months_with_zero_confidence": int(np.count_nonzero((result.blend == 0) &
                np.r_[True, np.array([d[:7] != result.dates[i-1][:7] for i, d in enumerate(result.dates[1:], 1)])])),
             "bootstrap": comparisons}
    (directory / "summary.json").write_text(json.dumps({"settings": result.settings,
        "metrics": summary, "analysis": extra}, ensure_ascii=False, indent=2), encoding="utf-8")
    with (directory / "daily_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Date", "risk_free_daily", "VIX_prev_close", "stability_D", "confidence", *STRATEGIES])
        for i, date in enumerate(result.dates):
            writer.writerow([date, result.rf[i], result.vix_lagged[i], result.stability[i],
                             result.blend[i], *(result.returns[n][i] for n in STRATEGIES)])
    with (directory / "weights.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Date", "Strategy", *ASSETS, "one_way_plus_reverse_turnover"])
        for i, date in enumerate(result.dates):
            for n in STRATEGIES:
                writer.writerow([date, n, *result.weights[n][i], result.turnover[n][i]])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=Path("results_daily"))
    parser.add_argument("--window", type=int, default=755)
    parser.add_argument("--fee", type=float, default=.001)
    parser.add_argument("--frequency", choices=["monthly", "quarterly"], default="monthly")
    args = parser.parse_args()
    market = load_market(args.data)
    result = backtest(market, args.window, args.fee, args.frequency)
    write_outputs(result, market, args.output)
    for n in STRATEGIES:
        m = metrics(result.returns[n], result.rf, result.turnover[n])
        print(f"{n:16} CAGR {m['CAGR']:.2%} Sharpe {m['Sharpe']:.2f} "
              f"MDD {m['MaxDrawdown']:.2%} turnover/yr {m['AnnualTurnover']:.2f}")
    print(f"Test days: {len(result.dates)}; source SHA256: {market.source_sha256}")


if __name__ == "__main__":
    main()
