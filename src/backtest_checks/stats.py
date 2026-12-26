"""Statistics used by the checks. No market knowledge in here."""
from math import e, sqrt
from statistics import NormalDist

import numpy as np

_N = NormalDist()
_EULER = 0.5772156649015329


def auto_lags(n):
    """Usual Newey-West rule of thumb for the number of lags."""
    return int(4 * (n / 100) ** (2 / 9))


def nw_tstat(x, lags=None):
    """t-statistic of the mean, allowing for autocorrelation (Newey-West, 1987)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 3:
        return float("nan")
    lags = auto_lags(n) if lags is None else int(lags)
    lags = min(max(lags, 0), n - 1)
    d = x - x.mean()
    var = d @ d / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    var *= n / (n - 1)
    # A constant series leaves only rounding noise, so compare with the data's scale.
    if var <= (1e-12 * max(np.abs(x).max(), 1e-300)) ** 2:
        return float("nan")
    return float(x.mean() / sqrt(var / n))


def block_bootstrap_ci(x, block=None, draws=5000, level=0.95, seed=0):
    """Percentile interval for the mean, from a circular block bootstrap."""
    x = np.asarray(x, float)
    n = len(x)
    block = max(1, round(n ** (1 / 3))) if block is None else int(block)
    block = min(max(block, 1), n)
    rng = np.random.default_rng(seed)
    # Sums of every circular block, so memory stays small for long series.
    pad = np.concatenate([x, x[: block]])
    csum = np.concatenate([[0.0], np.cumsum(pad)])
    full, rest = divmod(n, block)
    sums = csum[block : block + n] - csum[:n]
    tail = csum[rest : rest + n] - csum[:n]
    means = np.empty(draws)
    for i in range(draws):
        total = sums[rng.integers(0, n, full)].sum()
        if rest:
            total += tail[rng.integers(0, n)]
        means[i] = total / n
    a = (1 - level) / 2
    lo, hi = np.quantile(means, [a, 1 - a])
    return float(lo), float(hi)


def expected_max_z(trials):
    """Expected best z-score among `trials` independent strategies with no edge."""
    if trials <= 1:
        return 0.0
    return (1 - _EULER) * _N.inv_cdf(1 - 1 / trials) + _EULER * _N.inv_cdf(1 - 1 / (trials * e))


def deflated_sharpe(x, trials=1):
    """Deflated Sharpe ratio (Bailey and Lopez de Prado, 2014).

    Probability that the Sharpe ratio exceeds what the best of `trials`
    zero-edge strategies would show. Uses 1/(n-1) as the variance of Sharpe
    ratios across trials, i.e. it treats the trials as independent.
    """
    x = np.asarray(x, float)
    n = len(x)
    sd = x.std(ddof=1) if n > 1 else 0.0
    if n < 8 or sd <= 1e-12 * max(np.abs(x).max(), 1e-300):
        return float("nan")
    sr = x.mean() / sd
    z = (x - x.mean()) / sd
    skew, kurt = (z**3).mean(), (z**4).mean()
    bar = expected_max_z(trials) / sqrt(n - 1)
    denom = sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr**2))
    return float(_N.cdf((sr - bar) * sqrt(n - 1) / denom))


def welch_t(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    se = sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float((a.mean() - b.mean()) / se) if se > 0 else float("nan")
