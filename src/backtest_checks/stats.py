"""Statistics used by the checks. Nothing here knows about markets."""
from math import e, nan, sqrt
from statistics import NormalDist

import numpy as np

N = NormalDist()
EULER = 0.5772156649015329


def auto_lags(n):
    return int(4 * (n / 100) ** (2 / 9))


def _is_zero(var, x):
    """True if a variance is only rounding noise next to the size of the data."""
    return var <= (1e-12 * np.abs(x).max()) ** 2


def nw_tstat(x, lags=None):
    """t of the mean, corrected for autocorrelation (Newey-West, 1987)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 3:
        return nan
    lags = min(auto_lags(n) if lags is None else lags, n - 1)
    d = x - x.mean()
    acov = np.array([d[k:] @ d[: n - k] for k in range(lags + 1)]) / (n - 1)
    weights = 1 - np.arange(lags + 1) / (lags + 1)
    var = 2 * weights @ acov - acov[0]
    return nan if _is_zero(var, x) else float(x.mean() / sqrt(var / n))


def block_bootstrap_ci(x, block=None, draws=5000, level=0.95, seed=0):
    """Interval for the mean from a circular block bootstrap."""
    x = np.asarray(x, float)
    n = len(x)
    block = min(block or round(n ** (1 / 3)), n)
    full, rest = divmod(n, block)
    c = np.cumsum(np.r_[0, x, x[:block]])
    sums = lambda k: c[k : k + n] - c[:n]          # sum of the k values after every start
    pick = np.random.default_rng(seed).integers(0, n, (draws, full + 1))
    means = (sums(block)[pick[:, 1:]].sum(1) + sums(rest)[pick[:, 0]]) / n
    return tuple(map(float, np.quantile(means, [(1 - level) / 2, (1 + level) / 2])))


def expected_max_z(trials):
    """Expected best z-score among independent strategies with no edge."""
    if trials <= 1:
        return 0.0
    return (1 - EULER) * N.inv_cdf(1 - 1 / trials) + EULER * N.inv_cdf(1 - 1 / (trials * e))


def deflated_sharpe(x, trials=1):
    """P(Sharpe beats the best of `trials` no-edge strategies). Bailey and Lopez de Prado, 2014."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 8 or _is_zero(x.var(ddof=1), x):
        return nan
    z = (x - x.mean()) / x.std(ddof=1)
    sr, skew, kurt = x.mean() / x.std(ddof=1), (z**3).mean(), (z**4).mean()
    se = sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr**2))
    return float(N.cdf((sr * sqrt(n - 1) - expected_max_z(trials)) / se))


def welch_t(a, b):
    se = sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b))
    return float((np.mean(a) - np.mean(b)) / se) if se else nan
