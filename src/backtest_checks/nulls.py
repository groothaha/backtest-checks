"""Build a random-timing comparison for strategies that hold positions."""
import numpy as np


def circular_shift_null(positions, market_returns, draws=1000, seed=0):
    """Mean gross return after shifting the positions to random start points.

    Both inputs are aligned per period: positions[i] is held while
    market_returns[i] is earned. Shifting keeps exposure and turnover the same
    and breaks only the timing. An always-invested strategy has no timing, so
    this raises instead of returning a meaningless result.
    Returns (actual mean, array of shifted means).
    """
    p, r = np.asarray(positions, float), np.asarray(market_returns, float)
    if p.shape != r.shape or p.ndim != 1 or len(p) < 30:
        raise ValueError("need two aligned 1-D series with at least 30 periods")
    if not (np.isfinite(p).all() and np.isfinite(r).all()):
        raise ValueError("positions and market_returns must be finite")
    if np.ptp(p) == 0:
        raise ValueError("positions never change, so there is no timing to test")
    rng = np.random.default_rng(seed)
    shifts = rng.integers(1, len(p), draws)
    return float((p * r).mean()), np.array([(np.roll(p, s) * r).mean() for s in shifts])
