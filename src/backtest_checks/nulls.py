"""Random-timing comparison for strategies that hold positions."""
import numpy as np


def circular_shift_null(positions, market_returns, draws=1000, seed=0):
    """Return (actual mean, means with the positions shifted to random dates).

    positions[i] is held while market_returns[i] is earned. Shifting keeps
    exposure and turnover, and breaks only the timing.
    """
    p, r = np.asarray(positions, float), np.asarray(market_returns, float)
    if p.shape != r.shape or p.ndim != 1 or len(p) < 30:
        raise ValueError("need two aligned 1-D series with at least 30 periods")
    if not np.isfinite([p, r]).all():
        raise ValueError("positions and market_returns must be finite")
    if np.ptp(p) == 0:
        raise ValueError("positions never change, so there is no timing to test")
    shifts = np.random.default_rng(seed).integers(1, len(p), draws)
    return float(p @ r / len(p)), np.array([np.roll(p, s) @ r for s in shifts]) / len(p)
