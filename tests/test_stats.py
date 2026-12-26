import numpy as np
import pytest

from backtest_checks import stats


def test_t_without_lags_is_the_textbook_t():
    x = np.array([1.0, 2.0, 4.0, 3.0, -1.0])
    assert stats.nw_tstat(x, 0) == pytest.approx(x.mean() / (x.std(ddof=1) / np.sqrt(5)))


def test_newey_west_by_hand():
    # x-mean = [-1.5,-.5,.5,1.5]; g0=1.25, g1=.3125; one lag has weight 1/2
    x = np.array([1.0, 2.0, 3.0, 4.0])
    var = (1.25 + 2 * 0.5 * 0.3125) * 4 / 3
    assert stats.nw_tstat(x, 1) == pytest.approx(2.5 / np.sqrt(var / 4))


def test_constant_series_has_no_t():
    assert np.isnan(stats.nw_tstat(np.full(50, 0.1)))
    assert np.isnan(stats.deflated_sharpe(np.full(50, 0.1)))


def test_overlap_correction_restores_the_error_rate():
    """Five-day overlapping returns with no edge: the plain t is wrong far too often."""
    rng = np.random.default_rng(1)
    plain = fixed = 0
    for _ in range(1000):
        e = rng.normal(size=504)
        x = np.convolve(e, np.ones(5), "valid")
        plain += stats.nw_tstat(x, 0) >= 2
        fixed += stats.nw_tstat(x, 10) >= 2
    assert plain / 1000 > 0.12
    assert fixed / 1000 < 0.06


def test_bootstrap_interval_covers_the_true_mean():
    rng = np.random.default_rng(2)
    hit = 0
    for i in range(300):
        lo, hi = stats.block_bootstrap_ci(rng.normal(0.3, 1, 250), draws=600, seed=i)
        hit += lo <= 0.3 <= hi
    assert 0.90 <= hit / 300 <= 0.985


def test_bootstrap_of_one_day_blocks_matches_the_standard_error():
    x = np.random.default_rng(3).normal(0, 1, 401)
    lo, hi = stats.block_bootstrap_ci(x, block=1, draws=20000)
    assert (hi - lo) / 2 == pytest.approx(1.96 * x.std() / np.sqrt(401), rel=0.04)


@pytest.mark.parametrize("trials", [10, 100])
def test_expected_max_matches_simulation(trials):
    sim = np.random.default_rng(4).normal(size=(20000, trials)).max(1).mean()
    assert stats.expected_max_z(trials) == pytest.approx(sim, abs=0.05)


def test_deflated_sharpe_falls_with_more_tries():
    x = np.random.default_rng(5).normal(0.1, 1, 750)
    v = [stats.deflated_sharpe(x, k) for k in (1, 10, 100, 1000)]
    assert v == sorted(v, reverse=True) and v[0] > v[-1]
