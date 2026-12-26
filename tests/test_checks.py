import json

import numpy as np
import pandas as pd
import pytest

from backtest_checks import Config, check, circular_shift_null, load_returns, write
from backtest_checks.cli import main

FAST = Config(draws=400)


def table(gross, cost=0.0001, start="2015-01-01"):
    return pd.DataFrame({"date": pd.bdate_range(start, periods=len(gross)), "gross": gross, "cost": cost})


def test_no_edge_is_almost_always_rejected():
    rng = np.random.default_rng(10)
    passed = sum(check(table(rng.normal(0, .01, 750), 0.00001), 1, config=FAST)["verdict"] == "pass" for _ in range(400))
    assert passed / 400 <= 0.05


def test_a_clear_edge_usually_passes():
    rng = np.random.default_rng(11)   # yearly Sharpe about 2.2 after costs, 5 years
    passed = sum(check(table(rng.normal(.0015, .01, 1260)), 10, config=FAST)["verdict"] == "pass" for _ in range(200))
    assert passed / 200 >= 0.80


def test_best_of_fifty_noise_strategies():
    """Hiding the number of tries lets luck through; stating it does not."""
    rng = np.random.default_rng(12)
    hidden = honest = 0
    for _ in range(150):
        x = rng.normal(0, .01, (50, 750))
        best = table(x[x.mean(1).argmax()], 0.00001)
        hidden += check(best, 1, config=FAST)["verdict"] == "pass"
        honest += check(best, 50, config=FAST)["verdict"] == "pass"
    assert hidden / 150 > 0.4
    assert honest / 150 <= 0.05


def test_trades_on_the_same_day_are_not_independent():
    """20 trades a day share one market move, so there are 100 observations, not 2000."""
    rng = np.random.default_rng(13)
    days = np.repeat(pd.bdate_range("2020-01-01", periods=100), 20)
    naive = ours = 0
    for _ in range(300):
        g = np.repeat(rng.normal(0, .01, 100), 20) + rng.normal(0, .002, 2000)
        naive += g.mean() / (g.std(ddof=1) / np.sqrt(2000)) >= 2
        r = check(pd.DataFrame({"date": days, "gross": g, "cost": 0.0}), 1, config=Config(draws=50))
        ours += r["checks"]["mean"]["status"] == "pass"
        assert r["sample"]["days"] == 100
    assert naive / 300 > 0.25 and ours / 300 < 0.07


def test_each_check_catches_its_own_problem():
    rng = np.random.default_rng(14)
    noise = rng.normal(0, .002, 1000); noise -= noise.mean()
    thin = check(table(noise + .0005, .0004), 1, config=FAST)              # edge smaller than 1.5x costs
    assert "costs" in thin["failed"]
    assert thin["checks"]["costs"]["values"]["break_even_multiple"] == pytest.approx(1.25)
    decay = noise.copy(); decay[:500] += .002; decay[500:] -= .0005
    assert "periods" in check(table(decay), 1, config=FAST)["failed"]
    lucky = noise - .0002; lucky[[5, 400, 900]] += .3
    assert "best_days" in check(table(lucky), 1, config=FAST)["failed"]
    assert "costs" in check(table(noise + .001, 0.0), 1, config=FAST)["failed"]


def test_rebates_are_not_stressed():
    r = check(table(np.random.default_rng(15).normal(0, .001, 100), [.0002, -.0001] * 50), 1, config=FAST)
    t = table(np.random.default_rng(15).normal(0, .001, 100))
    assert r["checks"]["costs"]["values"]["mean"] == pytest.approx(t["gross"].mean() + .00005 - 1.5 * .0001)


def test_placebo_detects_plain_market_drift():
    rng = np.random.default_rng(16)
    market = rng.normal(.001, .005, 1000)
    strat, control = table(market + rng.normal(0, .001, 1000)), table(market + rng.normal(0, .001, 1000))
    alone, compared = check(strat, 1, config=FAST), check(strat, 1, placebo=control, config=FAST)
    assert alone["verdict"] == "pass" and "placebo" in alone["not_run"]
    assert compared["failed"] == ["placebo"]
    other = check(strat, 1, placebo=table(rng.normal(0, .005, 1000), start="2000-01-01"), config=FAST)
    assert other["checks"]["placebo"]["values"]["method"] == "separate samples"


def test_random_timing():
    rng = np.random.default_rng(17)
    r = rng.normal(0, .01, 1000)
    skill = (r + rng.normal(0, .03, 1000) > 0).astype(float)
    luck = np.repeat(rng.integers(0, 2, 100), 10).astype(float)
    pv = lambda p: check(table(p * r), 1, null=circular_shift_null(p, r), config=FAST)["checks"]["random_timing"]["values"]["p"]
    assert pv(skill) < 0.01
    assert pv(luck) > 0.05
    with pytest.raises(ValueError, match="no timing"):
        circular_shift_null(np.ones(100), r[:100])


def test_look_ahead_is_not_detected():
    """Known limit, kept as a test so nobody reads a pass as proof."""
    r = np.random.default_rng(18).normal(0, .01, 1000)
    assert check(table(np.abs(r)), 1, config=FAST)["verdict"] == "pass"


def test_short_samples_are_not_judged():
    r = check(table(np.full(29, .01)), 1)
    assert r["verdict"] == "insufficient_data" and r["checks"] == {}


@pytest.mark.parametrize("change,message", [
    (dict(gross=np.nan), "missing or infinite"), (dict(cost=np.inf), "missing or infinite"),
    (dict(net=5.0), "gross - cost"), (dict(date=None), "missing or infinite")])
def test_bad_rows_raise(change, message):
    t = table(np.full(40, .01))
    t = t.assign(net=t["gross"] - t["cost"])
    for k, v in change.items():
        t = t.assign(**{k: [v if i == 3 else old for i, old in enumerate(t[k])]})
    with pytest.raises(ValueError, match=message):
        load_returns(t)


@pytest.mark.parametrize("trials", [0, -1, 1.5, True])
def test_trials_must_be_a_count(trials):
    with pytest.raises(ValueError, match="trials"):
        check(table(np.full(40, .01)), trials)


def test_unit_does_not_matter():
    t = table(np.random.default_rng(19).normal(.001, .01, 500))
    bp = t.assign(gross=t.gross * 1e4, cost=t.cost * 1e4)
    a, b = check(t, 5, config=FAST), check(bp, 5, config=FAST)
    assert a["failed"] == b["failed"]
    assert a["checks"]["mean"]["values"]["t"] == pytest.approx(b["checks"]["mean"]["values"]["t"])


def test_command_line_and_files_are_reproducible(tmp_path, capsys):
    f = tmp_path / "r.csv"
    table(np.random.default_rng(20).normal(.001, .01, 500)).to_csv(f, index=False)
    for d in "ab":
        main([str(f), "--trials", "5", "--out", str(tmp_path / d)])
    assert (tmp_path / "a/results.json").read_bytes() == (tmp_path / "b/results.json").read_bytes()
    saved = json.loads((tmp_path / "a/results.json").read_text())
    assert saved["version"] == "0.1.0" and len(saved["input_sha256"]) == 64
    assert "many_tries" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main([str(f)])


def test_undefined_numbers_become_valid_json(tmp_path):
    write(check(table(np.full(40, .01)), 1, config=FAST), tmp_path)
    assert json.loads((tmp_path / "results.json").read_text())["checks"]["mean"]["values"]["t"] is None
