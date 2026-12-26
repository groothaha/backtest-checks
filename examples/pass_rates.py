"""How often made-up strategies pass, by true Sharpe ratio and number of tries."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from backtest_checks import Config, check

SHARPES, TRIALS, RUNS, DAYS = (0, .5, 1, 1.5, 2, 2.5), (1, 10, 50), 1000, 1260


def rate(job):
    i, sharpe, trials = job
    rng = np.random.default_rng([99, i])
    dates, cfg, cost = pd.bdate_range("2010-01-01", periods=DAYS), Config(draws=500), .0001
    ok = 0
    for _ in range(RUNS):
        g = rng.normal(sharpe * .01 / 252**.5 + cost, .01, DAYS)
        ok += check(pd.DataFrame({"date": dates, "gross": g, "cost": cost}), trials, config=cfg)["verdict"] == "pass"
    return ok / RUNS


def best_of_50(seed):
    """Pick the best of 50 no-edge strategies; judge it with the search hidden and stated."""
    rng = np.random.default_rng([7, seed])
    dates, cfg, hits = pd.bdate_range("2010-01-01", periods=DAYS), Config(draws=500), [0, 0]
    for _ in range(100):
        x = rng.normal(0, .01, (50, DAYS))
        t = pd.DataFrame({"date": dates, "gross": x[x.mean(1).argmax()], "cost": .00001})
        for i, trials in enumerate((1, 50)):
            hits[i] += check(t, trials, config=cfg)["verdict"] == "pass"
    return hits


if __name__ == "__main__":
    jobs = [(i, s, t) for i, (s, t) in enumerate((s, t) for s in SHARPES for t in TRIALS)]
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(rate, jobs))
        hidden, stated = np.sum(list(ex.map(best_of_50, range(10))), axis=0) / 1000
    print("| True Sharpe after costs | " + " | ".join(f"{t} tried" for t in TRIALS) + " |\n|" + "---|" * 4)
    for k, s in enumerate(SHARPES):
        print(f"| {s:g} | " + " | ".join(f"{v:.1%}" for v in res[3 * k:3 * k + 3]) + " |")
    print(f"\nBest of 50 strategies with no edge: {hidden:.1%} pass if the search is hidden, {stated:.1%} if it is stated")
