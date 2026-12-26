"""Four made-up strategies with known answers. Run: python examples/make_examples.py"""
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_checks import check, write

HERE = Path(__file__).parent
rng = np.random.default_rng(2026)
dates = pd.bdate_range("2016-01-04", periods=2000)
tries = rng.normal(0, .01, (200, 2000))
market = rng.normal(0, .01, 2000)

CASES = {
    # name: (gross return per day, versions tried)
    "real_edge": (rng.normal(.0012, .01, 2000), 10),
    "best_of_200_no_edge": (tries[tries.mean(1).argmax()], 200),
    "edge_smaller_than_costs": (rng.normal(.0002, .002, 2000), 10),
    "look_ahead": (.1 * np.abs(market), 1),   # trades on a direction it could not know
}

for name, (gross, trials) in CASES.items():
    folder = HERE / name
    folder.mkdir(exist_ok=True)
    cost = {"edge_smaller_than_costs": .0002, "best_of_200_no_edge": .00002}.get(name, .0001)
    pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "gross": gross.round(8), "cost": cost}).to_csv(folder / "returns.csv", index=False)
    r = check(folder / "returns.csv", trials)
    write(r, folder, name.replace("_", " "), folder / "returns.csv")
    print(f"{name:26} {r['verdict']:5} failed: {', '.join(r['failed']) or '-'}")
