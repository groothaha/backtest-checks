# backtest-checks

Takes a table of backtest returns and checks it for common reasons a result is not real: luck, too many tries, costs, one good year, or a few lucky days.

It never sees the strategy, only the returns. The same checks can therefore be used on a daily trade, an event study or a market-making simulation.

## Use

```bash
pip install .
backtest-checks returns.csv --trials 10 --out results/
```

The CSV has one row per trade, in any unit:

| date | gross | cost |
|---|---|---|
| 2024-01-02 | 0.0031 | 0.0002 |

`--trials` is how many versions of the strategy were tried, including this one. It is required, because a result cannot be judged without it. The output is `results.json` (with the tool version and the input's SHA-256) and `report.md`.

From Python: `check(returns, trials, placebo=..., null=..., config=Config(...))`.

## Checks

Trades on the same day are combined first, because they are not independent.

| Check | Passes when |
|---|---|
| mean | t of the daily mean is at least 2, corrected for autocorrelation (Newey-West) |
| bootstrap | the 95% block-bootstrap interval of the mean is above 0 |
| costs | the mean stays above 0 with costs 1.5 times higher |
| periods | both halves of the sample are above 0 |
| best_days | the mean stays above 0 without the 3 best days |
| many_tries | the deflated Sharpe ratio is at least 0.95 for the stated number of tries |
| placebo (optional) | the strategy beats a comparison that should have no edge, t at least 2 |
| random_timing (optional) | the strategy beats the same positions shifted to random dates, p at most 0.05 |

The verdict is `pass` only if every check that ran passed. Checks that did not run are listed. Under 30 days of data nothing is judged.

## Does the tool work?

Share of made-up strategies that pass, over 5 years of daily returns (1,000 runs per cell, `examples/pass_rates.py`):

| True Sharpe after costs | 1 tried | 10 tried | 50 tried |
|---|---|---|---|
| 0 | 1.8% | 0.1% | 0.0% |
| 0.5 | 18.0% | 1.8% | 0.2% |
| 1 | 58.1% | 16.5% | 4.2% |
| 1.5 | 91.8% | 55.6% | 27.0% |
| 2 | 99.7% | 91.0% | 69.0% |
| 2.5 | 99.9% | 99.0% | 94.9% |

Taking the best of 50 strategies that have no edge, 66.0% pass if the search is hidden and 0.1% pass if it is stated.

The table also shows the price of this: **the tool is strict**. A real strategy with a Sharpe of 1 usually fails after 10 tries on 5 years of data. A fail means "not shown", not "no edge".

## What it cannot see

- **Look-ahead.** Returns built with future information pass. `examples/look_ahead` shows this, and a test keeps it documented.
- **Trades that could not be made:** shares that cannot be borrowed, fills that would not happen.
- **Missing dead assets** in the input data, or costs that are wrong by more than the stress.
- **An understated `--trials`.** The tool believes the number it is given. It treats tries as independent, which is too strict when they are similar.

## Tests

`pip install .[test] && pytest` checks formulas by hand calculation and simulation, and checks that each rule catches the problem it was made for.

AI tools were used to write the code and draft the text.

Newey and West (1987), *Econometrica* 55. Bailey and López de Prado (2014), "The Deflated Sharpe Ratio", *Journal of Portfolio Management* 40.
