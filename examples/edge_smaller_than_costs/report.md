# edge smaller than costs: fail

2000 trades on 2000 days, 2016-01-04 to 2023-09-01. Mean per day after costs: -1.755e-05. Versions tried: 10.

| Check | Result | Rule | Numbers |
|---|---|---|---|
| mean | fail | t of the daily mean >= 2 | t -0.3974, lags 7 |
| bootstrap | fail | 95% interval of the daily mean is above 0 | low -9.988e-05, high 6.738e-05 |
| costs | fail | mean stays above 0 with costs x1.5 | mean -0.0001176, break_even_multiple 0.9122 |
| periods | fail | both halves of the sample are above 0 | first_half 1.543e-05, second_half -5.054e-05, years_positive 5, years 8 |
| best_days | fail | mean stays above 0 without the best 3 days | mean -2.743e-05 |
| many_tries | fail | deflated Sharpe >= 0.95 after 10 tries | dsr 0.02485 |
| placebo | not run | no placebo returns were given |  |
| random_timing | not run | no random-timing comparison was given |  |

A pass does not rule out look-ahead, missing dead assets, or trades that could not be made.
