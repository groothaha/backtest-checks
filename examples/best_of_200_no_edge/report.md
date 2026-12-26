# best of 200 no edge: fail

2000 trades on 2000 days, 2016-01-04 to 2023-09-01. Mean per day after costs: 0.000458. Versions tried: 200.

| Check | Result | Rule | Numbers |
|---|---|---|---|
| mean | pass | t of the daily mean >= 2 | t 2.086, lags 7 |
| bootstrap | pass | 95% interval of the daily mean is above 0 | low 4.106e-05, high 0.0008925 |
| costs | pass | mean stays above 0 with costs x1.5 | mean 0.000448, break_even_multiple 23.9 |
| periods | fail | both halves of the sample are above 0 | first_half -2.011e-05, second_half 0.000936, years_positive 4, years 8 |
| best_days | pass | mean stays above 0 without the best 3 days | mean 0.000412 |
| many_tries | fail | deflated Sharpe >= 0.95 after 200 tries | dsr 0.2444 |
| placebo | not run | no placebo returns were given |  |
| random_timing | not run | no random-timing comparison was given |  |

A pass does not rule out look-ahead, missing dead assets, or trades that could not be made.
