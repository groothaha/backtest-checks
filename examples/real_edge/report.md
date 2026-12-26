# real edge: pass

2000 trades on 2000 days, 2016-01-04 to 2023-09-01. Mean per day after costs: 0.001121. Versions tried: 10.

| Check | Result | Rule | Numbers |
|---|---|---|---|
| mean | pass | t of the daily mean >= 2 | t 5.154, lags 7 |
| bootstrap | pass | 95% interval of the daily mean is above 0 | low 0.0006946, high 0.001538 |
| costs | pass | mean stays above 0 with costs x1.5 | mean 0.001071, break_even_multiple 12.21 |
| periods | pass | both halves of the sample are above 0 | first_half 0.001448, second_half 0.000793, years_positive 8, years 8 |
| best_days | pass | mean stays above 0 without the best 3 days | mean 0.001072 |
| many_tries | pass | deflated Sharpe >= 0.95 after 10 tries | dsr 0.9998 |
| placebo | not run | no placebo returns were given |  |
| random_timing | not run | no random-timing comparison was given |  |

A pass does not rule out look-ahead, missing dead assets, or trades that could not be made.
