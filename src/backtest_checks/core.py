"""Run the checks and return one plain dictionary."""
from dataclasses import asdict, dataclass

import numpy as np

from . import stats
from .data import daily, load_returns


@dataclass(frozen=True)
class Config:
    """Pass rules. Fix these before looking at the result."""
    how: str = "mean"            # how trades of one day are combined
    min_days: int = 30           # below this nothing is judged
    min_t: float = 2.0
    lags: int | None = None      # at least the holding period if trades overlap
    block: int | None = None     # bootstrap block length in days
    draws: int = 5000
    cost_stress: float = 1.5     # costs are multiplied by this
    drop_days: int = 3           # best days removed
    min_dsr: float = 0.95
    max_p: float = 0.05          # for the random-timing comparison
    seed: int = 0


def _placebo_t(net, other, cfg):
    """Paired by day if the dates mostly match, otherwise two separate samples."""
    both = net.index.intersection(other.index)
    if len(both) >= max(cfg.min_days, 0.8 * len(net)):
        return stats.nw_tstat(net[both] - other[both], cfg.lags), "same days"
    return stats.welch_t(net, other), "separate samples"


def check(returns, trials, placebo=None, null=None, config=None):
    """Judge a table of returns (see load_returns).

    trials:  versions of the strategy tried, including this one. Required on purpose.
    placebo: returns of a comparison that should have no edge, same format
    null:    (actual, values under random timing), see circular_shift_null
    """
    if isinstance(trials, bool) or trials != int(trials) or trials < 1:
        raise ValueError("trials must be a whole number of at least 1")
    cfg = config or Config()
    table = load_returns(returns)
    d = daily(table, cfg.how)
    net, x, n = d["net"], d["net"].to_numpy(), len(d)
    checks = {}

    def add(name, ok, rule, **values):
        status = "not_run" if ok is None else "pass" if ok else "fail"
        checks[name] = {"status": status, "rule": rule, "values": values}

    if n >= cfg.min_days:
        t = stats.nw_tstat(x, cfg.lags)
        add("mean", t >= cfg.min_t, f"t of the daily mean >= {cfg.min_t:g}",
            t=t, lags=stats.auto_lags(n) if cfg.lags is None else cfg.lags)

        low, high = stats.block_bootstrap_ci(x, cfg.block, cfg.draws, seed=cfg.seed)
        add("bootstrap", low > 0, "95% interval of the daily mean is above 0", low=low, high=high)

        paid = d["cost"].clip(lower=0)                     # a rebate is income, so it is not stressed
        income = net + paid
        stressed = float((income - cfg.cost_stress * paid).mean())
        if paid.any():
            add("costs", stressed > 0, f"mean stays above 0 with costs x{cfg.cost_stress:g}",
                mean=stressed, break_even_multiple=float(income.sum() / paid.sum()))
        else:
            add("costs", False, "a backtest without any costs cannot pass", mean=stressed)

        first, second = float(x[: n // 2].mean()), float(x[n // 2 :].mean())
        years = net.groupby(d.index.year).mean()
        add("periods", min(first, second) > 0, "both halves of the sample are above 0",
            first_half=first, second_half=second, years_positive=int((years > 0).sum()), years=len(years),
            by_year={str(y): float(v) for y, v in years.items()})

        rest = float(np.sort(x)[: n - cfg.drop_days].mean())
        add("best_days", rest > 0, f"mean stays above 0 without the best {cfg.drop_days} days", mean=rest)

        dsr = stats.deflated_sharpe(x, trials)
        add("many_tries", dsr >= cfg.min_dsr, f"deflated Sharpe >= {cfg.min_dsr:g} after {trials} tries", dsr=dsr)

        other = None if placebo is None else daily(load_returns(placebo), cfg.how)["net"]
        if other is None or len(other) < cfg.min_days:
            add("placebo", None, "no placebo returns were given" if other is None
                else f"placebo has fewer than {cfg.min_days} days")
        else:
            t, method = _placebo_t(net, other, cfg)
            add("placebo", t >= cfg.min_t, f"t of (strategy - placebo) >= {cfg.min_t:g}",
                t=t, placebo_mean=float(other.mean()), method=method)

        if null is None:
            add("random_timing", None, "no random-timing comparison was given")
        else:
            actual, draws = float(null[0]), np.asarray(null[1], float)
            if len(draws) < 100 or not np.isfinite(draws).all():
                raise ValueError("null needs at least 100 finite draws")
            p = float((1 + (draws >= actual).sum()) / (1 + len(draws)))
            add("random_timing", p <= cfg.max_p, f"beats random timing with p <= {cfg.max_p:g}",
                p=p, actual=actual, random_mean=float(draws.mean()))

    having = lambda status: [k for k, v in checks.items() if v["status"] == status]
    return {
        "sample": {"trades": len(table), "days": n,
                   "first": str(d.index[0].date()), "last": str(d.index[-1].date()),
                   "mean_net_per_day": float(net.mean()), "mean_gross_per_day": float(d["gross"].mean()),
                   "win_rate_days": float((net > 0).mean())},
        "trials": int(trials), "config": asdict(cfg), "checks": checks,
        "failed": having("fail"), "not_run": having("not_run"),
        "verdict": "insufficient_data" if not checks else "fail" if having("fail") else "pass",
    }
