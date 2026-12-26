"""Run the checks. Each one returns a status, the rule it used, and its numbers."""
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
    lags: int | None = None      # set to at least the holding period if trades overlap
    block: int | None = None     # bootstrap block length in days
    draws: int = 5000
    cost_stress: float = 1.5     # costs are multiplied by this
    drop_days: int = 3           # best days removed
    min_dsr: float = 0.95
    max_p: float = 0.05          # for a random-timing comparison
    seed: int = 0


def _row(ok, rule, **values):
    return {"status": "pass" if ok else "fail", "rule": rule, "values": values}


def _skip(reason):
    return {"status": "not_run", "rule": reason, "values": {}}


def check(returns, trials, placebo=None, null=None, config=None):
    """Run every applicable check and return a plain dictionary.

    returns: CSV path or table (see load_returns)
    trials:  how many versions of the strategy were tried, including this one.
             Required on purpose: a result cannot be judged without it.
    placebo: returns of a comparison that should have no edge, same format
    null:    (actual, array of values under random timing), see circular_shift_null
    """
    cfg = config or Config()
    if isinstance(trials, bool) or int(trials) != trials or trials < 1:
        raise ValueError("trials must be a whole number of at least 1")
    table = load_returns(returns)
    d = daily(table, cfg.how)
    x, gross, cost = (d[c].to_numpy() for c in ("net", "gross", "cost"))
    n = len(x)
    out = {
        "sample": {"trades": len(table), "days": n,
                   "first": str(d.index[0].date()), "last": str(d.index[-1].date()),
                   "mean_net_per_day": float(x.mean()),
                   "mean_gross_per_day": float(gross.mean()),
                   "win_rate_days": float((x > 0).mean())},
        "trials": int(trials), "config": asdict(cfg),
    }
    if n < cfg.min_days:
        out.update(verdict="insufficient_data", checks={}, failed=[], not_run=[])
        return out

    c = {}
    t = stats.nw_tstat(x, cfg.lags)
    c["mean"] = _row(t >= cfg.min_t, f"t of the daily mean >= {cfg.min_t:g}",
                     t=t, lags=stats.auto_lags(n) if cfg.lags is None else cfg.lags)

    lo, hi = stats.block_bootstrap_ci(x, cfg.block, cfg.draws, seed=cfg.seed)
    c["bootstrap"] = _row(lo > 0, "95% interval of the daily mean is above 0", low=lo, high=hi)

    # A rebate is income, not a cost, so stress only what is paid.
    paid, rebate = np.maximum(cost, 0), np.minimum(cost, 0)
    stressed = float((gross - rebate - cfg.cost_stress * paid).mean())
    if paid.sum() > 0:
        c["costs"] = _row(stressed > 0, f"mean stays above 0 with costs x{cfg.cost_stress:g}",
                          mean=stressed, break_even_multiple=float((gross - rebate).sum() / paid.sum()))
    else:
        c["costs"] = _row(False, "a backtest without any costs cannot pass", mean=stressed)

    a, b = x[: n // 2], x[n // 2 :]
    years = d["net"].groupby(d.index.year).mean()
    c["periods"] = _row(a.mean() > 0 and b.mean() > 0, "both halves of the sample are above 0",
                        first_half=float(a.mean()), second_half=float(b.mean()),
                        years_positive=int((years > 0).sum()), years=len(years),
                        by_year={str(y): float(v) for y, v in years.items()})

    kept = np.sort(x)[: n - cfg.drop_days] if cfg.drop_days else x
    c["best_days"] = _row(kept.mean() > 0, f"mean stays above 0 without the best {cfg.drop_days} days",
                          mean=float(kept.mean()))

    dsr = stats.deflated_sharpe(x, int(trials))
    c["many_tries"] = _row(dsr >= cfg.min_dsr, f"deflated Sharpe >= {cfg.min_dsr:g} after {trials} tries", dsr=dsr)

    if placebo is None:
        c["placebo"] = _skip("no placebo returns were given")
    else:
        p = daily(load_returns(placebo), cfg.how)["net"]
        common = d.index.intersection(p.index)
        paired = len(common) >= max(cfg.min_days, 0.8 * n)
        if paired:
            td = stats.nw_tstat((d["net"].loc[common] - p.loc[common]).to_numpy(), cfg.lags)
        elif len(p) >= cfg.min_days:
            td = stats.welch_t(x, p.to_numpy())
        if paired or len(p) >= cfg.min_days:
            c["placebo"] = _row(td >= cfg.min_t, f"t of (strategy - placebo) >= {cfg.min_t:g}", t=td,
                                placebo_mean=float(p.mean()), method="same days" if paired else "separate samples")
        else:
            c["placebo"] = _skip(f"placebo has fewer than {cfg.min_days} days")

    if null is None:
        c["random_timing"] = _skip("no random-timing comparison was given")
    else:
        actual, draws = float(null[0]), np.asarray(null[1], float)
        if len(draws) < 100 or not np.isfinite(draws).all():
            raise ValueError("null needs at least 100 finite draws")
        pv = (1 + (draws >= actual).sum()) / (1 + len(draws))
        c["random_timing"] = _row(pv <= cfg.max_p, f"beats random timing with p <= {cfg.max_p:g}",
                                  p=float(pv), actual=actual, random_mean=float(draws.mean()))

    out["checks"] = c
    out["failed"] = [k for k, v in c.items() if v["status"] == "fail"]
    out["not_run"] = [k for k, v in c.items() if v["status"] == "not_run"]
    out["verdict"] = "fail" if out["failed"] else "pass"
    return out
