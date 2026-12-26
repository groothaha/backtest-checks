"""Check a CSV of backtest returns."""
import argparse

from . import Config, __version__, check, to_markdown, write


def main(argv=None):
    p = argparse.ArgumentParser(prog="backtest-checks", description=__doc__)
    p.add_argument("returns", help="CSV with date, gross, cost")
    p.add_argument("--trials", type=int, required=True, help="versions of the strategy tried, including this one")
    p.add_argument("--placebo", help="CSV in the same format")
    p.add_argument("--how", choices=["mean", "sum"], default="mean")
    p.add_argument("--lags", type=int, help="at least the holding period in days if trades overlap")
    p.add_argument("--name", default="Strategy")
    p.add_argument("--out", help="folder for results.json and report.md")
    p.add_argument("--version", action="version", version=__version__)
    a = p.parse_args(argv)
    try:
        r = check(a.returns, a.trials, placebo=a.placebo, config=Config(how=a.how, lags=a.lags))
    except (ValueError, OSError) as err:
        p.error(str(err))
    print(to_markdown(r, a.name))
    if a.out:
        write(r, a.out, a.name, a.returns)


if __name__ == "__main__":
    main()
