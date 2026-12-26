"""Write results.json and a short Markdown report. Same input, same output."""
import hashlib
import json
import math
from pathlib import Path


def _clean(v):
    if isinstance(v, dict):
        return {k: _clean(w) for k, w in v.items()}
    if isinstance(v, list):
        return [_clean(w) for w in v]
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _fmt(v):
    return "n/a" if v is None else f"{v:.4g}" if isinstance(v, float) else str(v)


def to_markdown(result, name="Strategy"):
    r = _clean(result)
    s = r["sample"]
    lines = [f"# {name}: {r['verdict'].replace('_', ' ')}", "",
             f"{s['trades']} trades on {s['days']} days, {s['first']} to {s['last']}. "
             f"Mean per day after costs: {_fmt(s['mean_net_per_day'])}. Versions tried: {r['trials']}.", ""]
    if r["checks"]:
        lines += ["| Check | Result | Rule | Numbers |", "|---|---|---|---|"]
        for k, v in r["checks"].items():
            nums = ", ".join(f"{a} {_fmt(b)}" for a, b in v["values"].items() if not isinstance(b, dict))
            lines.append(f"| {k} | {v['status'].replace('_', ' ')} | {v['rule']} | {nums} |")
    else:
        lines.append(f"Fewer than {r['config']['min_days']} days, so nothing was judged.")
    lines += ["", "A pass does not rule out look-ahead, missing dead assets, or trades that could not be made.", ""]
    return "\n".join(lines)


def write(result, folder, name="Strategy", source=None):
    """Write both files. `source` is the input CSV, recorded by its SHA-256."""
    from . import __version__
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = {"tool": "backtest-checks", "version": __version__, "name": name,
            "input_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest() if source else None,
            **_clean(result)}
    (folder / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (folder / "report.md").write_text(to_markdown(result, name))
