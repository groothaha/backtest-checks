"""Checks a table of backtest returns for common reasons a result is not real."""
from .core import Config, check
from .data import daily, load_returns
from .nulls import circular_shift_null
from .report import to_markdown, write

__version__ = "0.1.0"
__all__ = ["Config", "check", "daily", "load_returns", "circular_shift_null",
           "to_markdown", "write", "__version__"]
