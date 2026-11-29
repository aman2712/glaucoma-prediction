"""Reading tables and writing JSON."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_table(path):
    """Read a CSV with every column as text. An empty patient ID stays "" instead of becoming NaN."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def to_plain(value):
    """Turn numpy numbers, tuples and paths into plain JSON values. NaN and infinity become null."""
    if isinstance(value, dict):
        return {str(key): to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    text = json.dumps(to_plain(value), indent=2, allow_nan=False)
    Path(path).write_text(text + "\n")
