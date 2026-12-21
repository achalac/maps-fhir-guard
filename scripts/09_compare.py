"""Compare the result tables of two runs, for example the saved results and your own.

  python scripts/09_compare.py results ../again/results

For every table: "same" when all values are equal, otherwise the number of different values and the largest difference of a number.
Columns of run times (names with "seconds") are left out: they depend on the computer. Rows may come in another order.
"""
import sys
from pathlib import Path

import pandas as pd


def compare(a, b):
    a, b = (pd.read_csv(p, dtype=str, keep_default_na=False) for p in (a, b))
    a, b = (t[[c for c in t.columns if "seconds" not in c]] for t in (a, b))
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return f"different shape: {a.shape} and {b.shape}"
    a, b = (t.sort_values(list(t.columns)).reset_index(drop=True) if sorted(map(tuple, a.values)) == sorted(map(tuple, b.values)) else t for t in (a, b))
    differ = a.ne(b)
    if not differ.any().any():
        return "same"
    x, y = (t[differ].apply(pd.to_numeric, errors="coerce") for t in (a, b))
    return f"{int(differ.values.sum())} of {a.size} values differ, largest difference of a number {(x - y).abs().max().max():.3g}, in {', '.join(a.columns[differ.any()])}"


def main(old, new):
    files = sorted(p.relative_to(old) for p in Path(old).rglob("*.csv") if p.name != "done.csv" and not {"early_checks", "pilot", "pilot_run1"} & set(p.relative_to(old).parts))
    for f in files:
        print(f"{f.as_posix():70s} {compare(Path(old) / f, Path(new) / f) if (Path(new) / f).exists() else 'missing in the second folder'}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
