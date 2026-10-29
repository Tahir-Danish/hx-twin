"""Build data/processed/ from the raw RP-1043 workbooks.

For every day in params.yaml (days.*): the 10 s stream and the workbook's steady-state table, converted to SI, with
the day's labels. Raw files are only read. Takes a few minutes (the .xls files are slow to parse).
Run:  python scripts/build_dataset.py
"""
from __future__ import annotations

import time

from hxtwin import rp1043


def main() -> None:
    start = time.time()
    summary = rp1043.build_processed()
    print(summary.to_string(index=False))
    print(f"\nwrote {len(summary)} days to {rp1043.PROCESSED} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
