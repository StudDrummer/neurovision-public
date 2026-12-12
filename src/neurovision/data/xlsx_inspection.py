"""
Generic, dataset-agnostic .xlsx structural inspection: sheet names, shape,
and column names exactly as written (no renaming/translation). Used by
both ms_oct_large_reader.py (the real data file) and any reference/
source-data file that only needs its structure reported, not its content
analyzed.

CONFIRMED REAL QUIRK (2026-10-05, on the real Kraemer et al. Nat Commun
2024 data_04112023_JK_FINAL.xlsx): calling
`openpyxl.load_workbook(path, read_only=True).iter_rows()` directly on
that file's single sheet stops after the HEADER row (returns 1 row, 1
cell) despite the underlying sheet XML genuinely containing 3023 `<row>`
elements with 83 cells each (confirmed by parsing the raw XML by hand) --
a real openpyxl read-only-mode parsing quirk on this specific file, not a
corrupt/truncated archive. `pandas.read_excel(path, engine="openpyxl")`
reads the SAME file correctly (3022 data rows x 83 columns, confirmed).
For this reason, every function here goes through pandas, never through
a raw `openpyxl.load_workbook(..., read_only=True).iter_rows()` call.

Separately, `openpyxl.load_workbook(path)` WITHOUT read_only=True crashes
on this file with `KeyError: "There is no item named 'xl/drawings/
drawing1.xml' in the archive"` -- a dangling drawing relationship with no
matching part, likely left over from a deleted chart/image during the
file's editing history. pandas' read path does not hit this either.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def describe_workbook(path: Path) -> list[dict]:
    """
    For every sheet in the real .xlsx at `path`: its name, number of data
    rows (excluding the header row), number of columns, and the exact
    column names as written in row 1 (no renaming/translation/reordering).
    Returns a list of dicts, one per sheet, in the workbook's own sheet
    order.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    xl = pd.ExcelFile(path, engine="openpyxl")
    sheets = []
    for name in xl.sheet_names:
        df = xl.parse(name)
        sheets.append({
            "sheet_name": name,
            "n_rows": len(df),
            "n_columns": len(df.columns),
            "columns": list(df.columns),
        })
    return sheets
