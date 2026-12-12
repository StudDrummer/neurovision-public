"""
Inspect the per-patient .xlsx files in the real Bissig archive to find out
whether they contain extractable covariates (age, sex, etc.) that would
let us run the confounder-adjusted analysis the Research Blueprint always
called for (Section 12 / Part I) — currently NOT possible on real data,
because no covariates are wired in yet. This is diagnostic-only: it does
not assume a schema, it reports exactly what's there so the real loader
can be written against real structure, same pattern as everything else
in this project.

Requires openpyxl (add to requirements.txt if not already present).

Usage:
    python -m neurovision.pipeline.inspect_bissig_covariates
"""
from __future__ import annotations

import sys

from neurovision.data.oct_reader import build_bissig_manifest


def main():
    try:
        manifest = build_bissig_manifest()
    except Exception as e:
        print(f"FAILED to build manifest: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        import openpyxl
    except ImportError:
        print("openpyxl not installed. Run: pip install openpyxl", file=sys.stderr)
        sys.exit(1)

    from pathlib import Path

    row = manifest.iloc[0]
    folder = Path(row["path"])
    xlsx_candidates = sorted(folder.glob("*.xlsx"))
    if not xlsx_candidates:
        print(f"No .xlsx files found in {folder}. Covariate extraction isn't possible from this folder.")
        sys.exit(1)

    xlsx_path = xlsx_candidates[0]
    print(f"Inspecting {xlsx_path.name} for patient {row['patient_id']}\n")

    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        print(f"=== Sheet: {sheet_name} ({ws.max_row} rows x {ws.max_column} cols) ===")
        # Print up to the first 15 rows x 8 cols so this stays readable
        # even if the sheet is large - enough to see the real structure.
        for r in range(1, min(ws.max_row, 15) + 1):
            row_values = [ws.cell(row=r, column=c).value for c in range(1, min(ws.max_column, 8) + 1)]
            if any(v is not None for v in row_values):
                print(f"  row {r}: {row_values}")
        print()

    print("---")
    print("NEXT STEP: paste this entire output back to Claude. If age/sex/vascular-risk")
    print("fields are visible above, a real covariate loader can be written against this")
    print("exact structure, enabling the confounder-adjusted analysis (age, diabetes,")
    print("hypertension) the Research Blueprint has always specified but couldn't run yet")
    print("on real data.")


if __name__ == "__main__":
    main()
