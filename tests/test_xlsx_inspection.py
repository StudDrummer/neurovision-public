import openpyxl
import pytest

from neurovision.data.xlsx_inspection import describe_workbook


def _write_workbook(path, sheets: dict[str, list[list]]):
    """sheets: {sheet_name: [[row1_values], [row2_values], ...]} -- first
    row of each sheet is treated as the header, matching pandas' default
    read_excel(header=0)."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append(row)
    wb.save(path)


def test_describe_workbook_raises_on_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        describe_workbook(tmp_path / "does_not_exist.xlsx")


def test_describe_workbook_reports_sheet_order_rows_cols_and_exact_column_names(tmp_path):
    path = tmp_path / "wb.xlsx"
    _write_workbook(path, {
        "Data": [["ID", "Age", "Verlaufsform"], [1, 48, 0], [2, 52, 1], [3, 40, 2]],
        "Codebook": [["Code", "Meaning"], [0, "HC"], [1, "RRMS"]],
    })

    sheets = describe_workbook(path)
    assert [s["sheet_name"] for s in sheets] == ["Data", "Codebook"]

    data_sheet = sheets[0]
    assert data_sheet["n_rows"] == 3  # excludes header
    assert data_sheet["n_columns"] == 3
    assert data_sheet["columns"] == ["ID", "Age", "Verlaufsform"]  # exact, unrenamed

    codebook_sheet = sheets[1]
    assert codebook_sheet["n_rows"] == 2
    assert codebook_sheet["columns"] == ["Code", "Meaning"]


def test_describe_workbook_handles_single_sheet_workbook(tmp_path):
    """Matches the real main data file's actual shape: exactly one sheet."""
    path = tmp_path / "wb.xlsx"
    _write_workbook(path, {"Sheet 1": [["ID", "Seite"], [1, 0], [1, 1]]})

    sheets = describe_workbook(path)
    assert len(sheets) == 1
    assert sheets[0]["sheet_name"] == "Sheet 1"
    assert sheets[0]["n_rows"] == 2
    assert sheets[0]["columns"] == ["ID", "Seite"]


def test_describe_workbook_does_not_translate_or_rename_non_ascii_german_column_names(tmp_path):
    """Regression guard: real column names like 'Verlaufsform',
    'Geschlecht', 'MRTAktivität1' (umlaut) must come back byte-for-byte,
    never translated or renamed."""
    path = tmp_path / "wb.xlsx"
    _write_workbook(path, {"Sheet 1": [["Geschlecht", "MRTAktivität1"], [0, 1]]})

    sheets = describe_workbook(path)
    assert sheets[0]["columns"] == ["Geschlecht", "MRTAktivität1"]
