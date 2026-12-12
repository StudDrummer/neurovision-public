import numpy as np
import pandas as pd
import pytest

from neurovision.pipeline import run_clinic_validation as cv


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(cv, "N_REPEATS", 2)
    monkeypatch.setattr(cv, "N_BOOTSTRAP", 50)


def test_fixed_references_match_calculator():
    html = open("prototype/gcipl_calculator.html").read()
    for key, ref in [("kramer", cv.FIXED_REFERENCES["spectralis"]), ("b22", cv.FIXED_REFERENCES["cirrus"])]:
        line = next(l for l in html.splitlines() if l.strip().startswith(f"{key}:"))
        for field in ("a", "age", "female", "sd"):
            value = float(line.split(f" {field}: ")[1].split(",")[0])
            assert value == ref[field]


def test_fixed_z_known_value():
    ref = cv.FIXED_REFERENCES["spectralis"]
    people = pd.DataFrame({"device": ["spectralis"], "age": [40.0], "is_female": [1.0],
                           "gcipl_um": [ref["a"] + ref["age"] * 40 + ref["female"] - 2 * ref["sd"]]})
    assert cv.fixed_z(people)[0] == pytest.approx(-2.0)


def test_validate_rejects_bad_rows():
    eyes = cv.simulate(n_con=5, n_pat=5)
    bad = eyes.copy()
    bad.loc[0, "eye"] = "left"
    with pytest.raises(ValueError, match="eye"):
        cv.validate(bad)
    dup = pd.concat([eyes, eyes.iloc[[0]]])
    with pytest.raises(ValueError, match="same participant"):
        cv.validate(dup)
    mixed = eyes.copy()
    mixed.loc[1, "age"] = mixed.loc[1, "age"] + 1  # row 1 is S0000 OS
    with pytest.raises(ValueError, match="differs"):
        cv.validate(mixed)


def test_people_are_one_row_each_and_ied():
    eyes = cv.simulate(n_con=10, n_pat=10)
    eyes["qc_pass"] = 1
    people = cv.to_people(cv.validate(eyes))
    assert people["participant_id"].is_unique and len(people) == 20
    first = eyes[eyes["participant_id"] == "S0000"].set_index("eye")["gcipl_um"]
    row = people.set_index("participant_id").loc["S0000"]
    assert row["ied"] == pytest.approx(abs(first["OD"] - first["OS"]))
    assert row["gcipl_um"] == pytest.approx(first.mean())


def test_run_on_simulated_export(capsys):
    out = cv.run(cv.simulate(n_con=40, n_pat=40))
    text = capsys.readouterr().out
    assert "UNDERPOWERED" in text and "P4 combined" in text
    assert isinstance(out, dict)


def test_run_refuses_mixed_devices():
    eyes = pd.concat([cv.simulate(n_con=5, n_pat=5),
                      cv.simulate(n_con=5, n_pat=5, device="cirrus").assign(
                          participant_id=lambda d: "C" + d["participant_id"])])
    with pytest.raises(ValueError, match="more than one device"):
        cv.run(eyes)


def test_missing_required_column(tmp_path):
    p = tmp_path / "x.csv"
    cv.simulate(n_con=2, n_pat=2).drop(columns="qc_pass").to_csv(p, index=False)
    with pytest.raises(ValueError, match="qc_pass"):
        cv.load_export(p)


def test_different_definition_skips_p1(capsys):
    out = cv.run(cv.simulate(n_con=30, n_pat=30), same_definition=False)
    assert "p1_auroc" not in out and "P1 not applicable" in capsys.readouterr().out
