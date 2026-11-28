"""Exercise both import modes, duplicate identities and rejected-only data."""

import sqlite3
from contextlib import closing
import pandas as pd
import pytest
from src import database


@pytest.mark.parametrize("mode", ["full", "fast"])
def test_import_workflow(tmp_path, monkeypatch, mode):
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    db = tmp_path / "loans.db"
    clean = tmp_path / "cohort.parquet"
    monkeypatch.setattr(database, "DB", db)
    monkeypatch.setattr(database, "CLEAN", clean)
    monkeypatch.setattr(database, "MET", metrics)
    monkeypatch.setattr(database, "prepare", lambda: None)
    monkeypatch.setitem(database.CFG, "fast_fraction", 1.0)
    accepted = tmp_path / "accepted_fixture.csv"
    rejected = tmp_path / "rejected_fixture.csv"
    row = {
        "id": "1",
        "loan_amnt": 2500,
        "annual_inc": 50000,
        "issue_d": "Jan-2010",
        "loan_status": "Charged Off",
        "term": "36 months",
        "fico_range_low": 690,
        "fico_range_high": 694,
    }
    pd.DataFrame(
        [
            row,
            row,
            dict(row, id="2", loan_status="Current"),
            dict(row, id="3", issue_d="Jan-2018"),
            dict(row, id="4", loan_status="Fully Paid"),
            dict(row, id="metadata"),
        ]
    ).to_csv(accepted, index=False)
    pd.DataFrame(
        {
            "Amount Requested": [1500, 2000],
            "Application Date": ["2010-04-02", "2010-05-09"],
        }
    ).to_csv(rejected, index=False)
    frame, info = database.import_data(mode, accepted, rejected)
    assert set(frame.id) == {"1", "4"} and frame.loan_default.sum() == 1
    assert info["duplicate_ids_removed"] == 1 and info["invalid_id_rows"] == 1
    assert (
        info["rejected_rows"] == 2 and info["selected"] == 5 and info["retained"] == 4
    )
    assert pd.read_parquet(clean).equals(frame)
    with closing(sqlite3.connect(db)) as con:
        assert con.execute("SELECT count(*) FROM cohort").fetchone() == (2,)
        assert con.execute(
            "SELECT sum(applications) FROM rejected_yearly"
        ).fetchone() == (2,)
