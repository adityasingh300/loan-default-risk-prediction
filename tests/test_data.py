from contextlib import closing
import gzip, sqlite3, zipfile
import pandas as pd
import pytest
from src.data_loader import locate, schema, source
from src.config import DB, MET, read
from src.preprocessing import clean, FEATURES
from src.feature_engineering import engineer
from src.train import split_data, cv_folds


@pytest.mark.parametrize("ext", ["csv", "csv.gz", "zip"])
def test_source_formats(tmp_path, ext):
    payload = b"id,loan_status\n1,Charged Off\n"
    path = tmp_path / ("accepted_test." + ext)
    if ext == "csv":
        path.write_bytes(payload)
    elif ext == "csv.gz":
        path.write_bytes(gzip.compress(payload))
    else:
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("dir/accepted_test.csv", payload)
    assert locate("accepted", path) == path
    assert schema(path, "accepted") == ["id", "loan_status"]
    with source(path, "accepted") as f:
        assert len(pd.read_csv(f)) == 1


def test_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing accepted"):
        locate("accepted", tmp_path / "absent.csv")


def test_sql_and_target(cohort):
    with closing(sqlite3.connect(DB)) as con:
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        n, events, ids = con.execute(
            "SELECT count(*),sum(loan_default),count(distinct id) FROM cohort"
        ).fetchone()
        assert n == ids == len(cohort) and events == cohort.loan_default.sum()
    assert set(cohort.loan_status) == {"Charged Off", "Fully Paid"}
    assert (cohort.loan_status.eq("Charged Off") == cohort.loan_default).all()


def test_whole_month_splits(cohort):
    tr, cal, val, test = split_data(cohort)
    assert (
        tr.issue_d.max()
        < cal.issue_d.min()
        <= cal.issue_d.max()
        < val.issue_d.min()
        <= val.issue_d.max()
        < test.issue_d.min()
    )
    for a, b in cv_folds(tr):
        assert tr.iloc[a].issue_d.max() < tr.iloc[b].issue_d.min()
    assert test.issue_d.max() <= read(MET / "data_quality.json")["maturity_cutoff"]


def test_cleaning_boundaries():
    d = clean(
        pd.DataFrame(
            [
                dict(
                    id="1",
                    term=" 36 months",
                    emp_length="< 1 year",
                    issue_d="Jan-2015",
                    earliest_cr_line="Jan-2005",
                    annual_inc="0",
                    loan_amnt=3500,
                    revol_util="82.5%",
                    fico_range_low=680,
                    fico_range_high=684,
                    loan_status="Current",
                )
            ]
        )
    )
    x = d.iloc[0]
    assert (
        x.emp_years,
        x.term_months,
        x.fico_score,
        x.revol_util,
        x.credit_history_years,
    ) == (0, 36, 682, 82.5, 10)
    assert pd.isna(x.loan_default) and pd.isna(x.loan_to_income)
    x = clean(
        pd.DataFrame(
            [dict(issue_d="invalid", earliest_cr_line="Jan-2005", annual_inc=-5)]
        )
    ).iloc[0]
    assert pd.isna(x.credit_history_years) and pd.isna(x.annual_inc)


def test_engineered_features(applicant):
    d = applicant.assign(loan_amnt=20000, annual_inc=80000, open_acc=5, total_acc=10)
    e = engineer(d).iloc[0]
    assert e.loan_to_income == 0.25 and e.open_account_ratio == 0.5
    e = engineer(d.assign(annual_inc=0, total_acc=0)).iloc[0]
    assert pd.isna(e.loan_to_income) and pd.isna(e.open_account_ratio)


def test_leakage_allowlist(bundle):
    banned = {
        "grade",
        "sub_grade",
        "int_rate",
        "installment",
        "total_pymnt",
        "loan_default",
        "loan_status",
        "term",
        "issue_d",
        "id",
        "zip_code",
        "recoveries",
        "last_fico_range_low",
        "funded_amnt",
    }
    assert set(bundle[1]["features"]).isdisjoint(banned)
    assert (
        list(bundle[0].pipeline.named_steps["features"].feature_names_in_) == FEATURES
    )
    audit = pd.read_csv(MET / "feature_audit.csv")
    assert (
        audit.source_field.is_unique
        and len(audit) == bundle[1]["data"]["accepted_columns"]
    )


def test_portfolio_and_source_reconciliation(cohort):
    import math

    kpi = read(MET / "portfolio.json")
    info = read(MET / "data_quality.json")
    assert sum(info["full_status_counts"].values()) == info["valid_accepted_ids"]
    assert info["cohort_rows"] + info["excluded_after_sampling"] == info["retained"]
    assert kpi["loans"] == len(cohort)
    assert math.isclose(kpi["default_rate"], cohort.loan_default.mean())
    assert math.isclose(kpi["exposure"], cohort.loan_amnt.sum())
    assert math.isclose(
        kpi["defaulted_principal"],
        cohort.loc[cohort.loan_default.eq(1), "loan_amnt"].sum(),
    )
    rejected = pd.read_csv(MET / "sql_rejected_yearly.csv")
    assert rejected.applications.sum() == info["rejected_rows"]
