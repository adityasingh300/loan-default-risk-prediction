import numpy as np
import pandas as pd

RAW = """id loan_amnt term int_rate installment grade sub_grade emp_length home_ownership
annual_inc issue_d loan_status purpose dti delinq_2yrs earliest_cr_line fico_range_low
fico_range_high open_acc revol_util total_acc pub_rec_bankruptcies""".split()
REQUIRED = {
    "id",
    "issue_d",
    "loan_status",
    "term",
    "loan_amnt",
    "annual_inc",
    "fico_range_low",
    "fico_range_high",
}
BOUNDS = {
    "loan_amnt": (0, None),
    "annual_inc": (0, None),
    "fico_score": (300, 850),
    "dti": (0, None),
    "revol_util": (0, None),
    "emp_years": (0, 10),
    "credit_history_years": (0, 110),
    "open_acc": (0, None),
    "total_acc": (0, None),
    "delinq_2yrs": (0, None),
    "pub_rec_bankruptcies": (0, None),
}
CATS = ["purpose", "home_ownership"]
FEATURES = list(BOUNDS) + CATS
LABELS = {
    "loan_amnt": "Requested loan ($)",
    "annual_inc": "Annual income ($)",
    "fico_score": "FICO midpoint",
    "dti": "Debt-to-income (%)",
    "revol_util": "Revolving utilization (%)",
    "emp_years": "Employment (years, 10 = 10+)",
    "credit_history_years": "Credit history (years)",
    "open_acc": "Open credit accounts",
    "total_acc": "Total credit accounts",
    "delinq_2yrs": "Delinquencies in two years",
    "pub_rec_bankruptcies": "Public bankruptcies",
    "purpose": "Loan purpose",
    "home_ownership": "Housing tenure",
}
BINS = {
    "fico_band": (
        "fico_score",
        [0, 660, 680, 700, 720, 750, np.inf],
        ["<660", "660–679", "680–699", "700–719", "720–749", "750+"],
    ),
    "income_band": (
        "annual_inc",
        [0, 40000, 60000, 80000, 100000, 150000, np.inf],
        ["<40k", "40–60k", "60–80k", "80–100k", "100–150k", "150k+"],
    ),
    "dti_band": (
        "dti",
        [0, 10, 20, 30, 40, np.inf],
        ["<10", "10–20", "20–30", "30–40", "40+"],
    ),
    "util_band": (
        "revol_util",
        [0, 25, 50, 75, 100, np.inf],
        ["<25", "25–50", "50–75", "75–100", "100+"],
    ),
    "amount_band": (
        "loan_amnt",
        [0, 5000, 10000, 20000, 30000, np.inf],
        ["<5k", "5–10k", "10–20k", "20–30k", "30k+"],
    ),
}


def numbers(s):
    return (
        pd.to_numeric(s.astype("string").str.strip().str.rstrip("%"), errors="coerce")
        .astype(float)
        .replace([np.inf, -np.inf], np.nan)
    )


def clean(raw):
    d = raw.reindex(columns=RAW).copy()
    for col in (
        "loan_amnt",
        "annual_inc",
        "int_rate",
        "installment",
        "fico_range_low",
        "fico_range_high",
        "dti",
        "revol_util",
        "open_acc",
        "total_acc",
        "delinq_2yrs",
        "pub_rec_bankruptcies",
    ):
        d[col] = numbers(d[col])
    for col in ("issue_d", "earliest_cr_line"):
        d[col] = pd.to_datetime(d[col], format="%b-%Y", errors="coerce")
    d["term_months"] = numbers(
        d.term.astype("string").str.extract(r"(\d+)", expand=False)
    )
    d["emp_years"] = numbers(
        d.emp_length.astype("string").str.extract(r"(\d+)", expand=False)
    ).mask(d.emp_length.astype("string").str.contains("<", na=False), 0)
    d["fico_score"] = ((d.fico_range_low + d.fico_range_high) / 2).where(
        d.fico_range_low <= d.fico_range_high
    )
    d["credit_history_years"] = (
        (d.issue_d.dt.year - d.earliest_cr_line.dt.year) * 12
        + d.issue_d.dt.month
        - d.earliest_cr_line.dt.month
    ) / 12
    for col, (low, high) in BOUNDS.items():
        d[col] = d[col].where(d[col] >= low)
        if high is not None:
            d[col] = d[col].where(d[col] <= high)
    d["loan_amnt"] = d.loan_amnt.where(d.loan_amnt > 0)
    for c in CATS + ["loan_status", "grade", "sub_grade"]:
        d[c] = d[c].astype("string").str.strip().replace("", pd.NA)
    d["purpose"] = d.purpose.str.lower()
    d["home_ownership"] = d.home_ownership.str.upper()
    d["loan_default"] = d.loan_status.map({"Fully Paid": 0, "Charged Off": 1})
    for col, (field, bins, labels) in BINS.items():
        d[col] = (
            pd.cut(d[field], bins, labels=labels, right=False)
            .astype("string")
            .fillna("Unknown")
        )
    inc = d.annual_inc.where(d.annual_inc > 0)
    d["monthly_income"] = inc / 12
    d["annual_payment_to_income"] = d.installment * 12 / inc
    d["loan_to_income"] = d.loan_amnt / inc
    d["issue_d"] = d.issue_d.dt.strftime("%Y-%m")
    d["earliest_cr_line"] = d.earliest_cr_line.dt.strftime("%Y-%m")
    return d
