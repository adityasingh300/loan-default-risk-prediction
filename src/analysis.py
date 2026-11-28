import re
import sqlite3
from contextlib import closing
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from .config import ROOT, MET, DB, dump
from .preprocessing import LABELS, BINS
from .train import split_data


def sql_tables():
    tables = {}
    with closing(sqlite3.connect(DB)) as con:
        for name in ("risk_analysis_queries", "data_quality_checks"):
            text = (ROOT / "sql" / (name + ".sql")).read_text(encoding="utf-8-sig")
            parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
            for key, query in zip(parts[1::2], parts[2::2]):
                frame = pd.read_sql_query(query, con)
                frame.to_csv(MET / ("sql_" + key + ".csv"), index=False)
                tables[key] = frame
    return tables


def analyze(d, info):
    tables = sql_tables()
    dump(MET / "portfolio.json", tables["portfolio"].iloc[0].to_dict())
    descriptions = {
        "id": "Loan identifier for deduplication and audit",
        "issue_d": "Origination month (YYYY-MM)",
        "loan_default": "1 = Charged Off, 0 = Fully Paid",
        "loan_status": "Historical servicing status",
        "term": "Contractual duration as received",
        "term_months": "Contractual duration in months",
        "int_rate": "Annual interest rate in percentage points",
        "installment": "Contractual monthly payment in USD",
        "emp_length": "Employment duration as received",
        "grade": "Lender-assigned grade",
        "sub_grade": "Lender-assigned subgrade",
        "earliest_cr_line": "Month of earliest recorded credit line",
        "fico_range_low": "Lower origination FICO bound",
        "fico_range_high": "Upper origination FICO bound",
        "monthly_income": "Positive annual income / 12, USD",
        "annual_payment_to_income": "Annualized installment / positive annual income",
        "loan_to_income": "Requested amount / positive annual income",
        **LABELS,
        **{
            c: f"Left-inclusive bands of {v[0]}: " + ", ".join(v[2])
            for c, v in BINS.items()
        },
    }
    dictionary = pd.DataFrame(
        [
            dict(
                field=c,
                definition=descriptions[c],
                dtype=str(d[c].dtype),
                missing=int(d[c].isna().sum()),
                missing_pct=100 * d[c].isna().mean(),
                distinct=d[c].nunique(),
            )
            for c in d
        ]
    )
    dictionary.to_csv(MET / "data_dictionary.csv", index=False)
    numeric = d.select_dtypes("number").drop(columns="loan_default")
    numeric.describe(percentiles=[0.25, 0.5, 0.75, 0.95, 0.99]).T.to_csv(
        MET / "descriptive_statistics.csv"
    )
    q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
    spread = q3 - q1
    pd.DataFrame(
        {
            "q1": q1,
            "q3": q3,
            "lower_fence": q1 - 1.5 * spread,
            "upper_fence": q3 + 1.5 * spread,
            "outside_fences": (
                (numeric < q1 - 1.5 * spread) | (numeric > q3 + 1.5 * spread)
            ).sum(),
        }
    ).to_csv(MET / "outliers.csv")
    tr = split_data(d)[0]
    fields = [
        "fico_score",
        "dti",
        "annual_inc",
        "loan_amnt",
        "revol_util",
        "credit_history_years",
    ]
    cc = tr[fields + ["loan_default"]].dropna().copy()
    steps = {
        "fico_score": 20,
        "dti": 10,
        "annual_inc": 10000,
        "loan_amnt": 5000,
        "revol_util": 10,
        "credit_history_years": 5,
    }
    X = sm.add_constant(cc[fields].div(pd.Series(steps)))
    fit = sm.GLM(cc.loan_default, X, family=sm.families.Binomial()).fit(cov_type="HC1")
    ci = fit.conf_int()
    pd.DataFrame(
        {
            "increment": pd.Series(steps),
            "odds_ratio": np.exp(fit.params),
            "lower_95": np.exp(ci[0]),
            "upper_95": np.exp(ci[1]),
            "p_value": fit.pvalues,
            "n": len(cc),
            "vif": [variance_inflation_factor(X.values, i) for i in range(X.shape[1])],
        },
        index=X.columns,
    ).drop(index="const").to_csv(MET / "odds_ratios.csv", index_label="feature")
    tests = []
    for field in fields:
        a = tr.loc[tr.loan_default.eq(1), field].dropna()
        b = tr.loc[tr.loan_default.eq(0), field].dropna()
        u, p = mannwhitneyu(a, b)
        tests.append(
            dict(
                field=field,
                test="Mann–Whitney U",
                n=len(a) + len(b),
                statistic=u,
                p_value=p,
                effect=2 * u / (len(a) * len(b)) - 1,
                effect_unit="rank-biserial (default minus paid)",
            )
        )
    for field in ["grade", "purpose", "home_ownership", "term_months"]:
        cross = pd.crosstab(tr[field], tr.loan_default)
        chi, p, _, expected = chi2_contingency(cross)
        tests.append(
            dict(
                field=field,
                test="Pearson chi-square",
                n=cross.values.sum(),
                statistic=chi,
                p_value=p,
                effect=np.sqrt(
                    chi
                    / (cross.values.sum() * min(cross.shape[0] - 1, cross.shape[1] - 1))
                ),
                effect_unit="Cramér's V",
                small_expected_cells=int((expected < 5).sum()),
            )
        )
    pd.DataFrame(tests).to_csv(MET / "statistical_tests.csv", index=False)
    return tables
