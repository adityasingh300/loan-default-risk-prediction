import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .preprocessing import BOUNDS, CATS

ENGINEERED = [
    "loan_to_income",
    "open_account_ratio",
    "any_delinquency",
    "any_bankruptcy",
]


def engineer(frame):
    d = frame.copy()
    d["loan_to_income"] = d.loan_amnt / d.annual_inc.where(d.annual_inc > 0)
    d["open_account_ratio"] = d.open_acc / d.total_acc.where(d.total_acc > 0)
    for source, field in [
        ("delinq_2yrs", "any_delinquency"),
        ("pub_rec_bankruptcies", "any_bankruptcy"),
    ]:
        d[field] = d[source].gt(0).astype(float).where(d[source].notna())
    for field in CATS + (["grade"] if "grade" in d else []):
        d[field] = d[field].astype(object).where(d[field].notna(), np.nan)
    return d.replace([np.inf, -np.inf], np.nan)


class FinancialFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        return engineer(X.loc[:, self.feature_names_in_])


def pipeline(estimator, scale=False, priced=False):
    num_steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    prep = ColumnTransformer(
        [
            ("number", Pipeline(num_steps), list(BOUNDS) + ENGINEERED),
            ("category", cat, CATS + (["grade"] if priced else [])),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("features", FinancialFeatures()),
            ("prepare", prep),
            ("classifier", estimator),
        ]
    )
