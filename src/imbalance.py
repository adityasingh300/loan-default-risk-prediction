"""Isolate class weighting from threshold choice on natural validation prevalence."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from .config import CFG, MET
from .feature_engineering import pipeline
from .preprocessing import FEATURES
from .evaluate import metrics, threshold_grid, policies


def compare_weights(train, validation):
    rows = []
    with threadpool_limits(limits=CFG["threads"]):
        for weight in (None, "balanced"):
            candidate = pipeline(
                LogisticRegression(
                    C=0.1, class_weight=weight, max_iter=700, random_state=CFG["seed"]
                ),
                scale=True,
            )
            candidate.fit(train[FEATURES], train.loan_default)
            raw = candidate.predict_proba(validation[FEATURES])[:, 1]
            thresholds = policies(threshold_grid(validation.loan_default, raw))
            for rule in ("default", "cost"):
                rows.append(
                    dict(
                        weighting="unweighted" if weight is None else weight,
                        rule=rule,
                        **metrics(validation.loan_default, raw, thresholds[rule]),
                    )
                )
    pd.DataFrame(rows).to_csv(MET / "class_weight_comparison.csv", index=False)
