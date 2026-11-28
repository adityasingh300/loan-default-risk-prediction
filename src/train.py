from datetime import datetime, timezone
import time
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
from .imbalance import compare_weights
from .config import CFG, MET, MODEL, dump
from .preprocessing import FEATURES, CATS
from .feature_engineering import pipeline
from .risk_scoring import ProbabilityModel, risk_band
from .evaluate import metrics, policies, curves, threshold_grid


def cutoff(d, q):
    counts = d.groupby("issue_d", sort=True).size().cumsum()
    return (counts / len(d) - q).abs().idxmin()


def split_data(d):
    boundaries = [cutoff(d, q) for q in (0.68, 0.76, 0.85)]
    months = d.issue_d
    parts = [
        d[months <= boundaries[0]],
        d[(months > boundaries[0]) & (months <= boundaries[1])],
        d[(months > boundaries[1]) & (months <= boundaries[2])],
        d[months > boundaries[2]],
    ]
    if any(p.loan_default.nunique() < 2 for p in parts):
        raise ValueError(
            "Each chronological split needs both outcomes. Increase the sample or supply more vintages."
        )
    return [p.reset_index(drop=True) for p in parts]


def cv_folds(d):
    ends = [cutoff(d, q) for q in (0.45, 0.70, 1)]
    return [
        (
            np.flatnonzero(d.issue_d <= a),
            np.flatnonzero((d.issue_d > a) & (d.issue_d <= b)),
        )
        for a, b in zip(ends, ends[1:])
    ]


def train(d, info):
    with threadpool_limits(limits=CFG["threads"]):
        return _train(d, info)


def _train(d, info):
    tr, cal, val, test = split_data(d)
    X, y = tr[FEATURES], tr.loan_default
    seed = CFG["seed"]
    lr = LogisticRegression(max_iter=700, solver="lbfgs", random_state=seed)
    forest = RandomForestClassifier(random_state=seed, n_jobs=CFG["threads"])
    tree_count = CFG["forest_trees"]
    specs = [
        ("Prior baseline", DummyClassifier(strategy="prior"), None),
        (
            "Logistic regression",
            lr,
            [
                {
                    "classifier__C": [0.1, 1.0],
                    "classifier__class_weight": [None, "balanced"],
                },
                {
                    "classifier__solver": ["liblinear"],
                    "classifier__l1_ratio": [1.0],
                    "classifier__C": [0.15],
                    "classifier__class_weight": [None],
                },
            ],
        ),
        (
            "Decision tree",
            DecisionTreeClassifier(max_depth=5, min_samples_leaf=70, random_state=seed),
            None,
        ),
        (
            "Random forest",
            forest,
            [
                {
                    "classifier__n_estimators": [tree_count],
                    "classifier__max_depth": [10],
                    "classifier__min_samples_leaf": [12],
                    "classifier__min_samples_split": [24],
                    "classifier__max_features": ["sqrt"],
                    "classifier__class_weight": [None],
                },
                {
                    "classifier__n_estimators": [tree_count + 15],
                    "classifier__max_depth": [14],
                    "classifier__min_samples_leaf": [18],
                    "classifier__min_samples_split": [40],
                    "classifier__max_features": [0.6],
                    "classifier__class_weight": ["balanced_subsample"],
                },
            ],
        ),
        (
            "Gradient boosting",
            HistGradientBoostingClassifier(
                max_iter=CFG["boost_iterations"],
                max_leaf_nodes=15,
                l2_regularization=3,
                early_stopping=False,
                random_state=seed,
            ),
            None,
        ),
    ]
    models, rows, grids, curve_data, tuning, calib_rows = {}, [], {}, {}, [], []
    for name, est, grid in specs:
        print("Training", name, flush=True)
        start = time.perf_counter()
        pipe = pipeline(est, scale=name == "Logistic regression")
        if grid:
            search = GridSearchCV(
                pipe,
                grid,
                cv=cv_folds(tr),
                scoring="average_precision",
                n_jobs=1,
                error_score="raise",
            )
            search.fit(X, y)
            pipe = search.best_estimator_
            for params, mean, rank in zip(
                search.cv_results_["params"],
                search.cv_results_["mean_test_score"],
                search.cv_results_["rank_test_score"],
            ):
                tuning.append(
                    dict(
                        model=name,
                        parameters=str(params),
                        mean_cv_ap=mean,
                        rank=rank,
                        chosen=params == search.best_params_,
                    )
                )
        else:
            pipe.fit(X, y)
        raw = pipe.predict_proba(cal[FEATURES])[:, 1].clip(1e-6, 1 - 1e-6)
        calibrator = None
        if name != "Prior baseline":
            calibrator = LogisticRegression(C=100, random_state=seed).fit(
                np.log(raw / (1 - raw)).reshape(-1, 1), cal.loan_default
            )
        model = ProbabilityModel(pipe, calibrator)
        vp = model.predict_proba(val[FEATURES])[:, 1]
        calib_rows.append(
            dict(
                model=name,
                raw_brier=brier_score_loss(
                    val.loan_default, pipe.predict_proba(val[FEATURES])[:, 1]
                ),
                calibrated_brier=brier_score_loss(val.loan_default, vp),
            )
        )
        grid_scores = threshold_grid(val.loan_default, vp)
        t = policies(grid_scores)["cost"]
        row = metrics(val.loan_default, vp, t)
        row.update(
            model=name,
            train_ap=average_precision_score(y, model.predict_proba(X)[:, 1]),
            fit_seconds=round(time.perf_counter() - start, 2),
        )
        rows.append(row)
        curves_for_model = curves(val.loan_default, vp)
        curve_data[name] = curves_for_model
        models[name] = model
        grids[name] = grid_scores
        joblib.dump(
            model, MODEL / (name.lower().replace(" ", "_") + ".joblib"), compress=3
        )
    results = pd.DataFrame(rows)
    contenders = results[results.model != "Prior baseline"]
    pool = contenders[
        (contenders.average_precision >= contenders.average_precision.max() - 0.015)
        & (contenders.roc_auc >= contenders.roc_auc.max() - 0.02)
    ]
    if pool.empty:
        pool = contenders.nlargest(1, "average_precision")
    pool = pool[pool.cost <= pool.cost.min() + 0.02 * len(val)]
    pool = pool[pool.brier <= pool.brier.min() + 0.005]
    best = (
        "Logistic regression"
        if "Logistic regression" in pool.model.values
        else pool.sort_values(["cost", "brier", "fit_seconds"]).iloc[0].model
    )
    model = models[best]
    decisions = policies(grids[best])
    t = decisions["cost"]
    # The production candidate and review threshold are locked before this first test prediction.
    p = model.predict_proba(test[FEATURES])[:, 1]
    tm = metrics(test.loan_default, p, t)
    test_curves = curves(test.loan_default, p)
    priced = pipeline(
        LogisticRegression(max_iter=700, C=0.1, random_state=seed),
        scale=True,
        priced=True,
    )
    priced.fit(tr[FEATURES + ["grade"]], y)
    priced_p = priced.predict_proba(val[FEATURES + ["grade"]])[:, 1]
    benchmark = metrics(val.loan_default, priced_p, 0.5)
    pd.DataFrame(tuning).to_csv(MET / "tuning.csv", index=False)
    pd.DataFrame(calib_rows).to_csv(MET / "probability_calibration.csv", index=False)
    results.to_csv(MET / "model_comparison.csv", index=False)
    grids[best].to_csv(MET / "threshold_grid.csv", index=False)
    pd.DataFrame(
        [
            dict(
                policy=k,
                **grids[best].loc[grids[best].threshold.eq(v)].iloc[0].to_dict(),
            )
            for k, v in decisions.items()
        ]
    ).to_csv(MET / "policies.csv", index=False)
    dump(MET / "curves.json", {"validation": curve_data, "test": test_curves})
    dump(MET / "test_metrics.json", tm)
    dump(MET / "priced_benchmark.json", benchmark)
    pd.DataFrame(
        {
            "id": test.id,
            "issue_d": test.issue_d,
            "loan_default": test.loan_default,
            "probability": p,
        }
    ).to_parquet(MET / "test_predictions.parquet", index=False)
    seg = test.assign(
        prob=p, band=risk_band(np.rint(100 * p).astype(int), CFG["risk_band_upper"])
    )
    segments = []
    for field in (
        "issue_d",
        "income_band",
        "fico_band",
        "home_ownership",
        "term_months",
        "band",
    ):
        for v, g in seg.groupby(field, dropna=False):
            flagged = g.prob >= t
            pos = g.loan_default == 1
            neg = ~pos
            segments.append(
                dict(
                    segment=field,
                    value=str(v),
                    n=len(g),
                    observed=pos.mean(),
                    mean_pd=g.prob.mean(),
                    recall=flagged[pos].mean(),
                    false_positive_rate=flagged[neg].mean(),
                    flag_rate=flagged.mean(),
                )
            )
    pd.DataFrame(segments).to_csv(MET / "segment_performance.csv", index=False)
    reference = {
        c: (str(X[c].mode().iloc[0]) if c in CATS else float(X[c].median()))
        for c in FEATURES
    }
    samples = {c: sorted(map(str, X[c].dropna().unique())) for c in CATS}
    partitions = {
        key: dict(
            n=len(g),
            events=int(g.loan_default.sum()),
            start=g.issue_d.min(),
            end=g.issue_d.max(),
        )
        for key, g in zip(
            ("train", "calibration", "validation", "test"), (tr, cal, val, test)
        )
    }
    meta = dict(
        model=best,
        model_version="1.0",
        trained_utc=datetime.now(timezone.utc).isoformat(),
        sklearn=sklearn.__version__,
        features=FEATURES,
        reference=reference,
        categories=samples,
        band_upper=CFG["risk_band_upper"],
        split=partitions,
        data=info,
        test=tm,
        selection="Within 0.015 AP and 0.02 ROC-AUC of validation leaders, keep cost within 0.02 units/loan of best, then Brier within 0.005. Prefer logistic regression when eligible; otherwise minimize cost, Brier, and fit time.",
    )
    dump(MODEL / "model_metadata.json", meta)
    dump(
        MODEL / "decision_threshold.json",
        dict(
            threshold=t,
            selected_on="validation",
            fn_cost=CFG["false_negative_cost"],
            fp_cost=CFG["false_positive_cost"],
        ),
    )
    joblib.dump(model, MODEL / "best_model.joblib", compress=3)
    logistic = models["Logistic regression"].pipeline
    names = logistic["prepare"].get_feature_names_out()
    beta = logistic["classifier"].coef_[0]
    pd.DataFrame(
        {
            "feature": names,
            "coefficient": beta,
            "odds_ratio": np.exp(beta.clip(-30, 30)),
        }
    ).sort_values("coefficient").to_csv(MET / "logistic_coefficients.csv", index=False)
    rf = models["Random forest"].pipeline
    pd.DataFrame(
        {
            "feature": rf["prepare"].get_feature_names_out(),
            "importance": rf["classifier"].feature_importances_,
        }
    ).sort_values("importance", ascending=False).to_csv(
        MET / "forest_impurity.csv", index=False
    )
    sub = val.sample(min(2000, len(val)), random_state=seed)
    for tag, pipe in (("forest", rf), ("selected", model.pipeline)):
        perm = permutation_importance(
            pipe,
            sub[FEATURES],
            sub.loan_default,
            scoring="average_precision",
            n_repeats=3,
            random_state=seed,
        )
        pd.DataFrame(
            {
                "feature": FEATURES,
                "ap_drop": perm.importances_mean,
                "repeat_sd": perm.importances_std,
            }
        ).sort_values("ap_drop", ascending=False).to_csv(
            MET / (tag + "_permutation.csv"), index=False
        )
    compare_weights(tr, val)
    return meta
