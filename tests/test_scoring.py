import numpy as np
import pandas as pd
import pytest
import joblib
from src.config import MET, MODEL, read
from src.risk_scoring import score, risk_band, explain_one, load_bundle
from src.evaluate import metrics, policies


def test_score_and_persistence(bundle, applicant):
    row = score(applicant, bundle).iloc[0]
    assert 0 <= row.p_default <= 1 and np.isclose(row.p_default + row.p_non_default, 1)
    assert row.risk_score == round(100 * row.p_default)
    model = joblib.load(MODEL / "best_model.joblib")
    assert np.isclose(row.p_default, model.predict_proba(applicant)[0, 1])
    assert row.threshold == read(MODEL / "decision_threshold.json")["threshold"]


@pytest.mark.parametrize("value", [-1, float("inf"), "broken"])
def test_invalid_values(bundle, applicant, value):
    with pytest.raises(ValueError, match="loan_amnt"):
        score(applicant.assign(loan_amnt=value), bundle)


def test_unseen_category_and_null(bundle, applicant):
    assert (
        score(applicant.assign(purpose="unseen", revol_util=np.nan), bundle)
        .p_default.between(0, 1)
        .all()
    )


def test_required_schema(bundle, applicant):
    with pytest.raises(ValueError, match="Missing columns"):
        score(applicant.drop(columns="annual_inc"), bundle)
    with pytest.raises(ValueError, match="empty"):
        score(
            pd.DataFrame([[None] * len(applicant.columns)], columns=applicant.columns),
            bundle,
        )


def test_risk_bands():
    assert risk_band(
        [0, 20, 21, 40, 41, 60, 61, 80, 81, 100], [20, 40, 60, 80, 100]
    ).tolist() == [
        "Low",
        "Low",
        "Moderate",
        "Moderate",
        "Elevated",
        "Elevated",
        "High",
        "High",
        "Very high",
        "Very high",
    ]


def test_batch_explanations(bundle, applicant):
    data = pd.concat(
        [applicant, applicant.assign(loan_amnt=20000.0)], ignore_index=True
    )
    out = score(data, bundle)
    assert np.allclose(
        out.p_default,
        [score(data.iloc[[i]], bundle).p_default.iloc[0] for i in range(2)],
    )
    assert np.allclose(explain_one(applicant, bundle).difference_pp, 0)
    assert list(score(data[data.columns[::-1]], bundle).review) == list(out.review)


def test_test_metrics_and_threshold(bundle):
    f = pd.read_parquet(MET / "test_predictions.parquet")
    t = read(MODEL / "decision_threshold.json")["threshold"]
    assert policies(pd.read_csv(MET / "threshold_grid.csv"))["cost"] == t
    assert metrics(f.loan_default, f.probability.to_numpy(), t) == read(
        MET / "test_metrics.json"
    )


def test_missing_model(tmp_path, monkeypatch):
    import src.risk_scoring as scoring

    monkeypatch.setattr(scoring, "MODEL", tmp_path)
    with pytest.raises(FileNotFoundError, match="Run python"):
        load_bundle()
