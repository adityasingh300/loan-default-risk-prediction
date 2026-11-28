from dataclasses import dataclass
import joblib
import numpy as np
import pandas as pd
from .config import MODEL, read
from .preprocessing import BOUNDS


@dataclass
class ProbabilityModel:
    pipeline: object
    calibration: object = None

    def predict_proba(self, X):
        raw = self.pipeline.predict_proba(X)[:, 1].clip(1e-6, 1 - 1e-6)
        if self.calibration is not None:
            raw = self.calibration.predict_proba(
                np.log(raw / (1 - raw)).reshape(-1, 1)
            )[:, 1]
        return np.column_stack([1 - raw, raw])


def validate(frame, schema):
    missing = sorted(set(schema) - set(frame))
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("Provide at least one applicant.")
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate applicant column names.")
    x = frame.loc[:, schema].copy()
    for field in x:
        raw = x[field].replace(r"^\s*$", np.nan, regex=True)
        if field in BOUNDS:
            low, high = BOUNDS[field]
            val = pd.to_numeric(raw, errors="coerce").astype(float)
            bad = (
                (raw.notna() & val.isna())
                | (val.notna() & ~np.isfinite(val))
                | (val < low)
            )
            if high is not None:
                bad |= val > high
            if field == "loan_amnt":
                bad |= val <= 0
            if field in (
                "open_acc",
                "total_acc",
                "delinq_2yrs",
                "pub_rec_bankruptcies",
                "emp_years",
            ):
                bad |= (val % 1 != 0) & val.notna()
            if bad.any():
                raise ValueError(
                    f"Invalid {field} at data row {int(np.flatnonzero(bad)[0]) + 1}"
                )
            x[field] = val
        else:
            txt = raw.astype("string").str.strip()
            x[field] = txt.str.lower() if field == "purpose" else txt.str.upper()
    if x.isna().all(axis=1).any():
        raise ValueError("An entire applicant row is empty.")
    return x


def risk_band(scores, bounds):
    names = ["Low", "Moderate", "Elevated", "High", "Very high"]
    return np.array(names)[np.searchsorted(bounds, scores)]


def load_bundle():
    for name in ["best_model.joblib", "model_metadata.json", "decision_threshold.json"]:
        if not (MODEL / name).is_file():
            raise FileNotFoundError(
                "Run python main.py --mode fast to build the scoring artifacts."
            )
    return (
        joblib.load(MODEL / "best_model.joblib"),
        read(MODEL / "model_metadata.json"),
        read(MODEL / "decision_threshold.json"),
    )


def score(frame, bundle=None):
    model, meta, policy = bundle or load_bundle()
    x = validate(frame, meta["features"])
    p = model.predict_proba(x)[:, 1]
    scores = np.rint(100 * p).astype(int)
    flagged = p >= policy["threshold"]
    return pd.DataFrame(
        {
            "p_default": p,
            "p_non_default": 1 - p,
            "risk_score": scores,
            "risk_band": risk_band(scores, meta["band_upper"]),
            "threshold": policy["threshold"],
            "review": np.where(
                flagged, "Enhanced human review", "Standard human review"
            ),
        },
        index=x.index,
    )


def explain_one(row, bundle):
    model, meta, _ = bundle
    x = validate(row.iloc[:1], meta["features"])
    base = model.predict_proba(x)[0, 1]
    variants = pd.concat([x] * len(x.columns), ignore_index=True)
    for i, field in enumerate(x):
        variants.loc[i, field] = meta["reference"][field]
    change = base - model.predict_proba(variants)[:, 1]
    return pd.DataFrame(
        {"feature": x.columns, "difference_pp": 100 * change}
    ).sort_values("difference_pp", key=abs, ascending=False)
