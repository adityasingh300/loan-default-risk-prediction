import numpy as np
import pandas as pd
from sklearn import metrics as m
from sklearn.calibration import calibration_curve
from .config import CFG


def confusion(y, p, t):
    return [int(x) for x in m.confusion_matrix(y, p >= t, labels=[0, 1]).ravel()]


def threshold_grid(y, p):
    rows = []
    for t in np.arange(1, 100) / 100:
        tn, fp, fn, tp = confusion(y, p, t)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        rows.append(
            dict(
                threshold=t,
                precision=precision,
                recall=recall,
                f1=2 * tp / max(2 * tp + fp + fn, 1),
                cost=fp * CFG["false_positive_cost"] + fn * CFG["false_negative_cost"],
                tn=tn,
                fp=fp,
                fn=fn,
                tp=tp,
            )
        )
    return pd.DataFrame(rows)


def policies(grid):
    # At equal cost prefer fewer review flags (higher threshold).
    rev = grid.sort_values("threshold", ascending=False)
    recall = rev.loc[rev.recall >= CFG["recall_goal"]]
    return {
        "default": 0.5,
        "cost": float(rev.loc[rev.cost.idxmin(), "threshold"]),
        "f1": float(rev.loc[rev.f1.idxmax(), "threshold"]),
        "recall": float(
            (recall.iloc[0] if len(recall) else rev.loc[rev.recall.idxmax()]).threshold
        ),
    }


def metrics(y, p, t):
    tn, fp, fn, tp = confusion(y, p, t)
    pred = p >= t
    return dict(
        n=len(y),
        events=int(np.sum(y)),
        threshold=t,
        accuracy=m.accuracy_score(y, pred),
        precision=m.precision_score(y, pred, zero_division=0),
        recall=m.recall_score(y, pred, zero_division=0),
        f1=m.f1_score(y, pred, zero_division=0),
        specificity=tn / max(tn + fp, 1),
        balanced_accuracy=m.balanced_accuracy_score(y, pred),
        roc_auc=m.roc_auc_score(y, p),
        average_precision=m.average_precision_score(y, p),
        brier=m.brier_score_loss(y, p),
        log_loss=m.log_loss(y, p, labels=[0, 1]),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        cost=fp * CFG["false_positive_cost"] + fn * CFG["false_negative_cost"],
    )


def curves(y, p):
    fpr, tpr, _ = m.roc_curve(y, p)
    prec, rec, _ = m.precision_recall_curve(y, p)
    obs, avg = calibration_curve(y, p, n_bins=10, strategy="quantile")
    return dict(
        roc={"x": fpr.tolist(), "y": tpr.tolist()},
        pr={"x": rec.tolist(), "y": prec.tolist()},
        calibration={"x": avg.tolist(), "y": obs.tolist()},
    )
