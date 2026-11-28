import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import seaborn as sns
from .config import FIG, MET, REPORT, read
from .preprocessing import BINS

TEAL = "#087f78"
NAVY = "#193755"
GOLD = "#b25d28"


def figures(d, tables, meta):
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        rc={"axes.edgecolor": "#c6d2d8", "axes.labelcolor": NAVY, "text.color": NAVY},
    )
    notes = []
    scope = f"{meta['data']['mode'].title()} mode · {len(d):,} mature resolved loans"

    def canvas():
        return plt.subplots(figsize=(9, 5), layout="constrained")

    def save(fig, ax, key, title, body, context=scope):
        ax.set_title(title, loc="left", weight="bold", fontsize=15, pad=12)
        fig.suptitle(context, fontsize=9, color="#526777", x=0.015, ha="left")
        fig.savefig(
            FIG / (key + ".png"), dpi=180, bbox_inches="tight", facecolor="white"
        )
        plt.close(fig)
        notes.append((key, title, body))

    fig, ax = canvas()
    s = tables["source_status"].set_index("loan_status").loans.sort_values()
    s.index = [
        i.replace("Does not meet the credit policy. Status:", "Outside policy: ")
        for i in s.index
    ]
    ax.barh(s.index, s, color=TEAL)
    ax.set_xlabel("Accepted loans (log scale)")
    ax.set_xscale("log")
    save(
        fig,
        ax,
        "01_status",
        "Which outcomes appear in the source?",
        f"The largest status was {s.idxmax()} ({s.max():,} records). Only Fully Paid and Charged Off supply the target. The horizontal scale is logarithmic.",
        "All accepted records with valid loan IDs",
    )
    specs = [
        ("02_fico", "fico_band", "origination FICO"),
        ("03_income", "income_band", "annual income ($)"),
        ("04_purpose", "purpose", "loan purpose"),
        ("05_employment", "emp_years", "employment (years)"),
        ("06_grade", "grade", "lender grade"),
        ("07_dti", "dti_band", "debt-to-income (%)"),
        ("12_term", "term_months", "loan term (months)"),
        ("17_utilization", "util_band", "revolving utilization (%)"),
        ("21_housing", "home_ownership", "housing tenure"),
        ("22_amount", "amount_band", "requested principal ($)"),
    ]
    for key, field, label in specs:
        g = tables["by_" + field].copy()
        if field in BINS:
            categories = BINS[field][2] + ["Unknown"]
            g = g.iloc[
                sorted(
                    range(len(g)),
                    key=lambda i: categories.index(str(g.segment.iloc[i])),
                )
            ]
        fig, ax = canvas()
        ax.barh(
            [f"{v}  (n={int(n):,})" for v, n in zip(g.segment, g.n)],
            g.default_rate,
            color=TEAL,
        )
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel("Share charged off")
        stable = g[g.n >= 100]
        if stable.empty:
            stable = g.nlargest(1, "n")
        hi = stable.loc[stable.default_rate.idxmax()]
        save(
            fig,
            ax,
            key,
            "Charge-offs by " + label,
            f"Among groups with at least 100 loans where available, {hi.segment} had the highest observed rate ({hi.default_rate:.1%}, n={hi.n:,}). Compare counts before prioritizing a segment for review. Rates are unadjusted for vintage and borrower mix.",
        )
    for key, col, label in [
        ("08_loan", "loan_amnt", "Requested principal ($)"),
        ("09_income_distribution", "annual_inc", "Annual income ($)"),
        ("10_fico_distribution", "fico_score", "FICO midpoint"),
    ]:
        fig, ax = canvas()
        v = d[col].dropna()
        visible = v[v <= v.quantile(0.99)] if col == "annual_inc" else v
        ax.hist(visible, bins=32, color=TEAL, edgecolor="white")
        ax.set(xlabel=label, ylabel="Loans")
        save(
            fig,
            ax,
            key,
            label + " distribution",
            f"The median was {v.median():,.0f} across {len(v):,} observed values. This describes the center of the historical portfolio. "
            + (
                "The income chart omits values above the 99th percentile for readability. Models retain those records."
                if col == "annual_inc"
                else "Origination policy influences this distribution."
            ),
        )
    for key, col, label in [
        ("11_interest", "int_rate", "Interest rate (%)"),
        ("15_loan_box", "loan_amnt", "Requested principal ($)"),
        ("16_income_box", "annual_inc", "Annual income ($)"),
    ]:
        fig, ax = canvas()
        g = [d.loc[d.loan_default.eq(j), col].dropna() for j in (0, 1)]
        ax.boxplot(
            g,
            tick_labels=[
                f"Fully paid (n={len(g[0]):,})",
                f"Charged off (n={len(g[1]):,})",
            ],
            showfliers=False,
            patch_artist=True,
            boxprops={"facecolor": "#a4d9d2"},
        )
        ax.set_ylabel(label)
        save(
            fig,
            ax,
            key,
            label + " by outcome",
            f"Group medians were {g[0].median():,.1f} for paid loans and {g[1].median():,.1f} for charge-offs. These differences can guide follow-up analysis. Whiskers use 1.5 IQR and extreme points are hidden only in the figure.",
        )
    fig, ax = canvas()
    miss = d.isna().mean().sort_values().tail(12)
    ax.barh(miss.index, miss, color=TEAL)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Fraction missing")
    save(
        fig,
        ax,
        "13_missing",
        "Missing values in the analytical cohort",
        f"{miss.idxmax()} had the largest missing share ({miss.max():.1%}). Check reporting coverage before interpreting a variable. The cohort profile precedes model imputation.",
    )
    fig, ax = canvas()
    cols = [
        "loan_amnt",
        "annual_inc",
        "fico_score",
        "dti",
        "revol_util",
        "int_rate",
        "loan_default",
    ]
    corr = d[cols].corr(method="spearman")
    sns.heatmap(corr, annot=True, fmt=".2f", vmin=-1, vmax=1, cmap="vlag", ax=ax)
    ax.tick_params(axis="x", rotation=25)
    save(
        fig,
        ax,
        "14_correlation",
        "Rank correlations across loans",
        f"FICO and interest rate had a Spearman correlation of {corr.loc['fico_score', 'int_rate']:.2f}. Factors can overlap, so separate rankings need care. Correlation alone provides no causal estimate.",
    )
    fig, ax = canvas()
    g = tables["yearly"]
    ax.plot(g.year.astype(str), g.default_rate, "o-", color=TEAL)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(xlabel="Issue year", ylabel="Share charged off")
    ax.margins(y=0.2)
    for i, r in g.iterrows():
        ax.annotate(
            f"n={int(r.n):,}",
            (i, r.default_rate),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    save(
        fig,
        ax,
        "18_trends",
        "Charge-offs by origination year",
        f"Rates ranged from {g.default_rate.min():.1%} to {g.default_rate.max():.1%}. Compare model calibration across vintages. Early vintages are small and lending policy can change.",
    )
    for key, a, b in [
        ("19_interaction", "fico_band", "dti_band"),
        ("23_income_amount", "income_band", "amount_band"),
        ("24_util_amount", "util_band", "amount_band"),
    ]:
        fig, ax = canvas()
        g = d.groupby([a, b]).loan_default.agg(["mean", "count"]).reset_index()
        p = g.pivot(index=a, columns=b, values="mean").reindex(
            index=BINS[a][2], columns=BINS[b][2]
        )
        n = g.pivot(index=a, columns=b, values="count").reindex_like(p)
        labels = (
            p.map(lambda x: f"{x:.0%}").astype(str)
            + "\n"
            + n.fillna(0).astype(int).map(lambda x: f"n={x:,}")
        )
        sns.heatmap(
            p.mask(n < 30),
            annot=labels,
            fmt="",
            cmap="crest",
            ax=ax,
            cbar_kws={"label": "Default fraction"},
            annot_kws={"size": 8},
        )
        ax.set(xlabel=b.replace("_", " "), ylabel=a.replace("_", " "))
        save(
            fig,
            ax,
            key,
            "Charge-offs across two borrower characteristics",
            f"Across cells with at least 30 loans, rates ranged from {p.mask(n < 30).min().min():.1%} to {p.mask(n < 30).max().max():.1%}. Joint segmentation reveals concentration hidden by a single average. Sparse and unknown cells are omitted.",
        )
    fig, ax = canvas()
    g = tables["exposure_by_grade"]
    ax.bar(g.grade, g.exposure / 1e6, color="#a4d9d2", label="All principal")
    ax.bar(
        g.grade,
        g.defaulted_principal / 1e6,
        color=NAVY,
        label="Principal on charged-off loans",
    )
    ax.set(xlabel="Lender grade", ylabel="Original principal ($ millions)")
    ax.legend()
    top = g.loc[g.exposure.idxmax()]
    save(
        fig,
        ax,
        "20_portfolio",
        "Original principal by lender grade",
        f"Grade {top.grade} accounted for the largest original principal (USD {top.exposure / 1e6:,.1f}m). Balance segment size against observed default rates. Principal on charged-off loans measures exposure before repayments and recoveries.",
    )
    model_figures(meta, canvas, save)
    (REPORT / "figure_guide.md").write_text(
        "# Figure guide\n\n"
        + scope
        + " unless otherwise indicated.\n\n"
        + "\n\n".join(
            f"## {title}\n\n![{title}](figures/{key}.png)\n\n{body}"
            for key, title, body in notes
        ),
        encoding="utf-8",
    )
    return notes


def model_figures(meta, canvas, save):
    from sklearn.metrics import ConfusionMatrixDisplay

    curves = read(MET / "curves.json")
    comp = pd.read_csv(MET / "model_comparison.csv")
    t = meta["test"]
    val = f"Chronological validation · n={int(comp.n.iloc[0]):,}"
    test = f"Held-out test · n={t['n']:,} · {meta['model']}"
    for tag, title, x, y in [
        ("roc", "ROC curves", "False positive rate", "True positive rate"),
        ("pr", "Precision–recall curves", "Recall", "Precision"),
        (
            "calibration",
            "Probability calibration",
            "Mean predicted probability",
            "Observed charge-off rate",
        ),
    ]:
        fig, ax = canvas()
        for name, data in curves["validation"].items():
            q = data[tag]
            ax.plot(
                q["x"],
                q["y"],
                label=name,
                alpha=0.85,
                marker="o" if tag == "calibration" else None,
                ms=3,
            )
        if tag in ("roc", "calibration"):
            ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
        ax.set(xlabel=x, ylabel=y, xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(fontsize=8)
        save(
            fig,
            ax,
            tag,
            title,
            f"The selected model was {meta['model']}. Use the precision–recall and ROC curves to assess ranking, and the calibration curve to compare predictions with observed outcomes. These curves use the selection period.",
            val,
        )
    fig, ax = canvas()
    ConfusionMatrixDisplay(
        np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]]),
        display_labels=["Paid", "Default"],
    ).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    save(
        fig,
        ax,
        "confusion",
        "Review flags on held-out loans",
        f"{t['tp']:,} of {t['events']:,} defaults were flagged. {t['fp']:,} paid loans were also flagged. Review capacity and missed defaults both matter.",
        test,
    )
    fig, ax = canvas()
    comp.set_index("model")[["roc_auc", "average_precision", "brier"]].plot.barh(
        ax=ax, color=[NAVY, TEAL, GOLD]
    )
    ax.set(xlabel="Metric value", ylabel="")
    save(
        fig,
        ax,
        "model_comparison",
        "Validation ranking and probability error",
        "Higher ROC-AUC and average precision indicate better ranking. Lower Brier indicates better probability estimates. Model choice also considers review cost.",
        val,
    )
    fig, ax = canvas()
    comp.set_index("model")[["train_ap", "average_precision"]].rename(
        columns={"average_precision": "validation_ap"}
    ).plot.barh(ax=ax, color=[NAVY, TEAL])
    ax.set(xlabel="Average precision", ylabel="")
    save(
        fig,
        ax,
        "train_validation",
        "Ranking on training and validation loans",
        "A larger training advantage can indicate overfitting or a change in borrower mix. Training values are in-sample.",
        val,
    )
    fig, axes = plt.subplots(1, len(comp), figsize=(16, 4), layout="constrained")
    for axis, row in zip(axes, comp.itertuples()):
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        ConfusionMatrixDisplay(matrix, display_labels=["Paid", "Default"]).plot(
            ax=axis, cmap="Blues", colorbar=False, values_format="d"
        )
        axis.set_xlabel(row.model + "\nThreshold " + f"{row.threshold:.2f}")
        axis.set_ylabel("Observed" if axis is axes[0] else "")
    save(
        fig,
        axes[0],
        "validation_confusions",
        "Candidate review outcomes",
        "Each panel compares the observed class (rows) with its predicted class (columns). Model-specific, validation-selected thresholds can produce different tradeoffs even when ranking performance is similar.",
        val,
    )
    th = pd.read_csv(MET / "threshold_grid.csv")
    for key, cols, label in [
        ("threshold_cost", ["cost"], "Illustrative cost units"),
        ("threshold_precision_recall", ["precision", "recall"], "Fraction"),
        ("threshold_errors", ["fp", "fn"], "Loans"),
    ]:
        fig, ax = canvas()
        th.plot(x="threshold", y=cols, ax=ax, color=[TEAL, GOLD][: len(cols)])
        ax.axvline(t["threshold"], ls="--", color=NAVY, label="Selected threshold")
        ax.set(xlabel="Probability threshold", ylabel=label)
        ax.legend()
        save(
            fig,
            ax,
            key,
            label + " across review thresholds",
            f"The validation cost rule selected {t['threshold']:.2f}. Different review costs or capacity can change this operating point. Units represent assumptions.",
            val,
        )
    fig, ax = canvas()
    imp = pd.read_csv(MET / "selected_permutation.csv").head(10).iloc[::-1]
    ax.barh(imp.feature, imp.ap_drop, color=TEAL)
    ax.set_xlabel("Decrease in validation average precision after shuffling")
    save(
        fig,
        ax,
        "permutation",
        "Predictors used by the selected model",
        f"{imp.feature.iloc[-1]} produced the largest average precision decrease. Correlated inputs can share importance. Shuffling measures predictive dependence.",
        val,
    )
