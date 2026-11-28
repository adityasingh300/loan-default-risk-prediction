from pathlib import Path
import sys
import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT, CLEAN, MODEL, MET, REPORT, read
from src.preprocessing import LABELS, BOUNDS, BINS
from src.risk_scoring import score, explain_one, load_bundle

st.set_page_config(
    page_title="CreditRisk AI | Loan Default Risk Intelligence",
    page_icon="◈",
    layout="wide",
)
NAVY, TEAL, AMBER = "#193755", "#087f78", "#ad622d"
PAGES = [
    "Executive overview",
    "Exploratory data analysis",
    "Portfolio risk analytics",
    "Model performance",
    "Loan risk predictor",
    "Model explainability",
    "Batch prediction",
    "Reports and documentation",
]


FIELD_NAMES = {
    **LABELS,
    "fico_band": "Credit score range",
    "income_band": "Annual income range",
    "dti_band": "Debt-to-income range",
    "util_band": "Credit utilization range",
    "grade": "Lender grade",
    "term_months": "Loan term (months)",
    "amount_band": "Loan amount range",
    "int_rate": "Interest rate (%)",
    "loan_default": "Charge-off outcome",
    "issue_d": "Issue month",
}
PAGE_GUIDES = [
    (
        "Portfolio overview",
        "See how much was lent, how many loans were repaid and where charge-offs occurred.",
    ),
    (
        "Borrower comparisons",
        "Compare repayment outcomes across groups. The loan count tells you how much evidence each rate represents.",
    ),
    (
        "Portfolio exposure",
        "See where the money was lent and explore how the cost of a missed default changes the review rule.",
    ),
    (
        "Model performance",
        "See how the review rule performed on later loans with known outcomes.",
    ),
    (
        "Individual risk estimate",
        "Choose an example or enter borrower details to estimate the chance of a charge-off.",
    ),
    (
        "Understanding the model",
        "Explore the information the score uses and how its errors vary between groups.",
    ),
    (
        "Score a CSV file",
        "Download the template, add one applicant per row, then upload it to receive a scored file.",
    ),
    (
        "Reports and documentation",
        "Start with the executive summary or slides. The analytical report includes the underlying evidence.",
    ),
]


def human(field):
    return FIELD_NAMES.get(field, str(field).replace("_", " ").capitalize())


@st.cache_data
def portfolio(path, modified):
    return pd.read_parquet(path)


@st.cache_resource
def bundle(stamp):
    return load_bundle()


def table(name):
    return pd.read_csv(MET / (name + ".csv"))


def plot(fig, key=None):
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Segoe UI, Arial, sans-serif", color="#294849", size=13),
        title_font=dict(size=17, color="#153b3f"),
        margin=dict(l=20, r=20, t=55, b=28),
        height=350,
        colorway=[TEAL, NAVY, AMBER, "#708699", "#84597b"],
        legend_title_text="",
    )
    fig.update_xaxes(gridcolor="#e5eceb", zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#e5eceb", zeroline=False, automargin=True)
    for trace in fig.data:
        if trace.type in ("scatter", "bar", "histogram") and len(fig.data) == 1:
            trace.marker.color = TEAL
            if trace.type == "scatter":
                trace.line.color = TEAL
    st.plotly_chart(
        fig,
        width="stretch",
        key=key,
        theme=None,
        config={"displaylogo": False, "responsive": True},
    )


def cards(items):
    for col, (title, value) in zip(st.columns(len(items)), items):
        col.metric(title, value)


def filter_data(d):
    with st.expander("Portfolio filters"):
        cols = st.columns(3)
        mask = pd.Series(True, index=d.index)
        for i, (field, title) in enumerate(
            [
                ("issue_d", "Issue year"),
                ("purpose", "Loan purpose"),
                ("grade", "Loan grade"),
                ("term_months", "Term (months)"),
                ("income_band", "Income range ($)"),
                ("fico_band", "FICO range"),
            ]
        ):
            series = d[field].astype(str)
            if field == "issue_d":
                series = series.str[:4]
            opts = sorted(series.unique())
            chosen = cols[i % 3].multiselect(
                title, opts, key="filter_" + field, placeholder="All"
            )
            if chosen:
                mask &= series.isin(chosen)
    return d.loc[mask]


def groups(d, field):
    g = (
        d.groupby(field, dropna=False)
        .agg(
            loans=("loan_default", "size"),
            default_rate=("loan_default", "mean"),
            principal=("loan_amnt", "sum"),
            defaults=("loan_default", "sum"),
        )
        .reset_index()
    )
    g[field] = g[field].astype("string").fillna("Unknown")
    return g


def overview(d):
    paid = int((d.loan_default == 0).sum())
    losses = int(d.loan_default.sum())
    share = paid / len(d)
    st.html(f"""<section class="cr-outcome"><div><h2>{d.loan_default.mean():.1%} of loans charged off</h2>
    <p>The lender recorded a charge-off when it judged the debt unlikely to be collected.</p></div>
    <div><div class="cr-track" aria-hidden="true"><span style="width:{share:.4%}"></span></div>
    <div class="cr-legend"><span>{paid:,} fully paid</span><span>{losses:,} charged off</span></div></div></section>""")
    cards(
        [
            ("Analyzed loans", f"{len(d):,}"),
            ("Original principal", f"${d.loan_amnt.sum() / 1e6:,.1f}M"),
            ("Charged off", f"{d.loan_default.mean():.1%}"),
            ("Average loan", f"${d.loan_amnt.mean():,.0f}"),
        ]
    )
    period = st.segmented_control(
        "Group lending history by",
        ["Year", "Month"],
        default="Year",
        selection_mode="single",
    )
    by = "issue_year" if period != "Month" else "issue_d"
    g = groups(d.assign(issue_year=d.issue_d.str[:4]), by)
    left, right = st.columns([1.55, 1])
    with left:
        f = px.line(
            g,
            x=by,
            y="default_rate",
            hover_data=["loans"],
            title="Charge-offs by year issued"
            if by == "issue_year"
            else "Charge-offs by month issued",
            markers=True,
            labels={
                by: "Year issued" if by == "issue_year" else "Month issued",
                "default_rate": "Charged off",
                "loans": "Loans",
            },
        )
        f.update_yaxes(tickformat=".0%")
        plot(f)
    with right:
        g = groups(d, "grade")
        plot(
            px.bar(
                g,
                x="grade",
                y="principal",
                title="Original principal by lender grade",
                labels={"grade": "Grade", "principal": "Original principal ($)"},
                hover_data=["loans"],
            )
        )
    with st.expander("More portfolio measures"):
        cards(
            [
                ("Average FICO", f"{d.fico_score.mean():.0f}"),
                ("Average DTI", f"{d.dti.mean():.1f}%"),
                ("Fully paid", f"{paid:,}"),
                (
                    "Charged-off principal",
                    f"${d.loc[d.loan_default.eq(1), 'loan_amnt'].sum() / 1e6:,.1f}M",
                ),
            ]
        )
        st.write(
            "FICO is a credit score. DTI measures monthly debt payments as a percentage of monthly income."
        )
    st.caption(
        "Charged-off principal sums original loan amounts on accounts that charged off. Cash repayments and recoveries determine realized losses."
    )


def eda(d):
    field = st.selectbox(
        "Compare charge-off rates by",
        [
            "fico_band",
            "income_band",
            "dti_band",
            "purpose",
            "emp_years",
            "util_band",
            "home_ownership",
            "grade",
            "term_months",
            "amount_band",
        ],
        format_func=human,
    )
    g = groups(d, field)
    f = px.bar(
        g,
        x=field,
        y="default_rate",
        hover_data=["loans", "defaults"],
        title="Observed charge-off rates",
        labels={
            "default_rate": "Charged off",
            field: human(field),
            "loans": "Loans",
            "defaults": "Charged off loans",
        },
    )
    f.update_yaxes(tickformat=".0%")
    plot(f)
    left, right = st.columns(2)
    with left:
        num = st.selectbox(
            "Borrower distribution",
            ["loan_amnt", "annual_inc", "fico_score", "dti", "revol_util", "int_rate"],
            format_func=human,
        )
        sample = d.sample(min(len(d), 10000), random_state=42).copy()
        plot(
            px.histogram(
                sample,
                x=num,
                color="loan_status",
                barmode="overlay",
                opacity=0.65,
                nbins=45,
                title="Distribution by outcome",
                labels={num: human(num), "loan_status": "Outcome"},
            )
        )
        st.caption(f"Display sample of {len(sample):,} filtered loans.")
    with right:
        cols = [
            "loan_amnt",
            "annual_inc",
            "fico_score",
            "dti",
            "revol_util",
            "loan_default",
        ]
        plot(
            px.imshow(
                d[cols].rename(columns=human).corr(method="spearman"),
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Rank correlations",
            )
        )
    st.dataframe(g, width="stretch", hide_index=True)


def portfolio_risk(d, meta):
    g = groups(d, "grade")
    exp = (
        d.assign(defaulted=d.loan_amnt * d.loan_default)
        .groupby("grade")
        .defaulted.sum()
    )
    g["defaulted_principal"] = g.grade.map(exp)
    fig = px.bar(
        g,
        x="grade",
        y=["principal", "defaulted_principal"],
        barmode="group",
        title="Exposure and principal on charged-off accounts ($)",
        hover_data=["loans", "defaults"],
    )
    plot(fig)
    left, right = st.columns(2)
    with left:
        z = d.groupby(["fico_band", "dti_band"]).loan_default.agg(["mean", "count"])
        z["mean"] = z["mean"].where(z["count"] >= 30)
        p = (
            z["mean"]
            .unstack()
            .reindex(index=BINS["fico_band"][2], columns=BINS["dti_band"][2])
        )
        plot(
            px.imshow(
                p,
                color_continuous_scale="Teal",
                aspect="auto",
                title="Charge-off fraction by FICO and DTI",
            )
        )
        st.caption("Cells with fewer than 30 observations are hidden.")
    with right:
        g = groups(d.assign(year=d.issue_d.str[:4]), "year")
        plot(
            px.line(
                g,
                x="year",
                y="principal",
                markers=True,
                title="Original principal by issue year",
                hover_data=["loans", "defaults"],
            )
        )
    st.subheader("Illustrative review costs")
    st.caption(
        "Scenario uses the fixed validation cohort. Portfolio filters above apply to the historical exposure charts."
    )
    vals = st.columns(2)
    fn = vals[0].number_input("Missed default cost (units)", 0.0, 1000.0, 5.0)
    fp = vals[1].number_input("False alarm cost (units)", 0.0, 1000.0, 1.0)
    grid = table("threshold_grid").assign(scenario=lambda x: x.fn * fn + x.fp * fp)
    plot(
        px.line(
            grid,
            x="threshold",
            y="scenario",
            title="Scenario cost on validation loans",
            labels={"scenario": "Assumed cost units"},
        )
    )


def performance(meta):
    tm = meta["test"]
    st.subheader(
        f"Of {tm['events']:,} loans that charged off, the model flagged {tm['tp']:,}"
    )
    st.write(
        f"At the {tm['threshold']:.0%} review threshold, it also flagged {tm['fp']:,} loans that were fully repaid. These results come from {tm['n']:,} test loans."
    )

    cards(
        [
            ("ROC-AUC", f"{tm['roc_auc']:.3f}"),
            ("Average precision", f"{tm['average_precision']:.3f}"),
            ("Defaults caught (recall)", f"{tm['recall']:.1%}"),
            ("Flags that were defaults (precision)", f"{tm['precision']:.1%}"),
        ]
    )
    st.caption(
        f"{tm['n']:,} loans · Review threshold {tm['threshold']:.2f} · F1 {tm['f1']:.3f} · Accuracy {tm['accuracy']:.1%} · Brier {tm['brier']:.3f}"
    )
    panel = st.radio(
        "Evaluation view",
        ["Model comparison", "Test curves", "Review thresholds"],
        horizontal=True,
    )
    if panel == "Model comparison":
        st.write("Each candidate uses its own validation cost threshold.")
        comparison = table("model_comparison").rename(
            columns={
                "model": "Model",
                "roc_auc": "Ranking (ROC-AUC)",
                "average_precision": "Average precision",
                "fp": "False alarms",
                "fn": "Missed defaults",
                "cost": "Assumed cost",
            }
        )
        st.dataframe(
            comparison[
                [
                    "Model",
                    "Ranking (ROC-AUC)",
                    "Average precision",
                    "False alarms",
                    "Missed defaults",
                    "Assumed cost",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "A higher ROC-AUC means better risk ranking. Average precision measures how well defaults concentrate near the top of the ranking."
        )
        st.dataframe(table("probability_calibration"), width="stretch", hide_index=True)
    elif panel == "Test curves":
        curves = read(MET / "curves.json")["test"]
        tabs = st.tabs(["ROC", "Precision–recall", "Calibration", "Confusion matrix"])
        for tab, key, title, x, y in zip(
            tabs,
            ["roc", "pr", "calibration"],
            ["ROC curve", "Precision–recall curve", "Calibration"],
            ["False positive rate", "Recall", "Mean forecast"],
            ["True positive rate", "Precision", "Observed fraction"],
        ):
            with tab:
                q = curves[key]
                f = go.Figure(
                    go.Scatter(
                        x=q["x"],
                        y=q["y"],
                        mode="lines+markers" if key == "calibration" else "lines",
                    )
                )
                f.update_layout(title=title, xaxis_title=x, yaxis_title=y)
                plot(f)
        with tabs[3]:
            cm = [[tm["tn"], tm["fp"]], [tm["fn"], tm["tp"]]]
            plot(
                px.imshow(
                    cm,
                    text_auto=True,
                    x=["Standard", "Enhanced"],
                    y=["Paid", "Default"],
                    color_continuous_scale="Teal",
                    title="Recorded outcome and assigned review",
                )
            )
    else:
        st.dataframe(table("policies"), hide_index=True)
        plot(
            px.line(
                table("threshold_grid"),
                x="threshold",
                y="cost",
                title="Validation review cost",
            )
        )


def predictor(b):
    _, meta, _ = b
    profiles = {
        "Typical applicant": meta["reference"].copy(),
        "Lower loan burden": dict(
            meta["reference"], loan_amnt=6000.0, annual_inc=85000.0, fico_score=745.0
        ),
        "Higher loan burden": dict(
            meta["reference"],
            loan_amnt=25000.0,
            annual_inc=45000.0,
            dti=32.0,
            revol_util=90.0,
        ),
    }
    pick = st.selectbox("Demonstration applicant", list(profiles))
    if st.button("Reset form"):
        for field in meta["features"]:
            st.session_state.pop("app_" + pick + field, None)
        st.session_state.pop("last_result", None)
        st.rerun()
    with st.form("applicant"):
        cols = st.columns(3)
        values = {}
        for i, field in enumerate(meta["features"]):
            default = profiles[pick][field]
            opts = meta["categories"].get(field)
            key = "app_" + pick + field
            col = cols[i % 3]
            if opts:
                values[field] = col.selectbox(
                    LABELS[field], opts, index=opts.index(default), key=key
                )
            elif field == "fico_score":
                values[field] = col.slider(
                    LABELS[field], 300, 850, int(default), key=key
                )
            else:
                low, high = BOUNDS[field]
                values[field] = col.number_input(
                    LABELS[field],
                    min_value=float(low),
                    max_value=None if high is None else float(high),
                    value=float(default),
                    key=key,
                )
        submit = st.form_submit_button("Predict default risk", type="primary")
    if submit:
        try:
            x = pd.DataFrame([values])
            r = score(x, b).iloc[0]
            dif = explain_one(x, b).head(5)
            st.session_state["last_result"] = (pick, r.to_dict(), dif)
        except ValueError as err:
            st.session_state.pop("last_result", None)
            st.error(str(err))
    last = st.session_state.get("last_result")
    if last and last[0] == pick:
        _, r, dif = last
        st.subheader(f"{r['risk_band']} risk · {r['review']}")
        cards(
            [
                ("Estimated default", f"{r['p_default']:.1%}"),
                ("Estimated repayment", f"{r['p_non_default']:.1%}"),
                ("Review threshold", f"{r['threshold']:.0%}"),
            ]
        )
        left, right = st.columns(2)
        with left:
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=r["risk_score"],
                    title={"text": "Demonstration risk score / 100"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": TEAL},
                        "threshold": {
                            "line": {"color": AMBER, "width": 3},
                            "value": 100 * r["threshold"],
                        },
                    },
                )
            )
            plot(gauge)
        with right:
            plot(
                px.bar(
                    x=["Default", "Repayment"],
                    y=[r["p_default"], r["p_non_default"]],
                    labels={"x": "Outcome", "y": "Probability"},
                    title="Estimated outcomes",
                )
            )
        st.write("Largest changes when replacing one input with its training reference")
        st.dataframe(
            dif.assign(feature=dif.feature.map(human)).rename(
                columns={
                    "feature": "Borrower detail",
                    "difference_pp": "Change in probability (percentage points)",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Positive differences raise the original prediction relative to the reference replacement. Effects overlap and do not add to the total."
        )
    st.caption(
        "Educational use. The 0–100 score represents rounded model probability. It is distinct from a bureau score. All cases require human judgment."
    )


def explain():
    st.image(str(REPORT / "figures/permutation.png"), width="stretch")
    tabs = st.tabs(
        ["Logistic coefficients", "Forest importance", "Segment checks", "Model card"]
    )
    with tabs[0]:
        st.write(
            "Numeric coefficients describe a one-training-standard-deviation shift in the base logistic model before probability calibration."
        )
        st.dataframe(table("logistic_coefficients"), hide_index=True)
    with tabs[1]:
        st.write(
            "Impurity importance favors variables with many possible splits. Permutation measures the decrease in validation average precision after shuffling an input."
        )
        a, b = st.columns(2)
        a.dataframe(table("forest_impurity").head(10), hide_index=True)
        b.dataframe(table("forest_permutation").head(10), hide_index=True)
    with tabs[2]:
        s = table("segment_performance")
        key = st.selectbox("Segment", s.segment.unique())
        st.dataframe(s[s.segment == key], hide_index=True)
    with tabs[3]:
        st.markdown((REPORT / "model_card.md").read_text(encoding="utf-8"))
    st.caption(
        "The Loan risk predictor provides an explanation for individual submissions."
    )


def batch(b):
    ex = pd.DataFrame([b[1]["reference"]])
    st.download_button(
        "Download applicant CSV template",
        ex.to_csv(index=False),
        "applicant_template.csv",
        "text/csv",
    )
    st.write(
        "Use one applicant per row. Keep the template headers. Blank individual fields use the learned preprocessing rules."
    )
    file = st.file_uploader("Applicant CSV", type=["csv"])
    if file:
        try:
            data = pd.read_csv(io.BytesIO(file.getvalue()))
            out = score(data, b)
            out.insert(0, "input_row", np.arange(1, len(out) + 1))
            st.dataframe(out.head(100), width="stretch", hide_index=True)
            plot(
                px.histogram(out, x="risk_band", title="Scored applicants by risk band")
            )
            st.download_button(
                "Download predictions",
                out.to_csv(index=False),
                "loan_risk_predictions.csv",
                "text/csv",
            )
        except (ValueError, UnicodeError, pd.errors.ParserError) as err:
            st.error(str(err))
    st.caption(
        "Uploaded records and scores stay in session memory. Row numbers match the CSV order."
    )


def docs():
    items = {
        "Analytical report": REPORT / "final_report.html",
        "Executive summary": REPORT / "executive_summary.md",
        "PowerPoint presentation": REPORT / "Loan_Default_Risk_Prediction.pptx",
        "Test metrics": MET / "test_metrics.json",
        "Data dictionary": MET / "data_dictionary.csv",
        "SQL analysis": ROOT / "sql/risk_analysis_queries.sql",
        "Project methodology": ROOT / "README.md",
        "Model card": REPORT / "model_card.md",
        "Source feature audit": MET / "feature_audit.csv",
    }
    for title, path in items.items():
        if path.exists():
            st.download_button(
                title, path.read_bytes(), path.name, key="doc_" + path.name
            )


def main():
    st.html(Path(__file__).with_name("workspace.css"))
    st.sidebar.html(
        '<div class="cr-brand"><span class="cr-mark" aria-hidden="true"><i></i><i></i><i></i></span>CreditRisk AI</div>'
    )
    st.sidebar.caption("Loan Default Risk Intelligence")
    page = st.sidebar.radio("Workspace", PAGES, label_visibility="collapsed")
    title, guide = PAGE_GUIDES[PAGES.index(page)]
    st.html(
        f'<header class="cr-head"><small>LendingClub research</small><h1>{title}</h1><p>{guide}</p></header>'
    )
    if (ROOT / ".build-incomplete").exists():
        st.info(
            "The data pipeline is building or was interrupted. Finish a successful build before opening this dashboard."
        )
        return
    if not CLEAN.exists() or not (MODEL / "model_metadata.json").exists():
        st.info("Build the local artifacts with python main.py --mode fast.")
        return
    try:
        b = bundle((MODEL / "model_metadata.json").stat().st_mtime_ns)
        meta = b[1]
        info = meta["data"]
        st.sidebar.divider()
        st.sidebar.caption(
            f"{info['mode'].upper()} MODE · {info['cohort_rows']:,} mature loans\n\nOrigination through {info['maturity_cutoff']}"
        )

        if page in PAGES[:3]:
            d = filter_data(portfolio(str(CLEAN), CLEAN.stat().st_mtime_ns))
            if d.empty:
                st.info("No loans match these filters.")
                return
            if page == PAGES[0]:
                overview(d)
            elif page == PAGES[1]:
                eda(d)
            else:
                portfolio_risk(d, meta)
        elif page == PAGES[3]:
            performance(meta)
        elif page == PAGES[4]:
            predictor(b)
        elif page == PAGES[5]:
            explain()
        elif page == PAGES[6]:
            batch(b)
        else:
            docs()
    except (FileNotFoundError, OSError) as err:
        st.error(
            f"An artifact is unavailable. Run the local pipeline to rebuild it. {err}"
        )


main()
