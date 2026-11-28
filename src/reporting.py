import base64
from html import escape
import pandas as pd
from .config import ROOT, REPORT, MET, FIG, CFG, read


def csv(name):
    return pd.read_csv(MET / (name + ".csv"))


def image_html(key, caption):
    encoded = base64.b64encode((FIG / (key + ".png")).read_bytes()).decode("ascii")
    return f'<figure><img src="data:image/png;base64,{encoded}" alt="{escape(caption)}"><figcaption>{escape(caption)}</figcaption></figure>'


def html_table(data):
    return (
        '<div class="scroll">'
        + data.to_html(index=False, border=0, float_format=lambda x: f"{x:,.3f}")
        + "</div>"
    )


def write_reports(meta):
    info = meta["data"]
    t = meta["test"]
    k = read(MET / "portfolio.json")
    comps = csv("model_comparison")
    coef = csv("odds_ratios").set_index("feature")
    policy = csv("policies").set_index("policy")
    seg = csv("segment_performance")
    imp = csv("selected_permutation")
    price = read(MET / "priced_benchmark.json")
    val = comps.set_index("model").loc[meta["model"]]
    stage = pd.DataFrame(meta["split"]).T.rename_axis("partition").reset_index()
    baserate = t["events"] / t["n"]
    rubric = meta["selection"]
    comparison = f"{meta['model']} achieved validation average precision {val.average_precision:.3f} and ROC-AUC {val.roc_auc:.3f}. {comps.loc[comps.average_precision.idxmax(), 'model']} had the highest validation average precision ({comps.average_precision.max():.3f})."
    scope = f"{info['mode'].title()} mode used {info['cohort_rows']:,} mature, resolved accepted loans. The target is an eventual charge-off on an originated loan, conditional on this historical cohort."
    sample = f"The import scanned {info['valid_accepted_ids']:,} accepted loan records and {info['rejected_rows']:,} rejected application records. It discarded {info['invalid_id_rows']:,} accepted-file rows without a valid numeric loan ID. The seeded ID-based inclusion fraction was {info['sample_fraction']:.0%}. The retained accepted table contains {info['retained']:,} loans after removing {info['duplicate_ids_removed']:,} duplicate IDs."
    account = f"Of {int(k['loans']):,} loans, {int(k['defaults']):,} charged off ({k['default_rate']:.2%}) and {int(k['paid']):,} were fully paid. Original principal totaled USD {k['exposure'] / 1e6:,.1f} million, including USD {k['defaulted_principal'] / 1e6:,.1f} million on charged-off accounts. This is an exposure proxy. Computing realized loss requires cash flows and recoveries."

    def odds(field):
        row = coef.loc[field]
        return f"{row.odds_ratio:.2f} (95% CI {row.lower_95:.2f}–{row.upper_95:.2f})"

    associations = f"In the complete-case training regression, 20 additional FICO points corresponded to an adjusted odds ratio of {odds('fico_score')}. An additional USD 5,000 of requested principal corresponded to {odds('loan_amnt')}. These are conditional associations at fixed values of the other five predictors."
    results = f"At the locked threshold {t['threshold']:.2f}, the model flagged {t['tp']:,} of {t['events']:,} defaults and {t['fp']:,} fully paid loans on the {t['n']:,}-loan test cohort. Recall was {t['recall']:.1%} and precision was {t['precision']:.1%}. ROC-AUC was {t['roc_auc']:.3f}, average precision {t['average_precision']:.3f} against {baserate:.3f} prevalence, and Brier score {t['brier']:.3f}."
    costs = f"Validation cost was {int(policy.loc['cost', 'cost']):,} units at the selected threshold and {int(policy.loc['default', 'cost']):,} units at 0.50. The recall-oriented rule flagged {int(policy.loc['recall', 'tp']):,} defaults and {int(policy.loc['recall', 'fp']):,} paid loans. Costs assume {CFG['false_negative_cost']} units per missed default and {CFG['false_positive_cost']} per false alarm."
    limits = f"All modeled loans originated no later than {info['maturity_cutoff']}. A common {CFG['max_term_months']}-month seasoning window avoids including only fast-resolving recent loans. The latest test covers {stage.iloc[-1].start} through {stage.iloc[-1].end}. Final status comes from the retrospective file. As-of label histories are unavailable, so chronological evaluation cannot recreate which training labels were known on each decision date. Rejected applicants have no repayment outcome. Selection, policy changes, repeat borrowers and economic shifts limit generalization."
    fairness = "Income, employment, housing tenure and bureau variables may proxy for social or geographic disadvantage. Test recall, false-positive rate and calibration are tabulated by income, FICO, housing, term and month. Protected traits are neither collected for scoring nor inferred. Segment differences require investigation, and these data cannot certify protected-group fairness. A qualified human must own any real decision."
    recommendation = f"The selected rule sent {(t['tp'] + t['fp']) / t['n']:.1%} of test loans to enhanced review and missed {t['fn']:,} defaults. Size a review team against that workload before interpreting a cost scenario. Validate on recent mature vintages, establish actual loss and review costs, and assess disparities before considering a pilot."
    score_text = "The score equals the estimated probability of charge-off multiplied by 100 and rounded to the nearest integer. Standard or enhanced review follows the saved probability threshold. Demonstration bands summarize rounded scores and serve independently of the review threshold. Check band counts and average observed risk before interpreting rare ranges."
    fit = "Median imputation is fitted on training rows. Missing categorical values receive an explicit category. Unknown categories are ignored by the one-hot encoder. Logistic regression standardizes numeric fields. The application submits the same raw schema to the persisted feature and preprocessing pipeline used in training."
    weights = csv("class_weight_comparison")
    defaults = weights.loc[weights.rule.eq("default")].set_index("weighting")
    imbalance = (
        f"At the conventional 0.50 threshold, unweighted logistic regression achieved recall "
        f"{defaults.loc['unweighted', 'recall']:.1%} and precision {defaults.loc['unweighted', 'precision']:.1%}. "
        f"Balanced weights produced recall {defaults.loc['balanced', 'recall']:.1%} and precision "
        f"{defaults.loc['balanced', 'precision']:.1%}. Both diagnostics use the same C=0.1, training rows "
        "and natural validation prevalence. The table also shows how shifting the cutoff changes workload. "
        "These diagnostic probabilities precede calibration."
    )
    sections = [
        ("Executive summary", account + " " + results, ""),
        (
            "Problem and business objectives",
            "Estimate which historically accepted loans might need additional human review. The operational questions are how many defaults the model detects, how many repaying borrowers it flags, and how accurately its probabilities describe observed outcomes.",
            "",
        ),
        (
            "Scope and data sources",
            scope + " " + sample,
            html_table(csv("sql_source_status")),
        ),
        (
            "Architecture and technology",
            "Pandas and SQLite handle column selection, sampling and the cohort extract. NumPy, SciPy and Statsmodels support the analyses. Scikit-learn pipelines fit the classifiers. Matplotlib and Seaborn create figures. Streamlit and Plotly serve the local application. The PowerPoint export uses python-pptx.",
            "<p class='flow'>Source files → SQLite → mature cohort → training and calibration → validation policy → test → local scoring</p>",
        ),
        (
            "SQL integration and data quality",
            f"The loans table has a unique ID index plus vintage and grade indexes. A shared SQL view defines eligibility for the Parquet extract, KPIs and group queries. All {info['accepted_columns']} source fields have a role in the feature audit. Missing, unresolved and non-primary status labels are excluded from the binary outcome. A rejected-year table retains counts only.",
            html_table(csv("sql_quality")),
        ),
        (
            "Cleaning and missingness",
            "Percent fields become numeric percentage points. Employment below one year maps to zero and 10+ years maps to ten. Impossible dates and values become missing. The monthly issue date approximates the application reference month for credit age. IQR fences and box plots describe outliers, which remain in training. "
            + fit,
            image_html(
                "13_missing",
                "Missingness in the mature analytical cohort before model imputation.",
            ),
        ),
        (
            "Exploratory portfolio analysis",
            f"The average original loan was USD {k['mean_loan']:,.0f}, mean income was USD {k['mean_income']:,.0f}, average FICO was {k['mean_fico']:.0f}, and average DTI was {k['mean_dti']:.1f}%. Grade combines lender information unavailable to the pre-pricing score.",
            image_html(
                "02_fico", "Each count is the denominator of the charge-off rate shown."
            )
            + image_html(
                "20_portfolio", "Historical principal exposure by lender grade."
            ),
        ),
        (
            "Interactions and vintage effects",
            "Joint FICO and DTI cells illustrate how the distribution of debt burden changes comparisons within a score band. Descriptive rates include mature loans in all partitions. Model selection uses the designated validation period only.",
            image_html(
                "19_interaction",
                "Blank cells contain fewer than 30 loans or lack data.",
            )
            + image_html(
                "18_trends", "Early vintages have fewer observations and noisier rates."
            ),
        ),
        (
            "Statistical analysis",
            associations
            + " The binomial regression assumes independent loans, a linear log-odds effect and correctly measured covariates. HC1 standard errors address variance misspecification, with no borrower-level clustering available. Rank-biserial correlation summarizes Mann–Whitney effects. Cramér’s V measures categorical association. Sparse chi-square cells and multiple exploratory tests limit significance claims. Small p-values can accompany small operational effects.",
            html_table(
                coef.reset_index()[
                    [
                        "feature",
                        "increment",
                        "odds_ratio",
                        "lower_95",
                        "upper_95",
                        "vif",
                    ]
                ]
            )
            + html_table(
                csv("statistical_tests")[["field", "test", "n", "effect", "p_value"]]
            ),
        ),
        (
            "Feature engineering and leakage control",
            "The primary score uses requested amount, income, purpose, employment, housing and contemporaneous credit-bureau values. The FICO midpoint and credit history at issue approximate a bureau snapshot. Loan-to-income and open-to-total accounts use guarded denominators. Delinquency and bankruptcy indicators retain missingness. Pricing, grade, term, disbursement and servicing history are excluded from the primary model. Annualized installment burden is descriptive only. The separate grade-added validation benchmark achieved AP "
            + f"{price['average_precision']:.3f} versus {comps.set_index('model').loc['Logistic regression', 'average_precision']:.3f} for borrower-only logistic regression. Grade requires a later prediction stage.",
            "",
        ),
        (
            "Model development and hyperparameter tuning",
            "Training, sigmoid calibration, threshold/model validation and test use disjoint issue months. Two expanding-window folds within training tune logistic and forest candidates on average precision. Class weights compete with unweighted fits. Decision thresholds are varied on original class proportions. The sigmoid maps base log-odds to calibrated probabilities and uses a later calibration month or months.",
            html_table(stage)
            + html_table(
                csv("tuning")[["model", "parameters", "mean_cv_ap", "chosen"]]
            ),
        ),
        (
            "Class imbalance and review burden",
            imbalance,
            html_table(
                weights[
                    [
                        "weighting",
                        "rule",
                        "threshold",
                        "precision",
                        "recall",
                        "fp",
                        "fn",
                        "cost",
                    ]
                ]
            ),
        ),
        (
            "Candidate comparison",
            comparison + " " + rubric,
            html_table(
                comps[
                    [
                        "model",
                        "roc_auc",
                        "average_precision",
                        "precision",
                        "recall",
                        "brier",
                        "cost",
                        "fit_seconds",
                    ]
                ]
            )
            + image_html(
                "model_comparison",
                "Validation comparison at candidate-specific review thresholds.",
            ),
        ),
        (
            "Held-out test and probability quality",
            results,
            html_table(
                pd.DataFrame([t])[
                    [
                        "accuracy",
                        "specificity",
                        "balanced_accuracy",
                        "f1",
                        "log_loss",
                        "tn",
                        "fp",
                        "fn",
                        "tp",
                    ]
                ]
            )
            + image_html(
                "confusion",
                "Test confusion matrix at the locked probability threshold.",
            )
            + image_html("calibration", "Validation calibration curves by candidate."),
        ),
        (
            "Business cost and review thresholds",
            costs
            + " A false negative incurs assumed missed-default cost. A false positive consumes review capacity and can inconvenience a repaying borrower. True positives and true negatives receive zero cost in this scenario. The unit differences are hypothetical.",
            html_table(
                policy.reset_index()[
                    ["policy", "threshold", "precision", "recall", "fp", "fn", "cost"]
                ]
            )
            + image_html(
                "threshold_cost", "Validation cost across thresholds from 0.01 to 0.99."
            ),
        ),
        (
            "Model explanation and risk scoring",
            f"The largest validation permutation effects were {', '.join(imp.feature.head(3))}. Shuffling an input disrupts raw and derived features that depend on it. Correlated features can share importance. Forest impurity rankings favor variables with more split opportunities. Local explanations replace one input with a training reference and report the change in probability. These differences can overlap. "
            + score_text,
            image_html(
                "permutation", "Average precision loss when a predictor is shuffled."
            )
            + html_table(
                seg[seg.segment == "band"][["value", "n", "observed", "mean_pd"]]
            ),
        ),
        (
            "Dashboard and local workflow",
            "The eight-page CreditRisk AI workspace links filtered portfolio KPIs to SQL-derived evidence, held-out performance and local applicant scoring. The batch page validates the schema, scores in memory and exports row-aligned predictions. Its CSV template comes from the saved training reference. Open the report and presentation on the documentation page.",
            "",
        ),
        (
            "Fairness and responsible use",
            fairness,
            html_table(
                seg[seg.segment == "income_band"][
                    [
                        "value",
                        "n",
                        "recall",
                        "false_positive_rate",
                        "observed",
                        "mean_pd",
                    ]
                ]
            ),
        ),
        (
            "Limitations and future work",
            limits
            + " Expand evaluation to contemporary time-aligned outcome snapshots, examine subgroup uncertainty and evaluate probability drift. Measure realized exposure, losses and review costs before any economic interpretation.",
            "",
        ),
        ("Business recommendations and conclusion", recommendation, ""),
        (
            "References",
            "Local source files and project-generated metrics supply all reported values. Reproducible analytical SQL is in sql/ and the complete chart commentary is in reports/figure_guide.md.",
            '<p><a href="https://www.kaggle.com/datasets/wordsforthewise/lending-club">LendingClub source dataset</a> · <a href="https://scikit-learn.org/stable/modules/model_evaluation.html">Scikit-learn evaluation metrics</a> · <a href="https://www.statsmodels.org/">Statsmodels</a> · <a href="https://docs.streamlit.io/">Streamlit</a></p>',
        ),
    ]
    css = """*{box-sizing:border-box}body{margin:0;background:#eef3f4;color:#19354b;font:16px/1.6 'Segoe UI',Arial,sans-serif}main{max-width:1040px;margin:auto;background:white;padding:0 6% 60px}header{margin:0 -7% 42px;padding:74px 7% 50px;background:#132f46;color:white;border-bottom:8px solid #13a093}header p{color:#c7e5e2;max-width:70ch}h1{font:600 48px/1.08 Georgia,serif;max-width:700px;margin:16px 0}h2{font:600 29px/1.2 Georgia,serif;color:#173b4e}section{border-top:1px solid #cbd8da;margin:36px 0;padding-top:16px}figure{margin:25px 0}img{max-width:100%;height:auto}figcaption,.note{color:#486272;font-size:14px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}td,th{text-align:left;border-bottom:1px solid #d7e0e2;padding:7px 9px;overflow-wrap:anywhere}th{background:#e3f1ef;color:#135b59}a{color:#066f6b}nav{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:14px}.flow{border-left:4px solid #078379;padding:12px;background:#eef6f5;font-weight:600}@media print{body,main{background:white;max-width:none}main{padding:0}header{margin:0;padding:30px;color:#123;background:#eef5f5}header p{color:#234}figure,table{break-inside:avoid}h2{break-after:avoid}nav{display:none}}"""
    nav = "".join(
        f'<a href="#s{i}">{escape(h)}</a>' for i, (h, _, _) in enumerate(sections)
    )
    html_sections = "".join(
        f'<section id="s{i}"><h2>{escape(h)}</h2><p>{escape(p)}</p>{extra}</section>'
        for i, (h, p, extra) in enumerate(sections)
    )
    html = f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Loan Default Risk Prediction | Analytical report</title><style>{css}</style><main><header><p>CREDIT RISK RESEARCH</p><h1>Loan default risk prediction</h1><p>Intelligent Credit Risk Assessment System</p><p>{escape(scope)}</p></header><nav>{nav}</nav>{html_sections}</main></html>'
    (REPORT / "final_report.html").write_text(html, encoding="utf-8")
    summary = "\n\n".join(
        [
            "# Executive summary",
            scope,
            account,
            "## Borrower risk factors",
            associations,
            "## Held-out performance",
            comparison,
            results,
            "## Review implications",
            costs,
            recommendation,
            "## Scope limits",
            limits,
        ]
    )
    (REPORT / "executive_summary.md").write_text(summary + "\n", encoding="utf-8")
    card = "\n\n".join(
        [
            "# Model card",
            meta["model"] + " · Version " + meta["model_version"],
            "## Intended use",
            "Educational retrospective analysis and human review demonstrations for originated U.S. LendingClub loans. Automated credit decisions, pricing and adverse-action explanations are prohibited uses.",
            "## Development population",
            scope,
            sample,
            limits,
            "## Performance",
            results,
            rubric,
            "## Scoring and data minimization",
            score_text,
            "Only the saved borrower schema enters the model. Batch data is processed in memory. Keep the local service on loopback and use aggregated outputs for public demonstrations.",
            "## Fairness and oversight",
            fairness,
            "## Monitoring",
            "Track input missingness and range drift, calibration by vintage, review volume, and segment false-positive and false-negative rates. Investigate changes with adequate sample counts and mature outcomes. Reassess costs before changing review thresholds.",
        ]
    )
    (REPORT / "model_card.md").write_text(card + "\n", encoding="utf-8")
    (REPORT / "cleaning_summary.md").write_text(
        "# Cleaning summary\n\n"
        + sample
        + "\n\n"
        + scope
        + "\n\n"
        + limits
        + "\n\n"
        + fit
        + "\n\nDetailed counts are in metrics/missing_values.csv, metrics/outliers.csv and metrics/feature_audit.csv.\n",
        encoding="utf-8",
    )
    write_readme(meta, scope, account, results, comparison, associations, limits)
    return sections


def write_readme(meta, scope, account, results, comparison, associations, limits):
    fence = chr(96) * 3
    readme = f"""# Loan Default Risk Prediction
## Intelligent Credit Risk Assessment System

A local research project that predicts eventual charge-off among historically accepted LendingClub loans. CreditRisk AI lets a reviewer explore the portfolio, compare models, score demonstration applicants and inspect the reasons a score moved.

### Latest experiment

{scope}

{account}

{comparison} {results}

{associations}

### Getting started

With the supplied Windows environment, run these commands from the project directory. No retraining is needed to open the dashboard.

{fence}powershell
.\\.venv\\Scripts\\python.exe -m streamlit run dashboard/app.py
{fence}

For a fresh installation, use 64-bit Python 3.12–3.14 with the scientific dependencies available for your platform. The delivered run used the versions recorded in reports/runtime_versions.txt. Scikit-learn pickles should use the same library versions, otherwise rebuild the models locally.

{fence}bash
python -m venv .venv
# Windows PowerShell
.\\.venv\\Scripts\\Activate.ps1
# Linux or macOS
# source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --mode fast
python -m streamlit run dashboard/app.py
python -m notebook
python -m pytest tests -v
{fence}

### Data and execution

Keep the two existing accepted and rejected CSV folders beside main.py. Alternatively put the sources in data/raw. CSV.GZ and ZIP members with accepted/rejected names are supported. For other locations use explicit overrides.

{fence}bash
python main.py --mode fast --accepted path/to/accepted.csv --rejected path/to/rejected.csv
python main.py --mode full
{fence}

Fast mode scans the entire accepted source and deterministically retains a fraction by loan ID. Both modes count the entire rejected file by application year. Full mode includes every valid accepted ID before applying the identical maturity and target rules. Adjust paths, sampling, seasoning, cost, risk bands and training resources in config.yaml. The pipeline rebuilds the SQLite database, figures, model artifacts, executed notebooks and reports. Run one build at a time and reopen the dashboard after a successful build.

### Architecture

{fence}mermaid
flowchart TD
 A[Historical loan files] --> B[SQLite database]
 B --> C[Cleaning and cohort validation]
 C --> D[Exploratory and statistical analysis]
 D --> E[Financial features]
 E --> F[Model training]
 F --> G[Evaluation and probability calibration]
 G --> H[Model explanation]
 H --> I[Risk scoring]
 I --> J[Streamlit dashboard]
 J --> K[Human portfolio review]
{fence}

| Directory | Use |
| --- | --- |
| data/database | Indexed SQLite database, cleaned loan records, accepted status totals, rejected application counts and cohort view |
| data/processed | Analysis-ready Parquet cohort |
| src | Source discovery, ingestion, preprocessing, fitting, evaluation, scoring, analysis and publishing |
| sql | Executable cohort, segmentation, exposure and quality queries |
| notebooks | Seven executed notebooks covering data understanding through explainability |
| models | Five trained candidates, selected calibrated pipeline, schema and threshold |
| dashboard | Eight-page local Streamlit application |
| reports | Standalone HTML report, PowerPoint, summary, model card and illustrated figure guide |
| reports/metrics | CSV and JSON outputs, source-field audit, tuning, threshold scenarios and held-out predictions |
| tests | Data, model, dashboard and deliverable regression checks |

### Review workflow

Read [the executive summary](reports/executive_summary.md), open [the report](reports/final_report.html) or present [the slide deck](reports/Loan_Default_Risk_Prediction.pptx). Use the notebooks in numeric order after building the project. Each notebook independently locates the project root, reads real outputs and runs its own checks. The training notebook fits a comparison model. Full model fitting is centralized in main.py.

The dashboard includes six portfolio filters, exploratory plots, exposure and cost scenarios, held-out performance, a single-applicant form, explanations, batch CSV scoring and report downloads. Use the batch page to obtain the exact input schema. Empty fields use training imputation; an entirely empty record or invalid numeric field fails validation. Downloaded output retains original row numbers. Applicant uploads stay in memory.

![CreditRisk AI executive overview](screenshots/executive_overview.png)

### Score, selection and intended use

The score rounds 100 times the calibrated probability. The five illustrative ranges run from low (0–20) to very high (81–100). The saved threshold ({meta["test"]["threshold"]:.2f}) uses the underlying probability. Enhanced review can therefore begin within a low score band. Inspect observed band counts in reports/metrics/segment_performance.csv. The 0–100 demonstration score differs from a bureau credit score.

{meta["selection"]}

The pipeline combines pandas, NumPy, SciPy, Statsmodels, SQLite, scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit, Jupyter, joblib and python-pptx. It uses training-only feature preprocessing, chronological training folds, a subsequent sigmoid calibration period, a separate selection period and a locked final test.

### Limitations and future work

{limits}

Use for educational analysis and human review. Investigate proxy effects and subgroup disparities. A future evaluation needs recent vintages, timestamped outcomes, calibrated loss assumptions and independent review. Public releases should include source, aggregate reports and permitted figures. Original data, database, models and record-level predictions are ignored by Git. The MIT license covers project code. Source data retains its own terms.

### References

- [LendingClub historical accepted and rejected files](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- [Scikit-learn preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html)
- [Scikit-learn model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Statsmodels](https://www.statsmodels.org/) and [Streamlit documentation](https://docs.streamlit.io/)
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")
