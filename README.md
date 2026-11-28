# Loan Default Risk Prediction
## Intelligent Credit Risk Assessment System

A local research project that predicts eventual charge-off among historically accepted LendingClub loans. CreditRisk AI lets a reviewer explore the portfolio, compare models, score demonstration applicants and inspect the reasons a score moved.

### Latest experiment

Fast mode used 36,329 mature, resolved accepted loans. The target is an eventual charge-off on an originated loan, conditional on this historical cohort.

Of 36,329 loans, 5,647 charged off (15.54%) and 30,682 were fully paid. Original principal totaled USD 500.3 million, including USD 83.8 million on charged-off accounts. This is an exposure proxy. Computing realized loss requires cash flows and recoveries.

Logistic regression achieved validation average precision 0.241 and ROC-AUC 0.643. Random forest had the highest validation average precision (0.248). At the locked threshold 0.19, the model flagged 316 of 705 defaults and 1,057 fully paid loans on the 4,751-loan test cohort. Recall was 44.8% and precision was 23.0%. ROC-AUC was 0.644, average precision 0.225 against 0.148 prevalence, and Brier score 0.123.

In the complete-case training regression, 20 additional FICO points corresponded to an adjusted odds ratio of 0.78 (95% CI 0.76–0.81). An additional USD 5,000 of requested principal corresponded to 1.22 (95% CI 1.19–1.25). These are conditional associations at fixed values of the other five predictors.

### Getting started

With the supplied Windows environment, run these commands from the project directory. No retraining is needed to open the dashboard.

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

For a fresh installation, use 64-bit Python 3.12–3.14 with the scientific dependencies available for your platform. The delivered run used the versions recorded in reports/runtime_versions.txt. Scikit-learn pickles should use the same library versions, otherwise rebuild the models locally.

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux or macOS
# source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --mode fast
python -m streamlit run dashboard/app.py
python -m notebook
python -m pytest tests -v
```

### Data and execution

Keep the two existing accepted and rejected CSV folders beside main.py. Alternatively put the sources in data/raw. CSV.GZ and ZIP members with accepted/rejected names are supported. For other locations use explicit overrides.

```bash
python main.py --mode fast --accepted path/to/accepted.csv --rejected path/to/rejected.csv
python main.py --mode full
```

Fast mode scans the entire accepted source and deterministically retains a fraction by loan ID. Both modes count the entire rejected file by application year. Full mode includes every valid accepted ID before applying the identical maturity and target rules. Adjust paths, sampling, seasoning, cost, risk bands and training resources in config.yaml. The pipeline rebuilds the SQLite database, figures, model artifacts, executed notebooks and reports. Run one build at a time and reopen the dashboard after a successful build.

### Architecture

```mermaid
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
```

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

The score rounds 100 times the calibrated probability. The five illustrative ranges run from low (0–20) to very high (81–100). The saved threshold (0.19) uses the underlying probability. Enhanced review can therefore begin within a low score band. Inspect observed band counts in reports/metrics/segment_performance.csv. The 0–100 demonstration score differs from a bureau credit score.

Within 0.015 AP and 0.02 ROC-AUC of validation leaders, keep cost within 0.02 units/loan of best, then Brier within 0.005. Prefer logistic regression when eligible; otherwise minimize cost, Brier, and fit time.

The pipeline combines pandas, NumPy, SciPy, Statsmodels, SQLite, scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit, Jupyter, joblib and python-pptx. It uses training-only feature preprocessing, chronological training folds, a subsequent sigmoid calibration period, a separate selection period and a locked final test.

### Limitations and future work

All modeled loans originated no later than 2013-12. A common 60-month seasoning window avoids including only fast-resolving recent loans. The latest test covers 2013-11 through 2013-12. Final status comes from the retrospective file. As-of label histories are unavailable, so chronological evaluation cannot recreate which training labels were known on each decision date. Rejected applicants have no repayment outcome. Selection, policy changes, repeat borrowers and economic shifts limit generalization.

Use for educational analysis and human review. Investigate proxy effects and subgroup disparities. A future evaluation needs recent vintages, timestamped outcomes, calibrated loss assumptions and independent review. Public releases should include source, aggregate reports and permitted figures. Original data, database, models and record-level predictions are ignored by Git. The MIT license covers project code. Source data retains its own terms.

### References

- [LendingClub historical accepted and rejected files](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- [Scikit-learn preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html)
- [Scikit-learn model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Statsmodels](https://www.statsmodels.org/) and [Streamlit documentation](https://docs.streamlit.io/)
