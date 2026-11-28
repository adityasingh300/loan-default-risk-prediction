<div align="center">

# ◈ CreditRisk AI — Loan Default Risk Prediction

### End-to-End Credit Risk Modeling, SQL Cohort Analytics, Explainability & Streamlit Intelligence Platform

<p>
  <a href="https://loan-default-risk-predictions.streamlit.app/">
    <img src="https://img.shields.io/badge/Live_Demo-Streamlit_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  </a>
  <img src="https://img.shields.io/badge/Python-3.12%E2%80%933.14-193755?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.9.1-087f78?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-8_Pages-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/SQLite_%2B_Parquet-Data_Pipeline-193755?style=for-the-badge&logo=sqlite&logoColor=white"/>
  <img src="https://img.shields.io/badge/Pytest-25_Passing-15803d?style=for-the-badge&logo=pytest&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-ad622d?style=for-the-badge"/>
</p>

<p>
  👉 <a href="https://loan-default-risk-predictions.streamlit.app/"><strong>Launch Live Interactive Dashboard on Streamlit Cloud</strong></a>
</p>

<p>
  <strong>CreditRisk AI</strong> is a reproducible, end-to-end credit risk research and decision-support system built on historical LendingClub loan data. It automates SQLite cohort ingestion, statistical EDA, chronological leak-free training, sigmoid probability calibration, asymmetric cost thresholding, single &amp; batch risk scoring, 35 analytical figures, 7 executed Jupyter notebooks, a 20-slide PowerPoint deck, an HTML report, and an 8-page interactive Streamlit workspace.
</p>

</div>

---

## 📸 Dashboard Showcase

<table>
<tr>
<td width="50%" align="center">
  <img src="screenshots/executive_overview.png" alt="CreditRisk AI Executive Overview" width="100%"/>
  <br/><sub><b>Executive Overview</b> — Portfolio KPIs, charge-off rate &amp; principal exposure</sub>
</td>
<td width="50%" align="center">
  <img src="screenshots/applicant_assessment.png" alt="CreditRisk AI Individual Risk Assessment" width="100%"/>
  <br/><sub><b>Loan Risk Predictor</b> — Calibrated default probability, score band &amp; factor drivers</sub>
</td>
</tr>
</table>

---

## 📊 Key Experiment & Cohort Highlights

> Based on the delivered `fast` mode build (`config.yaml`: `seed=42`, `fast_fraction=0.16`, `max_term_months=60`, `observation_month="2018-12"`, `FN:FP cost = 5:1`).

| Metric / Dimension | Observed Result |
|---|---|
| **Raw Source Scope** | `2,260,701` accepted loan rows scanned (`2,260,668` valid IDs) · `27,648,741` rejected applications indexed by year |
| **Seasoned Resolved Cohort** | `36,329` mature loans (originated `≤ 2013-12`, 60-month seasoning window) |
| **Repayment Split** | `30,682` Fully Paid (`84.46%`) · `5,647` Charged Off (`15.54%` default rate) |
| **Originated Principal Exposure** | `USD 500.3M` total principal (`USD 83.8M` on charged-off loans; exposure proxy) |
| **Chronological 4-Way Split** | Train `25,162` (`2007-08`–`2013-07`) → Calibration `2,067` (`2013-08`) → Validation `4,349` (`2013-09`–`2013-10`) → Test `4,751` (`2013-11`–`2013-12`) |
| **Selected Production Pipeline** | **Logistic Regression** (13 features, sigmoid-calibrated, locked review threshold `0.19`) |
| **Held-Out Test Performance (`n = 4,751`)** | **ROC-AUC:** `0.644` · **Average Precision:** `0.225` (vs `0.148` prevalence) · **Brier:** `0.123` · **Recall:** `44.8%` (`316/705`) · **Precision:** `23.0%` (`316/1,373`) |
| **Automated Verification** | `25/25` `pytest` checks passing · `35` validated PNG figures · `7` executed notebooks · `20`-slide PPTX |

### Validation Model Comparison (`n = 4,349`, `657` defaults)

| Model | Threshold | Val AP | ROC-AUC | Brier | Precision | Recall | Expected Cost (`5:1`) | Fit Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic regression** *(Selected)* | `0.19` | `0.241` | `0.643` | `0.124` | `23.9%` | `48.6%` | `2,708` | `4.46 s` |
| **Random forest** | `0.19` | `0.248` | `0.653` | `0.123` | `24.2%` | `49.0%` | `2,683` | `8.11 s` |
| **Gradient boosting** | `0.18` | `0.237` | `0.647` | `0.124` | `23.0%` | `53.3%` | `2,705` | `1.38 s` |
| **Decision tree** | `0.18` | `0.217` | `0.619` | `0.125` | `21.9%` | `54.6%` | `2,774` | `0.84 s` |
| **Prior baseline** | `0.99` | `0.151` | `0.500` | `0.128` | `0.0%` | `0.0%` | `3,285` | `0.85 s` |

> **Selection rule:** Keep candidates within `0.015` AP and `0.020` ROC-AUC of validation leaders, within `0.02` cost/loan of best, and `0.005` Brier; prefer Logistic Regression when eligible for interpretability and calibration stability.

### Key Conditional Risk Factors (Adjusted Odds Ratios, `n = 25,138`)

| Predictor | Increment | Adjusted Odds Ratio | 95% CI | Direction |
|---|---:|---:|---|---|
| **FICO Score** | `+20 pts` | `0.78` | `0.76 – 0.81` | Lower default odds |
| **Annual Income** | `+$10,000` | `0.94` | `0.92 – 0.95` | Lower default odds |
| **Credit History** | `+5 years` | `0.95` | `0.93 – 0.98` | Lower default odds |
| **Debt-to-Income (DTI)** | `+10%` | `1.13` | `1.07 – 1.19` | Higher default odds |
| **Loan Amount** | `+$5,000` | `1.22` | `1.19 – 1.25` | Higher default odds |

---

## 📈 Visual Analytics & Diagnostic Figures

<table>
<tr>
<td width="50%" align="center">
  <img src="reports/figures/roc.png" alt="ROC Curve" width="100%"/>
  <br/><sub>Held-Out &amp; Validation ROC Curve</sub>
</td>
<td width="50%" align="center">
  <img src="reports/figures/pr.png" alt="Precision-Recall Curve" width="100%"/>
  <br/><sub>Precision-Recall Curve vs Baseline Prevalence</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
  <img src="reports/figures/threshold_cost.png" alt="Threshold Cost Curve" width="100%"/>
  <br/><sub>Cost-Optimal Review Threshold Curve (FN:FP = 5:1)</sub>
</td>
<td width="50%" align="center">
  <img src="reports/figures/permutation.png" alt="Permutation Feature Importance" width="100%"/>
  <br/><sub>Permutation Importance on Held-Out Cohort</sub>
</td>
</tr>
</table>

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["Historical LendingClub CSVs<br/>(Accepted + Rejected)"] --> B["SQLite Cohort Warehouse<br/>(src/database.py + sql/)"]
    B --> C["60-Month Seasoning &amp; Leak-Free Split<br/>(src/preprocessing.py)"]
    C --> D["Statistical EDA &amp; Odds Ratios<br/>(src/analysis.py)"]
    C --> E["13-Feature Preprocessing Pipeline<br/>(src/feature_engineering.py)"]
    E --> F["5 Candidate Models + Sigmoid Calibration<br/>(src/train.py)"]
    F --> G["Asymmetric Cost Thresholding (0.19)<br/>(src/evaluate.py)"]
    G --> H["35 Figures, HTML Report &amp; 20-Slide PPTX<br/>(figures.py, reporting.py, presentation.py)"]
    G --> I["7 Executed Jupyter Notebooks<br/>(src/notebooks.py)"]
    G --> J["8-Page Streamlit Application<br/>(dashboard/app.py + risk_scoring.py)"]
```

---

## 🖥️ 8-Page Streamlit Workspace (`dashboard/app.py`)

Explore the live deployed workspace at **[loan-default-risk-predictions.streamlit.app](https://loan-default-risk-predictions.streamlit.app/)** or run locally (`streamlit run dashboard/app.py`):

1. **Executive overview** — Cohort volume, repayment split, total principal exposure, and defaulted principal KPIs across 6 portfolio filters.
2. **Exploratory data analysis** — Interactive comparisons across FICO bands, income, DTI, credit utilization, loan amount, grade, purpose, employment length, and home ownership.
3. **Portfolio risk analytics** — Exposure distribution and interactive FN/FP cost-ratio threshold trade-offs.
4. **Model performance** — Validation model comparison, ROC/PR curves, calibration diagnostics, and locked test-set confusion matrix.
5. **Loan risk predictor** — Individual applicant scoring (`0–100` calibrated score + 5 risk bands) with instant factor-level reason codes.
6. **Model explainability** — Permutation importance, logistic coefficients/odds ratios, and subgroup error analysis.
7. **Batch prediction** — Download the exact CSV input template, upload applicant batches in-memory, validate schema, and export scored CSV results preserving original row order.
8. **Reports and documentation** — Direct access to [executive_summary.md](reports/executive_summary.md), [final_report.html](reports/final_report.html), [Loan_Default_Risk_Prediction.pptx](reports/Loan_Default_Risk_Prediction.pptx), and [model_card.md](reports/model_card.md).

---

## 🚀 Getting Started

### 1. Run the Dashboard Immediately (Existing Windows `.venv`)

No retraining is required when artifacts are already built locally:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

### 2. Fresh Installation & Full Pipeline Execution

Use 64-bit Python `3.12–3.14` (reference package versions are recorded in [reports/runtime_versions.txt](reports/runtime_versions.txt)):

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

python -m pip install -r requirements.txt
```

Place the LendingClub `accepted_2007_to_2018Q4.csv` and `rejected_2007_to_2018Q4.csv` sources beside `main.py` or inside `data/raw/` (CSV, `.csv.gz`, and `.zip` supported), or pass explicit paths:

```bash
# Fast deterministic cohort build (16% sample by loan ID, counts all rejected rows)
python main.py --mode fast

# Or pass custom source paths
python main.py --mode fast --accepted path/to/accepted.csv --rejected path/to/rejected.csv

# Full cohort build
python main.py --mode full

# Launch dashboard, notebooks, and automated tests
python -m streamlit run dashboard/app.py
python -m notebook
python -m pytest tests -v
```

> **Configuration:** Adjust sampling (`fast_fraction`), `observation_month`, `max_term_months`, cost matrix (`false_negative_cost: 5`, `false_positive_cost: 1`), risk bands, and tree/thread budgets in [config.yaml](config.yaml). `main.py` enforces a `.pipeline.lock` single-writer guard and rebuilds the SQLite database, Parquet cohort, models, 35 PNG figures, HTML report, PPTX deck, and 7 executed notebooks.

---

## 📁 Repository Structure

| Path | Purpose |
|---|---|
| [main.py](main.py) | Single-entry orchestrator with OS file lock (`import_data` → `analyze` → `train` → `figures` → `reporting` → `presentation` → `notebooks`) |
| [config.yaml](config.yaml) | Pipeline hyperparameters, seasoning window, cost weights, risk bands & resource limits |
| [src/](src/) | Modular Python package (`config.py`, `data_loader.py`, `database.py`, `preprocessing.py`, `feature_engineering.py`, `imbalance.py`, `train.py`, `evaluate.py`, `risk_scoring.py`, `analysis.py`, `figures.py`, `reporting.py`, `presentation.py`, `notebooks.py`) |
| [sql/](sql/) | Executable SQL scripts: [create_tables.sql](sql/create_tables.sql), [data_extraction.sql](sql/data_extraction.sql), [data_quality_checks.sql](sql/data_quality_checks.sql), [risk_analysis_queries.sql](sql/risk_analysis_queries.sql) |
| [dashboard/](dashboard/) | 8-page Streamlit application ([app.py](dashboard/app.py)) and custom styling ([workspace.css](dashboard/workspace.css)) |
| [notebooks/](notebooks/) | 7 executed notebooks (`01_data_understanding` through `07_model_explainability`) |
| [models/](models/) | Fitted candidate bundles (`*.joblib` gitignored), selected inference model, [decision_threshold.json](models/decision_threshold.json) & [model_metadata.json](models/model_metadata.json) |
| [reports/](reports/) | [executive_summary.md](reports/executive_summary.md), [final_report.html](reports/final_report.html), [Loan_Default_Risk_Prediction.pptx](reports/Loan_Default_Risk_Prediction.pptx), [model_card.md](reports/model_card.md), [figure_guide.md](reports/figure_guide.md), [verification.md](reports/verification.md), `figures/` (`35` PNGs) & `metrics/` (CSVs/JSONs) |
| [tests/](tests/) | `25` automated `pytest` checks across [test_data.py](tests/test_data.py), [test_scoring.py](tests/test_scoring.py), [test_dashboard.py](tests/test_dashboard.py) & [test_import_workflow.py](tests/test_import_workflow.py) |
| `data/` | `data/database/lending_club.db` & `data/processed/loans.parquet` (generated locally, ignored by Git via [.gitignore](.gitignore)) |

---

## ⚠️ Score Interpretation, Limitations & Responsible Use

- **Demonstration Score vs. Bureau Score:** The `0–100` score rounds `100 × calibrated_probability` across five illustrative bands (`0–20` Low to `81–100` Very High). The `0.19` review threshold operates directly on the underlying calibrated probability, so enhanced review can trigger within the lower numeric band (`reports/metrics/segment_performance.csv`).
- **Cohort & Vintage Scope:** Modeled loans originated `≤ 2013-12` under a uniform 60-month seasoning rule (test cohort `2013-11`–`2013-12`) to prevent survivorship bias from immature loans.
- **No As-Of Label Snapshots & Rejected Outcomes:** Outcomes come from retrospective snapshots (`2018-12`), and rejected applicants lack repayment history. Policy shifts, macro cycles, and repeat borrowers limit out-of-time generalization.
- **Intended Use:** Built for educational research, portfolio diagnostics, and human-in-the-loop review (`28.9%` test review rate at threshold `0.19`). Investigate proxy variables and subgroup calibration disparities before any operational pilot.

---

## 📚 References & License

- [LendingClub Historical Accepted & Rejected Loans Dataset](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- [Scikit-learn Preprocessing & Calibration Documentation](https://scikit-learn.org/stable/modules/preprocessing.html)
- [Scikit-learn Model Evaluation Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Statsmodels](https://www.statsmodels.org/) · [Streamlit Documentation](https://docs.streamlit.io/)

Project source code is released under the [MIT License](LICENSE). Source dataset retains its original terms.
