"""Create and execute seven small reproducible research notebooks."""

import nbformat as nb
from nbclient import NotebookClient
from .config import ROOT

SETUP = """from pathlib import Path
import sys, sqlite3
from contextlib import closing
import pandas as pd
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'config.yaml').exists())
sys.path.insert(0, str(root))
from src.config import MET, MODEL, CLEAN, DB, REPORT, read
meta = read(MODEL/'model_metadata.json')
print(f"{meta['data']['mode']} mode | {meta['data']['cohort_rows']:,} mature, resolved loans")
"""


def notebooks(execute=True):
    import sys

    if sys.platform == "win32":
        # Jupyter's ZMQ reader needs a selector loop; the default Proactor loop
        # adds a background selector thread that can fail during Windows teardown.
        import asyncio
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    (ROOT / "notebooks").mkdir(exist_ok=True)

    specs = [
        (
            "01_data_understanding",
            "Population and outcome coverage",
            [
                (
                    "Which records enter the study?",
                    "q = meta['data']\npd.Series({k:q[k] for k in ['valid_accepted_ids','rejected_rows','selected','duplicate_ids_removed','cohort_rows','maturity_cutoff']})",
                ),
                (
                    "The accepted file records loan outcomes. Rejected applications supply only context.",
                    "with closing(sqlite3.connect(DB)) as con:\n    status=pd.read_sql_query('SELECT * FROM source_status ORDER BY loans DESC',con)\nstatus.assign(share=status.loans/status.loans.sum())",
                ),
            ],
        ),
        (
            "02_data_cleaning_preprocessing",
            "Cleaning and missing values",
            [
                (
                    "Inspect missingness before and after parsing and deduplication.",
                    "m=pd.read_csv(MET/'missing_values.csv')\nm.sort_values('missing_after_cleaning',ascending=False).head(12)",
                ),
                (
                    "Verify target mapping on the processed output.",
                    "d=pd.read_parquet(CLEAN,columns=['loan_status','loan_default','id'])\nassert d.id.is_unique\nassert d.loan_status.map({'Fully Paid':0,'Charged Off':1}).equals(d.loan_default)\npd.crosstab(d.loan_status,d.loan_default)",
                ),
                (
                    "Review statistical outliers before making any exclusion.",
                    "pd.read_csv(MET/'outliers.csv',index_col=0).sort_values('outside_fences',ascending=False).head(8)",
                ),
            ],
        ),
        (
            "03_exploratory_data_analysis",
            "Exposure and charge-off patterns",
            [
                (
                    "What happens to observed risk across credit-score bands?",
                    "with closing(sqlite3.connect(DB)) as con:\n    bands=pd.read_sql_query('SELECT fico_band,COUNT(*) AS n,AVG(loan_default) AS rate FROM cohort GROUP BY fico_band',con)\nbands",
                ),
                (
                    "Compare the exposure carried in each grade with its share of charged-off principal.",
                    "g=pd.read_csv(MET/'sql_exposure_by_grade.csv')\ng.assign(exposure_share=g.exposure/g.exposure.sum(),defaulted_share=g.defaulted_principal/g.defaulted_principal.sum())",
                ),
                (
                    "Inspect interaction cells. Small groups are suppressed.",
                    "from IPython.display import Image,display\ndisplay(Image(filename=str(REPORT/'figures/19_interaction.png'),width=720))",
                ),
            ],
        ),
        (
            "04_feature_engineering",
            "Borrower inputs and financial ratios",
            [
                (
                    "Recompute ratios using the same transformer as inference.",
                    "from src.preprocessing import FEATURES\nfrom src.feature_engineering import engineer\nd=pd.read_parquet(CLEAN)\nx=engineer(d[FEATURES])\nx[['loan_amnt','annual_inc','loan_to_income','open_account_ratio','any_delinquency']].describe().round(3)",
                ),
                (
                    "Verify the zero-income boundary and the feature allowlist.",
                    "sample=d[FEATURES].iloc[:1].copy()\nsample['annual_inc']=0\nassert pd.isna(engineer(sample).loan_to_income.iloc[0])\naudit=pd.read_csv(MET/'feature_audit.csv')\naudit.role_or_reason.value_counts()",
                ),
            ],
        ),
        (
            "05_model_training",
            "Chronological model development",
            [
                (
                    "Inspect the actual candidate search and time windows.",
                    "pd.DataFrame(meta['split']).T",
                ),
                (
                    "Fit an independent logistic candidate on the original training partition.",
                    "from src.train import split_data\nfrom src.feature_engineering import pipeline\nfrom src.preprocessing import FEATURES\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.metrics import average_precision_score\nd=pd.read_parquet(CLEAN)\ntrain,cal,val,test=split_data(d)\ncandidate=pipeline(LogisticRegression(C=0.1,max_iter=700,random_state=42),scale=True)\ncandidate.fit(train[FEATURES],train.loan_default)\nprint('Validation AP:', round(average_precision_score(val.loan_default,candidate.predict_proba(val[FEATURES])[:,1]),4))",
                ),
                (
                    "Inspect the forward-fold search results and class-weight alternatives.",
                    "pd.read_csv(MET/'tuning.csv').sort_values(['model','rank'])",
                ),
            ],
        ),
        (
            "06_model_evaluation",
            "Review cost and held-out evaluation",
            [
                (
                    "Compare rules using only the validation cohort.",
                    "pd.read_csv(MET/'policies.csv')[['policy','threshold','precision','recall','fp','fn','cost']]",
                ),
                (
                    "Independently recompute final metrics from stored test predictions.",
                    "from src.evaluate import metrics\nf=pd.read_parquet(MET/'test_predictions.parquet')\nt=read(MODEL/'decision_threshold.json')['threshold']\naudit=metrics(f.loan_default,f.probability.to_numpy(),t)\nassert audit==read(MET/'test_metrics.json')\npd.Series(audit)",
                ),
                (
                    "Check observed risk against estimated probability in each populated demonstration band.",
                    "s=pd.read_csv(MET/'segment_performance.csv')\ns[s.segment.eq('band')][['value','n','observed','mean_pd']]",
                ),
            ],
        ),
        (
            "07_model_explainability",
            "Global and individual model explanations",
            [
                (
                    "Compare raw-input permutation importance with adjusted odds ratios.",
                    "pd.read_csv(MET/'selected_permutation.csv').head(10)",
                ),
                (
                    "Estimate conditional associations with 95% robust confidence intervals.",
                    "pd.read_csv(MET/'odds_ratios.csv')[['feature','increment','odds_ratio','lower_95','upper_95','vif']]",
                ),
                (
                    "Score a demonstration profile and replace one input at a time. Differences may overlap.",
                    "from src.risk_scoring import load_bundle,score,explain_one\nb=load_bundle()\nprofile=pd.DataFrame([dict(meta['reference'],annual_inc=48000.0,loan_amnt=18000.0)])\ndisplay(score(profile,b))\nexplain_one(profile,b).head(6)",
                ),
            ],
        ),
    ]
    for stem, title, sections in specs:
        book = nb.v4.new_notebook(
            metadata={
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                }
            }
        )
        book.cells = [nb.v4.new_markdown_cell("# " + title), nb.v4.new_code_cell(SETUP)]
        for text, code in sections:
            book.cells.extend(
                [nb.v4.new_markdown_cell(text), nb.v4.new_code_cell(code)]
            )
        if execute:
            NotebookClient(
                book,
                timeout=180,
                kernel_name="python3",
                resources={"metadata": {"path": str(ROOT)}},
            ).execute()
        nb.write(book, ROOT / "notebooks" / (stem + ".ipynb"))
