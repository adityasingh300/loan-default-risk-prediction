# Figure guide

Fast mode · 36,329 mature resolved loans unless otherwise indicated.

## Which outcomes appear in the source?

![Which outcomes appear in the source?](figures/01_status.png)

The largest status was Fully Paid (1,076,751 records). Only Fully Paid and Charged Off supply the target. The horizontal scale is logarithmic.

## Charge-offs by origination FICO

![Charge-offs by origination FICO](figures/02_fico.png)

Among groups with at least 100 loans where available, 660–679 had the highest observed rate (20.7%, n=10,067). Compare counts before prioritizing a segment for review. Rates are unadjusted for vintage and borrower mix.

## Charge-offs by annual income ($)

![Charge-offs by annual income ($)](figures/03_income.png)

Among groups with at least 100 loans where available, <40k had the highest observed rate (18.6%, n=6,274). Compare counts before prioritizing a segment for review. Rates are unadjusted for vintage and borrower mix.

## Charge-offs by loan purpose

![Charge-offs by loan purpose](figures/04_purpose.png)

Among groups with at least 100 loans where available, small_business had the highest observed rate (24.6%, n=768). Compare counts before prioritizing a segment for review. Rates are unadjusted for vintage and borrower mix.

## Charge-offs by employment (years)

![Charge-offs by employment (years)](figures/05_employment.png)

Among groups with at least 100 loans where available, Unknown had the highest observed rate (21.2%, n=1,476). Compare counts before prioritizing a segment for review. Rates are unadjusted for vintage and borrower mix.

## Charge-offs by lender grade

![Charge-offs by lender grade](figures/06_grade.png)

Among groups with at least 100 loans where available, G had the highest observed rate (38.4%, n=224). Compare counts before prioritizing a segment for review. Rates are unadjusted for vintage and borrower mix.

## Charge-offs by debt-to-income (%)

![Charge-offs by debt-to-income (%)](figures/07_dti.png)

Among groups with at least 100 loans where available, 30–40 had the highest observed rate (21.3%, n=1,506). Compare counts before prioritizing a segment for review. Rates are unadjusted for vintage and borrower mix.

## Charge-offs by loan term (months)

![Charge-offs by loan term (months)](figures/12_term.png)

Among groups with at least 100 loans where available, 60.0 had the highest observed rate (25.1%, n=8,635). Compare counts before prioritizing a segment for review. Rates are unadjusted for vintage and borrower mix.

## Charge-offs by revolving utilization (%)

![Charge-offs by revolving utilization (%)](figures/17_utilization.png)

Among groups with at least 100 loans where available, 75–100 had the highest observed rate (18.2%, n=9,745). Compare counts before prioritizing a segment for review. Rates are unadjusted for vintage and borrower mix.

## Charge-offs by housing tenure

![Charge-offs by housing tenure](figures/21_housing.png)

Among groups with at least 100 loans where available, RENT had the highest observed rate (17.1%, n=15,030). Compare counts before prioritizing a segment for review. Rates are unadjusted for vintage and borrower mix.

## Charge-offs by requested principal ($)

![Charge-offs by requested principal ($)](figures/22_amount.png)

Among groups with at least 100 loans where available, 30k+ had the highest observed rate (19.7%, n=2,093). Compare counts before prioritizing a segment for review. Rates are unadjusted for vintage and borrower mix.

## Requested principal ($) distribution

![Requested principal ($) distribution](figures/08_loan.png)

The median was 12,000 across 36,329 observed values. This describes the center of the historical portfolio. Origination policy influences this distribution.

## Annual income ($) distribution

![Annual income ($) distribution](figures/09_income_distribution.png)

The median was 61,000 across 36,329 observed values. This describes the center of the historical portfolio. The income chart omits values above the 99th percentile for readability. Models retain those records.

## FICO midpoint distribution

![FICO midpoint distribution](figures/10_fico_distribution.png)

The median was 697 across 36,329 observed values. This describes the center of the historical portfolio. Origination policy influences this distribution.

## Interest rate (%) by outcome

![Interest rate (%) by outcome](figures/11_interest.png)

Group medians were 13.1 for paid loans and 15.8 for charge-offs. These differences can guide follow-up analysis. Whiskers use 1.5 IQR and extreme points are hidden only in the figure.

## Requested principal ($) by outcome

![Requested principal ($) by outcome](figures/15_loan_box.png)

Group medians were 12,000.0 for paid loans and 14,000.0 for charge-offs. These differences can guide follow-up analysis. Whiskers use 1.5 IQR and extreme points are hidden only in the figure.

## Annual income ($) by outcome

![Annual income ($) by outcome](figures/16_income_box.png)

Group medians were 62,500.0 for paid loans and 56,000.0 for charge-offs. These differences can guide follow-up analysis. Whiskers use 1.5 IQR and extreme points are hidden only in the figure.

## Missing values in the analytical cohort

![Missing values in the analytical cohort](figures/13_missing.png)

emp_length had the largest missing share (4.1%). Check reporting coverage before interpreting a variable. The cohort profile precedes model imputation.

## Rank correlations across loans

![Rank correlations across loans](figures/14_correlation.png)

FICO and interest rate had a Spearman correlation of -0.61. Factors can overlap, so separate rankings need care. Correlation alone provides no causal estimate.

## Charge-offs by origination year

![Charge-offs by origination year](figures/18_trends.png)

Rates ranged from 13.6% to 18.9%. Compare model calibration across vintages. Early vintages are small and lending policy can change.

## Charge-offs across two borrower characteristics

![Charge-offs across two borrower characteristics](figures/19_interaction.png)

Across cells with at least 30 loans, rates ranged from 5.0% to 24.9%. Joint segmentation reveals concentration hidden by a single average. Sparse and unknown cells are omitted.

## Charge-offs across two borrower characteristics

![Charge-offs across two borrower characteristics](figures/23_income_amount.png)

Across cells with at least 30 loans, rates ranged from 7.2% to 25.4%. Joint segmentation reveals concentration hidden by a single average. Sparse and unknown cells are omitted.

## Charge-offs across two borrower characteristics

![Charge-offs across two borrower characteristics](figures/24_util_amount.png)

Across cells with at least 30 loans, rates ranged from 8.1% to 21.7%. Joint segmentation reveals concentration hidden by a single average. Sparse and unknown cells are omitted.

## Original principal by lender grade

![Original principal by lender grade](figures/20_portfolio.png)

Grade B accounted for the largest original principal (USD 152.4m). Balance segment size against observed default rates. Principal on charged-off loans measures exposure before repayments and recoveries.

## ROC curves

![ROC curves](figures/roc.png)

The selected model was Logistic regression. Use the precision–recall and ROC curves to assess ranking, and the calibration curve to compare predictions with observed outcomes. These curves use the selection period.

## Precision–recall curves

![Precision–recall curves](figures/pr.png)

The selected model was Logistic regression. Use the precision–recall and ROC curves to assess ranking, and the calibration curve to compare predictions with observed outcomes. These curves use the selection period.

## Probability calibration

![Probability calibration](figures/calibration.png)

The selected model was Logistic regression. Use the precision–recall and ROC curves to assess ranking, and the calibration curve to compare predictions with observed outcomes. These curves use the selection period.

## Review flags on held-out loans

![Review flags on held-out loans](figures/confusion.png)

316 of 705 defaults were flagged. 1,057 paid loans were also flagged. Review capacity and missed defaults both matter.

## Validation ranking and probability error

![Validation ranking and probability error](figures/model_comparison.png)

Higher ROC-AUC and average precision indicate better ranking. Lower Brier indicates better probability estimates. Model choice also considers review cost.

## Ranking on training and validation loans

![Ranking on training and validation loans](figures/train_validation.png)

A larger training advantage can indicate overfitting or a change in borrower mix. Training values are in-sample.

## Candidate review outcomes

![Candidate review outcomes](figures/validation_confusions.png)

Each panel compares the observed class (rows) with its predicted class (columns). Model-specific, validation-selected thresholds can produce different tradeoffs even when ranking performance is similar.

## Illustrative cost units across review thresholds

![Illustrative cost units across review thresholds](figures/threshold_cost.png)

The validation cost rule selected 0.19. Different review costs or capacity can change this operating point. Units represent assumptions.

## Fraction across review thresholds

![Fraction across review thresholds](figures/threshold_precision_recall.png)

The validation cost rule selected 0.19. Different review costs or capacity can change this operating point. Units represent assumptions.

## Loans across review thresholds

![Loans across review thresholds](figures/threshold_errors.png)

The validation cost rule selected 0.19. Different review costs or capacity can change this operating point. Units represent assumptions.

## Predictors used by the selected model

![Predictors used by the selected model](figures/permutation.png)

loan_amnt produced the largest average precision decrease. Correlated inputs can share importance. Shuffling measures predictive dependence.