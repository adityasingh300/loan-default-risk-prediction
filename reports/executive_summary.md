# Executive summary

Fast mode used 36,329 mature, resolved accepted loans. The target is an eventual charge-off on an originated loan, conditional on this historical cohort.

Of 36,329 loans, 5,647 charged off (15.54%) and 30,682 were fully paid. Original principal totaled USD 500.3 million, including USD 83.8 million on charged-off accounts. This is an exposure proxy. Computing realized loss requires cash flows and recoveries.

## Borrower risk factors

In the complete-case training regression, 20 additional FICO points corresponded to an adjusted odds ratio of 0.78 (95% CI 0.76–0.81). An additional USD 5,000 of requested principal corresponded to 1.22 (95% CI 1.19–1.25). These are conditional associations at fixed values of the other five predictors.

## Held-out performance

Logistic regression achieved validation average precision 0.241 and ROC-AUC 0.643. Random forest had the highest validation average precision (0.248).

At the locked threshold 0.19, the model flagged 316 of 705 defaults and 1,057 fully paid loans on the 4,751-loan test cohort. Recall was 44.8% and precision was 23.0%. ROC-AUC was 0.644, average precision 0.225 against 0.148 prevalence, and Brier score 0.123.

## Review implications

Validation cost was 2,708 units at the selected threshold and 3,286 units at 0.50. The recall-oriented rule flagged 514 defaults and 2,237 paid loans. Costs assume 5 units per missed default and 1 per false alarm.

The selected rule sent 28.9% of test loans to enhanced review and missed 389 defaults. Size a review team against that workload before interpreting a cost scenario. Validate on recent mature vintages, establish actual loss and review costs, and assess disparities before considering a pilot.

## Scope limits

All modeled loans originated no later than 2013-12. A common 60-month seasoning window avoids including only fast-resolving recent loans. The latest test covers 2013-11 through 2013-12. Final status comes from the retrospective file. As-of label histories are unavailable, so chronological evaluation cannot recreate which training labels were known on each decision date. Rejected applicants have no repayment outcome. Selection, policy changes, repeat borrowers and economic shifts limit generalization.
