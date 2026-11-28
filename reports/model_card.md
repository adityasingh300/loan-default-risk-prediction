# Model card

Logistic regression · Version 1.0

## Intended use

Educational retrospective analysis and human review demonstrations for originated U.S. LendingClub loans. Automated credit decisions, pricing and adverse-action explanations are prohibited uses.

## Development population

Fast mode used 36,329 mature, resolved accepted loans. The target is an eventual charge-off on an originated loan, conditional on this historical cohort.

The import scanned 2,260,668 accepted loan records and 27,648,741 rejected application records. It discarded 33 accepted-file rows without a valid numeric loan ID. The seeded ID-based inclusion fraction was 16%. The retained accepted table contains 361,551 loans after removing 0 duplicate IDs.

All modeled loans originated no later than 2013-12. A common 60-month seasoning window avoids including only fast-resolving recent loans. The latest test covers 2013-11 through 2013-12. Final status comes from the retrospective file. As-of label histories are unavailable, so chronological evaluation cannot recreate which training labels were known on each decision date. Rejected applicants have no repayment outcome. Selection, policy changes, repeat borrowers and economic shifts limit generalization.

## Performance

At the locked threshold 0.19, the model flagged 316 of 705 defaults and 1,057 fully paid loans on the 4,751-loan test cohort. Recall was 44.8% and precision was 23.0%. ROC-AUC was 0.644, average precision 0.225 against 0.148 prevalence, and Brier score 0.123.

Within 0.015 AP and 0.02 ROC-AUC of validation leaders, keep cost within 0.02 units/loan of best, then Brier within 0.005. Prefer logistic regression when eligible; otherwise minimize cost, Brier, and fit time.

## Scoring and data minimization

The score equals the estimated probability of charge-off multiplied by 100 and rounded to the nearest integer. Standard or enhanced review follows the saved probability threshold. Demonstration bands summarize rounded scores and serve independently of the review threshold. Check band counts and average observed risk before interpreting rare ranges.

Only the saved borrower schema enters the model. Batch data is processed in memory. Keep the local service on loopback and use aggregated outputs for public demonstrations.

## Fairness and oversight

Income, employment, housing tenure and bureau variables may proxy for social or geographic disadvantage. Test recall, false-positive rate and calibration are tabulated by income, FICO, housing, term and month. Protected traits are neither collected for scoring nor inferred. Segment differences require investigation, and these data cannot certify protected-group fairness. A qualified human must own any real decision.

## Monitoring

Track input missingness and range drift, calibration by vintage, review volume, and segment false-positive and false-negative rates. Investigate changes with adequate sample counts and mature outcomes. Reassess costs before changing review thresholds.
