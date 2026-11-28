# Cleaning summary

The import scanned 2,260,668 accepted loan records and 27,648,741 rejected application records. It discarded 33 accepted-file rows without a valid numeric loan ID. The seeded ID-based inclusion fraction was 16%. The retained accepted table contains 361,551 loans after removing 0 duplicate IDs.

Fast mode used 36,329 mature, resolved accepted loans. The target is an eventual charge-off on an originated loan, conditional on this historical cohort.

All modeled loans originated no later than 2013-12. A common 60-month seasoning window avoids including only fast-resolving recent loans. The latest test covers 2013-11 through 2013-12. Final status comes from the retrospective file. As-of label histories are unavailable, so chronological evaluation cannot recreate which training labels were known on each decision date. Rejected applicants have no repayment outcome. Selection, policy changes, repeat borrowers and economic shifts limit generalization.

Median imputation is fitted on training rows. Missing categorical values receive an explicit category. Unknown categories are ignored by the one-hot encoder. Logistic regression standardizes numeric fields. The application submits the same raw schema to the persisted feature and preprocessing pipeline used in training.

Detailed counts are in metrics/missing_values.csv, metrics/outliers.csv and metrics/feature_audit.csv.
