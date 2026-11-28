SELECT * FROM loans WHERE loan_default IN (0,1) AND issue_d <= :maturity_cutoff
AND term_months IN (36,60) ORDER BY issue_d,id;