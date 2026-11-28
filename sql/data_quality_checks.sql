-- name: quality
SELECT COUNT(*) AS sampled_rows, COUNT(DISTINCT id) AS distinct_loans,
SUM(annual_inc IS NULL) AS missing_income, SUM(fico_score IS NULL) AS missing_fico,
SUM(issue_d IS NULL) AS missing_date, SUM(loan_default IS NULL) AS outside_binary_target FROM loans;

-- name: duplicate_ids
SELECT id,COUNT(*) AS occurrences FROM loans GROUP BY id HAVING COUNT(*)>1;

-- name: source_status
SELECT * FROM source_status ORDER BY loans DESC;

-- name: rejected_yearly
SELECT * FROM rejected_yearly ORDER BY year;