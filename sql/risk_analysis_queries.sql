-- name: portfolio
SELECT COUNT(*) AS loans, SUM(loan_default) AS defaults, COUNT(*)-SUM(loan_default) AS paid,
       AVG(loan_default) AS default_rate, AVG(loan_amnt) AS mean_loan, AVG(annual_inc) AS mean_income,
       AVG(fico_score) AS mean_fico, AVG(dti) AS mean_dti, SUM(loan_amnt) AS exposure,
       SUM(CASE WHEN loan_default=1 THEN loan_amnt ELSE 0 END) AS defaulted_principal FROM cohort;

-- name: by_grade
SELECT COALESCE(CAST(grade AS TEXT),'Unknown') AS segment, COUNT(*) AS n, SUM(loan_default) AS defaults,
       AVG(loan_default) AS default_rate, SUM(loan_amnt) AS exposure,
       SUM(CASE WHEN loan_default=1 THEN loan_amnt ELSE 0 END) AS defaulted_principal
FROM cohort GROUP BY grade HAVING COUNT(*)>0 ORDER BY grade;

-- name: by_purpose
SELECT COALESCE(CAST(purpose AS TEXT),'Unknown') AS segment, COUNT(*) AS n, SUM(loan_default) AS defaults,
       AVG(loan_default) AS default_rate, SUM(loan_amnt) AS exposure,
       SUM(CASE WHEN loan_default=1 THEN loan_amnt ELSE 0 END) AS defaulted_principal
FROM cohort GROUP BY purpose HAVING COUNT(*)>0 ORDER BY purpose;

-- name: by_income_band
SELECT COALESCE(CAST(income_band AS TEXT),'Unknown') AS segment, COUNT(*) AS n, SUM(loan_default) AS defaults,
       AVG(loan_default) AS default_rate, SUM(loan_amnt) AS exposure,
       SUM(CASE WHEN loan_default=1 THEN loan_amnt ELSE 0 END) AS defaulted_principal
FROM cohort GROUP BY income_band HAVING COUNT(*)>0 ORDER BY income_band;

-- name: by_fico_band
SELECT COALESCE(CAST(fico_band AS TEXT),'Unknown') AS segment, COUNT(*) AS n, SUM(loan_default) AS defaults,
       AVG(loan_default) AS default_rate, SUM(loan_amnt) AS exposure,
       SUM(CASE WHEN loan_default=1 THEN loan_amnt ELSE 0 END) AS defaulted_principal
FROM cohort GROUP BY fico_band HAVING COUNT(*)>0 ORDER BY fico_band;

-- name: by_emp_years
SELECT COALESCE(CAST(emp_years AS TEXT),'Unknown') AS segment, COUNT(*) AS n, SUM(loan_default) AS defaults,
       AVG(loan_default) AS default_rate, SUM(loan_amnt) AS exposure,
       SUM(CASE WHEN loan_default=1 THEN loan_amnt ELSE 0 END) AS defaulted_principal
FROM cohort GROUP BY emp_years HAVING COUNT(*)>0 ORDER BY emp_years;

-- name: by_dti_band
SELECT COALESCE(CAST(dti_band AS TEXT),'Unknown') AS segment, COUNT(*) AS n, SUM(loan_default) AS defaults,
       AVG(loan_default) AS default_rate, SUM(loan_amnt) AS exposure,
       SUM(CASE WHEN loan_default=1 THEN loan_amnt ELSE 0 END) AS defaulted_principal
FROM cohort GROUP BY dti_band HAVING COUNT(*)>0 ORDER BY dti_band;

-- name: by_term_months
SELECT COALESCE(CAST(term_months AS TEXT),'Unknown') AS segment, COUNT(*) AS n, SUM(loan_default) AS defaults,
       AVG(loan_default) AS default_rate, SUM(loan_amnt) AS exposure,
       SUM(CASE WHEN loan_default=1 THEN loan_amnt ELSE 0 END) AS defaulted_principal
FROM cohort GROUP BY term_months HAVING COUNT(*)>0 ORDER BY term_months;

-- name: by_util_band
SELECT COALESCE(CAST(util_band AS TEXT),'Unknown') AS segment, COUNT(*) AS n, SUM(loan_default) AS defaults,
       AVG(loan_default) AS default_rate, SUM(loan_amnt) AS exposure,
       SUM(CASE WHEN loan_default=1 THEN loan_amnt ELSE 0 END) AS defaulted_principal
FROM cohort GROUP BY util_band HAVING COUNT(*)>0 ORDER BY util_band;

-- name: by_amount_band
SELECT COALESCE(CAST(amount_band AS TEXT),'Unknown') AS segment, COUNT(*) AS n, SUM(loan_default) AS defaults,
       AVG(loan_default) AS default_rate, SUM(loan_amnt) AS exposure,
       SUM(CASE WHEN loan_default=1 THEN loan_amnt ELSE 0 END) AS defaulted_principal
FROM cohort GROUP BY amount_band HAVING COUNT(*)>0 ORDER BY amount_band;

-- name: by_home_ownership
SELECT COALESCE(CAST(home_ownership AS TEXT),'Unknown') AS segment, COUNT(*) AS n, SUM(loan_default) AS defaults,
       AVG(loan_default) AS default_rate, SUM(loan_amnt) AS exposure,
       SUM(CASE WHEN loan_default=1 THEN loan_amnt ELSE 0 END) AS defaulted_principal
FROM cohort GROUP BY home_ownership HAVING COUNT(*)>0 ORDER BY home_ownership;

-- name: monthly
WITH vintage AS (SELECT issue_d, COUNT(*) AS n, SUM(loan_default) AS defaults, SUM(loan_amnt) AS exposure
 FROM cohort GROUP BY issue_d)
SELECT *, 1.0*defaults/n AS default_rate, SUM(n) OVER(ORDER BY issue_d) AS cumulative_loans
FROM vintage ORDER BY issue_d;

-- name: yearly
SELECT substr(issue_d,1,4) AS year, COUNT(*) AS n, AVG(loan_default) AS default_rate,
SUM(loan_amnt) AS exposure FROM cohort GROUP BY year ORDER BY year;

-- name: exposure_by_grade
SELECT grade, COUNT(*) AS n, SUM(loan_amnt) AS exposure, SUM(loan_default*loan_amnt) AS defaulted_principal
FROM cohort GROUP BY grade ORDER BY grade;