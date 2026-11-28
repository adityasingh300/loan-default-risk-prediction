CREATE UNIQUE INDEX IF NOT EXISTS unique_loan ON loans(id);
CREATE INDEX IF NOT EXISTS loan_vintage ON loans(issue_d,loan_default);
CREATE INDEX IF NOT EXISTS loan_grade ON loans(grade);