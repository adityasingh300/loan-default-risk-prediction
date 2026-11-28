# Verification record

The delivered fast-mode build completed from the project directory using the two original CSVs. The final command returned exit code 0. The full-data import path was tested on a small controlled fixture. Full-data training was not executed on the original CSVs.

## Automated checks

The final pytest run passed 25 tests with zero failures. The machine-readable results are in test_results.xml. The suite covers source formats, SQLite integrity, sample-to-cohort and principal reconciliation, chronological splits, leakage checks, missing values, real model persistence, scoring boundaries, batch scoring, all dashboard pages, filters and generated artifacts.

## Browser checks

The local dashboard served a healthy response. An individual profile produced a risk estimate. A two-row CSV upload produced a downloadable result whose probabilities matched local inference within 1e-12 for both rows. A CSV missing required columns showed a validation error. The reports page offered its PowerPoint download. The standalone HTML report rendered 21 sections and all 10 embedded figures without horizontal overflow at a 1500-pixel viewport.

## Files inspected

All 35 high-resolution figure PNGs passed image integrity checks. Seven notebooks contain executed code cells. The widescreen PowerPoint contains 20 slides, including four editable charts, nine editable tables and a real screenshot of the dashboard. Its ZIP package passed integrity checks. The model directory holds five fitted candidate pipelines and a separate copy of the selected pipeline for inference.