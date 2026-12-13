Portfolio Segmentation Studio

A Streamlit application for automated credit-risk portfolio segmentation, pooled IV / ROC-AUC / Gini ranking, out-of-time baseline refits, manual boundary overrides, snapshot ODR monitoring, chi-square heterogeneity tests, consecutive-segment ODR ratio analysis, crossover detection, and multi-format reporting (Excel, PowerPoint, HTML, PNG plots, and Markdown findings).

1. Features

Multi-format ingestion: Upload CSV, TSV, TXT, Excel, SAS7BDAT, SAS XPORT, Parquet, Feather, Stata, SPSS, JSON, Pickle, and RDS datasets.

Pre-analysis input filtering: Optional population slicing before modeling via numeric range sliders, categorical multi-selects (with explicit missing-value toggles), or custom pandas.DataFrame.query() expressions.

Schema & scope controls: Select default indicator, default class, snapshot column, candidate variables, snapshots to include, maximum non-missing segments, and minimum pooled accounts per leaf.

Variable classification: Automatic detection of continuous, categorical, date, identifier, constant, and exclude columns, with manual overrides.

Pooled CART segmentation: Fits one unified CART decision tree per variable across all selected snapshots combined (recursive binary CART for continuous variables; ODR-ordered recursive grouping for categorical variables) and applies those unified boundaries across every snapshot.

Missing-value handling: Missing observations are retained in an additional Missing segment by default, and can be merged into any existing segment via the override controls.

Single-snapshot development refit & freeze: Fit CART splits exclusively on one chosen baseline snapshot and freeze those boundaries across all snapshots for strict out-of-time (OOT) validation.

Manual boundary overrides: Manually edit numeric cut-off thresholds or reassign categorical values to segments across all selected snapshots.

Discriminatory power & leaderboard: Additive-smoothed WoE / IV, exact binned ROC-AUC, and Gini ($2 \cdot \text{AUC} - 1$) rankings with standard credit-risk IV strength bands.

Rank-order & population monitoring: Snapshot-level IV, ROC-AUC, Gini, segment ODR trajectories, stacked account-share stability, ODR risk heatmaps, snapshot risk-rank matrices, Spearman rank correlations, and pairwise ODR crossover alerts.

Statistical validation: Overall pooled and snapshot-wise Pearson chi-square ($\chi^2$) heterogeneity tests (with 5% critical value and $-\log_{10}(p)$ plots), cross-snapshot ODR dispersion box plots, and consecutive-segment ODR separation ratios (Higher-ODR / Lower-ODR) with cutoff/category bands.

Multi-format exports:

Active-variable deep-dive Excel workbook (.xlsx, 15 worksheets).

Consolidated multi-variable portfolio Excel workbook (.xlsx).

16:9 Executive PowerPoint deck (.pptx) with KPI summary, automated governance findings, segment/mapping/ratio tables, and embedded high-resolution PNG charts.

Self-contained, print-ready interactive HTML report (.html).

Complete ZIP bundle (.zip) containing the .pptx deck, .html report, Markdown findings (.md), .xlsx workbook, and all 13 high-resolution PNG plots.

2. Run locally

Python 3.10 or 3.11 is recommended.

python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

streamlit run app.py


3. Deploy on Streamlit Community Cloud

Create a new GitHub repository.

Upload app.py, requirements.txt, README.md, .gitignore, and .streamlit/config.toml to the repository root.

Push / commit the files to GitHub.

Open https://share.streamlit.io/ and sign in with GitHub.

Select Create app.

Select your repository, branch, and main file path app.py.

Select Deploy. Streamlit Cloud installs the packages from requirements.txt.

Every future push to the selected GitHub branch triggers an app redeployment. If you update requirements.txt (for example, pinning kaleido==0.2.1 for static PNG export), open Manage app -> Reboot app to ensure the environment rebuilds cleanly.

4. Supported input formats

Format

Extensions

Reader / dependency

CSV

.csv

pandas

Delimited text

.tsv, .txt

pandas

Excel

.xlsx, .xls

openpyxl / xlrd

SAS data

.sas7bdat

pandas read_sas

SAS transport

.xpt

pandas read_sas

Parquet

.parquet

pyarrow

Feather

.feather

pyarrow

Stata

.dta

pandas read_stata

SPSS

.sav, .zsav, .por

pyreadstat

JSON

.json, .jsonl, .ndjson

pandas

Python Pickle

.pkl, .pickle

pandas

R data frame

.rds

pyreadr

Excel workbook sheet selection and text delimiter / encoding controls are included.

Export dependencies: openpyxl (Excel), python-pptx (PowerPoint deck), and kaleido==0.2.1 (headless PNG rendering for PowerPoint and ZIP exports; pinned to 0.2.1 so no external Chrome/Chromium binary is required). If kaleido is unavailable, the ZIP export automatically falls back to saving individual interactive .html plots.

5. Expected data structure

Each row should represent one account or observation at one snapshot.

Required:

One binary default indicator with exactly two observed non-null classes.

One snapshot / time column (date strings >95% parseable are automatically normalized to YYYY-MM-DD).

At least one candidate segmentation variable.

Choose which default-indicator value represents default in the app.

6. Selected-variable diagnostics & analytical views

After running pooled segmentation, choose one variable in Active variable for deep-dive and navigate across four views in the left sidebar:

Leaderboard & Rank Consistency: Pooled IV, ROC-AUC, and Gini leaderboard across all variables; snapshot-by-snapshot IV, ROC-AUC, and Gini trends for the active variable; pooled segment totals, snapshot risk-rank matrix, adjacent-snapshot Spearman rank correlation, and ODR trajectory.

Segment Explorer & Overrides: Pooled segment bar chart (ODR, account count, or population share), unified cut-off/category mapping, snapshot-level numeric intervals, Single-Snapshot Development Refit & Freeze, and Custom Manual Overrides (including missing-value merge options).

Monitoring & Crossovers: IV, ROC-AUC, Gini, and segment ODR time series, stacked population account-share stability chart, color-graded ODR risk matrix and heatmap, and pairwise rank-order crossover alerts.

Statistical Validation:

Overall pooled and snapshot-wise Pearson chi-square tests of equal default rates across segments (with 5% critical value and $-\log_{10}(p)$ charts).

One combined ODR box plot per segment showing all snapshot ODR points.

Consecutive-segment ODR ratio tracking (Higher-ODR / Lower-ODR) with cutoff/category bands, stability summary (mean, min, max, std dev, CV, snapshots > 1.00x), and pair-by-pair snapshot tables.

Dual-axis IV and Gini validation over time.

All overrides or single-snapshot refits applied in View 2 automatically propagate downstream to Views 3 and 4 as well as all Excel, PowerPoint, HTML, and ZIP exports.

7. Important methodological notes

Pooled CART splitting: Continuous variables use best-first recursive binary CART splits (depth-1 Gini trees) fitted once across all selected snapshots combined until the requested number of non-missing segments is reached or no valid split remains above min_leaf. Categorical variables are ordered by pooled ODR and grouped using the same recursive CART engine.

Unified vs. out-of-time (OOT) boundaries: Because the default mode fits unified cut-offs across all selected snapshots, segment labels (S1, S2, ...) represent identical cut-offs or category bands across time. For strict out-of-time validation without look-ahead, use Single-Snapshot Development Refit & Freeze in View 2 to fit cut-offs solely on a development snapshot and apply them fixed to later snapshots.

Missing values: The requested segment count applies to non-missing observations. Missing values form an additional Missing segment unless explicitly merged into another segment via the override controls.

WoE / IV & Binned AUC / Gini: IV uses additive Laplace smoothing (0.5 per bin) to avoid zero-division instability. Binned ROC-AUC and Gini ($2 \cdot \text{AUC} - 1$) score each segment by its ODR, pooling tied ODRs for exact midpoint trapezoidal credit.

Chi-square heterogeneity: Tests use a 2-column Good / Default contingency table across segments at $\alpha = 0.05$. P-values should be interpreted alongside expected cell counts; sparse cells ($\text{expected} < 5$) are flagged automatically and may warrant exact or Monte Carlo methods.

ODR box plots & consecutive ratios: The ODR box plot is descriptive (built from snapshot-level ODR observations per segment). Consecutive-segment ODR ratios are oriented as Higher-ODR / Lower-ODR based on mean ODR, so values below 1.00x highlight snapshot-level rank inversions.

Governance disclaimer: This is an exploratory segmentation and monitoring workbench, not a validated regulatory model. Production use requires independent validation, stability testing, minimum default/good count checks, governance, and formal model risk review.

8. Security and data handling

Do not upload untrusted .pkl / .pickle files: Python pickle deserialization can execute malicious code.

Do not commit portfolio datasets, customer information, credentials, or secrets to a public GitHub repository.

Streamlit Community Cloud deployment should use appropriately governed access and data handling for confidential credit-risk data.

Large files may exceed Streamlit's configured upload or memory limits. Consider private infrastructure and database / Parquet-backed processing for large portfolios.
