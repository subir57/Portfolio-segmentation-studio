# Portfolio Segmentation Studio

A Streamlit application for automated credit-risk portfolio segmentation, IV ranking, snapshot ODR monitoring, chi-square homogeneity tests, ODR box plots, crossover detection and Excel export.

## 1. Features

- Upload CSV, TSV, TXT, Excel, SAS7BDAT, SAS XPORT, Parquet, Feather, Stata, SPSS, JSON, Pickle and RDS datasets.
- Select default indicator and snapshot columns.
- Choose the default class and number of non-missing segments.
- Automatically classify candidate variables, with manual overrides.
- Recursive binary CART segmentation for continuous variables.
- Tree-based grouping for categorical variables.
- Independent segmentation for each snapshot.
- Missing observations retained in an additional `Missing` segment.
- IV / WOE calculations with additive smoothing.
- Variable ranking by average, minimum and maximum IV.
- Segment-level ODR and population monitoring.
- Pairwise ODR crossover detection.
- Overall pooled and snapshot-wise Pearson chi-square tests.
- One ODR box plot per segment, using snapshot ODR observations.
- Excel workbook export.

## 2. Run locally

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

streamlit run app.py
```

## 3. Deploy on Streamlit Community Cloud

1. Create a new GitHub repository.
2. Upload `app.py`, `requirements.txt`, `README.md`, `.gitignore`, and `.streamlit/config.toml` to the repository root.
3. Push / commit the files to GitHub.
4. Open https://share.streamlit.io/ and sign in with GitHub.
5. Select **Create app**.
6. Select your repository, branch, and main file path `app.py`.
7. Select **Deploy**. Streamlit Cloud installs the packages from `requirements.txt`.

Every future push to the selected GitHub branch will trigger an app redeployment.

## 4. Supported input formats

| Format | Extensions | Reader / dependency |
|---|---|---|
| CSV | `.csv` | pandas |
| Delimited text | `.tsv`, `.txt` | pandas |
| Excel | `.xlsx`, `.xls` | openpyxl / xlrd |
| SAS data | `.sas7bdat` | pandas `read_sas` |
| SAS transport | `.xpt` | pandas `read_sas` |
| Parquet | `.parquet` | pyarrow |
| Feather | `.feather` | pyarrow |
| Stata | `.dta` | pandas `read_stata` |
| SPSS | `.sav`, `.zsav`, `.por` | pyreadstat |
| JSON | `.json`, `.jsonl`, `.ndjson` | pandas |
| Python Pickle | `.pkl`, `.pickle` | pandas |
| R data frame | `.rds` | pyreadr |

Excel workbook sheet selection and text delimiter / encoding controls are included.

## 5. Expected data structure

Each row should represent one account or observation at one snapshot.

Required:
- One binary default indicator with exactly two observed non-null classes.
- One snapshot / time column.
- At least one candidate segmentation variable.

Choose which default-indicator value represents default in the app.

## 6. Important methodological notes

1. Continuous variables use recursive binary CART splits. Each split is selected using a depth-1 decision tree; recursive splitting continues until the requested number of non-missing segments is reached or no valid split remains.
2. Categorical variables are ordered by category-level observed default rate within each snapshot, then grouped recursively using depth-1 CART.
3. Segmentation is independently re-estimated within each snapshot. Therefore `S1`, `S2`, etc. are ordinal labels and may not represent the same accounts or identical cut-offs over time.
4. The requested segment count applies to non-missing observations. The `Missing` group is an additional segment.
5. Chi-square tests use a 2-column Good / Default contingency table across segments. P-values should be interpreted with expected cell counts in mind. Sparse cells may require exact or Monte Carlo methods.
6. The ODR box plot is descriptive: one box per segment, built from that segment's snapshot-level ODR observations. It is not a formal inferential test of heterogeneity.
7. The overall pooled chi-square result is descriptive when segment cut-offs are re-estimated independently by snapshot. For strict longitudinal comparison, fit cut-offs on a reference snapshot and apply fixed cut-offs to later snapshots.
8. This is an exploratory segmentation tool, not a validated regulatory model. Production use requires independent validation, stability analysis, minimum default / good counts, governance, and review.

## 7. Security and data handling

- Do not upload untrusted `.pkl` / `.pickle` files: Python pickle deserialization can execute malicious code.
- Do not commit portfolio datasets, customer information, credentials, or secrets to a public GitHub repository.
- Streamlit Community Cloud deployment should use appropriately governed access and data handling for confidential credit-risk data.
- Large files may exceed Streamlit's configured upload or memory limits. Consider private infrastructure and database / Parquet-backed processing for large portfolios.


### Selected-variable diagnostics
After running segmentation, choose one variable in **Select variable for snapshot IV and statistical diagnostics**.
The snapshot IV trend and table show only that variable. The Statistical Validation tab uses the same selection and includes:
- Overall pooled Pearson chi-square test of equal default rates across segments.
- Snapshot-wise Pearson chi-square tests.
- One combined box plot with a separate box for each segment, using that segment's snapshot-level ODR observations and showing all snapshot points.

Because segmentation is independently refitted in each snapshot, segment labels (S1, S2, ...) are ordinal and may not represent stable cohorts or identical cut-offs over time. Interpret pooled chi-square and cross-snapshot box plots descriptively. For strict longitudinal inference, fit cut-offs on a reference snapshot and apply the fixed cut-offs to all snapshots.
