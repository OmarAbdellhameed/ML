# AIS301 Milestone 1 — Quality Checklist

**Paper files:** `report.pdf` and editable `report.docx`  
**Main-paper length:** 4 pages (IEEE A4, two-column); appendices: 3 pages.  
**Evidence reviewed:** official Milestone 1 guidelines, supplied IEEE Word template, EDA notebook, preprocessing notebook, raw CSV, cleaned XLSX, and final data card.

| Official requirement | Paper location / evidence | Status | Notes / remaining action |
|---|---|---|---|
| IEEE conference structure, title/authors, two columns, A4 | Whole paper | Fully satisfied | Built from the supplied A4 IEEE Word template; four authors and student IDs included in supplied order. |
| 4–6-page main paper, appendices excluded | Main body and references, pp. 1–4 | Fully satisfied | Appendices begin on p. 5. |
| Abstract and keywords | Abstract / Index Terms | Fully satisfied | Summarizes scope, data, EDA, findings, and future modeling implications. |
| Introduction, motivation, scope, contributions | Section I | Fully satisfied | Distinguishes Milestone 1 from future modeling. |
| Data card (maximum one page) | Appendix A | Partially satisfied | Concise data card included. Exact per-match provenance, acquisition dates, and provider-specific field coverage are not supplied. |
| Source, collection method, date range, size, features, formats | Section II; Appendix A | Partially satisfied | Team-reported sources and 2000/01–2025/26 coverage documented; collection lineage is incomplete. |
| Label meanings, label assignment protocol, annotation agreement | Section II; Appendix A | Partially satisfied | H/D/A are source-recorded outcomes and match goals with zero disagreements; exact provider attribution is incomplete. Manual inter-annotator agreement is not applicable. |
| Known limitations and ethics statement | Sections II, IV, VIII; Appendix A | Partially satisfied | Privacy and data limitations are discussed. Provider-specific reuse permissions are not documented. |
| Licensing / permission to use external sources | Section II; Appendix A | Missing / unresolved | The data card says sources were free/public but does not provide licence records. Confirm the exact StatsBomb source; the course guideline prohibits GitHub datasets if the data were taken from GitHub. |
| Raw and cleaned sample counts | Sections II–IV | Fully satisfied | Raw 9,881×223; cleaned 9,880×45; one row without team IDs removed. |
| Class counts, percentages, imbalance ratio | Sections III and V-B | Fully satisfied | H=4,512 (45.67%), D=2,451 (24.81%), A=2,917 (29.52%); ratio 1.84:1. |
| Minimum sample-size rules, per-class floor, samples-per-feature | Section III | Fully satisfied | Overall and feature-count rules pass. Proposed chronological test block has 676 H, 366 D, 478 A. |
| Learning curve and interpretation | Section III, Fig. 1 | Fully satisfied | Five-fold shuffled stratified CV; explicitly identified as exploratory, not time-ordered validation. |
| Frozen train/validation/test split files | Section VII-A | Partially satisfied | A season-ordered 18/4/4 plan and exact proposed class counts are documented, but split index files are absent from the archive and not yet frozen. |
| Dataset shape, data types, memory, sample records | Section V-A; Appendix A | Fully satisfied | Five sample records and dataset shape/type/memory details included. |
| Summary statistics: mean, median, std, min, max, unique values | Appendix C | Fully satisfied | Tables C1 and C2 cover every numeric field, including the binary flag. |
| Missing values, counts/percentages, pattern | Sections II, IV; Appendix A and Fig. 5 | Partially satisfied | Raw aggregate missingness and highest-missing columns are reported; cleaned file has zero missing cells. The report does not reproduce the complete per-column raw missingness listing. |
| Exact and near-duplicate checks | Section IV; Appendix B | Fully satisfied | Zero exact duplicates and zero duplicate fixtures; image near-duplicates are not applicable. |
| IQR / z-score outliers and interpretation | Section IV; Appendix B; Appendix figures | Partially satisfied | Detection and interpretation are summarized; the full per-feature IQR/z-score count table is present in the notebook, not reproduced in the paper. |
| Inconsistencies and cleaning log | Section IV; Appendix B | Fully satisfied | Actual completed preprocessing is distinguished from proposed Milestone 2 corrections. |
| Univariate numerical distributions and skewness | Section V-C; Appendix figures | Fully satisfied | All 19 pre-match and 18 in-match numeric fields are represented in the notebook and supplementary figures; 11/37 have |skewness|>1. |
| Categorical frequencies | Section V-C; Appendix figures | Partially satisfied | All team categories and the 25 most frequent referee categories are plotted; all 85 referee categories are not individually plotted in the paper. |
| Bivariate feature-target analysis | Section V-D; Appendix figures | Fully satisfied | Numeric features and selected categorical relationships are examined; post-match associations are explicitly treated as leakage evidence. |
| Correlation heatmap and VIF | Section V-E; Appendix figures | Fully satisfied | High correlation and VIF>10 features are identified and the reduced feature set is documented. |
| Pair plot, PCA, t-SNE / UMAP | Section V-E; Appendix figures | Fully satisfied | Pair plot, PCA and t-SNE are included; UMAP is not required when t-SNE is used. |
| Leakage features and split groups | Section V-F; Section VII-A | Fully satisfied | In-match variables are excluded; whole-season chronological splitting is proposed. Odds timing and rolling-feature construction remain verification dependencies. |
| Five to eight numbered EDA insights with decisions | Section VI | Fully satisfied | Seven numbered findings each include evidence, interpretation and a Milestone 2 decision. |
| Dummy and simple ML baselines on validation set | Sections III and VII-B | Partially satisfied | The notebook has a shuffled-CV logistic learning curve and a theoretical majority-class macro-F1; no dummy or logistic result on the proposed chronological validation block is present. |
| Primary/secondary metrics and rationale | Section VII-C | Fully satisfied | Macro-F1 primary; per-class recall/precision, balanced accuracy, confusion matrix and optional multiclass ROC-AUC secondary. |
| Five candidate models with EDA rationale | Section VII-B | Fully satisfied | Five future candidates are explicitly proposed; none is claimed as already trained or compared. |
| Preprocessing plan; fit transforms on training only | Section VII-D | Fully satisfied | Pipeline, encoding, scaling, imputation, feature engineering and leakage controls are described. |
| EDA notebook runs end-to-end and saved outputs | Project archive | Partially satisfied / not verified | Outputs are saved, but notebook paths appear inconsistent with archive layout: `eda.ipynb` reads `cleaned_matches.xlsx` from its working directory while the file is nested under `MACHINE DATA/MACHINE DATA/`. The preprocessing notebook names `raw_matches_xlsx.csv`, whereas the supplied file is `raw_matches.xlsx.csv`. No execution test was performed. |
| `requirements.txt`, fixed random seed, split index files | Project archive | Partially satisfied | Notebook uses a fixed random state (42), but no `requirements.txt` or split-index files were supplied. |

## Essential confirmations before treating the paper as final

1. Confirm whether the reported bookmaker odds are opening odds, closing odds, or a mixture, and what prediction timestamp is intended.
2. Confirm whether StatsBomb data were actually used and, if so, whether they came from a GitHub-hosted dataset or another permitted source.
3. Provide provider licence/permission evidence or confirm that the team has checked each provider's terms of use.
4. Confirm the exact affiliation wording for all four authors (currently shown as Computer Science / Artificial Intelligence, Nile University, Giza, Egypt).
5. Confirm that the proposed 18/4/4 season split is the intended frozen split. The current archive contains no saved split index files.
