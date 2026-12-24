# KickOffProb — Complete Project & Team Guide

**Nile University · AIS301 Machine Learning · Fall 2026**  
**Project:** English Premier League Match Outcome Prediction and Season Simulation  
**Status:** Phase 2 preliminary submission completed; final integration pending  
**Documentation snapshot:** 21 December 2026, based on preliminary commit `0917046`

> **Start here if you are joining the project, implementing your assigned models, preparing for the discussion, or updating the final paper.** This is the detailed team reference. [README.md](README.md) is the shorter repository overview. [paper.pdf](paper.pdf) is the submitted preliminary Phase 2 paper. This guide distinguishes verified preliminary work from plans; it does not claim that the final benchmark or season simulation is complete.

## Table of contents

1. [Project overview](#1-project-overview)
2. [System architecture](#2-system-architecture)
3. [Team work and ownership](#3-team-work-and-ownership)
4. [Dataset and Phase 1 findings](#4-dataset-and-phase-1-findings)
5. [Complete feature dictionary](#5-complete-feature-dictionary)
6. [Data preparation and leakage prevention](#6-data-preparation-and-leakage-prevention)
7. [Frozen splits and cross-validation](#7-frozen-splits-and-cross-validation)
8. [Engine 1: match outcome models](#8-engine-1-match-outcome-models)
9. [Metrics and fair comparison](#9-metrics-and-fair-comparison)
10. [Engine 2: Poisson goals and season simulation](#10-engine-2-poisson-goals-and-season-simulation)
11. [Repository and shared-code reference](#11-repository-and-shared-code-reference)
12. [Setup and reproduction](#12-setup-and-reproduction)
13. [Implement your assigned classifier](#13-implement-your-assigned-classifier)
14. [Output contract and benchmarking](#14-output-contract-and-benchmarking)
15. [Actual preliminary results](#15-actual-preliminary-results)
16. [Final integration and evaluation](#16-final-integration-and-evaluation)
17. [GitHub collaboration](#17-github-collaboration)
18. [Submission requirements and checklist](#18-submission-requirements-and-checklist)
19. [Discussion preparation and FAQ](#19-discussion-preparation-and-faq)
20. [Limitations and source documents](#20-limitations-and-source-documents)

---

## 1. Project overview

KickOffProb is an academic **supervised machine learning** project. Its goal is to learn from past English Premier League (EPL) fixtures and make predictions using information that would have been available before each match.

The intended system answers three questions:

- **Match outcome:** Will the home team win (H), will the match be a draw (D), or will the away team win (A)?
- **Scoreline:** How many goals might the home and away teams score?
- **Season:** Given an entire fixture list, what standings, points, goals for (GF), goals against (GA), goal difference (GD) and champion probabilities could result?

### Scope

| In scope | Out of scope |
|---|---|
| Historical EPL fixtures, pre-match numerical features, and chronological evaluation | Using current-match statistics or future results as inputs |
| Five candidate classifiers plus two baselines | Random Forest, Extra Trees, neural networks, promoted-team indicator |
| Two Poisson goal-count regressions and a standings simulator | Dixon–Coles adjustment or advanced external feature collection |
| Reproducible experiments, uncertainty and limitations | Guaranteed accurate predictions or betting advice |

Our model choices have been kept relatively simple so each person can explain the mathematics and implementation in the viva. The primary objective is a fair, reproducible benchmark, not artificially high accuracy.

## 2. System architecture

```mermaid
flowchart TD
    A[Historical EPL matches] --> B[Pre-match feature preparation]
    B --> C[Frozen time-ordered splits]
    C --> D[Training-only preprocessing and 5-fold CV]
    D --> E[Engine 1: outcome classification]
    D --> F[Engine 2: home and away Poisson models]
    E --> G[H / D / A predictions]
    F --> H[Goal-rate predictions and scoreline distribution]
    H --> I[Chronological season simulation]
    I --> J[Points, GF, GA, GD, league positions]
    E --> K[Classification benchmark and validation analysis]
    F --> L[Goal-count and probability evaluation]
```

| Engine | Task | Input | Output | Current status |
|---|---|---|---|---|
| Engine 1 | Multiclass classification | 46 pre-match features | H, D or A | 2 baselines + 1 candidate complete |
| Engine 2 | Count regression | Same pre-match schema, with a feasible forecasting policy | Expected home goals and expected away goals | Pending |
| Simulator | Applying football rules to simulated scores | Fixtures, goal rates and team state | League standings and uncertainty | Pending |

**Why two engines?** A classification label such as H does not distinguish a 1–0 win from a 5–0 win. Goals, goal difference, and season rankings require coherent scorelines. The classification benchmark and goal engine are complementary. For season simulation, derive the simulated match outcome from the sampled score; do not independently assign an outcome that contradicts it.

The simulator itself is not an additional ML algorithm: it consumes predictions and updates league records.

## 3. Team work and ownership

The four-person team can work in parallel because we already have a shared dataset schema, training pipeline, evaluation metrics, and experiment output format. The following is the agreed work split by task group; confirm individual ownership in the team chat rather than inferring it from this table.

| Workstream | Responsibility | Status at snapshot |
|---|---|---|
| Omar / shared framework | Project structure, configuration, data loader, preprocessing, evaluation, training, dummy and logistic baselines, ordinal linear candidate, preliminary benchmark, README, preliminary paper and submission | Complete for preliminary delivery |
| Tree-based workstream | Decision Tree and Gradient Boosting | Pending integration |
| Distance/kernel workstream | KNN and SVM | Pending integration |
| Goal/simulation workstream | Home and away Poisson regression, goal evaluation, match score sampling and full-season standings | Pending integration |
| Whole team / final integration | Common tuning budget, complete benchmark, significance, ablations, interpretation, final test, paper and discussion | Pending |

**Every teammate must:**

1. Work from the same committed base and use a separate Git branch.
2. Use the same dataset, `FEATURE_COLUMNS`, train/validation partitions and CV folds.
3. Use the shared training framework for classifiers, with seed 42 where applicable.
4. Explain their model, hyperparameter choices and connection to the EDA.
5. Save raw fold-level results, tuning logs, validation predictions (including ROW_ID), metrics and trained pipelines.
6. Never tune, select or debug models on test-set outcomes.
7. Submit their work for review before it is integrated into the main notebooks.
8. Understand every model, figure, result and decision in the final paper, not only their assignment.

The classification workstreams can develop independently. Season simulation depends on a working goal engine. The final benchmark depends on all classifiers. Do not change shared modules or the frozen splits without coordinating first.

## 4. Dataset and Phase 1 findings

### 4.1 Dataset versions

| File | Role |
|---|---|
| [data/raw_matches.xlsx.csv](data/raw_matches.xlsx.csv) | Original historical match table (raw CSV; 9,881 rows and 223 columns per data card) |
| [data/cleaned_matches.xlsx](data/cleaned_matches.xlsx) | Phase 1 cleaned table (9,880 rows and 45 columns per data card) |
| [data/prepared/phase2_prepared_data.xlsx](data/prepared/phase2_prepared_data.xlsx) | **Canonical modeling source**, sheet `Prepared_Data`; 9,880 × 55; missing numeric features may remain |
| [data/prepared/Phase2_Final_Complete_Dataset.xlsx](data/prepared/Phase2_Final_Complete_Dataset.xlsx) | Fully filled convenience copy; **do not train models from this workbook** |
| [data/splitted/](data/splitted/) | Original Phase 1 train/validation/test Excel files |
| [data/split_indices/](data/split_indices/) | Frozen ROW_ID lists for the three partitions and five CV folds |

The complete workbook was filled for convenience. Using medians from the entire dataset before splitting can expose future information, even when every cell looks clean. The actual loader uses the canonical prepared workbook and learns missing-value statistics inside the pipeline.

### 4.2 Scope and schema

- Seasons: **2000/01–2025/26** (26 seasons, 380 fixtures per season).
- Unit of observation: one EPL fixture.
- Total usable matches: **9,880**.
- Modeling columns: **55 = 46 numerical predictors + 6 metadata fields + 3 targets**.
- Metadata: `ROW_ID`, `DATE`, `SEASON`, `SPLIT`, `H_TEAM`, `A_TEAM`.
- Target columns:

| Column | Meaning | Engine |
|---|---|---|
| `FT_RESULT` | A (away win), D (draw), H (home win) | Classification |
| `F_TIME_H_GOAL` | Observed full-time home goals | Poisson home model |
| `F_TIME_A_GOAL` | Observed full-time away goals | Poisson away model |

The outcome label is derived from the recorded final score, not manual annotation: H if home goals exceed away goals, D if equal, and A otherwise. Targets and metadata are excluded from X.

### 4.3 Data provenance

The [Phase 1 data card](EPL_Data_Card_Final.pdf) lists team-reported sources: Football-Data.co.uk, DataHub.io, StrikerAPI, StatsBomb and Understat. The README identifies Football-Data.co.uk as a main source, but the complete per-field and per-match provenance and licensing are not verified. The course disallows Kaggle and GitHub-sourced datasets. Before the final submission, document the actual acquisition route for each source (including any StatsBomb material), confirm that it complies with course rules, and obtain or record appropriate reuse permissions. Public accessibility does not automatically permit redistribution. Do not claim that source validation is finished; keep the repository private unless permission is established.

### 4.4 EDA findings and design consequences

| Phase 1 finding | Consequence for Phase 2 |
|---|---|
| Home wins are more frequent than draws or away wins | Use a majority baseline and macro F1, not accuracy alone |
| Classes overlap in historical feature space | Compare flexible nonlinear and simple linear methods; no assumption of perfectly separable classes |
| Historical event coverage varies and form is missing early in seasons | Retain missingness flags, use train-only median imputation, audit feature coverage |
| Strong correlations exist between related statistics | Regularize where relevant, scale distance-based/linear models and analyze grouped feature effects |
| Some shot-accuracy and rest-day values were inconsistent | Recompute historical values and enforce valid ranges; verify in preparation artifacts |
| Bookmaker opening/closing odds have timing ambiguity | Exclude all odds from the 46 selected model features |
| Football performance evolves by season | Use time-ordered whole-season splits instead of random shuffling |

Class distribution (Phase 1 data card):

| Partition | Away (A) | Draw (D) | Home (H) | Total |
|---|---:|---:|---:|---:|
| All matches | 2,917 | 2,451 | 4,512 | 9,880 |
| Training | 1,913 | 1,751 | 3,176 | 6,840 |
| Validation | 526 | 334 | 660 | 1,520 |

Training counts come from the saved modeling notebook; validation support comes from the experiment CSVs. This is moderate imbalance (home wins are roughly 46% overall), and draws are the least frequent class.

## 5. Complete feature dictionary

The authoritative ordered list is [`src/config.py`](src/config.py) → `FEATURE_COLUMNS`. Do not add, drop, reorder or rename columns independently. The exact schema is **17 home + 17 away + one history flag + 11 differences = 46 features**.

### 5.1 Home and away team inputs (34)

Each row below describes two separate features, one for each team.

| Home feature | Away feature | Football meaning (before current fixture) |
|---|---|---|
| `H_ELO` | `A_ELO` | Historical team-strength rating, updated from prior results |
| `H_REST_DAYS` | `A_REST_DAYS` | Days since prior played match |
| `H_PRIOR_PTS` | `A_PRIOR_PTS` | Season points earned up to, but excluding, the current match |
| `H_PPG` | `A_PPG` | Points per game from prior season-to-date matches |
| `H_NO_FORM` | `A_NO_FORM` | Team-specific unavailable-form indicator |
| `H_FORM_POINTS` | `A_FORM_POINTS` | Recent form in points |
| `H_WIN_RATE_L5` | `A_WIN_RATE_L5` | Win proportion in recent five-match history |
| `H_VENUE_PPG` | `A_VENUE_PPG` | Historical points per game in relevant home/away venue |
| `H_LAST_SEASON_PPG` | `A_LAST_SEASON_PPG` | Previous-season points per game where available |
| `H_LAST_SEASON_GD_PG` | `A_LAST_SEASON_GD_PG` | Previous-season goal difference per game |
| `H_H2H_PPG` | `A_H2H_PPG` | Historical head-to-head points per game against this opponent |
| `HOME_AVG_L5M_GF` | `AWAY_AVG_L5M_GF` | Average goals scored over recent matches |
| `HOME_AVG_L5M_GA` | `AWAY_AVG_L5M_GA` | Average goals conceded over recent matches |
| `HOME_AVG_L5M_PTS` | `AWAY_AVG_L5M_PTS` | Average points over recent matches |
| `HOME_AVG_L5M_SHOTS` | `AWAY_AVG_L5M_SHOTS` | Average shots taken in recent matches |
| `HOME_AVG_L5M_SOT` | `AWAY_AVG_L5M_SOT` | Average shots on target in recent matches |
| `HOME_AVG_L5M_SHOTACC` | `AWAY_AVG_L5M_SHOTACC` | Historical shot-accuracy statistic, valid range 0–1 |

### 5.2 History-availability feature (1)

| Feature | Meaning |
|---|---|
| `NO_FORM_HISTORY` | Match-level flag for unavailable historical form |

### 5.3 Home-minus-away difference features (11)

| Feature | Difference |
|---|---|
| `ELO_DIFF` | Home Elo − away Elo |
| `PPG_DIFF` | Home PPG − away PPG |
| `FORM_POINTS_DIFF` | Home form points − away form points |
| `PRIOR_PTS_DIFF` | Home prior points − away prior points |
| `REST_DAYS_DIFF` | Home rest days − away rest days |
| `L5_GF_DIFF` | Home recent goals for − away recent goals for |
| `L5_GA_DIFF` | Home recent goals against − away recent goals against |
| `L5_PTS_DIFF` | Home recent points average − away recent points average |
| `L5_SHOTS_DIFF` | Home recent shots − away recent shots |
| `L5_SOT_DIFF` | Home recent shots on target − away recent shots on target |
| `L5_SHOTACC_DIFF` | Home recent shot accuracy − away recent shot accuracy |

**Example:** a home rating of 1,600 and an away rating of 1,450 would give an Elo difference of +150. A positive goal-against difference is not necessarily an advantage: it may indicate that the home team conceded more.

These are semantic descriptions based on the configured columns and design. Exact preparation conventions (Elo initialization, K-factor, home advantage, history windows, previous-season/early-season behavior and aggregation method) must be matched to the original feature-preparation workbook/notebook before claiming exact formulas or reproducing the data. The preliminary modeling code verifies the schema but does not independently verify every feature-generation formula. We do not need external Elo data to calculate a historical Elo rating in principle; we must ensure the implementation only uses earlier results.

## 6. Data preparation and leakage prevention

**Data leakage** occurs when training or prediction uses information that would not have been available at prediction time. It can make scores look deceptively good.

### 6.1 Pre-kick-off feature generation

Intended rules:

1. Sort fixtures by date (and stable ROW_ID).
2. Compute each team's historical features **before** processing the current fixture.
3. Use only results and statistics from previously completed matches; when kick-off timestamps are unavailable, avoid using unknown ordering of matches played on the same date.
4. Reset season-to-date points and matches appropriately at the season boundary; use previous-season history only from earlier seasons.
5. Recompute rest-day gaps from the date of each team's last match. Preserve genuine long gaps.
6. Clip shot accuracy to [0, 1] and preserve unknown values for imputation where appropriate.
7. Retain historical-availability indicators.
8. Exclude current goals, shots, cards, full-time/half-time results, referee fields, bookmaker odds and other non-selected inputs from X.
9. Preserve the frozen Phase 1 fixture membership.

A full causal audit of the feature-generation history is still required. The Phase 1 report documented global imputation and inconsistencies; the prepared data are intended to address them. Do not say that every historical value has been independently revalidated merely because the modeling notebook ran.

### 6.2 Leakage-safe model preprocessing

In [src/preprocessing.py](src/preprocessing.py):

```text
X (46 ordered numeric columns)
    -> SimpleImputer(strategy="median", keep_empty_features=True)
    -> StandardScaler() [only models needing it]
    -> estimator
```

| Preprocessing | Why |
|---|---|
| Median imputer | Robust to extremes; fills unknown numeric inputs |
| StandardScaler | Centers/scales features so distance and regularization are not dominated by large numerical units |
| No categorical encoding | All selected inputs are numeric; team names remain metadata |
| No SMOTE or other augmentation | Not required for the current plan; no synthetic football matches are introduced |

Scaled model IDs: `logistic_regression`, `ordinal_linear`, `knn`, `svm`, `poisson`.  
Unscaled model IDs: `dummy`, `decision_tree`, `gradient_boosting`.

For every fold, fit the entire pipeline **only on fold training rows**; use the already fitted pipeline to transform and predict on fold validation rows. The same rule applies to the outer validation and test sets. Do not run `fit_transform(X_all)`, global scaling, global imputation, or feature selection informed by future labels.

**Important distinction:** retrospective match-by-match predictions may use the actual results of *already played* fixtures. A genuine pre-season simulation cannot use actual results, shot statistics or points from matches that are still in its simulated future. See Section 10.

## 7. Frozen splits and cross-validation

### 7.1 Outer split (whole seasons)

| Partition | Seasons | Matches | Share | Purpose |
|---|---|---:|---:|---|
| Train | 2000/01–2017/18 | 6,840 | 69.2% | Fit pipelines and conduct internal tuning/CV |
| Validation | 2018/19–2021/22 | 1,520 | 15.4% | Compare model families and select final approach |
| Test | 2022/23–2025/26 | 1,520 | 15.4% | One-time final evaluation; reserved |

We approximate 70/15/15 without dividing seasons, changing fixture membership, or shuffling history. The [data loader](src/data_loader.py) checks chronological separation and can verify that fixtures and labels match the original Phase 1 split files. `data/split_indices/` records ROW_ID membership for reproducibility.

**Do not use random train_test_split or shuffled StratifiedKFold.** Stratification is normally helpful for class imbalance, but maintaining temporal order is more important for this forecasting problem. The same team appears in many seasons; a model is supposed to learn from a team's earlier matches, not its later matches.

### 7.2 Five expanding-window CV folds (inside training only)

| Fold | Train seasons | Fold validation seasons | Train rows | Fold val rows |
|---|---|---|---:|---:|
| 1 | 2000/01–2007/08 | 2008/09–2009/10 | 3,040 | 760 |
| 2 | 2000/01–2009/10 | 2010/11–2011/12 | 3,800 | 760 |
| 3 | 2000/01–2011/12 | 2012/13–2013/14 | 4,560 | 760 |
| 4 | 2000/01–2013/14 | 2014/15–2015/16 | 5,320 | 760 |
| 5 | 2000/01–2015/16 | 2016/17–2017/18 | 6,080 | 760 |

See [actual fold summary](results/cv_fold_summary.csv) and [fold index CSVs](data/split_indices/cv/).

```text
Fold 1: [ train 8 seasons ][ validate 2 seasons ]
Fold 2: [       train 10 seasons       ][ validate 2 seasons ]
Fold 3: [          train 12 seasons          ][ validate 2 seasons ]
Fold 4: [             train 14 seasons             ][ validate 2 seasons ]
Fold 5: [                train 16 seasons                ][ validate 2 seasons ]

Then: fit selected configuration on all 18 training seasons
      -> score four separate validation seasons
      -> select final model using validation
      -> evaluate the four reserved test seasons once
```

CV gives a distribution of performance across earlier historical periods, rather than depending on a single lucky split. Fold training windows overlap, so their results are not five independent experiments. The reported CV mean and sample standard deviation (ddof=1) are descriptive, not confidence intervals. Because the same folds tune hyperparameters and evaluate the chosen configuration, CV scores may be selection-optimistic. The separate validation and untouched test set are essential.

## 8. Engine 1: match outcome models

### 8.1 Model list and status

| Internal model ID | Model | Role / family | Status |
|---|---|---|---|
| `dummy` | Dummy Classifier | Fixed majority-class baseline | Completed |
| `logistic_regression` | Multiclass Logistic Regression | Simple linear classifier baseline | Completed |
| `ordinal_linear` | Ordinal Linear Regression | Candidate 1 — linear | Completed |
| `decision_tree` | Decision Tree | Candidate 2 — tree | Pending |
| `knn` | K-Nearest Neighbors | Candidate 3 — instance-based | Pending |
| `svm` | Support Vector Machine (RBF) | Candidate 4 — kernel | Pending |
| `gradient_boosting` | Histogram Gradient Boosting (planned) | Candidate 5 — boosted trees | Pending |

This is **five candidate models plus two baselines**, spanning more than three families. Logistic regression is not counted twice. Random Forest and Extra Trees from earlier planning were replaced with simpler/different candidates to broaden the comparison and keep the discussion manageable. Record this change in the final paper. Dixon–Coles is not part of the approved scope.

### 8.2 Concepts and reasons

#### Dummy classifier

Always predicts the most frequent *training* label. Here, that is H (home win). It deliberately ignores predictors. Its validation accuracy is 43.42% because 660 of 1,520 validation fixtures are home wins; its draw and away recall are zero. Fixed `strategy="most_frequent"` has no meaningful hyperparameters to tune.

#### Logistic regression

A classification algorithm despite its name. Learns class-specific linear scores and uses a normalized exponential (softmax) to produce A/D/H probabilities. The maximum probability determines the predicted outcome. It is a useful regularized linear baseline given correlated inputs and overlapping classes. 

- `C`: inverse regularization strength, smaller means stronger regularization.
- `class_weight`: balanced weights can give minority classes more influence during fitting.
- `solver`: numerical optimization algorithm; different solvers need not represent different model families.

Actual preliminary search: 24 configurations, 120 search fold fits; selected `C=0.01`, `class_weight="balanced"`, `solver="newton-cg"`.

#### Ordinal linear regression

Our custom [OrdinalLinearClassifier](src/ordinal_linear.py) wraps ordinary least squares (`LinearRegression`) as a classifier:

1. Encode A = 0, D = 1, H = 2 (an ordered away-to-home advantage proxy).
2. Fit a linear score `s = intercept + sum(coefficient_j * feature_j)`.
3. Convert the real-valued output into a class using two thresholds:
   - A if `s < lower_threshold`
   - D if `lower_threshold <= s < upper_threshold`
   - H otherwise

Actual selected thresholds: **0.95 and 1.25**, `fit_intercept=True`. Actual search: 32 configurations, 160 search fold fits.

Examples: s=0.8 → A; s=1.1 → D; s=1.4 → H. The thresholds are tuned from the training folds. It assumes a useful numeric ordering and equal target spacing; this simplification may be wrong for some football matches. The continuous score can lie outside 0–2; it is **not a probability**. The estimator has no `predict_proba()`; leave probability metrics unavailable, rather than invent probabilities or setting missing scores to zero.

#### Decision Tree (pending)

Repeatedly split observations using feature thresholds to reduce impurity (e.g., Gini). A leaf predicts from its class distribution. A tree can express interactions such as a strong team-rating difference combined with recent form. It is transparent but may overfit.

Proposed search dimensions: `criterion`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `class_weight`. Use the unscaled pipeline. Explain how limiting depth/leaf size controls overfitting.

#### KNN (pending)

Compare the new fixture with similar historical feature vectors after standardization; vote among the k nearest training observations. This tests whether local regions of the overlapping EDA feature space contain useful patterns.

Proposed search dimensions: `n_neighbors`, `weights`, `p` (Manhattan vs Euclidean distance). Too-small k may be noisy; too-large k can favor the majority. Scaling is essential; irrelevant/correlated predictors can distort distances.

#### SVM with RBF kernel (pending)

Learns maximum-margin boundaries with an RBF similarity kernel to accommodate nonlinear separation. `C` controls the cost of training errors; `gamma` controls how local each observation's influence is. Potential interactions and overlapping EDA projections motivate evaluating it. Use standardized features.

Proposed search dimensions: `C`, `gamma`, `class_weight`. If probabilities are required, ensure any probability calibration uses an explicitly time-safe method. Standard SVC's internal probability calibration does not automatically obey our chronological folds. Report classification metrics first and keep unsupported probability metrics missing.

#### Gradient Boosting (pending)

Builds a sequence of trees, each improving the model against the current loss. It can learn nonlinear interactions without manually defining them. Histogram Gradient Boosting is the intended implementation; if the team chooses classic `GradientBoostingClassifier` instead, clearly document the estimator and rationale.

Proposed histogram parameters: `learning_rate`, `max_iter`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization`. Use the unscaled pipeline. Avoid an automatically shuffled internal early-stopping validation split during temporal experiments; disable internal early stopping or design an explicitly time-safe alternative.

These pending search dimensions are recommendations, not observed best parameters. Record the actual search spaces/results when the models are implemented.

## 9. Metrics and fair comparison

### 9.1 Primary metric: macro F1

For any class c (treated as positive versus the other classes):

- Precision = TP / (TP + FP): among predicted c, how many are truly c?
- Recall = TP / (TP + FN): among actual c, how many are recognized?
- F1 = 2 × precision × recall / (precision + recall).
- Macro F1 = (F1_A + F1_D + F1_H) / 3.

Macro F1 gives every outcome class equal importance, so a model cannot appear strong merely by predicting the most frequent home-win class. This is especially important for draws. Our configuration uses `PRIMARY_METRIC = "f1_macro"`.

### 9.2 Secondary classification metrics

| Metric | What it measures | Better |
|---|---|---|
| Accuracy | Correct predictions / total predictions | Higher |
| Balanced accuracy | Mean recall across classes in this multiclass setting | Higher |
| Macro precision | Unweighted mean of per-class precision | Higher |
| Macro recall | Unweighted mean of per-class recall | Higher |
| Weighted F1 | Class F1 weighted by support | Higher |
| Confusion matrix | Counts by actual row and predicted column, ordered A/D/H | Larger diagonal |
| Log loss | Negative log probability assigned to the true class | Lower |
| Multiclass Brier score | Mean sum of squared probability errors across A/D/H (not divided by 3) | Lower |
| Calibration | Agreement between predicted probability and empirical frequency | Closer to diagonal |

Probability metrics only apply to models with valid aligned class probabilities. `align_probabilities()` aligns columns with `CLASS_LABELS = ["A", "D", "H"]`. Use the same convention for every result. A model that outputs labels only is **not penalized with fake values** and should be reported as N/A for probability metrics.

### 9.3 Tuning protocol and budget

`src/training.py` uses `RandomizedSearchCV` with the same expanding folds, scoring dictionary, `refit="f1_macro"`, and seed 42. Fit parameters passed by teammates must be normal estimator parameter names (e.g., `max_depth`), because the function automatically prefixes them with `model__`. Candidate configurations are capped at the number of discrete combinations.

**Preliminary limitation:** logistic and ordinal searches used 24 and 32 configurations, respectively. For final fairness, agree on a common number of candidate configurations (proposed: 30 per tunable model; choose a search space large enough or document any cap), run each with the same 5 folds, and keep actual search budgets and timing logs. The fixed dummy is exempt from a meaningless parameter search. Do not tune on the outer validation or test partitions. Select the eventual model family on outer validation performance and pre-agreed practical tradeoffs.

## 10. Engine 2: Poisson goals and season simulation

**Status: proposed implementation, not a completed experiment.** Keep its goal-regression metrics separate from the classifier benchmark.

### 10.1 Train two goal models

Goals are non-negative integer count observations. Poisson regression models the conditional expected count `lambda > 0`:

```text
lambda_home = exp(intercept_home + beta_home · X)
lambda_away = exp(intercept_away + beta_away · X)
P(G = k | lambda) = exp(-lambda) * lambda^k / k!
```

Use goal targets `F_TIME_H_GOAL` and `F_TIME_A_GOAL` separately. Fit each model with train-only imputation, scaling and tuning, using the same chronological partitions. Tune `alpha` (L2 regularization) using a predeclared regression metric, e.g. mean Poisson deviance; guard against invalid rates.

For an illustrative fixture, a home rate of 2.1 and an away rate of 0.9 are *expected* goals, not deterministic final scores. Do not round both rates to claim a guaranteed outcome.

With the simplifying assumption that home and away goals are conditionally independent:

- Joint score probability P(i,j) = P(home goals=i) × P(away goals=j).
- P(H) = sum over score pairs i > j.
- P(D) = sum over score pairs i = j.
- P(A) = sum over score pairs i < j.

If computing a finite score grid, track/control omitted probability mass or use a sufficiently wide grid and explain normalization. Sample counts directly from the Poisson distributions for simulation. No Dixon–Coles correction is currently required; discuss the independence assumption and possible overdispersion as limitations.

### 10.2 Reuse the loader and preprocessor, not the classification tuner

`get_xy(frame, target=HOME_GOALS_TARGET)` and `get_xy(frame, target=AWAY_GOALS_TARGET)` support the goal targets. `build_model_pipeline(PoissonRegressor(...), "poisson")` supports numerical preprocessing.

However, `train_model()` currently hard-codes classification scoring and evaluates classification outputs. **Do not pass Poisson regressors into it unchanged.** Implement a separate regression training/evaluation routine or notebook using the same fold positions and training-only pipeline, with scoring such as `neg_mean_poisson_deviance`, `neg_mean_absolute_error` and RMSE. Use the negative scores appropriately for maximization in search and report positive error magnitudes. Log home/away MAE, RMSE, Poisson deviance, and probability-based outcome metrics if calculated; add a simple train-only average-goal-rate baseline.

### 10.3 Season simulation steps

A 20-team league has 38 games per team (each other team home and away), so 20 × 38 / 2 = 380 fixtures.

1. Choose a season/fixture list and set starting team history using only data available before that season.
2. Reset season statistics (played, W/D/L, GF/GA, points).
3. In chronological fixture order, derive the current pre-match feature row from available history.
4. Estimate both goal rates and sample a home and an away score using a seeded NumPy random generator (42).
5. Infer H/D/A from the *sampled score* and update both teams' records.
6. Update points (3 win, 1 draw, 0 loss), GF/GA, goal difference, and dynamic team history used by later fixtures.
7. Sort standings by points, goal difference and goals scored; document any additional EPL tie rules or deterministic fallback.
8. Repeat the entire season with multiple draws from the fitted distributions to estimate mean points, rank ranges and champion probabilities. Document number of runs and random generator policy.
9. Check invariants: 380 played fixtures; 38 games per team; total wins = total losses; total GF = total GA; total GD = 0; each match has one consistent score/outcome.

**Critical design issue:** the 46-feature schema includes rolling shots, shots on target and shot accuracy. A Poisson score model only generates goals; it cannot automatically generate those shooting statistics. Before a genuine preseason simulation, agree on and validate a feasible policy: e.g., train a reduced feature model with score/state-derived predictors, freeze pre-season shooting estimates, or implement a separate model for shooting stats. Simulated Elo, points, form and historical scores must not be updated using actual future results.

Distinguish:

- **One-match-ahead retrospective evaluation:** actual prior fixtures may already have been played.
- **Open-loop full-season simulation:** only information available at season start plus simulated state may be used for unseen future fixtures.

Do not call an evaluation using actual later-season rolling features a genuine preseason forecast. The selected policy, simulation uncertainty, and limitations must be documented.

### 10.4 Example standings update (illustrative, not a result)

For a simulated Arsenal 3–1 Chelsea fixture:

| Team | Played | Won | Drawn | Lost | GF | GA | GD | Pts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arsenal | 1 | 1 | 0 | 0 | 3 | 1 | +2 | 3 |
| Chelsea | 1 | 0 | 0 | 1 | 1 | 3 | −2 | 0 |

Example values are for explanation only. The preliminary project has no generated final league table or champion probabilities.

## 11. Repository and shared-code reference

### 11.1 Repository layout

```text
KickOffProb/
├── README.md                    Short setup and project overview
├── PROJECT_GUIDE.md             This team reference
├── paper.pdf                    Preliminary Phase 2 paper
├── report.pdf                   Phase 1 report (preserve)
├── EPL_Data_Card_Final.pdf      Phase 1 data documentation
├── eda.ipynb                    Exploratory data analysis
├── quality_checklist.md         Phase 1 quality checklist
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
├── data/
│   ├── raw_matches.xlsx.csv
│   ├── cleaned_matches.xlsx
│   ├── preprocess_matches.ipynb
│   ├── prepared/
│   │   ├── phase2_prepared_data.xlsx
│   │   └── Phase2_Final_Complete_Dataset.xlsx
│   ├── splitted/                Original Phase 1 Excel partitions
│   └── split_indices/           Frozen ROW_ID lists; cv/ contains 10 fold files
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── evaluation.py
│   ├── ordinal_linear.py
│   └── training.py
├── notebooks/
│   ├── models.ipynb
│   └── benchmark.ipynb
├── models/                      3 saved pipelines currently
└── results/
    ├── dummy/
    ├── logistic_regression/
    ├── ordinal_linear/
    ├── figures/
    └── *_comparison.csv
```

A future goal/simulation notebook (suggested name `notebooks/poisson_simulation.ipynb`), additional model folders and results will be added after integration. Do not treat them as existing. Empty `docs/` and `tests/` directories may exist locally but Git does not track empty folders.

### 11.2 Python modules — what each one does

| Module | Important functions/classes | Responsibility |
|---|---|---|
| [config.py](src/config.py) | `PROJECT_ROOT`, `FEATURE_COLUMNS`, `CLASS_LABELS`, `SCORING`, `RANDOM_STATE`, `CV_FOLDS` | Central configuration, file paths/schema, class order and metrics |
| [data_loader.py](src/data_loader.py) | `load_dataset()`, `validate_dataset(df)`, `get_splits(df)`, `verify_frozen_splits(df)`, `get_xy(df, target=TARGET)`, `export_split_indices(df)` | Load canonical data; normalize dates; sort; check shape, labels, duplicates and membership; select X/y; save ROW_ID splits |
| [preprocessing.py](src/preprocessing.py) | `build_preprocessor(scale=False)`, `build_model_pipeline(model, model_name)`, `create_cv_splits(train_df)`, `describe_cv_splits(train_df, folds)` | Imputation/scaling/model pipeline and expanding fold positions |
| [evaluation.py](src/evaluation.py) | `calculate_metrics`, `calculate_per_class_metrics`, `get_confusion_matrix`, `align_probabilities`, `calculate_probability_metrics`, `summarize_cv_scores`, `evaluate_model` | Central classification metrics, A/D/H order, optional probabilities and CV summaries |
| [ordinal_linear.py](src/ordinal_linear.py) | `OrdinalLinearClassifier`, `fit`, `predict_continuous`, `predict` | Custom sklearn-compatible ordinal threshold classifier |
| [training.py](src/training.py) | `tune_model`, `evaluate_cv`, `measure_inference_time`, `save_model`, `save_results`, `train_model` | Classification search, refit, CV scores, outer validation, timing and persistence |

Flow inside the main shared function:

```text
train_model(...)
  -> build a fresh estimator pipeline
  -> RandomizedSearchCV on training folds if parameters are supplied
  -> clone selected configuration
  -> refit/evaluate the chosen configuration on each of the five folds
  -> fit the pipeline on all 6,840 training matches
  -> predict and evaluate only the 1,520 outer validation matches
  -> measure batch inference time and save the compressed pipeline
  -> save raw scores, summaries, predictions, params and efficiency logs
  -> return model, CV results, validation results, parameters and efficiency
```

The default tuning refit inside RandomizedSearchCV and the subsequent selected-model CV fits mean total computation is greater than configurations × five. Report search fold-fit count separately from total runtime.

### 11.3 Notebooks

- [models.ipynb](notebooks/models.ipynb): loads train/validation data, builds the chronological folds, uses `train_model()` for dummy/logistic/ordinal, displays interpretations and saves each experiment's output. Add pending classifier sections after review.
- [benchmark.ipynb](notebooks/benchmark.ipynb): reads existing result CSVs; does not train classifiers or run the test evaluation. The current `MODEL_NAMES` dictionary contains only three completed models. Extend it when new model outputs are ready.
- [eda.ipynb](eda.ipynb): Phase 1 exploration, not a source of phase 2 test scores.
- Proposed separate goal/simulation notebook: fits the two goal-count models and evaluates/simulates seasons.

## 12. Setup and reproduction

### First-time setup (Windows PowerShell)

Repository access is required because it is private.

```powershell
git clone https://github.com/OmarNabil445/KickOffProb.git
cd KickOffProb
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m ipykernel install --user --name kickoffprob --display-name "Python (KickOffProb)"
code .
```

The baseline environment was Python 3.13.1. The lock file records installed versions. If dependency installation fails, share the exact error; do not casually upgrade libraries or rewrite the lock file. Use the project's kernel in VS Code. Run commands from the repository root.

If you already cloned the repo, do not clone again; fetch the latest coordinated main and work on a feature branch (Section 17).

### Verify shared modules

```powershell
python -m src.config
python -m src.data_loader
python -m src.preprocessing
python -m src.evaluation
python -m src.ordinal_linear
python -m src.training
```

The loader and preprocessing module can regenerate split index/summary files; verify they remain identical in content to the frozen membership and do not commit unintended changes. Dataset-integrity checks may read metadata and labels for consistency, but must not calculate test performance or use test information for development.

Expected checks: canonical dataset exists, 9,880 rows × 55 columns, 46 model inputs, chronological split counts, 5 folds, train-only preprocessing outputs with no missing numeric values. Smoke tests are not proof that the entire feature-generation history is leakage-free.

### Reproduce the preliminary notebooks

1. Open `notebooks/models.ipynb` and select the Python (KickOffProb) kernel.
2. Run all cells top-to-bottom. Confirm saved outputs and no errors. This regenerates trained models and result logs, including timing values that vary by machine.
3. Run `notebooks/benchmark.ipynb` after the modeling notebook. It reads those result logs and makes figures.
4. Do **not** run a held-out test evaluation during development.
5. Check that output files are written to the expected project paths before committing.

Existing model artifacts are compressed joblib pipelines. Load only trusted project artifacts and run from the repo with compatible dependencies; the custom ordinal class must be importable from `src.ordinal_linear`.

## 13. Implement your assigned classifier

### 13.1 Recommended development pattern

Use a separate branch and isolated notebook/script while building your model, then integrate the reviewed code into the common modeling notebook. If someone is working in the same notebook, coordinate sections to avoid notebook JSON merge conflicts.

The following **Decision Tree example is a proposed integration template**, not a completed experiment. Replace estimator and search space with your assigned model. Run from the repository root in a development environment with the project dependencies installed.

```python
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE
from src.data_loader import load_dataset, validate_dataset, get_splits, get_xy
from src.preprocessing import create_cv_splits
from src.training import train_model

# Shared dataset and frozen chronological partitions.
df = load_dataset()
validate_dataset(df)
train, val, _ = get_splits(df)  # discard test partition during development

X_train, y_train = get_xy(train)
X_val, y_val = get_xy(val)
cv_splits = create_cv_splits(train)

# Use the exact internal identifier already registered in preprocessing.py.
model = DecisionTreeClassifier(random_state=RANDOM_STATE)

# Example candidate search space only; team must agree on final search budget.
params = {
    "criterion": ["gini", "entropy"],
    "max_depth": [3, 5, 8, 12, None],
    "min_samples_leaf": [5, 10, 20],
    "class_weight": [None, "balanced"],
}

results = train_model(
    model=model,
    model_name="decision_tree",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    cv_splits=cv_splits,
    param_distributions=params,
    n_iter=30,
    validation_ids=val["ROW_ID"],
)

print(results["best_params"])
print(results["validation_results"]["metrics"])
```

The exact argument is `param_distributions`, not `param_grid`. Do not add `model__` to keys; the training function adds it. Use the registered model IDs so scaling is applied correctly.

### 13.2 Review checklist before handing off

- [ ] All imports work from repo root; pinned environment documented.
- [ ] Correct model ID; 46 ordered features; correct target.
- [ ] Only training folds used for tuning and preprocessing.
- [ ] Same CV folds, seed, metric definitions and common search budget.
- [ ] Validation predictions saved with correct ROW_ID and actual labels.
- [ ] No test metrics, predictions or test-driven decisions.
- [ ] Comments explain *why* each meaningful step is needed.
- [ ] Model has a clear description, EDA justification and hyperparameter interpretation.
- [ ] Training runtime, search runtime, CPU/RAM and software versions documented.
- [ ] Output paths do not overwrite another model's artifacts.
- [ ] Notebook executes without errors and outputs are saved.

## 14. Output contract and benchmarking

For each classifier ID, `train_model()` creates:

```text
models/<model_id>.joblib
results/<model_id>/
    best_parameters.json
    cv_scores.csv
    cv_summary.csv
    validation_metrics.csv
    per_class_metrics.csv
    confusion_matrix.csv
    validation_predictions.csv
    efficiency.csv
    tuning_results.csv       # for tuned models only
```

| File | Meaning |
|---|---|
| `cv_scores.csv` | Raw one-row-per-fold metrics, fit duration and fold sizes |
| `cv_summary.csv` | Mean, sample standard deviation, min, max and number of folds per metric |
| `validation_metrics.csv` | Final configuration's outer validation scores |
| `per_class_metrics.csv` | Precision, recall, F1 and support for A, D, H |
| `confusion_matrix.csv` | Actual rows, predicted columns, ordered A/D/H |
| `validation_predictions.csv` | ROW_ID, prediction, actual, and optional aligned `prob_A`, `prob_D`, `prob_H` |
| `tuning_results.csv` | Search configurations and raw CV search scores |
| `best_parameters.json` | Selected pipeline parameters |
| `efficiency.csv` | Tuning time, final training time, batch inference time/sample, inference SD, compressed model size |

The inference benchmark warms up the pipeline, predicts the validation batch five times, divides time by batch size, and reports the **median** milliseconds/sample plus sample standard deviation. It is not a measurement of single-request latency. Model size is compressed joblib size in KiB (code column named `model_size_kb`). Record hardware and use a consistent environment for final efficiency claims.

### Integrate a completed model into the benchmark

After all required files exist, edit the existing `MODEL_NAMES` in `notebooks/benchmark.ipynb`:

```python
MODEL_NAMES = {
    "dummy": "Dummy Classifier",
    "logistic_regression": "Logistic Regression",
    "ordinal_linear": "Ordinal Linear Regression",
    "decision_tree": "Decision Tree",
    "knn": "K-Nearest Neighbors",
    "svm": "Support Vector Machine",
    "gradient_boosting": "Gradient Boosting",
}
```

Do not enable a model whose files are missing: the current notebook deliberately raises a FileNotFoundError if required logs are absent. Update subplot sizes/layout and model-specific interpretations for seven models.

The benchmark produces [validation comparison](results/validation_comparison.csv), [CV comparison](results/cv_comparison.csv), [per-class comparison](results/per_class_comparison.csv), [efficiency comparison](results/efficiency_comparison.csv), and figures in [results/figures/](results/figures/). Generate paper tables directly from raw logs. Do not manually fabricate scores or replace missing probability metrics with zeros.

## 15. Actual preliminary results

These figures are the saved results from the 21 December preliminary modeling/benchmark run. They are **not test results**. Values may be regenerated after final integration; use the latest CSVs for the final paper.

### 15.1 Validation comparison (1,520 matches)

| Model | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| Dummy | 43.42% | 33.33% | 0.2018 | 0.2629 |
| Logistic | **51.97%** | 47.21% | 0.4653 | 0.5096 |
| Ordinal linear | 50.53% | **48.32%** | **0.4838** | **0.5153** |

Source: [validation_comparison.csv](results/validation_comparison.csv).

![Actual preliminary validation comparison](results/figures/validation_model_comparison.png)

**Interpretation:** Ordinal linear currently leads on the primary metric. Logistic has the higher accuracy. Ordinal's macro F1 advantage is approximately 0.0186 (1.86 percentage points), not evidence of statistical superiority. The remaining candidates may change the ranking.

### 15.2 Five-fold training CV

| Model | Macro F1 (mean ± SD) | Accuracy (mean ± SD) |
|---|---:|---:|
| Dummy | 0.2101 ± 0.0059 | 0.4605 ± 0.0189 |
| Logistic | 0.4601 ± 0.0310 | 0.5034 ± 0.0284 |
| Ordinal linear | 0.4782 ± 0.0255 | 0.5016 ± 0.0221 |

Source: [cv_comparison.csv](results/cv_comparison.csv).

![Actual preliminary chronological CV comparison](results/figures/cv_macro_f1_comparison.png)

The fold-level spread measures variation across time, not statistical significance or a 95% confidence interval. The selected configurations have been evaluated on folds used in tuning; the outer validation provides another check on their performance.

### 15.3 Per-class F1 and draw analysis

| Model | Away F1 | Draw F1 | Home F1 |
|---|---:|---:|---:|
| Dummy | 0.0000 | 0.0000 | 0.6055 |
| Logistic | 0.5599 | 0.2195 | 0.6163 |
| Ordinal | 0.5396 | 0.3143 | 0.5976 |

Source: [per_class_comparison.csv](results/per_class_comparison.csv).

The ordinal approach improves draw recall from **18.86% to 37.13%** (63 vs 124 correctly recognized draws out of 334). It sacrifices some home/away performance, which explains how macro F1 can improve while accuracy falls.

Ordinal linear validation confusion matrix:

| Actual / predicted | A | D | H |
|---|---:|---:|---:|
| A | 266 | 152 | 108 |
| D | 91 | 124 | 119 |
| H | 103 | 179 | 378 |

Source: [ordinal_linear/confusion_matrix.csv](results/ordinal_linear/confusion_matrix.csv).

Correct predictions = 266 + 124 + 378 = **768 / 1,520**. There are 752 incorrect predictions. False draws (152 away wins + 179 home wins) account for 331 errors, and 210 actual draws are missed. The preliminary paper includes 18 validation error ROW_ID examples grouped by error type; final analysis should join them to validation fixture metadata to explain relevant patterns.

### 15.4 Probability quality

| Model | Validation log loss | Validation Brier |
|---|---:|---:|
| Dummy | 20.3931 | 1.1316 |
| Logistic | 0.9913 | 0.5871 |
| Ordinal | N/A | N/A |

Source: [validation_comparison.csv](results/validation_comparison.csv).

The dummy makes extreme majority-class probability assignments. Logistic improves probabilistic scoring; ordinal model returns hard labels, so its probability metrics are unavailable. Final reliability analysis must use a genuine probability model calibrated using a time-safe approach.

### 15.5 Computational efficiency (preliminary machine)

| Model | Tune (s) | Final fit (s) | Size (KiB) | Median batch inference (µs/row) |
|---|---:|---:|---:|---:|
| Dummy | 0 | 0.0174 | 1.22 | 0.81 |
| Logistic | 8.8261 | 0.0754 | 3.70 | 1.23 |
| Ordinal | 2.0665 | 0.0279 | 3.27 | 0.90 |

Source: [efficiency_comparison.csv](results/efficiency_comparison.csv). Inference was logged in ms/row and converted to µs/row here. These are saved measurements, not guarantees of future latency. Exact CPU/RAM were not supplied with preliminary logs; collect them and benchmark consistently in the final run.

## 16. Final integration and evaluation

### 16.1 Mandatory sequence

1. Review and integrate Decision Tree, KNN, SVM, Gradient Boosting.
2. Finalize the common tuning budget, search spaces, seeds, preprocessing and metrics.
3. Run all classifier experiments, save all raw logs and update `MODEL_NAMES`.
4. Compare seven classifiers on same folds and outer validation. Analyze ranking, per-class results and efficiency.
5. Perform **at least two controlled ablations** (e.g., remove shot-history feature group; remove logistic class weighting). Change only one planned factor at a time with a matching evaluation procedure; use the validation set, not test.
6. Carry out paired statistical comparison (match-wise or time-aware bootstrap/paired evaluation with explicit uncertainty assumptions). Account for multiple comparisons and dependence across fixtures; do not infer significance just from mean ± SD overlap. Specify the chosen method before test evaluation.
7. Add learning curves, interpretation (e.g., grouped permutation importance on validation), meaningful error groups/subgroups and reliability/precision-recall or ROC analysis for applicable models.
8. Complete and validate the Poisson models and simulator. Keep goal and classifier comparisons separate.
9. Decide and document the final model selection and refitting policy based on validation only. If a refit uses train+validation after all choices are frozen, document that policy and the resulting model artifact; do not use test feedback to decide.
10. Conduct **one planned held-out test evaluation** with chosen frozen protocols. Save test metrics, predictions and bootstrap confidence interval(s), using a defensible time-aware resampling scheme. Never repeatedly test to choose model features or hyperparameters.
11. Update final tables, figures, logs, model artifacts, limitations, README, paper and team contributions; verify notebook execution and complete submission.
12. Confirm resubmission method/deadline with the TA. Moodle permitted one attempt at preliminary submission and displayed Edit submission; do not remove the accepted submission while waiting.

### 16.2 Current completion tracker

- [x] Phase 1 EDA and cleaning report
- [x] Shared schema and frozen split checks
- [x] Training-only feature preprocessing pipeline
- [x] Chronological 5-fold CV
- [x] Dummy and logistic baseline
- [x] Ordinal linear classifier
- [x] Preliminary modeling and benchmarking notebooks
- [x] Preliminary result logs and saved models
- [x] Preliminary IEEE-style two-column paper and Moodle submission
- [ ] Remaining four classification candidates
- [ ] Complete common-budget seven-model benchmark
- [ ] Controlled ablations, paired significance/uncertainty, learning curves
- [ ] Full interpretation, calibration and detailed error/subgroup analysis
- [ ] Two goal regressions and goal-model evaluation
- [ ] Fully leakage-safe season simulation
- [ ] Final selected-model held-out test with uncertainty
- [ ] Update IEEE paper, provenance/permissions, hardware details and final submission

## 17. GitHub collaboration

Repository: <https://github.com/OmarNabil445/KickOffProb> (private; access required).

**Do not push teammate work directly onto main.** Suggested branch names are examples, not existing branches.

```powershell
# Make sure you have no unexpected local uncommitted work first.
git status
git switch main
git pull --ff-only origin main

# Example: start a new branch for your task.
git switch -c feat/decision-tree-gradient-boosting

# Implement and run your assigned model(s), review all changed files.
git status --short
git diff

# Stage only your relevant code, notebook, model and result files.
# Example for a single decision tree implementation:
git add notebooks/models.ipynb
git add models/decision_tree.joblib results/decision_tree/
git status
git commit -m "feat: implement and evaluate decision tree"
git push -u origin feat/decision-tree-gradient-boosting
```

If you used a different working notebook or file, stage that specific file instead. Do not blindly add all files; exclude virtual environments, caches, temporary notebooks, credentials and unrelated result changes. Coordinate a pull request to main with Omar and review logs/outputs first. Do not force-push or overwrite other teammates' work. Preserve frozen data and split files unless the team explicitly agrees to and documents a corrected dataset version.

When merging shared notebook sections:

- Keep shared imports/setup only once.
- Give each model a unique identifier and headings.
- Ensure result paths do not collide.
- Rerun the integrated notebook from top to bottom; do not mix stale and regenerated logs.
- Run the benchmark after model outputs are present.
- Re-check Git diff before commit; notebook content and generated figures are tracked.
- Update this guide and README to match the code after integration.

## 18. Submission requirements and checklist

TA email: original deadline **22 December 2026, 11:59 PM**; discussions in the week starting **26 December 2026**. Confirm any resubmission deadline separately. One ZIP per team.

### Final required package

| Deliverable | Requirement |
|---|---|
| `paper.pdf` | IEEE two-column paper extending Phase 1, not pasted unchanged; AI-track 6–8 pages excluding appendix; minimum 6 references |
| `notebooks/` | Modeling and benchmark notebooks run top-to-bottom, outputs saved; include goal/simulation notebook when ready |
| `data/` | Cleaned data, frozen split index files; link if over 100 MB |
| `results/` | Raw CSV logs from which every table is built |
| `models/` | Saved fitted pipelines; link if over 100 MB when needed |
| `requirements.txt` | Reproducible package requirements; keep lock file too |
| `README.md` | Setup, how to run, dependencies, runtime, seed and results |
| `src/` | Supporting implementation needed to reproduce notebooks |
| `PROJECT_GUIDE.md` | Optional detailed teammate reference (this file) |

Additional AI-track expectations include comparable tuning and repetitions/five-fold evaluation (mean ± SD); statistical comparison; at least two ablations; final test uncertainty; 15+ misclassified examples, subgroup/error analysis and interpretability; reliability/ROC or PR plots as relevant; efficiency/hardware and responsible use. Aim for at least 10 of the 11 figure/table items specified by the track guideline. Every figure/table needs a numbered caption and one or two sentences of interpretation. Read the original guideline to confirm exact items before resubmission. Every member must understand the entire project.

The paper currently has a six-page IEEE-style layout generated programmatically, not the official IEEEtran template; migrate to the official template if required. Bibliographic references are in the preliminary paper. Final metrics and required figures still need completion.

### Preliminary delivery record

- Submitted on Moodle **21 December 2026 at 8:47 PM**, status "Submitted for grading".
- File: `KickOffProb_Preliminary_Submission.zip`.
- Committed preliminary state: `0917046` (main and origin/main at time of submission).
- TA permitted a preliminary submission followed by later completed work, per Omar's conversation with her. Coordinate the resubmission mechanism.
- Preserve the original ZIP and report. This guide does not alter the already submitted archive.

### Package the final release (after review, not now)

```powershell
git status
git archive --format=zip --output="$HOME\Downloads\KickOffProb_Final_Submission.zip" HEAD
Expand-Archive -Path "$HOME\Downloads\KickOffProb_Final_Submission.zip" -DestinationPath "$HOME\Downloads\KickOffProb_Final_Check"
tree "$HOME\Downloads\KickOffProb_Final_Check" /F /A
```

Git archive includes tracked committed files at HEAD, not uncommitted work or ignored `.venv/` and `.git/` metadata. Commit all necessary deliverables before archiving; verify extracted content, file sizes and notebook reproducibility. Never replace a successfully submitted preliminary file until the TA confirms it is appropriate.

## 19. Discussion preparation and FAQ

### 19.1 Suggested opening pitch

> KickOffProb predicts EPL match outcomes from historical pre-match features, with a planned Poisson goal engine that supports whole-season simulation. We use 9,880 fixtures, 46 numerical predictors, five candidate classifiers and two baselines. A frozen chronological split and five expanding-window training folds prevent future data from being used to tune models. Our primary metric is macro F1 because draws and away wins must be considered fairly. Preliminary ordinal linear regression leads on validation macro F1 at 0.4838, whereas logistic regression has higher validation accuracy at 51.97%. The full candidate benchmark, final test and season simulator remain incomplete at this snapshot.

### 19.2 Viva questions everyone should be ready for

| Question | Short defensible answer |
|---|---|
| Is this supervised learning? | Yes; training labels are known full-time outcomes and goal counts. |
| Why two engines? | Classification cannot distinguish scorelines with the same outcome; goal prediction enables standings. |
| How many features do we actually fit? | 46 numeric features, not 55 total columns or 45 Phase 1 columns. |
| Why exclude the current score, shots and odds? | Scores/shots are known after kick-off; odds timing is uncertain. Use only verifiably pre-match information. |
| Why not use the fully median-filled Excel file? | Global imputation may leak future distribution information. Fit each imputer on the training fold. |
| Why not shuffle matches? | Shuffling can train a model on future matches relative to its evaluation fixtures. Use chronological seasons. |
| Are internal fold validation and outer validation the same? | No. Internal folds tune parameters within 2000/01–2017/18; outer validation is 2018/19–2021/22 and selects the model family. |
| Why not accuracy alone? | Home wins are common; a majority model can attain 43.42% validation accuracy while never predicting draws/away wins. |
| What is ordinal regression here? | Ordinary least squares trained on A=0, D=1, H=2 and two tuned thresholds; it is not ordinal logistic regression. |
| Why does ordinal not have log loss/Brier? | It does not generate a valid three-class probability distribution. |
| Which model is currently best? | Ordinal leads completed models on macro F1 (0.4838); logistic leads accuracy (51.97%). No final winner has been established. |
| Is the ordinal advantage statistically significant? | Not established; final paired comparisons and uncertainty are pending. |
| Why scale KNN and SVM but not trees? | Distances and regularization depend on units; splitting on feature thresholds generally does not require standardization. |
| Why choose Poisson? | It models nonnegative goal counts with positive expected rates. Independence/dispersion assumptions need checking. |
| Can we train Poisson with the same `train_model()` unchanged? | No. The current training function is classification-specific; reuse the loader/preprocessor/folds and build regression evaluation separately. |
| Why 380 fixtures? | 20 teams × 38 matches per team ÷ 2 (each fixture counted twice). |
| How avoid season simulation leakage? | Update histories with simulated outcomes only; choose a valid policy for shot features not generated by goal models. |
| Have we evaluated test data yet? | No final held-out performance has been reported; it is reserved for one-time evaluation. |
| What is seed 42 for? | Reproduce stochastic choices and sampling; it does not guarantee perfect cross-machine reproducibility or prove accuracy. |
| Where do I find results? | Per-model raw logs under results/, aggregate outputs from benchmark.ipynb, and saved pipelines under models/. |

**Do not memorize invented numbers.** Be prepared to point to the raw CSV behind any value in the paper and show which code generated it. Explain why each plot is present and what decision it supports.

## 20. Limitations and source documents

### Known limitations

- Preliminary work includes only three of seven classifiers; there is no completed final benchmark or test result.
- Football is noisy and subject to concept drift; class overlap, missing history and unknown lineups/injuries limit accuracy.
- A historical feature may be valid for one-match-ahead evaluation but unavailable in a full-season forecast.
- Actual feature-generation lineage, shot-coverage differences, and all source licenses require further verification.
- The ordinal encoding assumes ordered and equally spaced categories; its continuous score is not calibrated.
- Search budgets differ in preliminary experiments. Efficiency lacks verified hardware metadata.
- Simulated scores and standings are uncertain, future outcomes are not guaranteed, and outputs are intended for academic research rather than betting or financial decisions.

### Authoritative project references

| Source | Use |
|---|---|
| [README.md](README.md) | Repository setup and current overview |
| [report.pdf](report.pdf) | Phase 1 report, EDA and limitations |
| [EPL_Data_Card_Final.pdf](EPL_Data_Card_Final.pdf) | Documented dataset/provenance and cleaning |
| [eda.ipynb](eda.ipynb) | Exploratory analysis |
| [src/config.py](src/config.py) | Exact modeling schema, seed, metrics and paths |
| [src/](src/) | Actual shared implementation |
| [notebooks/models.ipynb](notebooks/models.ipynb) | Model configurations and saved preliminary outputs |
| [notebooks/benchmark.ipynb](notebooks/benchmark.ipynb) | Comparison procedures |
| [results/](results/) | Raw logs and generated comparison artifacts |
| [paper.pdf](paper.pdf) | Preliminary Phase 2 paper and academic references |
| AI Track Milestone 2 Guidelines / TA email | Final course requirements (provided by teaching team; consult originals) |

Keep this guide updated as the code changes. For implementation details, the actual repository code is authoritative; for measured scores, use the latest saved raw logs; for grading, follow the official teaching-team guidelines. **Never report a planned experiment as completed.**

---

**KickOffProb · Team reference and discussion guide · Preliminary Phase 2 snapshot**
